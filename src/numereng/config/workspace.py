"""Resolve runtime storage and research from a checkout's portable workspace profile.

USAGE:
    paths = resolve_research_paths(".")
    current = paths.current
    store = resolve_runtime_root(".")
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Portable profile
# --------------------------------------------------------------------------- #

WORKSPACE_PROFILE = Path("src/numereng/config/workspace.json")
DEFAULT_STORE_ROOT = ".numereng"
DEFAULT_RESEARCH_PATHS: dict[str, str] = {
    "root": ".numereng/notes",
    "current": "__RESEARCH_MEMORY__/CURRENT.md",
    "findings": "__RESEARCH_MEMORY__",
    "calibration": "__RESEARCH_MEMORY__/scoring",
    "ideas": "hypotheses",
    "projects": "research",
    "reports": "research/research-briefs",
}


@dataclass(frozen=True)
class ResearchPaths:
    """Resolved research locations for one workspace."""

    root: Path
    current: Path
    findings: Path
    calibration: Path
    ideas: Path
    projects: Path
    reports: Path


# --------------------------------------------------------------------------- #
# Configuration loading and resolution
# --------------------------------------------------------------------------- #


def _read_profile(workspace_root: str | Path) -> dict:
    """Read the optional profile; source and installed workspaces share public defaults."""
    path = Path(workspace_root).expanduser().resolve() / WORKSPACE_PROFILE
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) - {"store", "research"}:
        raise ValueError(f"workspace_profile_invalid:{path}")
    return payload


def _validate_relative(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ValueError(f"workspace_path_invalid:{name}")
    return Path(value).as_posix()


def _store_profile(workspace_root: str | Path) -> tuple[str, str]:
    """The configured store from ONE profile read: (raw, canonical). The raw value is the validated profile string as
    written (`db/./sub` stays `db/./sub`); the canonical form is its normalized POSIX spelling (`db/sub`), the one
    component matching and resolution use."""
    store = _read_profile(workspace_root).get("store", {})
    if not isinstance(store, dict) or set(store) - {"root"}:
        raise ValueError("workspace_store_profile_invalid")
    raw = store.get("root", DEFAULT_STORE_ROOT)
    root = _validate_relative(raw, "store.root")
    if root == ".":
        raise ValueError("workspace_store_root_invalid")
    return raw, root


def configured_store_root(workspace_root: str | Path = ".") -> str:
    """Return the configured workspace-relative runtime directory."""
    return _store_profile(workspace_root)[1]


def resolve_runtime_root(workspace_root: str | Path = ".") -> Path:
    """Resolve the one runtime store, including a job's shared-store symlink."""
    workspace = Path(workspace_root).expanduser().resolve()
    return (workspace / configured_store_root(workspace)).resolve()


def resolve_runtime_path(value: str | Path) -> Path:
    """Rebase legacy store references through their workspace profile without editing evidence.

    The `.numereng` segment is judged by its SPELLING before any symlink is followed:
    - spelled as the configured store (`<ws>/<configured>/...`, e.g. `.numereng/active/...`): only resolved, so a
      configured child that intentionally links outside the store keeps its target, and a nested root is never
      rebased into itself (`.numereng/active/active`);
    - already physical (absolute, no symlink to follow) and inside the resolved configured store: an internal,
      already-resolved path, returned unchanged (resolving a resolved root again is idempotent);
    - otherwise a legacy spelling, rebased onto the configured store. A stale `.numereng` symlink or directory
      beside a configured `db` therefore names `db`, never the shadow store it happens to reach.
    Store roots resolved once at a public entry should still be passed on rather than re-resolved."""
    return runtime_spelling(value).resolve()


def runtime_spelling(value: str | Path, cwd: Path | None = None) -> Path:
    """The absolute spelling resolve_runtime_path names, before any symlink is followed: the same workspace rebasing
    of a legacy `.numereng` segment, made absolute against `cwd` (the process working directory when None) and kept
    unresolved, so a public entry can anchor its caller's spelling ONCE and later check that this very spelling still
    names the file it acquired (`resolve_runtime_path(v) == runtime_spelling(v).resolve()`)."""
    return _rebased(value, cwd)[0]


def _rebased(value: str | Path, cwd: Path | None) -> tuple[Path, str | None]:
    """runtime_spelling, and the raw configured store it rebased onto (None when it did not rebase), both from the one
    profile read that decided the rebase. The decision compares canonical components; the raw store is kept so
    runtime_name can spell the store exactly as the profile does."""
    path = Path(value).expanduser()
    store: str | None = None
    if DEFAULT_STORE_ROOT in path.parts:
        index = path.parts.index(DEFAULT_STORE_ROOT)
        workspace = Path(*path.parts[:index]) if index else Path(".")
        if cwd is not None and not workspace.is_absolute():
            workspace = cwd / workspace
        raw, canonical = _store_profile(workspace)
        configured = Path(canonical).parts
        if path.parts[index : index + len(configured)] != configured and not (
            path.is_absolute()
            and path.resolve() == path
            and path.is_relative_to((workspace / Path(*configured)).resolve())
        ):
            path = workspace / Path(*configured) / Path(*path.parts[index + 1 :])
            store = raw
    if path.is_absolute():
        return path, store
    return (cwd if cwd is not None else Path.cwd()) / path, store


def runtime_name(value: str | Path, cwd: Path | None = None) -> str:
    """runtime_spelling as the string the kernel must look up: the caller's spelling kept whole (`~` expanded, made
    absolute by joining it to the working directory as a string), with no pathlib normalization of a `.` component, a
    repeated `/` or a terminal `/` or `/.` anywhere. Only the legacy `.numereng` component a rebase replaces is
    replaced, by the configured store exactly as the profile spells it (the raw value of the very read that decided the
    rebase: `db/` + 1,024 `./` + `sub` stays that long); the workspace spelling before it and everything after it stay
    as written. So `Path(runtime_name(v)) == runtime_spelling(v)`, while a spelling the kernel refuses (too long, a
    file followed by `/`, in the workspace, the configured store or the tail) stays refused. Before repair-26 the
    store was substituted from its normalized components, so an unreachable configured store became reachable."""
    raw = os.path.expanduser(os.fspath(value))
    store = _rebased(raw, cwd)[1]
    here = os.fspath(cwd if cwd is not None else Path.cwd())
    named = raw if os.path.isabs(raw) else os.path.join(here, raw)
    if store is None:  # not rebased: the caller's own spelling
        return named
    components = raw.split("/")
    index = components.index(DEFAULT_STORE_ROOT)  # runtime_spelling rebases at the first `.numereng` component only
    start = len("/".join(components[:index])) + (1 if index else 0)  # where that component begins in `raw`
    head = raw[:start] if os.path.isabs(raw) else os.path.join(here, raw[:start])  # the workspace, as written
    return head + store + raw[start + len(DEFAULT_STORE_ROOT) :]  # the raw store: no normalized components


class RecordedPathAmbiguousError(ValueError):
    """recorded_store_path_ambiguous:<receipt>: the receipt's store boundary cannot be located without guessing (its
    spelling names more than one place the old store could have ended)."""


def resolve_recorded_store_path(
    value: str | Path,
    *,
    store_root: Path,
    relative_to: Path,
    content_sha256: str | None = None,
) -> Path:
    """Read recorded paths against today's store while preserving their original receipts.

    A receipt is `<old store>/<store tail>` (for a run artifact `<old store>/runs/<run_id>/<artifact tail>`), or a
    path relative to the workspace (`<store spelling>/...`), the store (`runs/<owning run>/...`) or `relative_to`.
    The boundary between the old store and its tail is located STRUCTURALLY and the complete tail after it is kept:
    an artifact tail may itself contain a store-like name (`.../predictions/db/...`, a bundled
    `db/runs/<same id>/...`), and is never cut at such a later occurrence. Store spellings are the configured one
    (`.numereng/team/active`, `.numereng/active`, `db`), the legacy `.numereng` and the store's own name. The
    receipt's SPELLING decides, in this order, before any symlink it names is followed:
    1. an absolute receipt already spelled inside this store (as given, or as resolved) is read where it is;
    2. a store/run boundary: a relative receipt that starts with `<spelling>/runs/` (or with `runs/<owning run>`);
       for an absolute receipt every `<spelling>/runs/<id>` and, when `relative_to` is the owning run
       (`<store>/runs/<run_id>`), every `<anything>/runs/<run_id>` (an old store of another name). The tail from
       `runs/` on is relocated onto this store (onto the owning run directory when it names that run). One boundary
       is read; several are a genuine ambiguity: a store nested under an enclosing `db/runs/<same id>/...` and an
       artifact tail containing a bundled `db/runs/<same id>/...` spell the same string, so neither the first nor
       the last is sound. A path string cannot tell which history wrote it (two genuine runs can spell the very same
       absolute receipt with different tails), so only evidence bound to the receipt's own manifest decides: the
       content digest that manifest records for the artifact (`content_sha256`, e.g. a Unity prediction
       neutralization record's output digest), when exactly one candidate holds those bytes. Distinct tails stay
       distinct candidates even when today's links make them reach one physical file (an alias holds the same bytes,
       so no digest can choose between them), and a candidate whose bytes cannot be read, or whose absence cannot be
       established (path_present: a permission, a dangling or non-directory ancestor), is not a nonmatch: either
       leaves uniqueness unproven. A scoring record (results.json `output`) is a mutable latest output, never this
       evidence, even when it spells the receipt exactly. Without such evidence, or when it matches no candidate or
       several, or a candidate cannot be judged, RecordedPathAmbiguousError is raised (an old archive whose history
       cannot be proven is refused, not reconstructed). A digest-decided selection is a decision, not an
       acquisition: the reader must verify the bytes it consumes against the same digest;
    3. a store spelling without a run boundary relocates the tail after it, a nested store's own name segment
       dropped once after a legacy `.numereng`: for a relative receipt only at its start, for an absolute one
       wherever it occurs, provided every occurrence names the same tail (else RecordedPathAmbiguousError);
    4. only then may an absolute receipt that physically lands inside the store (a link spelled outside it) be read
       there, so a stale `.numereng` alias beside a configured `db` never selects the shadow store it reaches;
    5. anything else is resolved as written (relative receipts against `relative_to`)."""
    return recorded_store_selection(
        value, store_root=store_root, relative_to=relative_to, content_sha256=content_sha256
    )[1]


def recorded_store_selection(
    value: str | Path,
    *,
    store_root: Path,
    relative_to: Path,
    content_sha256: str | None = None,
) -> tuple[Path, Path]:
    """resolve_recorded_store_path's decision as `(spelling, resolved)`: `spelling` is the absolute path today's
    store reads the receipt at with every symlink it names kept (the receipt's own logical name, e.g. a run-relative
    receipt naming a symlink or a hardlink), `resolved` is the file that spelling named at the decision
    (`spelling.resolve()`). A reader that pins the resolved file pins the spelling beside it, so a name retargeted
    after the decision is caught rather than published, and a rewritten receipt keeps the name it was given."""
    path = Path(str(value).replace("\\", "/")).expanduser()
    root = store_root.resolve()
    if path.is_absolute() and (path.is_relative_to(store_root) or path.is_relative_to(root)):
        return _selected(path)
    spellings = _store_spellings(store_root, root)
    run_dir = _owning_run_dir(relative_to, store_root=store_root, root=root)
    tails = _run_boundary_tails(path, spellings, None if run_dir is None else run_dir.name)
    # One candidate per distinct logical spelling, never coalesced by the file it reaches today: two tails that a link
    # makes reach one file are still two histories the receipt could name.
    candidates = list(dict.fromkeys(_run_spelling(tail, store_root=store_root, run_dir=run_dir) for tail in tails))
    if len(candidates) == 1:
        return _selected(candidates[0])
    if candidates:
        chosen = _content_evidence(candidates, content_sha256)
        if chosen is None:
            raise RecordedPathAmbiguousError(f"recorded_store_path_ambiguous:{path}")
        return _selected(chosen)
    tail = _store_tail(path, spellings, store_root=store_root)
    if tail is not None:
        return _selected(store_root / Path(*tail))
    if path.is_absolute() and path.resolve().is_relative_to(root):
        return _selected(path)
    return _selected(path if path.is_absolute() else relative_to / path)


def _selected(spelling: Path) -> tuple[Path, Path]:
    return spelling, spelling.resolve()


SHA256_HEX = re.compile(r"[0-9a-f]{64}")  # the producer's digest spelling (hashlib hexdigest)


def _content_evidence(candidates: list[Path], content_sha256: str | None) -> Path | None:
    """The one candidate spelling whose bytes hash to the manifest-bound digest (SHA256_HEX), else None: no digest;
    no candidate or several holding those bytes (byte-identical copies, or two spellings that reach one file, cannot
    say which location the history used); or a candidate that cannot be judged (_candidate_sha256), which leaves
    uniqueness unproven."""
    if not isinstance(content_sha256, str) or SHA256_HEX.fullmatch(content_sha256) is None:
        return None
    matches: list[Path] = []
    for candidate in candidates:
        try:
            digest = _candidate_sha256(candidate)
        except OSError:
            return None
        if digest == content_sha256:
            matches.append(candidate)
    return matches[0] if len(matches) == 1 else None


def _candidate_sha256(path: Path) -> str | None:
    """sha256 of the bytes `path` names, or None when it names nothing (path_present). An existing name whose bytes
    cannot be read (no permission, a dangling link, a directory) raises its OSError: it is not a nonmatch."""
    if not path_present(path):
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def path_present(path: Path) -> bool:
    """Whether `path` names an entry (a dangling link included), judged by lstat so that absence is a finding rather
    than a failed lookup: False only for ENOENT when the deepest existing ancestor resolves to a directory. Any other
    outcome raises its OSError: no traversal or lookup permission, an ancestor that is not a directory, a dangling
    ancestor link (which also reports ENOENT beneath it), a loop. A caller that must not read an unprovable absence
    as absence (a receipt candidate, an experiment manifest, a program document) fails closed on it."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        _require_directory_ancestor(path)
        return False
    return True


def _require_directory_ancestor(path: Path) -> None:
    """The deepest existing ancestor of an absent `path` must resolve to a directory (else the ENOENT says nothing)."""
    for ancestor in path.parents:
        try:
            os.lstat(ancestor)
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(os.stat(ancestor).st_mode):
            raise NotADirectoryError(f"path_ancestor_not_a_directory:{ancestor}")
        return
    raise FileNotFoundError(f"path_without_existing_ancestor:{path}")


def _store_spellings(store_root: Path, root: Path) -> list[tuple[str, ...]]:
    """Every spelling that can end an old store, longest first: the configured one from its last `.numereng`
    segment (default and nested stores), else its own name (`db`), for the store as given and as resolved, then the
    legacy `.numereng` and the store's own name."""
    spellings: list[tuple[str, ...]] = []
    for candidate in (store_root, root):
        parts = candidate.parts
        if DEFAULT_STORE_ROOT in parts:
            index = len(parts) - 1 - parts[::-1].index(DEFAULT_STORE_ROOT)
            spelling = tuple(parts[index:])
        else:
            spelling = (candidate.name,)
        if spelling and spelling not in spellings:
            spellings.append(spelling)
    for marker in ((DEFAULT_STORE_ROOT,), (store_root.name,)):
        if marker not in spellings:
            spellings.append(marker)
    spellings.sort(key=len, reverse=True)
    return spellings


def _ends_with(parts: tuple[str, ...], suffix: tuple[str, ...]) -> bool:
    return len(parts) >= len(suffix) and parts[len(parts) - len(suffix) :] == suffix


def _run_boundary_tails(path: Path, spellings: list[tuple[str, ...]], run_id: str | None) -> list[tuple[str, ...]]:
    """Every store tail from `runs/<id>` on at a possible store/run boundary of the receipt (step 2 of
    resolve_recorded_store_path), outermost first; empty when it has none. A relative receipt has at most one."""
    parts = path.parts
    if not path.is_absolute():
        for spelling in spellings:
            width = len(spelling)
            if parts[:width] == spelling and len(parts) > width + 1 and parts[width] == "runs":
                return [parts[width:]]
        return [parts] if run_id is not None and parts[:2] == ("runs", run_id) else []
    boundaries = [
        index
        for index in range(1, len(parts) - 1)
        if parts[index] == "runs"
        and (
            any(_ends_with(parts[:index], spelling) for spelling in spellings)
            or (run_id is not None and parts[index + 1] == run_id)
        )
    ]
    return [parts[index:] for index in boundaries]


def _run_spelling(tail: tuple[str, ...], *, store_root: Path, run_dir: Path | None) -> Path:
    """Today's spelling of a `runs/<id>/...` tail (symlinks kept): inside the owning run directory when it names that
    run."""
    if run_dir is not None and tail[1] == run_dir.name:
        return run_dir / Path(*tail[2:])
    return store_root / Path(*tail)


def _store_tail(path: Path, spellings: list[tuple[str, ...]], *, store_root: Path) -> tuple[str, ...] | None:
    """The store tail after a store spelling (step 3 of resolve_recorded_store_path), or None when there is none."""
    parts = path.parts
    nested = store_root.name != DEFAULT_STORE_ROOT and store_root.parent.name == DEFAULT_STORE_ROOT
    tails: list[tuple[str, ...]] = []
    for spelling in spellings:
        width = len(spelling)
        ends = range(width, len(parts) + 1) if path.is_absolute() else (width,)
        for end in ends:
            if parts[end - width : end] != spelling:
                continue
            tail = parts[end:]
            if spelling == (DEFAULT_STORE_ROOT,) and nested and tail[:1] == (store_root.name,):
                tail = tail[1:]
            if tail not in tails:
                tails.append(tail)
    if len(tails) > 1:
        raise RecordedPathAmbiguousError(f"recorded_store_path_ambiguous:{path}")
    return tails[0] if tails else None


def _owning_run_dir(relative_to: Path, *, store_root: Path, root: Path) -> Path | None:
    """`relative_to` when it is a run directory of this store (`<store>/runs/<run_id>`), else None."""
    for candidate in (relative_to, relative_to.resolve()):
        if candidate.parent in (store_root / "runs", root / "runs") and candidate.name:
            return candidate
    return None


def load_workspace_profile(workspace_root: str | Path = ".") -> dict[str, str]:
    """Load relative research paths; unconfigured workspaces retain public defaults."""
    research = _read_profile(workspace_root).get("research", {})
    if not isinstance(research, dict) or set(research) - DEFAULT_RESEARCH_PATHS.keys():
        raise ValueError("workspace_research_profile_invalid")
    profile = DEFAULT_RESEARCH_PATHS | research
    for name, value in profile.items():
        profile[name] = _validate_relative(value, f"research.{name}")
    if not Path(profile["root"]).parts:
        raise ValueError("workspace_research_root_invalid")
    return profile


def resolve_research_paths(workspace_root: str | Path = ".") -> ResearchPaths:
    """Resolve the profile relative to its workspace, including shared research symlinks."""
    workspace = Path(workspace_root).expanduser().resolve()
    profile = load_workspace_profile(workspace)
    root = (workspace / profile["root"]).resolve()
    return ResearchPaths(
        root=root,
        current=root / profile["current"],
        findings=root / profile["findings"],
        calibration=root / profile["calibration"],
        ideas=root / profile["ideas"],
        projects=root / profile["projects"],
        reports=root / profile["reports"],
    )
