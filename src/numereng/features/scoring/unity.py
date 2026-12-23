"""Official Classic Unity scoring over complete dates, without model fitting.

Rejects what the official functions cannot score: constant predictions, metrics whose neutralized
residual is exactly zero (unity_metric_undefined) or can be neither certified nonzero nor proven zero
(unity_metric_unresolved), colliding metric keys, requested populations or fingerprints that differ
from the scored rows, and sources whose bytes change during the request. Hashes, schema checks and
every Parquet read of one request decode the same request-owned image of each source (unity_sources).

USAGE: score_unity_predictions(predictions_path=path, pred_cols=["prediction"], data_root=root)
"""

from __future__ import annotations

import errno
import hashlib
import math
import os
import re
import stat
import tempfile
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq
from numerai_tools.signals import churn as official_churn
from numerai_tools.signals import neutral_churn_penalty

from numereng.config.datasets import UNITY_PRIMARY_METRIC, is_unity, scoring_contract
from numereng.config.workspace import resolve_runtime_path
from numereng.features.holdout import EraFilter, population_fingerprint
from numereng.features.scoring._fastops import (
    DesignProjector,
    center_target_for_mmc_like,
    gaussianize_centered_rank_vector,
    pearson_corr_1d,
    spearman_corr_1d,
)
from numereng.features.scoring.dated import (
    KEYS,
    DatedSliceReader,
    DateSlice,
    dated_index,
    iter_date_slices,
)
from numereng.features.scoring.exact_spectrum import NONZERO, RESOURCE, TIE, ZERO
from numereng.features.scoring.models import FrozenSource
from numereng.features.scoring.unity_sources import (
    IDENTITY_ERRNOS,
    SourceScope,
    anchored,
    outside_request,
    parquet_source,
    pin_alias,
    pinned_source,
    require_frozen,
    scorer_scope,
    source_key,
)
from numereng.features.training.errors import TrainingDataError, TrainingError

# --------------------------------------------------------------------------- #
# Inputs and provenance
# --------------------------------------------------------------------------- #

UNITY_TARGET = "target_jupiter_60"
UNITY_BENCHMARK = "lgbm_jupiter_60"
NEUTRAL_CHURN_LOOKBACK = 5
NEUTRAL_CHURN_THRESHOLD = 0.1
NEUTRAL_CHURN_SCALING = 10.0
_pc: Any = cast(Any, _pc_mod)


def fingerprint(path: Path) -> dict[str, object]:
    """Identify the exact bytes scored, including official neutralizer inputs (inside a request, the pinned bytes;
    an unpinned path there fails closed)."""
    pinned = pinned_source(path)
    if pinned is not None:
        return pinned.fingerprint()
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise TrainingDataError(f"unity_source_changed:{path}")
    return {"path": str(path.resolve()), "sha256": digest, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def unity_version_root(data_root: Path, data_version: str) -> Path:
    """Resolve the dataset version directory through the workspace profile exactly once, like Classic scoring
    (resolve_runtime_path is idempotent, so an already-resolved store root, including a nested one, is kept)."""
    return resolve_runtime_path(data_root) / data_version


def _sources(root: Path, suffix: str) -> tuple[Path, ...]:
    """The official split files of one role that discovery cannot rule out: a regular file, or a name whose status
    cannot be read now (an unsearchable directory: availability unknown). Only an absent name, a non-directory
    ancestor or a link loop is ruled out. An undecidable candidate is judged only where it is applicable: one the
    request's splits prune is never opened, and an applicable one the request cannot read is refused when it is
    acquired (`unity_source_unreadable:<path>`, pin_sources), never a raw error of an unused split."""
    return tuple(path for split in ("train", "validation") if _discoverable(path := root / f"{split}{suffix}.parquet"))


def _discoverable(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError as exc:
        return exc.errno not in IDENTITY_ERRNOS


def unity_benchmark_paths(root: Path, path: Path | None, column: str) -> tuple[Path, ...]:
    """Use both official splits when a config names either supplied benchmark."""
    return official_benchmark_selection(root, path, column)[0]


@dataclass(frozen=True)
class OfficialMatch:
    """The official split file a supplied benchmark spelling matched, as it was AT SELECTION: the official name, the
    file both names resolved to then, and that file's (device, inode). An explicit expansion is affirmative only with
    that identity: a match whose status cannot be read is refused at selection (official_benchmark_selection), never
    vouched for by its pathname."""

    path: Path
    resolved: str
    file: tuple[int, int]

    def require_acquired(self, held: object) -> None:
        """The pin of the official name (holding the caller's spelling: pin_alias) must be the very file the match
        was decided on: a retarget of both names to another file between selection and acquisition is a change
        (`unity_source_changed:<official name>`), whether or not that split is read."""
        resolved = getattr(held, "resolved", None)
        status = getattr(held, "stat", None)
        file = (status.st_dev, status.st_ino) if status is not None else None
        if resolved != self.resolved or file != self.file:
            raise TrainingDataError(f"unity_source_changed:{self.path}")


def official_benchmark_selection(
    root: Path, path: Path | None, column: str, *, scope: SourceScope | None = None
) -> tuple[tuple[Path, ...], OfficialMatch | None]:
    """unity_benchmark_paths, with the official split file a supplied spelling matched when that match expanded it to
    the official splits (None when nothing was supplied or it was not expanded). Only a supplied spelling of an
    official split file read in the official benchmark column expands, whatever the spelling (that split's own name
    included); any other supplied file is the one file read, in its own column, whatever its name. The match records
    the file it was decided on (OfficialMatch); after an expansion the caller's name and the official name must both
    still name THAT file for as long as the request runs, whether or not that split is read (pin_alias, then
    OfficialMatch.require_acquired).

    The match is affirmative only for the file the SUPPLIED spelling names: that file is acquired first, through the
    supplied spelling itself (_selected_file: pinned into the scorer's request `scope`, whose descriptor and image are
    held until it returns, or stat'ed through the spelling outside one), then the two names are compared by the file
    the kernel would reach (_identity_now: no `..` collapsed past a component that was not verified, at most
    _MAX_LINK_HOPS links), and the official name must still name the acquired file (`unity_source_changed:<supplied
    path>` otherwise), so a match never vouches for a file the caller did not name, such as a replacement installed at
    the official name while the caller's name moved away. A supplied spelling that names no file now (absent, a
    non-directory ancestor, a link loop) matches nothing and is the one file read (refused where it is read); one
    that names a file this process may not read is refused typed at selection, `unity_source_unreadable:<supplied
    path>`, before anything else is read. Implicit discovery (nothing supplied) stays deferred: an undecidable unused
    split is judged only where it is applicable."""
    official = _sources(root, "_benchmark_models")
    if path is None:
        return official, None
    if column != UNITY_BENCHMARK:
        return (path,), None
    selected = _selected_file(path, scope)
    if selected is None:
        return (path,), None
    resolved = _identity_now(path)
    matched = (
        next((split for split in official if _identity_now(split) == resolved), None) if resolved is not None else None
    )
    if matched is None or resolved is None:
        return (path,), None
    try:
        status = os.stat(matched)
    except OSError as exc:
        if exc.errno in IDENTITY_ERRNOS:  # the match stopped naming a file while it was being decided
            raise TrainingDataError(f"unity_source_changed:{path}") from exc
        raise TrainingDataError(f"unity_source_unreadable:{path}") from exc
    if (status.st_dev, status.st_ino) != selected:  # the official name no longer names the file the caller named
        raise TrainingDataError(f"unity_source_changed:{path}")
    return official, OfficialMatch(matched, resolved, selected)


def _selected_file(path: Path, scope: SourceScope | None) -> tuple[int, int] | None:
    """The (device, inode) of the file a supplied benchmark spelling names now, acquired through that spelling: pinned
    into `scope` (the descriptor and image every later read and the final sweep use), or stat'ed through the spelling
    outside a request. None when it names no file now (an identity errno: absent, a non-directory ancestor, a link
    loop); any other failure to acquire it (an unsearchable directory, an unreadable file) is a typed refusal."""
    try:
        status = scope.pin(path).stat if scope is not None else os.stat(path)
    except OSError as exc:
        if exc.errno in IDENTITY_ERRNOS:
            return None
        raise TrainingDataError(f"unity_source_unreadable:{path}") from exc
    return status.st_dev, status.st_ino


def require_frozen_inventory(
    inventory: Sequence[FrozenSource],
    acquired: Mapping[str, Sequence[str]],
    *,
    explicit_labels: bool,
    splits: set[str | None],
) -> None:
    """Every applicable frozen source must be among the files this request ACQUIRED in its frozen role, whether or not
    discovery found it on disk. `acquired` is, per role read, the resolved identity of each pinned image (the very set
    every digest and column check of the request uses), never a live re-resolution of a caller path: a name
    retargeted before acquisition is judged by the file actually read. `splits` is the official split of each scored
    label file's acquired identity (None for any other file). Roles the scorer never reads (benchmark metadata, the
    feature catalog) and non-official label files (a Classic `full.parquet`) are not applicable; neither is a frozen
    split outside the scored label splits. `inventory` is frozen_identities' resolved inventory: its shapes, splits
    and counts are already checked, so no entry reaches this applicability test with a split its resolved file does
    not carry."""
    official = bool(splits) and splits <= {"train", "validation"}
    consumed = {role: set(group) for role, group in acquired.items()}
    for entry in inventory:
        if entry.role not in consumed:
            continue
        if entry.role == "labels":
            applicable = entry.split is not None and (not explicit_labels or entry.split in splits)
        else:
            applicable = entry.split is None or not official or entry.split in splits
        if applicable and entry.path not in consumed[entry.role]:
            raise TrainingDataError(f"unity_frozen_source_missing:{entry.role}:{entry.path}")


def frozen_identities(
    frozen_sources: Mapping[str, str] | None,
    frozen_inventory: Sequence[FrozenSource] | None,
    *,
    root: Path,
    cwd: Path,
    canonical: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[dict[str, str] | None, tuple[FrozenSource, ...] | None]:
    """The one resolved path -> sha256 map a request is held to, from every identity its caller supplied, and the
    inventory with every entry's path replaced by the file it resolves to now (the identity every digest, role and
    column check of the request then uses). `root` is the request's dataset version root and `cwd` the working
    directory its entry captured (a relative spelling is anchored there once, as every caller spelling is).

    Each inventory entry carries its own digest, so the inventory is a complete identity on its own: alone it IS the
    map. One file may serve several roles, under one spelling or several, but has one byte string, so its entries must
    agree; so must two map keys naming one file. With both, every inventory entry must name a mapped file with the same
    digest; the map may name more (files no role inventory lists, which then cannot be read in a role). Any
    disagreement is a corrupt identity, refused before any read (`unity_frozen_identity_conflict:<resolved path>`),
    rather than one representation or spelling silently winning; so is one existing file reached by two resolved paths
    (hardlinks) with two digests.

    The inventory's semantics are checked first, before any source is read, as the saved parser checks a recorded one
    (`unity_frozen_inventory_invalid` otherwise). Every entry is a FrozenSource with a role a Unity request knows
    (UNITY_ROLE_SPLITS), a non-empty path, a producer digest (64 lowercase hex) and no Classic target association. Only
    a benchmark and a meta-model read a column: theirs is None (documented legacy: not recorded, proves no stronger
    claim) or non-empty, every other role's is None. The split is the one the file's RESOLVED identity under the
    version root gives, the producer's rule (agentic_research boundary `_scoring_source_inventory`, the saved parser
    `_recorded_inventory`): `<split>.parquet`, `<split>_neutralizer.parquet` and `<split>_benchmark_models.parquet`
    under `root`, followed through symlinks and resolved whether or not the official file exists today, give that
    split; any other file gives None, whatever its base name (a configured benchmark elsewhere named
    `validation_benchmark_models.parquet` serves every split). A neutralizer is always an official split; a
    meta-model, the benchmark metadata and the feature catalog serve every split, and the feature catalog is the
    version root's `features.json`. So no split can make a required role inapplicable. A file that BOTH official splits
    of its role resolve to (a coalesced layout: one combined file behind both official names) has no single split, so
    an entry naming it is refused (`unity_frozen_split_ambiguous:<role>:<path>`) rather than given whichever split a
    map happened to keep. A meta-model, benchmark metadata
    and feature catalog are each named at most once. No (role, file) is named twice, so an alias spelling of one file
    is a repeat (`unity_frozen_inventory_duplicate:<role>:<path>`), identical or not, and which entry decides a role's
    column never depends on their order. One file in several distinct roles stays valid. `canonical` is the request's
    one official_split_identities snapshot (computed here when not given)."""
    if frozen_inventory is None:
        return (_one_digest_per_file(_resolved_map(frozen_sources, cwd)) if frozen_sources is not None else None), None
    canonical = {
        **(canonical if canonical is not None else official_split_identities(root)),
        "feature_catalog": {_resolved_or_spelling(root / "features.json"): ""},
    }
    resolved: list[FrozenSource] = []
    named: set[tuple[str, str]] = set()
    for entry in frozen_inventory:
        identity = _inventory_identity(entry, canonical, cwd)
        if (entry.role, identity) in named:
            raise TrainingDataError(f"unity_frozen_inventory_duplicate:{entry.role}:{entry.path}")
        named.add((entry.role, identity))
        resolved.append(replace(entry, path=identity))
    if any(sum(entry.role == role for entry in resolved) > 1 for role in _SINGLETON_ROLES):
        raise TrainingDataError("unity_frozen_inventory_invalid")
    derived: dict[str, str] = {}
    for entry in resolved:
        if derived.setdefault(entry.path, entry.sha256) != entry.sha256:
            raise TrainingDataError(f"unity_frozen_identity_conflict:{entry.path}")
    if frozen_sources is None:
        return _one_digest_per_file(derived), tuple(resolved)
    mapped = _resolved_map(frozen_sources, cwd)
    for path, digest in derived.items():
        if mapped.get(path) != digest:
            raise TrainingDataError(f"unity_frozen_identity_conflict:{path}")
    return _one_digest_per_file(mapped), tuple(resolved)


# The roles a Unity request's inventory may name, each with the splits it can carry (None: serves every split); the
# canonical file-name suffix of an official split for the roles that have one; the roles that read a column; and the
# roles a freeze names at most once.
UNITY_ROLE_SPLITS: dict[str, frozenset[str | None]] = {
    "labels": frozenset({None, "train", "validation"}),
    "neutralizer": frozenset({"train", "validation"}),
    "benchmark": frozenset({None, "train", "validation"}),
    "meta_model": frozenset({None}),
    "benchmark_metadata": frozenset({None}),
    "feature_catalog": frozenset({None}),
}
_SPLIT_SUFFIXES = {"labels": "", "neutralizer": "_neutralizer", "benchmark": "_benchmark_models"}
_COLUMN_ROLES = frozenset({"benchmark", "meta_model"})
_SINGLETON_ROLES = ("meta_model", "benchmark_metadata", "feature_catalog")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


SPLIT_AMBIGUOUS = "train+validation"  # official_split_identities: one file behind both official splits of a role


def _resolved_or_spelling(path: str | Path) -> str:
    """The file `path` resolves to now (_identity_now); a name that cannot be resolved (a link loop, the hop cap, or
    a `..` after a component that is not a directory) names no file and keeps its own name under its resolved
    directory (resolved the same way), else its absolute spelling (no `..` collapsed), so it never equals another
    source's resolved identity and every unresolvable name is judged by one spelling: official names, map keys and
    inventory paths. A raw spelling keeps its own requirements (_components): a name ending in `/`, `/.` or `/..`
    is no file name to re-attach to a directory, so it keeps its whole spelling. A spelling the kernel refuses as a
    whole (_named: over-long, or more links than one kernel lookup follows) keeps its raw absolute spelling VERBATIM:
    re-attaching its last name to its directory, or dropping its no-op components, would spell the very file the
    kernel refuses to reach through it."""
    identity, refused = _named(path)
    if identity is not None:
        return identity
    if refused:
        return _absolute(path)
    parts = _components(_absolute(path))
    if parts and parts[-1] not in _MARKERS:
        directory = _identity_now(_joined(_ROOT, parts[:-1]))
        if directory is not None:
            return _joined(Path(directory), parts[-1:])
    return _joined(_ROOT, parts)


def source_identity(path: str | Path, cwd: Path | None = None) -> str:
    """The one kernel-faithful identity of a recorded or caller spelling (a frozen map key, an inventory path, a saved
    evaluation's recorded name): `~` expanded and a relative spelling anchored to `cwd` (the process working
    directory when None) WITHOUT any lexical normalization, then resolved as the kernel would (_resolved_or_spelling).
    `absent/../x`, `features.json/../x`, `gate/../x` behind an unsearchable `gate`, and `file/` or `file/.` name no
    file and are never the file `x` or `file` (a traversable `good/../x` is `x`)."""
    text = os.path.expanduser(os.fspath(path))
    if not text.startswith("/"):
        text = os.path.join(os.fspath(cwd) if cwd is not None else os.getcwd(), text)
    return _resolved_or_spelling(text)


_MAX_LINK_HOPS = 64  # above every platform's symlink resolution limit (Linux 40, macOS 32)
_ROOT = Path("/")


@cache
def _kernel_link_limit() -> int:
    """How many symbolic links ONE kernel lookup follows here (MAXSYMLINKS: 32 on macOS, 40 on Linux), measured once
    on the running kernel rather than assumed. Both kernels count every link one lookup follows in one total, a final
    component's link, a directory component's link and a link restarting at the root alike. In a private temporary
    directory, a chain of n relative links ending at a directory, looked up through a descriptor of that directory (no
    other link in the spelling), resolves for every n up to the limit and fails with ELOOP beyond it. Capped at
    _MAX_LINK_HOPS, the most links any witness reads. 0 when it cannot be measured (no temporary directory or no
    links), so that no name past an unread link is credited (_link_chain fails closed)."""
    try:
        with tempfile.TemporaryDirectory(prefix="numereng-link-limit-") as temp:
            base = os.open(temp, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                os.mkdir("0", dir_fd=base)
                for count in range(1, _MAX_LINK_HOPS + 1):
                    os.symlink(str(count - 1), str(count), dir_fd=base)
                for count in range(1, _MAX_LINK_HOPS + 1):
                    try:
                        os.stat(str(count), dir_fd=base)
                    except OSError as exc:
                        if exc.errno == errno.ELOOP:
                            return count - 1
                        raise
            finally:
                os.close(base)
    except OSError:
        return 0
    return _MAX_LINK_HOPS


_MARKERS = frozenset({"", ".", ".."})  # the components that carry a requirement of their own (_components)


def _absolute(path: str | Path) -> str:
    """The raw absolute spelling of `path` (relative to the process working directory, as the kernel reads it)."""
    text = os.fspath(path)
    return text if text.startswith("/") else os.path.join(os.getcwd(), text)


def _components(text: str) -> tuple[str, ...]:
    """The components of a raw spelling (a caller or recorded path, or a link's text) exactly as the kernel reads
    them, never as a lexical Path does: repeated slashes are one separator and a `.` followed by another component is
    a no-op (that component's lookup searches the same directory), but `..` is kept, and so are the two endings that
    carry a requirement of their own: a final `.` (the directory itself: it must be searchable) and a trailing slash,
    kept as a final "" (the name must be a directory). `regularfile/` and `regularfile/.` name nothing (ENOTDIR)."""
    pieces = [piece for piece in text.split("/") if piece]
    parts = [piece for index, piece in enumerate(pieces) if piece != "." or index == len(pieces) - 1]
    if text.endswith("/") and parts and parts[-1] not in _MARKERS:
        parts.append("")
    return tuple(parts)


def _joined(directory: Path, parts: Sequence[str]) -> str:
    """A spelling built from a physical directory and raw components, every requirement kept (`x/`, `x/.`, `x/..`)."""
    return os.path.join(str(directory), *parts) if parts else str(directory)


@dataclass
class _Walk:
    """One witness's shared state: the ONE remaining count of link reads (budget[0]; -1 once a link was met with none
    left), the evidence of every directory entry it relied on (_inspect), and the (device, inode) of every physical
    directory it verified, by spelling. Every component is inspected through a descriptor of exactly that verified
    directory object (_held), never by a fresh lookup of its path."""

    budget: list[int]
    evidence: _Evidence
    directories: dict[str, tuple[int, int]]


def _walk(budget: list[int], evidence: _Evidence | None = None) -> _Walk:
    """A witness's state, its root verified."""
    root = os.lstat(_ROOT)
    return _Walk(budget, [] if evidence is None else evidence, {str(_ROOT): (root.st_dev, root.st_ino)})


# A descriptor of a directory that needs only search permission (macOS O_SEARCH, Linux O_PATH), else read permission.
_DIRECTORY_OPEN = (getattr(os, "O_SEARCH", 0) or getattr(os, "O_PATH", 0)) | os.O_DIRECTORY | os.O_CLOEXEC
# Recorded for a directory that is no longer the object the walk verified at its spelling: matches no observation, so
# the walk's evidence never revalidates (_unchanged) and its conclusion is refused.
_REPLACED = (-1, -1, -1, -1)


@contextmanager
def _held(walk: _Walk, directory: Path) -> Iterator[tuple[int, os.stat_result]]:
    """A descriptor of the directory object the walk verified at `directory` (device and inode as the walk first
    examined it, or the root), and that object's status read through it, so that what is inspected in it next
    (_inspect, _step) is read from that very object, whatever its spelling names meanwhile: a parent renamed away,
    another directory put at its name for one lookup, then restored, is never read through. The status is taken
    before anything is read in it (its change time is the coexistence witness of _unchanged). A directory the
    kernel may not search raises PermissionError (the walk stops there, as the kernel's lookup would); one that cannot
    be opened otherwise, or is no longer the verified object, is recorded as replaced (_REPLACED) and raises OSError."""
    try:
        descriptor = os.open(directory, _DIRECTORY_OPEN)
    except PermissionError:
        raise
    except OSError:
        walk.evidence.append((str(directory), _REPLACED, None))
        raise
    try:
        held = os.fstat(descriptor)
        if (held.st_dev, held.st_ino) != walk.directories.get(str(directory)):
            walk.evidence.append((str(directory), _REPLACED, None))
            raise OSError(errno.ESTALE, "directory replaced during the walk", str(directory))
        yield descriptor, held
    finally:
        os.close(descriptor)


def _inspect(walk: _Walk, directory: Path, name: str, *, read: bool) -> tuple[os.stat_result, str | None]:
    """lstat `name` in the verified `directory` and, when it is a symlink and `read`, read its text: both through ONE
    descriptor of that directory object (_held), so the link examined is the link read. Raises as lstat or readlink
    does (OSError from _held for an unsearchable or replaced directory). Records what the walk relies on: the entry
    (_observed: its device, inode, mode and change time; a name found absent as absent) with the (device, inode,
    change time) of the directory it was read in, taken just before (_unchanged), and the identity of a directory."""
    path = str(directory / name)
    with _held(walk, directory) as (descriptor, parent):
        witness = (parent.st_dev, parent.st_ino, parent.st_ctime_ns)
        try:
            status = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            walk.evidence.append((path, None, witness))
            raise
        walk.evidence.append((path, _observed(status), witness))
        if stat.S_ISDIR(status.st_mode):
            walk.directories[path] = (status.st_dev, status.st_ino)
        text = os.readlink(name, dir_fd=descriptor) if read and stat.S_ISLNK(status.st_mode) else None
    return status, text


def _step(walk: _Walk, directory: Path, part: str) -> Path | None:
    """The directory a `.` or `..` names in the verified `directory`, when the kernel may look it up there (that needs
    search permission on the directory, which its own lstat never proves: `gate/..` behind an unsearchable `gate` is
    EACCES), looked up through the descriptor of that object (_held): the directory itself, or its real parent, which
    must be the object the walk verified at the directory's lexical parent (a physical directory's lexical parent is
    its real parent unless it moved: then it is recorded as replaced). None when it cannot be applied."""
    try:
        with _held(walk, directory) as (descriptor, _):
            status = os.stat(part, dir_fd=descriptor, follow_symlinks=False)
    except OSError:
        return None
    if part == ".":
        return directory
    if (status.st_dev, status.st_ino) != walk.directories.get(str(directory.parent)):
        walk.evidence.append((str(directory.parent), _REPLACED, None))
        return None
    return directory.parent


def _start(directory: Path, text: str) -> tuple[Path, tuple[str, ...]]:
    """Where a link's raw text is walked from (the root for an absolute text, else the directory holding the link)
    and its raw components."""
    return (_ROOT if text.startswith("/") else directory), _components(text)


def _physical(base: Path, parts: Sequence[str], walk: _Walk, *, last: bool) -> tuple[Path, tuple[str, ...]]:
    """Walk raw path components (_components) from `base`, a physical directory (no link in its spelling) the walk
    verified, as the kernel would: every link among the directory components is read and followed (relative to the
    directory holding it) with its raw text, a `.` or `..` is applied only to a physical directory the kernel may
    search (_step), and a trailing "" (a trailing slash) is met only by a directory. Each component is inspected, and
    each link read, through a descriptor of the very directory object the walk verified at its spelling (_inspect),
    so a parent renamed away and replaced for one lookup is never read through. `last` also follows the final
    component as a directory. Returns the deepest physical directory reached and the components still to apply to it:
    the final name alone (or nothing with `last`) when every directory was verified; otherwise the component that
    could not be followed (a link loop, a missing, unsearchable or non-directory component, the link budget, a
    directory replaced under the walk) and every one after it, kept literally (no `..` is collapsed past a component
    that was not verified). `walk.budget` is the ONE remaining count of links the whole witness may read (shared by
    every walk of it); a link met with none left sets it to -1: the walk stopped at the cap, so nothing beyond the
    links already read is witnessed. `walk.evidence` receives every directory entry the walk relied on, as first
    examined, for _unchanged to revalidate."""
    current, remaining = base, list(parts)
    while remaining and (last or len(remaining) > 1 or remaining[0] == ""):
        part = remaining[0]
        if part == "":  # a trailing slash after a component already followed as a directory
            remaining = remaining[1:]
            continue
        if part in (".", ".."):
            step = _step(walk, current, part)
            if step is None:
                break
            current, remaining = step, remaining[1:]
            continue
        try:
            status, text = _inspect(walk, current, part, read=walk.budget[0] > 0)
        except OSError:
            break
        if stat.S_ISLNK(status.st_mode):
            if text is None:  # a link met with no budget left
                walk.budget[0] = -1
                break
            walk.budget[0] -= 1
            start, components = _start(current, text)
            target, unresolved = _physical(start, components, walk, last=True)
            if unresolved:  # verified as far as the link's own target goes, literal from there on
                return target, (*unresolved, *remaining[1:])
            current, remaining = target, remaining[1:]
            continue
        if not stat.S_ISDIR(status.st_mode):
            break
        current, remaining = current / part, remaining[1:]
    return current, tuple(remaining)


def _literal(directory: Path, text: str) -> str | None:
    """The name a link's raw text spells literally from `directory`, the physical directory holding the link: its
    leading `..` components are applied to that directory (exact: a physical directory's lexical parent is its real
    parent, and every ancestor of it was searched to read the link), every other component kept as written (a final
    `/` or `/.` included), whatever it names now. None when a `..` follows a named component, whose meaning depends
    on what that component has become."""
    base, parts = _start(directory, text)
    ups = next((index for index, part in enumerate(parts) if part != ".."), len(parts))
    if ".." in parts[ups:]:
        return None
    for _ in range(ups):
        base = base.parent
    return _joined(base, parts[ups:])


def _kernel_walk(
    path: str | Path, budget: list[int], evidence: _Evidence | None = None
) -> tuple[Path, tuple[str, ...], bool]:
    """Resolve `path` (its raw spelling), its final component included, as the kernel would, reading at most
    `budget` links (shared): returns (directory, rest, complete). Complete: every directory was verified and the
    terminal is a name in it that is not a link (present, or absent: the documented missing terminal) or the
    directory itself (rest empty: a final `.`, `..` or `/` the kernel may apply). Otherwise the walk stopped at a
    component it could not follow (a missing, non-directory or unsearchable directory component, an unsearchable
    directory under a final `.` or `..`, an unexaminable terminal, a link loop or the link budget, which _physical
    marks -1, or a directory replaced under the walk) and `rest` keeps the components left literally, with no `..`
    collapsed past the component that stopped it. `evidence` (when given) receives every directory entry the walk
    relied on (_inspect), an absent terminal included; the terminal, like every component, is inspected and read
    through a descriptor of the directory object the walk verified (_held)."""
    walk = _walk(budget, evidence)
    directory, rest = _physical(_ROOT, _components(_absolute(path)), walk, last=False)
    while len(rest) == 1:
        if rest[0] in (".", ".."):  # the directory itself or its real parent, when the kernel may search it
            step = _step(walk, directory, rest[0])
            return (directory, rest, False) if step is None else (step, (), True)
        try:
            status, text = _inspect(walk, directory, rest[0], read=budget[0] > 0)
        except FileNotFoundError:
            return directory, rest, True
        except OSError:
            return directory, rest, False
        if not stat.S_ISLNK(status.st_mode):
            return directory, rest, True
        if text is None:  # a link met with no budget left
            budget[0] = -1
            return directory, rest, False
        budget[0] -= 1
        start, components = _start(directory, text)
        directory, rest = _physical(start, components, walk, last=False)
    return directory, rest, not rest


def _link_chain(path: Path) -> tuple[str, ...]:
    """The spellings of `path` and of every name each of its symlinks verifiably names, in order, until the chain
    ends at a name that is not a symlink, returns to a spelling it already visited (a cycle) or reaches the hop cap.
    The cap is ONE budget of _MAX_LINK_HOPS link reads for the whole chain: the walk of the name's own directories,
    every terminal link read and every walk of a link's text all draw on it, and once it is exhausted the chain keeps
    only the spellings already witnessed (a walk cut short by the cap adds nothing).

    Each name is spelled by _physical: its physical directory and its own name, or, where a directory component
    cannot be followed now (a link loop, a missing or unsearchable directory, a `..` in an unsearchable directory,
    a non-directory before a trailing `/` or `/.`), the deepest physical directory plus the raw components left,
    literally. Reading a link witnesses two names: the link's raw text itself under the link's own physical directory
    (_literal: its leading `..` applied to that directory, the rest as written), and that text walked as far as it can
    be. A former terminal whose directory now loops is therefore still a member: `archive/sidecar.parquet` (or
    `../v/archive/sidecar.parquet`) read from a link in `v` names `v/archive/sidecar.parquet` whatever `archive` has
    become, while `archive/sidecar.parquet/` names `v/archive/sidecar.parquet/`, never the regular file. Nothing is
    guessed: a spelling whose directory was not verified is a member, but no link is read through it, so the chain
    never continues past it. Every directory entry the chain relied on is inspected, and every link read, through a
    descriptor of the directory object the walk verified (_held), and all of it is revalidated once the chain ends
    (_unchanged): a chain whose namespace changed while it was read witnesses nothing (empty).

    A walked name is a member only where the kernel's ONE lookup of the original name reaches it. Two conditions,
    both required:
    - the links the lookup follows to reach it, counted cumulatively from the original name (every directory link of
      its spelling, every final link substituted, every absolute text restarting at the root: the kernel counts them
      in one total), are at most the kernel's limit (_kernel_link_limit, measured on the running kernel; the walk reads
      exactly the links the lookup follows, in its order, so the walk's reads ARE that count). 44 final links, or 20
      final and 22 directory links, before `archive/sidecar.parquet` exceed macOS's 32 and Linux's 40: the kernel
      fails with ELOOP upstream of the sidecar, so neither it nor anything after it is a member, whatever the sidecar
      is (regular, a loop, absent);
    - the kernel reaches its directory through the ACCUMULATED ORIGINAL SPELLING (_reached): the name itself, then each
      link's text substituted for the link as the kernel substitutes it (an absolute text replaces the spelling; a
      relative one replaces its last component).
    The literal of a link the chain read is a member when the lookup follows that link within the limit (it then
    looks the literal's name up), so a genuine short official link's former terminal whose directory now loops (the
    existing short-cycle deferral) stays a member. _MAX_LINK_HOPS stays the independent cap on work, never the
    criterion of membership."""
    chain: list[str] = []
    visited: set[str] = set()  # the walked names (a revisit is a cycle: the chain ends)
    budget = [_MAX_LINK_HOPS]  # the one budget of every link read below
    limit = _kernel_link_limit()

    def followed() -> int:  # the links the original name's one lookup has followed so far (every read above)
        return _MAX_LINK_HOPS - budget[0]

    walk = _walk(budget)
    spelled = _absolute(path)  # the accumulated original spelling (_reached)
    directory, rest = _physical(_ROOT, _components(spelled), walk, last=False)
    while budget[0] >= 0:  # a walk the cap cut short witnessed nothing new
        spelling = _joined(directory, rest)
        if spelling in visited or followed() > limit or not _reached(walk, spelled, directory, rest):
            break
        visited.add(spelling)
        if spelling not in chain:
            chain.append(spelling)
        if len(rest) != 1 or rest[0] in _MARKERS or budget[0] == 0:
            break
        try:
            _, text = _inspect(walk, directory, rest[0], read=True)
        except OSError:  # absent, or unreadable as a symlink: the chain ends here
            break
        if text is None:
            break  # not a symlink: the chain ends here
        budget[0] -= 1
        if followed() > limit:  # the lookup fails with ELOOP on this link: it names nothing beyond it
            break
        literal = _literal(directory, text)  # the name the link spells, literally, under its own physical directory
        if literal is not None and literal not in chain:
            chain.append(literal)
        spelled = text if text.startswith("/") else os.path.join(os.path.dirname(spelled), text)
        start, parts = _start(directory, text)
        directory, rest = _physical(start, parts, walk, last=False)
    return tuple(chain) if _unchanged(walk.evidence) else ()


def _reached(walk: _Walk, spelled: str, directory: Path, rest: Sequence[str]) -> bool:
    """Whether a walked name (`directory` and the raw components `rest` left to it) is one the accumulated original
    spelling `spelled` reaches as the kernel would: `rest` must be the spelling's own last components, and the
    kernel's single lookup of the components before them must reach the very directory the walk verified (device and
    inode). A kernel that refuses that prefix (ELOOP: more links than one lookup follows; ENAMETOOLONG) or reaches
    another directory, and a stop inside a link's own text (whose remaining components are not the spelling's),
    grant nothing."""
    parts = _components(spelled)
    cut = len(parts) - len(rest)
    if cut < 0 or parts[cut:] != tuple(rest):
        return False
    try:
        reached = os.stat(_joined(_ROOT, parts[:cut]))
    except OSError:
        return False
    return (reached.st_dev, reached.st_ino) == walk.directories.get(str(directory))


def official_split_identities(root: Path) -> dict[str, dict[str, str]]:
    """The one rule every producer and consumer uses to give a Unity source file its split: per split-carrying role
    (labels, neutralizer, benchmark), the file each official split's canonical name under the version root
    (`<split>.parquet`, `<split>_neutralizer.parquet`, `<split>_benchmark_models.parquet`) resolves to now, present or
    not, -> that split. A file both official splits of one role resolve to (a coalesced layout) maps to
    SPLIT_AMBIGUOUS, whatever order the splits are visited in: it carries no single split, and a split-dependent
    obligation recorded for it can be neither proved nor dropped, so producers and consumers refuse it.

    An official name that cannot be resolved (a link cycle somewhere along its links) names no file: every spelling
    on its chain of links (_link_chain: the name itself and each link it verifiably reaches, the last of them a
    former terminal file that now loops) carries that split instead. An entry frozen for that split at any name on the
    chain is still that split's (unavailable: refused only where it is required, never malformed), an unused one never
    blocks a request, and a file another split's name resolves to keeps that other split (a conflict stays one)."""
    identities: dict[str, dict[str, str]] = {}
    for role, suffix in _SPLIT_SUFFIXES.items():
        splits: dict[str, str] = {}
        for split in ("train", "validation"):
            name = root / f"{split}{suffix}.parquet"
            resolved, refused = _named(name)
            # A name the kernel refuses as a whole reaches no file, so no file its walk would reach carries the split:
            # only the name itself does (as source_identity spells it). A genuinely unavailable former terminal (a
            # walk that cannot finish: a loop, the link budget) keeps its bounded chain witness (_link_chain).
            if resolved is not None:
                members: tuple[str, ...] = (resolved,)
            elif refused:
                members = (_absolute(name),)
            else:
                members = _link_chain(name) or (str(name.absolute()),)
            for identity in members:
                splits[identity] = SPLIT_AMBIGUOUS if identity in splits else split
        identities[role] = splits
    return identities


def label_split(canonical: Mapping[str, Mapping[str, str]], identity: str | None) -> str | None:
    """The official split of a label file by its resolved identity (official_split_identities), None for any other
    file, an unresolvable name or a coalesced one: never by the caller's spelling, so an alias of the train labels is
    the train labels and an official base name elsewhere is not."""
    split = canonical["labels"].get(identity) if identity is not None else None
    return split if split in ("train", "validation") else None


def _identity_now(path: str | Path) -> str | None:
    """The file `path` (its raw spelling: _components) names now, resolved as the kernel would (_kernel_walk, at most
    _MAX_LINK_HOPS link reads), never by a non-strict resolution's lexical `..`: a `..` after a missing,
    non-directory or unsearchable component names nothing (`absent/../archive/x`, `features.json/../archive/x` and
    `gate/../archive/x` behind an unsearchable `gate` are not `archive/x`). The documented spellings of a name that
    reaches no file are kept: a missing terminal in a verified directory, and, past a component that cannot be
    followed (missing, not a directory, unsearchable), the remaining raw components literally when no `..` follows
    it (`archive/x/` and `archive/x/.` for a regular file `x` keep their ending: never the file `x`). None when the
    name cannot be resolved: a link loop, the hop cap, or a `..` past an unverified component, and when the kernel
    refuses the whole spelling (_named)."""
    return _named(path)[0]


def _named(path: str | Path) -> tuple[str | None, bool]:
    """(identity, refused): _identity_now's identity of `path`, and whether the kernel's own lookup of the WHOLE raw
    spelling refused what the component walk concluded, or the namespace the walk relied on changed under it.

    The walk (_kernel_walk) follows one component at a time, each lookup short, with its own budget of link reads, so
    it can reach a file through a spelling the kernel never resolves in one lookup: a spelling longer than the
    kernel's path limit (`ENAMETOOLONG`: 650 middle `./` components before a sidecar's name on macOS) or one that
    follows more symlinks than one kernel lookup does (`ELOOP`: 44 short links on macOS, whose limit is 32; Linux
    allows 40), while _MAX_LINK_HOPS stays above every platform's limit so that a genuine loop is told from a long
    chain. A walk's conclusion is therefore credited only when the kernel, looking the same spelling up after the
    walk, agrees:
    - an existing terminal only when stat of the whole raw spelling reaches that very file (device and inode);
    - a missing terminal (the documented witness of a file that is absent) only when the kernel also finds the name
      absent (`ENOENT`), not when it refuses the spelling itself;
    - the literal spelling of an incomplete walk (past a missing, non-directory or unsearchable component) only when
      the kernel fails as such a walk does (_WALK_STOPS: `ENOENT`, `ENOTDIR`, `EACCES`). A kernel that refuses the
      chain itself (`ELOOP`: 44 directory links before an archive that has since moved) or reaches a file the walk
      could not names nothing through that spelling, so it never borrows the name of the genuine absent file its
      walk stopped beside;
    - an unresolvable name (the link budget exhausted: a genuine loop) only when the kernel also refuses it as a loop
      (_LOOP: `ELOOP`). A budget-exhausted walk never bypasses this classification: a kernel that reaches a file, or
      fails otherwise, refuses the name, so no chain fallback (official_split_identities) is consulted for it.
    Device and inode cannot tell two hardlinked names apart, so a walk's conclusion also requires that every directory
    entry it relied on COEXISTED: held at once over one interval that contains the kernel's lookup. The walk binds
    every component it inspects, and every link it reads, to a descriptor of the very directory object it verified at
    that spelling (_held: a parent renamed away and replaced by another directory for one lookup, then restored, is
    never read through and is recorded as replaced), records each entry with the parent's change time taken just
    before (_inspect), and after the kernel's lookup proves that no entry changed since it was read (_unchanged: the
    entry's own change time, or its parent's, did not move; neither can be set back). Every entry then held from its
    reading to the final check, so all held together at the kernel's lookup, which lies between: the route the walk
    composed is the route that lookup took, and a name composed from entries that never held at once (directories
    renamed so that each component is read while its own state holds) is refused. Ordered re-reading of the same
    spellings is no such proof (each check can be served by its own state); a time that only moves forward is.
    A spelling holding a NUL names nothing and is refused before any walk; one the kernel refuses as too long
    (`ENAMETOOLONG`) names nothing whatever the filesystem holds. Otherwise refused is False: the walk's identity
    (None when it cannot be resolved: a genuine loop or the link budget, a `..` past an unverified component) or the
    literal spelling of a component it could not follow (no file, and never another file's identity). Revalidation
    and the kernel's lookup read no link, so the _MAX_LINK_HOPS budget of the walk is unchanged."""
    text = _absolute(path)
    if "\x00" in text:
        return None, True
    budget = [_MAX_LINK_HOPS]
    evidence: _Evidence = []
    directory, rest, complete = _kernel_walk(text, budget, evidence)
    try:  # the whole raw spelling, looked up inside the evidence window
        kernel: os.stat_result | None = os.stat(text)
        failure = None
    except OSError as exc:
        kernel, failure = None, exc.errno
    if failure == errno.ENAMETOOLONG:
        return None, True
    identity: str | None = _joined(directory, rest)
    if not complete:
        # The kernel must fail as the walk did: a walk the link budget cut short (a genuine loop) only with ELOOP, any
        # other stop only with that stop's failure; otherwise the kernel refused the chain itself, or reached what the
        # walk could not, and the name is refused, never left to the chain fallback (official_split_identities).
        if failure not in (_LOOP if budget[0] < 0 else _WALK_STOPS):
            return None, True
        if budget[0] < 0 or ".." in rest:
            identity = None
    else:
        try:
            walked = os.stat(_joined(directory, rest))
        except FileNotFoundError:  # the documented missing terminal: credited only if the kernel finds it absent too
            if failure != errno.ENOENT:
                return None, True
        except OSError:
            return None, True
        else:
            if kernel is None or (kernel.st_dev, kernel.st_ino) != (walked.st_dev, walked.st_ino):
                return None, True
    return (identity, False) if _unchanged(evidence) else (None, True)


# The kernel failures with which the literal spelling of an incomplete walk may be credited: the walk's own stops (a
# missing, non-directory or unsearchable component).
_WALK_STOPS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EACCES})
# The kernel failure with which a walk the link budget cut short (a genuine loop) may be judged unresolvable.
_LOOP = frozenset({errno.ELOOP})
# What a walk relied on: each examined directory entry's spelling, what it held (_observed; None for a name found
# absent; _REPLACED for a directory replaced under the walk) and the (device, inode, change time) of the verified
# directory it was read in, taken just before it was read (None with _REPLACED).
_Evidence = list[tuple[str, tuple[int, int, int, int] | None, tuple[int, int, int] | None]]


def _observed(status: os.stat_result) -> tuple[int, int, int, int]:
    """The part of one lstat a walk relies on (_inspect): the entry's device, inode, mode and change time."""
    return status.st_dev, status.st_ino, status.st_mode, status.st_ctime_ns


def _unchanged(evidence: _Evidence) -> bool:
    """Whether every directory entry a walk relied on held, without interruption, from the moment it was read
    (_inspect) to this check, and no directory was replaced under it (_REPLACED never holds). Reads no link.

    An entry (a name in a directory D naming an object X) can change only by a rename, link or unlink that moves X's
    change time (a rename marks the moved object changed: verified on APFS here; ext4, XFS, Btrfs and tmpfs are
    written to do the same, unverified here) and D's change time (POSIX: every entry created, removed or renamed in D
    marks D modified and changed). A change time
    only moves forward and no unprivileged call sets it (a modification time can be set back: it is never a witness).
    So the entry held throughout when the object now found at its name is X (device, inode and mode) and EITHER X's
    change time OR D's is what was read with it:
    - a link must keep its own change time (it holds nothing that changes in place; only its name moves it);
    - a directory or a terminal file keeps one of the two: unrelated activity INSIDE it (a sibling written beside the
      link the walk read, the file's own content) moves its own change time but not its parent's, and unrelated
      activity beside it in D moves D's change time but not its own, so neither refuses;
    - a name found absent stays absent only while D's change time stands (nothing else witnesses an absence).
    A directory renamed away and back, or swapped with another at its name, moves both its own change time and its
    parent's, however its name looks when checked. D is read by its spelling and must still be the directory the walk
    read the entry in. Outside this proof: a filesystem whose timestamps cannot tell two changes in one clock tick
    apart (coarse Linux timestamps, before multigrain timestamps) or that does not mark a renamed object changed, and a
    privileged clock or mount change. Unrelated activity both inside a walked directory and beside it during the walk
    is refused, never credited."""
    for path, expected, parent in evidence:
        if expected == _REPLACED or parent is None:
            return False
        try:
            actual: tuple[int, int, int, int] | None = _observed(os.lstat(path))
        except FileNotFoundError:
            actual = None
        except OSError:
            return False
        if actual is None or expected is None:
            if actual != expected or not _parent_unchanged(path, parent):
                return False
        elif actual[:3] != expected[:3]:
            return False
        elif actual[3] != expected[3] and (stat.S_ISLNK(expected[2]) or not _parent_unchanged(path, parent)):
            return False
    return True


def _parent_unchanged(path: str, parent: tuple[int, int, int]) -> bool:
    """Whether the directory holding `path` (its spelling's directory) is still the object an entry was read in and
    its change time has not moved since (_unchanged)."""
    try:
        status = os.lstat(os.path.dirname(path))
    except OSError:
        return False
    return (status.st_dev, status.st_ino, status.st_ctime_ns) == parent


def _acquired_identity(path: Path) -> str:
    """The resolved name of the image this request acquired for `path`: the identity its digest is checked under
    (fingerprint), read through the same pinned_source seam; outside a pinned request, the path's resolved name."""
    pinned = pinned_source(path)
    return pinned.resolved if pinned is not None else str(path.resolve())


def _one_digest_per_file(identities: dict[str, str]) -> dict[str, str]:
    """Two resolved paths that are one existing file today (hardlinks) are one byte string: their digests must agree
    (`unity_frozen_identity_conflict:<path>`, judged in path order). A path that cannot be stat'ed proves nothing."""
    files: dict[tuple[int, int], str] = {}
    for path in sorted(identities):
        try:
            status = os.stat(path)
        except OSError:
            continue
        if files.setdefault((status.st_dev, status.st_ino), identities[path]) != identities[path]:
            raise TrainingDataError(f"unity_frozen_identity_conflict:{path}")
    return identities


def _resolved_map(frozen_sources: Mapping[str, str], cwd: Path) -> dict[str, str]:
    """A caller's path -> sha256 map keyed by the file each raw path resolves to now (source_identity); two spellings
    of one file must carry one digest (`unity_frozen_identity_conflict:<resolved path>`). A key that cannot be
    resolved (a link loop) names no readable file and keeps its spelling (_resolved_or_spelling)."""
    mapped: dict[str, str] = {}
    for path, digest in frozen_sources.items():
        key = source_identity(path, cwd)
        if mapped.setdefault(key, digest) != digest:
            raise TrainingDataError(f"unity_frozen_identity_conflict:{key}")
    return mapped


def _inventory_identity(entry: object, canonical: Mapping[str, Mapping[str, str]], cwd: Path) -> str:
    """One inventory entry's semantics (frozen_identities), and the file its path resolves to now."""
    invalid = TrainingDataError("unity_frozen_inventory_invalid")
    if not isinstance(entry, FrozenSource) or entry.role not in UNITY_ROLE_SPLITS:
        raise invalid
    if not isinstance(entry.path, str) or not entry.path.strip():
        raise invalid
    if not isinstance(entry.sha256, str) or _SHA256_HEX.fullmatch(entry.sha256) is None:
        raise invalid
    if entry.column is not None and (
        entry.role not in _COLUMN_ROLES or not isinstance(entry.column, str) or not entry.column.strip()
    ):
        raise invalid
    if entry.target is not None or entry.reference is not None or entry.split not in UNITY_ROLE_SPLITS[entry.role]:
        raise invalid
    # A path that cannot be resolved now (a link loop) names no readable file: like a map key and an official name
    # it keeps its spelling, so it is judged as unavailable (refused only where it is applicable), never as malformed.
    identity = source_identity(entry.path, cwd)
    split = canonical[entry.role].get(identity) if entry.role in _SPLIT_SUFFIXES else None
    if split == SPLIT_AMBIGUOUS:
        raise TrainingDataError(f"unity_frozen_split_ambiguous:{entry.role}:{identity}")
    if entry.role in _SPLIT_SUFFIXES and split != entry.split:
        raise invalid
    if entry.role == "feature_catalog" and identity not in canonical["feature_catalog"]:
        raise invalid
    return identity


def metric_suffixes(targets: Sequence[str]) -> dict[str, str]:
    """Map each target to its metric-key suffix; two targets may never share one."""
    owners: dict[str, str] = {}
    for target in targets:
        suffix = "" if target == UNITY_TARGET else "_" + target.removeprefix("target_").replace("_", "")
        if suffix in owners:
            raise TrainingDataError(f"unity_metric_key_collision:{owners[suffix]},{target}")
        owners[suffix] = target
    return {target: suffix for suffix, target in owners.items()}


def _align(frame: pd.DataFrame | None, keys: pd.Index, *, name: str, exact: bool = False) -> pd.DataFrame:
    if frame is None:
        raise TrainingDataError(f"unity_{name}_date_missing")
    indexed = dated_index(frame)
    if not keys.isin(indexed.index).all() or (exact and len(keys) != len(indexed)):
        raise TrainingDataError(f"unity_{name}_dated_universe_mismatch")
    return indexed.loc[keys]


def _is_string_arrow_type(dtype: pa.DataType) -> bool:
    return bool(pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype))


def _harmonize_ticker_arrays(first: pa.Array, second: pa.Array, *, name: str) -> tuple[pa.Array, pa.Array]:
    a = (
        _pc.cast(first, pa.string())
        if pa.types.is_dictionary(first.type) and _is_string_arrow_type(first.type.value_type)
        else first
    )
    b = (
        _pc.cast(second, pa.string())
        if pa.types.is_dictionary(second.type) and _is_string_arrow_type(second.type.value_type)
        else second
    )
    if a.type != b.type:
        if _is_string_arrow_type(a.type) and _is_string_arrow_type(b.type):
            target_type = (
                pa.large_string()
                if pa.types.is_large_string(a.type) or pa.types.is_large_string(b.type)
                else pa.string()
            )
            if a.type != target_type:
                a = _pc.cast(a, target_type)
            if b.type != target_type:
                b = _pc.cast(b, target_type)
        elif pa.types.is_integer(a.type) and pa.types.is_integer(b.type):
            a = _pc.cast(a, pa.int64())
            b = _pc.cast(b, pa.int64())
        else:
            raise TrainingDataError(f"unity_{name}_dated_universe_mismatch")
    return cast(pa.Array, a), cast(pa.Array, b)


def _align_slice(source: DateSlice | None, pred_tickers: pa.Array, *, name: str) -> DateSlice:
    if source is None:
        raise TrainingDataError(f"unity_{name}_date_missing")
    st = source.tickers
    if len(st) != len(pred_tickers):
        raise TrainingDataError(f"unity_{name}_dated_universe_mismatch")
    st, pt = _harmonize_ticker_arrays(st, pred_tickers, name=name)
    if len(st) > 0 and not st.equals(pt):
        raise TrainingDataError(f"unity_{name}_dated_universe_mismatch")
    return source


# --------------------------------------------------------------------------- #
# Defined-metric certificate
# --------------------------------------------------------------------------- #

NEUTRALIZER_RCOND = 1e-6  # numerai_tools.scoring.neutralize: np.linalg.lstsq(..., rcond=1e-6)
UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2
RESIDUAL_BOUND_SAFETY = 64.0


def _bound_factors(singular: np.ndarray, rows: int) -> np.ndarray:
    """Rounding bound on |computed - exact| rank-k residual norm per unit |g|, for k = 1..K (index k - 1):
    u * n * (1 + s_max / gap_k) (backward-stable projection plus the subspace perturbation across the rank-k cut,
    gap_k = s_k - s_k+1 with s_K+1 = 0) times RESIDUAL_BOUND_SAFETY. A zero gap never certifies, and neither does
    a factor that is not finite (an overflowed singular value makes the gap ratio NaN): see _certified."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gaps = (singular - np.append(singular[1:], 0.0)) / singular[0]
        return RESIDUAL_BOUND_SAFETY * UNIT_ROUNDOFF * rows * (1.0 + 1.0 / gaps)


def _certified(residual: np.ndarray, factor: float | np.ndarray, norms: np.ndarray) -> np.ndarray:
    """A rounding certificate of a nonzero residual is valid only when every quantity in it is a finite number and
    the bound is positive: residual > factor * |g| with residual, factor and the bound all finite. A NaN or infinite
    residual, factor or bound (overflow anywhere in the floating computation) certifies nothing; such a vector is
    inconclusive and goes to the exact classification."""
    with np.errstate(over="ignore", invalid="ignore"):
        bound = factor * norms
        valid = np.isfinite(residual) & np.isfinite(factor) & np.isfinite(bound) & (bound > 0)
        return valid & (residual > bound)


def _superspace_certified(design: np.ndarray, vectors: np.ndarray, rank: int) -> np.ndarray:
    """Certify rank-r residuals nonzero through any wider truncation k >= r.

    The official rank-r subspace lies inside every top-k singular subspace with k >= r, so the exact rank-r
    residual norm is at least the exact rank-k one. A computed rank-k residual above its own rounding bound
    therefore proves the official residual nonzero, even when the rcond cut itself sits on a vanishing gap. Only a
    finite, positive certificate counts (_certified); nonfinite intermediates leave the vector inconclusive."""
    with np.errstate(over="ignore", invalid="ignore"):
        basis, singular, _ = np.linalg.svd(design, full_matrices=False)
        coefficients = basis.T @ vectors
        beyond = np.linalg.norm(vectors - basis @ coefficients, axis=0) ** 2
        tails = np.vstack([np.cumsum((coefficients**2)[::-1], axis=0)[::-1], np.zeros((1, vectors.shape[1]))])
        factors = _bound_factors(singular, len(design))
        norms = np.linalg.norm(vectors, axis=0)
        certified = np.zeros(vectors.shape[1], dtype=bool)
        for k in range(rank, len(singular) + 1):
            certified |= _certified(np.sqrt(beyond + tails[k]), factors[k - 1], norms)
    return certified


class UnityMetricUnresolved(TrainingDataError):
    """unity_metric_unresolved:<date>: neither certified nonzero nor proven zero. `reasons` keeps the causes distinct:
    "tie" (proven: the cut splits the exactly repeated eigenspace of g's lowest component, or the kernel when the
    official rank exceeds the exact rank, so LAPACK's choice of directions decides the residual) and "resource"
    (the process ran out of memory during exact work, which is otherwise uncapped: unknown, never claimed
    undefined). Adapters keep the dated code and expose `reasons` (PackageError.reasons, training
    unresolved_reasons)."""

    def __init__(self, date: str, reasons: tuple[str, ...]) -> None:
        super().__init__(f"unity_metric_unresolved:{date}")
        self.reasons = reasons


def require_defined_residuals(neutralizers: np.ndarray, vectors: Sequence[np.ndarray], *, date: str) -> None:
    """Reject a date only on affirmative evidence that a neutralized residual is exactly zero.

    Official scoring regresses each gaussianized vector g on X = [N, 1] with LAPACK gelsd at rcond, which projects
    onto the top-r left singular subspace S_r. The decision, per vector, uses only proofs:

    - saturated (r = rows): S_r is the whole space, every residual is exactly zero -> unity_metric_undefined;
    - nonzero, by rounding bound: the computed rank-r residual, or some computed rank-k residual for k >= r
      (_superspace_certified), lies above its bound, with residual, bound factor and bound all finite and the bound
      positive (_certified). A NaN or infinite residual, factor or intermediate (say, a singular value that
      overflows binary64) is no certificate: the vector is inconclusive and goes to the exact classification below,
      at the official rank;
    - everything else gets an exact class from one exact design per date (exact_spectrum.classify_residuals: the
      exact rank of X, exact membership of g in col(X), and for members at a cut below the exact rank the exact
      position of g's lowest spectral component per orthogonal block): nonzero is scored; zero (g in col(X) at r >=
      exact rank, or every component kept) -> unity_metric_undefined; a proven tie or exact work the process
      cannot complete (memory) -> UnityMetricUnresolved (unity_metric_unresolved, reasons kept distinct), never
      undefined.

    A rounding bound or an inconclusive modular witness never proves zero, and no tolerance decides anything.
    """
    rows = len(neutralizers)
    stacked = np.column_stack(vectors)
    projector = DesignProjector(neutralizers, rcond=NEUTRALIZER_RCOND)
    _, certified, _, _, rank = projector.project_and_certify(stacked, use_superspace=True)
    if rank >= rows:
        raise TrainingDataError(f"unity_metric_undefined:{date}")
    pending = ~certified
    if not bool(pending.any()):
        return
    outcomes = projector.classify_pending(stacked[:, pending])
    if ZERO in outcomes:
        raise TrainingDataError(f"unity_metric_undefined:{date}")
    reasons = tuple(reason for reason in (TIE, RESOURCE) if reason in outcomes)
    if reasons:
        raise UnityMetricUnresolved(date, reasons)


def _gaussianized(frame: pd.DataFrame) -> np.ndarray:
    return gaussianize_centered_rank_vector(frame.iloc[:, 0].to_numpy(dtype=np.float64, copy=False))


def require_scorable_date(
    predictions: pd.DataFrame, references: Sequence[pd.DataFrame], neutralizers: pd.DataFrame, *, date: str
) -> None:
    """Constant predictions and undefined neutralized residuals are explicit dated errors, never noise."""
    if predictions.iloc[:, 0].nunique() < 2:
        raise TrainingDataError(f"unity_predictions_constant:{date}")
    # Constant references keep their explicit unity_metric_nonfinite contract.
    vectors = [_gaussianized(frame) for frame in (predictions, *references) if frame.iloc[:, 0].nunique() > 1]
    require_defined_residuals(neutralizers.to_numpy(dtype=np.float64), vectors, date=date)


@dataclass(frozen=True)
class _MaskNeutralization:
    pred_resid: np.ndarray
    bench_resid: np.ndarray | None
    meta_resid: np.ndarray | None
    used_cholesky: bool = False


def _certify_and_neutralize_mask(
    p_elig: np.ndarray,
    b_elig: np.ndarray | None,
    m_elig: np.ndarray | None,
    n_elig: np.ndarray,
    *,
    date: str,
) -> _MaskNeutralization:
    """Rank-Gaussianize, factorize [N, 1] once, certify nonzero residuals, and return neutralized vectors."""
    if p_elig.size < 2 or float(p_elig.min()) == float(p_elig.max()):
        raise TrainingDataError(f"unity_predictions_constant:{date}")
    vecs: list[np.ndarray] = [gaussianize_centered_rank_vector(p_elig)]
    b_slot: int | None = None
    if b_elig is not None and float(b_elig.min()) != float(b_elig.max()):
        if np.array_equal(b_elig, p_elig):
            b_slot = 0
        else:
            b_slot = len(vecs)
            vecs.append(gaussianize_centered_rank_vector(b_elig))
    m_slot: int | None = None
    if m_elig is not None and float(m_elig.min()) != float(m_elig.max()):
        if np.array_equal(m_elig, p_elig):
            m_slot = 0
        elif b_elig is not None and b_slot is not None and np.array_equal(m_elig, b_elig):
            m_slot = b_slot
        else:
            m_slot = len(vecs)
            vecs.append(gaussianize_centered_rank_vector(m_elig))
    stacked = np.column_stack(vecs)
    projector = DesignProjector(n_elig, rcond=NEUTRALIZER_RCOND)
    resids, certified, _, _, rank = projector.project_and_certify(stacked, use_superspace=True)
    if rank >= len(p_elig):
        raise TrainingDataError(f"unity_metric_undefined:{date}")
    pending = ~certified
    if bool(pending.any()):
        outcomes = projector.classify_pending(stacked[:, pending])
        if ZERO in outcomes:
            raise TrainingDataError(f"unity_metric_undefined:{date}")
        reasons = tuple(reason for reason in (TIE, RESOURCE) if reason in outcomes)
        if reasons:
            raise UnityMetricUnresolved(date, reasons)
    return _MaskNeutralization(
        pred_resid=resids[:, 0],
        bench_resid=resids[:, b_slot] if b_slot is not None else None,
        meta_resid=resids[:, m_slot] if m_slot is not None else None,
        used_cholesky=projector.last_used_cholesky,
    )


def _neutral_corr_from_residual(pred_resid: np.ndarray, target: np.ndarray) -> float:
    if target.size < 2:
        return float("nan")
    y_centered = target - float(np.mean(target))
    return pearson_corr_1d(pred_resid, y_centered)


def _contribution_from_residuals(pred_resid: np.ndarray, ref_resid: np.ndarray, target: np.ndarray) -> float:
    denom = float(ref_resid @ ref_resid)
    if not math.isfinite(denom) or denom == 0.0:
        return float("nan")
    coeff = float(pred_resid @ ref_resid) / denom
    orth = pred_resid - coeff * ref_resid
    centered_target = center_target_for_mmc_like(target)
    if centered_target.size == 0:
        return float("nan")
    return float((centered_target @ orth) / centered_target.size)


# --------------------------------------------------------------------------- #
# Requested population and source identity
# --------------------------------------------------------------------------- #


def verify_requested_population(era_filter: EraFilter | None, keys: Sequence[str]) -> None:
    """Requested row keys must be scored exactly; a supplied fingerprint must be the scored rows' own."""
    if era_filter is None:
        return
    if era_filter.row_keys is not None:
        actual = frozenset(keys)
        if actual != era_filter.row_keys or len(keys) != len(era_filter.row_keys):
            raise TrainingError(
                f"scoring_common_population_mismatch:expected={len(era_filter.row_keys)}:actual={len(actual)}"
            )
    supplied = era_filter.population_fingerprint
    if supplied is not None and supplied != population_fingerprint(keys):
        raise TrainingError(f"scoring_population_fingerprint_mismatch:supplied={supplied}")


def require_unchanged_sources(paths: Sequence[Path], fingerprints: dict[str, dict[str, object]]) -> None:
    """The bytes scored are the bytes fingerprinted. Inside a request every identity is its source's image (the bytes
    every read decoded), and each caller path must still name the pinned file; the live content check against the
    images is the scope's final sweep. Outside a request each path is re-hashed."""
    for path in paths:
        if fingerprint(path) != fingerprints[source_key(path)]:
            raise TrainingDataError(f"unity_source_changed:{path}")


def pin_sources(scope: SourceScope, paths: Sequence[Path]) -> None:
    """Acquire every source once for the request: hashes and all reads then consume the same image bytes. A source
    the request needs but may not open (an unsearchable directory, an unreadable file) is a typed refusal,
    `unity_source_unreadable:<path>`; other environment failures propagate."""
    for path in paths:
        try:
            scope.pin(path)
        except PermissionError as exc:
            raise TrainingDataError(f"unity_source_unreadable:{path}") from exc


def verify_deferred_sources(scope: SourceScope) -> None:
    """The lender's last step, after its final read: the scorer's fingerprints still name the scored bytes and every
    source the request pinned is still the file its caller path names."""
    for paths, fingerprints in scope.deferred:
        require_unchanged_sources(paths, fingerprints)
    scope.require_unchanged()


# --------------------------------------------------------------------------- #
# Official per-date scoring
# --------------------------------------------------------------------------- #


def _has_near_ties(values: np.ndarray, scale: float) -> bool:
    if values.size < 2 or not (math.isfinite(scale) and scale > 0.0):
        return False
    sorted_vals = np.sort(values)
    return bool(np.any(np.diff(sorted_vals) <= 1e-11 * scale))


def _neutralized_churn_array(
    p_full: np.ndarray,
    n_full: np.ndarray,
    *,
    cached_full_resid: np.ndarray | None = None,
    cached_used_cholesky: bool = False,
) -> np.ndarray | None:
    """Return full-universe neutralized prediction residual array for churn, or None if degenerate."""
    n_rows = p_full.size
    if n_rows < 2 or float(p_full.min()) == float(p_full.max()):
        return None
    if cached_full_resid is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            r_norm = float(np.linalg.norm(cached_full_resid))
            r_std = float(np.std(cached_full_resid, ddof=0))
        if (
            not (bool(np.isfinite(cached_full_resid).all()) and math.isfinite(r_norm) and math.isfinite(r_std))
            or r_std == 0.0
        ):
            return None
        if not cached_used_cholesky or not _has_near_ties(cached_full_resid, r_norm):
            return cached_full_resid
    pred_gauss = gaussianize_centered_rank_vector(p_full)
    g_norm = float(np.linalg.norm(pred_gauss))
    g_std = float(np.std(pred_gauss, ddof=0))
    if (
        not (bool(np.isfinite(pred_gauss).all()) and math.isfinite(g_norm) and math.isfinite(g_std))
        or g_norm == 0.0
        or g_std == 0.0
    ):
        return None
    stacked = pred_gauss[:, None]
    projector = DesignProjector(n_full, rcond=NEUTRALIZER_RCOND)
    if cached_full_resid is not None and cached_used_cholesky:
        resids, certified, _, _, rank = projector._project_and_certify_lstsq(stacked, use_superspace=True)
    else:
        resids, certified, _, _, rank = projector.project_and_certify(stacked, use_superspace=True)
    if rank <= 0 or rank >= n_rows:
        return None
    resid = resids[:, 0]
    with np.errstate(over="ignore", invalid="ignore"):
        r_norm = float(np.linalg.norm(resid))
        r_std = float(np.std(resid, ddof=0))
    if not (bool(np.isfinite(resid).all()) and math.isfinite(r_norm) and math.isfinite(r_std)) or r_std == 0.0:
        return None
    if projector.last_used_cholesky and _has_near_ties(resid, r_norm):
        resids, certified, _, _, rank = projector._project_and_certify_lstsq(stacked, use_superspace=True)
        if rank <= 0 or rank >= n_rows:
            return None
        resid = resids[:, 0]
        with np.errstate(over="ignore", invalid="ignore"):
            r_norm = float(np.linalg.norm(resid))
            r_std = float(np.std(resid, ddof=0))
        if not (bool(np.isfinite(resid).all()) and math.isfinite(r_norm) and math.isfinite(r_std)) or r_std == 0.0:
            return None
    if not bool(certified[0]) and projector.classify_pending(stacked)[0] != NONZERO:
        return None
    return resid


def _neutralized_churn_signal(predictions: pd.DataFrame, neutralizers: pd.DataFrame) -> pd.Series | None:
    """Rank, Gaussianize, and neutralize one date's full-universe predictions for neutral-churn comparison.

    Matches ``numerai_tools.signals._neutralize_signal`` (tie-kept rank -> Gaussian ->
    OLS neutralize against that date's full-universe neutralizers) and indexes the residual by
    ``numerai_ticker`` so consecutive dates can be joined on stock id. Returns ``None`` when
    the date has fewer than two rows, constant predictions, or a residual within the
    condition-scaled floating-point rounding floor of the neutralizer span (including saturated
    designs).
    """
    p_full = predictions.iloc[:, 0].to_numpy(dtype=np.float64, copy=False)
    if not bool(np.isfinite(p_full).all()):
        return None
    resid = _neutralized_churn_array(p_full, neutralizers.to_numpy(dtype=np.float64, copy=False))
    if resid is None:
        return None
    return pd.Series(
        resid,
        index=predictions.index.get_level_values("numerai_ticker"),
        name=predictions.columns[0],
        dtype=np.float64,
    )


def _date_neutral_churn_arrays(
    current: tuple[pa.Array, np.ndarray] | None,
    history: Sequence[tuple[pa.Array, np.ndarray] | None],
) -> float | None:
    """Mean neutral churn against up to five preceding dates using sorted Arrow ticker alignment."""
    if current is None:
        return None
    curr_tickers, curr_vals = current
    n_curr = len(curr_tickers)
    if n_curr < 2:
        return None
    comparisons: list[float] = []
    min_ratio = 1.0 - 0.2
    for previous in history:
        if previous is None:
            continue
        prev_tickers, prev_vals = previous
        n_prev = len(prev_tickers)
        if n_prev < 2:
            continue
        try:
            curr_cmp, prev_cmp = _harmonize_ticker_arrays(curr_tickers, prev_tickers, name="churn")
        except TrainingDataError:
            continue
        if n_curr == n_prev and curr_cmp.equals(prev_cmp):
            a, b = curr_vals, prev_vals
        else:
            idx_arr = _pc.index_in(curr_cmp, value_set=prev_cmp)
            n_shared = n_curr - idx_arr.null_count
            if n_shared < 2 or (n_shared / n_curr) < min_ratio or (n_shared / n_prev) < min_ratio:
                continue
            if idx_arr.null_count == 0:
                a = curr_vals
                b = prev_vals[idx_arr.to_numpy(zero_copy_only=False)]
            else:
                mask = idx_arr.is_valid().to_numpy(zero_copy_only=False)
                a = curr_vals[mask]
                b = prev_vals[_pc.drop_null(idx_arr).to_numpy(zero_copy_only=False)]
        if a.size < 2 or float(np.std(a, ddof=1)) <= 0.0 or float(np.std(b, ddof=1)) <= 0.0:
            continue
        rho = spearman_corr_1d(a, b)
        if not math.isfinite(rho):
            continue
        comparisons.append(1.0 - rho)
    return float(fmean(comparisons)) if comparisons else None


def _date_neutral_churn(current: pd.Series | None, history: Sequence[pd.Series | None]) -> float | None:
    """Mean neutral churn against up to five preceding dates (``None`` if none can be compared).

    Mirrors ``numerai_tools.signals.calculate_mean_neutral_churn`` over the rolling history,
    skipping any comparison rejected by ``numerai_tools.signals.churn`` (insufficient ticker
    overlap or zero variance on the overlap) and returning ``None`` instead of the live 1.0
    fallback when no prior date can be compared (including the first date). Note that
    local v6 validation dates are weekly while live rounds are daily, so local churn compares
    across weeks and is expected to read higher than live churn.
    """
    if current is None:
        return None
    comparisons: list[float] = []
    for previous in history:
        if previous is None:
            continue
        try:
            comparisons.append(float(official_churn(current, previous)))
        except AssertionError:
            continue
    return float(fmean(comparisons)) if comparisons else None


def score_unity_predictions(
    *,
    predictions_path: Path,
    pred_cols: Sequence[str],
    data_root: Path,
    data_version: str = "v6.0",
    scoring_targets: Sequence[str] = (UNITY_TARGET,),
    target_paths: Sequence[Path] | None = None,
    benchmark_path: Path | None = None,
    benchmark_col: str = UNITY_BENCHMARK,
    meta_model_path: Path | None = None,
    meta_model_col: str = "numerai_meta_model",
    era_filter: EraFilter | None = None,
    progress: Callable[[dict[str, object]], None] | None = None,
    frozen_sources: Mapping[str, str] | None = None,
    frozen_inventory: Sequence[FrozenSource] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, object], dict[str, pd.DataFrame]]:
    """Score full dated universes with official functions; never substitute BMC for NMMC.

    With `frozen_sources` (a frozen experiment's resolved path -> sha256), every source read in a scientific role
    (labels, neutralizer sidecars, benchmark splits, meta-model) must be named there with the digest of the very bytes
    this request reads, checked before any score is computed, including a path that is also the predictions file.
    With `frozen_inventory` (the same inputs by role and split, each with its digest), the same holds role by role:
    alone, the inventory is the identity; with the map, the two must agree file for file, and one file's roles and
    spellings on one digest (frozen_identities: every path is judged by the file it resolves to at entry, and each
    entry's split by that file's identity under the version root; `unity_frozen_identity_conflict:<path>` and
    `unity_frozen_inventory_invalid` before any read). Every role read is held
    to its own entry's digest as well as the map's. Every applicable frozen source must be read in the
    role it was frozen for: a frozen split that disappeared or was never discovered is refused before scoring
    (`unity_frozen_source_missing:<role>:<path>`; so is a role the freeze recorded for a path that this request does
    not read, such as a dropped meta-model on a shared benchmark file), a frozen path read in another role is refused
    (`unity_source_role_unfrozen:<role>:<path>`), and so is another column than the one the freeze recorded for
    that role (`unity_source_column_unfrozen:<role>:<column>:<path>`). Applicable means every frozen official label
    split (only the explicit ones when `target_paths` restricts them) and, for the other roles, the scored label
    splits. A label file's split is the split its resolved identity carries under the version root, whatever its
    spelling (`blob.parquet` linked to train.parquet selects train), and a file both official names of a role resolve
    to has no single split (`unity_frozen_split_ambiguous:<role>:<path>`). Presence and applicability are judged on
    the identities actually acquired, role by role, after the request's images are pinned (the same identities the
    digests are checked on), and a label file acquired under another split than the one it selected is refused
    (`unity_source_changed:<path>`); nothing is scored before either check."""

    if not is_unity(data_version):
        raise TrainingDataError("unity_data_version_required")
    if len(pred_cols) != 1:
        raise TrainingDataError("unity_scoring_requires_one_prediction_column")
    # Freeze every caller spelling, including the data root, against ONE working directory captured before any
    # caller code runs (a progress callback or a concurrent scorer may chdir): reads, hashes, verification and
    # provenance use these, and the data root keeps its workspace-profile resolution against that directory.
    cwd = Path.cwd()
    predictions_path = anchored(predictions_path, cwd)
    target_paths = tuple(anchored(path, cwd) for path in target_paths) if target_paths else None
    benchmark_path = anchored(benchmark_path, cwd) if benchmark_path is not None else None
    meta_model_path = anchored(meta_model_path, cwd) if meta_model_path is not None else None
    root = unity_version_root(anchored(data_root, cwd), data_version)
    targets = tuple(dict.fromkeys([UNITY_TARGET, *(UNITY_TARGET if x == "target" else x for x in scoring_targets)]))
    suffixes = metric_suffixes(targets)
    sources = tuple(target_paths) if target_paths else _sources(root, "")
    neutralizer_paths = _sources(root, "_neutralizer")
    # Each label file's split is the one its resolved identity carries under the version root (never its spelling):
    # it selects the neutralizer and benchmark splits read here, and must still be the split of the file acquired.
    canonical = official_split_identities(root)
    selected_splits = tuple(label_split(canonical, _identity_now(path)) for path in sources)
    splits = set(selected_splits)
    if splits and splits.issubset({"train", "validation"}):
        neutralizer_paths = tuple(
            path for path in neutralizer_paths if path.stem.removesuffix("_neutralizer") in splits
        )
    if not sources or not neutralizer_paths:
        raise TrainingDataError("unity_local_targets_and_neutralizers_required")
    # The caller's identities are judged before any source is read (an inventory's semantics first).
    frozen, inventory = frozen_identities(frozen_sources, frozen_inventory, root=root, cwd=cwd, canonical=canonical)
    with scorer_scope() as (scope, owner):
        # A supplied official spelling is acquired into this request AT selection (official_benchmark_selection), so
        # the match is decided on, and carried through acquisition as, the file the caller's own name reached.
        benchmark_paths, benchmark_matched = official_benchmark_selection(
            root, benchmark_path, benchmark_col, scope=scope
        )
        # Only the official split files this request discovered, or expanded a supplied official spelling to, follow
        # the scored label splits; they are the official names themselves, so each one's name is its split. An
        # explicitly supplied single file (any other column, or a file outside the official splits) is read whatever
        # its name.
        if (benchmark_path is None or benchmark_matched is not None) and splits and splits <= {"train", "validation"}:
            benchmark_paths = tuple(
                path for path in benchmark_paths if path.stem.removesuffix("_benchmark_models") in splits
            )
        roles: dict[str, tuple[Path, ...]] = {
            "labels": tuple(sources),
            "neutralizer": tuple(neutralizer_paths),
            "benchmark": tuple(benchmark_paths),
            "meta_model": (meta_model_path,) if meta_model_path is not None else (),
        }
        paths = list(dict.fromkeys([predictions_path, *(path for group in roles.values() for path in group)]))
        pin_sources(scope, paths)
        if benchmark_path is not None and benchmark_matched is not None:
            # The caller's own benchmark name expanded to the official splits: it and the official name must still
            # name the split file the match was decided on, held with every other pin until the result is returned,
            # even when the scored label splits leave that split unread (a persistent retarget of either name, or of
            # both to another file, is refused; one undone before acquisition never reached the images read).
            try:
                held = scope.pin(benchmark_matched.path)
                named = os.stat(benchmark_path)  # the caller's name now (its pin holds the file it named at selection)
            except PermissionError as exc:
                raise TrainingDataError(f"unity_source_unreadable:{benchmark_matched.path}") from exc
            except OSError as exc:  # the caller's name no longer reaches a file
                raise TrainingDataError(f"unity_source_changed:{benchmark_path}") from exc
            if (named.st_dev, named.st_ino) != (held.stat.st_dev, held.stat.st_ino):  # the two names diverged
                raise TrainingDataError(f"unity_source_changed:{benchmark_path}")
            benchmark_matched.require_acquired(held)  # both still name one file: the one the match was decided on
            pin_alias(scope, benchmark_matched.path, benchmark_path)  # held together until the request returns
            scope.defer(benchmark_path)  # a retarget of the official name is reported under it, as before selection
        # Selection is bound to acquisition: every presence and applicability judgment below uses the resolved
        # identity of the image each role actually acquired (the identity its digest and column checks use too), and
        # the label splits that chose the other roles' splits must be those of the label files acquired.
        acquired = {role: tuple(_acquired_identity(path) for path in group) for role, group in roles.items()}
        for path, selected, identity in zip(sources, selected_splits, acquired["labels"], strict=True):
            if label_split(canonical, identity) != selected:
                raise TrainingDataError(f"unity_source_changed:{path}")
        if inventory is not None:
            require_frozen_inventory(inventory, acquired, explicit_labels=bool(target_paths), splits=splits)
        preopened_neut: dict[Path, pq.ParquetFile] = {}
        first_neut_pf = pq.ParquetFile(parquet_source(neutralizer_paths[0]))
        preopened_neut[neutralizer_paths[0]] = first_neut_pf
        neutralizer_cols = [name for name in first_neut_pf.schema_arrow.names if name.startswith("neutralizer_")]
        if len(neutralizer_cols) != 300:
            raise TrainingDataError(f"unity_neutralizer_columns_expected_300:{len(neutralizer_cols)}")
        for path in neutralizer_paths[1:]:
            pf = pq.ParquetFile(parquet_source(path))
            preopened_neut[path] = pf
            if [n for n in pf.schema_arrow.names if n.startswith("neutralizer_")] != neutralizer_cols:
                raise TrainingDataError("unity_neutralizer_schema_mismatch")
        fingerprints = {source_key(path): fingerprint(path) for path in paths}
        if frozen is not None:
            # Every scientific role is checked, even on the predictions path: only the predictions role is unfrozen.
            columns = {"benchmark": benchmark_col, "meta_model": meta_model_col}
            for role, group in roles.items():
                for path in group:
                    identity = fingerprints[source_key(path)]
                    require_frozen(identity, frozen, path, role=role, inventory=inventory, column=columns.get(role))
        target_reader = DatedSliceReader(sources, targets)
        neutralizer_reader = DatedSliceReader(neutralizer_paths, neutralizer_cols, preopened=preopened_neut)
        benchmark_reader = DatedSliceReader(benchmark_paths, (benchmark_col,)) if benchmark_paths else None
        meta_reader = DatedSliceReader((meta_model_path,), (meta_model_col,)) if meta_model_path else None
        records: dict[str, dict[str, float]] = {}
        churn_history: deque[tuple[pa.Array, np.ndarray] | None] = deque(maxlen=NEUTRAL_CHURN_LOOKBACK)
        coverage: list[dict[str, object]] = []
        population = hashlib.sha256()
        requested = era_filter is not None and (
            era_filter.row_keys is not None or era_filter.population_fingerprint is not None
        )
        kept_keys: list[str] = []
        prediction_rows = scored_rows = excluded_rows = 0
        pred_col = str(pred_cols[0])
        for date, pred_slice in iter_date_slices((predictions_path,), pred_cols):
            n_pred = pred_slice.n_rows
            prediction_rows += n_pred
            if era_filter is not None:
                ticker_list = pred_slice.tickers.to_pylist()
                filter_frame = pd.DataFrame({"date": [date] * n_pred, "numerai_ticker": ticker_list})
                filtered = era_filter.apply(filter_frame, era_col="date")
                if filtered.empty:
                    continue
                if len(filtered) != n_pred:
                    raise TrainingDataError("unity_scoring_requires_complete_dates")
                if requested:
                    kept_keys.extend(f"{date}\0{ticker}" for ticker in filtered["numerai_ticker"])
            pred_tickers = pred_slice.tickers
            label_slice = _align_slice(target_reader.get(date), pred_tickers, name="target")
            neutralizer_slice = _align_slice(neutralizer_reader.get(date), pred_tickers, name="neutralizer")
            p_full = pred_slice.column_float64(pred_col)
            if not bool(np.isfinite(p_full).all()):
                raise TrainingDataError(f"unity_predictions_nonfinite:{date}")
            n_full, n_all_finite = neutralizer_slice.matrix_float64_f_checked(neutralizer_cols)
            if not n_all_finite:
                raise TrainingDataError(f"unity_neutralizers_nonfinite:{date}")
            benchmark_raw = benchmark_reader.get(date) if benchmark_reader else None
            benchmark_slice = (
                _align_slice(benchmark_raw, pred_tickers, name="benchmark") if benchmark_raw is not None else None
            )
            meta_raw = meta_reader.get(date) if meta_reader else None
            meta_slice = _align_slice(meta_raw, pred_tickers, name="meta_model") if meta_raw is not None else None
            b_full = benchmark_slice.column_float64(benchmark_col) if benchmark_slice is not None else None
            if b_full is not None and not bool(np.isfinite(b_full).all()):
                raise TrainingDataError(f"unity_benchmark_nonfinite:{date}")
            m_full = meta_slice.column_float64(meta_model_col) if meta_slice is not None else None
            if m_full is not None and not bool(np.isfinite(m_full).all()):
                raise TrainingDataError(f"unity_meta_model_nonfinite:{date}")
            target_counts: dict[str, int] = {}
            counts: dict[str, object] = {"date": date, "prediction_rows": n_pred, "targets": target_counts}
            mask_cache: dict[bytes | None, _MaskNeutralization] = {}
            for target in targets:
                y_full = label_slice.column_float64(target)
                eligible = np.isfinite(y_full)
                count = int(eligible.sum())
                target_counts[target] = count
                if target == UNITY_TARGET:
                    scored_rows += count
                    excluded_rows += n_pred - count
                    if count > 0:
                        elig_tickers = pred_tickers if count == n_pred else pred_tickers.filter(pa.array(eligible))
                        prefix = f"{date}\0"
                        population.update(
                            (prefix + f"\n{prefix}".join(elig_tickers.to_pylist()) + "\n").encode("utf-8")
                        )
                if count == 0:
                    continue
                if count < 2:
                    raise TrainingDataError(f"unity_insufficient_mature_rows:{date}:{target}")
                all_eligible = count == n_pred
                mask_key: bytes | None = None if all_eligible else eligible.tobytes()
                state = mask_cache.get(mask_key)
                if state is None:
                    p_elig = p_full if all_eligible else p_full[eligible]
                    n_elig = n_full if all_eligible else np.asfortranarray(n_full[eligible])
                    b_elig = None if b_full is None else (b_full if all_eligible else b_full[eligible])
                    m_elig = None if m_full is None else (m_full if all_eligible else m_full[eligible])
                    state = _certify_and_neutralize_mask(p_elig, b_elig, m_elig, n_elig, date=date)
                    mask_cache[mask_key] = state
                y_elig = y_full if all_eligible else y_full[eligible]
                suffix = suffixes[target]
                score_items: list[tuple[str, float]] = [
                    ("ncorr" + suffix, _neutral_corr_from_residual(state.pred_resid, y_elig))
                ]
                if benchmark_slice is not None:
                    nbmc_val = (
                        _contribution_from_residuals(state.pred_resid, state.bench_resid, y_elig)
                        if state.bench_resid is not None
                        else float("nan")
                    )
                    score_items.append(("neutral_benchmark_contribution" + suffix, nbmc_val))
                if meta_slice is not None:
                    nmmc_val = (
                        _contribution_from_residuals(state.pred_resid, state.meta_resid, y_elig)
                        if state.meta_resid is not None
                        else float("nan")
                    )
                    score_items.append(("nmmc" + suffix, nmmc_val))
                for key, val in score_items:
                    if not math.isfinite(val):
                        raise TrainingDataError(f"unity_metric_nonfinite:{date}:{key}")
                    records.setdefault(key, {})[date] = float(val)
            # neutral_churn depends solely on the full-date prediction + neutralizer universe,
            # independent of target label availability/maturity.
            cached_full = mask_cache.get(None)
            churn_resid = _neutralized_churn_array(
                p_full,
                n_full,
                cached_full_resid=cached_full.pred_resid if cached_full is not None else None,
                cached_used_cholesky=cached_full.used_cholesky if cached_full is not None else False,
            )
            neutral_signal = (pred_tickers, churn_resid) if churn_resid is not None else None
            date_churn = _date_neutral_churn_arrays(neutral_signal, churn_history)
            if date_churn is not None:
                if not math.isfinite(date_churn):
                    raise TrainingDataError(f"unity_metric_nonfinite:{date}:neutral_churn")
                records.setdefault("neutral_churn", {})[date] = date_churn
            churn_history.append(neutral_signal)
            counts["benchmark_available"] = benchmark_slice is not None
            counts["meta_model_available"] = meta_slice is not None
            coverage.append(counts)
            if progress:
                with outside_request():  # caller code never joins this request or claims its sources
                    progress(
                        {
                            "date": date,
                            "dates_processed": len(coverage),
                            "scored_rows": scored_rows,
                            "excluded_immature_rows": excluded_rows,
                        }
                    )
        verify_requested_population(era_filter, kept_keys)
        if not scored_rows:
            raise TrainingDataError("unity_no_mature_scoring_rows")
        if era_filter is not None and era_filter.mode == "restrict":
            missing_dates = era_filter.eras - {str(item["date"]) for item in coverage}
            if missing_dates:
                raise TrainingDataError(f"unity_requested_dates_missing:{','.join(sorted(missing_dates))}")
        frames: dict[str, pd.DataFrame] = {}
        for key, values in records.items():
            dates_list = list(values.keys())
            vals_arr = np.fromiter(values.values(), dtype=np.float64, count=len(dates_list))
            frame = pd.DataFrame({pred_col: vals_arr}, index=pd.Index(dates_list, name="era"))
            if len(dates_list) > 1 and not all(dates_list[i] <= dates_list[i + 1] for i in range(len(dates_list) - 1)):
                frame = frame.sort_index()
            frames[key] = frame
        summaries = summarize_unity_scores(frames)
        provenance: dict[str, object] = {
            "scoring_contract": scoring_contract(data_version),
            "data_version": data_version,
            "numerai_tools_version": version("numerai-tools"),
            "columns": {
                "identity": KEYS,
                "era": "date",
                "id": "numerai_ticker",
                "targets": list(targets),
                "payout_target": UNITY_TARGET,
                "prediction": list(pred_cols),
                "benchmark": benchmark_col,
                "neutralizers": neutralizer_cols,
            },
            "sources": {
                "predictions": fingerprints[source_key(predictions_path)],
                "files": list(fingerprints.values()),
            },
            "joins": {
                "predictions_rows": prediction_rows,
                "scored_rows": scored_rows,
                "excluded_immature_rows": excluded_rows,
                "dates": coverage,
            },
            "population_sha256": population.hexdigest(),
            "population_policy": "complete_dated_universe_then_selected_target_maturity",
            "metric_semantics": {
                "ncorr": "official neutral_correlation against Jupiter60",
                "neutral_benchmark_contribution": "official neutral_contribution against benchmark; proxy, not NMMC",
                "nmmc": "official neutral_contribution against explicitly supplied meta-model"
                if "nmmc" in frames
                else "unavailable: no matched meta-model observations",
                **(
                    {
                        "neutral_churn": (
                            "mean neutral churn against up to five preceding scored dates "
                            "(weekly local dates read higher than daily live rounds)"
                        )
                    }
                    if "neutral_churn" in frames
                    else {}
                ),
            },
            "research_objective": UNITY_PRIMARY_METRIC,
            "summary_windows": {
                "full": "all eligible scored dates in this evaluation partition",
                "last_200_dates": "latest 200 eligible dates; unavailable with fewer than 200",
            },
        }
        series = {
            key: pd.DataFrame({"era": frame.index.array, "value": frame[pred_col].array})
            for key, frame in frames.items()
        }
        # Every identity, then the final status and content sweep last: nothing runs between it and the return.
        if owner:
            require_unchanged_sources(paths, fingerprints)
            scope.require_unchanged()
        else:  # lent by the canonical adapter, which verifies after its own last read of these sources
            scope.deferred.append((paths, fingerprints))
        return summaries, provenance, series


# --------------------------------------------------------------------------- #
# Summaries shared by new scoring and persisted-series upgrades
# --------------------------------------------------------------------------- #


def _neutral_churn_summary(scores: pd.Series) -> dict[str, float | None]:
    """Summarize one per-date neutral-churn series with mean, max, threshold share, and retained payout."""
    values = scores.dropna().to_numpy(dtype=np.float64, copy=False)
    if values.size == 0:
        return {
            "mean": None,
            "max": None,
            "share_above_threshold": None,
            "payout_retained": None,
        }
    mean_churn = float(np.mean(values))
    clamped_mean = min(2.0, max(0.0, mean_churn))
    return {
        "mean": mean_churn,
        "max": float(np.max(values)),
        "share_above_threshold": float(np.mean(values > NEUTRAL_CHURN_THRESHOLD)),
        "payout_retained": float(
            neutral_churn_penalty(
                clamped_mean,
                threshold=NEUTRAL_CHURN_THRESHOLD,
                scaling_factor=NEUTRAL_CHURN_SCALING,
            )
        ),
    }


_UNITY_CHURN_STAT_COLS = ("mean", "max", "share_above_threshold", "payout_retained")
_UNITY_SCORE_STAT_COLS = ("mean", "std", "sharpe", "max_drawdown")


def summarize_unity_scores(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Summarize per-date scores; incomplete 200-date windows have no score."""
    from numereng.features.scoring.metrics import _sort_era_index, score_summary, summarize_scores

    summaries: dict[str, pd.DataFrame] = {}
    for key, frame in frames.items():
        if frame.index.has_duplicates:
            raise TrainingDataError("unity_summary_duplicate_dates")
        ordered = frame if frame.index.is_monotonic_increasing else frame.sort_index()
        is_churn = key == "neutral_churn"
        stat_cols = _UNITY_CHURN_STAT_COLS if is_churn else _UNITY_SCORE_STAT_COLS
        if len(ordered.columns) == 1:
            col = ordered.columns[0]
            col_list = ordered.columns.tolist()
            full_series = ordered[col]
            n_full = int(full_series.count())
            full_scored = (
                full_series
                if is_churn or full_series.index.dtype != np.dtype("object")
                else cast(pd.Series, _sort_era_index(full_series))
            )
            raw_full = _neutral_churn_summary(full_scored) if is_churn else score_summary(full_scored)
            full_data: dict[str, Any] = {
                stat: np.array([val if pd.notna(val) else None], dtype=object) for stat, val in raw_full.items()
            }
            full_data["n_dates"] = np.array([n_full], dtype=np.int64)
            summaries[key] = pd.DataFrame(full_data, index=pd.Index(col_list))

            tail_series = full_series if len(full_series) <= 200 else full_series.iloc[-200:]
            n_tail = n_full if tail_series is full_series else int(tail_series.count())
            if n_tail < 200:
                tail_data: dict[str, Any] = {stat: np.array([None], dtype=object) for stat in stat_cols}
            else:
                if tail_series is full_series:
                    raw_tail = raw_full
                else:
                    tail_scored = (
                        tail_series
                        if is_churn or tail_series.index.dtype != np.dtype("object")
                        else cast(pd.Series, _sort_era_index(tail_series))
                    )
                    raw_tail = _neutral_churn_summary(tail_scored) if is_churn else score_summary(tail_scored)
                tail_data = {
                    stat: np.array([val if pd.notna(val) else None], dtype=object) for stat, val in raw_tail.items()
                }
            tail_data["n_dates"] = np.array([n_tail], dtype=np.int64)
            summaries[key + "_last_200_dates"] = pd.DataFrame(tail_data, index=pd.Index(col_list))
            continue

        for suffix, window in (("", ordered), ("_last_200_dates", ordered.tail(200))):
            if is_churn:
                summary = pd.DataFrame({col: _neutral_churn_summary(window[col]) for col in window}).T.astype(object)
            else:
                summary = summarize_scores(window).astype(object)
            counts = window.count()
            if suffix:
                summary.loc[counts < 200, :] = None
            summary["n_dates"] = counts
            # Undefined Sharpe (including zero self-contribution) stays unavailable.
            summaries[key + suffix] = summary.where(pd.notna(summary), None)
    return summaries
