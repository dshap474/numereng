"""Resolve canonical runtime storage, configured research paths, and output guards.

USAGE:
    layout = resolve_workspace_layout(".")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from numereng.config.workspace import (
    configured_store_root,
    resolve_research_paths,
    resolve_runtime_path,
    resolve_runtime_root,
)

# --------------------------------------------------------------------------- #
# Canonical runtime layout
# --------------------------------------------------------------------------- #

CANONICAL_STORE_TOP_LEVEL_DIRS: tuple[str, ...] = (
    "runs",
    "datasets",
    "cloud",
    "experiments",
    "submissions",
    "notes",
    "cache",
    "tmp",
    "remote_ops",
)
CANONICAL_WORKSPACE_TOP_LEVEL_DIRS: tuple[str, ...] = (".agents",)
CANONICAL_STORE_TOP_LEVEL_FILES: tuple[str, ...] = (
    "numereng.db",
    "numereng.db-shm",
    "numereng.db-wal",
)
TARGETED_STRAY_DIRS: tuple[str, ...] = (
    "logs",
    "modal_smoke_data",
    "smoke_live_check",
)
CANONICAL_STORE_DIRNAME = ".numereng"
_FEATURES_ROOT = Path(__file__).resolve().parents[1]
_BUILTIN_CUSTOM_MODELS_ROOT = _FEATURES_ROOT / "models" / "custom_models"


@dataclass(frozen=True)
class WorkspaceLayout:
    """Canonical resolved paths for one numereng workspace."""

    workspace_root: Path
    store_root: Path
    experiments_root: Path
    submissions_root: Path
    notes_root: Path
    custom_models_root: Path
    skills_root: Path


# --------------------------------------------------------------------------- #
# Workspace resolution
# --------------------------------------------------------------------------- #


def resolve_path(value: str | Path) -> Path:
    """Resolve one filesystem path with user-home expansion."""
    return resolve_runtime_path(value)


def resolve_default_workspace_root() -> Path:
    """Resolve the canonical default workspace root (`.`)."""

    return resolve_path(".")


def resolve_workspace_root(workspace_root: str | Path = ".") -> Path:
    """Resolve one workspace root path."""

    return resolve_path(workspace_root)


def resolve_default_store_root() -> Path:
    """Resolve canonical default store root (`.numereng`)."""

    return resolve_runtime_root(resolve_default_workspace_root())


def resolve_workspace_layout(workspace_root: str | Path = ".") -> WorkspaceLayout:
    """Resolve the canonical layout for one workspace root."""

    resolved_workspace_root = resolve_workspace_root(workspace_root)
    store_root = resolve_runtime_root(resolved_workspace_root)
    return WorkspaceLayout(
        workspace_root=resolved_workspace_root,
        store_root=store_root,
        experiments_root=store_root / "experiments",
        submissions_root=store_root / "submissions",
        notes_root=resolve_research_paths(resolved_workspace_root).root,
        custom_models_root=_BUILTIN_CUSTOM_MODELS_ROOT,
        skills_root=resolved_workspace_root / ".agents" / "skills",
    )


def resolve_workspace_layout_from_store_root(store_root: str | Path = CANONICAL_STORE_DIRNAME) -> WorkspaceLayout:
    """Resolve one workspace layout from the hidden runtime store root.

    The store root is resolved once (idempotently, so an already-resolved root is kept) and owns its experiments
    (`<store>/experiments`, like resolve_workspace_layout). Its physical parent need not be its workspace: a nested
    profile root (`.numereng/active`) belongs to the workspace above `.numereng`, and a shared store reached through
    a job workspace's symlink keeps its own experiments rather than the parent directory's default store's."""

    resolved_store_root = resolve_path(store_root)
    layout = resolve_workspace_layout(_owning_workspace(resolved_store_root))
    if resolved_store_root == layout.store_root:
        return layout
    return WorkspaceLayout(
        workspace_root=layout.workspace_root,
        store_root=resolved_store_root,
        experiments_root=resolved_store_root / "experiments",
        submissions_root=resolved_store_root / "submissions",
        notes_root=layout.notes_root,
        custom_models_root=layout.custom_models_root,
        skills_root=layout.skills_root,
    )


def _owning_workspace(store_root: Path) -> Path:
    """The workspace whose profile configures this resolved store: its parent (`db`, `.numereng`) or, for a nested
    root under `.numereng`, the directory above that segment; otherwise (an unprofiled shared store) its parent."""
    candidates = [store_root.parent]
    if CANONICAL_STORE_DIRNAME in store_root.parts:
        candidates.append(Path(*store_root.parts[: store_root.parts.index(CANONICAL_STORE_DIRNAME)]))
    for candidate in candidates:
        if resolve_runtime_root(candidate) == store_root:
            return candidate
    return store_root.parent


# --------------------------------------------------------------------------- #
# Output path guards
# --------------------------------------------------------------------------- #


def is_within(path: Path, root: Path) -> bool:
    """Return whether `path` resolves under `root` (inclusive)."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def ensure_store_root_not_nested(
    *,
    candidate_store_root: str | Path,
    canonical_store_root: str | Path = ".numereng",
    error_code: str = "store_path_noncanonical",
) -> Path:
    """Ensure candidate store root is not nested under canonical `.numereng/*`."""
    candidate = resolve_path(candidate_store_root)
    canonical = resolve_path(canonical_store_root)

    if candidate == canonical:
        return candidate
    if is_within(candidate, canonical):
        raise ValueError(f"{error_code}:{candidate}")
    return candidate


def ensure_allowed_store_target(
    *,
    target_path: str | Path,
    store_root: str | Path,
    allowed_prefixes: tuple[str, ...],
    allow_store_root: bool,
    error_code: str = "store_path_noncanonical",
) -> Path:
    """
    Ensure an in-store target is restricted to allowed canonical prefixes.

    Targets outside `store_root` are permitted (user-managed external outputs).
    """
    target = resolve_path(target_path)
    root = resolve_path(store_root)

    try:
        relative = target.relative_to(root)
    except ValueError:
        return target

    if relative == Path("."):
        if allow_store_root:
            return target
        raise ValueError(f"{error_code}:{target}")

    for prefix in allowed_prefixes:
        prefix_path = Path(prefix)
        if relative == prefix_path or is_within(root / relative, root / prefix_path):
            return target

    raise ValueError(f"{error_code}:{target}")


def targeted_stray_paths(*, store_root: str | Path = ".numereng") -> tuple[Path, ...]:
    """Return the explicit stray directories targeted for cleanup."""
    root = resolve_path(store_root)
    return tuple(root / name for name in TARGETED_STRAY_DIRS)


def resolve_tmp_root(*, store_root: str | Path = ".numereng") -> Path:
    """Return the canonical tmp root under the store."""

    return resolve_path(store_root) / "tmp"


def resolve_tmp_remote_configs_root(*, store_root: str | Path = ".numereng") -> Path:
    """Return the retention-managed remote config staging root."""

    return resolve_tmp_root(store_root=store_root) / "remote-configs"


def resolve_cloud_cache_root(*, store_root: str | Path = ".numereng", provider: str) -> Path:
    """Return the canonical cache-backed cloud root for one provider."""

    return resolve_path(store_root) / "cache" / "cloud" / _safe_cloud_token(provider, field="provider")


def resolve_cloud_run_cache_root(
    *,
    store_root: str | Path = ".numereng",
    provider: str,
    run_id: str,
) -> Path:
    """Return the canonical cache-backed cloud root for one run-bound operation."""

    return (
        resolve_cloud_cache_root(store_root=store_root, provider=provider)
        / "runs"
        / _safe_cloud_token(
            run_id,
            field="run_id",
        )
    )


def resolve_cloud_run_state_path(
    *,
    store_root: str | Path = ".numereng",
    provider: str,
    run_id: str,
) -> Path:
    """Return the canonical cache-backed state file for one run-bound cloud flow."""

    return resolve_cloud_run_cache_root(store_root=store_root, provider=provider, run_id=run_id) / "state.json"


def resolve_cloud_run_pull_dir(
    *,
    store_root: str | Path = ".numereng",
    provider: str,
    run_id: str,
) -> Path:
    """Return the canonical cache-backed pull directory for one run-bound cloud flow."""

    return resolve_cloud_run_cache_root(store_root=store_root, provider=provider, run_id=run_id) / "pull"


def resolve_cloud_op_state_path(
    *,
    store_root: str | Path = ".numereng",
    provider: str,
    op_id: str,
) -> Path:
    """Return the canonical cache-backed state file for one non-run cloud operation."""

    return (
        resolve_cloud_cache_root(store_root=store_root, provider=provider)
        / "ops"
        / _safe_cloud_token(op_id, field="op_id")
        / "state.json"
    )


def resolve_legacy_cloud_state_path(*, store_root: str | Path = ".numereng", name: str) -> Path:
    """Return the legacy cloud state path under `<store_root>/cloud`."""

    token = _safe_cloud_token(name, field="name")
    filename = token if token.endswith(".json") else f"{token}.json"
    return resolve_path(store_root) / "cloud" / filename


def validate_cloud_state_path(
    *,
    target_path: str | Path,
    store_root: str | Path = ".numereng",
    error_code: str = "cloud_state_path_noncanonical",
    allow_legacy_cloud: bool = True,
) -> Path:
    """Validate an explicit cloud state override against canonical cache roots."""

    resolved = resolve_path(target_path)
    root = resolve_path(store_root)
    if resolved.suffix.lower() != ".json":
        raise ValueError(f"{error_code}:{resolved}")
    if is_within(resolved, root / "cache" / "cloud"):
        return resolved
    if allow_legacy_cloud and is_within(resolved, root / "cloud"):
        return resolved
    if _looks_like_canonical_cloud_state_path(resolved, allow_legacy_cloud=allow_legacy_cloud):
        return resolved
    raise ValueError(f"{error_code}:{resolved}")


def is_legacy_cloud_path(*, path: str | Path, store_root: str | Path = ".numereng") -> bool:
    """Return whether one path resolves under the deprecated `<store_root>/cloud` root."""

    return is_within(resolve_path(path), resolve_path(store_root) / "cloud")


def is_cloud_cache_path(*, path: str | Path, store_root: str | Path = ".numereng") -> bool:
    """Return whether one path resolves under the canonical `<store_root>/cache/cloud` root."""

    return is_within(resolve_path(path), resolve_path(store_root) / "cache" / "cloud")


def _safe_cloud_token(value: str, *, field: str) -> str:
    token = value.strip()
    if not token or token in {".", ".."}:
        raise ValueError(f"cloud_layout_{field}_invalid")
    if "/" in token or "\\" in token:
        raise ValueError(f"cloud_layout_{field}_invalid")
    return token


def _looks_like_canonical_cloud_state_path(path: Path, *, allow_legacy_cloud: bool) -> bool:
    parts = path.parts
    for index in range(len(parts) - 2):
        if parts[index] not in {CANONICAL_STORE_DIRNAME, Path(configured_store_root()).name}:
            continue
        if allow_legacy_cloud and parts[index + 1] == "cloud":
            return True
        if index + 2 < len(parts) and parts[index + 1] == "cache" and parts[index + 2] == "cloud":
            return True
    return False


__all__ = [
    "CANONICAL_STORE_DIRNAME",
    "CANONICAL_STORE_TOP_LEVEL_DIRS",
    "CANONICAL_STORE_TOP_LEVEL_FILES",
    "CANONICAL_WORKSPACE_TOP_LEVEL_DIRS",
    "TARGETED_STRAY_DIRS",
    "WorkspaceLayout",
    "ensure_allowed_store_target",
    "ensure_store_root_not_nested",
    "is_cloud_cache_path",
    "is_legacy_cloud_path",
    "is_within",
    "resolve_cloud_cache_root",
    "resolve_cloud_op_state_path",
    "resolve_cloud_run_cache_root",
    "resolve_cloud_run_pull_dir",
    "resolve_cloud_run_state_path",
    "resolve_default_workspace_root",
    "resolve_default_store_root",
    "resolve_legacy_cloud_state_path",
    "resolve_tmp_remote_configs_root",
    "resolve_tmp_root",
    "resolve_path",
    "resolve_workspace_layout",
    "resolve_workspace_layout_from_store_root",
    "resolve_workspace_root",
    "targeted_stray_paths",
    "validate_cloud_state_path",
]
