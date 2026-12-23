"""Mirror official Numerai docs and keep local archives in a sibling directory.

USAGE: uv run numereng docs sync numerai [--workspace <checkout>]
"""

from __future__ import annotations

import filecmp
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from numereng.features.store import resolve_workspace_layout
from numereng.platform.docs_sync import clone_shallow

# --------------------------------------------------------------------------- #
# Sync policy and result
# --------------------------------------------------------------------------- #

_NUMERAI_DOCS_REPO_URL = "https://github.com/numerai/docs.git"
_LEGACY_LOCAL_PATHS = (
    "community/content",
    "community/numerai-council-of-elders",
    "forum",
    "SYNC_POLICY.md",
    ".gitignore",
)


@dataclass(frozen=True)
class DocsSyncResult:
    workspace_root: Path
    destination_root: Path
    sync_meta_path: Path
    upstream_commit: str
    synced_at: str
    synced_files: int


# --------------------------------------------------------------------------- #
# Numerai docs sync
# --------------------------------------------------------------------------- #


def sync_numerai_docs(*, workspace_root: str | Path = ".") -> DocsSyncResult:
    """Clone upstream Numerai docs and mirror them into one workspace."""

    layout = resolve_workspace_layout(workspace_root)
    destination_root = layout.workspace_root / "docs" / "numerai"
    destination_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="numereng-docs-sync-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        clone_root = tmp_dir / "numerai-docs"
        upstream_commit = clone_shallow(repo_url=_NUMERAI_DOCS_REPO_URL, destination=clone_root)
        _relocate_legacy_local_files(source_root=clone_root, destination_root=destination_root)
        synced_files = _mirror_docs_tree(source_root=clone_root, destination_root=destination_root)

    synced_at = _utc_now_iso()
    sync_meta_path = destination_root.parent / ".numerai-sync-meta.json"
    sync_meta_path.write_text(
        json.dumps(
            {
                "source": "https://github.com/numerai/docs.git",
                "upstream_commit": upstream_commit,
                "synced_at": synced_at,
                "destination_root": str(destination_root),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    return DocsSyncResult(
        workspace_root=layout.workspace_root,
        destination_root=destination_root,
        sync_meta_path=sync_meta_path,
        upstream_commit=upstream_commit,
        synced_at=synced_at,
        synced_files=synced_files,
    )


def _mirror_docs_tree(*, source_root: Path, destination_root: Path) -> int:
    source_entries = _mirror_entries(source_root)
    destination_entries = _mirror_entries(destination_root)
    synced_files = 0

    for relative in sorted(source_entries, key=lambda path: (len(path.parts), path.as_posix())):
        target_path = destination_root / relative
        source_path = source_root / relative
        if source_entries[relative]:
            target_path.mkdir(parents=True, exist_ok=True)
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if not target_path.is_file() or not filecmp.cmp(source_path, target_path, shallow=False):
            _copy_atomic(source_path, target_path)
        synced_files += 1

    for relative in sorted(destination_entries, key=lambda path: len(path.parts), reverse=True):
        if relative not in source_entries:
            target_path = destination_root / relative
            if destination_entries[relative]:
                target_path.rmdir()
            else:
                target_path.unlink()

    return synced_files


# --------------------------------------------------------------------------- #
# Filesystem helpers
# --------------------------------------------------------------------------- #


def _mirror_entries(root: Path) -> dict[Path, bool]:
    """Inventory all mirror paths without entering Git internals."""
    entries: dict[Path, bool] = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            relative = path.relative_to(root)
            if path.name == ".git":
                continue
            if path.is_symlink():
                raise RuntimeError(f"docs_sync_symlink_unsupported:{relative}")
            is_directory = path.is_dir()
            if not is_directory and not path.is_file():
                raise RuntimeError(f"docs_sync_file_type_unsupported:{relative}")
            entries[relative] = is_directory
            if is_directory:
                pending.append(path)
    return entries


def _copy_atomic(source: Path, destination: Path) -> None:
    """Keep the previous file intact until its replacement has copied fully."""
    with tempfile.NamedTemporaryFile(prefix=f".{destination.name}.", dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _relocate_legacy_local_files(*, source_root: Path, destination_root: Path) -> None:
    """Move old local additions out before pruning; never overwrite archive content."""
    archive_root = destination_root.parent / "numerai-community"
    for name in _LEGACY_LOCAL_PATHS:
        source = destination_root / name
        if source.exists() and not (source_root / name).exists():
            _move_local_path(source, archive_root / name)
    legacy_meta = destination_root / ".sync-meta.json"
    if legacy_meta.exists() and not (source_root / legacy_meta.name).exists():
        _move_local_path(legacy_meta, destination_root.parent / ".numerai-sync-meta.json")


def _move_local_path(source: Path, destination: Path) -> None:
    """Merge a legacy archive after deployment, failing on differing duplicates."""
    if source.is_symlink() or destination.is_symlink():
        raise RuntimeError(f"docs_sync_archive_symlink_unsupported:{source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        source.rename(destination)
    elif source.is_dir() and destination.is_dir():
        for child in source.iterdir():
            _move_local_path(child, destination / child.name)
        source.rmdir()
    elif source.is_file() and destination.is_file() and filecmp.cmp(source, destination, shallow=False):
        source.unlink()
    else:
        raise RuntimeError(f"docs_sync_archive_conflict:{source}:{destination}")


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


__all__ = ["DocsSyncResult", "sync_numerai_docs"]
