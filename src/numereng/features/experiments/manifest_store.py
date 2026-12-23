"""Serialized, conditional experiment-manifest writes.

Every `experiment.json` writer in `features.experiments.service` holds one per-experiment lock
(`<store>/.locks/experiment-<id>.lock`, a singleton FileLock that is reentrant within a thread) for its whole
read-mutate-write, and replaces the manifest only while its bytes are still exactly the bytes it read
(`replace_if_unchanged`, a compare-and-swap over the read image). No writer can save a stale whole manifest over
another writer's bookkeeping, and a conditional update (closeout's holdout seal) decides on the image it writes.

Scope, stated plainly (repair-29):
- Process-crash atomicity only. A write is a flushed sibling temp file renamed over the manifest with os.replace and
  no fsync, so no power-loss durability is claimed.
- Cooperating writers are serialized by the lock. A raw writer that ignores the lock and writes between the final
  byte comparison and the rename is outside the protocol; any raw write before that comparison is detected and the
  caller retries from a fresh read.

USAGE:
    from numereng.features.experiments.manifest_store import experiment_lock, replace_if_unchanged

    with experiment_lock(store_root, "2026-01-01_example"):
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        manifest["updated_at"] = now
        if not replace_if_unchanged(manifest_path, manifest, expected=raw):
            ...  # another writer changed it after the read: retry from a fresh read
"""

from __future__ import annotations

import io
import json
import os
import stat
import tempfile
from pathlib import Path

from filelock import FileLock

# --------------------------------------------------------------------------- #
# Lock
# --------------------------------------------------------------------------- #

LOCK_DIRNAME = ".locks"
LOCK_TIMEOUT_SECONDS = 120.0
MAX_ATTEMPTS = 3


def experiment_lock(store_root: Path, experiment_id: str) -> FileLock:
    """The experiment's manifest lock: one path per experiment ID (live or archived), the same reentrant instance for
    every writer in a process, blocking up to LOCK_TIMEOUT_SECONDS (filelock.Timeout beyond)."""
    lock_dir = store_root / LOCK_DIRNAME
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(str(lock_dir / f"experiment-{experiment_id}.lock"), timeout=LOCK_TIMEOUT_SECONDS, is_singleton=True)


# The research-artifact lock of repair-31, relative to the experiment directory: superseded by research_lock's stable
# location (repair-32); kept as the name of the file an earlier session may have left behind.
RESEARCH_LOCK_PATH = Path("agentic_research") / ".research.lock"
ARCHIVE_DIRNAME = "_archive"  # features.experiments.service._ARCHIVE_DIRNAME: archived experiments' parent


def research_lock(experiments_root: Path, experiment_id: str) -> FileLock:
    """The experiment's research-artifact lock, non-blocking (timeout 0: filelock.Timeout when held), at one stable
    path per experiment ID outside both the live and the archived directory (`<experiments_root>/.locks/
    research-<id>.lock`, LOCK_DIRNAME; listing skips it: no manifest, a dot name), so taking it never creates a
    directory a move could strand. A fresh instance per call, so two holders in one process exclude each other too.
    Research and closeout take it before creating anything under the experiment and hold it while they write there;
    archive and unarchive take it before moving the directory. Before repair-32 it lived inside the moving directory:
    a closeout that read the live record before an archive recreated the former live directory to take it, blocking
    unarchive."""
    lock_dir = experiments_root / LOCK_DIRNAME
    lock_dir.mkdir(parents=True, exist_ok=True)
    return FileLock(str(lock_dir / f"research-{experiment_id}.lock"), timeout=0)


def experiments_root_of(manifest_path: Path) -> Path:
    """The experiments root an experiment manifest lives under, live (`<root>/<id>/experiment.json`) or archived
    (`<root>/_archive/<id>/experiment.json`): the research_lock location of a record read before the lock."""
    parent = manifest_path.parent.parent
    return parent.parent if parent.name == ARCHIVE_DIRNAME else parent


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #


def render(payload: dict[str, object]) -> bytes:
    """The manifest's canonical on-disk bytes (indented, sorted keys, UTF-8)."""
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def write_atomic(path: Path, payload: dict[str, object]) -> None:
    """Write `payload` to a flushed sibling temp file and rename it over `path` (no fsync: process-crash atomic)."""
    temp_name = _staged(path, payload)
    try:
        os.replace(temp_name, path)
    except BaseException as primary:
        _discard(temp_name, primary)
        raise


def replace_if_unchanged(path: Path, payload: dict[str, object], *, expected: bytes) -> bool:
    """Replace the manifest with `payload` only while its current bytes are `expected` (the bytes the caller read and
    mutated); False, with nothing written, when another writer changed it in between."""
    temp_name = _staged(path, payload)
    try:
        try:
            current = path.read_bytes()
        except FileNotFoundError:
            current = None
        if current != expected:
            Path(temp_name).unlink(missing_ok=True)
            return False
        os.replace(temp_name, path)
        return True
    except BaseException as primary:
        _discard(temp_name, primary)
        raise


def _staged(path: Path, payload: dict[str, object]) -> str:
    """A flushed sibling temp file holding `payload`, with the replaced file's permission bits (0o644 when new)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = 0o644
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    stream: io.FileIO | None = None  # owns the descriptor once constructed (a failed FileIO never closes it)
    try:
        os.fchmod(handle, mode)
        stream = io.FileIO(handle, "wb", closefd=True)
        data = memoryview(render(payload))
        while data:
            written = stream.write(data)
            if not written:
                raise OSError(f"experiment_manifest_staging_short_write:{temp_name}")
            data = data[written:]
    except BaseException as primary:
        _release(handle, stream, temp_name, primary)
        _discard(temp_name, primary)
        raise
    try:
        stream.close()
    except BaseException as primary:
        _discard(temp_name, primary)
        raise
    return temp_name


def _release(handle: int, stream: io.FileIO | None, temp_name: str, primary: BaseException) -> None:
    """Release the staging descriptor exactly once after `primary` failed the write, by its one owner (the stream once
    constructed, else the raw descriptor), never masking `primary`: a close that fails too is attached to it as a
    note. Before repair-33 the stream's context manager raised its close error over the write error."""
    try:
        if stream is None:
            os.close(handle)
        else:
            stream.close()
    except OSError as failure:
        primary.add_note(f"experiment_manifest_staging_close_failed:{temp_name}:{failure!r}")


def _discard(temp_name: str, primary: BaseException) -> None:
    """Remove a staged temp file after `primary` failed the write, never masking it: a removal that fails too is
    attached to `primary` as a note naming the error and the temp path left behind (removal cannot be guaranteed when
    unlink itself fails), and the caller re-raises `primary`. Before repair-32 the cleanup error replaced the primary
    one as the raised exception."""
    try:
        Path(temp_name).unlink(missing_ok=True)
    except OSError as cleanup:
        primary.add_note(f"experiment_manifest_temp_cleanup_failed:{temp_name}:{cleanup!r}")


__all__ = [
    "ARCHIVE_DIRNAME",
    "LOCK_DIRNAME",
    "MAX_ATTEMPTS",
    "RESEARCH_LOCK_PATH",
    "experiment_lock",
    "experiments_root_of",
    "render",
    "replace_if_unchanged",
    "research_lock",
    "write_atomic",
]
