"""Exclusive run locks with conservative recovery after a local process dies.

USAGE: lock = acquire_run_lock(run_dir=path, run_id=run_id, attempt_id=attempt_id)
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import socket
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from filelock import BaseFileLock, FileLock, Timeout

from numereng.features.training.errors import TrainingError

RUN_LOCK_FILENAME = ".train.lock"
RUN_GUARD_FILENAME = ".train.lock.guard"

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Exclusive acquisition and ownership
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RunLock:
    """In-memory handle for one acquired run lock file."""

    run_id: str
    path: Path
    metadata: dict[str, object]
    process_lock: BaseFileLock | None = None


def resolve_run_lock_path(run_dir: Path) -> Path:
    """Resolve canonical run lock path for one run directory."""
    return run_dir / RUN_LOCK_FILENAME


def build_local_attempt_id(run_id: str) -> str:
    """Build a unique local attempt identifier for run-local logging."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{run_id}-{timestamp}-pid{os.getpid()}"


def acquire_run_lock(
    *,
    run_dir: Path,
    run_id: str,
    attempt_id: str,
    recover_stale: bool = False,
) -> RunLock:
    """Acquire exclusive run lock file for one deterministic run ID."""
    lock_path = resolve_run_lock_path(run_dir)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, object] = {
        "run_id": run_id,
        "attempt_id": attempt_id,
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "created_at": datetime.now(UTC).isoformat(),
    }

    # Serialize stale-marker recovery as well as normal acquisition. This kernel
    # lock is released on process death; the metadata marker records its owner.
    process_lock = FileLock(run_dir / RUN_GUARD_FILENAME, timeout=0)
    try:
        process_lock.acquire()
    except Timeout as exc:
        existing = read_run_lock(lock_path)
        owner = _lock_owner_label(existing)
        raise TrainingError(f"training_run_lock_exists:{run_id}:{owner}") from exc
    try:
        if lock_path.exists():
            existing = read_run_lock(lock_path)
            pid = existing.get("pid")
            if (
                recover_stale
                and existing.get("host") == socket.gethostname()
                and isinstance(pid, int)
                and pid > 0
                and not is_pid_alive(pid)
            ):
                lock_path.unlink()
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            owner = _lock_owner_label(read_run_lock(lock_path))
            raise TrainingError(f"training_run_lock_exists:{run_id}:{owner}") from exc
        payload = json.dumps(metadata, indent=2, sort_keys=True)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"{payload}\n")
        return RunLock(run_id=run_id, path=lock_path, metadata=metadata, process_lock=process_lock)
    except BaseException:
        process_lock.release()
        raise


def release_run_lock(lock: RunLock | None) -> None:
    """Release one run lock file."""
    if lock is None:
        return
    try:
        if read_run_lock(lock.path).get("attempt_id") == lock.metadata.get("attempt_id"):
            lock.path.unlink(missing_ok=True)
    except Exception:
        logger.exception("failed to release run lock: %s", lock.path)
    finally:
        if lock.process_lock is not None:
            lock.process_lock.release()


# --------------------------------------------------------------------------- #
# Owner metadata and liveness
# --------------------------------------------------------------------------- #


def read_run_lock(lock_path: Path) -> dict[str, object]:
    """Read run lock payload mapping from disk."""
    if not lock_path.is_file():
        return {}
    try:
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def is_lock_payload_active(payload: dict[str, object]) -> bool:
    """Return whether lock owner PID appears alive on this host."""
    pid = payload.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return False
    return is_pid_alive(pid)


def is_pid_alive(pid: int) -> bool:
    """Best-effort local PID liveness check."""
    if pid <= 0:
        return False
    if os.name == "nt":
        return _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        # Permission errors or other inconclusive failures do not prove death.
        return True


def _windows_pid_alive(pid: int) -> bool:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    process_query_limited_information = 0x1000
    still_active = 259

    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if handle == 0:
        # ERROR_INVALID_PARAMETER is returned for a PID that does not exist.
        # Access denied and other failures must not authorize stale recovery.
        return ctypes.get_last_error() != 87

    try:
        exit_code = ctypes.c_ulong()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) == 0:
            return True
        return exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _lock_owner_label(payload: dict[str, object]) -> str:
    attempt_id = payload.get("attempt_id")
    pid = payload.get("pid")
    host = payload.get("host")
    parts: list[str] = []
    if isinstance(attempt_id, str) and attempt_id:
        parts.append(f"attempt_id={attempt_id}")
    if isinstance(pid, int):
        parts.append(f"pid={pid}")
    if isinstance(host, str) and host:
        parts.append(f"host={host}")
    if not parts:
        return "owner=unknown"
    return ",".join(parts)
