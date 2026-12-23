"""Surface live, queued, and historical managed systemd runs in the local monitor and run-jobs APIs.

USAGE:
    merge_managed_queues(store_root, overview)
    list_managed_run_jobs(store_root, experiment_id=..., status=...)
    get_managed_run_job(store_root, job_id)
    list_managed_run_job_logs(store_root, job_id, after_id=..., limit=..., stream=...)
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import threading
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from numereng_viz.managed_progress import Progress, estimate_progress, explicit_progress, queue_receipt
from numereng_viz.store_adapter import _read_json_dict

# --------------------------------------------------------------------------- #
# Constants and patterns
# --------------------------------------------------------------------------- #

_UNIT_PREFIX = "s7n-run-"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_EXP_PATH_RE = re.compile(r"(?:^|[/\s\"'])experiments/([A-Za-z0-9._-]+)")
_EXP_FLAG_RE = re.compile(r"--(?:experiment-id|id)\s+([A-Za-z0-9._-]+)")
_EXP_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2}_[A-Za-z0-9][A-Za-z0-9_-]*)\b")
_NATIVE_CLI_RE = re.compile(r"\bnumereng\s+(?:experiment|run)\s+train\b")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SKIP_EXPERIMENTS = frozenset({"_archive", "shared", "configs"})
_SKIP_SCRIPTS = frozenset({"guard.py"})
_ACTIVE_RESULT_STATUSES = frozenset({"queued", "running"})
_LOG_TAIL_BYTES = 131_072
_JOB_FILES = ("manifest.json", "result.json")
_MAX_PROGRESS_CHARS = 96
# Transient units never restart under the same name, so an inactive answer stays true.
_INACTIVE_UNIT_TTL_SECONDS = 30.0
_inactive_units: dict[str, float] = {}
_inactive_units_lock = threading.Lock()
# Finished job folders are immutable; their history records are reused until a file changes.
_finished_records: dict[str, tuple[tuple[Any, ...], dict[str, Any] | None]] = {}
_finished_records_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Managed run discovery and systemd helpers
# --------------------------------------------------------------------------- #


def _runs_root() -> Path:
    return Path.home() / "s7n-runs"


def _iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat(timespec="seconds")


def _normalize_iso(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return text[:-1] + "+00:00" if text.endswith("Z") else text


def _unit_cgroup(unit: str) -> Path | None:
    if not hasattr(os, "getuid"):
        return None
    uid = os.getuid()
    return Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{unit}.service")


def _unit_active(unit: str) -> bool:
    """Whether a user unit is running; `systemd-run --user` units live in app.slice."""
    if not unit:
        return False
    cgroup = _unit_cgroup(unit)
    if cgroup is not None and cgroup.is_dir():
        return True  # A live cgroup proves the unit is running without spawning systemctl.
    now = time.monotonic()
    with _inactive_units_lock:
        if _inactive_units.get(unit, 0.0) > now:
            return False
    try:
        active = (
            subprocess.run(
                ["systemctl", "--user", "--quiet", "is-active", unit],
                timeout=1,
                check=False,
                capture_output=True,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if not active:
        with _inactive_units_lock:
            if len(_inactive_units) > 1024:
                _inactive_units.clear()
            _inactive_units[unit] = now + _INACTIVE_UNIT_TTL_SECONDS
    return active


def _belongs_to_store(job_dir: Path, manifest: dict[str, Any], store_root: Path) -> bool:
    worktree_store = job_dir / "src" / store_root.name
    if worktree_store.exists() or worktree_store.is_symlink():
        try:
            return worktree_store.resolve() == store_root
        except OSError:
            return False

    repo_raw = manifest.get("repo")
    if not isinstance(repo_raw, str) or not repo_raw.strip():
        return False
    repo = Path(repo_raw)
    shared = manifest.get("shared_paths")
    candidates: list[Path] = []
    if isinstance(shared, list):
        candidates.extend(repo / str(item) for item in shared if isinstance(item, str) and item.strip())
    candidates.append(repo / store_root.name)
    for candidate in candidates:
        try:
            if candidate.resolve() == store_root:
                return True
        except OSError:
            continue
    return False


def _running_here(job_dir: Path, store_root: Path) -> bool:
    manifest = _read_json_dict(job_dir / "manifest.json")
    if not _belongs_to_store(job_dir, manifest, store_root):
        return False
    if _read_json_dict(job_dir / "result.json").get("status") != "running":
        return False
    unit = f"{_UNIT_PREFIX}{job_dir.name}"
    if manifest.get("unit") != unit:
        return False
    return _unit_active(unit)


def _normalize_status(raw_status: Any, *, unit: str) -> tuple[str, str | None]:
    raw = str(raw_status or "").strip().lower()
    if raw in _ACTIVE_RESULT_STATUSES:
        if _unit_active(unit):
            return raw, None
        return "stale", "unit_inactive"
    if raw == "succeeded":
        return "completed", "completed"
    if raw in {"cancelled", "canceled"}:
        return "canceled", "canceled"
    if raw in {"failed", "oom", "lost"}:
        return "failed", raw
    return raw or "unknown", raw or None


# --------------------------------------------------------------------------- #
# Command attribution, log telemetry, and live memory
# --------------------------------------------------------------------------- #


def _extract_experiment_id(command: str, known_experiments: set[str] | None = None) -> str | None:
    if not command:
        return None
    candidates: list[str] = []
    for pattern in (_EXP_PATH_RE, _EXP_FLAG_RE, _EXP_DATE_RE):
        for match in pattern.finditer(command):
            candidate = match.group(1).strip().rstrip("/.,;:'\"")
            if candidate and candidate not in _SKIP_EXPERIMENTS and candidate not in candidates:
                candidates.append(candidate)
    if not candidates:
        return None
    if known_experiments:
        for candidate in candidates:
            if candidate in known_experiments:
                return candidate
    return candidates[0]


@lru_cache(maxsize=1024)
def _format_command_label(command: str) -> str:
    if not command:
        return "managed job"
    segments = [seg.strip() for seg in re.split(r";|&&", command) if seg.strip()]
    scripts: list[str] = []
    for segment in segments:
        try:
            tokens = shlex.split(segment)
        except ValueError:
            tokens = segment.split()
        for idx, token in enumerate(tokens):
            if not token.endswith(".py"):
                continue
            name = Path(token).name
            if name in _SKIP_SCRIPTS:
                continue
            label = name
            if idx + 1 < len(tokens):
                nxt = tokens[idx + 1]
                if nxt and not nxt.startswith("-") and "/" not in nxt and len(nxt) <= 24:
                    label = f"{name} {nxt}"
            if label not in scripts:
                scripts.append(label)
    if scripts:
        return " + ".join(scripts[:3]) + (f" (+{len(scripts) - 3})" if len(scripts) > 3 else "")

    cleaned = command
    for prefix in (r"set\s+-[a-z]+\s*;?", r"export\s+[^;]+;?", r"env\s+(?:[A-Z0-9_]+=\S*\s+)+", r"exec\s+"):
        cleaned = re.sub(rf"^\s*{prefix}\s*", "", cleaned)
    cleaned = re.sub(r"\buv\s+run\s+(?:--locked\s+)?", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.replace("/", " ").replace("\\", " ")
    return (cleaned[:69] + "...") if len(cleaned) > 72 else (cleaned or "managed job")


def _format_bytes(raw_bytes: int | float | None) -> str | None:
    if raw_bytes is None or raw_bytes <= 0:
        return None
    gb = float(raw_bytes) / (1024**3)
    if gb >= 1.0:
        return f"{gb:.1f} GB"
    return f"{float(raw_bytes) / (1024**2):.0f} MB"


def _live_memory_label(unit: str, manifest: dict[str, Any]) -> str | None:
    cgroup_dir = _unit_cgroup(unit) if unit else None
    if cgroup_dir is None:
        return None
    current_path = cgroup_dir / "memory.current"
    try:
        current_bytes = int(current_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    current_text = _format_bytes(current_bytes)
    if not current_text:
        return None
    mem_max = str(manifest.get("memory_max") or "").strip()
    return f"{current_text}/{mem_max} RAM" if mem_max else f"{current_text} RAM"


def _log_tail(log_path: Path) -> tuple[list[str], str | None]:
    try:
        with log_path.open("rb") as handle:
            stat = os.fstat(handle.fileno())
            handle.seek(max(0, stat.st_size - _LOG_TAIL_BYTES))
            raw = handle.read(_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return [], None
    return [_ANSI_RE.sub("", line).strip() for line in raw.splitlines()], _iso_utc(stat.st_mtime)


def _last_message(lines: list[str]) -> str:
    for line in reversed(lines):
        if not line or line in {"{", "}", "[", "]", "},"} or set(line) <= {"-", "=", "_", "*", " "}:
            continue
        if line.startswith(('{"returncode":', '{"event":')):
            continue
        cleaned = " ".join(line.strip("= ").split())
        if len(cleaned) > _MAX_PROGRESS_CHARS:
            return cleaned[: _MAX_PROGRESS_CHARS - 1].rstrip() + "…"
        if cleaned:
            return cleaned
    return "Running"


def _active_progress(
    *, status: str, job_dir: Path, store_root: Path, unit: str, manifest: dict[str, Any]
) -> tuple[Progress | None, str, str | None]:
    if status == "queued":
        min_free = _format_bytes(manifest.get("min_free_bytes"))
        label = f"Waiting for {min_free} free RAM" if min_free else "Queued for host memory"
        return None, label, _normalize_iso(manifest.get("submitted_at"))

    lines, updated = _log_tail(job_dir / "job.log")
    path = job_dir / "progress.json"
    sidecar = _read_json_dict(path)
    progress = explicit_progress(sidecar, lines)
    if sidecar:
        try:
            updated = max(updated or "", _iso_utc(path.stat().st_mtime))
        except OSError:
            pass
    if not progress:
        receipt = queue_receipt(store_root, job_dir)
        progress = estimate_progress(lines, receipt)
        if stamp := _normalize_iso(receipt.get("updated_at")):
            updated = max(updated or "", stamp)
    label = progress.label if progress else _last_message(lines)
    memory = _live_memory_label(unit, manifest)
    return progress, f"{label} · {memory}" if memory else label, updated


def _known_experiment_ids(store_root: Path) -> set[str]:
    experiments_dir = store_root / "experiments"
    if not experiments_dir.is_dir():
        return set()
    return {entry.name for entry in experiments_dir.iterdir() if entry.is_dir() and entry.name not in _SKIP_EXPERIMENTS}


# --------------------------------------------------------------------------- #
# Live monitor overview merge
# --------------------------------------------------------------------------- #


def _ensure_live_card(
    *,
    overview: dict[str, Any],
    experiments: dict[str, dict[str, Any]],
    live: dict[str, dict[str, Any]],
    experiment_id: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    experiment = experiments.get(experiment_id)
    card = live.get(experiment_id)
    if card is None:
        if experiment is not None:
            card = {k: experiment.get(k) for k in ("experiment_id", "name", "status", "tags", "attention_state")}
        else:
            card = {
                "experiment_id": experiment_id,
                "name": "Managed Jobs" if experiment_id == "managed-jobs" else experiment_id,
                "status": "active",
                "tags": [],
                "attention_state": "none",
            }
        card.update(runs=[], live_run_count=0, queued_run_count=0, aggregate_progress_percent=None)
        live[experiment_id] = card
        overview["live_experiments"].append(card)
    return card, experiment


def _refresh_card_counts(
    card: dict[str, Any],
    experiment: dict[str, Any] | None,
    activity: str,
) -> None:
    values = [r["progress_percent"] for r in card["runs"] if isinstance(r.get("progress_percent"), (int, float))]
    card["aggregate_progress_percent"] = sum(values) / len(values) if values else None
    card["live_run_count"] = len(card["runs"])
    card["queued_run_count"] = sum(1 for row in card["runs"] if str(row.get("status") or "").lower() == "queued")
    latest = max(str(card.get("latest_activity_at") or ""), activity)
    card["latest_activity_at"] = latest
    if experiment is not None:
        experiment.update(
            has_live=True,
            live_run_count=card["live_run_count"],
            latest_activity_at=max(str(experiment.get("latest_activity_at") or ""), latest),
        )


def merge_managed_queues(store_root: Path, overview: dict[str, Any]) -> None:
    jobs = _runs_root()
    if not jobs.is_dir():
        return
    store_root = store_root.resolve()
    experiments = {item["experiment_id"]: item for item in overview["experiments"]}
    live = {item["experiment_id"]: item for item in overview["live_experiments"]}
    covered_job_ids: set[str] = set()

    # 1. Experiment-owned overnight queue stage receipts (finer stage detail when present).
    for path in (store_root / "experiments").glob("*/analysis/overnight/*/status.json"):
        experiment_id = path.parents[3].name
        job_id = path.parent.name
        if experiment_id not in experiments or not _running_here(jobs / job_id, store_root):
            continue
        state = _read_json_dict(path)
        stages = state.get("stages")
        if not isinstance(stages, dict):
            continue
        for name, stage in stages.items():
            if not isinstance(stage, dict) or stage.get("status") not in {"starting", "scoring", "training"}:
                continue
            card, experiment = _ensure_live_card(
                overview=overview,
                experiments=experiments,
                live=live,
                experiment_id=experiment_id,
            )
            active = stage.get("active")
            if active and any(Path(str(r.get("config_label"))).stem == active for r in card["runs"]):
                covered_job_ids.add(job_id)
                continue  # Native fit telemetry has finer progress for this same child.
            scoring = stage["status"] == "scoring"
            label = str(active or name).replace("_", " ")
            card["runs"].append(
                {
                    "run_id": f"queue:{job_id}:{name}",
                    "job_id": job_id,
                    "config_id": None,
                    "config_label": f"{label} · overnight queue",
                    "status": "running",
                    "current_stage": "score_predictions_post_run" if scoring else stage["status"],
                    "progress_percent": None,
                    "progress_label": None,
                    "updated_at": state.get("updated_at"),
                    "terminal_reason": None,
                    "backend": "managed",
                }
            )
            covered_job_ids.add(job_id)
            _refresh_card_counts(card, experiment, str(state.get("updated_at") or ""))

    # 2. General active/queued managed systemd runs belonging to this store.
    known_ids = set(experiments.keys()) | _known_experiment_ids(store_root)
    for job_dir in sorted((entry for entry in jobs.iterdir() if entry.is_dir()), key=lambda p: p.name, reverse=True):
        job_id = job_dir.name
        if job_id in covered_job_ids:
            continue
        result = _read_json_dict(job_dir / "result.json")
        raw_status = str(result.get("status") or "").strip().lower()
        if raw_status not in _ACTIVE_RESULT_STATUSES:
            continue
        manifest = _read_json_dict(job_dir / "manifest.json")
        if not _belongs_to_store(job_dir, manifest, store_root):
            continue
        unit = str(manifest.get("unit") or f"{_UNIT_PREFIX}{job_id}")
        if unit != f"{_UNIT_PREFIX}{job_id}" or not _unit_active(unit):
            continue

        command = str(manifest.get("command") or "")
        inferred_experiment_id = _extract_experiment_id(command, known_ids)
        experiment_id = inferred_experiment_id or "managed-jobs"
        existing_card = live.get(experiment_id)
        if (
            _NATIVE_CLI_RE.search(command)
            and existing_card is not None
            and any(
                not str(run.get("run_id") or "").startswith(("managed:", "queue:"))
                for run in existing_card.get("runs", [])
            )
        ):
            continue  # Native run lifecycle already reports finer telemetry for this CLI invocation.

        card, experiment = _ensure_live_card(
            overview=overview,
            experiments=experiments,
            live=live,
            experiment_id=experiment_id,
        )
        label = _format_command_label(command)
        progress, progress_label, log_mtime = _active_progress(
            store_root=store_root,
            status=raw_status,
            job_dir=job_dir,
            unit=unit,
            manifest=manifest,
        )
        updated_at = max(
            filter(
                None,
                (
                    log_mtime,
                    _normalize_iso(result.get("started_at")),
                    _normalize_iso(manifest.get("submitted_at")),
                ),
            ),
            default=None,
        )
        detail_href = f"/experiments/{experiment_id}?tab=runops" if experiment is not None else None
        card["runs"].append(
            {
                "run_id": f"managed:{job_id}",
                "job_id": job_id,
                "config_id": label,
                "config_label": label,
                "status": raw_status,
                "current_stage": progress.stage if progress else ("queued" if raw_status == "queued" else "training"),
                "fold": progress.fold if progress else None,
                "progress_mode": progress.mode if progress else "indeterminate",
                "progress_percent": progress.percent if progress else None,
                "progress_label": progress_label,
                "updated_at": updated_at,
                "terminal_reason": None,
                "backend": "managed",
                "detail_href": detail_href,
            }
        )
        _refresh_card_counts(card, experiment, str(updated_at or ""))


# --------------------------------------------------------------------------- #
# Managed run history and log endpoints (/api/run-jobs)
# --------------------------------------------------------------------------- #


def _build_managed_job_record(
    *,
    job_dir: Path,
    manifest: dict[str, Any],
    result: dict[str, Any],
    known_experiments: set[str],
) -> dict[str, Any]:
    job_id = job_dir.name
    command = str(manifest.get("command") or "")
    unit = str(manifest.get("unit") or f"{_UNIT_PREFIX}{job_id}")
    status, terminal_reason = _normalize_status(result.get("status"), unit=unit)
    experiment_id = _extract_experiment_id(command, known_experiments)
    label = _format_command_label(command)

    submitted_at = _normalize_iso(manifest.get("submitted_at"))
    started_at = _normalize_iso(result.get("started_at"))
    finished_at = _normalize_iso(result.get("finished_at"))
    created_at = submitted_at or started_at or finished_at or ""
    updated_at = finished_at or started_at or submitted_at or ""

    error_payload: dict[str, Any] | None = None
    if status in {"failed", "stale"}:
        error_payload = {
            "status": result.get("status"),
            "exit_code": result.get("exit_code"),
            "reason": terminal_reason,
        }

    return {
        "job_id": job_id,
        "batch_id": f"managed-{job_id}",
        "experiment_id": experiment_id,
        "logical_run_id": f"managed-{job_id}",
        "operation_type": "run",
        "attempt_no": 1,
        "attempt_id": f"managed-{job_id}-1",
        "config_id": label,
        "config_source": "managed",
        "config_path": command,
        "config_sha256": str(manifest.get("sha") or ""),
        "request": {
            "command": command,
            "sha": manifest.get("sha"),
            "host": manifest.get("host"),
            "unit": unit,
            "memory_max": manifest.get("memory_max"),
            "memory_peak_bytes": result.get("memory_peak_bytes"),
            "elapsed_s": result.get("elapsed_s"),
        },
        "job_type": "managed",
        "progress_percent": 100.0 if status == "completed" else None,
        "status": status,
        "queue_name": "managed",
        "priority": 0,
        "created_at": created_at,
        "queued_at": submitted_at or created_at,
        "started_at": started_at,
        "finished_at": finished_at,
        "updated_at": updated_at,
        "worker_id": str(manifest.get("host") or "managed"),
        "pid": None,
        "exit_code": result.get("exit_code") if isinstance(result.get("exit_code"), int) else None,
        "signal": None,
        "backend": "managed",
        "tier": None,
        "budget": None,
        "timeout_seconds": None,
        "canonical_run_id": None,
        "external_run_id": unit,
        "run_dir": str(job_dir),
        "cancel_requested": 1 if status == "canceled" else 0,
        "cancel_requested_at": None,
        "terminal_reason": terminal_reason,
        "terminal_detail_json": "{}",
        "error": error_payload,
        "queue_position": None,
    }


def list_managed_run_jobs(
    store_root: Path,
    *,
    experiment_id: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    jobs = _runs_root()
    if not jobs.is_dir():
        return []
    store_root = store_root.resolve()
    known_experiments = _known_experiment_ids(store_root)
    status_filter = status.strip().lower() if isinstance(status, str) and status.strip() else None

    known_key = hash(frozenset(known_experiments))
    items: list[dict[str, Any]] = []
    for job_dir in sorted((entry for entry in jobs.iterdir() if entry.is_dir()), key=lambda p: p.name, reverse=True):
        record = _history_record(
            job_dir, store_root=store_root, known_experiments=known_experiments, known_key=known_key
        )
        if record is None:
            continue
        if experiment_id is not None and record["experiment_id"] != experiment_id:
            continue
        if status_filter is not None and record["status"] != status_filter:
            continue
        items.append(record)

    items.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("job_id") or "")), reverse=True)
    return items


def _history_record(
    job_dir: Path,
    *,
    store_root: Path,
    known_experiments: set[str],
    known_key: int,
) -> dict[str, Any] | None:
    """One history row, or None for another store's job or a native CLI run."""
    key = (str(store_root), known_key, *(_mtime_ns(path) for path in (job_dir, *(job_dir / n for n in _JOB_FILES))))
    cache_key = str(job_dir)
    with _finished_records_lock:
        cached = _finished_records.get(cache_key)
    if cached is not None and cached[0] == key:
        return dict(cached[1]) if cached[1] is not None else None

    manifest = _read_json_dict(job_dir / "manifest.json")
    record: dict[str, Any] | None = None
    if manifest and _belongs_to_store(job_dir, manifest, store_root):
        command = str(manifest.get("command") or "")
        if not _NATIVE_CLI_RE.search(command):
            result = _read_json_dict(job_dir / "result.json")
            record = _build_managed_job_record(
                job_dir=job_dir,
                manifest=manifest,
                result=result,
                known_experiments=known_experiments,
            )
            # Active rows depend on live unit state, so only settled rows are reused.
            if str(result.get("status") or "").strip().lower() in _ACTIVE_RESULT_STATUSES:
                return record
    with _finished_records_lock:
        _finished_records[cache_key] = (key, record)
    return dict(record) if record is not None else None


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def get_managed_run_job(store_root: Path, job_id: str) -> dict[str, Any] | None:
    if not job_id or not _JOB_ID_RE.match(job_id):
        return None
    jobs = _runs_root()
    job_dir = jobs / job_id
    if not job_dir.is_dir():
        return None
    store_root = store_root.resolve()
    manifest = _read_json_dict(job_dir / "manifest.json")
    if not manifest or not _belongs_to_store(job_dir, manifest, store_root):
        return None
    result = _read_json_dict(job_dir / "result.json")
    return _build_managed_job_record(
        job_dir=job_dir,
        manifest=manifest,
        result=result,
        known_experiments=_known_experiment_ids(store_root),
    )


def list_managed_run_job_logs(
    store_root: Path,
    job_id: str,
    *,
    after_id: int | None,
    limit: int,
    stream: str = "all",
) -> list[dict[str, Any]]:
    if stream not in {"", "all", "stdout"}:
        return []
    record = get_managed_run_job(store_root, job_id)
    if record is None:
        return []
    log_path = _runs_root() / job_id / "job.log"
    if not log_path.is_file():
        return []
    try:
        mtime_iso = _iso_utc(log_path.stat().st_mtime)
        raw_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    total = len(raw_lines)
    if after_id is None:
        start_idx = max(0, total - limit)
        end_idx = total
    else:
        start_idx = max(0, int(after_id))
        end_idx = min(total, start_idx + limit)

    payload: list[dict[str, Any]] = []
    for idx in range(start_idx, end_idx):
        line_no = idx + 1
        payload.append(
            {
                "id": line_no,
                "job_id": job_id,
                "line_no": line_no,
                "stream": "stdout",
                "line": _ANSI_RE.sub("", raw_lines[idx]),
                "created_at": mtime_iso,
            }
        )
    return payload
