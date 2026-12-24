"""Delete runs completely: run folders, every store DB row keyed to them, and experiment manifest entries.

USAGE: numereng store delete-runs --run-id <id> [--apply]   (dry run unless --apply)
"""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from numereng.features.experiments.service import (
    ExperimentError,
    ExperimentValidationError,
    _as_str,
    _ensure_safe_id,
    _iter_experiment_manifest_paths,
    _load_manifest,
    _normalize_run_ids,
    _resolved_manifest_path,
    _update_manifest,
    _utc_now_iso,
)
from numereng.features.store import StoreError, resolve_store_root
from numereng.features.store.prune import _collect_submission_package_run_ids
from numereng.features.store.service import _connect_read_only, _connect_rw, _table_exists
from numereng.features.training.run_lock import RUN_LOCK_FILENAME, is_lock_payload_active, read_run_lock

# (table, key column) in delete order; `job_id` rows go before the jobs that name them.
_JOB_TABLES = ("run_job_logs", "run_job_events", "run_job_samples", "run_attempts", "run_jobs")
_RUN_TABLES = (
    ("run_attempts", "canonical_run_id"),
    ("run_jobs", "canonical_run_id"),
    ("run_lifecycles", "run_id"),
    ("metrics", "run_id"),
    ("run_artifacts", "run_id"),
    ("cloud_jobs", "run_id"),
    ("hpo_trials", "run_id"),
    ("ensemble_components", "run_id"),
    ("runs", "run_id"),
)


@dataclass(frozen=True)
class DeleteRunsResult:
    """What was deleted, or would be when `dry_run`. Nothing is deleted while `blocked` has reasons."""

    dry_run: bool
    run_ids: tuple[str, ...]
    run_dirs: tuple[str, ...]
    experiments: dict[str, list[str]]
    db_rows: dict[str, int]
    blocked: tuple[str, ...]


def delete_runs(
    *,
    store_root: str | Path = ".numereng",
    run_ids: Sequence[str] = (),
    experiment_id: str | None = None,
    apply: bool = False,
    allow_shared: bool = False,
) -> DeleteRunsResult:
    """Delete the named runs, or every run of one experiment. Configs and `EXPERIMENT.md` are kept."""
    if bool(run_ids) == (experiment_id is not None):
        raise ExperimentValidationError("delete_runs_scope_invalid")
    root = resolve_store_root(store_root)
    db_path = root / "numereng.db"
    try:
        targets = {_ensure_safe_id(run_id) for run_id in run_ids}
        if experiment_id is not None:
            targets = _experiment_run_ids(root, db_path, _ensure_safe_id(experiment_id))
        ordered = tuple(sorted(targets))
        if not all(run_id.strip(".") for run_id in ordered):  # "." and ".." pass the id pattern
            raise ExperimentValidationError("delete_runs_run_id_invalid")
        owners = _owning_experiments(root, targets)
        run_dirs = tuple(run_id for run_id in ordered if (root / "runs" / run_id).is_dir())
        blocked = _blocked_reasons(root, ordered, owners, experiment_id, allow_shared=allow_shared)
        db_rows = _delete_rows(db_path, ordered, apply=False)
        if apply and not blocked:
            for run_id in run_dirs:  # folders first, so a rebuild cannot bring the rows back
                shutil.rmtree(root / "runs" / run_id)
            db_rows = _delete_rows(db_path, ordered, apply=True)
            for owner in owners:
                _unlink_runs(root, owner, targets)
    except (OSError, sqlite3.Error, StoreError) as exc:
        raise ExperimentError(f"delete_runs_failed:{exc}") from exc
    return DeleteRunsResult(
        dry_run=not apply, run_ids=ordered, run_dirs=run_dirs, experiments=owners, db_rows=db_rows, blocked=blocked
    )


def _experiment_run_ids(root: Path, db_path: Path, experiment_id: str) -> set[str]:
    manifest = _load_manifest(_resolved_manifest_path(root, experiment_id))
    targets = set(_normalize_run_ids(manifest.get("runs")))
    if db_path.is_file():
        with closing(_connect_read_only(db_path)) as conn:
            targets.update(
                r[0] for r in conn.execute("SELECT run_id FROM runs WHERE experiment_id = ?", [experiment_id])
            )
    return {_ensure_safe_id(run_id) for run_id in targets}


def _owning_experiments(root: Path, targets: set[str]) -> dict[str, list[str]]:
    owners: dict[str, list[str]] = {}
    for path in _iter_experiment_manifest_paths(root, include_archived=True):
        manifest = _load_manifest(path)
        linked = targets.intersection(
            [*_normalize_run_ids(manifest.get("runs")), _as_str(manifest.get("champion_run_id")) or ""]
        )
        if linked:
            owners[path.parent.name] = sorted(linked)
    return owners


def _blocked_reasons(
    root: Path, run_ids: tuple[str, ...], owners: dict[str, list[str]], experiment_id: str | None, *, allow_shared: bool
) -> tuple[str, ...]:
    packaged = _collect_submission_package_run_ids(root)
    reasons: list[str] = []
    for run_id in run_ids:
        lock = read_run_lock(root / "runs" / run_id / RUN_LOCK_FILENAME)
        if lock and is_lock_payload_active(lock):
            reasons.append(f"{run_id}:training")
        if run_id in packaged:
            reasons.append(f"{run_id}:submission_package:{packaged[run_id]}")
        linked = [owner for owner, runs in owners.items() if run_id in runs]
        others = [owner for owner in linked if owner != experiment_id]
        if not allow_shared and (others if experiment_id is not None else len(linked) > 1):
            reasons.append(f"{run_id}:shared_with:{','.join(others)}")
    return tuple(reasons)


def _delete_rows(db_path: Path, run_ids: tuple[str, ...], *, apply: bool) -> dict[str, int]:
    """Count the rows keyed to these runs and, when `apply`, delete them in one transaction."""
    if not db_path.is_file() or not run_ids:
        return {}
    counts: dict[str, int] = {}
    with closing(_connect_rw(db_path) if apply else _connect_read_only(db_path)) as conn, conn:
        jobs: set[str] = set()
        logical: set[str] = set()
        for table in ("run_jobs", "run_attempts"):
            if _table_exists(conn, table):
                query = f"SELECT job_id, logical_run_id FROM {table} WHERE canonical_run_id IN ({_marks(run_ids)})"
                for job_id, logical_run_id in conn.execute(query, run_ids):
                    jobs.add(job_id)
                    logical.add(logical_run_id)
        scopes = [(table, "job_id", tuple(jobs)) for table in _JOB_TABLES]
        scopes += [(table, column, run_ids) for table, column in _RUN_TABLES]
        for table, column, values in scopes:
            if not values or not _table_exists(conn, table):
                continue
            where = f"FROM {table} WHERE {column} IN ({_marks(values)})"
            counts[table] = max(counts.get(table, 0), conn.execute(f"SELECT COUNT(*) {where}", values).fetchone()[0])
            if apply:
                conn.execute(f"DELETE {where}", values)
        if apply:
            if _table_exists(conn, "hpo_studies"):
                conn.execute(
                    "UPDATE hpo_studies SET best_run_id = NULL, best_trial_number = NULL, best_value = NULL, "
                    f"updated_at = ? WHERE best_run_id IN ({_marks(run_ids)})",
                    (_utc_now_iso(), *run_ids),
                )
            for logical_run_id in logical:
                conn.execute(
                    "DELETE FROM logical_runs WHERE logical_run_id = ? "
                    "AND logical_run_id NOT IN (SELECT logical_run_id FROM run_jobs WHERE logical_run_id IS NOT NULL) "
                    "AND logical_run_id NOT IN (SELECT logical_run_id FROM run_attempts)",
                    (logical_run_id,),
                )
    return {table: count for table, count in counts.items() if count}


def _marks(values: Sequence[str]) -> str:
    return ",".join("?" for _ in values)


def _unlink_runs(root: Path, experiment_id: str, targets: set[str]) -> None:
    def unlink(manifest: dict[str, object]) -> bool:
        linked = _normalize_run_ids(manifest.get("runs"))
        kept = [run_id for run_id in linked if run_id not in targets]
        champion_deleted = manifest.get("champion_run_id") in targets
        if kept == linked and not champion_deleted:
            return False
        manifest["runs"] = kept
        if champion_deleted:
            manifest["champion_run_id"] = None
        if not kept and manifest.get("status") != "archived":
            manifest["status"] = "draft"
        manifest["updated_at"] = _utc_now_iso()
        return True

    _update_manifest(root, experiment_id, unlink)


__all__ = ["DeleteRunsResult", "delete_runs"]
