"""Publish canonical Unity evaluation runs from per-date comparison parquets.

Bridges custom-harness Unity experiments (ensemble sweeps, post-hoc neutralization,
kernel / neural / custom-objective evaluators) into first-class `numereng` runs under
`<store>/runs/<run_id>/`, SQLite (`runs`, `metrics`, `run_artifacts`, `experiments`),
and `<store>/experiments/<id>/experiment.json` so workspace-wide views (`/experiments`,
FrontierChart, Progress, Performance, Run Ops) reflect every full-history experiment.

USAGE:
    from numereng.features.store import publish_unity_eval_runs

    result = publish_unity_eval_runs(
        store_root="db",
        experiment_id="<experiment_id>",
        comparison_dir="db/experiments/<experiment_id>/analysis/comparison",
        exclude_prefixes=("ref_", "parent_"),
    )
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from numereng.config.datasets import UNITY_PRIMARY_METRIC, is_unity, scoring_contract
from numereng.features.store.service import (
    StoreError,
    index_run,
    resolve_store_root,
    upsert_experiment,
)

# --------------------------------------------------------------------------- #
# Constants and public result records
# --------------------------------------------------------------------------- #

DEFAULT_MIN_UNITY_EVAL_DATES = 500
_REQUIRED_METRIC_FILES: tuple[tuple[str, str], ...] = (
    ("ncorr", "ncorr.parquet"),
    ("neutral_benchmark_contribution", "neutral_benchmark_contribution.parquet"),
)
_OPTIONAL_METRIC_FILES: tuple[tuple[str, str], ...] = (
    ("neutral_churn", "neutral_churn.parquet"),
    ("nmmc", "nmmc.parquet"),
)
_SAFE_EXPERIMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SEED_TAG_PREFIX_RE = re.compile(r"^seed_([A-Za-z0-9]+)_s(\d+)_(.+)$")
_SEED_PREFIX_RE = re.compile(r"^seed_s(\d+)_(.+)$")
_SHORT_SEED_PREFIX_RE = re.compile(r"^s(\d+)_(.+)$")
_SEED_SUFFIX_RE = re.compile(r"^(.+)_s(\d+)$")
_ROUND_PREFIX_RE = re.compile(r"^r\d+_")


@dataclass(frozen=True)
class StorePublishUnityEvalRun:
    """One candidate published (or planned in dry-run) as a canonical Unity evaluation run."""

    run_id: str
    source_column: str
    run_name: str
    seed: int | None
    model_type: str
    target_col: str
    n_dates: int
    first_date: str
    last_date: str
    nbmc_last_200_mean: float | None
    nbmc_mean: float | None
    ncorr_last_200_mean: float | None
    neutral_churn_last_200_mean: float | None
    action: str


@dataclass(frozen=True)
class StorePublishUnityEvalResult:
    """Summary returned by `publish_unity_eval_runs`."""

    store_root: Path
    experiment_id: str
    comparison_dir: Path
    dry_run: bool
    published_count: int
    updated_count: int
    experiment_runs_total: int
    runs: tuple[StorePublishUnityEvalRun, ...]


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #


def publish_unity_eval_runs(
    *,
    store_root: str | Path = ".numereng",
    experiment_id: str,
    comparison_dir: str | Path,
    include_cols: Sequence[str] | None = None,
    exclude_prefixes: Sequence[str] = (),
    rename_map: Mapping[str, str] | None = None,
    normalize_seed_suffix: bool = True,
    model_type: str = "UnityEvaluation",
    model_type_map: Mapping[str, str] | None = None,
    target_col: str | None = None,
    target_col_map: Mapping[str, str] | None = None,
    feature_set: str = "all",
    data_version: str = "v6.0",
    created_at: str | None = None,
    min_dates: int = DEFAULT_MIN_UNITY_EVAL_DATES,
    evaluation_partition: str | None = None,
    dry_run: bool = False,
) -> StorePublishUnityEvalResult:
    """Materialize canonical Unity scoring runs from per-date comparison parquets and index them."""
    from numereng.features.scoring.artifacts import persist_scoring_artifacts
    from numereng.features.scoring.metrics import _build_run_metric_series_frame
    from numereng.features.scoring.models import ScoringArtifactBundle
    from numereng.features.scoring.unity import UNITY_TARGET, summarize_unity_scores

    if not _SAFE_EXPERIMENT_ID_RE.fullmatch(experiment_id.strip()):
        raise StoreError(f"unity_eval_experiment_id_invalid:{experiment_id}")
    if not is_unity(data_version):
        raise StoreError(f"unity_eval_data_version_invalid:{data_version}")
    if min_dates < 1:
        raise StoreError(f"unity_eval_min_dates_invalid:{min_dates}")
    normalized_partition = _as_nonempty_str(evaluation_partition)
    if normalized_partition is not None and not _SAFE_EXPERIMENT_ID_RE.fullmatch(normalized_partition):
        raise StoreError(f"unity_eval_partition_invalid:{evaluation_partition}")

    resolved_store_root = resolve_store_root(store_root)
    manifest_path = resolved_store_root / "experiments" / experiment_id / "experiment.json"
    if not manifest_path.is_file():
        raise StoreError(f"unity_eval_experiment_not_found:{experiment_id}")
    experiment_manifest = _load_json_dict(manifest_path, error_code="unity_eval_experiment_manifest_invalid")

    resolved_comparison_dir = _resolve_comparison_dir(
        comparison_dir=comparison_dir,
        experiment_dir=manifest_path.parent,
    )
    metric_tables = _load_comparison_tables(resolved_comparison_dir)
    selected_columns = _select_columns(
        metric_tables=metric_tables,
        include_cols=include_cols,
        exclude_prefixes=exclude_prefixes,
    )
    if not selected_columns:
        raise StoreError(f"unity_eval_no_candidates_selected:{resolved_comparison_dir}")

    normalized = _normalize_candidates(
        columns=selected_columns,
        rename_map=rename_map or {},
        normalize_seed_suffix=normalize_seed_suffix,
    )

    default_target = target_col or UNITY_TARGET
    contract = scoring_contract(data_version)
    run_timestamp = (
        created_at
        or _as_nonempty_str(experiment_manifest.get("updated_at"))
        or _as_nonempty_str(experiment_manifest.get("created_at"))
        or datetime.now(UTC).isoformat()
    )
    host = socket.gethostname()
    comparison_ref = _relative_display(resolved_comparison_dir, resolved_store_root)

    planned_records: list[StorePublishUnityEvalRun] = []
    published_ids: list[str] = []
    published_count = 0
    updated_count = 0

    for source_col, run_name, seed in normalized:
        per_metric_frames = _extract_candidate_frames(
            metric_tables=metric_tables,
            source_col=source_col,
            min_dates=min_dates,
        )
        summaries = summarize_unity_scores(per_metric_frames)
        nbmc_frame = per_metric_frames["neutral_benchmark_contribution"]
        n_dates = int(len(nbmc_frame))
        first_date = str(nbmc_frame.index[0])
        last_date = str(nbmc_frame.index[-1])

        cand_model_type = (model_type_map or {}).get(source_col) or (model_type_map or {}).get(run_name) or model_type
        cand_target_col = (
            (target_col_map or {}).get(source_col) or (target_col_map or {}).get(run_name) or default_target
        )

        run_id = _deterministic_run_id(
            experiment_id=experiment_id,
            run_name=run_name,
            evaluation_partition=normalized_partition,
        )
        run_dir = resolved_store_root / "runs" / run_id
        action = _classify_run_action(run_dir=run_dir, experiment_id=experiment_id, run_id=run_id)

        metrics_payload = _summaries_to_metrics_payload(summaries)
        nbmc_200_mean = _nested_float(metrics_payload, "neutral_benchmark_contribution_last_200_dates", "mean")
        nbmc_mean = _nested_float(metrics_payload, "neutral_benchmark_contribution", "mean")
        ncorr_200_mean = _nested_float(metrics_payload, "ncorr_last_200_dates", "mean")
        churn_200_mean = _nested_float(metrics_payload, "neutral_churn_last_200_dates", "mean")

        if not dry_run:
            resolved_payload = _build_resolved_payload(
                experiment_id=experiment_id,
                run_name=run_name,
                source_col=source_col,
                comparison_ref=comparison_ref,
                data_version=data_version,
                feature_set=feature_set,
                target_col=cand_target_col,
                model_type=cand_model_type,
                seed=seed,
                evaluation_partition=normalized_partition,
            )
            config_hash = hashlib.sha256(
                json.dumps(resolved_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            run_hash = hashlib.sha256(f"{run_id}\0{config_hash}".encode()).hexdigest()

            series_input = {
                key: frame.rename(columns={"prediction": "value"}).reset_index()
                for key, frame in per_metric_frames.items()
            }
            series_frame = _build_run_metric_series_frame(
                metric_frames=series_input,
                run_id=run_id,
                config_hash=config_hash,
                seed=seed,
                target_col=cand_target_col,
                payout_target_col=UNITY_TARGET,
                prediction_col="prediction",
            )
            series_frame["scoring_contract"] = contract

            core_summary_row: dict[str, Any] = {
                "run_id": run_id,
                "config_hash": config_hash,
                "seed": seed,
                "target_col": cand_target_col,
                "payout_target_col": UNITY_TARGET,
                "prediction_col": "prediction",
                "scoring_contract": contract,
            }
            for metric_name, summary_df in summaries.items():
                core_summary_row.update(
                    {f"{metric_name}_{stat}": _json_scalar(val) for stat, val in summary_df.iloc[0].items()}
                )

            omissions = {"post_training_full": "legacy_feature_neutral_diagnostics_not_applicable_to_unity"}
            if "nmmc" not in per_metric_frames:
                omissions["nmmc"] = "matched_meta_model_unavailable"
            scoring_manifest: dict[str, object] = {
                "schema_version": "3",
                "summary_windows_version": 1,
                "contribution_folds_version": 1,
                "scoring_contract": contract,
                "data_version": data_version,
                "metric_keys": sorted(per_metric_frames),
                "research_objective": UNITY_PRIMARY_METRIC,
                "cumulative_derivation": "cumsum_over_sorted_era",
                "target_families": {"native_target": cand_target_col, "payout_target": UNITY_TARGET},
                "post_fold_available": False,
                "post_training_full_available": False,
                "stages": {
                    "emitted": ["post_training_core_summary", "run_metric_series"],
                    "omissions": omissions,
                },
            }

            run_dir.mkdir(parents=True, exist_ok=True)
            bundle = ScoringArtifactBundle(
                series_frames={},
                manifest=scoring_manifest,
                stage_frames={
                    "run_metric_series": series_frame,
                    "post_training_core_summary": pd.DataFrame([core_summary_row]),
                },
            )
            persisted = persist_scoring_artifacts(
                bundle,
                scoring_dir=run_dir / "artifacts" / "scoring",
                output_dir=run_dir,
                selected_stage="post_training_core",
            )

            results_payload: dict[str, Any] = {
                "run_id": run_id,
                "run_type": "evaluation",
                "experiment_id": experiment_id,
                "run_name": run_name,
                "source_column": source_col,
                "comparison_dir": comparison_ref,
                **({"evaluation_partition": normalized_partition} if normalized_partition is not None else {}),
                "date_range": {"first_date": first_date, "last_date": last_date, "n_dates": n_dates},
                "metrics": metrics_payload,
            }
            execution_metadata: dict[str, Any] = {
                "source": "api.store.publish_unity_eval",
                "comparison_dir": comparison_ref,
                "source_column": source_col,
            }
            if normalized_partition is not None:
                execution_metadata["evaluation_partition"] = normalized_partition
            run_manifest: dict[str, Any] = {
                "run_id": run_id,
                "run_hash": run_hash,
                "run_type": "evaluation",
                "status": "FINISHED",
                "experiment_id": experiment_id,
                "run_name": run_name,
                "created_at": run_timestamp,
                "finished_at": run_timestamp,
                "config": {"hash": config_hash, "path": comparison_ref},
                "config_hash": config_hash,
                "data": {
                    "version": data_version,
                    "data_version": data_version,
                    "target_col": cand_target_col,
                    "payout_target_col": UNITY_TARGET,
                    "feature_set": feature_set,
                },
                "model": {
                    "type": cand_model_type,
                    **({"seed": seed, "params": {"seed": seed}} if seed is not None else {}),
                },
                **(
                    {"training": {"evaluation_partition": normalized_partition}}
                    if normalized_partition is not None
                    else {}
                ),
                "artifacts": {
                    "metrics": "metrics.json",
                    "resolved_config": "resolved.json",
                    "results": "results.json",
                    "scoring_manifest": str(persisted.manifest_relative),
                },
                "execution": {
                    "kind": "local",
                    "provider": "local",
                    "backend": "local",
                    "host": host,
                    "metadata": execution_metadata,
                },
            }

            _write_json(run_dir / "resolved.json", resolved_payload)
            _write_json(run_dir / "metrics.json", metrics_payload)
            _write_json(run_dir / "results.json", results_payload)
            _write_json(run_dir / "run.json", run_manifest)
            index_run(store_root=resolved_store_root, run_id=run_id)

        if action == "create":
            published_count += 1
        else:
            updated_count += 1
        published_ids.append(run_id)
        planned_records.append(
            StorePublishUnityEvalRun(
                run_id=run_id,
                source_column=source_col,
                run_name=run_name,
                seed=seed,
                model_type=cand_model_type,
                target_col=cand_target_col,
                n_dates=n_dates,
                first_date=first_date,
                last_date=last_date,
                nbmc_last_200_mean=nbmc_200_mean,
                nbmc_mean=nbmc_mean,
                ncorr_last_200_mean=ncorr_200_mean,
                neutral_churn_last_200_mean=churn_200_mean,
                action="planned_" + action if dry_run else action,
            )
        )

    existing_runs = _normalize_str_list(experiment_manifest.get("runs"))
    merged_runs = list(dict.fromkeys([*existing_runs, *published_ids]))

    if not dry_run:
        updated_manifest = dict(experiment_manifest)
        updated_manifest["runs"] = merged_runs
        _write_json(manifest_path, updated_manifest)
        _sync_experiment_index(store_root=resolved_store_root, manifest=updated_manifest)

    return StorePublishUnityEvalResult(
        store_root=resolved_store_root,
        experiment_id=experiment_id,
        comparison_dir=resolved_comparison_dir,
        dry_run=dry_run,
        published_count=published_count,
        updated_count=updated_count,
        experiment_runs_total=len(merged_runs),
        runs=tuple(planned_records),
    )


# --------------------------------------------------------------------------- #
# Candidate loading, normalization, and validation
# --------------------------------------------------------------------------- #


def _resolve_comparison_dir(*, comparison_dir: str | Path, experiment_dir: Path) -> Path:
    raw = Path(comparison_dir)
    candidates = [raw] if raw.is_absolute() else [raw, experiment_dir / raw]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise StoreError(f"unity_eval_comparison_dir_not_found:{comparison_dir}")


def _load_comparison_tables(comparison_dir: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for metric_key, filename in _REQUIRED_METRIC_FILES:
        path = comparison_dir / filename
        if not path.is_file():
            raise StoreError(f"unity_eval_missing_parquet:{path}")
        tables[metric_key] = _read_dated_table(path)
    for metric_key, filename in _OPTIONAL_METRIC_FILES:
        path = comparison_dir / filename
        if path.is_file():
            tables[metric_key] = _read_dated_table(path)
    return tables


def _read_dated_table(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise StoreError(f"unity_eval_parquet_unreadable:{path}:{exc}") from exc
    if "era" in frame.columns and frame.index.name not in {"era", "date"}:
        frame = frame.set_index("era")
    elif "date" in frame.columns and frame.index.name not in {"era", "date"}:
        frame = frame.set_index("date")
    frame = frame.copy()
    frame.index = pd.Index([str(value) for value in frame.index], name="era")
    if frame.index.has_duplicates:
        raise StoreError(f"unity_eval_duplicate_dates:{path}")
    return frame.sort_index()


def _select_columns(
    *,
    metric_tables: Mapping[str, pd.DataFrame],
    include_cols: Sequence[str] | None,
    exclude_prefixes: Sequence[str],
) -> list[str]:
    nbmc_cols = [str(col) for col in metric_tables["neutral_benchmark_contribution"].columns]
    ncorr_col_set = {str(col) for col in metric_tables["ncorr"].columns}

    if include_cols:
        selected: list[str] = []
        for col in include_cols:
            if col not in nbmc_cols or col not in ncorr_col_set:
                raise StoreError(f"unity_eval_missing_column:{col}")
            if col not in selected:
                selected.append(col)
        return selected

    prefixes = tuple(prefix for prefix in exclude_prefixes if prefix)
    return [col for col in nbmc_cols if col in ncorr_col_set and not (prefixes and col.startswith(prefixes))]


def _normalize_candidates(
    *,
    columns: Sequence[str],
    rename_map: Mapping[str, str],
    normalize_seed_suffix: bool,
) -> list[tuple[str, str, int | None]]:
    out: list[tuple[str, str, int | None]] = []
    seen_names: set[str] = set()
    seeded_groups: set[str] = set()
    unseeded_groups: set[str] = set()

    for col in columns:
        run_name, seed = _normalize_candidate_name(
            col=col,
            rename_map=rename_map,
            normalize_seed_suffix=normalize_seed_suffix,
        )
        if not run_name:
            raise StoreError(f"unity_eval_empty_run_name:{col}")
        if run_name in seen_names:
            raise StoreError(f"unity_eval_duplicate_run_name:{run_name}")
        seen_names.add(run_name)

        base_group = _SEED_SUFFIX_RE.sub(r"\1", _ROUND_PREFIX_RE.sub("", run_name))
        if seed is not None and _SEED_SUFFIX_RE.fullmatch(run_name):
            seeded_groups.add(base_group)
        else:
            unseeded_groups.add(base_group)
        out.append((col, run_name, seed))

    collisions = sorted(seeded_groups & unseeded_groups)
    if collisions:
        raise StoreError(
            "unity_eval_seed_group_collision:" + ",".join(collisions) + ":rename_unseeded_ensemble_with_suffix_e_g__4s"
        )
    return out


def _normalize_candidate_name(
    *,
    col: str,
    rename_map: Mapping[str, str],
    normalize_seed_suffix: bool,
) -> tuple[str, int | None]:
    if col in rename_map:
        mapped = rename_map[col].strip()
        suffix_match = _SEED_SUFFIX_RE.fullmatch(mapped)
        return mapped, (int(suffix_match.group(2)) if suffix_match else None)

    if normalize_seed_suffix:
        tag_match = _SEED_TAG_PREFIX_RE.fullmatch(col)
        if tag_match:
            return f"{tag_match.group(1)}_{tag_match.group(3)}_s{tag_match.group(2)}", int(tag_match.group(2))
        seed_match = _SEED_PREFIX_RE.fullmatch(col)
        if seed_match:
            return f"{seed_match.group(2)}_s{seed_match.group(1)}", int(seed_match.group(1))
        short_match = _SHORT_SEED_PREFIX_RE.fullmatch(col)
        if short_match:
            return f"{short_match.group(2)}_s{short_match.group(1)}", int(short_match.group(1))

    suffix_match = _SEED_SUFFIX_RE.fullmatch(col)
    if suffix_match:
        return col, int(suffix_match.group(2))
    return col, None


def _extract_candidate_frames(
    *,
    metric_tables: Mapping[str, pd.DataFrame],
    source_col: str,
    min_dates: int,
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for metric_key, table in metric_tables.items():
        if source_col not in table.columns:
            if metric_key in {"ncorr", "neutral_benchmark_contribution"}:
                raise StoreError(f"unity_eval_missing_column:{metric_key}:{source_col}")
            continue
        series = pd.to_numeric(table[source_col], errors="coerce").dropna().astype(np.float64)
        if not np.isfinite(series.to_numpy(dtype=np.float64)).all():
            raise StoreError(f"unity_eval_nonfinite_scores:{metric_key}:{source_col}")
        if series.empty:
            if metric_key in {"ncorr", "neutral_benchmark_contribution"}:
                raise StoreError(f"unity_eval_empty_series:{metric_key}:{source_col}")
            continue
        frame = series.to_frame(name="prediction")
        frame.index.name = "era"
        frames[metric_key] = frame.sort_index()

    nbmc_index = frames["neutral_benchmark_contribution"].index
    ncorr_index = frames["ncorr"].index
    if len(nbmc_index) < min_dates:
        raise StoreError(f"unity_eval_insufficient_dates:{source_col}:{len(nbmc_index)}<{min_dates}")
    if not nbmc_index.equals(ncorr_index):
        raise StoreError(f"unity_eval_date_mismatch:{source_col}:{len(nbmc_index)}!={len(ncorr_index)}")
    return frames


# --------------------------------------------------------------------------- #
# Manifest, summary, and store helpers
# --------------------------------------------------------------------------- #


def _deterministic_run_id(
    *,
    experiment_id: str,
    run_name: str,
    evaluation_partition: str | None = None,
) -> str:
    payload = (
        f"unity-eval-v1\0{experiment_id}\0{run_name}"
        if evaluation_partition is None
        else f"unity-eval-v1\0{experiment_id}\0{run_name}\0{evaluation_partition}"
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    return digest[:12]


def _classify_run_action(*, run_dir: Path, experiment_id: str, run_id: str) -> str:
    manifest_path = run_dir / "run.json"
    if not manifest_path.is_file():
        return "create"
    existing = _load_json_dict(manifest_path, error_code="unity_eval_existing_run_manifest_invalid")
    if existing.get("run_type") != "evaluation" or existing.get("experiment_id") != experiment_id:
        raise StoreError(f"unity_eval_run_id_conflict:{run_id}")
    return "update"


def _build_resolved_payload(
    *,
    experiment_id: str,
    run_name: str,
    source_col: str,
    comparison_ref: str,
    data_version: str,
    feature_set: str,
    target_col: str,
    model_type: str,
    seed: int | None,
    evaluation_partition: str | None = None,
) -> dict[str, Any]:
    model_params: dict[str, Any] = {
        "source_column": source_col,
        "comparison_dir": comparison_ref,
    }
    if seed is not None:
        model_params["seed"] = seed
    training_block: dict[str, Any] = {"engine": {"profile": "custom_unity_evaluation"}}
    if evaluation_partition is not None:
        training_block["evaluation_partition"] = evaluation_partition
    return {
        "data": {
            "data_version": data_version,
            "feature_set": feature_set,
            "target_col": target_col,
            "era_col": "date",
            "id_col": "numerai_ticker",
        },
        "model": {
            "type": model_type,
            "params": model_params,
        },
        "training": training_block,
        "output": {
            "experiment_id": experiment_id,
            "run_name": run_name,
        },
    }


def _summaries_to_metrics_payload(summaries: Mapping[str, pd.DataFrame]) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    for metric_name, frame in summaries.items():
        row = frame.iloc[0]
        payload[metric_name] = {str(stat): _json_scalar(value) for stat, value in row.items()}
    return payload


def _sync_experiment_index(*, store_root: Path, manifest: Mapping[str, Any]) -> None:
    created_at = _as_nonempty_str(manifest.get("created_at")) or datetime.now(UTC).isoformat()
    updated_at = _as_nonempty_str(manifest.get("updated_at")) or created_at
    raw_metadata = manifest.get("metadata")
    metadata: dict[str, object] = (
        {str(key): value for key, value in raw_metadata.items()} if isinstance(raw_metadata, dict) else {}
    )
    metadata["hypothesis"] = _as_nonempty_str(manifest.get("hypothesis"))
    metadata["tags"] = _normalize_str_list(manifest.get("tags"))
    metadata["champion_run_id"] = _as_nonempty_str(manifest.get("champion_run_id"))
    metadata["runs"] = _normalize_str_list(manifest.get("runs"))
    upsert_experiment(
        store_root=store_root,
        experiment_id=_as_nonempty_str(manifest.get("experiment_id")) or "",
        name=_as_nonempty_str(manifest.get("name")) or "",
        status=_as_nonempty_str(manifest.get("status")) or "draft",
        created_at=created_at,
        updated_at=updated_at,
        metadata=metadata,
    )


def _load_json_dict(path: Path, *, error_code: str) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StoreError(f"{error_code}:{path}:{exc}") from exc
    if not isinstance(loaded, dict):
        raise StoreError(f"{error_code}:{path}:root_not_object")
    return loaded


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if pd.isna(value):
        return None
    return value


def _nested_float(payload: Mapping[str, Any], outer: str, inner: str) -> float | None:
    section = payload.get(outer)
    if not isinstance(section, Mapping):
        return None
    value = section.get(inner)
    if isinstance(value, Real) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _as_nonempty_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _normalize_str_list(raw: object) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip() and item.strip() not in out:
            out.append(item.strip())
    return out


def _relative_display(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


__all__ = [
    "DEFAULT_MIN_UNITY_EVAL_DATES",
    "StorePublishUnityEvalResult",
    "StorePublishUnityEvalRun",
    "publish_unity_eval_runs",
]
