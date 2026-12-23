"""Training configuration, artifact payloads, and public orchestration entrypoints.

USAGE:
    run_training(config_path="config.json")
    preview_training_run(config_path="config.json")
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import cast

import pandas as pd

from numereng.config.training.contracts import PostTrainingScoringPolicy
from numereng.config.workspace import resolve_runtime_path, runtime_name, runtime_spelling
from numereng.features.scoring.metrics import (
    attach_benchmark_predictions,
    load_verified_benchmark_predictions,
)
from numereng.features.scoring.models import BenchmarkSource, CanonicalScoringStage, ResolvedScoringPolicy
from numereng.features.scoring.unity_sources import NameNotAcquired, acquire_named
from numereng.features.telemetry import (
    LocalRunTelemetrySession,
    append_log_line,
    append_resource_sample,
    capture_local_resource_sample,
    emit_metric_event,
    emit_stage_event,
    is_cancel_requested,
    mark_job_canceled,
    mark_job_completed,
    mark_job_failed,
)
from numereng.features.training.client import TrainingDataClient
from numereng.features.training.errors import TrainingCanceledError, TrainingConfigError, TrainingError
from numereng.features.training.models import (
    BaselineAttachment,
    TrainingRunPreview,
    TrainingRunResult,
)
from numereng.features.training.repo import (
    active_benchmark_spellings,
    baselines_dir_name,
    baselines_dir_spelling,
    config_from_image,
    load_config,
    resolve_active_benchmark_paths,
    resolve_baselines_dir,
    resolve_variant_dataset_filename,
)
from numereng.features.training.run_lock import (
    RUN_GUARD_FILENAME,
    RUN_LOCK_FILENAME,
)
from numereng.features.training.run_log import (
    log_error,
    log_info,
    log_stage,
)
from numereng.features.training.strategies import (
    TrainingEnginePlan,
    TrainingProfile,
)

_SIMPLE_PROFILE: TrainingProfile = "simple"
_PURGED_WALK_FORWARD_PROFILE: TrainingProfile = "purged_walk_forward"
_FULL_HISTORY_REFIT_PROFILE: TrainingProfile = "full_history_refit"

logger = logging.getLogger(__name__)
_POST_TRAINING_SCORING_STAGE_BY_POLICY: dict[PostTrainingScoringPolicy, CanonicalScoringStage | None] = {
    "none": None,
    "core": "post_training_core",
    "full": "post_training_full",
    "round_core": "post_training_core",
    "round_full": "post_training_full",
}


def resolve_model_config(model_config: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Resolve required model type/params from model config block."""
    model_type = str(model_config.get("type", "LGBMRegressor"))
    model_params = model_config.get("params")
    if model_params is None:
        raise TrainingConfigError("training_model_params_missing")
    if not isinstance(model_params, dict):
        raise TrainingConfigError("training_model_params_not_mapping")
    resolved_params = dict(model_params)

    model_device_raw = model_config.get("device")
    if model_device_raw is not None:
        model_device = str(model_device_raw).strip().lower()
        if model_device not in {"cpu", "cuda"}:
            raise TrainingConfigError("training_model_device_invalid")
        if model_type != "LGBMRegressor":
            raise TrainingConfigError("training_model_device_requires_lgbm")
        raw_device_type = resolved_params.get("device_type")
        if raw_device_type is not None:
            device_type = str(raw_device_type).strip().lower()
            if device_type != model_device:
                raise TrainingConfigError("training_model_device_conflict")
        resolved_params["device_type"] = model_device

    raw_device_type = resolved_params.get("device_type")
    if raw_device_type is not None:
        device_type = str(raw_device_type).strip().lower()
        if device_type not in {"cpu", "gpu", "cuda"}:
            raise TrainingConfigError("training_model_params_device_type_invalid")
        if model_type != "LGBMRegressor":
            raise TrainingConfigError("training_model_device_requires_lgbm")
        resolved_params["device_type"] = device_type

    if model_type == "LGBMRegressor" and "device_type" not in resolved_params:
        # GPU is the production default for LightGBM; an omitted key silently costs
        # ~9x wall-clock on CPU. The wrapper falls back to CPU on hosts without a
        # GPU-enabled build, so requesting "gpu" is safe everywhere. Set
        # device_type "cpu" explicitly to force CPU training.
        resolved_params["device_type"] = "gpu"

    return model_type, resolved_params


def build_results_payload(
    *,
    model_type: str,
    model_params: dict[str, object],
    model_config: dict[str, object],
    nan_missing_all_twos: bool,
    missing_value: float,
    data_version: str,
    dataset_variant: str,
    feature_set: str,
    target_col: str,
    dataset_scope: str,
    full_rows: int,
    full_eras: int,
    oof_rows: int,
    oof_eras: int,
    configured_embargo_eras: int | None,
    effective_embargo_eras: int,
    benchmark_source: BenchmarkSource,
    meta_model_col: str,
    meta_model_data_path: str | Path | None,
    output_dir: Path,
    predictions_relative: Path,
    score_provenance_relative: Path | None,
    summaries: dict[str, pd.DataFrame] | None,
    cv_meta: dict[str, object],
    engine_plan: TrainingEnginePlan,
    cv_enabled: bool,
    resource_policy: dict[str, object],
    cache_policy: dict[str, object],
    scoring_metadata: dict[str, object],
    scoring_policy: ResolvedScoringPolicy | None = None,
    metrics_status: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build canonical results payload persisted for each training run."""
    model_meta: dict[str, object] = {
        "type": model_type,
        "params": model_params,
    }

    for key in (
        "x_groups",
        "data_needed",
        "target_transform",
        "benchmark",
        "baseline",
    ):
        if key in model_config:
            model_meta[key] = model_config[key]

    metrics_payload: dict[str, object]
    if summaries is None:
        metrics_payload = metrics_status or {"status": "not_applicable"}
    else:
        metrics_payload = _metrics_payload_from_summaries(summaries)

    return {
        "model": model_meta,
        "preprocessing": {
            "nan_missing_all_twos": nan_missing_all_twos,
            "missing_value": missing_value,
        },
        "data": {
            "data_version": data_version,
            "dataset_variant": dataset_variant,
            "feature_set": feature_set,
            "target": target_col,
            "dataset_scope": dataset_scope,
            "full_rows": full_rows,
            "full_eras": full_eras,
            "oof_rows": oof_rows,
            "oof_eras": oof_eras,
            "embargo_eras": effective_embargo_eras,
            "configured_embargo_eras": configured_embargo_eras,
            "effective_embargo_eras": effective_embargo_eras,
        },
        "benchmark": build_results_benchmark_payload(benchmark_source),
        "meta_model": {
            "column": meta_model_col,
            "file": str(
                meta_model_data_path
                or _default_variant_data_path(
                    data_version,
                    dataset_variant,
                    "meta_model.parquet",
                )
            ),
        },
        "output": {
            "output_dir": str(output_dir),
            "predictions_file": str(predictions_relative),
            "score_provenance_file": str(score_provenance_relative) if score_provenance_relative else None,
        },
        "metrics": metrics_payload,
        "cv": cv_meta,
        "training": {
            "engine": {
                "profile": engine_plan.mode,
                "mode": engine_plan.mode,
                "resolved": engine_plan.resolved_config,
                "override_sources": engine_plan.override_sources,
            },
            "scoring": dict(scoring_metadata),
            "resources": resource_policy,
            "cache": cache_policy,
            "cv": {
                "enabled": cv_enabled,
                "n_splits": cv_meta.get("n_splits"),
                "embargo": cv_meta.get("embargo"),
                "mode": cv_meta.get("mode"),
                "min_train_size": cv_meta.get("min_train_size"),
                "chunk_size": cv_meta.get("chunk_size"),
            },
        },
    }


def build_results_benchmark_payload(benchmark_source: BenchmarkSource) -> dict[str, object]:
    """Build the canonical results payload benchmark block."""
    return {
        "mode": benchmark_source.mode,
        "name": benchmark_source.name,
        "file": str(benchmark_source.predictions_path),
        "pred_col": benchmark_source.pred_col,
        "metadata_file": str(benchmark_source.metadata_path) if benchmark_source.metadata_path else None,
    }


def resolve_post_training_scoring_policy(
    *,
    training_config: dict[str, object],
    override: PostTrainingScoringPolicy | None = None,
) -> PostTrainingScoringPolicy:
    """Resolve one post-training scoring policy from override or config."""
    if override is not None:
        return override

    raw_value = training_config.get("post_training_scoring")
    if raw_value is None:
        return "none"
    return cast(PostTrainingScoringPolicy, str(raw_value))


def resolve_post_training_scoring_policy_from_config(
    *,
    config_path: str | Path,
    override: PostTrainingScoringPolicy | None = None,
    config: dict[str, object] | None = None,
) -> PostTrainingScoringPolicy:
    """Resolve one post-training scoring policy directly from a config file, or from the caller's already-read
    image of it (`config`, the file not reopened)."""
    if override is not None:
        return override
    config = load_config(resolve_runtime_path(config_path)) if config is None else config_from_image(config)
    training_config = _as_dict(config.get("training"))
    return resolve_post_training_scoring_policy(training_config=training_config)


def post_training_scoring_requested_stage(
    policy: PostTrainingScoringPolicy,
) -> CanonicalScoringStage | None:
    """Map one post-training scoring policy to the requested scoring stage."""
    return _POST_TRAINING_SCORING_STAGE_BY_POLICY[policy]


def is_round_post_training_scoring_policy(policy: PostTrainingScoringPolicy) -> bool:
    """Return whether one policy defers to experiment-round batch scoring."""
    return policy in {"round_core", "round_full"}


def run_training(
    *,
    config_path: str | Path,
    output_dir: str | Path | None = None,
    client: TrainingDataClient | None = None,
    profile: TrainingProfile | None = None,
    post_training_scoring: PostTrainingScoringPolicy | None = None,
    engine_mode: str | None = None,
    window_size_eras: int | None = None,
    embargo_eras: int | None = None,
    experiment_id: str | None = None,
    allow_round_batch_post_training_scoring: bool = False,
    config: dict[str, object] | None = None,
) -> TrainingRunResult:
    """Run full training pipeline and return predictions/results artifact paths. `config` is the caller's
    already-read image of `config_path`, trained as given (the file is not reread)."""
    from numereng.features.training import _pipeline as pipeline_module

    return pipeline_module.run_training_pipeline(
        config_path=config_path,
        output_dir=output_dir,
        client=client,
        profile=profile,
        post_training_scoring=post_training_scoring,
        engine_mode=engine_mode,
        window_size_eras=window_size_eras,
        embargo_eras=embargo_eras,
        experiment_id=experiment_id,
        allow_round_batch_post_training_scoring=allow_round_batch_post_training_scoring,
        **({"config": config} if config is not None else {}),
    )


def preview_training_run(
    *,
    config_path: str | Path,
    output_dir: str | Path | None = None,
    client: TrainingDataClient | None = None,
    profile: TrainingProfile | None = None,
    post_training_scoring: PostTrainingScoringPolicy | None = None,
    engine_mode: str | None = None,
    window_size_eras: int | None = None,
    embargo_eras: int | None = None,
    experiment_id: str | None = None,
    allow_round_batch_post_training_scoring: bool = False,
) -> TrainingRunPreview:
    """Preview deterministic run identity and artifact paths without executing training."""
    from numereng.features.training import _pipeline as pipeline_module

    return pipeline_module.preview_training_run(
        config_path=config_path,
        output_dir=output_dir,
        client=client,
        profile=profile,
        post_training_scoring=post_training_scoring,
        engine_mode=engine_mode,
        window_size_eras=window_size_eras,
        embargo_eras=embargo_eras,
        experiment_id=experiment_id,
        allow_round_batch_post_training_scoring=allow_round_batch_post_training_scoring,
    )


def _record_telemetry_stage(
    session: LocalRunTelemetrySession | None,
    *,
    completed_stages: list[str],
    stage_name: str,
    message: str,
    run_log_path: Path | None,
    attempt_id: str,
    extra_payload: dict[str, object] | None = None,
) -> None:
    log_stage(run_log_path, stage_name=stage_name, message=message, attempt_id=attempt_id)

    if session is not None:
        try:
            emit_stage_event(
                session,
                current_stage=stage_name,
                completed_stages=list(completed_stages),
                extra_payload=extra_payload,
            )
            append_log_line(session, stream="stdout", line=f"[stage] {stage_name} :: {message}")
            append_resource_sample(session, sample=capture_local_resource_sample())
        except Exception:
            logger.exception("failed to record telemetry stage: %s", stage_name)
    if stage_name not in completed_stages:
        completed_stages.append(stage_name)


def _record_telemetry_metrics(
    session: LocalRunTelemetrySession | None,
    metrics_payload: dict[str, object],
) -> None:
    if session is None:
        return
    try:
        emit_metric_event(session, metrics=_telemetry_metric_payload(metrics_payload))
    except Exception:
        logger.exception("failed to emit telemetry metrics")


def _extract_metrics_payload(results: dict[str, object]) -> dict[str, object]:
    metrics_payload_obj = results.get("metrics")
    if isinstance(metrics_payload_obj, dict):
        return cast(dict[str, object], metrics_payload_obj)
    return {}


def _metrics_payload_from_summaries(summaries: dict[str, pd.DataFrame]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for metric_name, summary in summaries.items():
        if "prediction" in summary.index:
            payload[metric_name] = summary.loc["prediction"].to_dict()
            continue
        if len(summary.index) != 1:
            raise TrainingError(f"training_metric_row_missing_prediction:{metric_name}")
        payload[metric_name] = summary.iloc[0].to_dict()

    for metric_name in ("bmc", "bmc_last_200_eras", "mmc"):
        if isinstance(payload.get(metric_name), dict):
            continue
        alias_keys = _aliased_metric_keys(payload, metric_name)
        if len(alias_keys) == 1:
            payload[metric_name] = payload[alias_keys[0]]
    return payload


def _aliased_metric_keys(payload: dict[str, object], metric_name: str) -> list[str]:
    if metric_name == "bmc":
        return [key for key in payload if key.startswith("bmc_") and not key.startswith("bmc_last_200_eras_")]
    return [key for key in payload if key.startswith(f"{metric_name}_")]


def _mark_telemetry_completed(
    session: LocalRunTelemetrySession | None,
    *,
    run_id: str,
    run_dir: Path,
    run_log_path: Path | None,
    attempt_id: str,
) -> None:
    log_info(
        run_log_path,
        event="run_completed",
        message=f"run_id={run_id} run_dir={run_dir}",
        attempt_id=attempt_id,
    )
    if session is not None:
        try:
            mark_job_completed(
                session,
                canonical_run_id=run_id,
                run_dir=str(run_dir),
                exit_code=0,
            )
            append_log_line(session, stream="stdout", line=f"[telemetry] completed run {run_id}")
        except Exception:
            logger.exception("failed to mark telemetry completion for run_id=%s", run_id)


def _mark_telemetry_canceled(
    session: LocalRunTelemetrySession | None,
    *,
    run_id: str,
    message: str,
    run_log_path: Path | None,
    attempt_id: str,
    cancel_requested_at: str | None,
    terminal_reason: str,
    terminal_detail: dict[str, object] | None = None,
) -> None:
    log_error(
        run_log_path,
        event="run_canceled",
        message=f"run_id={run_id} reason={message}",
        attempt_id=attempt_id,
    )
    if session is not None:
        try:
            mark_job_canceled(
                session,
                terminal_reason=terminal_reason,
                terminal_detail={
                    "message": message,
                    "cancel_requested_at": cancel_requested_at,
                    **(terminal_detail or {}),
                },
            )
            append_log_line(session, stream="stderr", line=f"[telemetry] canceled run {run_id}: {message}")
        except Exception:
            logger.exception("failed to mark telemetry cancellation for run_id=%s", run_id)


def _mark_telemetry_failed(
    session: LocalRunTelemetrySession | None,
    *,
    run_id: str,
    error: dict[str, str],
    message: str,
    run_log_path: Path | None,
    attempt_id: str,
    terminal_reason: str = "failed",
    terminal_detail: dict[str, object] | None = None,
) -> None:
    log_error(
        run_log_path,
        event="run_failed",
        message=f"run_id={run_id} error={message}",
        attempt_id=attempt_id,
    )
    if session is not None:
        try:
            mark_job_failed(
                session,
                error=error,
                terminal_reason=terminal_reason,
                terminal_detail=terminal_detail,
            )
            append_log_line(session, stream="stderr", line=f"[telemetry] failed run {run_id}: {message}")
        except Exception:
            logger.exception("failed to mark telemetry failure for run_id=%s", run_id)


def _lifecycle_manifest_payload(
    *,
    terminal_reason: str,
    cancel_requested_at: str | None = None,
    terminal_detail: dict[str, object] | None = None,
    reconciled: bool = False,
) -> dict[str, object]:
    return {
        "terminal_reason": terminal_reason,
        "terminal_detail": terminal_detail or {},
        "cancel_requested_at": cancel_requested_at,
        "reconciled": reconciled,
    }


def _raise_if_cancel_requested(
    session: LocalRunTelemetrySession | None,
    *,
    stage_name: str,
) -> None:
    if session is None:
        return
    if not is_cancel_requested(session):
        return
    raise TrainingCanceledError(f"training_run_canceled:{stage_name}")


def _telemetry_metric_payload(metrics_payload: dict[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {}
    corr_obj = metrics_payload.get("corr")
    if isinstance(corr_obj, dict):
        corr_mean = _coerce_finite_float(corr_obj.get("mean"))
        corr_sharpe = _coerce_finite_float(corr_obj.get("sharpe"))
        if corr_mean is not None:
            payload["corr_mean"] = corr_mean
        if corr_sharpe is not None:
            payload["corr_sharpe"] = corr_sharpe
    fnc_obj = metrics_payload.get("fnc")
    if isinstance(fnc_obj, dict):
        fnc_mean = _coerce_finite_float(fnc_obj.get("mean"))
        if fnc_mean is not None:
            payload["fnc_mean"] = fnc_mean
    mmc_obj = metrics_payload.get("mmc")
    if isinstance(mmc_obj, dict):
        mmc_mean = _coerce_finite_float(mmc_obj.get("mean"))
        if mmc_mean is not None:
            payload["mmc_mean"] = mmc_mean
    bmc_obj = metrics_payload.get("bmc")
    if isinstance(bmc_obj, dict):
        bmc_mean = _coerce_finite_float(bmc_obj.get("mean"))
        if bmc_mean is not None:
            payload["bmc_mean"] = bmc_mean
    bmc_last_200_obj = metrics_payload.get("bmc_last_200_eras")
    if isinstance(bmc_last_200_obj, dict):
        bmc_last_200_mean = _coerce_finite_float(bmc_last_200_obj.get("mean"))
        if bmc_last_200_mean is not None:
            payload["bmc_last_200_eras_mean"] = bmc_last_200_mean
    return payload


def _as_dict(value: object) -> dict[str, object]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    raise TrainingConfigError("training_config_section_not_mapping")


def _resolve_scoring_target_cols(*, data_config: dict[str, object], target_col: str) -> tuple[str, ...]:
    raw = data_config.get("scoring_targets")
    if raw is None:
        if str(data_config.get("data_version", "")).split(".", 1)[0] == "v6":
            return ("target_jupiter_60",)
        return tuple(_dedupe_preserve_order([target_col, "target_ender_20"]))
    if not isinstance(raw, list) or not raw:
        raise TrainingConfigError("training_scoring_targets_invalid")
    resolved = [str(item).strip() for item in raw]
    if any(not item for item in resolved):
        raise TrainingConfigError("training_scoring_targets_invalid")
    return tuple(_dedupe_preserve_order(resolved))


def _scoring_targets_explicit(*, data_config: dict[str, object]) -> bool:
    return data_config.get("scoring_targets") is not None


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _is_full_history_refit_profile(value: object) -> bool:
    return str(value) == _FULL_HISTORY_REFIT_PROFILE


def _resolve_dataset_scope_for_profile(
    *,
    profile: TrainingProfile,
    dataset_variant: str,
) -> str:
    if profile == _SIMPLE_PROFILE and dataset_variant == "downsampled":
        raise TrainingConfigError("training_profile_simple_disallows_downsampled_dataset_variant")
    return "train_plus_validation"


def _resolve_dataset_variant(value: object) -> str:
    if value is None:
        raise TrainingConfigError("training_data_dataset_variant_required")
    resolved = str(value)
    if resolved not in {"non_downsampled", "downsampled"}:
        raise TrainingConfigError("training_data_dataset_variant_invalid")
    return resolved


def _default_variant_data_path(data_version: str, dataset_variant: str, filename: str) -> str:
    resolved_filename = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename=filename)
    return f"{data_version}/{resolved_filename}"


def _resolve_benchmark_source_config(data_config: dict[str, object]) -> dict[str, object]:
    raw = data_config.get("benchmark_source")
    if raw is None:
        return {
            "source": "active",
            "pred_col": "prediction",
        }
    if not isinstance(raw, dict):
        raise TrainingConfigError("training_benchmark_source_invalid")
    source = str(raw.get("source", "active")).strip()
    if source not in {"active", "path"}:
        raise TrainingConfigError("training_benchmark_source_invalid")
    pred_col = str(raw.get("pred_col", "prediction")).strip()
    if not pred_col:
        raise TrainingConfigError("training_benchmark_source_pred_col_invalid")
    predictions_path = raw.get("predictions_path")
    if source == "path":
        if not isinstance(predictions_path, str) or not predictions_path.strip():
            raise TrainingConfigError("training_benchmark_source_predictions_path_required")
    elif predictions_path is not None:
        raise TrainingConfigError("training_benchmark_source_predictions_path_disallowed_for_active")
    resolved: dict[str, object] = {
        "source": source,
        "pred_col": pred_col,
    }
    name = raw.get("name")
    if isinstance(name, str) and name.strip():
        resolved["name"] = name.strip()
    if isinstance(predictions_path, str) and predictions_path.strip():
        resolved["predictions_path"] = predictions_path.strip()
    return resolved


def resolve_benchmark_source(
    *,
    data_config: dict[str, object],
    data_root: Path,
    root_selected: bool = False,
) -> BenchmarkSource:
    """Resolve the configured benchmark prediction source for scoring.

    The data root is selected through the workspace profile ONCE (or, with `root_selected`, is already the physical
    directory a public entry selected: a producer's entry root), and every name below is taken under that one
    physical root, never selected again: a root link moved during the call cannot give the terminal and its
    configured name different roots, and a physical `.numereng/datasets` beside a profile-configured `db/datasets`
    is never re-read as the configured store (selection is not idempotent there)."""

    config = _resolve_benchmark_source_config(data_config)
    source = str(config["source"])
    pred_col = str(config["pred_col"])
    metadata_spelling: Path | None = None
    root = Path(data_root) if root_selected else resolve_runtime_path(data_root)
    if source == "active":
        predictions_path, metadata_path = resolve_active_benchmark_paths(data_root=root, root_selected=True)
        spelling, metadata_spelling = active_benchmark_spellings(data_root=root, root_selected=True)
        name = str(config.get("name") or "active_benchmark")
    else:
        spelling = Path(str(config["predictions_path"])).expanduser()
        if not spelling.is_absolute():
            spelling = root / spelling
        predictions_path = spelling.resolve()
        metadata_path = None
        name = str(config.get("name") or predictions_path.stem)
    # The configured names (unresolved, under the same resolved data root) travel with the terminals they selected.
    return BenchmarkSource(
        mode=source,
        name=name,
        predictions_path=predictions_path,
        pred_col=pred_col,
        metadata_path=metadata_path,
        predictions_spelling=spelling,
        metadata_spelling=metadata_spelling,
    )


def _resolve_resource_policy(config: dict[str, object]) -> dict[str, object]:
    parallel_folds = _coerce_int(config.get("parallel_folds"), default=1)
    parallel_backend = str(config.get("parallel_backend", "joblib"))
    if parallel_backend != "joblib":
        raise TrainingConfigError("training_resources_parallel_backend_invalid")
    if parallel_folds < 1:
        raise TrainingConfigError("training_resources_integer_value_invalid")
    max_threads_per_worker_obj = config.get("max_threads_per_worker")
    if max_threads_per_worker_obj is None or max_threads_per_worker_obj == "default":
        max_threads_per_worker = max(1, _available_cpu_count() // parallel_folds)
    else:
        max_threads_per_worker = _coerce_int(max_threads_per_worker_obj, default=0)
        if max_threads_per_worker < 1:
            raise TrainingConfigError("training_resources_integer_value_invalid")
    sklearn_working_memory_obj = config.get("sklearn_working_memory_mib")
    sklearn_working_memory_mib: int | None
    if sklearn_working_memory_obj is None:
        sklearn_working_memory_mib = None
    else:
        sklearn_working_memory_mib = _coerce_int(sklearn_working_memory_obj, default=0)
        if sklearn_working_memory_mib < 1:
            raise TrainingConfigError("training_resources_sklearn_working_memory_invalid")
    return {
        "parallel_folds": parallel_folds,
        "parallel_backend": parallel_backend,
        "memmap_enabled": bool(config.get("memmap_enabled", True)),
        "max_threads_per_worker": max_threads_per_worker,
        "sklearn_working_memory_mib": sklearn_working_memory_mib,
    }


def _resolve_cache_policy(config: dict[str, object]) -> dict[str, object]:
    mode = str(config.get("mode", "deterministic"))
    if mode != "deterministic":
        raise TrainingConfigError("training_cache_mode_invalid")
    return {
        "mode": mode,
        "cache_fold_specs": bool(config.get("cache_fold_specs", True)),
        "cache_features": bool(config.get("cache_features", True)),
        "cache_labels": bool(config.get("cache_labels", True)),
        "cache_fold_matrices": bool(config.get("cache_fold_matrices", False)),
    }


def _apply_resource_policy(resource_policy: dict[str, object]) -> None:
    max_threads = str(resource_policy.get("max_threads_per_worker", 1))
    os.environ["OMP_NUM_THREADS"] = max_threads
    os.environ["OPENBLAS_NUM_THREADS"] = max_threads
    os.environ["MKL_NUM_THREADS"] = max_threads
    os.environ["NUMEXPR_NUM_THREADS"] = max_threads

    sklearn_working_memory_mib = resource_policy.get("sklearn_working_memory_mib")
    if sklearn_working_memory_mib is None:
        return
    if not isinstance(sklearn_working_memory_mib, int):
        raise TrainingConfigError("training_resources_sklearn_working_memory_invalid")
    try:
        sklearn_mod = import_module("sklearn")
        sklearn_set_config = sklearn_mod.set_config
    except ImportError as exc:
        raise TrainingConfigError("training_resources_sklearn_dependency_missing") from exc
    sklearn_set_config(working_memory=sklearn_working_memory_mib)


def _available_cpu_count() -> int:
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    try:
        affinity = sched_getaffinity(0) if callable(sched_getaffinity) else None
    except OSError:
        affinity = None
    if affinity:
        return len(affinity)
    cpu_count = os.cpu_count()
    if isinstance(cpu_count, int) and cpu_count > 0:
        return cpu_count
    return 1


def _optional_path(value: object) -> str | Path | None:
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        return value
    raise TrainingConfigError("training_config_path_value_invalid")


def baseline_predictions_spelling(path: str, baselines_dir: Path) -> Path:
    """The absolute configured NAME of a baseline predictions file, symlinks kept (`_resolve_baseline_path(p, d) ==
    baseline_predictions_spelling(p, d).resolve()`): an absolute caller spelling keeps its workspace-profile
    selection (runtime_spelling), a relative one is taken under the baseline directory, which is already selected
    (resolve_baselines_dir), so a holder can pin the configured name beside the file it selected."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return runtime_spelling(candidate)
    return (baselines_dir / candidate).absolute()


def baseline_predictions_name(path: str, baselines_dir: str | os.PathLike[str]) -> str:
    """The configured NAME of a baseline predictions file exactly as the kernel must look it up: the configuration's
    spelling kept whole, never normalized by pathlib (a `.` component, a repeated `/`, a terminal `/` or `/.`). An
    absolute spelling keeps its workspace-profile selection (runtime_name: only a rebased legacy store prefix is
    replaced); a relative one is joined, as a string, under `baselines_dir`, the directory's own name (an explicit
    alias kept: baselines_dir_name, or an already-selected directory). So `Path(name)` is baseline_predictions_spelling
    for an absolute spelling or one under the selected directory itself (under an explicit alias it is the alias's
    spelling of the same configured name), while a spelling the kernel refuses stays refused: `t.parquet/` (ENOTDIR),
    a directory alias through `missing/..` (ENOENT), or a name whose interior `./` components make it longer than the
    kernel accepts (ENAMETOOLONG), all of which pathlib would compose into a reachable name. Before repair-24 the name
    was the pathlib spelling plus only the terminal markers, composed under the selected (physical) directory by the
    training read."""
    expanded = os.path.expanduser(path)
    if os.path.isabs(expanded):
        return runtime_name(expanded)
    directory = os.fspath(baselines_dir)
    if not os.path.isabs(directory):
        directory = os.path.join(os.fspath(Path.cwd()), directory)
    return os.path.join(directory, expanded)


def _resolve_baseline_path(path: str, baselines_dir: Path) -> Path:
    return baseline_predictions_spelling(path, baselines_dir).resolve()


def resolve_baseline_predictions_file(path: str, baselines_dir: Path) -> Path:
    """The file the training baseline loader reads for one configured spelling: the attach resolution, selected
    exactly once (the loader reads the file it is given; an already-selected physical path is never selected
    again). Hashing it pre-checks a configuration; the consumed identity is BaselineAttachment.identity(), digested
    from the very bytes that were joined."""
    return _resolve_baseline_path(path, baselines_dir)


@dataclass(frozen=True)
class BaselineSelection:
    """One configured model baseline, selected once: its spec, the selected (physical) directory a relative name is
    taken under, the configured name (absolute, symlinks kept: a relative name is taken under the CONFIGURED
    directory, an explicit directory alias kept), the file it selected, and `name`: that configured name exactly as
    the kernel must look it up (baseline_predictions_name under the directory's own name: the configuration's whole
    spelling, which pathlib's `spelling` normalizes)."""

    spec: dict[str, object]
    baselines_dir: Path
    spelling: Path
    path: Path
    name: str


def select_model_baseline(
    config: dict[str, object], *, data_root: Path | None = None, baselines_dir: Path | None = None
) -> BaselineSelection | None:
    """The configured model baseline, selected with the fit's own resolvers (resolve_baselines_dir with the owning
    store's data root, then the loader's file), or None when the model reads no baseline. Without a data root a
    default (unconfigured) directory is the process CWD store's. Nothing is read.

    The directory is selected once, and the file is the loader's file under that selected directory. The configured
    name (`spelling`) keeps the configuration's own directory spelling (baselines_dir_spelling: an explicit
    `baselines_dir` symlink stays the alias, profile-rebased, never its target), so a holder that pins it beside the
    file refuses an alias retargeted after the selection instead of vouching for the target it had then.
    `baselines_dir` given is an already-selected physical directory (a saved freeze's recorded selection), used as is
    for both: never selected again through the workspace profile.

    A selection spelling (the file, a configured or given directory) holding a NUL, or one whose links loop, selects
    no file: the teacher is unreadable (`training_model_baseline_unreadable:<configured name>`), the typed error every
    consumer of this selection already maps, never a raw ValueError or pathlib's loop RuntimeError."""
    model = config.get("model")
    if not isinstance(model, dict):
        return None
    groups = model.get("x_groups") or model.get("data_needed") or []
    if not isinstance(groups, (list, tuple)) or "baseline" not in groups:
        return None
    baseline = model.get("baseline")
    if not isinstance(baseline, dict) or not baseline.get("name") or not baseline.get("predictions_path"):
        raise TrainingConfigError("training_baseline_config_missing_name_or_predictions_path")
    configured = str(baseline["predictions_path"])
    unreadable = TrainingConfigError(f"training_model_baseline_unreadable:{configured}")
    configured_dirs = [
        cast(dict[str, object], block).get("baselines_dir")
        for block in (config.get("output"), config.get("data"))
        if isinstance(block, dict)
    ]
    if any(
        isinstance(spelling, (str, Path)) and "\x00" in str(spelling)
        for spelling in (configured, baselines_dir, *configured_dirs)
    ):
        raise unreadable
    try:
        if baselines_dir is None:
            directory = baselines_dir_spelling(config, data_root=data_root)
            directory_name = baselines_dir_name(config, data_root=data_root)
            baselines_dir = resolve_baselines_dir(config, data_root=data_root)
        else:
            directory, directory_name = baselines_dir, os.fspath(baselines_dir)
        path = baseline_predictions_spelling(configured, baselines_dir).resolve()
        spelling = baseline_predictions_spelling(configured, directory)
    except RuntimeError as exc:  # pathlib's refusal of a symlink loop
        raise unreadable from exc
    return BaselineSelection(
        dict(baseline), baselines_dir, spelling, path, baseline_predictions_name(configured, directory_name)
    )


def resolve_model_baseline_identity(
    config: dict[str, object], *, data_root: Path | None = None, baselines_dir: Path | None = None
) -> dict[str, object] | None:
    """Hash the fixed baseline actually consumed by training: the same directory resolver as the fit
    (resolve_baselines_dir with the owning store's data root) and the same file the loader reads
    (select_model_baseline). Without a data root a default (unconfigured) directory is the process CWD store's.
    `baselines_dir` given is an already-selected physical directory, used as is (select_model_baseline).

    The teacher is acquired THROUGH its configured name (acquire_named): the kernel's own lookup of that name exactly
    as configured (selection.name: profile-rebased, a relative name under the configured directory, an explicit
    `baselines_dir` alias kept, and the configuration's terminal `/` or `/.` kept, which pathlib drops) opens it; the
    descriptor must be the selected file while it is held; and the digest is of the bytes read from that descriptor,
    coherent only when they are every byte of an unchanged file the name and the selection still reach afterward. So
    the identity is of bytes the configured name itself reached, never of a file it could not reach while that file
    was read (a name through a directory created only after the read, then reaching new bytes written in place).

    Every failure is `training_model_baseline_unreadable:<file>`. A failed lookup is its cause: FileNotFoundError for
    a missing component (absent, as for a missing file), NotADirectoryError (a component, or a terminal `/` after a
    file) or an ELOOP OSError otherwise. A name reaching another or a non-regular file, or a file that changed while
    acquired, has a NameNotAcquired cause (unproven, never absent). Before repair-22 the collapsed file's digest was
    returned for `missing/..`; before repair-23 the file was hashed through its selection, then the name was looked
    up once, and a terminal `/` was dropped."""
    selection = select_model_baseline(config, data_root=data_root, baselines_dir=baselines_dir)
    if selection is None:
        return None
    try:
        digest, _size = acquire_named(selection.name, selection.path)
    except (OSError, NameNotAcquired) as exc:
        raise TrainingConfigError(f"training_model_baseline_unreadable:{selection.path}") from exc
    return {
        "name": selection.spec["name"],
        "pred_col": str(selection.spec.get("pred_col", "prediction")),
        "predictions_sha256": digest,
    }


def attach_baseline_predictions_frame(
    full: pd.DataFrame | None,
    *,
    baseline_spec: dict[str, object],
    era_col: str,
    id_col: str,
    baselines_dir: Path,
    baselines_dir_name: str | None = None,
) -> BaselineAttachment:
    """Resolve, load, and join the configured baseline column onto a training frame.

    Single implementation of the training baseline attach, shared by
    `_pipeline.load_training_data` and experiment-local tooling so the two cannot drift.
    The join intersects ids, so callers that need pre-join era coverage must snapshot their
    era list before calling. The file is read once, uncached: the attachment's digest (and
    identity()) is of exactly the bytes whose rows were joined, so frozen-identity checks
    compare the consumed input rather than whatever the path holds before or after. Those
    bytes are acquired THROUGH the configured name (baseline_predictions_name, the whole
    configured spelling; acquire_named), as the identity is; an owner's held image is served
    only once that name's own lookup reaches the held file.

    `baselines_dir` is the selected (physical) directory the file is selected under;
    `baselines_dir_name` is that directory as configured (baselines_dir_name: an explicit
    alias kept), under which a relative name is looked up. None: `baselines_dir` is its own
    name (an already-selected directory, such as a saved freeze's recorded selection).
    """
    baseline_name = baseline_spec.get("name")
    baseline_path = baseline_spec.get("predictions_path")
    pred_col = str(baseline_spec.get("pred_col", "prediction"))
    if not baseline_name or not baseline_path:
        raise TrainingConfigError("training_baseline_config_missing_name_or_predictions_path")
    if not id_col:
        raise TrainingConfigError("training_id_col_required_for_baseline")
    resolved_baseline_path = _resolve_baseline_path(str(baseline_path), baselines_dir)
    baseline, baseline_col, digest = load_verified_benchmark_predictions(
        resolved_baseline_path,
        str(baseline_name),
        pred_col=pred_col,
        era_col=era_col,
        id_col=id_col,
        name=baseline_predictions_name(
            str(baseline_path), baselines_dir if baselines_dir_name is None else baselines_dir_name
        ),
    )
    if baseline_col is None:
        raise TrainingConfigError("training_baseline_column_missing")
    if full is None:
        raise TrainingConfigError("training_data_loading_materialized_missing_frame")
    return BaselineAttachment(
        frame=attach_benchmark_predictions(
            full,
            baseline,
            baseline_col,
            era_col=era_col,
            id_col=id_col,
        ),
        baseline=baseline,
        baseline_col=baseline_col,
        baseline_name=str(baseline_name),
        baseline_predictions_path=str(resolved_baseline_path),
        baseline_pred_col=pred_col,
        baseline_predictions_sha256=digest,
    )


def _coerce_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return _coerce_int(value, default=0)


def _coerce_int(value: object, *, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise TrainingConfigError("training_config_integer_value_invalid")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as exc:
            raise TrainingConfigError("training_config_integer_value_invalid") from exc
    raise TrainingConfigError("training_config_integer_value_invalid")


def _coerce_float(value: object, *, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise TrainingConfigError("training_config_float_value_invalid")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise TrainingConfigError("training_config_float_value_invalid") from exc
    raise TrainingConfigError("training_config_float_value_invalid")


def _coerce_finite_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            return number
    return None


def _resolve_store_root_for_run(run_dir: Path) -> Path:
    """Resolve store root path from canonical run dir `<store_root>/runs/<run_id>`."""
    if run_dir.parent.name != "runs":
        raise TrainingConfigError("training_output_run_dir_invalid")
    return run_dir.parent.parent


def _ensure_run_dir_is_fresh(run_dir: Path) -> None:
    """Require no pre-existing artifacts under deterministic run directory."""
    if not run_dir.exists():
        return
    if not run_dir.is_dir():
        raise TrainingError("training_run_dir_not_directory")
    preexisting_entries = [
        entry.name for entry in run_dir.iterdir() if entry.name not in {RUN_LOCK_FILENAME, RUN_GUARD_FILENAME}
    ]
    if not preexisting_entries:
        return
    preexisting_entries.sort()
    raise TrainingError(
        f"training_run_dir_not_fresh:{run_dir.name}:preexisting={','.join(preexisting_entries)}:reset_required"
    )
