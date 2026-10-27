"""Service orchestration for canonical run-scoring workflows."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from numereng.config.datasets import is_unity
from numereng.features import holdout
from numereng.features.scoring.metrics import (
    build_scoring_artifact_bundle,
    score_prediction_file_with_details,
)
from numereng.features.scoring.models import (
    PostTrainingScoringRequest,
    PostTrainingScoringResult,
    RunScoringRequest,
    RunScoringResult,
    default_scoring_policy,
)
from numereng.features.training.client import TrainingDataClient
from numereng.features.training.errors import TrainingError


def run_scoring(
    *,
    request: RunScoringRequest,
    client: TrainingDataClient,
) -> RunScoringResult:
    """Compute canonical run-scoring outputs from persisted predictions."""

    if is_unity(request.data_version):
        if request.stage == "fnc":
            raise TrainingError("unity_uses_ncorr_not_classic_fnc")
        from numereng.features.scoring.unity_artifacts import run_unity_scoring

        return run_unity_scoring(request=request)

    policy = default_scoring_policy()
    population = _validate_requested_population(request)

    summaries, score_provenance, metric_frames = score_prediction_file_with_details(
        predictions_path=request.predictions_path,
        pred_cols=list(request.pred_cols),
        target_col=request.target_col,
        scoring_target_cols=list(request.scoring_target_cols),
        scoring_targets_explicit=request.scoring_targets_explicit,
        data_version=request.data_version,
        dataset_variant=request.dataset_variant,
        feature_set=request.feature_set,
        feature_source_paths=request.feature_source_paths,
        dataset_scope=request.dataset_scope,
        client=client,
        benchmark_model=request.benchmark_source.pred_col,
        benchmark_name=request.benchmark_source.name,
        benchmark_data_path=request.benchmark_source.predictions_path,
        benchmark_metadata_path=request.benchmark_source.metadata_path,
        meta_model_data_path=request.meta_model_data_path,
        meta_model_col=request.meta_model_col,
        era_col=request.era_col,
        id_col=request.id_col,
        data_root=request.data_root,
        include_feature_neutral_metrics=request.stage in {"all", "post_training_full", "fnc"},
        fnc_only=request.stage == "fnc",
        scoring_policy=policy,
        era_filter=request.era_filter,
    )
    artifacts, benchmark_joins = build_scoring_artifact_bundle(
        run_id=request.run_id,
        config_hash=request.config_hash,
        seed=request.seed,
        predictions_path=request.predictions_path,
        pred_cols=list(request.pred_cols),
        target_col=request.target_col,
        scoring_target_cols=list(request.scoring_target_cols),
        scoring_targets_explicit=request.scoring_targets_explicit,
        summaries=summaries,
        metric_frames=metric_frames,
        benchmark_source=request.benchmark_source,
        client=client,
        data_version=request.data_version,
        dataset_variant=request.dataset_variant,
        feature_set=request.feature_set,
        feature_source_paths=request.feature_source_paths,
        dataset_scope=request.dataset_scope,
        meta_model_col=request.meta_model_col,
        meta_model_data_path=request.meta_model_data_path,
        era_col=request.era_col,
        id_col=request.id_col,
        data_root=request.data_root,
        requested_stage=request.stage,
        scoring_policy=policy,
        era_filter=request.era_filter,
    )
    refreshed_stages = _refreshed_canonical_stages(request.stage, artifacts.stage_frames)

    score_provenance["execution"] = {"requested_stage": request.stage}
    if request.era_filter is not None:
        score_provenance["era_filter"] = {
            "mode": request.era_filter.mode,
            "eras": sorted(request.era_filter.eras),
            "population_fingerprint": request.era_filter.population_fingerprint,
            "row_count": len(request.era_filter.row_keys) if request.era_filter.row_keys is not None else None,
            "scored_population": population,
        }
    score_provenance["benchmark_source"] = {
        "mode": request.benchmark_source.mode,
        "name": request.benchmark_source.name,
        "predictions_path": str(request.benchmark_source.predictions_path),
        "source_pred_col": request.benchmark_source.pred_col,
        "scoring_col": request.benchmark_source.name,
        "metadata_path": (
            str(request.benchmark_source.metadata_path) if request.benchmark_source.metadata_path else None
        ),
    }
    columns_payload = score_provenance.setdefault("columns", {})
    if isinstance(columns_payload, dict):
        columns_payload["benchmark_prediction_col"] = request.benchmark_source.pred_col
        columns_payload["benchmark_scoring_col"] = request.benchmark_source.name
        columns_payload["target_families_emitted"] = {
            "corr_fnc": sorted(
                {
                    "native",
                    *(["ender20"] if "corr_ender20" in metric_frames or "fnc_ender20" in metric_frames else []),
                }
            ),
            "contribution": sorted(
                {
                    *(["ender20"] if "mmc" in summaries or "bmc" in summaries else []),
                    *(
                        ["aliased"]
                        if any(key.startswith(("mmc_", "bmc_", "bmc_last_200_eras_")) for key in summaries)
                        else []
                    ),
                }
            ),
        }
    joins_payload = score_provenance.setdefault("joins", {})
    if isinstance(joins_payload, dict):
        joins_payload["benchmark_source"] = benchmark_joins
    score_provenance["artifacts"] = {
        "scoring_manifest": "artifacts/scoring/manifest.json",
        "charts": sorted(key for key in artifacts.stage_frames.keys() if key == "run_metric_series"),
        "stage_files": sorted(key for key in artifacts.stage_frames.keys()),
        "requested_stage": request.stage,
        "refreshed_canonical_stages": refreshed_stages,
    }
    score_provenance["stages"] = artifacts.manifest.get("stages", {})
    if any(key == "fnc" or key.startswith("fnc_") for key in summaries):
        sources_raw = score_provenance.get("sources", {})
        sources = dict(sources_raw) if isinstance(sources_raw, dict) else {}
        feature_sources = sources.get("fnc_feature_sources", [])
        fingerprinted_sources = []
        for source in feature_sources if isinstance(feature_sources, list) else []:
            if isinstance(source, str):
                path = Path(source)
                source = {"path": str(path), "size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            fingerprinted_sources.append(source)
        sources["fnc_feature_sources"] = fingerprinted_sources
        native_fnc = summaries.get("fnc")
        fnc_available = native_fnc is not None and native_fnc["mean"].notna().any()
        fnc_provenance = {
            "status": "succeeded" if fnc_available else "unavailable",
            "reason": None if fnc_available else "insufficient_rows_or_constant_predictions",
            "definition": "numerai_tools.scoring.feature_neutral_corr",
            "eligibility_policy": "rows_gt_features_plus_intercept_nonconstant_v1",
            "numerai_tools_version": version("numerai-tools"),
            "feature_set": policy.fnc_feature_set,
            "feature_count": columns_payload.get("fnc_feature_count") if isinstance(columns_payload, dict) else None,
            "data_version": request.data_version,
            "dataset_variant": request.dataset_variant,
            "target_col": request.target_col,
            "targets": columns_payload.get("fnc_target_cols", []) if isinstance(columns_payload, dict) else [],
            "sources": sources,
            "joins": dict(joins_payload) if isinstance(joins_payload, dict) else {},
            "era_filter": score_provenance.get("era_filter"),
        }
        score_provenance["fnc"] = fnc_provenance
        artifacts.manifest["fnc"] = fnc_provenance

    return RunScoringResult(
        summaries=summaries,
        score_provenance=score_provenance,
        policy=policy,
        artifacts=artifacts,
        requested_stage=request.stage,
        refreshed_stages=tuple(refreshed_stages),
    )


def _validate_requested_population(request: RunScoringRequest) -> dict[str, object] | None:
    era_filter = request.era_filter
    if era_filter is None or era_filter.row_keys is None:
        return None
    frame = pd.read_parquet(request.predictions_path, columns=[request.era_col, request.id_col])
    filtered = era_filter.apply(frame, era_col=request.era_col)
    keys = holdout.prediction_row_keys(filtered, era_col=request.era_col, id_col=request.id_col)
    actual = frozenset(keys)
    if actual != era_filter.row_keys or len(keys) != len(era_filter.row_keys):
        raise TrainingError(
            f"scoring_common_population_mismatch:expected={len(era_filter.row_keys)}:actual={len(actual)}"
        )
    return {
        "rows": len(keys),
        "fingerprint": holdout.population_fingerprint(keys),
        "eras": sorted({str(value) for value in filtered[request.era_col].tolist()}),
    }


def run_post_training_scoring(
    *,
    request: PostTrainingScoringRequest,
    client: TrainingDataClient,
) -> PostTrainingScoringResult:
    """Backward-compatible alias for the canonical run scorer."""

    return run_scoring(request=request, client=client)


def _refreshed_canonical_stages(stage: str, stage_frames: Mapping[str, object]) -> list[str]:
    if stage == "fnc":
        return ["fnc"] if "fnc_summary" in stage_frames else []
    if stage == "all":
        refreshed: list[str] = []
        if "run_metric_series" in stage_frames:
            refreshed.append("run_metric_series")
        if "post_fold_per_era" in stage_frames or "post_fold_snapshots" in stage_frames:
            refreshed.append("post_fold")
        if "post_training_core_summary" in stage_frames:
            refreshed.append("post_training_core")
        if "post_training_full_summary" in stage_frames:
            refreshed.append("post_training_full")
        return refreshed
    if stage == "post_fold":
        return ["post_fold"] if "post_fold_per_era" in stage_frames or "post_fold_snapshots" in stage_frames else []
    if stage == "post_training_core":
        refreshed: list[str] = []
        if "run_metric_series" in stage_frames:
            refreshed.append("run_metric_series")
        if "post_training_core_summary" in stage_frames:
            refreshed.append("post_training_core")
        return refreshed
    if stage == "post_training_full":
        refreshed: list[str] = []
        if "run_metric_series" in stage_frames:
            refreshed.append("run_metric_series")
        if "post_training_core_summary" in stage_frames:
            refreshed.append("post_training_core")
        if "post_training_full_summary" in stage_frames:
            refreshed.append("post_training_full")
        return refreshed
    if stage == "run_metric_series":
        return ["run_metric_series"] if "run_metric_series" in stage_frames else []
    return []
