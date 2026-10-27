"""Adapt Unity metrics to canonical scoring artifacts without legacy aliases.

USAGE: run_unity_scoring(request=request)
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from numereng.config.datasets import UNITY_PRIMARY_METRIC, scoring_contract
from numereng.features.scoring.models import (
    ResolvedScoringPolicy,
    RunScoringRequest,
    RunScoringResult,
    ScoringArtifactBundle,
)
from numereng.features.scoring.unity import UNITY_TARGET, score_unity_predictions
from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Canonical artifact adapter
# --------------------------------------------------------------------------- #


def build_unity_artifacts(
    request: RunScoringRequest,
    summaries: dict[str, pd.DataFrame],
    frames: dict[str, pd.DataFrame],
) -> ScoringArtifactBundle:
    from numereng.features.scoring.metrics import _build_run_metric_series_frame

    base = {
        "run_id": request.run_id,
        "config_hash": request.config_hash,
        "seed": request.seed,
        "target_col": request.target_col,
        "payout_target_col": UNITY_TARGET,
        "prediction_col": request.pred_cols[0],
        "scoring_contract": scoring_contract(request.data_version),
    }
    row = dict(base)
    for metric, summary in summaries.items():
        row.update({f"{metric}_{stat}": value for stat, value in summary.iloc[0].items()})
    series = _build_run_metric_series_frame(
        metric_frames=frames,
        run_id=request.run_id,
        config_hash=request.config_hash,
        seed=request.seed,
        target_col=request.target_col,
        payout_target_col=UNITY_TARGET,
        prediction_col=request.pred_cols[0],
    )
    series["scoring_contract"] = base["scoring_contract"]
    stages = {"run_metric_series": series, "post_training_core_summary": pd.DataFrame([row])}
    if "cv_fold" in pq.read_schema(request.predictions_path).names:
        folds = pd.read_parquet(request.predictions_path, columns=["date", "cv_fold"])
        if folds.groupby("date")["cv_fold"].nunique().gt(1).any():
            raise TrainingDataError("unity_date_spans_multiple_folds")
        folds = folds.drop_duplicates("date").rename(columns={"date": "era"})
        per_date = folds
        fold_metrics = [key for key in ("ncorr", "neutral_benchmark_contribution", "nmmc") if key in frames]
        for metric in fold_metrics:
            per_date = per_date.merge(
                frames[metric].rename(columns={"value": metric}),
                on="era",
                how="inner" if metric == "ncorr" else "left",
                validate="one_to_one",
            )
        for key, value in base.items():
            per_date[key] = value
        stages["post_fold_per_era"] = per_date
        snapshots = (
            per_date.groupby("cv_fold", as_index=False)[fold_metrics]
            .mean()
            .rename(columns={metric: f"{metric}_fold_mean" for metric in fold_metrics})
        )
        for key, value in base.items():
            snapshots[key] = value
        stages["post_fold_snapshots"] = snapshots
    omissions = {"post_training_full": "legacy_feature_neutral_diagnostics_not_applicable_to_unity"}
    if "nmmc" not in frames:
        omissions["nmmc"] = "matched_meta_model_unavailable"
    manifest = {
        "schema_version": "3",
        "summary_windows_version": 1,
        "contribution_folds_version": 1,
        "scoring_contract": base["scoring_contract"],
        "data_version": request.data_version,
        "metric_keys": sorted(frames),
        "research_objective": UNITY_PRIMARY_METRIC,
        "cumulative_derivation": "cumsum_over_sorted_era",
        "target_families": {"native_target": request.target_col, "payout_target": UNITY_TARGET},
        "post_fold_available": "post_fold_per_era" in stages,
        "post_training_full_available": False,
        "stages": {"emitted": sorted(stages), "omissions": omissions},
    }
    return ScoringArtifactBundle(series_frames={}, manifest=manifest, stage_frames=stages)


def run_unity_scoring(
    *, request: RunScoringRequest, progress: Callable[[dict[str, object]], None] | None = None
) -> RunScoringResult:
    """Use the same scoring/artifact path for benchmark validation and future runs."""
    from numereng.features.scoring.service import _refreshed_canonical_stages, _validate_requested_population

    if (request.era_col, request.id_col) != ("date", "numerai_ticker"):
        raise TrainingDataError("unity_requires_date_and_numerai_ticker")
    _validate_requested_population(request)
    summaries, provenance, frames = score_unity_predictions(
        predictions_path=request.predictions_path,
        pred_cols=request.pred_cols,
        data_root=request.data_root,
        data_version=request.data_version,
        scoring_targets=request.scoring_target_cols,
        target_paths=request.feature_source_paths,
        benchmark_path=request.benchmark_source.predictions_path,
        benchmark_col=request.benchmark_source.pred_col,
        meta_model_path=Path(request.meta_model_data_path) if request.meta_model_data_path else None,
        meta_model_col=request.meta_model_col,
        era_filter=request.era_filter,
        progress=progress,
    )
    artifacts = build_unity_artifacts(request, summaries, frames)
    refreshed = tuple(_refreshed_canonical_stages(request.stage, artifacts.stage_frames))
    provenance["execution"] = {"requested_stage": request.stage, "refreshed_canonical_stages": list(refreshed)}
    provenance["stages"] = artifacts.manifest["stages"]
    if request.era_filter is not None:
        provenance["era_filter"] = {
            "mode": request.era_filter.mode,
            "eras": sorted(request.era_filter.eras),
            "population_fingerprint": request.era_filter.population_fingerprint,
        }
    return RunScoringResult(
        summaries=summaries,
        score_provenance=provenance,
        policy=ResolvedScoringPolicy("not_applicable", "not_applicable", 1.0, scoring_contract(request.data_version)),
        artifacts=artifacts,
        requested_stage=request.stage,
        refreshed_stages=refreshed,
    )
