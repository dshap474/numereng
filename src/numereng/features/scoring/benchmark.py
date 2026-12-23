"""Score supplied Unity benchmark predictions without creating a trained run.

USAGE: validate_unity_benchmark(workspace=Path("."), output_dir=Path("analysis/benchmark"))
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from numereng.config.workspace import resolve_runtime_root
from numereng.features.holdout import EraFilter
from numereng.features.scoring.artifacts import persist_scoring_artifacts
from numereng.features.scoring.models import BenchmarkSource, RunScoringRequest
from numereng.features.scoring.unity import UNITY_BENCHMARK, UNITY_TARGET
from numereng.features.scoring.unity_artifacts import run_unity_scoring

# --------------------------------------------------------------------------- #
# Benchmark validation
# --------------------------------------------------------------------------- #


def validate_unity_benchmark(
    *,
    workspace: Path,
    output_dir: Path,
    data_version: str = "v6.0",
    split: str = "validation",
    dates: tuple[str, ...] = (),
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Persist reproducible scoring receipts; refuse to overwrite prior evidence."""
    if data_version != "v6.0" or split not in {"train", "validation"}:
        raise ValueError("unity_benchmark_requires_v6_train_or_validation")
    workspace = workspace.resolve()
    data_root = resolve_runtime_root(workspace) / "datasets"
    root = data_root / data_version
    output_dir = (workspace / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    predictions = root / f"{split}_benchmark_models.parquet"
    identity = {"data_version": data_version, "split": split, "dates": list(dates), "benchmark": UNITY_BENCHMARK}
    config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    request = RunScoringRequest(
        run_id=f"benchmark-{data_version}-{split}",
        config_hash=config_hash,
        seed=None,
        predictions_path=predictions,
        pred_cols=(UNITY_BENCHMARK,),
        target_col=UNITY_TARGET,
        scoring_target_cols=(UNITY_TARGET,),
        data_version=data_version,
        dataset_variant="non_downsampled",
        feature_set="none",
        feature_source_paths=(root / f"{split}.parquet",),
        dataset_scope="train_plus_validation",
        benchmark_source=BenchmarkSource("path", UNITY_BENCHMARK, predictions, UNITY_BENCHMARK),
        meta_model_col="numerai_meta_model",
        meta_model_data_path=None,
        era_col="date",
        id_col="numerai_ticker",
        data_root=data_root,
        stage="post_training_core",
        era_filter=EraFilter("restrict", frozenset(dates), id_col="numerai_ticker") if dates else None,
    )
    result = run_unity_scoring(request=request, progress=progress)
    persisted = persist_scoring_artifacts(
        result.artifacts,
        scoring_dir=output_dir / "artifacts/scoring",
        output_dir=output_dir,
        selected_stage=request.stage,
    )
    metrics = {key: frame.iloc[0].to_dict() for key, frame in result.summaries.items()}
    series = result.artifacts.stage_frames["run_metric_series"]
    self_contribution = series.loc[
        (series["metric_key"] == "neutral_benchmark_contribution") & (series["series_type"] == "per_era"), "value"
    ]
    maximum = float(self_contribution.abs().max())
    if not maximum < 1e-10:
        raise ValueError(f"unity_benchmark_self_contribution_nonzero:{maximum}")
    payload: dict[str, object] = {
        **identity,
        "status": "validated",
        "kind": "supplied_benchmark_scoring_only",
        "trained_models": 0,
        "scoring_contract": result.policy.scoring_contract,
        "metrics": metrics,
        "self_contribution_max_abs": maximum,
        "nmmc": None,
        "nmmc_reason": "matched_meta_model_unavailable",
        "scoring_manifest": str(persisted.manifest_path),
        "source_population": result.score_provenance["joins"],
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    (output_dir / "score_provenance.json").write_text(
        json.dumps(result.score_provenance, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(result.score_provenance["joins"]["dates"]).to_json(
        output_dir / "coverage.json", orient="records", indent=2
    )
    (output_dir / "validation.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return {key: value for key, value in payload.items() if key != "source_population"}
