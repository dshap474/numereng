"""Persisted scoring and lifecycle regressions.

USAGE: uv run pytest tests/unit/numereng/features/training/test_run_score_service.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pandas as pd
import pyarrow.parquet as pq
import pytest

import numereng.features.scoring.run_service as run_score_module
from numereng.features.scoring.models import PostTrainingScoringResult, ResolvedScoringPolicy, ScoringArtifactBundle
from numereng.features.training.errors import TrainingError

# --------------------------------------------------------------------------- #
# Live scoring lifecycle
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("outcome", ["completed", "failed", "canceled"])
def test_scoring_lifecycle_is_live_once_and_preserves_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    from numereng_viz.store_adapter import VizStoreAdapter, VizStoreConfig

    from numereng.features.telemetry import begin_local_training_session, get_run_lifecycle, mark_job_completed
    from numereng.features.training.models import ScoreRunResult

    root = tmp_path / ".numereng"
    run_dir = root / "runs" / "scoring-run"
    config = root / "experiments" / "scoring-exp" / "configs" / "r1_config.json"
    _write_json(config, {})
    manifest = {"status": "FINISHED", "config": {"path": str(config)}, "experiment_id": "scoring-exp"}
    _write_json(run_dir / "run.json", manifest)
    original_manifest = (run_dir / "run.json").read_bytes()
    previous = begin_local_training_session(
        store_root=root,
        config_path=config,
        run_id="scoring-run",
        run_hash="hash",
        config_hash="config",
        run_dir=run_dir,
        runtime_path=run_dir / "runtime.json",
        source="test",
        experiment_id="scoring-exp",
        operation_type="run",
        job_type="run",
    )
    assert previous is not None
    mark_job_completed(previous, canonical_run_id="scoring-run", run_dir=str(run_dir))
    adapter = VizStoreAdapter(VizStoreConfig(store_root=root, repo_root=tmp_path))
    result = object()

    def compute(**kwargs: object) -> ScoreRunResult:
        live = adapter.get_experiments_overview()["live_experiments"]
        assert len(live) == 1
        assert len(live[0]["runs"]) == 1
        row = live[0]["runs"][0]
        assert row["run_id"] == "scoring-run"
        assert row["current_stage"] == "score_predictions_post_run"
        assert row["progress_label"] == "Scoring predictions"
        assert row["progress_percent"] is None
        lifecycle = get_run_lifecycle(store_root=root, run_id="scoring-run")
        assert lifecycle is not None and lifecycle.last_heartbeat_at and lifecycle.pid
        assert lifecycle.job_type == "scoring"
        with pytest.raises(TrainingError, match="training_run_lock_exists"):
            run_score_module.score_run(run_id="scoring-run", store_root=root)
        if outcome == "failed":
            raise RuntimeError("scoring failed")
        if outcome == "canceled":
            raise KeyboardInterrupt()
        return cast(ScoreRunResult, result)

    monkeypatch.setattr(run_score_module, "_score_run", compute)
    if outcome == "completed":
        assert run_score_module.score_run(run_id="scoring-run", store_root=root, stage="post_training_core") is result
    else:
        with pytest.raises(RuntimeError if outcome == "failed" else KeyboardInterrupt):
            run_score_module.score_run(run_id="scoring-run", store_root=root, stage="post_training_core")
    lifecycle = get_run_lifecycle(store_root=root, run_id="scoring-run")
    assert lifecycle is not None and lifecycle.status == outcome
    assert adapter.get_experiments_overview()["live_experiments"] == []
    assert (run_dir / "run.json").read_bytes() == original_manifest
    assert not (run_dir / ".train.lock").exists()


def test_scoring_reconciliation_preserves_finished_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from numereng.features.telemetry import begin_local_training_session, get_run_lifecycle, reconcile_run_lifecycles
    from numereng.features.telemetry import lifecycle as lifecycle_module

    root = tmp_path / ".numereng"
    run_dir = root / "runs" / "lost-scorer"
    _write_json(run_dir / "run.json", {"status": "FINISHED"})
    before = (run_dir / "run.json").read_bytes()
    session = begin_local_training_session(
        store_root=root,
        config_path=run_dir / "resolved.json",
        run_id="lost-scorer",
        run_hash="hash",
        config_hash="config",
        run_dir=run_dir,
        runtime_path=run_dir / "runtime.json",
        source="test",
        experiment_id=None,
        operation_type="run",
        job_type="scoring",
    )
    assert session is not None
    monkeypatch.setattr(lifecycle_module, "_lifecycle_is_still_active", lambda record: False)
    reconcile_run_lifecycles(store_root=root, run_id="lost-scorer")
    lifecycle = get_run_lifecycle(store_root=root, run_id="lost-scorer")
    assert lifecycle is not None and lifecycle.status == "stale"
    assert (run_dir / "run.json").read_bytes() == before


# --------------------------------------------------------------------------- #
# Scoring artifact fixtures and checks
# --------------------------------------------------------------------------- #


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _summary_frame(mean: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "mean": mean,
                "std": 0.2,
                "sharpe": 0.5,
                "max_drawdown": 0.1,
                "avg_corr_with_benchmark": 0.01,
            }
        ],
        index=["prediction"],
    )


def _scoring_summaries() -> dict[str, pd.DataFrame]:
    return {
        "corr": _summary_frame(0.1),
        "fnc": _summary_frame(0.09),
        "mmc": _summary_frame(0.03),
        "cwmm": _summary_frame(0.2),
        "bmc": _summary_frame(0.01),
        "bmc_last_200_eras": _summary_frame(0.02),
    }


def test_metrics_payload_from_summaries_excludes_payout_fields() -> None:
    payload = run_score_module._metrics_payload_from_summaries(_scoring_summaries())
    assert "payout_estimate" not in payload
    assert "payout_estimate_mean" not in payload
    assert "feature_exposure" not in payload
    assert "max_feature_exposure" not in payload


@pytest.mark.parametrize("profile", ["purged_walk_forward", "full_history_refit"])
def test_score_run_updates_run_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, profile: str) -> None:
    store_root = tmp_path / "store"
    run_id = "run-123"
    run_dir = store_root / "runs" / run_id
    predictions_path = run_dir / "artifacts" / "predictions" / "pred.parquet"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text("placeholder", encoding="utf-8")

    _write_json(
        run_dir / "run.json",
        {
            "run_id": run_id,
            "status": "FINISHED",
            "data": {"version": "v5.2", "feature_set": "medium", "target_col": "target"},
            "artifacts": {
                "predictions": "artifacts/predictions/pred.parquet",
                "resolved_config": "resolved.json",
                "results": "results.json",
            },
            "training": {"engine": {"profile": profile}, "scoring": {"requested_stage": "all", "refreshed_stages": []}},
        },
    )
    _write_json(
        run_dir / "resolved.json",
        {
            "data": {
                "data_version": "v5.2",
                "dataset_variant": "non_downsampled",
                "dataset_scope": "train_plus_validation",
                "feature_set": "medium",
                "target_col": "target",
                "benchmark_source": {"source": "active"},
                "meta_model_col": "numerai_meta_model",
            },
            "output": {"predictions_name": "pred"},
        },
    )
    _write_json(
        run_dir / "results.json",
        {
            "benchmark": {"file": "v5.2/full_benchmark_models.parquet", "model": "v52_lgbm_ender20"},
            "metrics": {"status": "failed", "reason": "old"},
            "output": {"output_dir": str(run_dir), "predictions_file": "artifacts/predictions/pred.parquet"},
            "training": {"scoring": {"requested_stage": "all", "refreshed_stages": []}},
        },
    )

    monkeypatch.setattr(run_score_module, "create_training_data_client", lambda: object())
    monkeypatch.setattr(
        run_score_module,
        "run_scoring",
        lambda **kwargs: PostTrainingScoringResult(
            summaries=_scoring_summaries(),
            score_provenance={
                "stages": {
                    "emitted": ["run_metric_series", "post_training_core_summary"],
                    "omissions": {"post_training_full": "feature_diagnostics_unavailable"},
                }
            },
            policy=ResolvedScoringPolicy(
                fnc_feature_set="fncv3_features",
                fnc_target_policy="scoring_target",
                benchmark_min_overlap_ratio=0.0,
            ),
            artifacts=ScoringArtifactBundle(
                series_frames={},
                manifest={},
                stage_frames={
                    "run_metric_series": pd.DataFrame(
                        [
                            {
                                "run_id": run_id,
                                "config_hash": "abc123",
                                "seed": None,
                                "target_col": "target",
                                "payout_target_col": "target_ender_20",
                                "prediction_col": "prediction",
                                "era": "era1",
                                "metric_key": "corr_native",
                                "series_type": "per_era",
                                "value": 0.12,
                            }
                        ]
                    ),
                    "post_training_core_summary": pd.DataFrame(
                        [
                            {
                                "run_id": run_id,
                                "config_hash": "abc123",
                                "seed": None,
                                "target_col": "target",
                                "payout_target_col": "target_ender_20",
                                "prediction_col": "prediction",
                                "corr_native_mean": 0.1,
                                "corr_native_std": 0.2,
                                "corr_native_sharpe": 0.5,
                                "corr_native_max_drawdown": 0.1,
                            }
                        ]
                    ),
                },
            ),
            requested_stage="all",
            refreshed_stages=("run_metric_series", "post_training_core"),
        ),
    )
    indexed_runs: list[str] = []
    monkeypatch.setattr(
        run_score_module,
        "index_run",
        lambda *, store_root, run_id: indexed_runs.append(run_id),
    )

    result = run_score_module.score_run(run_id=run_id, store_root=store_root)

    assert result.run_id == run_id
    assert result.predictions_path == predictions_path.resolve()
    assert result.metrics_path == run_dir / "metrics.json"
    assert result.score_provenance_path == run_dir / "score_provenance.json"
    assert indexed_runs == [run_id]
    provenance = json.loads(result.score_provenance_path.read_text())
    assert provenance["evaluation_kind"] == ("in_sample" if profile == "full_history_refit" else "out_of_sample")

    saved_results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    resolved_data = cast(
        dict[str, object],
        json.loads((run_dir / "resolved.json").read_text(encoding="utf-8"))["data"],
    )
    expected_benchmark = run_score_module.build_results_benchmark_payload(
        run_score_module.resolve_benchmark_source(
            data_config=resolved_data,
            data_root=run_score_module.DEFAULT_DATASETS_DIR,
        )
    )
    assert saved_results["benchmark"] == expected_benchmark
    assert "model" not in saved_results["benchmark"]
    assert saved_results["metrics"]["corr"]["mean"] == 0.1
    assert "payout_estimate_mean" not in saved_results["metrics"]
    assert saved_results["output"]["score_provenance_file"] == "score_provenance.json"
    assert saved_results["training"]["scoring"]["status"] == "succeeded"
    assert saved_results["training"]["scoring"]["requested_stage"] == "all"
    assert saved_results["training"]["scoring"]["refreshed_stages"] == ["run_metric_series", "post_training_core"]
    assert saved_results["training"]["scoring"]["emitted_stage_files"] == [
        "run_metric_series",
        "post_training_core_summary",
    ]
    assert saved_results["training"]["scoring"]["omissions"]["post_training_full"] == "feature_diagnostics_unavailable"

    saved_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert saved_manifest["artifacts"]["score_provenance"] == "score_provenance.json"
    assert saved_manifest["artifacts"]["scoring_manifest"] == "artifacts/scoring/manifest.json"
    assert saved_manifest["metrics_summary"]["corr"]["mean"] == 0.1
    assert saved_manifest["training"]["scoring"]["status"] == "succeeded"
    assert saved_manifest["training"]["scoring"]["requested_stage"] == "all"
    assert (run_dir / "artifacts" / "scoring" / "run_metric_series.parquet").is_file()
    assert (run_dir / "artifacts" / "scoring" / "post_training_core_summary.parquet").is_file()
    scoring_manifest = json.loads((run_dir / "artifacts" / "scoring" / "manifest.json").read_text(encoding="utf-8"))
    assert scoring_manifest["requested_stage"] == "all"
    assert scoring_manifest["current_canonical_stages"] == ["run_metric_series", "post_training_core"]
    run_metric_parquet = pq.ParquetFile(run_dir / "artifacts" / "scoring" / "run_metric_series.parquet")
    summary_parquet = pq.ParquetFile(run_dir / "artifacts" / "scoring" / "post_training_core_summary.parquet")
    assert run_metric_parquet.metadata.row_group(0).column(0).compression == "ZSTD"
    assert summary_parquet.metadata.row_group(0).column(0).compression == "ZSTD"


def test_score_run_requires_existing_run(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="training_score_run_not_found:run-missing"):
        run_score_module.score_run(run_id="run-missing", store_root=tmp_path / "store")


def test_score_run_replaces_legacy_benchmark_block(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    run_id = "run-legacy"
    run_dir = store_root / "runs" / run_id
    predictions_path = run_dir / "artifacts" / "predictions" / "pred.parquet"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text("placeholder", encoding="utf-8")

    _write_json(
        run_dir / "run.json",
        {
            "run_id": run_id,
            "status": "FINISHED",
            "data": {"version": "v5.2", "feature_set": "medium", "target_col": "target"},
            "artifacts": {
                "predictions": "artifacts/predictions/pred.parquet",
                "resolved_config": "resolved.json",
                "results": "results.json",
            },
        },
    )
    _write_json(
        run_dir / "resolved.json",
        {
            "data": {
                "data_version": "v5.2",
                "dataset_variant": "non_downsampled",
                "dataset_scope": "train_plus_validation",
                "feature_set": "medium",
                "target_col": "target",
                "benchmark_source": {
                    "source": "path",
                    "predictions_path": "benchmarks/custom.parquet",
                    "name": "custom",
                },
                "meta_model_col": "numerai_meta_model",
            },
            "output": {"predictions_name": "pred"},
        },
    )
    _write_json(
        run_dir / "results.json",
        {
            "benchmark": {"file": "v5.2/full_benchmark_models.parquet", "model": "v52_lgbm_ender20"},
            "output": {},
            "training": {},
        },
    )

    monkeypatch.setattr(run_score_module, "create_training_data_client", lambda: object())
    monkeypatch.setattr(
        run_score_module,
        "run_scoring",
        lambda **kwargs: PostTrainingScoringResult(
            summaries=_scoring_summaries(),
            score_provenance={"stages": {"emitted": ["run_metric_series"], "omissions": {}}},
            policy=ResolvedScoringPolicy(
                fnc_feature_set="fncv3_features",
                fnc_target_policy="scoring_target",
                benchmark_min_overlap_ratio=0.0,
            ),
            artifacts=ScoringArtifactBundle(
                series_frames={},
                manifest={},
                stage_frames={
                    "run_metric_series": pd.DataFrame(
                        [
                            {
                                "run_id": run_id,
                                "config_hash": "abc123",
                                "seed": None,
                                "target_col": "target",
                                "payout_target_col": "target_ender_20",
                                "prediction_col": "prediction",
                                "era": "era1",
                                "metric_key": "corr_native",
                                "series_type": "per_era",
                                "value": 0.12,
                            }
                        ]
                    ),
                },
            ),
            requested_stage="run_metric_series",
            refreshed_stages=("run_metric_series",),
        ),
    )
    monkeypatch.setattr(run_score_module, "index_run", lambda **kwargs: None)

    run_score_module.score_run(run_id=run_id, store_root=store_root, stage="run_metric_series")

    saved_results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert saved_results["benchmark"] == {
        "mode": "path",
        "name": "custom",
        "file": str((run_score_module.DEFAULT_DATASETS_DIR / "benchmarks" / "custom.parquet").resolve()),
        "pred_col": "prediction",
        "metadata_file": None,
    }
    assert "model" not in saved_results["benchmark"]


def test_score_run_partial_stage_preserves_existing_unselected_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "store"
    run_id = "run-123"
    run_dir = store_root / "runs" / run_id
    predictions_path = run_dir / "artifacts" / "predictions" / "pred.parquet"
    scoring_dir = run_dir / "artifacts" / "scoring"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text("placeholder", encoding="utf-8")
    scoring_dir.mkdir(parents=True, exist_ok=True)
    existing_stage = scoring_dir / "post_training_core_summary.parquet"
    pd.DataFrame(
        [
            {
                "run_id": run_id,
                "config_hash": "abc123",
                "seed": None,
                "target_col": "target",
                "payout_target_col": "target_ender_20",
                "prediction_col": "prediction",
                "corr_native_mean": 0.2,
                "corr_native_std": 0.1,
                "corr_native_sharpe": 0.4,
                "corr_native_max_drawdown": 0.2,
            }
        ]
    ).to_parquet(existing_stage, index=False)

    _write_json(
        run_dir / "run.json",
        {
            "run_id": run_id,
            "status": "FINISHED",
            "data": {"version": "v5.2", "feature_set": "medium", "target_col": "target"},
            "artifacts": {
                "predictions": "artifacts/predictions/pred.parquet",
                "resolved_config": "resolved.json",
                "results": "results.json",
            },
        },
    )
    _write_json(
        run_dir / "resolved.json",
        {
            "data": {
                "data_version": "v5.2",
                "dataset_variant": "non_downsampled",
                "dataset_scope": "train_plus_validation",
                "feature_set": "medium",
                "target_col": "target",
                "benchmark_source": {"source": "active"},
                "meta_model_col": "numerai_meta_model",
            },
            "output": {"predictions_name": "pred"},
        },
    )
    _write_json(run_dir / "results.json", {"output": {}, "training": {}})

    monkeypatch.setattr(run_score_module, "create_training_data_client", lambda: object())
    monkeypatch.setattr(
        run_score_module,
        "run_scoring",
        lambda **kwargs: PostTrainingScoringResult(
            summaries=_scoring_summaries(),
            score_provenance={"stages": {"emitted": ["run_metric_series"], "omissions": {}}},
            policy=ResolvedScoringPolicy(
                fnc_feature_set="fncv3_features",
                fnc_target_policy="scoring_target",
                benchmark_min_overlap_ratio=0.0,
            ),
            artifacts=ScoringArtifactBundle(
                series_frames={},
                manifest={},
                stage_frames={
                    "run_metric_series": pd.DataFrame(
                        [
                            {
                                "run_id": run_id,
                                "config_hash": "abc123",
                                "seed": None,
                                "target_col": "target",
                                "payout_target_col": "target_ender_20",
                                "prediction_col": "prediction",
                                "era": "era1",
                                "metric_key": "corr_native",
                                "series_type": "per_era",
                                "value": 0.12,
                            }
                        ]
                    ),
                },
            ),
            requested_stage="run_metric_series",
            refreshed_stages=("run_metric_series",),
        ),
    )
    monkeypatch.setattr(run_score_module, "index_run", lambda **kwargs: None)

    run_score_module.score_run(run_id=run_id, store_root=store_root, stage="run_metric_series")

    assert (scoring_dir / "run_metric_series.parquet").is_file()
    assert existing_stage.is_file()
    scoring_manifest = json.loads((scoring_dir / "manifest.json").read_text(encoding="utf-8"))
    assert scoring_manifest["requested_stage"] == "run_metric_series"
    assert scoring_manifest["current_canonical_stages"] == ["run_metric_series", "post_training_core"]
    assert scoring_manifest["refreshed_canonical_stages"] == ["run_metric_series"]


def test_score_run_stage_limited_provenance_matches_persisted_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store_root = tmp_path / "store"
    run_id = "run-123"
    run_dir = store_root / "runs" / run_id
    predictions_path = run_dir / "artifacts" / "predictions" / "pred.parquet"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text("placeholder", encoding="utf-8")

    _write_json(
        run_dir / "run.json",
        {
            "run_id": run_id,
            "status": "FINISHED",
            "data": {"version": "v5.2", "feature_set": "medium", "target_col": "target"},
            "artifacts": {
                "predictions": "artifacts/predictions/pred.parquet",
                "resolved_config": "resolved.json",
                "results": "results.json",
            },
        },
    )
    _write_json(
        run_dir / "resolved.json",
        {
            "data": {
                "data_version": "v5.2",
                "dataset_variant": "non_downsampled",
                "dataset_scope": "train_plus_validation",
                "feature_set": "medium",
                "target_col": "target",
                "benchmark_source": {"source": "active"},
                "meta_model_col": "numerai_meta_model",
            },
            "output": {"predictions_name": "pred"},
        },
    )
    _write_json(run_dir / "results.json", {"output": {}, "training": {}})

    monkeypatch.setattr(run_score_module, "create_training_data_client", lambda: object())
    monkeypatch.setattr(
        run_score_module,
        "run_scoring",
        lambda **kwargs: PostTrainingScoringResult(
            summaries=_scoring_summaries(),
            score_provenance={
                "stages": {
                    "emitted": ["post_training_core_summary"],
                    "omissions": {"post_training_full": "not_requested"},
                },
                "artifacts": {
                    "charts": ["run_metric_series"],
                    "stage_files": [
                        "post_fold_per_era",
                        "post_fold_snapshots",
                        "post_training_core_summary",
                        "run_metric_series",
                    ],
                },
            },
            policy=ResolvedScoringPolicy(
                fnc_feature_set="fncv3_features",
                fnc_target_policy="scoring_target",
                benchmark_min_overlap_ratio=0.0,
            ),
            artifacts=ScoringArtifactBundle(
                series_frames={},
                manifest={},
                stage_frames={
                    "run_metric_series": pd.DataFrame(
                        [
                            {
                                "run_id": run_id,
                                "config_hash": "abc123",
                                "seed": None,
                                "target_col": "target",
                                "payout_target_col": "target_ender_20",
                                "prediction_col": "prediction",
                                "era": "era1",
                                "metric_key": "corr_native",
                                "series_type": "per_era",
                                "value": 0.12,
                            }
                        ]
                    ),
                    "post_training_core_summary": pd.DataFrame(
                        [
                            {
                                "run_id": run_id,
                                "config_hash": "abc123",
                                "seed": None,
                                "target_col": "target",
                                "payout_target_col": "target_ender_20",
                                "prediction_col": "prediction",
                                "corr_native_mean": 0.1,
                                "corr_native_std": 0.2,
                                "corr_native_sharpe": 0.5,
                                "corr_native_max_drawdown": 0.1,
                            }
                        ]
                    ),
                },
            ),
            requested_stage="post_training_core",
            refreshed_stages=("run_metric_series", "post_training_core"),
        ),
    )
    monkeypatch.setattr(run_score_module, "index_run", lambda **kwargs: None)

    run_score_module.score_run(run_id=run_id, store_root=store_root, stage="post_training_core")

    saved_provenance = json.loads((run_dir / "score_provenance.json").read_text(encoding="utf-8"))
    artifacts_block = cast(dict[str, object], saved_provenance["artifacts"])
    assert artifacts_block["charts"] == ["run_metric_series"]
    assert artifacts_block["stage_files"] == ["post_training_core_summary"]
    assert artifacts_block["requested_stage"] == "post_training_core"
    assert artifacts_block["refreshed_canonical_stages"] == ["run_metric_series", "post_training_core"]
    saved_results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert saved_results["training"]["scoring"]["emitted_stage_files"] == [
        "run_metric_series",
        "post_training_core_summary",
    ]
    assert saved_results["training"]["scoring"]["omissions"] == {"post_training_full": "not_requested"}
    assert (run_dir / "artifacts" / "scoring" / "run_metric_series.parquet").is_file()
    scoring_manifest = json.loads((run_dir / "artifacts" / "scoring" / "manifest.json").read_text(encoding="utf-8"))
    assert scoring_manifest["current_canonical_stages"] == ["run_metric_series", "post_training_core"]
