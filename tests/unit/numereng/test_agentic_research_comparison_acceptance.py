"""Independent population and numerical acceptance for pinned research comparisons.

USAGE:
    uv run pytest tests/unit/numereng/test_agentic_research_comparison_acceptance.py -q
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import pandas as pd
import pytest

from numereng.agentic_research.engine import boundary
from numereng.agentic_research.engine import loop as research_module
from numereng.agentic_research.engine import types as ar_types
from numereng.features.scoring import metrics, run_service, service
from numereng.features.scoring.models import BenchmarkSource, RunScoringRequest
from numereng.features.training.errors import TrainingError
from tests.unit.numereng.test_agentic_research_program_workflow import EXPERIMENT_ID, _install_seams, _setup

# --------------------------------------------------------------------------- #
# Controlled real scoring fixture
# --------------------------------------------------------------------------- #


class _OfflineClient:
    def download_dataset(self, filename: str, *, dest_path: str | None = None, round_num: int | None = None) -> str:
        pytest.fail(f"Unexpected dataset download: {filename}")


def _initialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, missing_row: bool = False, id_as_index: bool = False
):
    store, experiment, source = _setup(tmp_path, monkeypatch, holdout_n_eras=4, holdout_era_gap=2)
    version = store / "datasets" / "v5.2"
    for name in ("train.parquet", "validation.parquet"):
        path = version / name
        frame = pd.read_parquet(path)
        for target in ("target_cyrusd_20", "target_cyrusd_60"):
            frame[target] = 1.0 - frame[target]
        if missing_row:
            frame.loc[frame["id"] == "id800", "target_cyrusd_60"] = float("nan")
        if id_as_index:
            frame.set_index("id").to_parquet(path)
        else:
            frame.to_parquet(path, index=False)
    benchmark = store / "datasets" / "baselines" / "active_benchmark" / "predictions.parquet"
    frame = pd.read_parquet(benchmark)
    frame["prediction"] = [0.0, 1.0, 1.0, 0.0] * 330
    frame.to_parquet(benchmark, index=False)
    seams = _install_seams(monkeypatch, store)
    seams.train_queue = [("baseline", 0.11)]
    research_module.run_research(
        store_root=store, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    metadata = json.loads((experiment / "experiment.json").read_text())["metadata"]
    monkeypatch.setattr(run_service, "DEFAULT_DATASETS_DIR", store / "datasets")
    return store, metadata


def _request(store: Path, metadata: dict, path: Path, target: str, feature_set: str) -> RunScoringRequest:
    version = store / "datasets" / "v5.2"
    return RunScoringRequest(
        run_id="acceptance",
        config_hash="fixture",
        seed=42,
        predictions_path=path,
        pred_cols=("prediction",),
        target_col=target,
        scoring_target_cols=("target_ender_20",),
        data_version="v5.2",
        dataset_variant="non_downsampled",
        feature_set=feature_set,
        feature_source_paths=(version / "train.parquet", version / "validation.parquet"),
        dataset_scope="train_plus_validation",
        benchmark_source=BenchmarkSource(
            mode="path",
            name="active_benchmark",
            pred_col="prediction",
            predictions_path=store / "datasets" / "baselines" / "active_benchmark" / "predictions.parquet",
        ),
        meta_model_col="numerai_meta_model",
        meta_model_data_path=version / "meta_model.parquet",
        era_col="era",
        id_col="id",
        data_root=store / "datasets",
        scoring_targets_explicit=True,
        stage="post_training_core",
        era_filter=run_service._common_evaluation_filter(metadata[ar_types.EVALUATION_METADATA_KEY]),
    )


def _predictions() -> pd.DataFrame:
    # The fixture contract, not production metadata, specifies search eras 157..319.
    return pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(624, 1276)],
            "era": [f"{era:04d}" for era in range(157, 320) for _ in range(4)],
            "prediction": [0.0, 1 / 3, 2 / 3, 1.0] * 163,
        }
    )


# --------------------------------------------------------------------------- #
# Acceptance claims
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("id_as_index", [False, True])
def test_literal_common_rows_exclude_partial_labels_and_frozen_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, id_as_index: bool
):
    store, metadata = _initialize(tmp_path, monkeypatch, missing_row=True, id_as_index=id_as_index)
    evaluation = metadata[ar_types.EVALUATION_METADATA_KEY]
    frozen = metadata["agentic_research_holdout"]
    assert evaluation["required_embargo_eras"] == 16  # 60d requires the larger purge, even for the 20d seed.
    assert evaluation["split_policy"]["target_horizon"] == "60d"
    assert evaluation["population_eras"] == [f"{era:04d}" for era in range(157, 326)]
    assert evaluation["population_rows"] == 675
    assert evaluation["search_eras"] == [f"{era:04d}" for era in range(157, 320)]
    assert frozen["holdout_eras"] == ["0322", "0323", "0324", "0325"]
    assert frozen["gap_eras"] == ["0320", "0321"]
    actual = run_service._common_evaluation_filter(evaluation)
    expected = frozenset(f"{i // 4 + 1:04d}\0id{i}" for i in range(624, 1276) if i != 800)
    assert actual.row_keys == expected
    assert len(actual.row_keys) == 651
    expected_hash = hashlib.sha256("\n".join(sorted(expected)).encode()).hexdigest()
    assert actual.population_fingerprint == expected_hash


@pytest.mark.parametrize("id_as_index", [False, True])
def test_payout_bmc_orders_cross_target_candidates_against_native_corr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, id_as_index: bool
):
    store, metadata = _initialize(tmp_path, monkeypatch, id_as_index=id_as_index)
    # Four Gaussian ranks are (-a,-b,b,a); symmetric benchmark is orthogonal.
    # Centered payout labels are (-2,-2/3,2/3,2), so contribution is a+b/3.
    # NormalDist is stdlib; no production ranking, projection, or scoring helper is used.
    expected = NormalDist().inv_cdf(0.875) + NormalDist().inv_cdf(0.625) / 3
    results = []
    for target, feature_set, sign in [("target_cyrusd_20", "small", 1), ("target_cyrusd_60", "medium", -1)]:
        frame = _predictions()
        frame[target] = 1.0 - frame["prediction"]
        if sign < 0:
            frame["prediction"] = 1.0 - frame["prediction"]
        path = tmp_path / f"{target}.parquet"
        frame.to_parquet(path, index=False)
        result = service.run_scoring(
            request=_request(store, metadata, path, target, feature_set), client=_OfflineClient()
        )
        summaries = result.summaries
        # Well-conditioned four-row analytic solution, float64, order-one score.
        assert summaries["bmc_last_200_eras"].loc["prediction", "mean"] == pytest.approx(
            sign * expected, rel=0, abs=1e-12
        )
        native_corr = metrics.per_era_corr(frame, ["prediction"], target, "era")
        assert float(native_corr["prediction"].mean()) * sign < 0
        assert "corr" not in summaries  # Native diagnostics are not the pinned ranking objective.
        results.append(summaries)
    assert (
        results[0]["bmc_last_200_eras"].loc["prediction", "mean"]
        > results[1]["bmc_last_200_eras"].loc["prediction", "mean"]
    )


@pytest.mark.parametrize("damage", ["missing_row", "duplicate_row", "missing_era"])
def test_common_scoring_rejects_incomplete_or_duplicate_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
):
    store, metadata = _initialize(tmp_path, monkeypatch)
    frame = _predictions()
    if damage == "missing_row":
        frame = frame.iloc[1:]
    elif damage == "missing_era":
        frame = frame.iloc[4:]
    else:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    path = tmp_path / "incomplete.parquet"
    frame.to_parquet(path, index=False)
    with pytest.raises(TrainingError, match="scoring_common_population_mismatch"):
        service.run_scoring(
            request=_request(store, metadata, path, "target_cyrusd_20", "small"), client=_OfflineClient()
        )


def test_common_labels_reject_missing_id_without_synthesizing_row_numbers(tmp_path: Path):
    path = tmp_path / "missing_id.parquet"
    pd.DataFrame({"era": ["0001"], "target_ender_20": [0.5]}).to_parquet(path, index=False)
    with pytest.raises(
        ar_types.AgenticResearchValidationError, match="evaluation_columns_missing:missing_id.parquet:id"
    ):
        boundary._common_label_frame([path], era_col="era", id_col="id", targets=["target_ender_20"])
