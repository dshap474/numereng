"""Independent population and numerical acceptance for pinned research comparisons.

USAGE:
    uv run pytest tests/unit/numereng/test_agentic_research_comparison_acceptance.py -q
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import pandas as pd
import pytest

from numereng.agentic_research.engine import boundary, context
from numereng.agentic_research.engine import loop as research_module
from numereng.agentic_research.engine import types as ar_types
from numereng.features.experiments import get_experiment
from numereng.features.scoring import metrics, run_service, service
from numereng.features.scoring.artifacts import persist_scoring_artifacts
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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    missing_row: bool = False,
    id_as_index: bool = False,
    benchmark_damage: str | None = None,
    benchmark_id_as_index: bool = False,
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
    if benchmark_damage == "first_era":
        frame = frame[frame["era"] != "0157"]
    elif benchmark_damage == "last_era":
        frame = frame[frame["era"] != "0325"]
    elif benchmark_damage == "ranking_row":
        frame = frame[frame["id"] != "id800"]
    elif benchmark_damage in {"nan", "inf"}:
        frame.loc[frame["id"] == "id800", "prediction"] = float(benchmark_damage)
    elif benchmark_damage == "duplicate":
        frame = pd.concat([frame, frame[frame["id"] == "id800"]], ignore_index=True)
    elif benchmark_damage == "empty":
        frame = frame[frame["era"] < "0157"]
    elif benchmark_damage == "one_row":
        frame = frame[~frame["id"].isin(["id625", "id626", "id627"])]
    elif benchmark_damage == "missing_id":
        frame = frame.drop(columns="id")
    elif benchmark_damage == "id_only":
        frame = frame.drop(columns="era")
    if benchmark_id_as_index:
        frame.set_index("id").to_parquet(benchmark)
    else:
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
@pytest.mark.parametrize("stage", ["post_training_core", "post_training_full"])
def test_payout_bmc_orders_cross_target_candidates_against_native_corr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, id_as_index: bool, stage: str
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
            request=replace(_request(store, metadata, path, target, feature_set), stage=stage), client=_OfflineClient()
        )
        # Exercise the persistence boundary that rejects incomplete native diagnostics.
        output = tmp_path / target
        persisted = persist_scoring_artifacts(
            result.artifacts,
            scoring_dir=output / "artifacts/scoring",
            output_dir=output,
            selected_stage="all",
        )
        saved = pd.read_parquet(persisted.stage_paths["post_training_core_summary"])
        assert saved["corr_native_mean"].iloc[0] * sign < 0
        assert result.score_provenance["columns"]["contribution_target_cols"] == ["target_ender_20"]
        summaries = result.summaries
        # Well-conditioned four-row analytic solution, float64, order-one score.
        assert summaries["bmc_last_200_eras"].loc["prediction", "mean"] == pytest.approx(
            sign * expected, rel=0, abs=1e-12
        )
        native_corr = metrics.per_era_corr(frame, ["prediction"], target, "era")
        assert float(native_corr["prediction"].mean()) * sign < 0
        assert summaries["corr"].loc["prediction", "mean"] * sign < 0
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


@pytest.mark.parametrize("benchmark_id_as_index", [False, True])
@pytest.mark.parametrize("damage", ["first_era", "last_era", "ranking_row", "nan", "inf"])
def test_benchmark_eligible_population_is_frozen_before_holdout_and_real_bmc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str, benchmark_id_as_index: bool
):
    splits_seen = []
    split = boundary.era_cv_splits

    def capture_splits(eras, **kwargs):
        result = split(eras, **kwargs)
        splits_seen.append(result)
        return result

    monkeypatch.setattr(boundary, "era_cv_splits", capture_splits)
    store, metadata = _initialize(
        tmp_path, monkeypatch, benchmark_damage=damage, benchmark_id_as_index=benchmark_id_as_index
    )
    evaluation = metadata[ar_types.EVALUATION_METADATA_KEY]
    # Benchmark coverage cannot shift the label-derived training/validation window.
    assert splits_seen[0][0][0] == [f"{era:04d}" for era in range(1, 141)]
    assert splits_seen[0][0][1] == [f"{era:04d}" for era in range(157, 313)]
    first, last = (158 if damage == "first_era" else 157), (324 if damage == "last_era" else 325)
    excluded_ids = {800} if damage in {"ranking_row", "nan", "inf"} else set()
    expected_population = {
        f"{i // 4 + 1:04d}\0id{i}" for i in range((first - 1) * 4, last * 4) if i not in excluded_ids
    }
    expected_search = {key for key in expected_population if int(key.split("\0")[0]) <= last - 6}
    assert evaluation["population_eras"] == [f"{era:04d}" for era in range(first, last + 1)]
    assert evaluation["population_rows"] == len(expected_population)
    assert (
        evaluation["population_fingerprint"]
        == hashlib.sha256("\n".join(sorted(expected_population)).encode()).hexdigest()
    )
    assert metadata["agentic_research_holdout"]["holdout_eras"] == [f"{era:04d}" for era in range(last - 3, last + 1)]
    excluded_rows = 4 if damage in {"first_era", "last_era"} else 1
    excluded_eras = {"first_era": ["0157"], "last_era": ["0325"]}.get(damage, [])
    assert evaluation["benchmark_coverage"] == {
        "policy": "finite_benchmark_intersection",
        "label_population_rows": 676,
        "eligible_rows": 676 - excluded_rows,
        "excluded_rows": excluded_rows,
        "excluded_missing_rows": 0 if damage in {"nan", "inf"} else excluded_rows,
        "excluded_nonfinite_rows": 1 if damage in {"nan", "inf"} else 0,
        "excluded_eras": excluded_eras,
    }
    frame = _predictions()
    frame["target_cyrusd_20"] = 1.0 - frame["prediction"]
    path = tmp_path / "eligible_predictions.parquet"
    frame.to_parquet(path, index=False)
    request = _request(store, metadata, path, "target_cyrusd_20", "small")
    assert request.era_filter.row_keys == expected_search
    scored = service.run_scoring(request=request, client=_OfflineClient())
    population = scored.score_provenance["era_filter"]["scored_population"]
    assert population["rows"] == len(expected_search)
    assert population["fingerprint"] == hashlib.sha256("\n".join(sorted(expected_search)).encode()).hexdigest()
    assert scored.score_provenance["joins"]["benchmark_overlap_rows"] == len(expected_search)
    assert scored.score_provenance["joins"]["benchmark_missing_rows"] == 0
    series = scored.artifacts.stage_frames["run_metric_series"]
    bmc = series[(series["metric_key"] == "bmc") & (series["series_type"] == "per_era")]
    assert set(bmc["era"]) == {f"{era:04d}" for era in range(first, last - 5)}
    assert bmc["value"].notna().all()


@pytest.mark.parametrize(
    "damage, error",
    [
        ("duplicate", "benchmark_duplicate_ids"),
        ("empty", "benchmark_population_empty"),
        ("one_row", "benchmark_population_era_too_small"),
        ("missing_id", "benchmark_identity_columns_missing:id"),
    ],
)
def test_startup_rejects_ambiguous_or_unscorable_benchmark_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str, error: str
):
    with pytest.raises(ar_types.AgenticResearchValidationError, match=error):
        _initialize(tmp_path, monkeypatch, benchmark_damage=damage)


@pytest.mark.parametrize("damage", ["missing_benchmark_row", "benchmark_nan", "prediction_inf", "payout_nan"])
def test_frozen_scoring_rejects_post_freeze_narrowing_and_nonfinite_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
):
    store, metadata = _initialize(tmp_path, monkeypatch)
    frame = _predictions()
    frame["target_cyrusd_20"] = 1.0 - frame["prediction"]
    path = tmp_path / "predictions.parquet"
    frame.to_parquet(path, index=False)
    # Resolve the frozen request before simulating a changed scoring input.
    request = _request(store, metadata, path, "target_cyrusd_20", "small")
    if damage in {"missing_benchmark_row", "benchmark_nan"}:
        benchmark = store / "datasets" / "baselines" / "active_benchmark" / "predictions.parquet"
        benchmark_frame = pd.read_parquet(benchmark)
        if damage == "missing_benchmark_row":
            benchmark_frame = benchmark_frame[benchmark_frame["id"] != "id800"]
        else:
            benchmark_frame.loc[benchmark_frame["id"] == "id800", "prediction"] = float("nan")
        changed_benchmark = tmp_path / "changed_benchmark.parquet"
        benchmark_frame.to_parquet(changed_benchmark, index=False)
        request = replace(
            request, benchmark_source=replace(request.benchmark_source, predictions_path=changed_benchmark)
        )
    else:
        if damage == "prediction_inf":
            frame.loc[frame["id"] == "id800", "prediction"] = float("inf")
        else:
            frame["target_ender_20"] = frame["prediction"]
            frame.loc[frame["id"] == "id800", "target_ender_20"] = float("nan")
        frame.to_parquet(path, index=False)
    with pytest.raises(TrainingError, match="training_scoring_common_benchmark_(population_mismatch|nonfinite)"):
        service.run_scoring(request=request, client=_OfflineClient())
    if damage == "missing_benchmark_row":
        # The strict guard is confined to frozen research, preserving generic overlap semantics.
        generic = service.run_scoring(request=replace(request, era_filter=None), client=_OfflineClient())
        assert generic.score_provenance["joins"]["benchmark_missing_rows"] == 1


def test_old_label_only_population_cannot_be_silently_migrated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, metadata = _initialize(tmp_path, monkeypatch, benchmark_damage="first_era")
    legacy = dict(metadata[ar_types.EVALUATION_METADATA_KEY])
    legacy.pop("benchmark_coverage")
    legacy["population_eras"] = [f"{era:04d}" for era in range(157, 326)]
    legacy["population_rows"] = 676
    old_keys = {f"{i // 4 + 1:04d}\0id{i}" for i in range(624, 1300)}
    legacy["population_fingerprint"] = hashlib.sha256("\n".join(sorted(old_keys)).encode()).hexdigest()
    before = json.dumps(legacy, sort_keys=True)
    with pytest.raises(TrainingError, match="training_score_evaluation_population_identity_mismatch"):
        run_service._common_evaluation_filter(legacy)
    assert json.dumps(legacy, sort_keys=True) == before


@pytest.mark.parametrize(
    "consumed, pending, reserved, mode",
    [
        (2, {"round_number": 2, "action": "train"}, True, "train_or_finish"),
        (2, {"round_number": 2, "action": "baseline"}, True, "train_or_finish"),
        (2, None, False, "finish_only"),
        (2, {}, False, "finish_only"),
        (2, {"action": "finish"}, False, "finish_only"),
        (1, None, False, "train_or_finish"),
    ],
)
def test_context_distinguishes_last_reserved_round_from_finish_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumed: int, pending: object, reserved: bool, mode: str
):
    store, metadata = _initialize(tmp_path, monkeypatch, benchmark_damage="first_era")
    experiment = get_experiment(store_root=store, experiment_id=EXPERIMENT_ID)
    state = {"consumed_rounds": consumed, "pending_round": pending, "next_round_number": 2}
    before = json.dumps(state, sort_keys=True)
    assembled = context.build_context(root=store, experiment=experiment, report=None, state=state)
    assert assembled["budget"]["remaining_rounds"] == 2 - consumed
    assert assembled["budget"]["current_round_reserved"] is reserved
    assert assembled["budget"]["decision_mode"] == mode
    assert (
        assembled["evaluation"]["benchmark_coverage"]
        == metadata[ar_types.EVALUATION_METADATA_KEY]["benchmark_coverage"]
    )
    assert json.dumps(state, sort_keys=True) == before


@pytest.mark.parametrize("indexed", [False, True])
def test_id_only_benchmark_is_rejected_before_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indexed: bool):
    # Full scoring preflight requires era; fail before spending a training round.
    with pytest.raises(ar_types.AgenticResearchValidationError, match="benchmark_identity_columns_missing:era"):
        _initialize(tmp_path, monkeypatch, benchmark_damage="id_only", benchmark_id_as_index=indexed)
    assert not list((tmp_path / ".numereng" / "runs").glob("*/run.json"))


def test_resume_missing_benchmark_has_stable_identity_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, _ = _initialize(tmp_path, monkeypatch)
    (store / "datasets" / "baselines" / "active_benchmark" / "predictions.parquet").unlink()
    with pytest.raises(ar_types.AgenticResearchValidationError, match="agentic_research_evaluation_identity_mismatch"):
        research_module.run_research(store_root=store, experiment_id=EXPERIMENT_ID, max_rounds=1)
