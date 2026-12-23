"""Primary trailing-200 objective through the full Unity workflow, persistence and reload.

The fixture has 205 dates (16 rows, rank-3 neutralizers: cheap, unsaturated) whose first
five predictions are the negated Jupiter60 labels, so the full-history drawdown is set by
those early losses and full vs last-200 mean, std, Sharpe and drawdown all differ widely.
Every summary statistic and per-date/cumulative value is checked against the independent
oracle in memory, in the persisted core summary and in the reloaded series.

USAGE: uv run pytest tests/invariants/unity_scoring/test_window_workflow.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numereng.features.scoring.artifacts import persist_scoring_artifacts
from numereng.features.scoring.unity_artifacts import run_unity_scoring

from ._oracle import expected_unity
from ._synth import JUPITER60, UnitySpec, generate_blocks, write_unity_dataset
from .conftest import assert_summaries_match, unity_request

# --------------------------------------------------------------------------- #
# Fixture
# --------------------------------------------------------------------------- #

WINDOW_SPEC = UnitySpec(
    seed=91,
    n_dates=205,
    rows=16,
    lead_dates=0,
    validation_from=150,
    neutralizer_rank=3,
    cv_folds=5,
    meta=True,
    extra_target_columns=(),
)
OBJECTIVE = "neutral_benchmark_contribution_last_200_dates"
STATS = ("mean", "std", "sharpe", "max_drawdown", "n_dates")
TOL = {"rtol": 1e-9, "atol": 1e-12}


def window_blocks() -> list:
    blocks = generate_blocks(WINDOW_SPEC)
    for block in blocks[:5]:  # early losses outside the trailing window
        block.prediction = -block.labels[JUPITER60].astype(np.float64)
    return blocks


def window_data(path: Path):
    return write_unity_dataset(path, WINDOW_SPEC, blocks=window_blocks())


def _assert_value(actual: object, expected: object, label: object) -> None:
    if expected is None:
        assert actual is None or (isinstance(actual, float) and np.isnan(actual)), (label, actual)
    elif isinstance(expected, int):
        assert int(actual) == expected, (label, actual)  # type: ignore[arg-type]
    else:
        np.testing.assert_allclose(float(actual), expected, err_msg=str(label), **TOL)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_primary_trailing_objective_survives_workflow_persistence_and_reload(tmp_path: Path) -> None:
    data = window_data(tmp_path)
    expected = expected_unity(data, meta=True)
    oracle = expected.summaries()
    full, trailing = oracle["neutral_benchmark_contribution"], oracle[OBJECTIVE]
    assert (full["n_dates"], trailing["n_dates"]) == (205, 200)
    for key in ("ncorr", "neutral_benchmark_contribution", "nmmc"):
        for stat in STATS[:4]:  # distinctness guard: a window mix-up cannot pass
            whole, tail = oracle[key][stat], oracle[f"{key}_last_200_dates"][stat]
            assert abs(whole - tail) > 0.05 * abs(whole), (key, stat)  # type: ignore[operator]

    result = run_unity_scoring(request=unity_request(data, meta_model_data_path=data.meta_path))
    assert result.score_provenance["research_objective"] == f"{OBJECTIVE}.mean"
    assert_summaries_match(result.summaries, oracle, "prediction")

    out = tmp_path / "out"
    persisted = persist_scoring_artifacts(result.artifacts, scoring_dir=out / "artifacts/scoring", output_dir=out)
    manifest = json.loads(persisted.manifest_path.read_text())
    assert manifest["research_objective"] == f"{OBJECTIVE}.mean"
    core = pd.read_parquet(persisted.stage_paths["post_training_core_summary"])
    assert len(core) == 1
    for key, stats in oracle.items():
        for stat, value in stats.items():
            _assert_value(core.iloc[0][f"{key}_{stat}"], value, (key, stat))

    series = pd.read_parquet(persisted.chart_paths["run_metric_series"])
    for key, by_date in expected.values.items():
        rows = series.loc[series["metric_key"] == key]
        dates = sorted(by_date)
        per_era = rows.loc[rows["series_type"] == "per_era"]
        cumulative = rows.loc[rows["series_type"] == "cumulative"]
        assert per_era["era"].tolist() == dates == cumulative["era"].tolist(), key
        values = np.array([by_date[d] for d in dates])
        np.testing.assert_allclose(per_era["value"].to_numpy(), values, rtol=1e-9, atol=1e-12, err_msg=key)
        np.testing.assert_allclose(cumulative["value"].to_numpy(), np.cumsum(values), rtol=1e-9, atol=1e-12)
    folds = pd.read_parquet(persisted.stage_paths["post_fold_per_era"])
    assert folds["era"].tolist() == data.scored_dates and sorted(folds["cv_fold"].unique()) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("count", [199, 200])
def test_trailing_window_is_unavailable_below_200_dates_in_the_workflow(tmp_path: Path, count: int) -> None:
    data = window_data(tmp_path)
    frame = pd.read_parquet(data.predictions_path)
    frame.loc[frame["date"].isin(data.scored_dates[:count])].to_parquet(data.predictions_path, index=False)
    result = run_unity_scoring(request=unity_request(data, meta_model_data_path=data.meta_path))
    row = result.summaries[OBJECTIVE].loc["prediction"]
    assert row["n_dates"] == count
    if count < 200:
        assert [row[stat] for stat in STATS[:4]] == [None] * 4
    else:
        assert all(row[stat] is not None for stat in STATS[:4])
