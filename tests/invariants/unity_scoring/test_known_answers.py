"""Hand-calculated Unity goldens; constants come from stdlib NormalDist, not scipy/numerai_tools.

With 300 all-zero neutralizers the projection keeps only the intercept, so every value
below is a closed form of a = Phi^-1(7/8) and b = Phi^-1(5/8).

USAGE: uv run pytest tests/invariants/unity_scoring/test_known_answers.py -q
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from statistics import NormalDist

import numerai_tools.scoring as official
import numpy as np
import pandas as pd
import pytest

from numereng.features.scoring.unity import summarize_unity_scores

from ._oracle import (
    OracleUncertified,
    classified_residual,
    design_rank,
    expected_unity,
    rank_gauss,
    relative_singular_values,
    residual_bound,
    residualize,
)
from ._synth import JUPITER60, N_NEUTRALIZERS, DateBlock, UnitySpec, write_unity_dataset
from .conftest import score, series_dict

# --------------------------------------------------------------------------- #
# Closed-form constants
# --------------------------------------------------------------------------- #

A = NormalDist().inv_cdf(0.875)
B = NormalDist().inv_cdf(0.625)
TICKERS = np.array(["A", "B", "C", "D"], dtype=object)
PRED = np.array([0.1, 0.4, 0.2, 0.3])
LABEL = np.array([0.0, 1.0, 0.25, 0.75], dtype=np.float32)
BENCH = np.array([0.3, 0.2, 0.1, 0.4], dtype=np.float32)


def _zeros(n: int) -> np.ndarray:
    return np.zeros((n, N_NEUTRALIZERS), dtype=np.float32)


def _write(tmp_path: Path, blocks: list[DateBlock], **spec: object) -> object:
    base = {"split_files": False, "shuffle_within_date": True, "seed": 11, "lead_dates": 0, "n_dates": len(blocks)}
    return write_unity_dataset(tmp_path, UnitySpec(**{**base, **spec}), blocks=blocks)


def _block(date: str = "2024-01-05", **overrides: object) -> DateBlock:
    fields = {
        "date": date,
        "tickers": TICKERS,
        "prediction": PRED,
        "labels": {JUPITER60: LABEL, "target_jupiter_20": LABEL},
        "neutralizers": _zeros(4),
        "benchmark": BENCH,
        "meta": PRED.astype(np.float32),
        "cv_fold": None,
    }
    fields.update(overrides)
    return DateBlock(**fields)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Per-date metric goldens
# --------------------------------------------------------------------------- #


def test_intercept_only_ncorr_bmc_and_self_nmmc_match_closed_forms(tmp_path: Path) -> None:
    data = _write(tmp_path, [_block()], meta=True)
    summaries, provenance, series = score(data, meta_model_path=data.meta_path)
    values = series_dict(series)
    expected_ncorr = (A + B / 2) / math.sqrt(2 * (A * A + B * B) * 0.625)
    assert values["ncorr"]["2024-01-05"] == pytest.approx(expected_ncorr, rel=1e-12)
    assert values["ncorr"]["2024-01-05"] == pytest.approx(0.981350, abs=5e-6)
    # Benchmark ranks are orthogonal to prediction ranks, so contribution = mean(4y_c * g_p).
    assert values["neutral_benchmark_contribution"]["2024-01-05"] == pytest.approx(A + B / 2, rel=1e-12)
    # Meta model equal to predictions has zero neutral contribution.
    assert abs(values["nmmc"]["2024-01-05"]) < 1e-15
    assert provenance["metric_semantics"]["nmmc"].startswith("official neutral_contribution")
    assert summaries["ncorr"].loc["prediction", "n_dates"] == 1


def test_indicator_neutralizer_removes_group_means(tmp_path: Path) -> None:
    neutral = _zeros(4)
    neutral[:, 0] = np.array([1, 0, 1, 0], dtype=np.float32)
    data = _write(tmp_path, [_block(neutralizers=neutral)])
    _, _, series = score(data)
    # resid = (a-b)/2 * [-1, 1, 1, -1]; corr with centered labels is 0.5 / (2 * sqrt(0.625)).
    assert series_dict(series)["ncorr"]["2024-01-05"] == pytest.approx(1 / math.sqrt(10), rel=1e-12)


# --------------------------------------------------------------------------- #
# rcond cutoff goldens: one tiny direction on each side of 1e-6 * s_max
# --------------------------------------------------------------------------- #

INTERCEPT_ONLY = (A + B / 2) / math.sqrt(2 * (A * A + B * B) * 0.625)
INDICATOR = 1 / math.sqrt(10)
# Column c*[1,0,1,0] next to the intercept has relative singular value ~c/2 (s_max ~ 2).
STRADDLE = {1e-7: INTERCEPT_ONLY, 1.6e-6: INTERCEPT_ONLY, 2.4e-6: INDICATOR, 1e-5: INDICATOR}


def _straddle_ncorr(tmp_path: Path, scale: float) -> tuple[float, float]:
    neutral = _zeros(4)
    neutral[:, 0] = np.float32(scale) * np.array([1, 0, 1, 0], dtype=np.float32)
    ratio = float(relative_singular_values(neutral)[1])
    data = _write(tmp_path / f"straddle-{scale}", [_block(neutralizers=neutral)])
    return ratio, series_dict(score(data)[2])["ncorr"]["2024-01-05"]


@pytest.mark.parametrize("scale", sorted(STRADDLE))
def test_rcond_cutoff_discards_below_and_keeps_above_one_millionth(tmp_path: Path, scale: float) -> None:
    ratio, value = _straddle_ncorr(tmp_path, scale)
    kept = STRADDLE[scale] == INDICATOR
    # The fixture must sit clearly on its side of the documented cutoff (>=15% margin).
    assert (ratio > 1.15e-6) if kept else (ratio < 0.85e-6), ratio
    assert value == pytest.approx(STRADDLE[scale], rel=1e-8)


@pytest.mark.parametrize("mutant_rcond", [1e-10, 1e-7, 1e-5, 1e-4])
def test_wrong_rcond_mutants_fail_the_straddle_goldens(tmp_path: Path, monkeypatch, mutant_rcond: float) -> None:
    """Verifier self-check: a solver with any other cutoff decade must miss at least one golden."""
    real = np.linalg.lstsq
    monkeypatch.setattr(official.np.linalg, "lstsq", lambda a, b, rcond=None: real(a, b, rcond=mutant_rcond))
    misses = [
        scale
        for scale, expected in STRADDLE.items()
        if _straddle_ncorr(tmp_path / str(mutant_rcond), scale)[1] != pytest.approx(expected, rel=1e-8)
    ]
    assert misses, f"rcond={mutant_rcond} passed every cutoff golden"


def test_two_row_intercept_only_population_is_valid_not_saturated(tmp_path: Path) -> None:
    """Small n alone is not D2: with zero neutralizers two rows keep one residual dimension."""
    block = _block(
        tickers=TICKERS[:2],
        prediction=PRED[:2],
        labels={JUPITER60: LABEL[:2], "target_jupiter_20": LABEL[:2]},
        neutralizers=_zeros(2),
        benchmark=BENCH[:2],
        meta=None,
    )
    _, _, series = score(_write(tmp_path, [block]))
    # Predictions (0.1, 0.4) and labels (0, 1) rank the same way: corr is exactly +1.
    assert series_dict(series)["ncorr"]["2024-01-05"] == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# Exact-span residuals (astra-review-02 finding 4)
# --------------------------------------------------------------------------- #

INDICATOR_0101 = np.array([0, 1, 0, 1], dtype=np.float32)


def _indicator_neutralizers() -> np.ndarray:
    neutral = _zeros(4)
    neutral[:, 0] = INDICATOR_0101
    return neutral


def test_exact_span_prediction_is_undefined_in_the_oracle_not_rounding_noise(tmp_path: Path) -> None:
    """p = n0 = (0,1,0,1): ranks (1.5,3.5,1.5,3.5) give g = c(2 n0 - 1) with c = Phi^-1(3/4), so g lies in
    span(n0, 1) and its exact residual is zero although the design has rank 2 of 4 (unsaturated).
    NCORR is 0/0 and NMMC with meta = p has rm = 0 (undefined); BMC is exactly 0 because rp = 0 and
    the benchmark residual is (A+B)/2 (1,-1,-1,1) != 0."""
    p = INDICATOR_0101.astype(np.float64)
    neutral = _indicator_neutralizers()
    assert design_rank(neutral) == 2
    c = NormalDist().inv_cdf(0.75)
    gaussian = rank_gauss(p)
    np.testing.assert_allclose(gaussian, c * (2 * p - 1), rtol=1e-15)
    noise = residualize(gaussian, neutral)
    # The floating residual is rounding noise below the certification bound (the hole being closed):
    assert 0 < float(np.linalg.norm(noise)) <= residual_bound(neutral, float(np.linalg.norm(gaussian)))
    assert classified_residual(p, neutral, where="golden") is None
    bench_residual = classified_residual(BENCH, neutral, where="golden")
    np.testing.assert_allclose(bench_residual, (A + B) / 2 * np.array([1, -1, -1, 1]), rtol=1e-12)
    block = _block(prediction=p, neutralizers=neutral, meta=INDICATOR_0101)
    expected = expected_unity(_write(tmp_path, [block], meta=True), meta=True)
    assert expected.undefined == {"ncorr": {"2024-01-05": "exact_span"}, "nmmc": {"2024-01-05": "exact_span"}}
    assert expected.values == {"neutral_benchmark_contribution": {"2024-01-05": 0.0}}


def test_rank_two_design_with_a_genuine_residual_is_scored_exactly(tmp_path: Path) -> None:
    """Same rank-2 design, genuine residual: g = (-A, A, -B, B) leaves (A-B)/2 (-1, 1, 1, -1), so NCORR is
    0.5 / (2 sqrt(0.625)) = 1/sqrt(10) in production and in the oracle (low rank alone is valid)."""
    neutral = _indicator_neutralizers()
    residual = classified_residual(PRED, neutral, where="control")
    np.testing.assert_allclose(residual, (A - B) / 2 * np.array([-1, 1, 1, -1]), rtol=1e-12)
    data = _write(tmp_path, [_block(neutralizers=neutral, meta=None)])
    value = series_dict(score(data)[2])["ncorr"]["2024-01-05"]
    assert value == pytest.approx(1 / math.sqrt(10), rel=1e-12)
    expected = expected_unity(data)
    assert expected.undefined == {} and expected.values["ncorr"]["2024-01-05"] == pytest.approx(
        1 / math.sqrt(10), rel=1e-12
    )


def test_oracle_refuses_tolerance_limited_residuals() -> None:
    """Undecidable within the oracle's means -> OracleUncertified, never a value. A 1e-7 column orthogonal
    to n0 and 1 is discarded by rcond, so the spec's projection is exactly span(n0, 1) and g = c(2 n0 - 1)
    has a zero residual; but the exact rational rank (3) is not the truncated rank (2), so the oracle
    cannot prove it, and the floating residual is below the rounding bound."""
    neutral = _indicator_neutralizers()
    neutral[:, 1] = np.float32(1e-7) * np.array([1, -1, -1, 1], dtype=np.float32)
    assert design_rank(neutral) == 2
    with pytest.raises(OracleUncertified, match="exact check=None"):
        classified_residual(INDICATOR_0101, neutral, where="uncertified")
    # A one-level (constant) input is exactly zero whatever the design: g = Phi^-1(1/2) 1 = 0.
    assert classified_residual(np.full(4, 0.5), neutral, where="constant") is None


def test_tied_predictions_use_average_ranks(tmp_path: Path) -> None:
    tied = np.array([0.2, 0.2, 0.1, 0.3])
    data = _write(tmp_path, [_block(prediction=tied)])
    _, _, series = score(data)
    # Ranks (2.5, 2.5, 1, 4) -> g = (0, 0, -a, a); corr = 0.5a / (sqrt(2) a sqrt(0.625)) = 1/sqrt(5).
    assert series_dict(series)["ncorr"]["2024-01-05"] == pytest.approx(1 / math.sqrt(5), rel=1e-12)


def test_ranks_use_only_mature_rows_and_targets_keep_separate_populations(tmp_path: Path) -> None:
    tickers = np.array(["A", "B", "C", "D", "E", "F"], dtype=object)
    prediction = np.array([0.1, 0.4, 0.2, 0.3, -50.0, 99.0])
    nan = np.float32(np.nan)
    jupiter60 = np.array([0.0, 1.0, 0.25, 0.75, nan, nan], dtype=np.float32)
    jupiter20 = np.array([0.0, 1.0, 0.25, 0.75, 0.5, nan], dtype=np.float32)
    block = _block(
        tickers=tickers,
        prediction=prediction,
        labels={JUPITER60: jupiter60, "target_jupiter_20": jupiter20},
        neutralizers=_zeros(6),
        benchmark=np.array([0.3, 0.2, 0.1, 0.4, 7.0, -7.0], dtype=np.float32),
        meta=None,
    )
    data = _write(tmp_path, [block], targets=(JUPITER60, "target_jupiter_20"))
    _, provenance, series = score(data)
    values = series_dict(series)
    expected = (A + B / 2) / math.sqrt(2 * (A * A + B * B) * 0.625)
    assert values["ncorr"]["2024-01-05"] == pytest.approx(expected, rel=1e-12)
    # Five mature jupiter20 rows: ranks of (0.1,0.4,0.2,0.3,-50) -> u = (1.5,4.5,2.5,3.5,0.5)/5.
    g = np.array([NormalDist().inv_cdf(u / 5) for u in (1.5, 4.5, 2.5, 3.5, 0.5)])
    y = np.array([0.0, 1.0, 0.25, 0.75, 0.5])
    g, y = g - g.mean(), y - y.mean()
    assert values["ncorr_jupiter20"]["2024-01-05"] == pytest.approx(g @ y / math.sqrt((g @ g) * (y @ y)), rel=1e-12)
    joins = provenance["joins"]
    assert joins["dates"][0]["targets"] == {JUPITER60: 4, "target_jupiter_20": 5}
    assert (joins["predictions_rows"], joins["scored_rows"], joins["excluded_immature_rows"]) == (6, 4, 2)
    digest = hashlib.sha256(b"".join(f"2024-01-05\0{t}\n".encode() for t in "ABCD")).hexdigest()
    assert provenance["population_sha256"] == digest


def test_continuous_target_is_not_scaled_but_unit_interval_target_is(tmp_path: Path) -> None:
    labels = np.array([-0.02, 0.03, -0.01, 0.01], dtype=np.float32)
    block = _block(labels={JUPITER60: LABEL, "target_raw_return_20": labels}, meta=None)
    data = _write(tmp_path, [block], targets=(JUPITER60, "target_raw_return_20"))
    _, _, series = score(data, scoring_targets=(JUPITER60, "target_raw_return_20"))
    values = series_dict(series)
    centered = labels.astype(np.float64) - float(np.mean(labels.astype(np.float64)))
    g_p = np.array([-A, A, -B, B])
    expected = float(centered @ g_p) / 4
    assert values["neutral_benchmark_contribution_rawreturn20"]["2024-01-05"] == pytest.approx(expected, rel=1e-6)
    assert values["neutral_benchmark_contribution"]["2024-01-05"] == pytest.approx(A + B / 2, rel=1e-12)


# --------------------------------------------------------------------------- #
# Summary goldens
# --------------------------------------------------------------------------- #


def _frame(values: list[float], dates: list[str] | None = None) -> pd.DataFrame:
    dates = dates or [f"2024-{index // 28 + 1:02d}-{index % 28 + 1:02d}" for index in range(len(values))]
    return pd.DataFrame({"prediction": values}, index=pd.Index(dates, name="era"))


def test_summary_statistics_are_date_sorted_population_statistics() -> None:
    frame = _frame([0.3, 0.1, -0.2], ["2024-01-19", "2024-01-05", "2024-01-12"])
    summary = summarize_unity_scores({"ncorr": frame})
    full = summary["ncorr"].loc["prediction"]
    std = math.sqrt(((0.1 - 0.2 / 3) ** 2 + (-0.2 - 0.2 / 3) ** 2 + (0.3 - 0.2 / 3) ** 2) / 3)
    assert full["mean"] == pytest.approx(0.2 / 3, rel=1e-12)
    assert full["std"] == pytest.approx(std, rel=1e-12)
    assert full["sharpe"] == pytest.approx((0.2 / 3) / std, rel=1e-12)
    # Date order 0.1, -0.2, 0.3: cumulative 0.1, -0.1, 0.2; peak-to-trough 0.2 (from the first point).
    assert full["max_drawdown"] == pytest.approx(0.2, rel=1e-12)
    assert full["n_dates"] == 3
    last = summary["ncorr_last_200_dates"].loc["prediction"]
    assert [last[key] for key in ("mean", "std", "sharpe", "max_drawdown")] == [None] * 4
    assert last["n_dates"] == 3


@pytest.mark.parametrize("count", [199, 200, 201])
def test_last_200_window_requires_exactly_200_latest_dates(count: int) -> None:
    values = [float(index % 7) / 100 - 0.03 for index in range(count)]
    summary = summarize_unity_scores({"key": _frame(values)})
    last = summary["key_last_200_dates"].loc["prediction"]
    assert last["n_dates"] == min(count, 200)
    if count < 200:
        assert last["mean"] is None
    else:
        assert last["mean"] == pytest.approx(float(np.mean(values[-200:])), rel=1e-12)


def test_zero_series_has_unavailable_sharpe_not_inf() -> None:
    summary = summarize_unity_scores({"key": _frame([0.0, 0.0, 0.0])})
    row = summary["key"].loc["prediction"]
    assert row["mean"] == 0.0 and row["std"] == 0.0 and row["sharpe"] is None and row["max_drawdown"] == 0.0
