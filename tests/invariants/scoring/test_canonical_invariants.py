"""First-principles invariants for canonical Numerai scoring (`metrics.py`, `_fastops.py`, `summary_metrics.py`).

Covers hand-calculated closed forms (using stdlib NormalDist), differential parity against
independent SciPy/NumPy reference oracles (`atol=1e-6`, `1e-10` on zero identities),
metamorphic/causal invariants (monotone invariance, negation, row-order independence, era
isolation, target-specific NaN mask isolation), edge inputs (ties, NaNs, rank-deficient and
constant neutralizers, non-contiguous arrays), and strict xfail pins for confirmed source defects.

USAGE: uv run pytest tests/invariants/scoring/test_canonical_invariants.py -q
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist

import numerai_tools.scoring as official
import numpy as np
import pandas as pd
import pytest

from numereng.features.scoring import _fastops, metrics, summary_metrics

from ._oracle import (
    oracle_contribution,
    oracle_cwmm,
    oracle_feature_exposure,
    oracle_fnc,
    oracle_max_feature_corr,
    oracle_numerai_corr,
    oracle_summary,
    rank_gauss,
    svd_neutralize,
)

# --------------------------------------------------------------------------- #
# Closed-form hand-calculated goldens (n = 4, stdlib NormalDist only)
# --------------------------------------------------------------------------- #

A = NormalDist().inv_cdf(0.875)
B = NormalDist().inv_cdf(0.625)
PRED4 = np.array([0.1, 0.4, 0.2, 0.3], dtype=np.float64)
BENCH4 = np.array([0.3, 0.2, 0.1, 0.4], dtype=np.float64)
LABEL4 = np.array([0.0, 1.0, 0.25, 0.75], dtype=np.float64)


def _signed_p15(x: float) -> float:
    return math.copysign(abs(x) ** 1.5, x)


def test_closed_form_numerai_corr_cwmm_contribution_and_fnc_match_hand_math() -> None:
    """For n=4, ranks (1,4,2,3) -> g=(-A, A, -B, B); centered labels (-0.5, 0.5, -0.25, 0.25)."""
    gp = np.array([-A, A, -B, B], dtype=np.float64)
    p15 = np.array([_signed_p15(v) for v in gp], dtype=np.float64)
    yc = np.array([-0.5, 0.5, -0.25, 0.25], dtype=np.float64)
    y15 = np.array([_signed_p15(v) for v in yc], dtype=np.float64)

    expected_corr = float((p15 @ y15) / math.sqrt(float(p15 @ p15) * float(y15 @ y15)))
    bc = BENCH4 - float(np.mean(BENCH4))
    expected_cwmm = float((p15 @ bc) / math.sqrt(float(p15 @ p15) * float(bc @ bc)))
    # Benchmark ranks (3,2,1,4) -> g_b=(B, -B, -A, A), orthogonal to g_p=(-A, A, -B, B):
    # g_p . g_b = -AB - AB + AB + AB = 0 -> contribution = mean((4 * yc) * gp) = A + B/2.
    expected_bmc_unit = A + 0.5 * B
    cont_y = np.array([-0.02, 0.03, -0.01, 0.01], dtype=np.float64)
    expected_bmc_cont = float(((cont_y - float(np.mean(cont_y))) @ gp) / 4.0)

    df = pd.DataFrame(
        {
            "era": ["0001"] * 4,
            "prediction": PRED4,
            "benchmark": BENCH4,
            "target": LABEL4,
            "target_cont": cont_y,
            "f_zero": np.zeros(4),
            "f_ind": np.array([1.0, 0.0, 1.0, 0.0]),
        }
    )

    corr = float(metrics.per_era_corr(df, ["prediction"], "target").loc["0001", "prediction"])
    cwmm = float(metrics.per_era_cwmm(df, ["prediction"], "benchmark").loc["0001", "prediction"])
    bmc_unit = float(metrics.per_era_bmc(df, ["prediction"], "benchmark", "target").loc["0001", "prediction"])
    bmc_cont = float(metrics.per_era_bmc(df, ["prediction"], "benchmark", "target_cont").loc["0001", "prediction"])
    bmc_self = float(metrics.per_era_bmc(df, ["prediction"], "prediction", "target").loc["0001", "prediction"])
    mmc_self = float(metrics.per_era_mmc(df, ["prediction"], "prediction", "target").loc["0001", "prediction"])

    assert corr == pytest.approx(expected_corr, rel=1e-12, abs=1e-12)
    assert cwmm == pytest.approx(expected_cwmm, rel=1e-12, abs=1e-12)
    assert bmc_unit == pytest.approx(expected_bmc_unit, rel=1e-12, abs=1e-12)
    assert bmc_cont == pytest.approx(expected_bmc_cont, rel=1e-12, abs=1e-12)
    assert abs(bmc_self) < 1e-10
    assert abs(mmc_self) < 1e-10

    # Intercept-only FNC on n=4 with 1 zero feature (n=4 > p+1=2) preserves exact prediction ranks -> equals CORR.
    fnc_zero = float(metrics.per_era_fnc_targets(df, ["prediction"], ["f_zero"], ["target"])["target"].iloc[0, 0])
    assert fnc_zero == pytest.approx(expected_corr, rel=1e-12, abs=1e-12)

    # Non-trivial indicator FNC on n=6 where residual ranks are strictly separated (min gap > 0.08) and differ from raw:
    # pred6 = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1] vs ind6 = [1, 1, 1, 0, 0, 0] -> group-demeaned residuals have
    # exact rank order (6, 3, 2, 5, 4, 1), distinct from raw (6, 5, 4, 3, 2, 1).
    a6 = NormalDist().inv_cdf(11.0 / 12.0)
    b6 = NormalDist().inv_cdf(9.0 / 12.0)
    c6 = NormalDist().inv_cdf(7.0 / 12.0)
    resid_g = np.array([a6, -c6, -b6, b6, c6, -a6], dtype=np.float64)  # ranks (6, 3, 2, 5, 4, 1)
    resid_p15 = np.array([_signed_p15(v) for v in resid_g], dtype=np.float64)
    y6 = np.array([0.0, 0.25, 1.0, 0.75, 0.5, 0.25], dtype=np.float64)
    y6c = y6 - float(np.mean(y6))
    y6_p15 = np.array([_signed_p15(v) for v in y6c], dtype=np.float64)
    y6_p15_c = y6_p15 - float(np.mean(y6_p15))
    expected_fnc_ind = float(
        (resid_p15 @ y6_p15_c) / math.sqrt(float(resid_p15 @ resid_p15) * float(y6_p15_c @ y6_p15_c))
    )
    df6 = pd.DataFrame(
        {
            "era": ["0001"] * 6,
            "prediction": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
            "f_ind": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "target": y6,
        }
    )
    fnc_ind = float(metrics.per_era_fnc_targets(df6, ["prediction"], ["f_ind"], ["target"])["target"].iloc[0, 0])
    assert fnc_ind == pytest.approx(expected_fnc_ind, rel=1e-12, abs=1e-12)
    fast_fnc_ind = float(
        _fastops.feature_neutral_corr_matrix(df6["prediction"].to_numpy(), df6[["f_ind"]].to_numpy(), y6)[0]
    )
    assert fast_fnc_ind == pytest.approx(expected_fnc_ind, rel=1e-12, abs=1e-12)


def test_closed_form_tied_predictions_and_summary_statistics() -> None:
    """Tied predictions use average ranks; summaries use ddof=0 std and first-peak drawdown over sorted eras."""
    # Tied pred [0.2, 0.2, 0.1, 0.3] -> ranks (2.5, 2.5, 1, 4) -> g = (0, 0, -A, A) -> p15 = (0, 0, -A^1.5, A^1.5)
    df = pd.DataFrame({"era": ["0001"] * 4, "prediction": [0.2, 0.2, 0.1, 0.3], "target": LABEL4})
    yc = np.array([-0.5, 0.5, -0.25, 0.25], dtype=np.float64)
    y15 = np.array([_signed_p15(v) for v in yc], dtype=np.float64)
    expected_tied_corr = float((-y15[2] + y15[3]) / math.sqrt(2.0 * float(y15 @ y15)))
    got_tied = float(metrics.per_era_corr(df, ["prediction"], "target").loc["0001", "prediction"])
    assert got_tied == pytest.approx(expected_tied_corr, rel=1e-12, abs=1e-12)

    # Unsorted eras: numerical order "0001" (0.1), "0002" (-0.2), "0010" (0.3) -> cumsum [0.1, -0.1, 0.2], dd = 0.2.
    per_era = pd.DataFrame({"prediction": [0.3, 0.1, -0.2]}, index=pd.Index(["0010", "0001", "0002"], name="era"))
    summary = metrics.summarize_scores(per_era).loc["prediction"]
    expected_mean = 0.2 / 3.0
    expected_std = math.sqrt(
        ((0.1 - expected_mean) ** 2 + (-0.2 - expected_mean) ** 2 + (0.3 - expected_mean) ** 2) / 3
    )
    assert summary["mean"] == pytest.approx(expected_mean, rel=1e-12, abs=1e-12)
    assert summary["std"] == pytest.approx(expected_std, rel=1e-12, abs=1e-12)
    assert summary["sharpe"] == pytest.approx(expected_mean / expected_std, rel=1e-12, abs=1e-12)
    assert summary["max_drawdown"] == pytest.approx(0.2, rel=1e-12, abs=1e-12)

    # Constant / single-era / empty / all-negative summary boundaries.
    const_summary = metrics.score_summary(pd.Series([0.05, 0.05, 0.05]))
    assert const_summary["mean"] == pytest.approx(0.05, abs=1e-12)
    assert const_summary["std"] == 0.0
    assert math.isnan(const_summary["sharpe"])
    assert const_summary["max_drawdown"] == 0.0

    neg_summary = metrics.score_summary(pd.Series([-0.1, -0.2, -0.3]))
    # First peak is -0.1 (no initial 0 level), trough is -0.6 -> drawdown = 0.5.
    assert neg_summary["max_drawdown"] == pytest.approx(0.5, abs=1e-12)

    empty_summary = metrics.score_summary(pd.Series([np.nan, np.nan], dtype=float))
    assert all(math.isnan(v) for v in empty_summary.values())


def test_rcond_straddle_matches_truncated_svd_in_fastops_and_fnc() -> None:
    """Direction below 1e-6*s_max is discarded; direction above 1e-6*s_max is projected out."""
    ind = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    g = np.array([-A, A, -B, B], dtype=np.float64).reshape(-1, 1)
    for scale, expected_kept in ((1e-7, False), (1.6e-6, False), (2.4e-6, True), (1e-5, True)):
        feat = (scale * ind).reshape(-1, 1)
        got = _fastops.neutralize_matrix(g, feat)
        ref = svd_neutralize(g, feat)
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-8)
        if expected_kept:
            np.testing.assert_allclose(
                got[:, 0], 0.5 * (A - B) * np.array([-1.0, 1.0, 1.0, -1.0]), rtol=1e-6, atol=1e-8
            )
        else:
            np.testing.assert_allclose(got[:, 0], g[:, 0], rtol=1e-6, atol=1e-8)


# --------------------------------------------------------------------------- #
# Differential parity vs independent oracle and numerai_tools
# --------------------------------------------------------------------------- #


def _synthetic_canonical_frame(seed: int = 17) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    feature_cols = [f"feature_{i}" for i in range(6)]
    frames: list[pd.DataFrame] = []
    for era_idx, era in enumerate(("0001", "0002", "0003", "0004")):
        n = 80 + era_idx * 15
        f_raw = rng.normal(size=(n, 4))
        # Collinear column + constant column to test rank deficiency.
        f_mat = np.column_stack([f_raw, f_raw[:, 0] * 1.5 - 0.5 * f_raw[:, 1], np.full(n, 2.0)])
        signal = rng.normal(size=n)
        pred_a = 0.4 * signal + 0.3 * f_raw[:, 0] + rng.normal(size=n)
        pred_b = np.round(0.3 * signal + rng.normal(size=n), 1)  # ties
        bench = 0.5 * signal + rng.normal(size=n)
        meta = 0.45 * signal + 0.25 * bench + rng.normal(size=n)
        t_raw = 0.35 * signal + rng.normal(size=n)
        ranks = pd.Series(t_raw).rank(method="first").to_numpy()
        target_bucket = np.floor((ranks - 1) * 5 / n) / 4.0
        target_cont = t_raw * 0.04
        if era_idx == 1:
            pred_b[:5] = np.nan
            target_cont[-7:] = np.nan
        era_df = pd.DataFrame(
            {
                "id": [f"{era}_{i:04d}" for i in range(n)],
                "era": [era] * n,
                "pred_a": pred_a,
                "pred_b": pred_b,
                "benchmark": bench,
                "meta_model": meta,
                "target": target_bucket,
                "target_cont": target_cont,
            }
        )
        for col_idx, col_name in enumerate(feature_cols):
            era_df[col_name] = f_mat[:, col_idx]
        frames.append(era_df)
    combined = pd.concat(frames, ignore_index=True)
    return combined, feature_cols


def test_canonical_per_era_metrics_match_independent_oracle_and_numerai_tools() -> None:
    df, feature_cols = _synthetic_canonical_frame(seed=17)
    preds = ["pred_a", "pred_b"]

    corr_bucket = metrics.per_era_corr(df, preds, "target")
    corr_cont = metrics.per_era_corr(df, preds, "target_cont")
    cwmm = metrics.per_era_cwmm(df, preds, "meta_model")
    ref_corr = metrics.per_era_reference_corr(df, preds, "benchmark")
    bmc_bucket = metrics.per_era_bmc(df, preds, "benchmark", "target")
    bmc_cont = metrics.per_era_bmc(df, preds, "benchmark", "target_cont")
    mmc_bucket = metrics.per_era_mmc(df, preds, "meta_model", "target")
    fnc_map = metrics.per_era_fnc_targets(df, preds, feature_cols, ["target", "target_cont"])
    exp_rms, exp_max = metrics.per_era_feature_exposure(df, preds, feature_cols)
    max_fc = metrics.per_era_max_feature_correlation(df, preds, feature_cols)

    for era, group in df.groupby("era", sort=True):
        for col in preds:
            # Bucket target CORR / BMC / MMC
            sub_b = group[[col, "target", "benchmark", "meta_model", *feature_cols]].dropna()
            p = sub_b[col].to_numpy(dtype=np.float64)
            y = sub_b["target"].to_numpy(dtype=np.float64)
            b = sub_b["benchmark"].to_numpy(dtype=np.float64)
            m = sub_b["meta_model"].to_numpy(dtype=np.float64)
            f = sub_b[feature_cols].to_numpy(dtype=np.float64)

            assert corr_bucket.loc[era, col] == pytest.approx(oracle_numerai_corr(p, y), abs=1e-6, rel=1e-6)
            assert cwmm.loc[era, col] == pytest.approx(oracle_cwmm(p, m), abs=1e-6, rel=1e-6)
            assert ref_corr.loc[era, col] == pytest.approx(oracle_numerai_corr(p, b), abs=1e-6, rel=1e-6)
            assert bmc_bucket.loc[era, col] == pytest.approx(oracle_contribution(p, b, y), abs=1e-6, rel=1e-6)
            assert mmc_bucket.loc[era, col] == pytest.approx(oracle_contribution(p, m, y), abs=1e-6, rel=1e-6)
            assert fnc_map["target"].loc[era, col] == pytest.approx(oracle_fnc(p, f, y), abs=1e-6, rel=1e-6)

            o_rms, o_max = oracle_feature_exposure(p, f)
            assert exp_rms.loc[era, col] == pytest.approx(o_rms, abs=1e-6, rel=1e-6)
            assert exp_max.loc[era, col] == pytest.approx(o_max, abs=1e-6, rel=1e-6)
            assert max_fc.loc[era, col] == pytest.approx(oracle_max_feature_corr(p, f), abs=1e-6, rel=1e-6)

            # Continuous target (different NaN mask on era 0002 -> verifies FNC cache is NOT leaked across targets!)
            sub_c = group[[col, "target_cont", "benchmark", *feature_cols]].dropna()
            pc = sub_c[col].to_numpy(dtype=np.float64)
            yc = sub_c["target_cont"].to_numpy(dtype=np.float64)
            bc = sub_c["benchmark"].to_numpy(dtype=np.float64)
            fc = sub_c[feature_cols].to_numpy(dtype=np.float64)

            assert corr_cont.loc[era, col] == pytest.approx(oracle_numerai_corr(pc, yc), abs=1e-6, rel=1e-6)
            assert bmc_cont.loc[era, col] == pytest.approx(oracle_contribution(pc, bc, yc), abs=1e-6, rel=1e-6)
            assert fnc_map["target_cont"].loc[era, col] == pytest.approx(oracle_fnc(pc, fc, yc), abs=1e-6, rel=1e-6)

            # Cross-check clean slice directly against official numerai_tools
            indexed = sub_b.reset_index(drop=True)
            assert corr_bucket.loc[era, col] == pytest.approx(
                float(official.numerai_corr(indexed[[col]], indexed["target"]).iloc[0]), abs=1e-6, rel=1e-6
            )
            assert mmc_bucket.loc[era, col] == pytest.approx(
                float(
                    official.correlation_contribution(indexed[[col]], indexed["meta_model"], indexed["target"]).iloc[0]
                ),
                abs=1e-6,
                rel=1e-6,
            )

    # Summary statistics vs oracle
    summ = metrics.summarize_scores(corr_bucket)
    for col in preds:
        expected_s = oracle_summary(corr_bucket[col].tolist())
        for stat, val in expected_s.items():
            assert summ.loc[col, stat] == pytest.approx(val, abs=1e-9, rel=1e-9)


def test_fastops_matches_oracle_on_non_contiguous_strided_and_fortran_arrays() -> None:
    """Sliced, reversed, and Fortran-ordered views must produce identical scores to contiguous arrays."""
    rng = np.random.default_rng(29)
    n = 120
    full_preds = np.asfortranarray(rng.normal(size=(n, 4)))
    full_feats = np.asfortranarray(rng.normal(size=(n, 8)))
    full_target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)
    full_meta = rng.normal(size=n)

    preds_view = full_preds[::2, ::2]
    feats_view = full_feats[::2, ::2]
    target_view = full_target[::2]
    meta_view = full_meta[::2]
    assert not preds_view.flags["C_CONTIGUOUS"]
    assert not preds_view.flags["F_CONTIGUOUS"]

    c_view = _fastops.numerai_corr_matrix_vs_target(preds_view, target_view)
    c_contig = _fastops.numerai_corr_matrix_vs_target(
        np.ascontiguousarray(preds_view), np.ascontiguousarray(target_view)
    )
    np.testing.assert_allclose(c_view, c_contig, rtol=1e-12, atol=1e-12)

    m_view = _fastops.correlation_contribution_matrix(preds_view, meta_view, target_view)
    m_contig = _fastops.correlation_contribution_matrix(
        np.ascontiguousarray(preds_view), np.ascontiguousarray(meta_view), np.ascontiguousarray(target_view)
    )
    np.testing.assert_allclose(m_view, m_contig, rtol=1e-12, atol=1e-12)

    f_view = _fastops.feature_neutral_corr_matrix(preds_view, feats_view, target_view)
    f_contig = _fastops.feature_neutral_corr_matrix(
        np.ascontiguousarray(preds_view), np.ascontiguousarray(feats_view), np.ascontiguousarray(target_view)
    )
    np.testing.assert_allclose(f_view, f_contig, rtol=1e-12, atol=1e-12)

    rms_v, max_v = _fastops.feature_exposure_matrices(preds_view, feats_view)
    rms_c, max_c = _fastops.feature_exposure_matrices(
        np.ascontiguousarray(preds_view), np.ascontiguousarray(feats_view)
    )
    np.testing.assert_allclose(rms_v, rms_c, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(max_v, max_c, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# Metamorphic and causal invariants
# --------------------------------------------------------------------------- #


def test_metamorphic_monotone_negation_permutation_and_era_isolation() -> None:
    df, feature_cols = _synthetic_canonical_frame(seed=37)
    base_corr = metrics.per_era_corr(df, ["pred_a"], "target")
    base_bmc = metrics.per_era_bmc(df, ["pred_a"], "benchmark", "target")
    base_cwmm = metrics.per_era_cwmm(df, ["pred_a"], "meta_model")
    base_fnc = metrics.per_era_fnc_targets(df, ["pred_a"], feature_cols, ["target"])["target"]
    base_rms, base_max = metrics.per_era_feature_exposure(df, ["pred_a"], feature_cols)

    # 1. Strictly increasing transform leaves all rank-based metrics invariant.
    mono = df.copy()
    mono["pred_a"] = np.exp(mono["pred_a"] / 4.0) * 100.0 - 42.0
    np.testing.assert_allclose(metrics.per_era_corr(mono, ["pred_a"], "target"), base_corr, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        metrics.per_era_bmc(mono, ["pred_a"], "benchmark", "target"), base_bmc, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(metrics.per_era_cwmm(mono, ["pred_a"], "meta_model"), base_cwmm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        metrics.per_era_fnc_targets(mono, ["pred_a"], feature_cols, ["target"])["target"],
        base_fnc,
        rtol=1e-12,
        atol=1e-12,
    )
    mono_rms, mono_max = metrics.per_era_feature_exposure(mono, ["pred_a"], feature_cols)
    np.testing.assert_allclose(mono_rms, base_rms, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mono_max, base_max, rtol=1e-12, atol=1e-12)

    # 2. Negating predictions negates CORR, BMC, CWMM, FNC (within 1e-12).
    neg = df.copy()
    neg["pred_a"] = -neg["pred_a"]
    np.testing.assert_allclose(metrics.per_era_corr(neg, ["pred_a"], "target"), -base_corr, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        metrics.per_era_bmc(neg, ["pred_a"], "benchmark", "target"), -base_bmc, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(metrics.per_era_cwmm(neg, ["pred_a"], "meta_model"), -base_cwmm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        metrics.per_era_fnc_targets(neg, ["pred_a"], feature_cols, ["target"])["target"],
        -base_fnc,
        rtol=1e-12,
        atol=1e-12,
    )

    # 3. Shuffling rows (with unique RangeIndex restored) preserves exact per-era metrics.
    rng = np.random.default_rng(99)
    shuf = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    np.testing.assert_allclose(metrics.per_era_corr(shuf, ["pred_a"], "target"), base_corr, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        metrics.per_era_bmc(shuf, ["pred_a"], "benchmark", "target"), base_bmc, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        metrics.per_era_fnc_targets(shuf, ["pred_a"], feature_cols, ["target"])["target"],
        base_fnc,
        rtol=1e-6,
        atol=1e-8,
    )

    # 4. Zero lookahead / era isolation: perturbing era 0003 changes ONLY era 0003.
    pert = df.copy()
    mask = pert["era"] == "0003"
    pert.loc[mask, "pred_a"] = -pert.loc[mask, "pred_a"]
    pert_corr = metrics.per_era_corr(pert, ["pred_a"], "target")
    pert_bmc = metrics.per_era_bmc(pert, ["pred_a"], "benchmark", "target")
    pert_fnc = metrics.per_era_fnc_targets(pert, ["pred_a"], feature_cols, ["target"])["target"]
    for era in ("0001", "0002", "0004"):
        assert pert_corr.loc[era, "pred_a"] == base_corr.loc[era, "pred_a"]
        assert pert_bmc.loc[era, "pred_a"] == base_bmc.loc[era, "pred_a"]
        assert pert_fnc.loc[era, "pred_a"] == base_fnc.loc[era, "pred_a"]
    assert pert_corr.loc["0003", "pred_a"] == pytest.approx(-base_corr.loc["0003", "pred_a"], rel=1e-12, abs=1e-12)


def test_per_era_fnc_targets_handles_degenerate_eras_and_target_specific_nans() -> None:
    """n <= p + 1 and constant-prediction eras emit NaN; distinct target NaN masks never share neutralization."""
    rng = np.random.default_rng(55)
    n = 30
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    pred = rng.normal(size=n)
    t1 = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)
    t2 = t1.copy()
    t2[:8] = np.nan  # strictly smaller eligible set for t2

    era_ok = pd.DataFrame({"era": ["0001"] * n, "prediction": pred, "f1": f1, "f2": f2, "t1": t1, "t2": t2})
    era_const = era_ok.assign(era="0002", prediction=0.5)
    era_small = era_ok.iloc[:3].assign(era="0003")  # n=3 == p+1 -> ineligible
    frame = pd.concat([era_ok, era_const, era_small], ignore_index=True)

    result = metrics.per_era_fnc_targets(frame, ["prediction"], ["f1", "f2"], ["t1", "t2"])
    assert result["t1"].loc["0001", "prediction"] == pytest.approx(
        oracle_fnc(pred, np.column_stack([f1, f2]), t1), abs=1e-6, rel=1e-6
    )
    assert result["t2"].loc["0001", "prediction"] == pytest.approx(
        oracle_fnc(pred[8:], np.column_stack([f1[8:], f2[8:]]), t2[8:]), abs=1e-6, rel=1e-6
    )
    assert result["t1"].loc["0001", "prediction"] != pytest.approx(result["t2"].loc["0001", "prediction"], abs=1e-3)
    assert math.isnan(float(result["t1"].loc["0002", "prediction"]))
    assert math.isnan(float(result["t1"].loc["0003", "prediction"]))


def test_per_era_fnc_targets_does_not_share_cache_for_same_count_disjoint_nan_masks() -> None:
    """Identical eligible counts with disjoint NaN masks on the same era must never share neutralization."""
    rng = np.random.default_rng(56)
    n = 30
    f1 = rng.normal(size=n)
    f2 = rng.normal(size=n)
    pred = rng.normal(size=n)
    t_base = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)
    t_first = t_base.copy()
    t_first[:8] = np.nan  # 22 eligible rows: indices 8..29
    t_last = t_base.copy()
    t_last[-8:] = np.nan  # 22 eligible rows: indices 0..21 (same count, distinct mask)
    assert int(np.isfinite(t_first).sum()) == int(np.isfinite(t_last).sum()) == n - 8

    frame = pd.DataFrame(
        {"era": ["0001"] * n, "prediction": pred, "f1": f1, "f2": f2, "t_first": t_first, "t_last": t_last}
    )
    result = metrics.per_era_fnc_targets(frame, ["prediction"], ["f1", "f2"], ["t_first", "t_last"])

    exp_first = oracle_fnc(pred[8:], np.column_stack([f1[8:], f2[8:]]), t_first[8:])
    exp_last = oracle_fnc(pred[:-8], np.column_stack([f1[:-8], f2[:-8]]), t_last[:-8])
    got_first = float(result["t_first"].loc["0001", "prediction"])
    got_last = float(result["t_last"].loc["0001", "prediction"])
    assert got_first == pytest.approx(exp_first, abs=1e-6, rel=1e-6)
    assert got_last == pytest.approx(exp_last, abs=1e-6, rel=1e-6)

    # Distinctness guard: positional reuse of t_first's neutralization against t_last's rows yields a different score.
    resid_first = svd_neutralize(rank_gauss(pred[8:]), np.column_stack([f1[8:], f2[8:]]))
    bogus_shared = oracle_numerai_corr(resid_first / float(np.std(resid_first, ddof=0)), t_last[:-8])
    assert abs(exp_last - bogus_shared) > 1e-2
    assert abs(got_last - bogus_shared) > 1e-2


def test_oracle_fnc_returns_nan_for_exact_span_prediction() -> None:
    """Exact-span Gaussianized predictions have zero true residual and must return NaN, never rounding noise."""
    pred_bin = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    feat_bin = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    assert math.isnan(oracle_fnc(pred_bin, feat_bin, LABEL4))

    # True ill-conditioned exact span (power-of-two scale, cond ~ 9e4, exact in float64) yields NaN,
    # whereas an independent prediction on the same design yields a finite score.
    rng = np.random.default_rng(61)
    n = 30
    f_base = rng.normal(size=(n, 4))
    pred_exact = rng.normal(size=n)
    gp_exact = rank_gauss(pred_exact)
    f_ill = np.column_stack([gp_exact * (2.0**-16), f_base])
    target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)
    assert math.isnan(oracle_fnc(pred_exact, f_ill, target))
    assert math.isfinite(oracle_fnc(rng.normal(size=n), f_ill, target))

    # Genuine small well-conditioned residual (7.19e-13 > ~1.72e-13 bound) must NOT be discarded.
    p_small = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    f_small = 0.25 + 0.5 * p_small + (2.0**-43) * np.array([-1.0, -2.0, 1.0, 2.0], dtype=np.float64)
    y_small = np.array([0.75, 1.0, 0.25, 0.0], dtype=np.float64)
    assert oracle_fnc(p_small, f_small, y_small) == pytest.approx(0.9810332348, abs=1e-6, rel=1e-6)

    # Exact orthogonal tied residual must preserve mathematical ties (-> 0.0) under row reversal.
    p_tie = np.array([0.0, 1.0] * 5, dtype=np.float64)
    f_tie = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    y_tie = np.array([0.0, 1.0, 0.25, 0.75, 0.5] * 2, dtype=np.float64)
    assert abs(oracle_fnc(p_tie, f_tie, y_tie)) < 1e-12
    assert abs(oracle_fnc(p_tie[::-1], f_tie[::-1], y_tie[::-1])) < 1e-12


def test_summary_metrics_normalization_and_alias_expansion() -> None:
    payload = {
        "corr": {"mean": 0.031, "sharpe": 1.4, "max_drawdown": 0.08},
        "bmc_ender20": {"mean": 0.011},
        "bmc_ender20_last_200_eras": {"mean": 0.015},
        "mmc_ender20": {"mean": 0.009},
        "cwmm": {"mean": 0.42},
        "fnc": {"mean": 0.021},
        "neutral_churn": {
            "mean": 0.09,
            "max": 0.14,
            "share_above_threshold": 0.25,
            "payout_retained": 1.0,
            "n_dates": 40,
        },
        "ncorr_mean": True,  # booleans must never be coerced into numeric metrics
        "nmmc_mean": float("inf"),  # non-finite values must be dropped
    }
    prov = {"joins": {"predictions_rows": 500, "meta_overlap_rows": 375}}
    norm = summary_metrics.normalize_shared_run_metrics(payload, score_provenance=prov)
    assert norm["corr_mean"] == pytest.approx(0.031)
    assert norm["corr_sharpe"] == pytest.approx(1.4)
    assert norm["max_drawdown"] == pytest.approx(0.08)
    assert norm["bmc_mean"] == pytest.approx(0.011)
    assert norm["bmc_last_200_eras_mean"] == pytest.approx(0.015)
    assert norm["mmc_mean"] == pytest.approx(0.009)
    assert norm["neutral_churn_payout_retained"] == pytest.approx(1.0)
    assert norm["mmc_coverage_ratio_rows"] == pytest.approx(0.75)
    assert "ncorr_mean" not in norm
    assert "nmmc_mean" not in norm
    expanded = summary_metrics.expand_shared_metric_query_names(["bmc_mean", "corr_mean", "bmc_mean"])
    assert expanded == ["bmc_mean", "bmc_ender20.mean", "bmc.mean", "corr_mean", "corr.mean", "corr20v2_mean"]


# --------------------------------------------------------------------------- #
# Confirmed Stage 1 defects — fixed in Stage 2 (strict regression pins)
# --------------------------------------------------------------------------- #


def test_xfail_fastops_feature_neutral_corr_constant_prediction_is_nan() -> None:
    rng = np.random.default_rng(0)
    n = 40
    features = rng.normal(size=(n, 3))
    target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)
    const_pred = np.full((n, 1), 0.5, dtype=np.float64)
    got = _fastops.feature_neutral_corr_matrix(const_pred, features, target)
    assert math.isnan(float(got[0])), f"expected NaN for constant prediction, got {got[0]!r}"


def test_xfail_fastops_rank_kernels_reject_or_propagate_nan_inputs() -> None:
    rng = np.random.default_rng(1)
    n = 40
    target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)
    all_nan = np.full((n, 1), np.nan, dtype=np.float64)
    got = _fastops.numerai_corr_matrix_vs_target(all_nan, target)
    assert math.isnan(float(got[0])), f"expected NaN for all-NaN predictions, got {got[0]!r}"


def test_xfail_per_era_max_feature_correlation_unsorted_index_invariant() -> None:
    df, feature_cols = _synthetic_canonical_frame(seed=7)
    sorted_scores = metrics.per_era_max_feature_correlation(df, ["pred_a"], feature_cols)
    unsorted_scores = metrics.per_era_max_feature_correlation(df.iloc[::-1], ["pred_a"], feature_cols)
    np.testing.assert_allclose(unsorted_scores, sorted_scores, rtol=1e-12, atol=1e-12)


def test_xfail_per_era_fnc_unsorted_index_invariant() -> None:
    df, feature_cols = _synthetic_canonical_frame(seed=7)
    sorted_scores = metrics.per_era_fnc(df, ["pred_a"], feature_cols, "target")
    unsorted_scores = metrics.per_era_fnc(df.iloc[::-1], ["pred_a"], feature_cols, "target")
    np.testing.assert_allclose(unsorted_scores, sorted_scores, rtol=1e-6, atol=1e-8)


def test_xfail_per_era_fnc_constant_prediction_returns_nan() -> None:
    df, feature_cols = _synthetic_canonical_frame(seed=7)
    df.loc[df["era"] == "0002", "pred_a"] = 0.5
    scores = metrics.per_era_fnc(df, ["pred_a"], feature_cols, "target")
    assert math.isnan(float(scores.loc["0002", "pred_a"]))
    assert math.isfinite(float(scores.loc["0001", "pred_a"]))


def test_xfail_per_era_fnc_targets_duplicate_index_invariant() -> None:
    df, feature_cols = _synthetic_canonical_frame(seed=7)
    base = metrics.per_era_fnc_targets(df, ["pred_a"], feature_cols, ["target"])["target"]
    dup = df.copy()
    dup.index = [i // 2 for i in range(len(dup))]
    got = metrics.per_era_fnc_targets(dup, ["pred_a"], feature_cols, ["target"])["target"]
    np.testing.assert_allclose(got, base, rtol=1e-6, atol=1e-8)


def test_xfail_metrics_fnc_exact_span_prediction_returns_nan() -> None:
    df = pd.DataFrame(
        {
            "era": ["0001"] * 4,
            "prediction": [0.0, 1.0, 0.0, 1.0],
            "f0": [0.0, 1.0, 0.0, 1.0],
            "target": LABEL4,
        }
    )
    got_targets = float(metrics.per_era_fnc_targets(df, ["prediction"], ["f0"], ["target"])["target"].iloc[0, 0])
    got_single = float(metrics.per_era_fnc(df, ["prediction"], ["f0"], "target").iloc[0, 0])
    assert math.isnan(got_targets) and math.isnan(got_single), (
        f"expected NaN for exact-span FNC, got per_era_fnc_targets={got_targets!r}, per_era_fnc={got_single!r}"
    )


def test_xfail_fastops_fnc_exact_span_prediction_returns_nan() -> None:
    pred = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    feat = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    got = float(_fastops.feature_neutral_corr_matrix(pred, feat, LABEL4)[0])
    assert math.isnan(got), f"expected NaN for exact-span FNC, got {got!r}"


def test_fnc_condition_scaled_bound_preserves_genuine_small_residual_and_rejects_ill_conditioned_exact_span() -> None:
    """C5 boundary: genuine 7.19e-13 well-conditioned residual stays 0.9810332348; exact-span returns NaN."""
    p_small = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    f_small = 0.25 + 0.5 * p_small + (2.0**-43) * np.array([-1.0, -2.0, 1.0, 2.0], dtype=np.float64)
    y_small = np.array([0.75, 1.0, 0.25, 0.0], dtype=np.float64)
    df_small = pd.DataFrame({"era": ["0001"] * 4, "prediction": p_small, "f0": f_small, "target": y_small})

    got_targets = float(metrics.per_era_fnc_targets(df_small, ["prediction"], ["f0"], ["target"])["target"].iloc[0, 0])
    got_single = float(metrics.per_era_fnc(df_small, ["prediction"], ["f0"], "target").iloc[0, 0])
    got_fast = float(_fastops.feature_neutral_corr_matrix(p_small, f_small, y_small)[0])
    assert got_targets == pytest.approx(0.9810332348, abs=1e-6, rel=1e-6)
    assert got_single == pytest.approx(0.9810332348, abs=1e-6, rel=1e-6)
    assert got_fast == pytest.approx(0.9810332348, abs=1e-6, rel=1e-6)

    # True ill-conditioned exact span (power-of-two scale, cond ~ 9e4, exact in float64) returns NaN;
    # independent prediction on same design stays finite.
    rng = np.random.default_rng(61)
    n = 30
    f_base = rng.normal(size=(n, 4))
    pred_exact = rng.normal(size=n)
    pred_indep = rng.normal(size=n)
    gp_exact = rank_gauss(pred_exact)
    f_ill = np.column_stack([gp_exact * (2.0**-16), f_base])
    target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n)
    f_cols = [f"f{i}" for i in range(f_ill.shape[1])]
    df_ill = pd.DataFrame(
        {
            "era": ["0001"] * n,
            "exact": pred_exact,
            "indep": pred_indep,
            "target": target,
            **{col: f_ill[:, idx] for idx, col in enumerate(f_cols)},
        }
    )

    fnc_ill = metrics.per_era_fnc_targets(df_ill, ["exact", "indep"], f_cols, ["target"])["target"]
    assert math.isnan(float(fnc_ill.loc["0001", "exact"]))
    assert float(fnc_ill.loc["0001", "indep"]) == pytest.approx(oracle_fnc(pred_indep, f_ill, target), abs=1e-6)

    fast_ill = _fastops.feature_neutral_corr_matrix(np.column_stack([pred_exact, pred_indep]), f_ill, target)
    assert math.isnan(float(fast_ill[0]))
    assert float(fast_ill[1]) == pytest.approx(oracle_fnc(pred_indep, f_ill, target), abs=1e-6)

    # Non-finite (partial NaN / Inf) inputs in _fastops never synthesize finite ranks or poison valid columns.
    partial_nan = pred_indep.copy()
    partial_nan[0] = np.nan
    with_inf = pred_indep.copy()
    with_inf[1] = np.inf
    mat = np.column_stack([pred_indep, partial_nan, with_inf])
    corr_res = _fastops.numerai_corr_matrix_vs_target(mat, target)
    assert math.isfinite(float(corr_res[0]))
    assert math.isnan(float(corr_res[1])) and math.isnan(float(corr_res[2]))
    fnc_res = _fastops.feature_neutral_corr_matrix(mat, f_ill, target)
    assert math.isfinite(float(fnc_res[0]))
    assert math.isnan(float(fnc_res[1])) and math.isnan(float(fnc_res[2]))

    # Reordered identical rows with exact tied residuals preserve 0.0 (including duplicate index labels).
    for idx_labels in (None, [0, 0, 1, 1]):
        df_tie = pd.DataFrame(
            {"era": ["1"] * 4, "p": [1.0, 1.0, 0.0, 0.0], "f": [1.0, 0.0, 1.0, 0.0], "y": [1.0, 0.0, 1.0, 0.0]},
            index=idx_labels,
        )
        for variant in (df_tie, df_tie.iloc[::-1]):
            val = float(metrics.per_era_fnc_targets(variant, ["p"], ["f"], ["y"])["y"].iloc[0, 0])
            assert abs(val) < 1e-12

    # Proven spectral tie at rcond cut must return NaN (never score arbitrary LAPACK eigenvectors).
    a_t = np.tile([-1.0, -1.0, 1.0, 1.0], 2)
    b_t = np.tile([-1.0, 1.0, -1.0, 1.0], 2)
    p_t = (a_t + 1.0) / 2.0
    x_t = (2.0**-19) * np.column_stack([1e6 * a_t * b_t, a_t, b_t])
    df_spec_tie = pd.DataFrame(
        {"era": ["0001"] * len(p_t), "p": p_t, "f0": x_t[:, 0], "f1": x_t[:, 1], "f2": x_t[:, 2], "y": p_t}
    )
    assert math.isnan(float(metrics.per_era_fnc_targets(df_spec_tie, ["p"], ["f0", "f1", "f2"], ["y"])["y"].iloc[0, 0]))
    assert math.isnan(float(_fastops.feature_neutral_corr_matrix(p_t, x_t, p_t)[0]))

    # Ill-conditioned orthogonal feature column must never discard a genuine 2**-24 residual.
    p_hi = np.tile([0.0, 1.0], 160)
    q_hi = np.tile([-1.0, -2.0, 1.0, 2.0, -3.0, -4.0, 3.0, 4.0], 40)
    z_hi = np.tile(np.repeat([1.0, -1.0], 4), 40)
    a_hi = (0.25 + 0.5 * p_hi + (2.0**-24) * q_hi).astype(np.float32).astype(np.float64)
    b_hi = ((2.0**-19) * z_hi).astype(np.float32).astype(np.float64)
    y_hi = 0.5 - np.round(q_hi / 2.0) / 4.0
    df_hi = pd.DataFrame({"era": ["0001"] * len(p_hi), "p": p_hi, "a": a_hi, "b": b_hi, "y": y_hi})
    expected_hi = oracle_fnc(p_hi, np.column_stack([a_hi, b_hi]), y_hi)
    assert expected_hi == pytest.approx(0.9310827861, abs=1e-6, rel=1e-6)
    assert float(metrics.per_era_fnc_targets(df_hi, ["p"], ["a", "b"], ["y"])["y"].iloc[0, 0]) == pytest.approx(
        expected_hi, abs=1e-6, rel=1e-6
    )
    assert float(_fastops.feature_neutral_corr_matrix(p_hi, np.column_stack([a_hi, b_hi]), y_hi)[0]) == pytest.approx(
        expected_hi, abs=1e-6, rel=1e-6
    )


# --------------------------------------------------------------------------- #
# Regression invariants (Stage 3 Pass 1 audit findings #1, #4, #5, #6, #9, #10)
# --------------------------------------------------------------------------- #


def test_classic_fnc_small_residual_preserves_lstsq_sign() -> None:
    """Small residual near normal-equations cancellation must fall back to lstsq and keep sign."""
    from scipy.special import ndtri

    p = np.arange(4.0)
    y = p / 3.0
    g = ndtri((p + 0.5) / 4.0)
    x = g + np.array([0.0, 2e-10, 2e-10, 0.0])
    df = pd.DataFrame({"era": ["0001"] * 4, "prediction": p, "f0": x, "target": y})
    got = float(metrics.per_era_fnc_targets(df, ["prediction"], ["f0"], ["target"])["target"].iloc[0, 0])
    fast = float(_fastops.feature_neutral_corr_matrix(p, x[:, None], y)[0])
    assert got == pytest.approx(0.4996821571278648, abs=1e-6, rel=1e-6)
    assert fast == pytest.approx(got, abs=1e-12)


def test_classic_fnc_preserves_float32_target_centering() -> None:
    """FNC target centering must run in the target's native float32 dtype before ** 1.5."""
    p = np.arange(4.0)
    f0 = np.array([0.0, 1.0, 1.0, 0.0])
    target_f32 = np.array([0.5, 0.5, 0.50000006, 0.50000012], dtype=np.float32)
    df = pd.DataFrame({"era": ["0001"] * 4, "prediction": p, "f0": f0, "target": target_f32})
    expected = float(official.feature_neutral_corr(df[["prediction"]], df[["f0"]], df["target"]).iloc[0])
    got = float(metrics.per_era_fnc_targets(df, ["prediction"], ["f0"], ["target"])["target"].iloc[0, 0])
    assert got == pytest.approx(expected, abs=1e-6, rel=1e-6)
    aligned = metrics._per_era_fnc_targets_aligned(
        df[["era", "prediction", "target"]],
        df[["f0"]],
        np.arange(4, dtype=np.intp),
        ["prediction"],
        ["f0"],
        ["target"],
        "era",
    )["target"].iloc[0, 0]
    assert float(aligned) == pytest.approx(expected, abs=1e-6, rel=1e-6)


def test_string_and_arrow_eras_preserve_numeric_chronological_order_and_drawdown() -> None:
    """StringDtype and Arrow string eras must sort numerically (2, 10, 11), preserving max drawdown."""
    import pyarrow as pa

    for dtype in ("string", pd.ArrowDtype(pa.string())):
        df = pd.DataFrame(
            {
                "era": pd.Series(["2", "2", "10", "10", "11", "11"], dtype=dtype),
                "prediction": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                "target": [0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
            }
        )
        per_era = metrics.per_era_corr(df, ["prediction"], "target")
        assert list(per_era.index) == ["2", "10", "11"]
        summary = metrics.summarize_scores(per_era)
        assert float(summary["max_drawdown"].iloc[0]) == pytest.approx(2.0, abs=1e-12)

        direct = pd.DataFrame(
            {"prediction": [1.0, -1.0, -1.0]},
            index=pd.Index(["2", "10", "11"], dtype=dtype, name="era"),
        )
        assert float(metrics.summarize_scores(direct)["max_drawdown"].iloc[0]) == pytest.approx(2.0, abs=1e-12)


def test_unused_categorical_eras_emit_no_phantom_rows_and_build_folds() -> None:
    """Unused categorical era levels must not emit phantom NaN eras or crash fold frame generation."""
    df = pd.DataFrame(
        {
            "era": pd.Categorical(["1"] * 4, categories=["1", "2"]),
            "prediction": [0.1, 0.2, 0.3, 0.4],
            "target": [0.1, 0.3, 0.2, 0.4],
            "f0": [0.0, 1.0, 1.0, 0.0],
            "cv_fold": [0, 0, 0, 0],
        }
    )
    per_era = metrics.per_era_corr(df, ["prediction"], "target")
    assert list(per_era.index) == ["1"]
    assert math.isfinite(float(per_era.iloc[0, 0]))

    fnc = metrics.per_era_fnc_targets(df, ["prediction"], ["f0"], ["target"])["target"]
    assert list(fnc.index) == ["1"]

    metric_frames = {"corr_native": metrics._single_series_frame(per_era, "prediction")}
    post_fold = metrics._build_post_fold_per_era_frame(
        predictions=df,
        benchmark_predictions=None,
        prediction_col="prediction",
        run_id="r",
        config_hash="h",
        seed=0,
        target_col="target",
        payout_target_col="target",
        benchmark_col="bm",
        era_col="era",
        metric_frames=metric_frames,
    )
    assert post_fold is not None
    assert list(post_fold["era"]) == ["1"]


def test_classic_joins_respect_index_precedence_and_strict_string_era_equality() -> None:
    """Attach helpers prefer an id-named index over a column and enforce exact string era equality."""
    from numereng.features.training.errors import TrainingDataError

    preds = pd.DataFrame({"id": ["a", "b"], "era": ["1", "1"], "prediction": [0.1, 0.2]})
    source = pd.DataFrame(
        {"id": ["b", "a"], "era": ["1", "1"], "target": [0.1, 0.9], "bm": [0.2, 0.8], "mm": [0.3, 0.7]},
        index=pd.Index(["a", "b"], name="id"),
    )
    attached_t = metrics.attach_scoring_targets(preds, source, target_cols=["target"], era_col="era", id_col="id")
    assert attached_t["target"].tolist() == [0.1, 0.9]
    attached_b = metrics.attach_benchmark_predictions(preds, source, "bm", era_col="era", id_col="id")
    assert attached_b["bm"].tolist() == [0.2, 0.8]
    attached_m, _ = metrics.attach_meta_model_predictions(preds, source, "mm", era_col="era", id_col="id")
    assert attached_m["mm"].tolist() == [0.3, 0.7]

    preds_obj = pd.DataFrame({"id": ["a", "b"], "era": pd.Series([1, "2"], dtype=object), "prediction": [0.1, 0.2]})
    targs_obj = pd.DataFrame({"id": ["a", "b"], "era": pd.Series([1.0, "2"], dtype=object), "target": [0.1, 0.9]})
    with pytest.raises(TrainingDataError, match="^training_scoring_target_eras_misaligned$"):
        metrics.attach_scoring_targets(preds_obj, targs_obj, target_cols=["target"], era_col="era", id_col="id")


def test_fnc_streams_one_projector_per_distinct_eligibility_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distinct per-target missingness masks must stream at most one live DesignProjector per era."""
    import weakref

    rng = np.random.default_rng(10)
    n, p, t = 500, 15, 20
    data: dict[str, object] = {"era": ["1"] * n, "prediction": rng.normal(size=n)}
    f_cols = [f"f{i}" for i in range(p)]
    t_cols = [f"t{j}" for j in range(t)]
    for col in f_cols:
        data[col] = rng.normal(size=n)
    for j, col in enumerate(t_cols):
        vals = rng.normal(size=n)
        vals[j] = np.nan
        data[col] = vals
    df = pd.DataFrame(data)

    live: weakref.WeakSet[_fastops.DesignProjector] = weakref.WeakSet()
    peak_live = 0
    orig_init = _fastops.DesignProjector.__init__

    def tracked_init(self: _fastops.DesignProjector, *args: object, **kwargs: object) -> None:
        nonlocal peak_live
        orig_init(self, *args, **kwargs)  # type: ignore[arg-type]
        live.add(self)
        peak_live = max(peak_live, len(live))

    monkeypatch.setattr(_fastops.DesignProjector, "__init__", tracked_init)

    res_plain = metrics.per_era_fnc_targets(df, ["prediction"], f_cols, t_cols)
    assert peak_live == 1

    peak_live = 0
    res_aligned = metrics._per_era_fnc_targets_aligned(
        df[["era", "prediction", *t_cols]],
        df[f_cols],
        np.arange(n, dtype=np.intp),
        ["prediction"],
        f_cols,
        t_cols,
        "era",
    )
    assert peak_live == 1
    for col in t_cols:
        pd.testing.assert_frame_equal(res_plain[col], res_aligned[col])


# --------------------------------------------------------------------------- #
# Regression invariants (Stage 3 Pass 1 re-check & Pass 2 fast paths)
# --------------------------------------------------------------------------- #


def test_design_projector_lstsq_fallback_isolates_columns_in_f_order() -> None:
    """Fallback lstsq must use F-order design and solve each column independently when k > 1."""
    rng = np.random.default_rng(42)
    n, p = 80, 12
    base = rng.standard_normal((n, 4))
    # Rank-deficient neutralizers force DesignProjector onto _project_and_certify_lstsq.
    neut = np.hstack([base, base * 2.0, base[:, :4] - 0.5 * base[:, ::-1]])
    assert neut.shape == (n, p)
    col0 = rng.standard_normal(n)
    col1 = rng.standard_normal(n) * 1e12
    col2 = rng.standard_normal(n) * 1e-9
    b_mat = np.column_stack([col0, col1, col2])

    projector = _fastops.DesignProjector(neut, rcond=1e-6)
    assert projector._r_mat is None
    resid, _, _, _, rank = projector.project_and_certify(b_mat, use_superspace=False)
    assert not projector.last_used_cholesky
    design = projector._get_design()
    assert design.flags.f_contiguous

    for idx in range(b_mat.shape[1]):
        col_b = np.ascontiguousarray(b_mat[:, idx : idx + 1])
        sol, _, col_rank, _ = np.linalg.lstsq(design, col_b, rcond=1e-6)
        expected = col_b - (design @ sol)
        assert rank == int(col_rank)
        np.testing.assert_allclose(resid[:, idx : idx + 1], expected, rtol=0.0, atol=1e-12)


def test_post_fold_categorical_cv_fold_matches_groupby_and_drops_unused_categories() -> None:
    """Categorical cv_fold with unused categories must match groupby dtype and emit only observed folds."""
    preds = pd.DataFrame(
        {
            "era": ["0001", "0001", "0001", "0001", "0002", "0002", "0002", "0002"],
            "prediction": [0.1, 0.2, 0.3, 0.4, 0.4, 0.1, 0.3, 0.2],
            "target": [0.0, 0.25, 0.75, 1.0, 1.0, 0.25, 0.75, 0.0],
            "cv_fold": pd.Categorical(["f0"] * 4 + ["f1"] * 4, categories=["f0", "f1", "unused_f2"]),
        }
    )
    corr = metrics.per_era_corr(preds, ["prediction"], "target", "era")
    metric_frames = {"corr_native": metrics._single_series_frame(corr, "prediction")}

    reused = metrics._build_post_fold_per_era_frame(
        predictions=preds,
        benchmark_predictions=None,
        prediction_col="prediction",
        run_id="r",
        config_hash="h",
        seed=1,
        target_col="target",
        payout_target_col="target",
        benchmark_col="",
        era_col="era",
        metric_frames=metric_frames,
    )
    direct = metrics._build_post_fold_per_era_frame(
        predictions=preds,
        benchmark_predictions=None,
        prediction_col="prediction",
        run_id="r",
        config_hash="h",
        seed=1,
        target_col="target",
        payout_target_col="target",
        benchmark_col="",
        era_col="era",
        metric_frames=None,
    )
    assert reused is not None and direct is not None
    pd.testing.assert_frame_equal(reused, direct)
    assert not isinstance(reused["cv_fold"].dtype, pd.CategoricalDtype)

    snap_from_reused = metrics._build_post_fold_snapshot_frame(reused)
    assert snap_from_reused["cv_fold"].tolist() == ["f0", "f1"]

    cat_per_era = reused.copy()
    cat_per_era["cv_fold"] = pd.Categorical(cat_per_era["cv_fold"], categories=["f0", "f1", "unused_f2"])
    snap_cat = metrics._build_post_fold_snapshot_frame(cat_per_era)
    assert snap_cat["cv_fold"].tolist() == ["f0", "f1"]


def test_pass2_classic_arrow_source_bundle_fused_joins_and_era_cache_edge_cases(tmp_path: Path) -> None:
    """Consolidated Arrow reader, fused unique-ID joins, and _ClassicEraCache preserve parity on edge cases."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from numereng.features.training.errors import TrainingDataError

    rng = np.random.default_rng(77)
    n_per_era = 40
    # Two source parquet files: part1 (era 0001 + extra era 0009, float32), part2 (era 0002 + extra rows, float64).
    fcols = [f"feature_{j}" for j in range(6)]
    p1_ids = [f"id_1_{k:03d}" for k in range(n_per_era)] + [f"extra_9_{k:03d}" for k in range(10)]
    p1_eras = ["0001"] * n_per_era + ["0009"] * 10
    p1_data: dict[str, object] = {
        "id": pa.array(p1_ids, pa.string()),
        "era": pa.array(p1_eras, pa.string()),
        "target_ender_20": pa.array(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=len(p1_ids)), pa.float32()),
    }
    for c in fcols:
        p1_data[c] = pa.array(rng.standard_normal(len(p1_ids)), pa.float32())
    part1 = tmp_path / "part1.parquet"
    pq.write_table(pa.table(p1_data), part1)

    p2_ids = [f"id_2_{k:03d}" for k in range(n_per_era)] + [f"extra_2_{k:03d}" for k in range(5)]
    p2_eras = ["0002"] * len(p2_ids)
    p2_data: dict[str, object] = {
        "id": pa.array(p2_ids, pa.string()),
        "era": pa.array(p2_eras, pa.string()),
        "target_ender_20": pa.array(rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=len(p2_ids)), pa.float64()),
    }
    for c in fcols:
        p2_data[c] = pa.array(rng.standard_normal(len(p2_ids)), pa.float64())
    part2 = tmp_path / "part2.parquet"
    pq.write_table(pa.table(p2_data), part2)

    pred_ids = p1_ids[:n_per_era] + p2_ids[:n_per_era]
    pred_eras = ["0001"] * n_per_era + ["0002"] * n_per_era
    perm = rng.permutation(len(pred_ids))
    preds = pd.DataFrame(
        {
            "id": [pred_ids[i] for i in perm],
            "era": [pred_eras[i] for i in perm],
            "prediction": rng.standard_normal(len(pred_ids)),
            "target": rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=len(pred_ids)).astype(np.float32),
        }
    )
    join_ctx = metrics._build_prediction_join_context(preds, id_col="id", era_col="era")
    bundle = metrics._try_load_arrow_source_bundle(
        (part1, part2),
        join_ctx=join_ctx,
        era_col="era",
        id_col="id",
        missing_targets=["target_ender_20", "target_optional_absent"],
        optional_targets={"target_optional_absent"},
        feature_cols=fcols,
        include_validation_only=False,
    )
    assert bundle is not None
    assert bundle.n_source_rows == len(preds)
    assert "target_ender_20" in bundle.available_columns
    assert "target_optional_absent" not in bundle.available_columns

    # Compare Arrow bundle targets + features against load_fold_data_lazy.
    from numereng.features.training.repo import load_fold_data_lazy

    ref_df = load_fold_data_lazy(
        (part1, part2),
        eras=["0001", "0002"],
        columns=["era", "id", "target_ender_20", *fcols],
        era_col="era",
        id_col="id",
        include_validation_only=False,
        row_ids=pd.Index(preds["id"]),
    )
    ref_attached = metrics.attach_scoring_targets(
        preds, ref_df, target_cols=["target_ender_20"], era_col="era", id_col="id"
    )
    np.testing.assert_allclose(
        bundle.target_arrays["target_ender_20"],
        ref_attached["target_ender_20"].to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-12,
    )

    # Fused unique-ID join must return None when source has both id-named index and id column, or era mismatch.
    dual_src = pd.DataFrame(
        {"id": preds["id"].iloc[::-1].to_numpy(), "era": preds["era"].to_numpy(), "bm": rng.normal(size=len(preds))},
        index=pd.Index(preds["id"].to_numpy(), name="id"),
    )
    assert (
        metrics._validate_and_align_unique_join(
            join_ctx, dual_src, coverage_source_name="benchmark", era_col="era", id_col="id"
        )
        is None
    )
    bad_era_src = pd.DataFrame(
        {"era": ["9999"] * len(preds), "bm": rng.normal(size=len(preds))},
        index=pd.Index(preds["id"].to_numpy(), name="id"),
    )
    assert (
        metrics._validate_and_align_unique_join(
            join_ctx, bad_era_src, coverage_source_name="benchmark", era_col="era", id_col="id"
        )
        is None
    )
    with pytest.raises(TrainingDataError, match="^training_benchmark_no_overlapping_ids$"):
        metrics.validate_join_source_coverage(preds, bad_era_src, source_name="benchmark", era_col="era", id_col="id")

    # _ClassicEraCache must never share transforms across disjoint per-metric NaN masks.
    df_nan = ref_attached.copy()
    df_nan["bench"] = rng.normal(size=len(df_nan))
    df_nan["meta"] = rng.normal(size=len(df_nan))
    df_nan.loc[0:4, "target"] = np.nan
    df_nan.loc[5:9, "target_ender_20"] = np.nan
    df_nan.loc[10:14, "bench"] = np.nan
    df_nan.loc[15:19, "meta"] = np.nan

    cache = metrics._ClassicEraCache(df_nan, era_col="era")
    pd.testing.assert_frame_equal(
        cache.per_era_corr(df_nan, ["prediction"], "target"),
        metrics.per_era_corr(df_nan, ["prediction"], "target", "era"),
    )
    pd.testing.assert_frame_equal(
        cache.per_era_corr(df_nan, ["prediction"], "target_ender_20"),
        metrics.per_era_corr(df_nan, ["prediction"], "target_ender_20", "era"),
    )
    pd.testing.assert_frame_equal(
        cache.per_era_contribution(df_nan, ["prediction"], "bench", "target_ender_20", ref_prefix="bench:"),
        metrics.per_era_bmc(df_nan, ["prediction"], "bench", "target_ender_20", "era"),
    )
    pd.testing.assert_frame_equal(
        cache.per_era_contribution(df_nan, ["prediction"], "meta", "target_ender_20", ref_prefix="meta:"),
        metrics.per_era_mmc(df_nan, ["prediction"], "meta", "target_ender_20", "era"),
    )
    pd.testing.assert_frame_equal(
        cache.per_era_cwmm(df_nan, ["prediction"], "meta", ref_prefix="meta:"),
        metrics.per_era_cwmm(df_nan, ["prediction"], "meta", "era"),
    )


def test_pass2_columnar_run_metric_series_handles_unsorted_eras_nans_and_none_seed() -> None:
    """Vectorized _build_run_metric_series_frame matches naive cumsum/sorting with NaNs, None seed, and StringDtype."""
    frames = {
        "corr_native": pd.DataFrame({"era": ["0003", "0001", "0002"], "value": [0.3, 0.1, float("nan")]}),
        "bmc": pd.DataFrame({"era": ["0002", "0001"], "value": [0.2, -0.1]}),
    }
    for seed_val in (None, 7):
        actual = metrics._build_run_metric_series_frame(
            metric_frames=frames,
            run_id="r1",
            config_hash="h1",
            seed=seed_val,
            target_col="target",
            payout_target_col="target_ender_20",
            prediction_col="prediction",
        )
        cum_corr = actual[(actual["metric_key"] == "corr_native") & (actual["series_type"] == "cumulative")]
        assert cum_corr["era"].tolist() == ["0001", "0002", "0003"]
        assert cum_corr["value"].iloc[0] == pytest.approx(0.1)
        assert math.isnan(float(cum_corr["value"].iloc[1]))
        assert cum_corr["value"].iloc[2] == pytest.approx(0.4)
        assert actual["seed"].dtype == (np.dtype("object") if seed_val is None else np.dtype("int64"))

    str_frames = {
        "corr_native": pd.DataFrame({"era": pd.Series(["0002", "0001"], dtype="string"), "value": [0.2, 0.1]})
    }
    out_str = metrics._build_run_metric_series_frame(
        metric_frames=str_frames,
        run_id="r1",
        config_hash="h1",
        seed=1,
        target_col="target",
        payout_target_col="target_ender_20",
        prediction_col="prediction",
    )
    assert isinstance(out_str["era"].dtype, pd.StringDtype)
    assert out_str[out_str["series_type"] == "cumulative"]["era"].tolist() == ["0001", "0002"]


# --------------------------------------------------------------------------- #
# Regression invariants (Stage 3 Pass 2 final Astra audit P1 #1, #2, #3, #5, #6, #9)
# --------------------------------------------------------------------------- #


class _OfflineClassicClient:
    def download_dataset(self, *args: object, **kwargs: object) -> Path:
        raise AssertionError("offline test must not download")


def test_pass2_audit_p1_1_meta_column_collision_invalidates_stale_era_cache(tmp_path: Path) -> None:
    """When meta_model_col collides with pred_col ('prediction'), MMC and CWMM must use the attached meta column."""
    ids = ["id1", "id2", "id3", "id4"]
    eras = ["1", "1", "1", "1"]
    pred_path = tmp_path / "preds.parquet"
    bench_path = tmp_path / "bench.parquet"
    meta_path = tmp_path / "meta.parquet"
    (tmp_path / "datasets" / "v5.2").mkdir(parents=True)

    pd.DataFrame(
        {
            "id": ids,
            "era": eras,
            "prediction": [0.1, 0.4, 0.7, 0.9],
            "target": [0.0, 0.75, 0.5, 1.0],
            "target_ender_20": [0.0, 0.75, 0.5, 1.0],
        }
    ).to_parquet(pred_path, index=False)
    pd.DataFrame({"id": ids, "era": eras, "v52_lgbm_ender20": [0.2, 0.3, 0.8, 0.6]}).to_parquet(bench_path, index=False)
    pd.DataFrame({"id": ids, "era": eras, "prediction": [0.8, 0.1, 0.6, 0.3]}).to_parquet(meta_path, index=False)

    summaries, _, _ = metrics.score_prediction_file_with_details(
        predictions_path=pred_path,
        pred_cols=["prediction"],
        target_col="target",
        scoring_target_cols=["target", "target_ender_20"],
        client=_OfflineClassicClient(),
        data_version="v5.2",
        dataset_variant="non_downsampled",
        feature_set="small",
        feature_source_paths=None,
        dataset_scope="train_plus_validation",
        benchmark_model="v52_lgbm_ender20",
        benchmark_name="v52_lgbm_ender20",
        benchmark_data_path=bench_path,
        meta_model_col="prediction",
        meta_model_data_path=meta_path,
        data_root=tmp_path / "datasets",
        include_feature_neutral_metrics=False,
    )
    assert float(summaries["mmc"]["mean"].iloc[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(summaries["cwmm"]["mean"].iloc[0]) == pytest.approx(0.966357, abs=1e-6)


def test_pass2_audit_p1_2_mixed_target_precision_shards_fall_back_preserving_fnc(tmp_path: Path) -> None:
    """Mixed float32/float64 target shards must fall back to pandas loader so FNC precision matches reference."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    vroot = tmp_path / "datasets" / "v5.2"
    vroot.mkdir(parents=True)
    (vroot / "features.json").write_text('{"feature_sets": {"small": ["f1"], "fncv3_features": ["f1"]}}')

    pred_path = tmp_path / "preds.parquet"
    pd.DataFrame(
        {
            "id": [f"a{i}" for i in range(6)] + ["b0", "b1"],
            "era": ["1"] * 6 + ["2"] * 2,
            "prediction": [0.1, 0.5, 0.2, 0.3, 0.7, 0.8, 0.2, 0.9],
            "target_native": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2],
        }
    ).to_parquet(pred_path, index=False)

    s1 = tmp_path / "shard1.parquet"
    s2 = tmp_path / "shard2.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([f"a{i}" for i in range(6)], pa.string()),
                "era": pa.array(["1"] * 6, pa.string()),
                "target_ender_20": pa.array([0.5, 0.5001, 0.5001, 0.5001, 0.5001, 0.5003], pa.float32()),
                "f1": pa.array([1.0, 2.0, 3.0, 2.0, 3.0, 4.0], pa.float32()),
            }
        ),
        s1,
    )
    pq.write_table(
        pa.table(
            {
                "id": pa.array(["b0", "b1"], pa.string()),
                "era": pa.array(["2", "2"], pa.string()),
                "target_ender_20": pa.array([None, None], pa.float64()),
                "f1": pa.array([1.0, 2.0], pa.float32()),
            }
        ),
        s2,
    )

    preds = pd.read_parquet(pred_path)
    join_ctx = metrics._build_prediction_join_context(preds, id_col="id", era_col="era")
    assert (
        metrics._try_load_arrow_source_bundle(
            (s1, s2),
            join_ctx=join_ctx,
            era_col="era",
            id_col="id",
            missing_targets=["target_ender_20"],
            optional_targets=set(),
            feature_cols=["f1"],
            include_validation_only=False,
        )
        is None
    )

    _, _, frames = metrics.score_prediction_file_with_details(
        predictions_path=pred_path,
        pred_cols=["prediction"],
        target_col="target_native",
        scoring_target_cols=["target_native", "target_ender_20"],
        client=_OfflineClassicClient(),
        data_version="v5.2",
        dataset_variant="non_downsampled",
        feature_set="small",
        feature_source_paths=[s1, s2],
        dataset_scope="train_plus_validation",
        benchmark_model="v52_lgbm_ender20",
        benchmark_name="v52_lgbm_ender20",
        meta_model_col="numerai_meta_model",
        data_root=tmp_path / "datasets",
        include_feature_neutral_metrics=True,
        fnc_only=True,
    )
    fnc_era1 = float(frames["fnc_ender20"].loc[frames["fnc_ender20"]["era"] == "1", "value"].iloc[0])
    assert fnc_era1 == pytest.approx(0.1349531895, abs=1e-8)


def test_pass2_audit_p1_3_classic_era_cache_bounds_distinct_mask_memory() -> None:
    """Distinct per-target masks must never grow _ClassicEraCache quadratically or exceed its byte cap."""
    rng = np.random.default_rng(7)
    n = 2048
    pcols = [f"p{i}" for i in range(32)]
    tcols = [f"t{i}" for i in range(32)]
    data: dict[str, object] = {"era": ["1"] * n}
    for col in pcols:
        data[col] = rng.standard_normal(n)
    for idx, col in enumerate(tcols):
        arr = rng.standard_normal(n)
        arr[idx] = np.nan
        data[col] = arr
    df = pd.DataFrame(data)

    cache = metrics._ClassicEraCache(df, era_col="era")
    for tc in tcols:
        res = cache.per_era_corr(df, pcols, tc)
        assert res.shape == (1, len(pcols))
    # Linear in P + T (<= 32 gauss + 32 pow15 + 32 target_corr = 96 slots), never quadratic (3072).
    assert len(cache._transforms) <= 96
    assert cache._cache_bytes <= 3 * 1024 * 1024

    # Strict global byte budget eviction holds even under a tight explicit cap.
    tight_cap = 256 * 1024
    tight_cache = metrics._ClassicEraCache(df, era_col="era", max_cache_bytes=tight_cap)
    for tc in tcols[:4]:
        tight_cache.per_era_corr(df, pcols, tc)
    assert tight_cache._cache_bytes <= tight_cap


def test_pass2_audit_p1_5_excluded_non_numeric_era_preserves_numeric_emitted_order(tmp_path: Path) -> None:
    """Dropping an all-NaN non-numeric era ('live') must still emit remaining numeric eras in numeric order."""
    (tmp_path / "datasets" / "v5.2").mkdir(parents=True)
    rows: list[dict[str, object]] = []
    for era, base in (("1", 0.1), ("2", 0.2), ("10", 0.3), ("live", float("nan"))):
        for k in range(4):
            rows.append(
                {
                    "id": f"{era}_{k}",
                    "era": era,
                    "prediction": float("nan") if math.isnan(base) else base + 0.1 * k,
                    "target": 0.1 * k,
                    "target_ender_20": 0.1 * k,
                }
            )
    pred_path = tmp_path / "preds.parquet"
    bench_path = tmp_path / "bench.parquet"
    meta_path = tmp_path / "meta.parquet"
    pd.DataFrame(rows).to_parquet(pred_path, index=False)
    pd.DataFrame(
        [{"id": r["id"], "era": r["era"], "v52_lgbm_ender20": 0.2 + 0.05 * i} for i, r in enumerate(rows)]
    ).to_parquet(bench_path, index=False)
    pd.DataFrame(
        [{"id": r["id"], "era": r["era"], "numerai_meta_model": 0.3 + 0.05 * i} for i, r in enumerate(rows)]
    ).to_parquet(meta_path, index=False)

    _, _, frames = metrics.score_prediction_file_with_details(
        predictions_path=pred_path,
        pred_cols=["prediction"],
        target_col="target",
        scoring_target_cols=["target", "target_ender_20"],
        client=_OfflineClassicClient(),
        data_version="v5.2",
        dataset_variant="non_downsampled",
        feature_set="small",
        feature_source_paths=None,
        dataset_scope="train_plus_validation",
        benchmark_model="v52_lgbm_ender20",
        benchmark_name="v52_lgbm_ender20",
        benchmark_data_path=bench_path,
        meta_model_col="numerai_meta_model",
        meta_model_data_path=meta_path,
        data_root=tmp_path / "datasets",
        include_feature_neutral_metrics=False,
    )
    for key in ("corr_native", "corr_ender20", "bmc", "mmc", "cwmm"):
        assert frames[key]["era"].tolist() == ["1", "2", "10"], key


def test_pass2_audit_p1_6_equal_numeric_era_keys_match_reference_cumulative_order() -> None:
    """Equal numeric era keys ('8' vs '08') must preserve exact reference cumulative ordering and values."""
    eras = [str(i) for i in range(1, 9)] + ["08"] + [str(i) for i in range(9, 17)]
    vals = np.arange(17, dtype=np.float64) / 100.0
    per_era = pd.DataFrame({"era": eras, "value": vals})
    expected_cum = metrics._cumulative_series_frame(per_era)

    series = metrics._build_run_metric_series_frame(
        metric_frames={"corr_native": per_era},
        run_id="r1",
        config_hash="h1",
        seed=0,
        target_col="target",
        payout_target_col="target_ender_20",
        prediction_col="prediction",
    )
    cum = series.loc[series["series_type"] == "cumulative"].reset_index(drop=True)
    assert cum["era"].tolist() == expected_cum["era"].tolist()
    np.testing.assert_allclose(cum["value"].to_numpy(), expected_cum["value"].to_numpy(), rtol=0.0, atol=1e-12)
    assert {cum["era"].iloc[7], cum["era"].iloc[8]} == {"08", "8"}
    assert round(float(cum["value"].iloc[8]), 6) == 0.36


def test_pass2_audit_p1_9_summarize_scores_detaches_caller_column_metadata() -> None:
    """summarize_scores must emit a fresh unnamed object index without aliasing caller df.columns."""
    df = pd.DataFrame({"prediction": [0.1, 0.2]}, index=pd.Index(["1", "2"], name="era"))
    df.columns = pd.Index(["prediction"], dtype="string", name="model")

    summary = metrics.summarize_scores(df)
    assert summary.index.dtype == np.dtype("object")
    assert summary.index.name is None
    assert summary.index is not df.columns

    summary.index.name = "changed"
    assert df.columns.name == "model"
