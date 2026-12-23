"""First-principles invariants for feature and benchmark neutralization (`service.py`, `io.py`, `benchmark.py`).

Covers hand-calculated closed forms, algebraic projection identities (orthogonality, zero-effect,
linearity in proportion, idempotence, exact-span zero residual, `rcond=1e-6` straddle), differential
parity against independent SciPy/NumPy reference oracles (`atol=1e-6`, `1e-10` on zero identities),
metamorphic/causal invariants (row-order independence, zero cross-era/cross-date leakage, input
immutability), dtype/index/layout edge cases (`float32`, non-contiguous views, `StringDtype`,
`ArrowDtype`, `Categorical`, unsorted/duplicate indices), IO & error contracts, and strict `xfail`
pins for confirmed source defects.

USAGE: uv run pytest tests/invariants/feature_neutralization/test_feature_neutralization_invariants.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from numereng.features.feature_neutralization import (
    NeutralizationDataError,
    NeutralizationError,
    NeutralizationExecutionError,
    NeutralizationValidationError,
    NeutralizePredictionsRequest,
    load_neutralizer_table,
    neutralize_prediction_frame,
    neutralize_predictions_file,
    neutralize_run_predictions,
)
from numereng.features.feature_neutralization import io as fn_io
from numereng.features.feature_neutralization import service as fn_service
from numereng.features.feature_neutralization.benchmark import (
    benchmark_paths,
    ensure_benchmark_paths,
    neutralize_benchmark_history,
)
from numereng.features.training.errors import TrainingDataError

from ._oracle import (
    oracle_benchmark_neutralize_per_date,
    oracle_neutralize_grouped,
    oracle_select_neutralizer_columns,
    oracle_svd_neutralize,
)

# --------------------------------------------------------------------------- #
# Hand-calculated closed-form known-answer tests
# --------------------------------------------------------------------------- #


def test_closed_form_1d_and_2d_ols_projection_with_intercept_and_ranking() -> None:
    """Exact rational OLS residuals, proportion linearity, and percentile ranking match hand math."""
    # 1D indicator neutralizer x=[0,1,0,1], y=[1,5,2,7] -> group means y_hat=[1.5,6.0,1.5,6.0].
    # At p=1.0: r=[-0.5,-1.0,+0.5,+1.0] (rank order 2,1,3,4 -> [0.5, 0.25, 0.75, 1.0], distinct from raw 1,3,2,4).
    # At p=0.5: y - 0.5*y_hat = [0.25, 2.0, 1.25, 4.0] (rank order 1,3,2,4 -> [0.25, 0.75, 0.5, 1.0]).
    preds = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": [1.0, 5.0, 2.0, 7.0]})
    neuts = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "f0": [0.0, 1.0, 0.0, 1.0]})

    expected_raw = {
        0.0: np.array([1.0, 5.0, 2.0, 7.0]),
        0.5: np.array([0.25, 2.0, 1.25, 4.0]),
        1.0: np.array([-0.5, -1.0, 0.5, 1.0]),
    }
    expected_ranked = {
        0.0: np.array([0.25, 0.75, 0.5, 1.0]),
        0.5: np.array([0.25, 0.75, 0.5, 1.0]),
        1.0: np.array([0.5, 0.25, 0.75, 1.0]),
    }
    for mode in ("era", "global"):
        for prop in (0.0, 0.5, 1.0):
            got_raw = neutralize_prediction_frame(
                predictions=preds,
                neutralizers=neuts,
                neutralizer_cols=("f0",),
                proportion=prop,
                mode=mode,
                rank_output=False,
            )["prediction"].to_numpy()
            np.testing.assert_allclose(got_raw, expected_raw[prop], rtol=1e-12, atol=1e-12)

            got_ranked = neutralize_prediction_frame(
                predictions=preds,
                neutralizers=neuts,
                neutralizer_cols=("f0",),
                proportion=prop,
                mode=mode,
                rank_output=True,
            )["prediction"].to_numpy()
            np.testing.assert_allclose(got_ranked, expected_ranked[prop], rtol=1e-12, atol=1e-12)

    # Exact average-rank percentile with ties at proportion=0.0: [0.2, 0.2, 0.1, 0.5] -> ranks (2.5, 2.5, 1, 4)/4.
    tied_preds = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": [0.2, 0.2, 0.1, 0.5]})
    got_tied = neutralize_prediction_frame(
        predictions=tied_preds,
        neutralizers=neuts,
        neutralizer_cols=("f0",),
        proportion=0.0,
        mode="era",
        rank_output=True,
    )["prediction"].to_numpy()
    np.testing.assert_allclose(got_tied, [0.625, 0.625, 0.25, 1.0], rtol=1e-12, atol=1e-12)

    # 2D orthogonal columns + collinear + constant columns leave span unchanged:
    # y = 2*1 + 3*x1 - 1*x2 + 0.5*w -> exact residual at p=1.0 is 0.5*w = [0.5, -0.5, -0.5, 0.5].
    x1 = np.array([-1.0, -1.0, 1.0, 1.0])
    x2 = np.array([-1.0, 1.0, -1.0, 1.0])
    y2 = np.array([0.5, -2.5, 5.5, 4.5])
    preds2 = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": y2})
    neuts2 = pd.DataFrame(
        {
            "era": ["0001"] * 4,
            "id": ["a", "b", "c", "d"],
            "x1": x1,
            "x2": x2,
            "x3_collinear": 2.0 * x1 - 3.0 * x2,
            "x4_const": np.full(4, 7.0),
        }
    )
    got2 = neutralize_prediction_frame(
        predictions=preds2,
        neutralizers=neuts2,
        neutralizer_cols=("x1", "x2", "x3_collinear", "x4_const"),
        proportion=1.0,
        mode="era",
        rank_output=False,
    )["prediction"].to_numpy()
    np.testing.assert_allclose(got2, [0.5, -0.5, -0.5, 0.5], rtol=1e-12, atol=1e-12)

    # Independent oracle collapses projection-noise ties in nonzero residual [0.5, -0.5, -0.5, 0.5]
    # to exact average ranks [0.875, 0.375, 0.375, 0.875], invariant to row swaps (service.py defect pinned in FN4b).
    multi_x = np.column_stack([x1, x2, 2.0 * x1 - 3.0 * x2, np.full(4, 7.0)])
    expected_tie_ranks = np.array([0.875, 0.375, 0.375, 0.875], dtype=np.float64)
    for perm in ([0, 1, 2, 3], [0, 1, 3, 2], [3, 2, 1, 0]):
        perm_arr = np.asarray(perm, dtype=np.intp)
        inv_perm = np.argsort(perm_arr)
        oracle_tie_ranks = oracle_neutralize_grouped(
            y2[perm_arr], multi_x[perm_arr], ["0001"] * 4, proportion=1.0, mode="era", rank_output=True
        )[inv_perm]
        np.testing.assert_allclose(oracle_tie_ranks, expected_tie_ranks, rtol=0, atol=1e-12)

    # Multi-column _neutralize_matrix matches independent SVD oracle column-by-column.
    multi_y = np.column_stack([y2, np.array([1.0, 5.0, 2.0, 7.0])])
    got_multi = fn_service._neutralize_matrix(values=multi_y, neutralizers=multi_x, proportion=0.5)
    ref_multi = oracle_svd_neutralize(multi_y, multi_x, proportion=0.5)
    np.testing.assert_allclose(got_multi, ref_multi, rtol=1e-12, atol=1e-12)


def test_closed_form_single_row_era_and_zero_or_constant_neutralizers() -> None:
    """Single-row eras scale by (1 - proportion); constant/zero neutralizers subtract proportion * mean(y)."""
    # Single-row era: intercept fits y exactly -> y * (1 - proportion).
    p1 = pd.DataFrame({"era": ["0001"], "id": ["a"], "prediction": [0.8]})
    n1 = pd.DataFrame({"era": ["0001"], "id": ["a"], "f0": [0.3]})
    for prop in (0.0, 0.5, 1.0):
        got = neutralize_prediction_frame(
            predictions=p1,
            neutralizers=n1,
            neutralizer_cols=("f0",),
            proportion=prop,
            mode="era",
            rank_output=False,
        )["prediction"].to_numpy()
        np.testing.assert_allclose(got, [0.8 * (1.0 - prop)], rtol=1e-12, atol=1e-12)
        got_r = neutralize_prediction_frame(
            predictions=p1,
            neutralizers=n1,
            neutralizer_cols=("f0",),
            proportion=prop,
            mode="era",
            rank_output=True,
        )["prediction"].to_numpy()
        np.testing.assert_allclose(got_r, [1.0], rtol=1e-12, atol=1e-12)

    # All-zero and constant neutralizers: projection is onto span(1) -> y - proportion * mean(y).
    y = np.array([1.0, 2.0, 4.0, 9.0])
    p_const = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": y})
    n_const = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "z": np.zeros(4), "c": np.full(4, 3.5)})
    for prop in (0.0, 0.5, 1.0):
        got = neutralize_prediction_frame(
            predictions=p_const,
            neutralizers=n_const,
            neutralizer_cols=("z", "c"),
            proportion=prop,
            mode="era",
            rank_output=False,
        )["prediction"].to_numpy()
        np.testing.assert_allclose(got, y - prop * float(np.mean(y)), rtol=1e-12, atol=1e-12)


def test_closed_form_benchmark_history_known_answers(tmp_path: Path) -> None:
    """Per-date raw OLS projection in neutralize_benchmark_history matches closed forms (incl. constant benchmark)."""
    bpath = tmp_path / "train_benchmark_models.parquet"
    pd.DataFrame(
        {
            "date": ["2024-01-05"] * 4 + ["2024-01-12"] * 4,
            "numerai_ticker": ["T4", "T2", "T1", "T3", "T2", "T4", "T3", "T1"],
            # Date 1: b=[0,1,0,1] on (T1,T2,T3,T4); Date 2: constant benchmark 0.5.
            "lgbm_jupiter_60": [1.0, 1.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5],
        }
    ).to_parquet(bpath, index=False)

    preds = pd.DataFrame(
        {
            "date": ["2024-01-05"] * 4 + ["2024-01-12"] * 4,
            "numerai_ticker": ["T1", "T2", "T3", "T4", "T1", "T2", "T3", "T4"],
            "prediction": [1.0, 5.0, 2.0, 7.0, 0.2, 0.6, 0.4, 0.8],
        }
    )
    expected = {
        0.0: np.array([1.0, 5.0, 2.0, 7.0, 0.2, 0.6, 0.4, 0.8]),
        0.5: np.array([0.25, 2.0, 1.25, 4.0, -0.05, 0.35, 0.15, 0.55]),
        1.0: np.array([-0.5, -1.0, 0.5, 1.0, -0.3, 0.1, -0.1, 0.3]),
    }
    for prop, exp in expected.items():
        got = neutralize_benchmark_history(preds, benchmark_paths=(bpath,), proportion=prop)
        np.testing.assert_allclose(got["prediction"].to_numpy(), exp, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# Algebraic identities and rcond=1e-6 straddle
# --------------------------------------------------------------------------- #


def test_rcond_straddle_matches_truncated_svd_in_service_and_benchmark(tmp_path: Path) -> None:
    """Singular direction below 1e-6*s_max is discarded; above 1e-6*s_max is projected out."""
    ind = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    y = np.array([-1.2, 1.2, -0.3, 0.3], dtype=np.float64)
    expected_kept_r = np.array([-0.45, 0.45, 0.45, -0.45], dtype=np.float64)

    for scale, expected_kept in ((1e-7, False), (1.6e-6, False), (2.4e-6, True), (1e-5, True)):
        feat = scale * ind
        p_df = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": y})
        n_df = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "f0": feat})
        got_fn = neutralize_prediction_frame(
            predictions=p_df,
            neutralizers=n_df,
            neutralizer_cols=("f0",),
            proportion=1.0,
            mode="era",
            rank_output=False,
        )["prediction"].to_numpy()
        ref = oracle_svd_neutralize(y, feat, proportion=1.0)
        np.testing.assert_allclose(got_fn, ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(got_fn, expected_kept_r if expected_kept else y, rtol=1e-10, atol=1e-10)

        bpath = tmp_path / f"bench_{scale}.parquet"
        pd.DataFrame(
            {"date": ["2024-01-05"] * 4, "numerai_ticker": ["T1", "T2", "T3", "T4"], "lgbm_jupiter_60": feat}
        ).to_parquet(bpath, index=False)
        bp_df = pd.DataFrame({"date": ["2024-01-05"] * 4, "numerai_ticker": ["T1", "T2", "T3", "T4"], "prediction": y})
        got_bh = neutralize_benchmark_history(bp_df, benchmark_paths=(bpath,), proportion=1.0)["prediction"].to_numpy()
        np.testing.assert_allclose(got_bh, ref, rtol=1e-10, atol=1e-10)

    # Exact rcond equality boundary: x = 1e-6 * y with y = [1, -1, 1, -1] has singular values [2.0, 2e-6],
    # so s_min == 1e-6 * s_max. LAPACK dgelsd / np.linalg.lstsq retains strictly `s > rcond * s_max`,
    # discarding x and returning y unchanged.
    y_eq = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    x_eq = 1e-6 * y_eq
    _, s_eq, _ = np.linalg.svd(np.column_stack([x_eq, np.ones(4, dtype=np.float64)]), full_matrices=False)
    assert s_eq[1] == 1e-6 * s_eq[0]
    p_eq = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": y_eq})
    n_eq = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "f0": x_eq})
    ref_eq = oracle_svd_neutralize(y_eq, x_eq, proportion=1.0)
    np.testing.assert_allclose(ref_eq, y_eq, rtol=1e-12, atol=1e-12)
    got_fn_eq = neutralize_prediction_frame(
        predictions=p_eq,
        neutralizers=n_eq,
        neutralizer_cols=("f0",),
        proportion=1.0,
        mode="era",
        rank_output=False,
    )["prediction"].to_numpy()
    np.testing.assert_allclose(got_fn_eq, ref_eq, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got_fn_eq, y_eq, rtol=1e-10, atol=1e-10)

    bpath_eq = tmp_path / "bench_rcond_eq.parquet"
    pd.DataFrame(
        {"date": ["2024-01-05"] * 4, "numerai_ticker": ["T1", "T2", "T3", "T4"], "lgbm_jupiter_60": x_eq}
    ).to_parquet(bpath_eq, index=False)
    bp_eq = pd.DataFrame({"date": ["2024-01-05"] * 4, "numerai_ticker": ["T1", "T2", "T3", "T4"], "prediction": y_eq})
    got_bh_eq = neutralize_benchmark_history(bp_eq, benchmark_paths=(bpath_eq,), proportion=1.0)[
        "prediction"
    ].to_numpy()
    np.testing.assert_allclose(got_bh_eq, ref_eq, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got_bh_eq, y_eq, rtol=1e-10, atol=1e-10)


def test_projection_identities_orthogonality_zero_effect_linearity_idempotence_and_exact_span(tmp_path: Path) -> None:
    """Verify exact linear-algebra identities on both neutralize_prediction_frame and neutralize_benchmark_history."""
    rng = np.random.default_rng(101)
    n_per_era = 40
    frames_p, frames_n = [], []
    for era in ("0001", "0002", "0003"):
        x_base = rng.normal(size=(n_per_era, 4))
        x_mat = np.column_stack([x_base, 0.7 * x_base[:, 0] - 0.3 * x_base[:, 1], np.full(n_per_era, 5.0)])
        y = 0.6 * x_base[:, 0] - 0.4 * x_base[:, 2] + rng.normal(size=n_per_era)
        ids = [f"{era}_{k:03d}" for k in range(n_per_era)]
        frames_p.append(pd.DataFrame({"era": [era] * n_per_era, "id": ids, "prediction": y}))
        frames_n.append(pd.DataFrame({"era": [era] * n_per_era, "id": ids, **{f"f{j}": x_mat[:, j] for j in range(6)}}))
    preds = pd.concat(frames_p, ignore_index=True)
    neuts = pd.concat(frames_n, ignore_index=True)
    cols = tuple(f"f{j}" for j in range(6))

    for mode in ("era", "global"):
        r0 = neutralize_prediction_frame(
            predictions=preds, neutralizers=neuts, neutralizer_cols=cols, proportion=0.0, mode=mode, rank_output=False
        )
        r_half = neutralize_prediction_frame(
            predictions=preds, neutralizers=neuts, neutralizer_cols=cols, proportion=0.5, mode=mode, rank_output=False
        )
        r1 = neutralize_prediction_frame(
            predictions=preds, neutralizers=neuts, neutralizer_cols=cols, proportion=1.0, mode=mode, rank_output=False
        )
        r1_twice = neutralize_prediction_frame(
            predictions=r1, neutralizers=neuts, neutralizer_cols=cols, proportion=1.0, mode=mode, rank_output=False
        )

        # 1. Zero-effect identity at proportion=0.0.
        np.testing.assert_allclose(r0["prediction"], preds["prediction"], rtol=1e-12, atol=1e-12)
        # 2. Linearity in proportion: f(0.5) == 0.5 * y + 0.5 * f(1.0).
        np.testing.assert_allclose(
            r_half["prediction"], 0.5 * preds["prediction"] + 0.5 * r1["prediction"], rtol=1e-12, atol=1e-12
        )
        # 3. Idempotence at proportion=1.0: P^perp(P^perp(y)) == P^perp(y).
        np.testing.assert_allclose(r1_twice["prediction"], r1["prediction"], rtol=1e-10, atol=1e-10)
        # 4. Exact orthogonality: X^T r == 0 and 1^T r == 0.
        if mode == "global":
            x_all = neuts[list(cols)].to_numpy(dtype=np.float64)
            r_all = r1["prediction"].to_numpy(dtype=np.float64)
            assert np.max(np.abs(x_all.T @ r_all)) < 1e-10
            assert abs(float(np.sum(r_all))) < 1e-10
        else:
            for era in ("0001", "0002", "0003"):
                mask = preds["era"] == era
                x_e = neuts.loc[mask, list(cols)].to_numpy(dtype=np.float64)
                r_e = r1.loc[mask, "prediction"].to_numpy(dtype=np.float64)
                assert np.max(np.abs(x_e.T @ r_e)) < 1e-10
                assert abs(float(np.sum(r_e))) < 1e-10

    # 5. Exact-span zero residual at proportion=1.0, rank_output=False.
    span_preds = preds.copy()
    span_preds["prediction"] = 1.5 * neuts["f0"] - 0.75 * neuts["f2"] + 0.25
    span_out = neutralize_prediction_frame(
        predictions=span_preds, neutralizers=neuts, neutralizer_cols=cols, proportion=1.0, mode="era", rank_output=False
    )
    assert np.max(np.abs(span_out["prediction"].to_numpy())) < 1e-10

    # 6. Same orthogonality / zero-effect / exact-span identities for neutralize_benchmark_history.
    bpath = tmp_path / "train_benchmark_models.parquet"
    bench_df = pd.DataFrame(
        {
            "date": np.repeat(["2024-01-05", "2024-01-12"], n_per_era),
            "numerai_ticker": [f"T{k:03d}" for k in range(n_per_era)] * 2,
            "lgbm_jupiter_60": rng.normal(size=2 * n_per_era),
        }
    )
    bench_df.to_parquet(bpath, index=False)
    bp = pd.DataFrame(
        {
            "date": bench_df["date"],
            "numerai_ticker": bench_df["numerai_ticker"],
            "prediction": 0.5 * bench_df["lgbm_jupiter_60"] + rng.normal(size=2 * n_per_era),
        }
    )
    bh0 = neutralize_benchmark_history(bp, benchmark_paths=(bpath,), proportion=0.0)
    bh1 = neutralize_benchmark_history(bp, benchmark_paths=(bpath,), proportion=1.0)
    bh1_twice = neutralize_benchmark_history(bh1, benchmark_paths=(bpath,), proportion=1.0)
    np.testing.assert_allclose(bh0["prediction"], bp["prediction"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(bh1_twice["prediction"], bh1["prediction"], rtol=1e-10, atol=1e-10)
    for d in ("2024-01-05", "2024-01-12"):
        mask = bp["date"] == d
        b_d = bench_df.loc[mask, "lgbm_jupiter_60"].to_numpy(dtype=np.float64)
        r_d = bh1.loc[mask, "prediction"].to_numpy(dtype=np.float64)
        assert abs(float(b_d @ r_d)) < 1e-10
        assert abs(float(np.sum(r_d))) < 1e-10

    bp_span = bp.assign(prediction=2.5 * bench_df["lgbm_jupiter_60"] - 1.25)
    bh_span = neutralize_benchmark_history(bp_span, benchmark_paths=(bpath,), proportion=1.0)
    assert np.max(np.abs(bh_span["prediction"].to_numpy())) < 1e-10


# --------------------------------------------------------------------------- #
# Differential parity vs independent SciPy/NumPy oracle
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("mode", ["era", "global"])
@pytest.mark.parametrize("proportion", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("rank_output", [False, True])
def test_neutralize_prediction_frame_matches_independent_oracle_all_modes(
    mode: str, proportion: float, rank_output: bool
) -> None:
    """Multi-era parity vs independent oracle with ties, collinear+constant neutralizers, and mismatched era keys."""
    rng = np.random.default_rng(203)
    n_eras, rows = 4, 45
    total = n_eras * rows
    raw_eras = np.repeat([f"{e + 1:04d}" for e in range(n_eras)], rows)
    int_eras = np.repeat(np.arange(1, n_eras + 1), rows)
    ids = np.tile(np.array([f"ID_{k:04d}" for k in range(rows)], dtype=object), n_eras)

    f_base = rng.normal(size=(total, 5))
    f_mat = np.column_stack([f_base, 1.25 * f_base[:, 0] - 0.5 * f_base[:, 1], np.full(total, 2.0)])
    # Tied predictions so rank_output=True exercises average-rank ties (especially at proportion=0.0).
    pred = np.round(0.4 * f_base[:, 0] + rng.normal(size=total), 1)
    cols = tuple(f"f{j}" for j in range(f_mat.shape[1]))

    o_p = rng.permutation(total)
    o_n = rng.permutation(total)
    preds_df = pd.DataFrame({"era": raw_eras[o_p], "id": ids[o_p], "prediction": pred[o_p]})
    neuts_df = pd.DataFrame({"era": int_eras[o_n], "id": ids[o_n], **{c: f_mat[o_n, j] for j, c in enumerate(cols)}})

    actual = neutralize_prediction_frame(
        predictions=preds_df,
        neutralizers=neuts_df,
        neutralizer_cols=cols,
        proportion=proportion,
        mode=mode,  # type: ignore[arg-type]
        rank_output=rank_output,
    )
    expected = oracle_neutralize_grouped(
        pred[o_p],
        f_mat[o_p],
        raw_eras[o_p],
        proportion=proportion,
        mode=mode,
        rank_output=rank_output,
    )
    assert actual["era"].tolist() == preds_df["era"].tolist()
    assert actual["id"].tolist() == preds_df["id"].tolist()
    np.testing.assert_allclose(actual["prediction"].to_numpy(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("proportion", [0.0, 0.5, 1.0])
def test_neutralize_benchmark_history_matches_independent_oracle_across_splits(
    tmp_path: Path, proportion: float
) -> None:
    """Multi-date train+validation benchmark parquets with permuted tickers, skipped dates, and interleaved rows."""
    rng = np.random.default_rng(307)
    dates = ["2024-01-05", "2024-01-12", "2024-01-19", "2024-01-26", "2024-02-02"]
    scored_dates = ("2024-01-05", "2024-01-19", "2024-01-26", "2024-02-02")  # skips 2024-01-12
    rows = 50
    bench_lookup: dict[tuple[str, str], float] = {}
    train_parts, val_parts, pred_parts = [], [], []

    for idx, d in enumerate(dates):
        tks = np.array([f"TK_{idx}_{k:03d}" for k in range(rows)], dtype=object)
        b = rng.normal(size=rows).astype(np.float32)
        for tk, bv in zip(tks, b, strict=True):
            bench_lookup[(d, str(tk))] = float(bv)
        ob = rng.permutation(rows)
        rec = pd.DataFrame({"date": [d] * rows, "numerai_ticker": tks[ob], "lgbm_jupiter_60": b[ob]})
        (train_parts if idx < 3 else val_parts).append(rec)
        if d in scored_dates:
            p = np.round(0.45 * b.astype(np.float64) + rng.normal(size=rows), 1)
            op = rng.permutation(rows)
            pred_parts.append(
                pd.DataFrame(
                    {
                        "date": [d] * rows,
                        "numerai_ticker": tks[op],
                        "cv_fold": np.full(rows, idx % 2, dtype=np.int32),
                        "prediction": p[op],
                    }
                )
            )

    tpath = tmp_path / "train_benchmark_models.parquet"
    vpath = tmp_path / "validation_benchmark_models.parquet"
    pd.concat(train_parts, ignore_index=True).to_parquet(tpath, index=False)
    pd.concat(val_parts, ignore_index=True).to_parquet(vpath, index=False)

    preds = pd.concat(pred_parts, ignore_index=True)
    # Interleave dates across predictions to guarantee row-order preservation.
    preds = preds.iloc[rng.permutation(len(preds))].reset_index(drop=True)

    actual = neutralize_benchmark_history(preds, benchmark_paths=(tpath, vpath), proportion=proportion)
    expected = oracle_benchmark_neutralize_per_date(
        preds["date"].tolist(),
        preds["numerai_ticker"].tolist(),
        preds["prediction"].to_numpy(),
        bench_lookup,
        proportion=proportion,
    )
    assert list(actual.columns) == list(preds.columns)
    assert actual["date"].tolist() == preds["date"].tolist()
    assert actual["numerai_ticker"].tolist() == preds["numerai_ticker"].tolist()
    assert actual["cv_fold"].tolist() == preds["cv_fold"].tolist()
    np.testing.assert_allclose(actual["prediction"].to_numpy(), expected, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# Metamorphic, causal, dtype, index, and layout invariants
# --------------------------------------------------------------------------- #


def test_row_order_independence_zero_cross_era_leakage_and_input_immutability(tmp_path: Path) -> None:
    """Permutations preserve keyed outputs; perturbing one era/date leaks zero into others; inputs stay untouched."""
    rng = np.random.default_rng(409)
    n_eras, rows = 3, 35
    total = n_eras * rows
    eras = np.repeat(["0001", "0002", "0003"], rows)
    ids = np.tile(np.array([f"ID_{k:04d}" for k in range(rows)], dtype=object), n_eras)
    f_mat = rng.normal(size=(total, 4))
    pred = 0.3 * f_mat[:, 0] + rng.normal(size=total)
    cols = ("f0", "f1", "f2", "f3")

    preds = pd.DataFrame({"era": eras, "id": ids, "prediction": pred})
    neuts = pd.DataFrame({"era": eras, "id": ids, **{c: f_mat[:, j] for j, c in enumerate(cols)}})
    preds_snap = preds.copy(deep=True)
    neuts_snap = neuts.copy(deep=True)

    base_era = neutralize_prediction_frame(
        predictions=preds, neutralizers=neuts, neutralizer_cols=cols, proportion=0.75, mode="era", rank_output=True
    )
    base_global = neutralize_prediction_frame(
        predictions=preds, neutralizers=neuts, neutralizer_cols=cols, proportion=0.75, mode="global", rank_output=False
    )
    # Input immutability.
    pd.testing.assert_frame_equal(preds, preds_snap)
    pd.testing.assert_frame_equal(neuts, neuts_snap)

    # Row-order independence under independent permutations of predictions and neutralizers.
    op, on = rng.permutation(total), rng.permutation(total)
    perm_era = neutralize_prediction_frame(
        predictions=preds.iloc[op].reset_index(drop=True),
        neutralizers=neuts.iloc[on].reset_index(drop=True),
        neutralizer_cols=cols,
        proportion=0.75,
        mode="era",
        rank_output=True,
    )
    aligned = perm_era.set_index(["era", "id"]).loc[pd.MultiIndex.from_frame(preds[["era", "id"]])]["prediction"]
    np.testing.assert_allclose(aligned.to_numpy(), base_era["prediction"].to_numpy(), rtol=1e-10, atol=1e-10)

    # Zero cross-era leakage in mode="era" (and distinctness guard showing mode="global" DOES change).
    pert_p = preds.copy()
    pert_n = neuts.copy()
    mask2 = pert_p["era"] == "0002"
    pert_p.loc[mask2, "prediction"] = pert_p.loc[mask2, "prediction"] * -10.0 + 50.0
    pert_n.loc[mask2, "f0"] = pert_n.loc[mask2, "f0"] * 7.0 - 3.0

    after_era = neutralize_prediction_frame(
        predictions=pert_p, neutralizers=pert_n, neutralizer_cols=cols, proportion=0.75, mode="era", rank_output=True
    )
    after_global = neutralize_prediction_frame(
        predictions=pert_p,
        neutralizers=pert_n,
        neutralizer_cols=cols,
        proportion=0.75,
        mode="global",
        rank_output=False,
    )
    other = preds["era"] != "0002"
    np.testing.assert_allclose(
        after_era.loc[other, "prediction"], base_era.loc[other, "prediction"], rtol=0, atol=1e-12
    )
    assert float(np.max(np.abs(after_global.loc[other, "prediction"] - base_global.loc[other, "prediction"]))) > 1e-2

    # Zero cross-date leakage and immutability for neutralize_benchmark_history.
    bpath = tmp_path / "train_benchmark_models.parquet"
    dates = np.repeat(["2024-01-05", "2024-01-12", "2024-01-19"], rows)
    tickers = np.tile([f"T{k:03d}" for k in range(rows)], 3)
    bvals = rng.normal(size=total)
    pd.DataFrame({"date": dates, "numerai_ticker": tickers, "lgbm_jupiter_60": bvals}).to_parquet(bpath, index=False)
    bp = pd.DataFrame({"date": dates, "numerai_ticker": tickers, "prediction": pred})
    bp_snap = bp.copy(deep=True)
    bh_base = neutralize_benchmark_history(bp, benchmark_paths=(bpath,), proportion=1.0)
    pd.testing.assert_frame_equal(bp, bp_snap)

    bp_pert = bp.copy()
    mask_d2 = bp_pert["date"] == "2024-01-12"
    bp_pert.loc[mask_d2, "prediction"] = bp_pert.loc[mask_d2, "prediction"] * -5.0 + 12.0
    bh_pert = neutralize_benchmark_history(bp_pert, benchmark_paths=(bpath,), proportion=1.0)
    other_d = bp["date"] != "2024-01-12"
    np.testing.assert_allclose(
        bh_pert.loc[other_d, "prediction"], bh_base.loc[other_d, "prediction"], rtol=0, atol=1e-12
    )


def test_dtypes_non_contiguous_slices_and_unsorted_or_duplicate_indices(tmp_path: Path) -> None:
    """float32 inputs, String/Arrow/Categorical eras, strided views, and unsorted/dup indices match oracle."""
    rng = np.random.default_rng(512)
    n = 48
    eras_raw = ["0001", "0002"] * (n // 2)
    ids_raw = [f"id_{k:03d}" for k in range(n)]
    f_arr = np.asfortranarray(rng.normal(size=(n, 4)).astype(np.float32))
    p_arr = rng.normal(size=n).astype(np.float32)

    # Non-contiguous reversed strided slice.
    f_view = f_arr[::-2, ::2]
    p_view = p_arr[::-2]
    assert not f_view.flags["C_CONTIGUOUS"] and not f_view.flags["F_CONTIGUOUS"]
    e_view = eras_raw[::-2]
    i_view = ids_raw[::-2]

    ref = oracle_neutralize_grouped(
        p_view.astype(np.float64),
        f_view.astype(np.float64),
        e_view,
        proportion=0.6,
        mode="era",
        rank_output=True,
    )

    for era_dtype in ("object", "string", pd.ArrowDtype(pa.string()), "category"):
        idx = pd.Index([100 - (i // 2) for i in range(len(e_view))], name="custom_idx")
        era_series = (
            pd.Categorical(e_view, categories=["0001", "0002", "0003"])
            if era_dtype == "category"
            else pd.Series(e_view, dtype=era_dtype, index=idx)
        )
        p_df = pd.DataFrame({"era": era_series, "id": i_view, "prediction": p_view}, index=idx)
        n_df = pd.DataFrame(
            {"era": pd.Series(e_view, dtype="object"), "id": i_view, "f0": f_view[:, 0], "f1": f_view[:, 1]}
        )
        got = neutralize_prediction_frame(
            predictions=p_df,
            neutralizers=n_df,
            neutralizer_cols=("f0", "f1"),
            proportion=0.6,
            mode="era",
            rank_output=True,
        )
        assert got.index.equals(idx)
        assert got["prediction"].dtype == np.float64
        np.testing.assert_allclose(got["prediction"].to_numpy(), ref, rtol=1e-6, atol=1e-6)

    # Same dtype & unsorted/duplicate index preservation for neutralize_benchmark_history (object, string, Arrow).
    bpath = tmp_path / "train_benchmark_models.parquet"
    b_dates = ["2024-01-05"] * 12 + ["2024-01-12"] * 12
    b_tks = [f"T{k:02d}" for k in range(12)] * 2
    b_vals = rng.normal(size=24).astype(np.float32)
    pd.DataFrame({"date": b_dates, "numerai_ticker": b_tks, "lgbm_jupiter_60": b_vals}).to_parquet(bpath, index=False)
    lookup = {(d, t): float(v) for d, t, v in zip(b_dates, b_tks, b_vals, strict=True)}
    y_bh = rng.normal(size=24).astype(np.float32)
    ref_bh = oracle_benchmark_neutralize_per_date(b_dates, b_tks, y_bh.astype(np.float64), lookup, proportion=0.8)

    for dt in ("object", "string", pd.ArrowDtype(pa.string())):
        idx_bh = pd.Index([100 - (k // 2) for k in range(24)], name="row_id")
        bp = pd.DataFrame(
            {
                "date": pd.Series(b_dates, dtype=dt, index=idx_bh),
                "numerai_ticker": pd.Series(b_tks, dtype=dt, index=idx_bh),
                "prediction": y_bh,
            },
            index=idx_bh,
        )
        got_bh = neutralize_benchmark_history(bp, benchmark_paths=(bpath,), proportion=0.8)
        assert got_bh.index.equals(idx_bh)
        assert got_bh["prediction"].dtype == np.float64
        np.testing.assert_allclose(got_bh["prediction"].to_numpy(), ref_bh, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# Error contracts and IO resolution contracts
# --------------------------------------------------------------------------- #


def test_service_and_io_error_contracts(tmp_path: Path) -> None:
    """Concrete validation, data, execution, and run-resolution contracts for service.py and io.py."""
    base_p = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": [0.1, 0.4, 0.2, 0.8]})
    base_n = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "f0": [0.1, 0.2, 0.3, 0.4]})

    for bad_prop in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(NeutralizationValidationError, match="neutralization_proportion"):
            neutralize_prediction_frame(
                predictions=base_p, neutralizers=base_n, neutralizer_cols=("f0",), proportion=bad_prop
            )

    with pytest.raises(NeutralizationValidationError, match="neutralization_mode_invalid"):
        neutralize_prediction_frame(
            predictions=base_p,
            neutralizers=base_n,
            neutralizer_cols=("f0",),
            mode="invalid",  # type: ignore[arg-type]
        )

    with pytest.raises(NeutralizationDataError, match="neutralization_predictions_empty"):
        neutralize_prediction_frame(predictions=base_p.iloc[:0], neutralizers=base_n, neutralizer_cols=("f0",))

    with pytest.raises(NeutralizationValidationError, match="neutralization_predictions_missing_columns"):
        neutralize_prediction_frame(
            predictions=base_p.drop(columns=["prediction"]), neutralizers=base_n, neutralizer_cols=("f0",)
        )

    with pytest.raises(NeutralizationValidationError, match="neutralization_neutralizer_columns_empty"):
        neutralize_prediction_frame(predictions=base_p, neutralizers=base_n, neutralizer_cols=())

    with pytest.raises(NeutralizationValidationError, match="neutralization_neutralizer_missing_columns"):
        neutralize_prediction_frame(predictions=base_p, neutralizers=base_n, neutralizer_cols=("missing",))

    nan_p = base_p.copy()
    nan_p.loc[1, "prediction"] = np.nan
    with pytest.raises(NeutralizationDataError, match="neutralization_predictions_contains_nan"):
        neutralize_prediction_frame(predictions=nan_p, neutralizers=base_n, neutralizer_cols=("f0",))

    # Direct NaN in neutralizers raises NeutralizationDataError; load_neutralizer_table zero-fills NaN on disk.
    nan_n = base_n.copy()
    nan_n.loc[1, "f0"] = np.nan
    with pytest.raises(NeutralizationDataError, match="neutralization_missing_neutralizer_rows:1"):
        neutralize_prediction_frame(predictions=base_p, neutralizers=nan_n, neutralizer_cols=("f0",))
    nan_n_pq = tmp_path / "nan_neuts.parquet"
    nan_n.to_parquet(nan_n_pq, index=False)
    loaded_n, loaded_cols = load_neutralizer_table(neutralizer_path=nan_n_pq, neutralizer_cols=("f0",))
    assert loaded_cols == ("f0",)
    assert float(loaded_n.loc[1, "f0"]) == 0.0

    const_p = base_p.assign(prediction=0.5)
    with pytest.raises(NeutralizationExecutionError, match="neutralization_output_non_finite"):
        neutralize_prediction_frame(predictions=const_p, neutralizers=base_n, neutralizer_cols=("f0",), proportion=0.5)

    # Unsupported CSV format, missing files, non-numeric neutralizer table, and no numeric cols.
    csv_path = tmp_path / "preds.csv"
    csv_path.write_text("era,id,prediction\n0001,a,0.1\n", encoding="utf-8")
    n_pq = tmp_path / "neuts.parquet"
    base_n.to_parquet(n_pq, index=False)
    p_pq = tmp_path / "preds.parquet"
    base_p.to_parquet(p_pq, index=False)

    with pytest.raises(NeutralizationValidationError, match="neutralization_predictions_format_unsupported"):
        neutralize_predictions_file(
            request=NeutralizePredictionsRequest(predictions_path=csv_path, neutralizer_path=n_pq)
        )
    with pytest.raises(NeutralizationValidationError, match="neutralization_output_format_unsupported"):
        neutralize_predictions_file(
            request=NeutralizePredictionsRequest(
                predictions_path=p_pq, neutralizer_path=n_pq, output_path=tmp_path / "out.csv"
            )
        )
    with pytest.raises(NeutralizationValidationError, match="neutralization_neutralizer_file_not_found"):
        load_neutralizer_table(neutralizer_path=tmp_path / "nope.parquet")

    non_num_pq = tmp_path / "non_num.parquet"
    pd.DataFrame({"era": ["0001", "0001"], "id": ["a", "b"], "tag": ["x", "y"]}).to_parquet(non_num_pq, index=False)
    with pytest.raises(NeutralizationValidationError, match="neutralization_neutralizer_columns_non_numeric"):
        load_neutralizer_table(neutralizer_path=non_num_pq, neutralizer_cols=("tag",))
    with pytest.raises(NeutralizationValidationError, match="neutralization_neutralizer_columns_missing_numeric"):
        load_neutralizer_table(neutralizer_path=non_num_pq)

    # Auto-selection excludes hardcoded target/prediction metadata columns (broader feature_* policy pinned in FN6).
    auto_pq = tmp_path / "auto.parquet"
    pd.DataFrame(
        {
            "era": ["0001", "0001"],
            "id": ["a", "b"],
            "prediction": [0.1, 0.9],
            "target": [0.0, 1.0],
            "target_ender_20": [0.25, 0.75],
            "target_cyrus_20": [0.5, 0.5],
            "feature_keep": [1.0, 2.0],
        }
    ).to_parquet(auto_pq, index=False)
    _, selected = load_neutralizer_table(neutralizer_path=auto_pq)
    assert selected == ("feature_keep",)

    # Oracle auto-selection contract selects only numeric `feature_*` columns
    # (excluding targets, labels, future returns, folds, and metadata).
    oracle_cols = oracle_select_neutralizer_columns(
        [
            "era",
            "id",
            "prediction",
            "target",
            "target_ender_20",
            "target_ender_60",
            "target_jupiter_60",
            "label",
            "future_return",
            "cv_fold",
            "tag",
            "feature_country",
            "feature_0",
        ],
        [False, False, True, True, True, True, True, True, True, True, False, False, True],
    )
    assert oracle_cols == ("feature_0",)

    # resolve_run_predictions_path precedence & failure modes.
    store = tmp_path / ".numereng"
    with pytest.raises(NeutralizationValidationError, match="neutralization_run_not_found"):
        neutralize_run_predictions(run_id="missing-run", neutralizer_path=n_pq, store_root=store)

    rdir = store / "runs" / "r_prec"
    pdir = rdir / "artifacts" / "predictions"
    pdir.mkdir(parents=True)
    # Malformed run.json falls back to directory candidates: live > predictions > val > unique generic.
    (rdir / "run.json").write_text("{broken json", encoding="utf-8")
    base_p.to_parquet(pdir / "val_predictions.parquet", index=False)
    assert fn_io.resolve_run_predictions_path(store_root=store, run_id="r_prec").name == "val_predictions.parquet"
    base_p.to_parquet(pdir / "live_predictions.parquet", index=False)
    assert fn_io.resolve_run_predictions_path(store_root=store, run_id="r_prec").name == "live_predictions.parquet"

    # Ambiguous generic parquets without manifest must fail.
    r_ambig = store / "runs" / "r_ambig" / "artifacts" / "predictions"
    r_ambig.mkdir(parents=True)
    base_p.to_parquet(r_ambig / "a.parquet", index=False)
    base_p.to_parquet(r_ambig / "b.parquet", index=False)
    with pytest.raises(ValueError, match="neutralization_run_predictions_not_found"):
        fn_io.resolve_run_predictions_path(store_root=store, run_id="r_ambig")

    # Manifest pointing to a file wins over candidate scan.
    (rdir / "run.json").write_text(
        json.dumps({"artifacts": {"predictions": "artifacts/predictions/val_predictions.parquet"}}),
        encoding="utf-8",
    )
    assert fn_io.resolve_run_predictions_path(store_root=store, run_id="r_prec").name == "val_predictions.parquet"


def test_benchmark_history_error_and_discovery_contracts(tmp_path: Path) -> None:
    """Validation, alignment, schema, and chronological path-discovery contracts in benchmark.py."""
    vdir = tmp_path / "datasets" / "v6.0"
    vdir.mkdir(parents=True)
    tpath = vdir / "train_benchmark_models.parquet"
    vpath = vdir / "validation_benchmark_models.parquet"
    pd.DataFrame(
        {"date": ["2024-01-05"] * 3, "numerai_ticker": ["T1", "T2", "T3"], "lgbm_jupiter_60": [0.1, 0.5, 0.9]}
    ).to_parquet(tpath, index=False)
    pd.DataFrame(
        {"date": ["2024-01-12"] * 3, "numerai_ticker": ["T1", "T2", "T3"], "lgbm_jupiter_60": [0.2, 0.6, 0.8]}
    ).to_parquet(vpath, index=False)

    found = benchmark_paths(tmp_path / "datasets", "v6.0")
    assert [p.name for p in found] == ["train_benchmark_models.parquet", "validation_benchmark_models.parquet"]

    base_p = pd.DataFrame(
        {"date": ["2024-01-05"] * 3, "numerai_ticker": ["T1", "T2", "T3"], "prediction": [0.2, 0.7, 0.4]}
    )

    # Missing identity columns / null keys / duplicate keys in predictions.
    with pytest.raises(TrainingDataError, match="unity_identity_columns_missing"):
        neutralize_benchmark_history(base_p.drop(columns=["date"]), benchmark_paths=found, proportion=1.0)
    with pytest.raises(TrainingDataError, match="unity_identity_null_or_duplicate"):
        neutralize_benchmark_history(
            pd.concat([base_p, base_p.iloc[:1]], ignore_index=True), benchmark_paths=found, proportion=1.0
        )

    # Missing benchmark date and empty benchmark_paths.
    with pytest.raises(ValueError, match="serving_live_benchmark_models_missing"):
        neutralize_benchmark_history(base_p.assign(date="2024-02-02"), benchmark_paths=found, proportion=1.0)
    with pytest.raises(ValueError, match="serving_live_benchmark_models_missing"):
        neutralize_benchmark_history(base_p, benchmark_paths=(), proportion=1.0)

    # Strict 1-to-1 ticker universe mismatch (missing ticker in predictions OR extra ticker in predictions).
    with pytest.raises(ValueError, match="serving_unity_benchmark_universe_mismatch"):
        neutralize_benchmark_history(base_p.iloc[:2], benchmark_paths=found, proportion=1.0)
    extra_p = pd.concat(
        [base_p, pd.DataFrame({"date": ["2024-01-05"], "numerai_ticker": ["T4"], "prediction": [0.3]})],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="serving_unity_benchmark_universe_mismatch"):
        neutralize_benchmark_history(extra_p, benchmark_paths=found, proportion=1.0)

    # Duplicate tickers in benchmark parquet.
    dup_b = tmp_path / "dup_bench.parquet"
    pd.DataFrame(
        {"date": ["2024-01-05"] * 3, "numerai_ticker": ["T1", "T1", "T3"], "lgbm_jupiter_60": [0.1, 0.2, 0.3]}
    ).to_parquet(dup_b, index=False)
    with pytest.raises(TrainingDataError, match="unity_identity_null_or_duplicate"):
        neutralize_benchmark_history(base_p, benchmark_paths=(dup_b,), proportion=1.0)

    # Non-finite benchmark, non-finite prediction, constant prediction, and invalid proportion.
    inf_b = tmp_path / "inf_bench.parquet"
    pd.DataFrame(
        {"date": ["2024-01-05"] * 3, "numerai_ticker": ["T1", "T2", "T3"], "lgbm_jupiter_60": [0.1, np.inf, 0.9]}
    ).to_parquet(inf_b, index=False)
    with pytest.raises(ValueError, match="serving_live_benchmark_nonfinite"):
        neutralize_benchmark_history(base_p, benchmark_paths=(inf_b,), proportion=1.0)

    for bad_val in (np.nan, np.inf, -np.inf):
        bad_p = base_p.copy()
        bad_p.loc[0, "prediction"] = bad_val
        with pytest.raises(ValueError, match="serving_neutralization_nonfinite_input"):
            neutralize_benchmark_history(bad_p, benchmark_paths=found, proportion=1.0)

    with pytest.raises(ValueError, match="serving_neutralization_constant_prediction"):
        neutralize_benchmark_history(base_p.assign(prediction=0.5), benchmark_paths=found, proportion=1.0)

    for bad_prop in (-0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="prediction_neutralization_proportion_invalid"):
            neutralize_benchmark_history(base_p, benchmark_paths=found, proportion=bad_prop)

    # ensure_benchmark_paths rejects benchmark parquet missing lgbm_jupiter_60.
    bad_schema_root = tmp_path / "bad_datasets"
    bad_vdir = bad_schema_root / "v6.0"
    bad_vdir.mkdir(parents=True)
    pd.DataFrame({"date": ["2024-01-05"], "numerai_ticker": ["T1"], "wrong_col": [0.1]}).to_parquet(
        bad_vdir / "train_benchmark_models.parquet", index=False
    )
    pd.DataFrame({"date": ["2024-01-12"], "numerai_ticker": ["T1"], "lgbm_jupiter_60": [0.2]}).to_parquet(
        bad_vdir / "validation_benchmark_models.parquet", index=False
    )

    class _NoDownloadClient:
        def download_dataset(self, filename: str, *, dest_path: str | None = None, round_num: int | None = None) -> str:
            raise AssertionError(f"unexpected download: {filename}")

    with pytest.raises(TrainingDataError, match="prediction_neutralization_benchmark_schema_invalid"):
        ensure_benchmark_paths(client=_NoDownloadClient(), data_root=bad_schema_root, data_version="v6.0")


# --------------------------------------------------------------------------- #
# Confirmed Stage 1 source defects (strict xfail pins for Stage 2)
# --------------------------------------------------------------------------- #


def test_xfail_service_rejects_nonfinite_inf_predictions() -> None:
    preds = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": [0.1, np.inf, 0.3, 0.4]})
    neuts = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "f0": [1.0, 2.0, 3.0, 4.0]})
    raised = False
    try:
        neutralize_prediction_frame(
            predictions=preds, neutralizers=neuts, neutralizer_cols=("f0",), proportion=0.5, mode="era"
        )
    except NeutralizationDataError:
        raised = True
    assert raised, "expected NeutralizationDataError for +inf prediction input"


def test_xfail_service_rejects_nonfinite_inf_neutralizers() -> None:
    preds = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": [0.1, 0.2, 0.3, 0.4]})
    neuts = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "f0": [1.0, -np.inf, 3.0, 4.0]})
    raised = False
    try:
        neutralize_prediction_frame(
            predictions=preds, neutralizers=neuts, neutralizer_cols=("f0",), proportion=0.5, mode="era"
        )
    except NeutralizationDataError:
        raised = True
    assert raised, "expected NeutralizationDataError for -inf neutralizer input"


def test_xfail_service_handles_overlapping_neutralizer_column_in_predictions() -> None:
    combined = pd.DataFrame(
        {
            "era": ["0001"] * 4,
            "id": ["a", "b", "c", "d"],
            "prediction": [1.0, 5.0, 2.0, 7.0],
            "f0": [0.0, 1.0, 0.0, 1.0],
        }
    )
    out = neutralize_prediction_frame(
        predictions=combined,
        neutralizers=combined,
        neutralizer_cols=("f0",),
        proportion=1.0,
        mode="era",
        rank_output=False,
    )
    np.testing.assert_allclose(out["prediction"].to_numpy(), [-0.5, -1.0, 0.5, 1.0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["f0"].to_numpy(), [0.0, 1.0, 0.0, 1.0])


def test_xfail_service_rejects_null_era_join_keys() -> None:
    preds = pd.DataFrame(
        {"era": ["0001", "0001", None, "0001"], "id": ["a", "b", "c", "d"], "prediction": [1, 2, 3, 4]}
    )
    for neut_eras in (["0001", "0001", None, "0001"], ["0001", "0001", "None", "0001"]):
        neuts = pd.DataFrame({"era": neut_eras, "id": ["a", "b", "c", "d"], "f0": [1.0, 2.0, 3.0, 4.0]})
        raised = False
        try:
            neutralize_prediction_frame(
                predictions=preds, neutralizers=neuts, neutralizer_cols=("f0",), proportion=0.5, mode="era"
            )
        except NeutralizationError:
            raised = True
        assert raised, f"expected NeutralizationError for null era join keys (neut_eras={neut_eras!r})"


def test_xfail_service_rejects_null_id_join_keys() -> None:
    preds_null = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", None, "d"], "prediction": [1.0, 2.0, 3.0, 4.0]})
    for neut_ids in (["a", "b", None, "d"], ["a", "b", "None", "d"]):
        neuts = pd.DataFrame({"era": ["0001"] * 4, "id": neut_ids, "f0": [1.0, 2.0, 3.0, 4.0]})
        raised = False
        try:
            neutralize_prediction_frame(
                predictions=preds_null, neutralizers=neuts, neutralizer_cols=("f0",), proportion=0.5, mode="era"
            )
        except NeutralizationError:
            raised = True
        assert raised, f"expected NeutralizationError for null id join keys (neut_ids={neut_ids!r})"

    # Also reject null id on the neutralizer table side even when predictions have literal "None".
    preds_lit = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "None", "d"], "prediction": [1.0, 2.0, 3.0, 4.0]})
    neuts_null = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", None, "d"], "f0": [1.0, 2.0, 3.0, 4.0]})
    raised_neut = False
    try:
        neutralize_prediction_frame(
            predictions=preds_lit, neutralizers=neuts_null, neutralizer_cols=("f0",), proportion=0.5, mode="era"
        )
    except NeutralizationError:
        raised_neut = True
    assert raised_neut, "expected NeutralizationError for null id in neutralizers"


def test_xfail_service_exact_span_rank_output_is_constant_and_row_order_invariant() -> None:
    # Exact binary float64 inputs: y = 1.5*f1 - 0.75*f2 + 0.25 lies strictly in span([f1, f2, 1]).
    f1 = np.array([0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875], dtype=np.float64)
    f2 = np.array([0.5, 0.25, 0.75, 0.125, 0.875, 0.0, 0.625, 0.375], dtype=np.float64)
    y = 1.5 * f1 - 0.75 * f2 + 0.25
    ids = [f"i{k}" for k in range(8)]
    preds = pd.DataFrame({"era": ["0001"] * 8, "id": ids, "prediction": y})
    neuts = pd.DataFrame({"era": ["0001"] * 8, "id": ids, "f1": f1, "f2": f2})

    expected = oracle_neutralize_grouped(
        y, np.column_stack([f1, f2]), ["0001"] * 8, proportion=1.0, mode="era", rank_output=True, snap_exact_zero=True
    )
    np.testing.assert_allclose(expected, np.full(8, 4.5 / 8.0), rtol=0, atol=1e-12)

    got_fwd = neutralize_prediction_frame(
        predictions=preds,
        neutralizers=neuts,
        neutralizer_cols=("f1", "f2"),
        proportion=1.0,
        mode="era",
        rank_output=True,
    )
    got_rev = neutralize_prediction_frame(
        predictions=preds.iloc[::-1].reset_index(drop=True),
        neutralizers=neuts.iloc[::-1].reset_index(drop=True),
        neutralizer_cols=("f1", "f2"),
        proportion=1.0,
        mode="era",
        rank_output=True,
    )
    np.testing.assert_allclose(got_fwd["prediction"].to_numpy(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        got_rev.set_index("id").loc[ids, "prediction"].to_numpy(), expected, rtol=1e-12, atol=1e-12
    )


def test_service_preserves_genuine_small_residual_ranks_without_over_zeroing() -> None:
    """Genuine O(2**-40) residual orthogonal to span([x, 1]) keeps exact ranks [0.5, 0.75, 0.25, 1.0].

    Positive guard beside FN4: proves Stage 2 cannot pass FN4 with a blanket `abs(resid) < 1e-10`
    zeroing hack, and verifies `_oracle.py` never collapses genuine small residuals either.
    """
    x = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    delta = (2.0**-40) * np.array([-1.0, 1.0, -2.0, 2.0], dtype=np.float64)
    y = x + delta
    ids = ["a", "b", "c", "d"]
    expected_ranks = np.array([0.5, 0.75, 0.25, 1.0], dtype=np.float64)
    preds = pd.DataFrame({"era": ["0001"] * 4, "id": ids, "prediction": y})
    neuts = pd.DataFrame({"era": ["0001"] * 4, "id": ids, "f0": x})

    for snap in (False, True):
        ref_raw = oracle_svd_neutralize(y, x, proportion=1.0, snap_exact_zero=snap)
        np.testing.assert_allclose(ref_raw, delta, rtol=1e-3, atol=1e-15)
        for mode in ("era", "global"):
            ref_ranks = oracle_neutralize_grouped(
                y, x, ["0001"] * 4, proportion=1.0, mode=mode, rank_output=True, snap_exact_zero=snap
            )
            np.testing.assert_allclose(ref_ranks, expected_ranks, rtol=0, atol=1e-12)

    for mode in ("era", "global"):
        got_fwd = neutralize_prediction_frame(
            predictions=preds,
            neutralizers=neuts,
            neutralizer_cols=("f0",),
            proportion=1.0,
            mode=mode,  # type: ignore[arg-type]
            rank_output=True,
        )
        got_rev = neutralize_prediction_frame(
            predictions=preds.iloc[::-1].reset_index(drop=True),
            neutralizers=neuts.iloc[::-1].reset_index(drop=True),
            neutralizer_cols=("f0",),
            proportion=1.0,
            mode=mode,  # type: ignore[arg-type]
            rank_output=True,
        )
        np.testing.assert_allclose(got_fwd["prediction"].to_numpy(), expected_ranks, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            got_rev.set_index("id").loc[ids, "prediction"].to_numpy(), expected_ranks, rtol=0, atol=1e-12
        )


def test_service_preserves_tiny_distinct_residuals_without_false_tie_collapse() -> None:
    """Genuine O(2**-45) distinct residuals beside O(1) entries keep exact ranks [0.75, 0.5, 1.0, 0.25].

    Positive guard beside FN4b: proves neither `_oracle.py` nor Stage 2 can pass FN4b with a loose
    floating-point tie-collapse tolerance (`tie_tol ~ rel_floor * y_norm`).
    """
    x = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    y = np.array([2.0**-45, -(2.0**-45), 1.0, -1.0], dtype=np.float64)
    ids = ["a", "b", "c", "d"]
    expected_ranks = np.array([0.75, 0.5, 1.0, 0.25], dtype=np.float64)
    preds = pd.DataFrame({"era": ["0001"] * 4, "id": ids, "prediction": y})
    neuts = pd.DataFrame({"era": ["0001"] * 4, "id": ids, "f0": x})

    for snap in (False, True):
        for mode in ("era", "global"):
            ref_ranks = oracle_neutralize_grouped(
                y, x, ["0001"] * 4, proportion=1.0, mode=mode, rank_output=True, snap_exact_zero=snap
            )
            np.testing.assert_allclose(ref_ranks, expected_ranks, rtol=0, atol=1e-12)

    for mode in ("era", "global"):
        got = neutralize_prediction_frame(
            predictions=preds,
            neutralizers=neuts,
            neutralizer_cols=("f0",),
            proportion=1.0,
            mode=mode,  # type: ignore[arg-type]
            rank_output=True,
        )
        np.testing.assert_allclose(got["prediction"].to_numpy(), expected_ranks, rtol=0, atol=1e-12)

    # Also verify exact tie logic introduces zero false collapses on continuous multi-feature residuals.
    rng = np.random.default_rng(24006)
    x_cont = rng.normal(size=(250, 20))
    x_cont[:, -1] = 2.0 * x_cont[:, 0]  # rank-deficient collinear column
    y_cont = rng.normal(size=250)
    r_exact_ties = oracle_neutralize_grouped(
        y_cont, x_cont, ["0001"] * 250, proportion=0.5, mode="era", rank_output=True, collapse_ties=True
    )
    r_raw = oracle_neutralize_grouped(
        y_cont, x_cont, ["0001"] * 250, proportion=0.5, mode="era", rank_output=True, collapse_ties=False
    )
    np.testing.assert_array_equal(r_exact_ties, r_raw)


def test_xfail_service_nonzero_residual_ties_rank_output_is_order_invariant() -> None:
    x1 = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    x2 = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    y = np.array([0.5, -2.5, 5.5, 4.5], dtype=np.float64)
    x_mat = np.column_stack([x1, x2, 2.0 * x1 - 3.0 * x2, np.full(4, 7.0)])
    ids = ["a", "b", "c", "d"]
    perm = [0, 1, 3, 2]
    expected = np.array([0.875, 0.375, 0.375, 0.875], dtype=np.float64)

    oracle_fwd = oracle_neutralize_grouped(y, x_mat, ["0001"] * 4, proportion=1.0, mode="era", rank_output=True)
    oracle_swp = oracle_neutralize_grouped(
        y[perm], x_mat[perm], ["0001"] * 4, proportion=1.0, mode="era", rank_output=True
    )[perm]
    np.testing.assert_allclose(oracle_fwd, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(oracle_swp, expected, rtol=0, atol=1e-12)

    preds = pd.DataFrame({"era": ["0001"] * 4, "id": ids, "prediction": y})
    neuts = pd.DataFrame(
        {
            "era": ["0001"] * 4,
            "id": ids,
            "x1": x1,
            "x2": x2,
            "x3_collinear": 2.0 * x1 - 3.0 * x2,
            "x4_const": np.full(4, 7.0),
        }
    )
    cols = ("x1", "x2", "x3_collinear", "x4_const")
    got_fwd = neutralize_prediction_frame(
        predictions=preds, neutralizers=neuts, neutralizer_cols=cols, proportion=1.0, mode="era", rank_output=True
    )["prediction"].to_numpy()
    got_swp = (
        neutralize_prediction_frame(
            predictions=preds.iloc[perm].reset_index(drop=True),
            neutralizers=neuts.iloc[perm].reset_index(drop=True),
            neutralizer_cols=cols,
            proportion=1.0,
            mode="era",
            rank_output=True,
        )
        .set_index("id")
        .loc[ids, "prediction"]
        .to_numpy()
    )
    np.testing.assert_allclose(got_fwd, got_swp, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got_fwd, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got_swp, expected, rtol=1e-12, atol=1e-12)


def test_xfail_service_non_numeric_neutralizer_raises_typed_neutralization_error() -> None:
    preds = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "prediction": [0.1, 0.2, 0.3, 0.4]})
    neuts = pd.DataFrame({"era": ["0001"] * 4, "id": ["a", "b", "c", "d"], "f0": ["x", "y", "z", "w"]})
    with pytest.raises(NeutralizationError):
        neutralize_prediction_frame(
            predictions=preds, neutralizers=neuts, neutralizer_cols=("f0",), proportion=0.5, mode="era"
        )


def test_xfail_service_auto_selection_selects_only_numeric_feature_columns(tmp_path: Path) -> None:
    # feature_0 = [3, 0, 0, 1], y = [1.5, 0.5, 2.5, 3.5] -> neutralizing only against feature_0 gives
    # residual [-0.5, -1.5, 0.5, 1.5] with ranks [0.5, 0.25, 0.75, 1.0], regardless of targets/labels/folds.
    ids = ["a", "b", "c", "d"]
    f0 = np.array([3.0, 0.0, 0.0, 1.0], dtype=np.float64)
    y = np.array([1.5, 0.5, 2.5, 3.5], dtype=np.float64)
    expected_ranks = oracle_neutralize_grouped(y, f0, ["0001"] * 4, proportion=1.0, mode="era", rank_output=True)
    np.testing.assert_allclose(expected_ranks, [0.5, 0.25, 0.75, 1.0], rtol=0, atol=1e-12)

    preds_pq = tmp_path / "preds.parquet"
    neuts_base_pq = tmp_path / "neuts_base.parquet"
    pd.DataFrame({"era": ["0001"] * 4, "id": ids, "prediction": y}).to_parquet(preds_pq, index=False)

    base_neuts = pd.DataFrame(
        {
            "era": ["0001"] * 4,
            "id": ids,
            "feature_0": f0,
            "target_ender_60": [0.5, 0.5, 0.5, 0.5],
            "target_jupiter_60": [0.5, 0.5, 0.5, 0.5],
            "label": [0.5, 0.5, 0.5, 0.5],
            "future_return": [0.5, 0.5, 0.5, 0.5],
            "cv_fold": [0, 0, 0, 0],
        }
    )
    base_neuts.to_parquet(neuts_base_pq, index=False)

    expected_cols = oracle_select_neutralizer_columns(
        list(base_neuts.columns), [bool(pd.api.types.is_numeric_dtype(base_neuts[c])) for c in base_neuts.columns]
    )
    assert expected_cols == ("feature_0",)

    res_base = neutralize_predictions_file(
        request=NeutralizePredictionsRequest(
            predictions_path=preds_pq,
            neutralizer_path=neuts_base_pq,
            output_path=tmp_path / "out_base.parquet",
            proportion=1.0,
            mode="era",
            neutralizer_cols=None,
            rank_output=True,
        )
    )
    ranks_base = pd.read_parquet(res_base.output_path)["prediction"].to_numpy()
    np.testing.assert_allclose(ranks_base, expected_ranks, rtol=1e-12, atol=1e-12)
    assert res_base.neutralizer_cols == expected_cols

    # Perturbing any non-feature label/return/fold column must NOT alter selected columns or ranks.
    for leak_col, leak_vals in (
        ("target_ender_60", [1.0, 1.0, 0.0, 0.0]),
        ("label", [1.0, 1.0, 0.0, 0.0]),
        ("future_return", [1.0, 1.0, 0.0, 0.0]),
        ("cv_fold", [1, 1, 0, 0]),
    ):
        pert_pq = tmp_path / f"neuts_pert_{leak_col}.parquet"
        base_neuts.assign(**{leak_col: leak_vals}).to_parquet(pert_pq, index=False)
        res_pert = neutralize_predictions_file(
            request=NeutralizePredictionsRequest(
                predictions_path=preds_pq,
                neutralizer_path=pert_pq,
                output_path=tmp_path / f"out_pert_{leak_col}.parquet",
                proportion=1.0,
                mode="era",
                neutralizer_cols=None,
                rank_output=True,
            )
        )
        ranks_pert = pd.read_parquet(res_pert.output_path)["prediction"].to_numpy()
        assert res_pert.neutralizer_cols == expected_cols
        np.testing.assert_allclose(ranks_pert, expected_ranks, rtol=1e-12, atol=1e-12)


def test_xfail_benchmark_history_supports_dated_multiindex(tmp_path: Path) -> None:
    bpath = tmp_path / "train_benchmark_models.parquet"
    pd.DataFrame(
        {
            "date": ["2024-01-05"] * 4,
            "numerai_ticker": ["T1", "T2", "T3", "T4"],
            "lgbm_jupiter_60": [0.0, 1.0, 0.0, 1.0],
        }
    ).to_parquet(bpath, index=False)
    preds = pd.DataFrame(
        {"date": ["2024-01-05"] * 4, "numerai_ticker": ["T1", "T2", "T3", "T4"], "prediction": [1.0, 5.0, 2.0, 7.0]}
    ).set_index(["date", "numerai_ticker"])
    out = neutralize_benchmark_history(preds, benchmark_paths=(bpath,), proportion=1.0)
    np.testing.assert_allclose(out["prediction"].to_numpy(), [-0.5, -1.0, 0.5, 1.0], rtol=1e-12, atol=1e-12)


def test_xfail_benchmark_history_ignores_unused_categorical_dates(tmp_path: Path) -> None:
    bpath = tmp_path / "train_benchmark_models.parquet"
    pd.DataFrame(
        {
            "date": ["2024-01-05"] * 4,
            "numerai_ticker": ["T1", "T2", "T3", "T4"],
            "lgbm_jupiter_60": [0.0, 1.0, 0.0, 1.0],
        }
    ).to_parquet(bpath, index=False)
    preds = pd.DataFrame(
        {
            "date": pd.Categorical(["2024-01-05"] * 4, categories=["2024-01-05", "2024-01-12"]),
            "numerai_ticker": ["T1", "T2", "T3", "T4"],
            "prediction": [1.0, 5.0, 2.0, 7.0],
        }
    )
    out = neutralize_benchmark_history(preds, benchmark_paths=(bpath,), proportion=1.0)
    np.testing.assert_allclose(out["prediction"].to_numpy(), [-0.5, -1.0, 0.5, 1.0], rtol=1e-12, atol=1e-12)


def test_xfail_benchmark_history_validates_proportion_on_empty_frame(tmp_path: Path) -> None:
    bpath = tmp_path / "train_benchmark_models.parquet"
    pd.DataFrame({"date": ["2024-01-05"], "numerai_ticker": ["T1"], "lgbm_jupiter_60": [0.1]}).to_parquet(
        bpath, index=False
    )
    empty = pd.DataFrame(
        {
            "date": pd.Series([], dtype="object"),
            "numerai_ticker": pd.Series([], dtype="object"),
            "prediction": pd.Series([], dtype="float64"),
        }
    )
    raised = False
    try:
        neutralize_benchmark_history(empty, benchmark_paths=(bpath,), proportion=5.0)
    except ValueError:
        raised = True
    assert raised, "expected ValueError for invalid proportion on empty predictions frame"
