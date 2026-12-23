"""First-principles invariants for Unity neutral_churn, alternate entry points, and benchmark population filtering.

Existing Unity invariant fixtures draw tickers from a 1.6x pool (~62.5% overlap < 80% churn
overlap floor), so `neutral_churn` was previously never emitted. This module exercises realistic
high-overlap universes against an independent SciPy/SVD oracle and closed-form identities.

USAGE: uv run pytest tests/invariants/unity_scoring/test_neutral_churn.py -q
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from numereng.features.holdout import EraFilter
from numereng.features.scoring.metrics import score_prediction_file_with_details
from numereng.features.scoring.unity import summarize_unity_scores
from numereng.features.scoring.unity_artifacts import run_unity_scoring
from numereng.features.scoring.unity_population import filter_unity_benchmark_dates
from numereng.features.training.errors import TrainingDataError, TrainingError

from ._oracle import rank_gauss, residualize
from ._synth import JUPITER60, UnitySpec, generate_blocks, write_unity_dataset
from .conftest import score, series_dict, unity_request

# --------------------------------------------------------------------------- #
# Independent float64 neutral_churn oracle (no numerai_tools)
# --------------------------------------------------------------------------- #


def _oracle_neutral_churn(blocks: list) -> dict[str, float]:
    """True full-universe prediction-and-neutralizer-only neutral_churn (never filtered by label maturity)."""
    history: deque[dict[str, float]] = deque(maxlen=5)
    out: dict[str, float] = {}
    for block in blocks:
        if block.prediction is None or len(block.tickers) < 2:
            continue
        tickers = [str(t) for t in block.tickers]
        resid = residualize(rank_gauss(block.prediction), block.neutralizers)
        current = dict(zip(tickers, resid.tolist(), strict=True))
        comparisons: list[float] = []
        for prev in history:
            shared = sorted(set(current) & set(prev))
            if len(shared) < 0.8 * len(current) or len(shared) < 0.8 * len(prev):
                continue
            a = np.array([current[t] for t in shared], dtype=np.float64)
            b = np.array([prev[t] for t in shared], dtype=np.float64)
            if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
                continue
            rho = float(stats.spearmanr(a, b).statistic)
            comparisons.append(1.0 - rho)
        if comparisons:
            out[block.date] = float(np.mean(comparisons))
        history.append(current)
    return out


def _oracle_churn_penalty(mean_churn: float, threshold: float = 0.1, scaling: float = 10.0) -> float:
    clamped = min(2.0, max(0.0, mean_churn))
    if clamped <= threshold:
        return 1.0
    decay = math.exp(-scaling * (clamped - threshold))
    return 2.0 * decay / (1.0 + decay)


def _high_overlap_blocks(seed: int, n_dates: int, rows: int = 340, *, rank: int | None = 30) -> list:
    spec = UnitySpec(seed=seed, n_dates=n_dates, rows=rows, lead_dates=0, neutralizer_rank=rank, meta=True)
    blocks = generate_blocks(spec)
    rng = np.random.default_rng(seed + 999)
    # 95% persistent universe + 5% rotating tickers per date (well above 80% churn overlap floor).
    core = np.array([f"CORE_{i:04d}" for i in range(int(rows * 0.95))], dtype=object)
    extra_pool = np.array([f"ROT_{i:04d}" for i in range(rows)], dtype=object)
    n_rot = rows - len(core)
    for block in blocks:
        rot = rng.choice(extra_pool, size=n_rot, replace=False)
        block.tickers = np.sort(np.concatenate([core, rot]))
    return blocks


# --------------------------------------------------------------------------- #
# Closed-form identities and independent oracle parity
# --------------------------------------------------------------------------- #


def test_neutral_churn_closed_forms_identical_and_alternating_sliding_window(tmp_path: Path) -> None:
    """Identical neutralized signals give 0.0 churn; alternating +/- signals trace the exact 5-date window."""
    spec = UnitySpec(seed=201, n_dates=7, rows=340, lead_dates=0, neutralizer_rank=20)
    shared_tickers = np.array([f"T{i:04d}" for i in range(340)], dtype=object)

    ident_blocks = generate_blocks(spec)
    for block in ident_blocks:
        block.tickers = shared_tickers.copy()
        block.prediction = ident_blocks[0].prediction.copy()
        block.neutralizers = ident_blocks[0].neutralizers.copy()
    ident_data = write_unity_dataset(tmp_path / "ident", spec, blocks=ident_blocks)
    ident_sum, ident_prov, ident_series = score(ident_data)
    ident_vals = series_dict(ident_series)["neutral_churn"]
    assert list(ident_vals) == ident_data.scored_dates[1:]
    assert all(abs(v) < 1e-10 for v in ident_vals.values())
    row = ident_sum["neutral_churn"].loc["prediction"]
    assert abs(float(row["mean"])) < 1e-10
    assert float(row["share_above_threshold"]) == 0.0
    assert float(row["payout_retained"]) == 1.0
    assert int(row["n_dates"]) == 6
    assert "neutral_churn" in ident_prov["metric_semantics"]

    # Alternating +p / -p: date k compares against up to 5 prior dates:
    # k=1: [2]=2.0, k=2: [0,2]=1.0, k=3: [2,0,2]=4/3, k=4: [0,2,0,2]=1.0, k=5: [2,0,2,0,2]=1.2, k=6: [2,0,2,0,2]=1.2.
    alt_blocks = generate_blocks(spec)
    for idx, block in enumerate(alt_blocks):
        block.tickers = shared_tickers.copy()
        block.neutralizers = alt_blocks[0].neutralizers.copy()
        block.prediction = alt_blocks[0].prediction.copy() if idx % 2 == 0 else -alt_blocks[0].prediction.copy()
    alt_data = write_unity_dataset(tmp_path / "alt", spec, blocks=alt_blocks)
    alt_sum, _, alt_series = score(alt_data)
    alt_vals = [series_dict(alt_series)["neutral_churn"][d] for d in alt_data.scored_dates[1:]]
    expected_alt = [2.0, 1.0, 4.0 / 3.0, 1.0, 1.2, 1.2]
    np.testing.assert_allclose(alt_vals, expected_alt, rtol=1e-10, atol=1e-10)
    expected_mean = float(np.mean(expected_alt))
    alt_row = alt_sum["neutral_churn"].loc["prediction"]
    assert float(alt_row["mean"]) == pytest.approx(expected_mean, rel=1e-10, abs=1e-10)
    assert float(alt_row["max"]) == pytest.approx(2.0, rel=1e-10, abs=1e-10)
    assert float(alt_row["share_above_threshold"]) == pytest.approx(1.0, abs=1e-12)
    assert float(alt_row["payout_retained"]) == pytest.approx(_oracle_churn_penalty(expected_mean), rel=1e-10)


def test_neutral_churn_matches_independent_oracle_and_has_zero_lookahead(tmp_path: Path) -> None:
    """High-overlap universe matches independent oracle, and perturbing date t affects only [t, t+5]."""
    blocks = _high_overlap_blocks(seed=202, n_dates=9, rows=350, rank=25)
    spec = UnitySpec(seed=202, n_dates=9, rows=350, lead_dates=0, neutralizer_rank=25, meta=True)
    base_data = write_unity_dataset(tmp_path / "base", spec, blocks=blocks)
    # Guard that predictions and neutralizers on disk have independently shuffled within-date ticker orders.
    d0 = base_data.scored_dates[0]
    p_d0 = pd.read_parquet(base_data.predictions_path)
    n_d0 = pd.read_parquet(base_data.version_root / "train_neutralizer.parquet")
    assert not np.array_equal(
        p_d0.loc[p_d0["date"] == d0, "numerai_ticker"].to_numpy(),
        n_d0.loc[n_d0["date"] == d0, "numerai_ticker"].to_numpy(),
    )
    summaries, _, series = score(base_data)
    got = series_dict(series)["neutral_churn"]
    expected = _oracle_neutral_churn(blocks)
    # Oracle must never depend on target label availability/maturity.
    masked_oracle_blocks = _high_overlap_blocks(seed=202, n_dates=9, rows=350, rank=25)
    masked_oracle_blocks[1].labels[JUPITER60][:70] = np.nan
    assert _oracle_neutral_churn(masked_oracle_blocks) == expected
    assert sorted(got) == sorted(expected)
    for date, ref in expected.items():
        assert got[date] == pytest.approx(ref, abs=1e-6, rel=1e-6)
    expected_mean = float(np.mean(list(expected.values())))
    row = summaries["neutral_churn"].loc["prediction"]
    assert float(row["mean"]) == pytest.approx(expected_mean, abs=1e-6, rel=1e-6)
    assert float(row["payout_retained"]) == pytest.approx(_oracle_churn_penalty(expected_mean), abs=1e-6, rel=1e-6)

    # Zero lookahead + exact 5-date causal horizon: perturb date index 2; dates <2 and >=8 must stay identical.
    pert_blocks = _high_overlap_blocks(seed=202, n_dates=9, rows=350, rank=25)
    pert_blocks[2].prediction = -pert_blocks[2].prediction.copy()
    pert_data = write_unity_dataset(tmp_path / "pert", spec, blocks=pert_blocks)
    _, _, pert_series = score(pert_data)
    pert_got = series_dict(pert_series)["neutral_churn"]
    dates = base_data.scored_dates
    assert pert_got[dates[1]] == got[dates[1]]  # strictly before perturbed date 2 (zero lookahead)
    assert pert_got[dates[8]] == got[dates[8]]  # 6 dates after date 2 (outside 5-date sliding window)
    for idx in range(2, 8):
        assert pert_got[dates[idx]] != pytest.approx(got[dates[idx]], abs=1e-6)


def test_neutral_churn_holdout_exclusion_and_200_vs_201_window_boundary(tmp_path: Path) -> None:
    """Excluded holdout dates cannot leak into visible neutral_churn; 200 dates -> 199 churn rows -> None last_200."""
    blocks = _high_overlap_blocks(seed=203, n_dates=7, rows=340, rank=25)
    spec = UnitySpec(seed=203, n_dates=7, rows=340, lead_dates=0, neutralizer_rank=25, meta=True)
    base_data = write_unity_dataset(tmp_path / "base", spec, blocks=blocks)
    hidden = frozenset(base_data.scored_dates[5:])
    era_filter = EraFilter("exclude", hidden, id_col="numerai_ticker")

    changed_blocks = _high_overlap_blocks(seed=203, n_dates=7, rows=340, rank=25)
    for b in changed_blocks[5:]:
        b.prediction = np.full_like(b.prediction, np.nan)
    changed_data = write_unity_dataset(tmp_path / "changed", spec, blocks=changed_blocks)

    left = score(base_data, era_filter=era_filter)
    right = score(changed_data, era_filter=era_filter)
    assert series_dict(left[2])["neutral_churn"] == series_dict(right[2])["neutral_churn"]
    assert set(series_dict(left[2])["neutral_churn"]).isdisjoint(hidden)

    # Exact 200 vs 201 scored-date boundary for neutral_churn_last_200_dates (date 0 has no prior date).
    for n_churn_rows in (199, 200):
        dates = [f"2020-{i // 28 + 1:02d}-{i % 28 + 1:02d}" for i in range(n_churn_rows)]
        frame = pd.DataFrame({"prediction": [0.2] * n_churn_rows}, index=pd.Index(dates, name="era"))
        summary = summarize_unity_scores({"neutral_churn": frame})
        tail = summary["neutral_churn_last_200_dates"].loc["prediction"]
        assert int(tail["n_dates"]) == n_churn_rows
        if n_churn_rows < 200:
            assert all(tail[k] is None for k in ("mean", "max", "share_above_threshold", "payout_retained"))
        else:
            expected_retained = 2.0 * math.exp(-1.0) / (1.0 + math.exp(-1.0))
            assert float(tail["mean"]) == pytest.approx(0.2, abs=1e-12)
            assert float(tail["payout_retained"]) == pytest.approx(expected_retained, rel=1e-12, abs=1e-12)


# --------------------------------------------------------------------------- #
# Alternate public Unity entry point and benchmark population filter
# --------------------------------------------------------------------------- #


def test_score_prediction_file_with_details_matches_direct_unity_scorer_and_rejects_fnc_only(tmp_path: Path) -> None:
    blocks = _high_overlap_blocks(seed=204, n_dates=5, rows=340, rank=25)
    spec = UnitySpec(seed=204, n_dates=5, rows=340, lead_dates=0, neutralizer_rank=25, meta=True)
    data = write_unity_dataset(tmp_path, spec, blocks=blocks)

    direct = score(data)
    via_details = score_prediction_file_with_details(
        predictions_path=data.predictions_path,
        pred_cols=["prediction"],
        target_col=JUPITER60,
        scoring_target_cols=[JUPITER60],
        data_version="v6.0",
        client=None,  # type: ignore[arg-type]
        meta_model_data_path=data.meta_path,
        data_root=data.data_root,
    )
    assert series_dict(via_details[2]) == series_dict(direct[2])
    assert sorted(via_details[0]) == sorted(direct[0])
    assert via_details[1]["population_sha256"] == direct[1]["population_sha256"]

    with pytest.raises(TrainingError, match="^unity_uses_ncorr_not_classic_fnc$"):
        score_prediction_file_with_details(
            predictions_path=data.predictions_path,
            pred_cols=["prediction"],
            target_col=JUPITER60,
            scoring_target_cols=[JUPITER60],
            data_version="v6.0",
            client=None,  # type: ignore[arg-type]
            data_root=data.data_root,
            fnc_only=True,
        )

    # Also verify run_unity_scoring persists neutral_churn columns into post_training_core_summary.
    res = run_unity_scoring(request=unity_request(data))
    core = res.artifacts.stage_frames["post_training_core_summary"]
    assert "neutral_churn_mean" in core.columns and "neutral_churn_payout_retained" in core.columns


def test_filter_unity_benchmark_dates_excludes_uncovered_and_rejects_partial_or_nonfinite(tmp_path: Path) -> None:
    spec = UnitySpec(seed=205, n_dates=4, rows=320, lead_dates=0, benchmark_missing=(1,), split_files=False)
    data = write_unity_dataset(tmp_path, spec)
    preds = pd.read_parquet(data.predictions_path)
    bench_path = data.version_root / "train_benchmark_models.parquet"

    filtered, cov = filter_unity_benchmark_dates(preds, paths=(bench_path,), column="lgbm_jupiter_60")
    missing_date = data.scored_dates[1]
    assert cov["excluded_eras"] == [missing_date]
    assert missing_date not in set(filtered["date"])
    assert len(filtered) == 3 * 320

    # Partial benchmark date must raise unity_benchmark_dated_universe_mismatch:<date>.
    bench_df = pd.read_parquet(bench_path)
    drop_idx = bench_df.index[bench_df["date"] == data.scored_dates[0]][0]
    partial_path = tmp_path / "partial_bench.parquet"
    bench_df.drop(index=drop_idx).to_parquet(partial_path, index=False)
    with pytest.raises(TrainingDataError, match=f"^unity_benchmark_dated_universe_mismatch:{data.scored_dates[0]}$"):
        filter_unity_benchmark_dates(preds, paths=(partial_path,), column="lgbm_jupiter_60")

    # Non-finite benchmark value must raise unity_benchmark_nonfinite:<date>.
    nan_df = bench_df.copy()
    nan_df.loc[drop_idx, "lgbm_jupiter_60"] = np.nan
    nan_path = tmp_path / "nan_bench.parquet"
    nan_df.to_parquet(nan_path, index=False)
    with pytest.raises(TrainingDataError, match=f"^unity_benchmark_nonfinite:{data.scored_dates[0]}$"):
        filter_unity_benchmark_dates(preds, paths=(nan_path,), column="lgbm_jupiter_60")


# --------------------------------------------------------------------------- #
# Confirmed Stage 1 defect — fixed in Stage 2 (strict regression pin)
# --------------------------------------------------------------------------- #


def test_xfail_neutral_churn_independent_of_target_label_maturity(tmp_path: Path) -> None:
    """Masking Jupiter60 labels to NaN must neither perturb nor drop neutral_churn."""
    spec = UnitySpec(seed=206, n_dates=4, rows=340, lead_dates=0, neutralizer_rank=25, meta=True)
    clean_blocks = _high_overlap_blocks(seed=206, n_dates=4, rows=340, rank=25)
    expected = _oracle_neutral_churn(clean_blocks)

    mismatches: list[str] = []
    for label_mask_count in (12, 70):
        blocks = _high_overlap_blocks(seed=206, n_dates=4, rows=340, rank=25)
        blocks[1].labels[JUPITER60][:label_mask_count] = np.nan
        data = write_unity_dataset(tmp_path / f"mask_{label_mask_count}", spec, blocks=blocks)
        _, _, series = score(data)
        got = series_dict(series).get("neutral_churn", {})
        if sorted(got) != sorted(expected):
            mismatches.append(f"mask={label_mask_count}: dates {sorted(got)} != {sorted(expected)}")
            continue
        for date, ref in expected.items():
            if not math.isclose(got[date], ref, rel_tol=1e-6, abs_tol=1e-6):
                mismatches.append(f"mask={label_mask_count} date={date}: got={got[date]:.6f} != ref={ref:.6f}")
    assert not mismatches, "; ".join(mismatches)


def test_neutral_churn_immature_date_full_universe_and_degenerate_skip(tmp_path: Path) -> None:
    """All-NaN Jupiter60 dates keep exact full-universe churn; degenerate immature dates skip without noise."""
    spec = UnitySpec(seed=207, n_dates=4, rows=340, lead_dates=0, neutralizer_rank=25, meta=True)
    clean_blocks = _high_overlap_blocks(seed=207, n_dates=4, rows=340, rank=25)
    expected = _oracle_neutral_churn(clean_blocks)

    # All-NaN Jupiter60 on an immature tail date (with null cv_fold) still emits exact neutral_churn
    # and never breaks scored_date_folds on target-scored dates.
    immature_blocks = _high_overlap_blocks(seed=207, n_dates=4, rows=340, rank=25)
    immature_blocks[-1].labels[JUPITER60][:] = np.nan
    for idx, block in enumerate(immature_blocks):
        block.cv_fold = idx % 2
    immature_data = write_unity_dataset(tmp_path / "immature_tail", spec, blocks=immature_blocks)
    pred_df = pd.read_parquet(immature_data.predictions_path)
    pred_df["cv_fold"] = pred_df["cv_fold"].astype("float64")
    pred_df.loc[pred_df["date"] == immature_blocks[-1].date, "cv_fold"] = np.nan
    pred_df.to_parquet(immature_data.predictions_path, index=False)

    res = run_unity_scoring(request=unity_request(immature_data))
    got_series = res.artifacts.stage_frames["run_metric_series"]
    churn_rows = got_series.loc[
        (got_series["metric_key"] == "neutral_churn") & (got_series["series_type"] == "per_era")
    ]
    got_churn = dict(zip(churn_rows["era"], churn_rows["value"], strict=True))
    assert sorted(got_churn) == sorted(expected)
    for date, ref in expected.items():
        assert got_churn[date] == pytest.approx(ref, rel=1e-6, abs=1e-6)
    assert set(res.artifacts.stage_frames["post_fold_per_era"]["era"]) == {b.date for b in immature_blocks[:-1]}

    # Exact-span prediction on an immature date skips neutral_churn cleanly instead of scoring ~1e-16 noise.
    span_blocks = _high_overlap_blocks(seed=207, n_dates=4, rows=340, rank=25)
    span_blocks[1].labels[JUPITER60][:] = np.nan
    ind = np.array([float(i % 2) for i in range(340)], dtype=np.float64)
    span_blocks[1].neutralizers[:, :] = 0.0
    span_blocks[1].neutralizers[:, 0] = ind.astype(np.float32)
    span_blocks[1].prediction = ind
    span_data = write_unity_dataset(tmp_path / "exact_span_immature", spec, blocks=span_blocks)
    _, _, span_series = score(span_data)
    span_churn = series_dict(span_series).get("neutral_churn", {})
    assert span_blocks[1].date not in span_churn
    assert span_blocks[2].date in span_churn and math.isfinite(span_churn[span_blocks[2].date])

    # Ill-conditioned orthogonal neutralizer must never discard a genuine 2**-24 residual in neutral_churn.
    p_hi = np.tile([0.0, 1.0], 160)
    q_hi = np.tile([-1.0, -2.0, 1.0, 2.0, -3.0, -4.0, 3.0, 4.0], 40)
    z_hi = np.tile(np.repeat([1.0, -1.0], 4), 40)
    a_hi = (0.25 + 0.5 * p_hi + (2.0**-24) * q_hi).astype(np.float32)
    b_hi = ((2.0**-19) * z_hi).astype(np.float32)
    y_hi = (0.5 - np.round(q_hi / 2.0) / 4.0).astype(np.float32)
    hi_spec = UnitySpec(seed=208, n_dates=2, rows=320, lead_dates=0, neutralizer_rank=2, meta=False)
    hi_blocks = generate_blocks(hi_spec)
    shared_tickers = np.array([f"HI_{i:04d}" for i in range(320)], dtype=object)
    for idx, blk in enumerate(hi_blocks):
        blk.tickers = shared_tickers.copy()
        blk.neutralizers[:, :] = 0.0
        blk.neutralizers[:, 0] = a_hi
        blk.neutralizers[:, 1] = b_hi
        blk.labels[JUPITER60] = y_hi.copy()
        blk.prediction = p_hi.copy() if idx == 0 else (1.0 - p_hi)
    hi_data = write_unity_dataset(tmp_path / "ill_cond_churn", hi_spec, blocks=hi_blocks)
    _, _, hi_series = score(hi_data)
    hi_churn = series_dict(hi_series).get("neutral_churn", {})
    assert hi_churn[hi_blocks[1].date] == pytest.approx(2.0, abs=1e-6, rel=1e-6)

    # Proven spectral tie at rcond cut must be skipped in neutral_churn (never score arbitrary eigenvectors).
    a_t = np.tile([-1.0, -1.0, 1.0, 1.0], 2)
    b_t = np.tile([-1.0, 1.0, -1.0, 1.0], 2)
    p_t = (a_t + 1.0) / 2.0
    x_t = (2.0**-19) * np.column_stack([1e6 * a_t * b_t, a_t, b_t])
    tie_spec = UnitySpec(seed=209, n_dates=2, rows=8, lead_dates=0, neutralizer_rank=3, meta=False)
    tie_blocks = generate_blocks(tie_spec)
    tie_tickers = np.array([f"TIE_{i:02d}" for i in range(8)], dtype=object)
    for idx, blk in enumerate(tie_blocks):
        blk.tickers = tie_tickers.copy()
        blk.neutralizers[:, :] = 0.0
        if idx == 1:
            blk.neutralizers[:, :3] = x_t.astype(np.float32)
            blk.labels[JUPITER60][:] = np.nan  # immature date so only neutral_churn runs on the spectral tie
        blk.prediction = p_t.copy()
    tie_data = write_unity_dataset(tmp_path / "spectral_tie_churn", tie_spec, blocks=tie_blocks)
    _, _, tie_series = score(tie_data)
    assert tie_blocks[1].date not in series_dict(tie_series).get("neutral_churn", {})


def test_unity_churn_exact_tie_on_rank_deficient_neutralizers_matches_lstsq(tmp_path: Path) -> None:
    """Rank-deficient neutralizers with exact residual ties must match np.linalg.lstsq churn (1.0)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from numereng.features.scoring.unity import score_unity_predictions

    vroot = tmp_path / "datasets" / "v6.0"
    vroot.mkdir(parents=True)
    dates = ["2024-01-05"] * 4 + ["2024-01-12"] * 4
    tickers = ["A", "B", "C", "D"] * 2
    preds = np.concatenate([np.arange(4.0), np.arange(4.0)])
    ys = np.concatenate([np.arange(4.0) / 3.0, np.arange(4.0) / 3.0])
    p_path = tmp_path / "preds.parquet"
    pq.write_table(pa.table({"date": dates, "numerai_ticker": tickers, "prediction": preds}), p_path)
    pq.write_table(
        pa.table({"date": dates, "numerai_ticker": tickers, "target_jupiter_60": ys}),
        vroot / "validation.parquet",
    )
    neuts: dict[str, object] = {"date": dates, "numerai_ticker": tickers}
    for i in range(300):
        col = np.zeros(8, dtype=np.float64)
        if i == 0:
            col[4:] = np.array([0.0, 1.0, 1.0, 2.0])
        neuts[f"neutralizer_{i}"] = col
    pq.write_table(pa.table(neuts), vroot / "validation_neutralizer.parquet")

    _, _, frames = score_unity_predictions(
        predictions_path=p_path,
        pred_cols=["prediction"],
        data_root=tmp_path / "datasets",
        data_version="v6.0",
    )
    assert float(frames["neutral_churn"]["value"].iloc[0]) == pytest.approx(1.0, abs=1e-6)


def test_unity_ncorr_tiny_residual_on_rank_deficient_neutralizers_matches_lstsq(tmp_path: Path) -> None:
    """Tiny 1e-11 residual on rank-deficient neutralizers must match np.linalg.lstsq NCORR within 1e-6."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scipy.special import ndtri

    from numereng.features.scoring.unity import score_unity_predictions

    vroot = tmp_path / "datasets" / "v6.0"
    vroot.mkdir(parents=True)
    dates = ["2024-01-05"] * 4
    tickers = ["A", "B", "C", "D"]
    p = np.arange(4.0)
    y = p / 3.0
    g = ndtri((p + 0.5) / 4.0)
    p_path = tmp_path / "preds.parquet"
    pq.write_table(pa.table({"date": dates, "numerai_ticker": tickers, "prediction": p}), p_path)
    pq.write_table(
        pa.table({"date": dates, "numerai_ticker": tickers, "target_jupiter_60": y}),
        vroot / "validation.parquet",
    )
    neuts: dict[str, object] = {"date": dates, "numerai_ticker": tickers}
    for i in range(300):
        col = np.zeros(4, dtype=np.float64)
        if i == 0:
            col = g + np.array([1e-11, 0.0, 0.0, 0.0])
        neuts[f"neutralizer_{i}"] = col
    pq.write_table(pa.table(neuts), vroot / "validation_neutralizer.parquet")

    neut_mat = np.column_stack([neuts[f"neutralizer_{i}"] for i in range(300)])
    design = np.column_stack([neut_mat, np.ones(4, dtype=np.float64)])
    sol, *_ = np.linalg.lstsq(design, g[:, None], rcond=1e-6)
    expected_resid = g - (design @ sol)[:, 0]
    expected_ncorr = float(np.corrcoef(expected_resid, y)[0, 1])

    _, _, frames = score_unity_predictions(
        predictions_path=p_path,
        pred_cols=["prediction"],
        data_root=tmp_path / "datasets",
        data_version="v6.0",
    )
    assert float(frames["ncorr"]["value"].iloc[0]) == pytest.approx(expected_ncorr, abs=1e-6)
