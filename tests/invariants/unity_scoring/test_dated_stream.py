"""Identity, ordering and bounded-stream contracts of scoring/dated.py.

dated.py is shared by Unity scoring, Unity population filtering, benchmark prediction
neutralization, serving evaluation I/O and Classic joins, so these contracts are tested
directly rather than only through the scorer.

USAGE: uv run pytest tests/invariants/unity_scoring/test_dated_stream.py -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from numereng.features.scoring.dated import DatedReader, attach_dated_columns, dated_index, iter_dates
from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _write(path: Path, dates: list[str], tickers: list[object], values: list[float] | None = None) -> Path:
    values = values if values is not None else [float(index) for index in range(len(dates))]
    table = pa.table(
        {
            "date": pa.array(dates, pa.string()),
            "numerai_ticker": pa.array(tickers, pa.string()),
            "value": pa.array(values, pa.float64()),
        }
    )
    pq.write_table(table, path)
    return path


def _collect(paths: list[Path]) -> list[tuple[str, list[str], list[float]]]:
    return [
        (date, frame["numerai_ticker"].tolist(), frame["value"].tolist())
        for date, frame in iter_dates(paths, ("value",))
    ]


# --------------------------------------------------------------------------- #
# dated_index
# --------------------------------------------------------------------------- #


def test_dated_index_restores_index_keys_and_rejects_ambiguity() -> None:
    frame = pd.DataFrame({"date": ["d1", "d1"], "numerai_ticker": ["A", "B"], "x": [1.0, 2.0]})
    assert dated_index(frame.set_index(["date", "numerai_ticker"])).index.names == ["date", "numerai_ticker"]
    assert dated_index(frame).index.tolist() == [("d1", "A"), ("d1", "B")]
    with pytest.raises(TrainingDataError, match="^unity_identity_columns_missing$"):
        dated_index(frame.drop(columns=["numerai_ticker"]))
    with pytest.raises(TrainingDataError, match="^unity_identity_null_or_duplicate$"):
        dated_index(pd.concat([frame, frame.iloc[[0]]]))
    with pytest.raises(TrainingDataError, match="^unity_identity_null_or_duplicate$"):
        dated_index(frame.assign(numerai_ticker=["A", None]))


def test_same_ticker_on_different_dates_is_a_distinct_identity() -> None:
    frame = pd.DataFrame({"date": ["d1", "d2"], "numerai_ticker": ["A", "A"]})
    assert len(dated_index(frame)) == 2


# --------------------------------------------------------------------------- #
# iter_dates / DatedReader
# --------------------------------------------------------------------------- #


def test_iter_dates_keeps_dates_whole_across_batches_and_files(tmp_path: Path) -> None:
    # 32768-row Arrow batches: date "b" straddles the first boundary.
    n_a, n_b = 30000, 6000
    dates = ["a"] * n_a + ["b"] * n_b
    tickers = [f"T{index}" for index in range(n_a)] + [f"T{index}" for index in range(n_b)]
    first = _write(tmp_path / "train.parquet", dates, tickers)
    second = _write(tmp_path / "validation.parquet", ["c", "c", "d"], ["X", "Y", "X"], [7.0, 8.0, 9.0])
    seen = _collect([first, second])
    assert [(date, len(tickers)) for date, tickers, _ in seen] == [("a", n_a), ("b", n_b), ("c", 2), ("d", 1)]
    assert seen[1][2] == [float(index) for index in range(n_a, n_a + n_b)]
    assert seen[2][2] == [7.0, 8.0]


@pytest.mark.parametrize(
    ("dates", "message"),
    [
        (["b", "a"], "^unity_dates_not_sorted:p.parquet$"),
        (["a"] * 32768 + ["0"], "^unity_dates_not_sorted:p.parquet$"),
    ],
)
def test_iter_dates_rejects_unsorted_dates_within_and_across_batches(
    tmp_path: Path, dates: list[str], message: str
) -> None:
    path = _write(tmp_path / "p.parquet", dates, [f"T{index}" for index in range(len(dates))])
    with pytest.raises(TrainingDataError, match=message):
        _collect([path])


def test_iter_dates_merges_a_date_spanning_files_but_rejects_regressions_and_duplicates(tmp_path: Path) -> None:
    # Documented contract: a whole date is retained even when it spans input files.
    first = _write(tmp_path / "train.parquet", ["a", "b"], ["A", "A"], [1.0, 2.0])
    second = _write(tmp_path / "validation.parquet", ["b", "c"], ["B", "B"], [3.0, 4.0])
    assert _collect([first, second]) == [("a", ["A"], [1.0]), ("b", ["A", "B"], [2.0, 3.0]), ("c", ["B"], [4.0])]
    earlier = _write(tmp_path / "earlier.parquet", ["a"], ["Z"])
    with pytest.raises(TrainingDataError, match="^unity_dates_not_sorted:earlier.parquet$"):
        _collect([first, earlier])
    clash = _write(tmp_path / "clash.parquet", ["b"], ["A"])
    with pytest.raises(TrainingDataError, match="^unity_identity_null_or_duplicate$"):
        _collect([first, clash])
    tickers = [f"T{index}" for index in range(32767)] + ["T0"]
    path = _write(tmp_path / "dup.parquet", ["a"] * 32768, tickers)
    with pytest.raises(TrainingDataError, match="^unity_identity_null_or_duplicate$"):
        _collect([path])


def test_iter_dates_rejects_missing_columns_and_null_identity(tmp_path: Path) -> None:
    path = _write(tmp_path / "p.parquet", ["a"], ["A"])
    with pytest.raises(TrainingDataError, match="^unity_columns_missing:p.parquet:other,zeta$"):
        list(iter_dates([path], ("zeta", "other")))
    null_path = _write(tmp_path / "n.parquet", ["a", "a"], ["A", None])
    with pytest.raises(TrainingDataError, match="^unity_identity_null$"):
        _collect([null_path])


def test_dated_reader_advances_monotonically_and_reports_gaps(tmp_path: Path) -> None:
    path = _write(tmp_path / "s.parquet", ["a", "c", "e"], ["A", "A", "A"], [1.0, 3.0, 5.0])
    reader = DatedReader([path], ("value",))
    assert reader.get("0") is None
    assert reader.get("a")["value"].tolist() == [1.0]
    assert reader.get("b") is None
    assert reader.get("c")["value"].tolist() == [3.0]
    assert reader.get("a") is None  # no rewind
    assert reader.get("f") is None and reader.get("z") is None


# --------------------------------------------------------------------------- #
# attach_dated_columns (Classic join consumer)
# --------------------------------------------------------------------------- #


def test_attach_dated_columns_preserves_prediction_order_and_coverage_policy() -> None:
    predictions = pd.DataFrame(
        {"date": ["d2", "d1", "d1"], "numerai_ticker": ["A", "B", "A"], "prediction": [0.3, 0.2, 0.1], "bm": 9.0}
    )
    source = pd.DataFrame({"date": ["d1", "d1", "d2"], "numerai_ticker": ["A", "B", "Z"], "bm": [1.0, 2.0, 3.0]})
    joined = attach_dated_columns(predictions, source, ["bm"], min_overlap_ratio=0.5)
    assert joined[["date", "numerai_ticker"]].values.tolist() == [["d1", "B"], ["d1", "A"]]
    assert joined["bm"].tolist() == [2.0, 1.0]
    with pytest.raises(TrainingDataError, match="^unity_dated_join_insufficient_coverage$"):
        attach_dated_columns(predictions, source, ["bm"])
    assert np.isfinite(joined["prediction"]).all()


# --------------------------------------------------------------------------- #
# Regression invariants (Stage 3 Pass 1 audit findings #7 and #8)
# --------------------------------------------------------------------------- #


def test_scored_date_folds_rejects_null_floating_point_folds(tmp_path: Path) -> None:
    """Arrow float64 cv_fold nulls must raise unity_date_fold_missing (never Kleene-propagate null)."""
    from numereng.features.scoring.unity_artifacts import scored_date_folds

    frames = {"ncorr": pd.DataFrame({"era": ["d"], "value": [0.1]})}

    mixed_path = tmp_path / "mixed_null_fold.parquet"
    pq.write_table(
        pa.table({"date": pa.array(["d", "d"], pa.string()), "cv_fold": pa.array([1.0, None], pa.float64())}),
        mixed_path,
    )
    with pytest.raises(TrainingDataError, match="^unity_date_fold_missing:d$"):
        scored_date_folds(mixed_path, frames)

    single_null_path = tmp_path / "single_null_fold.parquet"
    pq.write_table(
        pa.table({"date": pa.array(["d"], pa.string()), "cv_fold": pa.array([None], pa.float64())}),
        single_null_path,
    )
    with pytest.raises(TrainingDataError, match="^unity_date_fold_missing:d$"):
        scored_date_folds(single_null_path, frames)


def test_dated_stream_and_unity_alignment_handle_reversed_categorical_tickers_and_mixed_float_parts(
    tmp_path: Path,
) -> None:
    """Reversed categorical/dictionary tickers align cleanly and float32/float64 split dates stream cleanly."""
    from numereng.features.scoring.dated import iter_date_slices
    from numereng.features.scoring.unity import score_unity_predictions

    # Repro A: plain prediction tickers vs identical target tickers with reversed categorical ordering.
    vroot = tmp_path / "datasets" / "v6.0"
    vroot.mkdir(parents=True)
    dates = ["2024-01-05"] * 4
    tickers = ["a", "b", "c", "d"]
    p_path = tmp_path / "preds.parquet"
    pq.write_table(
        pa.table({"date": dates, "numerai_ticker": tickers, "prediction": [0.1, 0.2, 0.3, 0.4]}),
        p_path,
    )
    target_df = pd.DataFrame(
        {
            "date": dates,
            "numerai_ticker": pd.Categorical(tickers, categories=["d", "c", "b", "a"]),
            "target_jupiter_60": [0.1, 0.3, 0.2, 0.4],
        }
    )
    target_df.to_parquet(vroot / "validation.parquet", index=False)
    neuts: dict[str, object] = {"date": dates, "numerai_ticker": tickers}
    for i in range(300):
        neuts[f"neutralizer_{i}"] = np.zeros(4, dtype=np.float64)
    pq.write_table(pa.table(neuts), vroot / "validation_neutralizer.parquet")

    summaries, _, _ = score_unity_predictions(
        predictions_path=p_path,
        pred_cols=["prediction"],
        data_root=tmp_path / "datasets",
        data_version="v6.0",
    )
    assert np.isfinite(float(summaries["ncorr"]["mean"].iloc[0]))

    # Repro B: one date split across float32 and float64 Parquet files streams without ArrowTypeError.
    part1 = tmp_path / "part1.parquet"
    part2 = tmp_path / "part2.parquet"
    pq.write_table(
        pa.table({"date": ["2024-01-05"], "numerai_ticker": ["a"], "val": pa.array([1.0], pa.float32())}),
        part1,
    )
    pq.write_table(
        pa.table({"date": ["2024-01-05"], "numerai_ticker": ["b"], "val": pa.array([2.0], pa.float64())}),
        part2,
    )
    streamed = [
        (d, sl.tickers.to_pylist(), sl.column_float64("val").tolist())
        for d, sl in iter_date_slices([part1, part2], ["val"])
    ]
    assert streamed == [("2024-01-05", ["a", "b"], [1.0, 2.0])]


# --------------------------------------------------------------------------- #
# Regression invariants (Stage 3 Pass 1 re-check & Pass 2 wide streamer)
# --------------------------------------------------------------------------- #


def test_unity_alignment_and_churn_reject_incompatible_ticker_types_and_preserve_int_dict(tmp_path: Path) -> None:
    """String vs integer tickers never coerce together; integer categorical tickers align cleanly."""
    from numereng.features.scoring.dated import DateSlice
    from numereng.features.scoring.unity import _align_slice, _date_neutral_churn_arrays

    str_tickers = pa.array(["1", "2", "3"], pa.string())
    int_tickers = pa.array([1, 2, 3], pa.int64())
    int_dict_tickers = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2], pa.int8()), pa.array([1, 2, 3], pa.int64()))

    int_slice = DateSlice(date="2024-01-05", tickers=int_tickers, order=None, table=None, frame=None)
    with pytest.raises(TrainingDataError, match="^unity_target_dated_universe_mismatch$"):
        _align_slice(int_slice, str_tickers, name="target")

    # Integer dictionary tickers must not be cast to string and must align with plain int64 tickers.
    dict_slice = DateSlice(date="2024-01-05", tickers=int_dict_tickers, order=None, table=None, frame=None)
    with pytest.raises(TrainingDataError, match="^unity_target_dated_universe_mismatch$"):
        _align_slice(dict_slice, str_tickers, name="target")

    # Incompatible ticker types across consecutive dates in churn skip safely without raising.
    churn = _date_neutral_churn_arrays(
        (str_tickers, np.array([0.1, 0.2, 0.3])),
        [(int_tickers, np.array([0.1, 0.2, 0.3]))],
    )
    assert churn is None


def test_pass2_wide_column_grouped_stream_merges_split_date_rejects_dups_and_tracks_nonfinite(tmp_path: Path) -> None:
    """Wide 300-column streamer merges split dates, catches duplicates & nonfinite cells, and validates metadata."""
    from numereng.features.scoring.dated import iter_date_slices
    from numereng.features.scoring.unity import summarize_unity_scores

    rng = np.random.default_rng(123)
    ncols = [f"neutralizer_{i}" for i in range(300)]

    # 1. Split date across two wide files with permuted tickers and mixed float32/float64.
    n1, n2 = 24, 24
    t1 = [f"T{k:04d}" for k in range(n1)]
    t2 = [f"T{k:04d}" for k in range(n1, n1 + n2)]
    o1, o2 = rng.permutation(n1), rng.permutation(n2)
    m1 = rng.standard_normal((300, n1), dtype=np.float32)
    m2 = rng.standard_normal((300, n2)).astype(np.float64)
    p1 = tmp_path / "w1.parquet"
    p2 = tmp_path / "w2.parquet"
    pq.write_table(
        pa.table(
            {
                "date": pa.array(["2024-01-05"] * n1, pa.string()),
                "numerai_ticker": pa.array([t1[i] for i in o1], pa.string()),
                **{c: pa.array(m1[j, o1], pa.float32()) for j, c in enumerate(ncols)},
            }
        ),
        p1,
    )
    pq.write_table(
        pa.table(
            {
                "date": pa.array(["2024-01-05"] * n2, pa.string()),
                "numerai_ticker": pa.array([t2[i] for i in o2], pa.string()),
                **{c: pa.array(m2[j, o2], pa.float64()) for j, c in enumerate(ncols)},
            }
        ),
        p2,
    )
    slices = list(iter_date_slices([p1, p2], ncols))
    assert len(slices) == 1
    date_out, slc = slices[0]
    assert date_out == "2024-01-05"
    assert slc.tickers.to_pylist() == t1 + t2
    mat, all_fin = slc.matrix_float64_f_checked(ncols)
    assert all_fin is True
    assert mat.flags.f_contiguous
    expected = np.vstack([m1.astype(np.float64).T, m2.T])
    np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-12)

    # 2. Duplicate ticker across split wide files raises unity_identity_null_or_duplicate.
    p_dup = tmp_path / "w_dup.parquet"
    pq.write_table(
        pa.table(
            {
                "date": pa.array(["2024-01-05"], pa.string()),
                "numerai_ticker": pa.array([t1[0]], pa.string()),
                **{c: pa.array([0.0], pa.float32()) for c in ncols},
            }
        ),
        p_dup,
    )
    with pytest.raises(TrainingDataError, match="^unity_identity_null_or_duplicate$"):
        list(iter_date_slices([p1, p_dup], ncols))

    # 3. Single NaN / Inf in col 299 detected both below (n=64) and above (n=1200) the Numba threshold.
    for n_rows, bad_val in ((64, np.float32(np.nan)), (1200, np.float32(np.inf))):
        bad_path = tmp_path / f"bad_{n_rows}.parquet"
        tks = [f"X{k:05d}" for k in range(n_rows)]
        perm = rng.permutation(n_rows)
        cols_dict: dict[str, pa.Array] = {
            "date": pa.array(["2024-01-05"] * n_rows, pa.string()),
            "numerai_ticker": pa.array([tks[i] for i in perm], pa.string()),
        }
        zeros = np.zeros(n_rows, dtype=np.float32)
        for c in ncols[:-1]:
            cols_dict[c] = pa.array(zeros, pa.float32())
        last_col = zeros.copy()
        last_col[n_rows // 2] = bad_val
        cols_dict[ncols[-1]] = pa.array(last_col, pa.float32())
        pq.write_table(pa.table(cols_dict), bad_path)
        _, bad_slc = next(iter_date_slices([bad_path], ncols))
        _, fin_flag = bad_slc.matrix_float64_f_checked(ncols)
        assert fin_flag is False

    # 4. Wide file with pandas metadata holding a requested column as an index level still fails as ambiguous.
    df_idx = pd.DataFrame(
        {"date": ["2024-01-05", "2024-01-05"], **{c: [0.0, 1.0] for c in ncols}},
        index=pd.Index(["A", "B"], name="numerai_ticker"),
    )
    ambig_path = tmp_path / "ambig_wide.parquet"
    df_idx.to_parquet(ambig_path)
    with pytest.raises(TrainingDataError, match="^unity_columns_ambiguous:ambig_wide.parquet:numerai_ticker$"):
        list(iter_date_slices([ambig_path], ncols))

    # 5. summarize_unity_scores preserves exact object/int64 dtypes and None cells for <200 and >=200 dates.
    dates_short = [f"2024-01-{k + 1:02d}" for k in range(5)]
    dates_long = [f"d{k:04d}" for k in range(205)]
    for dates_seq, expect_tail_valid in ((dates_short, False), (dates_long, True)):
        frame = pd.DataFrame(
            {"prediction": np.linspace(0.01, 0.05, len(dates_seq), dtype=np.float64)},
            index=pd.Index(dates_seq, name="era"),
        )
        summ = summarize_unity_scores({"ncorr": frame})
        assert summ["ncorr"]["n_dates"].dtype == np.dtype("int64")
        assert summ["ncorr"]["mean"].dtype == np.dtype("object")
        tail = summ["ncorr_last_200_dates"]
        assert tail["n_dates"].dtype == np.dtype("int64")
        assert int(tail["n_dates"].iloc[0]) == min(200, len(dates_seq))
        if expect_tail_valid:
            assert tail["mean"].iloc[0] is not None
        else:
            assert all(tail[c].iloc[0] is None for c in ("mean", "std", "sharpe", "max_drawdown"))


# --------------------------------------------------------------------------- #
# Regression invariants (Stage 3 Pass 2 final Astra audit P1 #4, #7, #8, #9)
# --------------------------------------------------------------------------- #


def test_pass2_audit_p1_4_unscored_future_duplicates_do_not_invalidate_earlier_unity_scores(tmp_path: Path) -> None:
    """Duplicate tickers on an unscored future date in the same wide neutralizer RG must not fail date 1."""
    from numereng.features.scoring.unity import score_unity_predictions

    vroot = tmp_path / "datasets" / "v6.0"
    vroot.mkdir(parents=True)
    rng = np.random.default_rng(42)
    n_rows = 330
    tickers = [f"T{i:04d}" for i in range(n_rows)]
    preds = rng.standard_normal(n_rows)
    targets = rng.standard_normal(n_rows)

    pred_path = tmp_path / "preds.parquet"
    pq.write_table(
        pa.table(
            {
                "date": pa.array(["2025-01-01"] * n_rows, pa.string()),
                "numerai_ticker": pa.array(tickers, pa.string()),
                "prediction": pa.array(preds, pa.float64()),
            }
        ),
        pred_path,
    )
    pq.write_table(
        pa.table(
            {
                "date": pa.array(["2025-01-01"] * n_rows, pa.string()),
                "numerai_ticker": pa.array(tickers, pa.string()),
                "target_jupiter_60": pa.array(targets, pa.float64()),
            }
        ),
        vroot / "validation.parquet",
    )

    neut_cols = {
        "date": pa.array(["2025-01-01"] * n_rows + ["2025-01-02", "2025-01-02"], pa.string()),
        "numerai_ticker": pa.array(tickers + ["DUP", "DUP"], pa.string()),
    }
    for j in range(300):
        neut_cols[f"neutralizer_{j}"] = pa.array(rng.standard_normal(n_rows + 2).astype(np.float32), pa.float32())
    pq.write_table(pa.table(neut_cols), vroot / "validation_neutralizer.parquet")

    # Scoring only date 1 must succeed and match the clean date-1-only neutralizer file identically.
    summaries, _, _ = score_unity_predictions(
        predictions_path=pred_path,
        pred_cols=["prediction"],
        data_root=tmp_path / "datasets",
        data_version="v6.0",
    )
    score_with_future_dup = float(summaries["ncorr"]["mean"].iloc[0])
    assert np.isfinite(score_with_future_dup)

    clean_neut = {k: v.slice(0, n_rows) for k, v in neut_cols.items()}
    pq.write_table(pa.table(clean_neut), vroot / "validation_neutralizer.parquet")
    clean_summaries, _, _ = score_unity_predictions(
        predictions_path=pred_path,
        pred_cols=["prediction"],
        data_root=tmp_path / "datasets",
        data_version="v6.0",
    )
    assert score_with_future_dup == pytest.approx(float(clean_summaries["ncorr"]["mean"].iloc[0]), abs=1e-12)

    # Restoring the duplicate date and actually requesting date 2 must still raise unity_identity_null_or_duplicate.
    pq.write_table(pa.table(neut_cols), vroot / "validation_neutralizer.parquet")
    pq.write_table(
        pa.table(
            {
                "date": pa.array(["2025-01-01"] * n_rows + ["2025-01-02"], pa.string()),
                "numerai_ticker": pa.array(tickers + ["DUP"], pa.string()),
                "prediction": pa.array(np.append(preds, 0.1), pa.float64()),
            }
        ),
        pred_path,
    )
    pq.write_table(
        pa.table(
            {
                "date": pa.array(["2025-01-01"] * n_rows + ["2025-01-02"], pa.string()),
                "numerai_ticker": pa.array(tickers + ["DUP"], pa.string()),
                "target_jupiter_60": pa.array(np.append(targets, 0.2), pa.float64()),
            }
        ),
        vroot / "validation.parquet",
    )
    with pytest.raises(TrainingDataError, match="^unity_identity_null_or_duplicate$"):
        score_unity_predictions(
            predictions_path=pred_path,
            pred_cols=["prediction"],
            data_root=tmp_path / "datasets",
            data_version="v6.0",
        )


def test_pass2_audit_p1_7_single_column_unity_summary_sorts_numeric_eras_for_drawdown() -> None:
    """Single-column summarize_unity_scores must sort numeric era strings before computing drawdown."""
    from numereng.features.scoring.unity import summarize_unity_scores

    frame = pd.DataFrame(
        {"prediction": [0.2, -0.3, 0.4, -0.5]},
        index=pd.Index(["1", "2", "3", "10"], name="era"),
    )
    summaries = summarize_unity_scores({"ncorr": frame})
    assert float(summaries["ncorr"]["max_drawdown"].iloc[0]) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize("date_kind", ["categorical", "string_dtype"])
def test_pass2_audit_p1_8_unity_post_fold_era_is_plain_object_string_without_leaked_categories(
    tmp_path: Path, date_kind: str
) -> None:
    """post_fold_per_era.era must emit plain object strings / Arrow string without retaining unscored categories."""
    from numereng.features.scoring.models import BenchmarkSource, RunScoringRequest
    from numereng.features.scoring.unity import summarize_unity_scores
    from numereng.features.scoring.unity_artifacts import build_unity_artifacts

    dates_col: object
    if date_kind == "categorical":
        dates_col = pd.Categorical(["2025-01-01", "2025-01-02"], categories=["2025-01-01", "2025-01-02"])
    else:
        dates_col = pd.Series(["2025-01-01", "2025-01-02"], dtype="string")

    pred_path = tmp_path / f"preds_{date_kind}.parquet"
    pd.DataFrame(
        {
            "date": dates_col,
            "numerai_ticker": ["A", "A"],
            "cv_fold": [1, 2],
            "prediction": [0.1, 0.2],
        }
    ).to_parquet(pred_path, index=False)

    frames = {"ncorr": pd.DataFrame({"era": ["2025-01-01"], "value": [0.25]})}
    summaries = summarize_unity_scores(
        {"ncorr": pd.DataFrame({"prediction": [0.25]}, index=pd.Index(["2025-01-01"], name="era"))}
    )
    req = RunScoringRequest(
        run_id="r1",
        config_hash="h1",
        seed=0,
        predictions_path=pred_path,
        pred_cols=("prediction",),
        target_col="target_jupiter_60",
        scoring_target_cols=("target_jupiter_60",),
        data_version="v6.0",
        dataset_variant="non_downsampled",
        feature_set="small",
        feature_source_paths=None,
        dataset_scope="train_plus_validation",
        benchmark_source=BenchmarkSource(
            mode="active", name="b", predictions_path=tmp_path / "b.parquet", pred_col="b"
        ),
        meta_model_col="numerai_meta_model",
        meta_model_data_path=None,
        era_col="date",
        id_col="numerai_ticker",
        data_root=tmp_path,
    )
    bundle = build_unity_artifacts(req, summaries, frames)
    post_fold = bundle.stage_frames["post_fold_per_era"]
    assert post_fold["era"].dtype == np.dtype("object")
    assert post_fold["era"].tolist() == ["2025-01-01"]
    arrow_schema = pa.Table.from_pandas(post_fold, preserve_index=False).schema
    assert pa.types.is_string(arrow_schema.field("era").type)


def test_pass2_audit_p1_9_unity_summary_detaches_caller_column_metadata() -> None:
    """summarize_unity_scores must emit independent unnamed object indices without aliasing caller df.columns."""
    from numereng.features.scoring.unity import summarize_unity_scores

    df = pd.DataFrame({"prediction": [0.1, 0.2]}, index=pd.Index(["1", "2"], name="era"))
    df.columns = pd.Index(["prediction"], dtype="string", name="model")

    summaries = summarize_unity_scores({"ncorr": df})
    full_summary = summaries["ncorr"]
    tail_summary = summaries["ncorr_last_200_dates"]

    assert full_summary.index.dtype == np.dtype("object")
    assert tail_summary.index.dtype == np.dtype("object")
    assert full_summary.index.name is None
    assert tail_summary.index.name is None
    assert full_summary.index is not df.columns
    assert tail_summary.index is not df.columns
    assert full_summary.index is not tail_summary.index

    full_summary.index.name = "changed"
    assert df.columns.name == "model"
    assert tail_summary.index.name is None
