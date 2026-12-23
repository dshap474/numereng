"""Apply the Unity benchmark projection across complete historical dates.

USAGE: neutralize_benchmark_history(predictions, benchmark_paths=paths, proportion=1.0)
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq

from numereng.config.workspace import resolve_runtime_path
from numereng.features.feature_neutralization._kernels import (
    align_and_project_bench_date_f64,
    check_bench_dups_i32,
    check_pred_dups_by_group_i64,
    group_codes_i64,
)
from numereng.features.scoring.dated import (
    KEYS,
    _date_runs_from_arrow,
    _typed_read,
    _validate_parquet_columns,
)
from numereng.features.training.errors import TrainingDataError

if TYPE_CHECKING:
    from numereng.features.training.client import TrainingDataClient

_pc: Any = cast(Any, _pc_mod)
_BENCH_COL = "lgbm_jupiter_60"
_MINUS_ONE_I32 = pa.scalar(-1, type=pa.int32())

# --------------------------------------------------------------------------- #
# Historical benchmark alignment
# --------------------------------------------------------------------------- #


def benchmark_paths(data_root: Path, data_version: str) -> tuple[Path, ...]:
    """Find the official historical benchmark files in chronological order."""
    return tuple(
        path
        for part in ("train", "validation")
        if (path := resolve_runtime_path(data_root) / data_version / f"{part}_benchmark_models.parquet").is_file()
    )


def ensure_benchmark_paths(*, client: TrainingDataClient, data_root: Path, data_version: str) -> tuple[Path, ...]:
    """Obtain and validate benchmark inputs before spending time fitting a model."""
    from numereng.features.training.repo import _safe_download

    root = resolve_runtime_path(data_root) / data_version
    root.mkdir(parents=True, exist_ok=True)
    for part in ("train", "validation"):
        path = root / f"{part}_benchmark_models.parquet"
        if not path.is_file():
            _safe_download(client, filename=f"{data_version}/{path.name}", dest_path=str(path))
        if not {*KEYS, _BENCH_COL}.issubset(pq.read_schema(path).names):
            raise TrainingDataError(f"prediction_neutralization_benchmark_schema_invalid:{path}")
    return benchmark_paths(data_root, data_version)


def _arrow_to_string_array(arr: pa.Array) -> pa.Array:
    if pa.types.is_string(arr.type):
        return arr
    return cast(pa.Array, _pc.cast(arr, pa.string()))


def _arrow_to_f64_numpy(arr: pa.Array) -> np.ndarray:
    dtype = arr.type
    if pa.types.is_float64(dtype):
        return np.ascontiguousarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64)
    if pa.types.is_float32(dtype):
        return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64)
    if pa.types.is_integer(dtype) and arr.null_count == 0:
        return np.asarray(arr.to_numpy(zero_copy_only=False), dtype=np.float64)
    return np.ascontiguousarray(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False), dtype=np.float64)


def _batch_index_in_i32(ticker_str: pa.Array, ticker_vocab: pa.Array | None) -> tuple[np.ndarray, bool]:
    """Map one Arrow string batch to `int32` indices into `ticker_vocab` (-1 where unmatched)."""
    if ticker_vocab is None:
        return np.empty(len(ticker_str), dtype=np.int32), True
    btc_pa = _pc.index_in(ticker_str, value_set=ticker_vocab)
    has_unmatched = int(btc_pa.null_count) > 0
    if has_unmatched:
        btc_pa = _pc.fill_null(btc_pa, _MINUS_ONE_I32)
    return np.ascontiguousarray(btc_pa.to_numpy(zero_copy_only=False), dtype=np.int32), has_unmatched


def _has_duplicate_arrow_parts(parts: list[pa.Array]) -> bool:
    arr = parts[0] if len(parts) == 1 else pa.concat_arrays(parts)
    return len(arr) > 1 and len(_pc.unique(arr)) != len(arr)


def _iter_benchmark_dates(
    paths: Sequence[Path],
    *,
    ticker_vocab: pa.Array | None = None,
) -> Iterator[tuple[str, np.ndarray, list[pa.Array], np.ndarray, bool]]:
    """Stream complete unsorted-ticker benchmark dates with batched `_pc.index_in` once per 128k Arrow batch."""
    requested = [*KEYS, _BENCH_COL]
    previous: str | None = None
    pending_date: str | None = None
    pending_btc: np.ndarray | None = None
    pending_ticker_parts: list[pa.Array] | None = None
    pending_vals: np.ndarray | None = None
    pending_maybe_unmatched = False

    def _emit_pending() -> tuple[str, np.ndarray, list[pa.Array], np.ndarray, bool]:
        nonlocal previous, pending_date, pending_btc, pending_ticker_parts, pending_vals, pending_maybe_unmatched
        assert (
            pending_date is not None
            and pending_btc is not None
            and pending_ticker_parts is not None
            and pending_vals is not None
        )
        if previous is not None and pending_date <= previous:
            raise TrainingDataError("unity_dates_overlap_or_unsorted")
        emitted = (pending_date, pending_btc, pending_ticker_parts, pending_vals, pending_maybe_unmatched)
        previous = pending_date
        pending_date = None
        pending_btc = None
        pending_ticker_parts = None
        pending_vals = None
        pending_maybe_unmatched = False
        return emitted

    for path in paths:
        parquet, _, use_arrow = _validate_parquet_columns(path, requested)
        batches = parquet.iter_batches(batch_size=131072, columns=requested, use_threads=False)
        if use_arrow:
            while (batch := _typed_read(path, next, batches, None)) is not None:
                n = batch.num_rows
                if n == 0:
                    continue
                date_col = batch.column("date")
                ticker_col = batch.column("numerai_ticker")
                val_col = batch.column(_BENCH_COL)
                if date_col.null_count > 0 or ticker_col.null_count > 0:
                    raise TrainingDataError("unity_identity_null")
                starts, run_dates = _date_runs_from_arrow(date_col, path_name=path.name)
                ticker_str = _arrow_to_string_array(ticker_col)
                btc_batch, batch_unmatched = _batch_index_in_i32(ticker_str, ticker_vocab)
                vals_batch = _arrow_to_f64_numpy(val_col)
                first_date = run_dates[0]
                start_run_idx = 0
                if pending_date is not None:
                    if first_date < pending_date:
                        raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
                    if first_date == pending_date:
                        first_stop = starts[1] if len(starts) > 1 else n
                        assert pending_btc is not None and pending_ticker_parts is not None and pending_vals is not None
                        pending_btc = np.concatenate((pending_btc, btc_batch[:first_stop]))
                        pending_ticker_parts.append(ticker_str.slice(0, first_stop))
                        pending_vals = np.concatenate((pending_vals, vals_batch[:first_stop]))
                        pending_maybe_unmatched = pending_maybe_unmatched or batch_unmatched
                        if len(starts) == 1:
                            continue
                        yield _emit_pending()
                        start_run_idx = 1
                    else:
                        yield _emit_pending()
                for r_idx in range(start_run_idx, len(starts) - 1):
                    r_date = run_dates[r_idx]
                    if previous is not None and r_date <= previous:
                        raise TrainingDataError("unity_dates_overlap_or_unsorted")
                    r_start, r_stop = starts[r_idx], starts[r_idx + 1]
                    yield (
                        r_date,
                        btc_batch[r_start:r_stop],
                        [ticker_str.slice(r_start, r_stop - r_start)],
                        vals_batch[r_start:r_stop],
                        batch_unmatched,
                    )
                    previous = r_date
                last_start = starts[-1]
                pending_date = run_dates[-1]
                pending_btc = btc_batch[last_start:]
                pending_ticker_parts = [ticker_str.slice(last_start, n - last_start)]
                pending_vals = vals_batch[last_start:]
                pending_maybe_unmatched = batch_unmatched
        else:
            while (batch := _typed_read(path, next, batches, None)) is not None:
                frame = _typed_read(path, batch.to_pandas)
                if frame.empty:
                    continue
                if frame[KEYS].isna().any().any():
                    raise TrainingDataError("unity_identity_null")
                date_str_arr = frame["date"].astype(str).to_numpy()
                if date_str_arr.size > 1 and bool(np.any(date_str_arr[1:] < date_str_arr[:-1])):
                    raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
                starts_arr = np.r_[0, np.flatnonzero(date_str_arr[1:] != date_str_arr[:-1]) + 1]
                run_dates = [str(date_str_arr[idx]) for idx in starts_arr]
                t_arr = pa.array(frame["numerai_ticker"].astype(str).tolist(), type=pa.string())
                btc_batch, batch_unmatched = _batch_index_in_i32(t_arr, ticker_vocab)
                v_arr = np.ascontiguousarray(
                    pd.to_numeric(frame[_BENCH_COL], errors="coerce").to_numpy(dtype=np.float64, copy=False),
                    dtype=np.float64,
                )
                n = len(frame)
                first_date = run_dates[0]
                start_run_idx = 0
                if pending_date is not None:
                    if first_date < pending_date:
                        raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
                    if first_date == pending_date:
                        first_stop = int(starts_arr[1]) if len(starts_arr) > 1 else n
                        assert pending_btc is not None and pending_ticker_parts is not None and pending_vals is not None
                        pending_btc = np.concatenate((pending_btc, btc_batch[:first_stop]))
                        pending_ticker_parts.append(t_arr.slice(0, first_stop))
                        pending_vals = np.concatenate((pending_vals, v_arr[:first_stop]))
                        pending_maybe_unmatched = pending_maybe_unmatched or batch_unmatched
                        if len(starts_arr) == 1:
                            continue
                        yield _emit_pending()
                        start_run_idx = 1
                    else:
                        yield _emit_pending()
                for r_idx in range(start_run_idx, len(starts_arr) - 1):
                    r_date = run_dates[r_idx]
                    if previous is not None and r_date <= previous:
                        raise TrainingDataError("unity_dates_overlap_or_unsorted")
                    r_start, r_stop = int(starts_arr[r_idx]), int(starts_arr[r_idx + 1])
                    yield (
                        r_date,
                        btc_batch[r_start:r_stop],
                        [t_arr.slice(r_start, r_stop - r_start)],
                        v_arr[r_start:r_stop],
                        batch_unmatched,
                    )
                    previous = r_date
                last_start = int(starts_arr[-1])
                pending_date = run_dates[-1]
                pending_btc = btc_batch[last_start:]
                pending_ticker_parts = [t_arr.slice(last_start, n - last_start)]
                pending_vals = v_arr[last_start:]
                pending_maybe_unmatched = batch_unmatched

    if pending_date is not None and pending_btc is not None and pending_btc.size > 0:
        yield _emit_pending()


def _extract_identity_key(predictions: pd.DataFrame, key: str) -> pd.Series | pd.Index:
    if key in predictions.columns:
        return predictions[key]
    if key in predictions.index.names:
        return predictions.index.get_level_values(key)
    raise TrainingDataError("unity_identity_columns_missing")


def _project_date_lstsq_fallback(
    *,
    p_rows: np.ndarray,
    p_tc: np.ndarray,
    y_all: np.ndarray,
    b_tc: np.ndarray,
    b_vals: np.ndarray,
    proportion: float,
    out: np.ndarray,
) -> None:
    """Exact `np.linalg.lstsq([b, 1], y, rcond=1e-6)` fallback in prediction row order."""
    n = p_rows.shape[0]
    b_pos_by_tc = {int(b_tc[j]): j for j in range(b_tc.shape[0])}
    b_aligned = np.array([b_vals[b_pos_by_tc[int(p_tc[int(row)])]] for row in p_rows], dtype=np.float64)
    y_vec = y_all[p_rows]
    if n > 1 and pd.Series(y_vec).std() == 0:
        raise ValueError("serving_neutralization_constant_prediction")
    x = np.column_stack((b_aligned, np.ones(n, dtype=np.float64)))
    coeffs = np.linalg.lstsq(x, y_vec.reshape(-1, 1), rcond=1e-6)[0]
    residual = (y_vec.reshape(-1, 1) - proportion * x.dot(coeffs)).ravel()
    if not bool(np.isfinite(residual).all()):
        raise ValueError("serving_neutralization_nonfinite_output")
    out[p_rows] = residual


def _factorize_identity_key(vals: pd.Series | pd.Index) -> tuple[np.ndarray, list[str], bool]:
    """Factorize date/ticker identity keys, returning `(codes_i64, unique_strs, all_exact_strs)`.

    Uses zero-copy Arrow `dictionary_encode` for Arrow string dtypes and `pd.factorize` otherwise,
    avoiding per-unique stringification/dedup when uniques are already exact Python `str` objects.
    """
    dtype = vals.dtype
    if isinstance(dtype, pd.ArrowDtype) and (
        pa.types.is_string(dtype.pyarrow_dtype) or pa.types.is_large_string(dtype.pyarrow_dtype)
    ):
        pa_col = vals.array._pa_array  # type: ignore[union-attr]
        if pa_col.null_count > 0:
            raise TrainingDataError("unity_identity_null_or_duplicate")
        arr = pa_col.chunk(0) if pa_col.num_chunks == 1 else pa_col.combine_chunks()
        dict_arr = _pc.dictionary_encode(arr)
        codes_i64 = np.asarray(dict_arr.indices.to_numpy(zero_copy_only=False), dtype=np.int64)
        return codes_i64, dict_arr.dictionary.to_pylist(), True

    codes_raw, uniques_raw = pd.factorize(vals, sort=False, use_na_sentinel=True)
    if bool((codes_raw < 0).any()):
        raise TrainingDataError("unity_identity_null_or_duplicate")
    codes_i64 = np.asarray(codes_raw, dtype=np.int64)
    if isinstance(dtype, pd.StringDtype):
        return codes_i64, uniques_raw.tolist(), True
    if dtype == np.dtype("object") and pd.api.types.infer_dtype(uniques_raw, skipna=False) == "string":
        return codes_i64, uniques_raw.tolist(), True
    uniques_idx = uniques_raw if isinstance(uniques_raw, pd.Index) else pd.Index(uniques_raw)
    return codes_i64, uniques_idx.astype(str).tolist(), False


def neutralize_benchmark_history(
    predictions: pd.DataFrame,
    *,
    benchmark_paths: tuple[Path, ...],
    proportion: float,
) -> pd.DataFrame:
    """Preserve columns and row order while projecting each date independently."""
    if isinstance(proportion, bool) or not np.isfinite(proportion) or not 0.0 <= proportion <= 1.0:
        raise ValueError("prediction_neutralization_proportion_invalid")

    date_vals = _extract_identity_key(predictions, "date")
    ticker_vals = _extract_identity_key(predictions, "numerai_ticker")
    pred_col = predictions["prediction"]

    n_rows = len(predictions)
    if n_rows == 0:
        # Match DatedReader initialization: validate schema/read errors AND first-date duplicate tickers.
        stream = _iter_benchmark_dates(benchmark_paths)
        first = next(stream, None)
        if first is not None and _has_duplicate_arrow_parts(first[2]):
            raise TrainingDataError("unity_identity_null_or_duplicate")
        output = predictions.copy()
        output["prediction"] = np.empty(0, dtype=np.float64)
        return output

    d_codes_i64, d_uniques_str_raw, d_exact_str = _factorize_identity_key(date_vals)
    t_codes_i64, t_uniques_str_raw, t_exact_str = _factorize_identity_key(ticker_vals)
    n_raw_dates = len(d_uniques_str_raw)
    n_raw_tickers = len(t_uniques_str_raw)

    # Validate unique raw (date, numerai_ticker) pairs matching dated_index(predictions).
    raw_offsets, raw_order = group_codes_i64(d_codes_i64, n_raw_dates)
    if check_pred_dups_by_group_i64(raw_offsets, raw_order, t_codes_i64, n_raw_tickers):
        raise TrainingDataError("unity_identity_null_or_duplicate")

    # Canonicalize dates into chronological order (preserving exact pandas Series.astype(str) formatting).
    if d_exact_str:
        sorted_unique_dates = sorted(d_uniques_str_raw)
        raw_date_to_idx = {d: idx for idx, d in enumerate(d_uniques_str_raw)}
        chron_order = [raw_date_to_idx[d] for d in sorted_unique_dates]
        d_merged = False
        offsets, order = raw_offsets, raw_order
    else:
        sorted_unique_dates = sorted(set(d_uniques_str_raw))
        date_str_to_chron = {d: idx for idx, d in enumerate(sorted_unique_dates)}
        d_merged = len(sorted_unique_dates) != n_raw_dates
        if d_merged:
            d_remap = np.array([date_str_to_chron[d] for d in d_uniques_str_raw], dtype=np.int64)
            d_codes_chron = d_remap[d_codes_i64]
            offsets, order = group_codes_i64(d_codes_chron, len(sorted_unique_dates))
            chron_order = []
        else:
            raw_date_to_idx = {d: idx for idx, d in enumerate(d_uniques_str_raw)}
            chron_order = [raw_date_to_idx[d] for d in sorted_unique_dates]
            offsets, order = raw_offsets, raw_order

    if t_exact_str:
        t_uniques_str = t_uniques_str_raw
        t_codes_str = t_codes_i64
        t_merged = False
    else:
        t_canon_map: dict[str, int] = {}
        t_uniques_str = []
        t_remap = np.empty(n_raw_tickers, dtype=np.int64)
        t_merged = False
        for idx, ts in enumerate(t_uniques_str_raw):
            cid = t_canon_map.get(ts)
            if cid is None:
                cid = len(t_uniques_str)
                t_canon_map[ts] = cid
                t_uniques_str.append(ts)
            else:
                t_merged = True
            t_remap[idx] = cid
        t_codes_str = t_remap[t_codes_i64] if t_merged else t_codes_i64
    n_vocab = len(t_uniques_str)

    if d_merged or t_merged:
        if check_pred_dups_by_group_i64(offsets, order, t_codes_str, n_vocab):
            raise ValueError("serving_live_prediction_keys_invalid")

    t_vocab = pa.array(t_uniques_str, type=pa.string())
    y_all = np.ascontiguousarray(pred_col.to_numpy(dtype=np.float64, copy=False), dtype=np.float64)
    neutralized = np.empty(n_rows, dtype=np.float64)

    stream = _iter_benchmark_dates(benchmark_paths, ticker_vocab=t_vocab)
    curr = next(stream, None)

    pred_stamp = np.zeros(n_vocab, dtype=np.int32)
    bench_pos_map = np.zeros(n_vocab, dtype=np.int64)
    bench_stamp = np.zeros(n_vocab, dtype=np.int32)
    max_date_n = int(np.max(np.diff(offsets))) if offsets.size > 1 else 0
    y_date_buf = np.empty(max_date_n, dtype=np.float64)
    b_date_buf = np.empty(max_date_n, dtype=np.float64)
    stamp = 0
    prop_f = float(proportion)

    for chron_idx, target_date in enumerate(sorted_unique_dates):
        if chron_idx > 0:
            curr = next(stream, None)
        while curr is not None and curr[0] < target_date:
            # Verify skipped dates for duplicate tickers (matching DatedReader.get traversal).
            _, skipped_btc, skipped_parts, _, skipped_maybe_unmatched = curr
            if skipped_btc.size > 1:
                if skipped_maybe_unmatched:
                    if _has_duplicate_arrow_parts(skipped_parts):
                        raise TrainingDataError("unity_identity_null_or_duplicate")
                else:
                    stamp += 1
                    dup_rc = check_bench_dups_i32(skipped_btc, bench_stamp, stamp)
                    if dup_rc == 1 or (dup_rc == 2 and _has_duplicate_arrow_parts(skipped_parts)):
                        raise TrainingDataError("unity_identity_null_or_duplicate")
            curr = next(stream, None)

        if curr is None or curr[0] != target_date:
            raise ValueError(f"serving_live_benchmark_models_missing:{_BENCH_COL}")

        _, btc_np, bt_parts, bv_f64, _ = curr

        raw_g = chron_idx if d_merged else chron_order[chron_idx]
        p_rows = order[int(offsets[raw_g]) : int(offsets[raw_g + 1])]

        stamp += 1
        rc, info = align_and_project_bench_date_f64(
            p_rows,
            t_codes_str,
            y_all,
            btc_np,
            bv_f64,
            prop_f,
            neutralized,
            pred_stamp,
            bench_pos_map,
            bench_stamp,
            stamp,
            y_date_buf,
            b_date_buf,
        )
        if rc == 0:
            continue
        if rc == 9:
            if _has_duplicate_arrow_parts(bt_parts):
                raise TrainingDataError("unity_identity_null_or_duplicate")
            raise ValueError("serving_unity_benchmark_universe_mismatch")
        if rc == 1:
            raise TrainingDataError("unity_identity_null_or_duplicate")
        if rc == 2:
            raise ValueError("serving_unity_benchmark_universe_mismatch")
        if rc == 3:
            raise ValueError(f"serving_live_benchmark_values_missing:{_BENCH_COL}:{info}")
        if rc == 4:
            raise ValueError(f"serving_live_benchmark_nonfinite:{_BENCH_COL}")
        if rc == 5:
            raise ValueError("serving_neutralization_nonfinite_input")
        if rc == 6:
            raise ValueError("serving_neutralization_constant_prediction")
        if rc == 7:
            _project_date_lstsq_fallback(
                p_rows=p_rows,
                p_tc=t_codes_str,
                y_all=y_all,
                b_tc=btc_np,
                b_vals=bv_f64,
                proportion=prop_f,
                out=neutralized,
            )
            continue
        raise ValueError("serving_neutralization_nonfinite_output")

    output = predictions.copy()
    output["prediction"] = neutralized
    return output
