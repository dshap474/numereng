"""Bounded, ordered Parquet reads and strict dated-ticker alignment.

Inside a Unity scoring request every read consumes the request's pinned source bytes (unity_sources).

One naming contract covers the projection and the decode: a requested column is read from the physical field of its
own name, and the pandas decode must name that field so (a non-index field). A requested column absent from the file is
`unity_columns_missing:<file>:<columns>`; one the metadata decodes under another name, decodes from another field or
from two, or holds as an index level is `unity_columns_ambiguous:<file>:<column>`, before any batch is decoded.
Remapped layouts are refused, never read through another column.
Opening, iterating or decoding the Parquet image fails as `training_data_parquet_read_failed:<file path>` (a value its
declared pandas dtype cannot hold, such as -1.95 declared Int8), never a raw Arrow error; domain errors pass unchanged.

USAGE: reader = DatedReader((path,), ("prediction",)); frame = reader.get("2026-01-02")
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq

from numereng.features.scoring._fastops import gather_f32_col_to_f64
from numereng.features.scoring.unity_sources import parquet_source
from numereng.features.training._bounded_parquet import schema_decode
from numereng.features.training.errors import TrainingDataError

_pc: Any = cast(Any, _pc_mod)

# --------------------------------------------------------------------------- #
# Identity and alignment
# --------------------------------------------------------------------------- #

KEYS = ["date", "numerai_ticker"]

_ARROW_TO_NUMPY_DTYPE: dict[pa.DataType, np.dtype[Any]] = {
    pa.float64(): np.dtype("float64"),
    pa.float32(): np.dtype("float32"),
    pa.float16(): np.dtype("float16"),
    pa.int64(): np.dtype("int64"),
    pa.int32(): np.dtype("int32"),
    pa.int16(): np.dtype("int16"),
    pa.int8(): np.dtype("int8"),
    pa.uint64(): np.dtype("uint64"),
    pa.uint32(): np.dtype("uint32"),
    pa.uint16(): np.dtype("uint16"),
    pa.uint8(): np.dtype("uint8"),
}


def _can_use_arrow_fast_path(schema: pa.Schema, empty: pd.DataFrame, requested: Sequence[str]) -> bool:
    """True only when every requested column decodes 1-to-1 from plain Arrow types without pandas coercion."""
    for col in requested:
        arrow_type = schema.field(col).type
        pd_dtype = empty[col].dtype
        if col in KEYS:
            if not (pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)):
                return False
            if pd_dtype != np.dtype("object") and not isinstance(pd_dtype, pd.StringDtype):
                return False
        else:
            expected_np = _ARROW_TO_NUMPY_DTYPE.get(arrow_type)
            if expected_np is None or pd_dtype != expected_np:
                return False
    return True


_WIDE_COLUMN_GROUP_THRESHOLD = 32
_WIDE_COLUMN_GROUP_SIZE = 16
_WIDE_ROW_GROUP_MAX_CELLS = 4_000_000
_EMPTY_BOOL_ARRAY = np.empty(0, dtype=np.bool_)


def _is_plain_arrow_schema_without_pandas_meta(schema: pa.Schema, requested: Sequence[str]) -> bool:
    """True when schema has no pandas metadata, unique names, simple Arrow types, and 1-to-1 requested types."""
    if schema.metadata and b"pandas" in schema.metadata:
        return False
    names = schema.names
    if len(set(names)) != len(names):
        return False
    for field in schema:
        t = field.type
        if not (
            pa.types.is_floating(t)
            or pa.types.is_integer(t)
            or pa.types.is_string(t)
            or pa.types.is_large_string(t)
            or pa.types.is_boolean(t)
            or pa.types.is_binary(t)
            or pa.types.is_large_binary(t)
            or pa.types.is_timestamp(t)
            or pa.types.is_date(t)
        ):
            return False
    for col in requested:
        t = schema.field(col).type
        if col in KEYS:
            if not (pa.types.is_string(t) or pa.types.is_large_string(t)):
                return False
        elif t not in _ARROW_TO_NUMPY_DTYPE:
            return False
    return True


def _is_strictly_sorted_arrow_tickers(tickers_arr: pa.Array) -> bool:
    n = len(tickers_arr)
    if n <= 1:
        return True
    probe = min(n - 1, 8)
    if not bool(_pc.all(_pc.less(tickers_arr.slice(0, probe), tickers_arr.slice(1, probe))).as_py()):
        return False
    if probe == n - 1:
        return True
    return bool(_pc.all(_pc.less(tickers_arr.slice(probe, n - 1 - probe), tickers_arr.slice(probe + 1))).as_py())


def _has_duplicate_sorted_arrow_tickers(sorted_tickers: pa.Array) -> bool:
    n = len(sorted_tickers)
    if n <= 1:
        return False
    return bool(_pc.any(_pc.equal(sorted_tickers.slice(1), sorted_tickers.slice(0, n - 1))).as_py())


def _sort_arrow_tickers(
    tickers_arr: pa.Array,
    *,
    check_duplicates: bool = True,
) -> tuple[pa.Array, np.ndarray | None]:
    if pa.types.is_dictionary(tickers_arr.type) and _is_string_arrow_type(tickers_arr.type.value_type):
        tickers_arr = _pc.cast(tickers_arr, pa.string())
    n = len(tickers_arr)
    if n <= 1 or _is_strictly_sorted_arrow_tickers(tickers_arr):
        return tickers_arr, None
    order_pa = _pc.array_sort_indices(tickers_arr)
    sorted_tickers = tickers_arr.take(order_pa)
    if check_duplicates and _has_duplicate_sorted_arrow_tickers(sorted_tickers):
        raise TrainingDataError("unity_identity_null_or_duplicate")
    raw_order = order_pa.to_numpy(zero_copy_only=False)
    order = raw_order.view(np.int64) if raw_order.dtype == np.uint64 else raw_order.astype(np.int64, copy=False)
    return sorted_tickers, order


@dataclass(frozen=True)
class DateSlice:
    """One complete, validated, ticker-sorted date slice backed by Arrow/NumPy buffers."""

    date: str
    tickers: pa.Array
    order: np.ndarray | None
    table: pa.Table | None
    frame: pd.DataFrame | None
    matrix_f64: np.ndarray | None = None
    matrix_cols: tuple[str, ...] | None = None
    matrix_all_finite: bool | None = None
    tickers_verified_unique: bool = True

    @property
    def n_rows(self) -> int:
        return len(self.tickers)

    def column_float64(self, name: str) -> np.ndarray:
        if self.matrix_f64 is not None and self.matrix_cols is not None:
            idx = self.matrix_cols.index(name)
            return np.ascontiguousarray(self.matrix_f64[:, idx], dtype=np.float64)
        if self.table is not None:
            col = self.table.column(name)
            raw = (
                col.chunk(0).to_numpy(zero_copy_only=False)
                if col.num_chunks == 1
                else col.combine_chunks().to_numpy(zero_copy_only=False)
            )
            arr = raw[self.order] if self.order is not None else raw
            return np.asarray(arr, dtype=np.float64)
        assert self.frame is not None
        return self.frame[name].to_numpy(dtype=np.float64, copy=False)

    def matrix_float64_f_checked(self, columns: Sequence[str]) -> tuple[np.ndarray, bool]:
        if self.matrix_f64 is not None and self.matrix_cols == tuple(columns):
            all_finite = (
                self.matrix_all_finite
                if self.matrix_all_finite is not None
                else bool(np.isfinite(self.matrix_f64).all())
            )
            return self.matrix_f64, all_finite
        if self.table is not None:
            n = len(self.tickers)
            out = np.empty((n, len(columns)), dtype=np.float64, order="F")
            order = self.order
            order_i64 = (
                None
                if order is None
                else (order.view(np.int64) if order.dtype == np.uint64 else np.ascontiguousarray(order, dtype=np.int64))
            )
            use_numba = n >= 1024 and order_i64 is not None
            schema = self.table.schema
            all_finite = True
            checked_finite = use_numba
            for idx, name in enumerate(columns):
                col = self.table.column(schema.get_field_index(name))
                raw = (
                    col.chunk(0).to_numpy(zero_copy_only=False)
                    if col.num_chunks == 1
                    else col.combine_chunks().to_numpy(zero_copy_only=False)
                )
                if use_numba and raw.dtype == np.float32 and raw.flags.c_contiguous:
                    assert order_i64 is not None
                    if not gather_f32_col_to_f64(raw, order_i64, out[:, idx], _EMPTY_BOOL_ARRAY, False):
                        all_finite = False
                else:
                    checked_finite = False
                    out[:, idx] = raw[order] if order is not None else raw
            if not checked_finite:
                all_finite = bool(np.isfinite(out).all())
            return out, all_finite
        assert self.frame is not None
        mat = np.asfortranarray(self.frame[list(columns)].to_numpy(dtype=np.float64, copy=False))
        return mat, bool(np.isfinite(mat).all())

    def matrix_float64_f(self, columns: Sequence[str]) -> np.ndarray:
        return self.matrix_float64_f_checked(columns)[0]

    def to_dataframe(self) -> pd.DataFrame:
        if self.frame is not None:
            return self.frame.reset_index()
        if self.table is not None:
            return self.table.to_pandas()
        assert self.matrix_f64 is not None and self.matrix_cols is not None
        data: dict[str, Any] = {
            "date": [self.date] * len(self.tickers),
            "numerai_ticker": self.tickers.to_pylist(),
        }
        for idx, col in enumerate(self.matrix_cols):
            data[col] = self.matrix_f64[:, idx]
        return pd.DataFrame(data)


def _merge_matrix_slices(first: DateSlice, second: DateSlice) -> DateSlice:
    """Merge two materialized wide DateSlices for the same date spanning a row-group or file boundary."""
    assert first.matrix_f64 is not None and second.matrix_f64 is not None
    assert first.matrix_cols == second.matrix_cols
    t1, t2 = first.tickers, second.tickers
    if t1.type != t2.type:
        target_type = (
            pa.large_string() if pa.types.is_large_string(t1.type) or pa.types.is_large_string(t2.type) else pa.string()
        )
        if t1.type != target_type:
            t1 = _pc.cast(t1, target_type)
        if t2.type != target_type:
            t2 = _pc.cast(t2, target_type)
    combined_tickers = pa.concat_arrays([t1, t2])
    sorted_tickers, order = _sort_arrow_tickers(combined_tickers, check_duplicates=False)
    stacked = np.vstack((first.matrix_f64, second.matrix_f64))
    merged = np.asfortranarray(stacked[order] if order is not None else stacked)
    all_finite = (
        bool(first.matrix_all_finite and second.matrix_all_finite)
        if first.matrix_all_finite is not None and second.matrix_all_finite is not None
        else bool(np.isfinite(merged).all())
    )
    return DateSlice(
        date=first.date,
        tickers=sorted_tickers,
        order=None,
        table=None,
        frame=None,
        matrix_f64=merged,
        matrix_cols=first.matrix_cols,
        matrix_all_finite=all_finite,
        tickers_verified_unique=order is None,
    )


def _build_arrow_date_slice(date: str, table: pa.Table, *, check_duplicates: bool = True) -> DateSlice:
    ticker_col = table.column("numerai_ticker")
    tickers_arr = ticker_col.chunk(0) if ticker_col.num_chunks == 1 else ticker_col.combine_chunks()
    sorted_tickers, order = _sort_arrow_tickers(tickers_arr, check_duplicates=check_duplicates)
    return DateSlice(
        date=date,
        tickers=sorted_tickers,
        order=order,
        table=table,
        frame=None,
        tickers_verified_unique=check_duplicates or order is None,
    )


def _is_string_arrow_type(dtype: pa.DataType) -> bool:
    return bool(pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype))


def _build_pandas_date_slice(date: str, frame: pd.DataFrame) -> DateSlice:
    indexed = dated_index(frame)
    raw_tickers = indexed.index.get_level_values("numerai_ticker")
    tickers_arr = pa.array(raw_tickers.tolist())
    if pa.types.is_dictionary(tickers_arr.type) and _is_string_arrow_type(tickers_arr.type.value_type):
        tickers_arr = _pc.cast(tickers_arr, pa.string())
    n = len(tickers_arr)
    if n > 1 and not bool(_pc.all(_pc.less(tickers_arr.slice(0, n - 1), tickers_arr.slice(1))).as_py()):
        order_pa = _pc.array_sort_indices(tickers_arr)
        tickers_arr = tickers_arr.take(order_pa)
        indexed = indexed.iloc[order_pa.to_numpy(zero_copy_only=False)]
    return DateSlice(date=date, tickers=tickers_arr, order=None, table=None, frame=indexed)


def _concat_arrow_tables(first: pa.Table, second: pa.Table) -> pa.Table:
    if first.schema == second.schema:
        return pa.concat_tables([first, second])
    return pa.concat_tables([first, second], promote_options="permissive")


def dated_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Restore identity columns and reject ambiguous rows before any join."""
    if any(key not in frame.columns and key in frame.index.names for key in KEYS):
        frame = frame.reset_index()
    if any(key not in frame.columns for key in KEYS):
        raise TrainingDataError("unity_identity_columns_missing")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise TrainingDataError("unity_identity_null_or_duplicate")
    return frame.set_index(KEYS)


def attach_dated_columns(
    predictions: pd.DataFrame,
    source: pd.DataFrame,
    columns: Sequence[str],
    *,
    min_overlap_ratio: float = 1.0,
) -> pd.DataFrame:
    """Join requested columns on both keys, preserving prediction row order."""
    left, right = dated_index(predictions), dated_index(source)
    present = left.index.isin(right.index)
    if not present.any() or float(present.mean()) < min_overlap_ratio:
        raise TrainingDataError("unity_dated_join_insufficient_coverage")
    left = left.loc[present].drop(columns=list(columns), errors="ignore")
    block = right.loc[left.index, list(columns)]
    return pd.concat([left, block], axis=1).reset_index()


# --------------------------------------------------------------------------- #
# Date streaming
# --------------------------------------------------------------------------- #


def _typed_read[T](path: Path, read: Callable[..., T], *args: object) -> T:
    """`read(*args)` with any failure to open, iterate or decode the Parquet image (a value its declared pandas dtype
    cannot hold: -1.95 declared Int8) raised as `training_data_parquet_read_failed:<path>`, the reader's typed error;
    domain errors (TrainingDataError) pass unchanged."""
    try:
        return read(*args)
    except TrainingDataError:
        raise
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{path}") from exc


def _validate_parquet_columns(
    path: Path,
    requested: list[str],
    *,
    parquet: pq.ParquetFile | None = None,
) -> tuple[pq.ParquetFile, pa.Schema, bool]:
    if parquet is None:
        parquet = _typed_read(path, lambda path=path: pq.ParquetFile(parquet_source(path)))
    schema = _typed_read(path, lambda parquet=parquet: parquet.schema_arrow)
    missing = set(requested) - set(schema.names)
    if missing:
        raise TrainingDataError(f"unity_columns_missing:{path.name}:{','.join(sorted(missing))}")
    if _is_plain_arrow_schema_without_pandas_meta(schema, requested):
        return parquet, schema, True
    empty, fields = schema_decode(schema, requested, source=path, code=f"unity_columns_ambiguous:{path.name}")
    for column in requested:  # the decode must name the column's own field, as a column of the decoded frame
        if fields.get(column) != column or column not in empty.columns:
            raise TrainingDataError(f"unity_columns_ambiguous:{path.name}:{column}")
    return parquet, schema, _can_use_arrow_fast_path(schema, empty, requested)


def _date_runs_from_arrow(date_col: pa.Array, *, path_name: str) -> tuple[list[int], list[str]]:
    n = len(date_col)
    if n == 1:
        return [0], [str(date_col[0].as_py())]
    neq = _pc.not_equal(date_col.slice(1), date_col.slice(0, n - 1)).to_numpy(zero_copy_only=False)
    boundaries = np.flatnonzero(neq) + 1
    if boundaries.size == 0:
        return [0], [str(date_col[0].as_py())]
    starts = [0, *boundaries.tolist()]
    run_dates = [str(date_col[idx].as_py()) for idx in starts]
    for k in range(1, len(run_dates)):
        if run_dates[k] < run_dates[k - 1]:
            raise TrainingDataError(f"unity_dates_not_sorted:{path_name}")
    return starts, run_dates


def _read_wide_row_group_slices(
    parquet: pq.ParquetFile,
    *,
    path: Path,
    rg_idx: int,
    value_cols: tuple[str, ...],
) -> list[tuple[str, DateSlice]]:
    """Read one wide Parquet row group in 16-column groups directly into F-contiguous float64 matrices."""
    key_tbl = _typed_read(path, parquet.read_row_group, rg_idx, KEYS, False)
    n = key_tbl.num_rows
    if n == 0:
        return []
    d_col = key_tbl.column("date")
    t_col = key_tbl.column("numerai_ticker")
    date_arr = d_col.chunk(0) if d_col.num_chunks == 1 else d_col.combine_chunks()
    ticker_arr = t_col.chunk(0) if t_col.num_chunks == 1 else t_col.combine_chunks()
    if date_arr.null_count > 0 or ticker_arr.null_count > 0:
        raise TrainingDataError("unity_identity_null")
    starts, run_dates = _date_runs_from_arrow(date_arr, path_name=path.name)
    stops = [*starts[1:], n]
    n_cols = len(value_cols)
    run_meta: list[tuple[str, int, int, pa.Array, np.ndarray | None, np.ndarray]] = []
    run_finites: list[bool] = []
    for r_date, r_start, r_stop in zip(run_dates, starts, stops, strict=True):
        sub_tickers = ticker_arr.slice(r_start, r_stop - r_start)
        sorted_tickers, order = _sort_arrow_tickers(sub_tickers, check_duplicates=False)
        out_mat = np.empty((r_stop - r_start, n_cols), dtype=np.float64, order="F")
        run_meta.append((r_date, r_start, r_stop, sorted_tickers, order, out_mat))
        run_finites.append(True)

    for c0 in range(0, n_cols, _WIDE_COLUMN_GROUP_SIZE):
        group_cols = list(value_cols[c0 : c0 + _WIDE_COLUMN_GROUP_SIZE])
        sub = _typed_read(path, parquet.read_row_group, rg_idx, group_cols, False)
        for off in range(len(group_cols)):
            col_arr = sub.column(off)
            raw = (
                col_arr.chunk(0).to_numpy(zero_copy_only=False)
                if col_arr.num_chunks == 1
                else col_arr.combine_chunks().to_numpy(zero_copy_only=False)
            )
            col_idx = c0 + off
            is_f32_contig = raw.dtype == np.float32 and raw.flags.c_contiguous
            for r_idx, (_, r_start, r_stop, _, order, out_mat) in enumerate(run_meta):
                raw_slice = raw[r_start:r_stop]
                n_sub = r_stop - r_start
                if order is not None and is_f32_contig and n_sub >= 1024:
                    if not gather_f32_col_to_f64(raw_slice, order, out_mat[:, col_idx], _EMPTY_BOOL_ARRAY, False):
                        run_finites[r_idx] = False
                else:
                    vals = raw_slice[order] if order is not None else raw_slice
                    out_mat[:, col_idx] = vals
                    if run_finites[r_idx] and not bool(np.isfinite(out_mat[:, col_idx]).all()):
                        run_finites[r_idx] = False
        del sub

    return [
        (
            r_date,
            DateSlice(
                date=r_date,
                tickers=sorted_tickers,
                order=None,
                table=None,
                frame=None,
                matrix_f64=out_mat,
                matrix_cols=value_cols,
                matrix_all_finite=run_finites[r_idx],
                tickers_verified_unique=order is None,
            ),
        )
        for r_idx, (r_date, _, _, sorted_tickers, order, out_mat) in enumerate(run_meta)
    ]


def iter_date_slices(
    paths: Sequence[Path],
    columns: Sequence[str],
    *,
    preopened: dict[Path, pq.ParquetFile] | None = None,
) -> Iterator[tuple[str, DateSlice]]:
    """Stream complete ticker-sorted date slices directly from Arrow batches (with exact pandas fallback)."""
    requested = list(dict.fromkeys([*KEYS, *columns]))
    value_cols = tuple(col for col in requested if col not in KEYS)
    previous: str | None = None
    pending_date: str | None = None
    pending_table: pa.Table | None = None
    pending_matrix: DateSlice | None = None
    pending_frame: pd.DataFrame | None = None

    def _verify_unique(slc: DateSlice) -> DateSlice:
        if not slc.tickers_verified_unique and _has_duplicate_sorted_arrow_tickers(slc.tickers):
            raise TrainingDataError("unity_identity_null_or_duplicate")
        return slc

    def _emit_pending() -> tuple[str, DateSlice]:
        nonlocal previous, pending_date, pending_table, pending_matrix, pending_frame
        assert pending_date is not None
        if previous is not None and pending_date <= previous:
            raise TrainingDataError("unity_dates_overlap_or_unsorted")
        if pending_matrix is not None:
            slc = _verify_unique(pending_matrix)
        elif pending_table is not None:
            slc = _build_arrow_date_slice(pending_date, pending_table)
        else:
            assert pending_frame is not None
            slc = _build_pandas_date_slice(pending_date, pending_frame)
        emitted_date = pending_date
        previous = emitted_date
        pending_date = None
        pending_table = None
        pending_matrix = None
        pending_frame = None
        return emitted_date, slc

    for path in paths:
        pf_hint = preopened.get(path) if preopened is not None else None
        parquet, schema, use_arrow = _validate_parquet_columns(path, requested, parquet=pf_hint)
        if use_arrow:
            can_wide_group = len(value_cols) >= _WIDE_COLUMN_GROUP_THRESHOLD and all(
                schema.field(col).type in (pa.float32(), pa.float64()) for col in value_cols
            )
            num_rgs = parquet.num_row_groups
            for rg_idx in range(num_rgs):
                rg_rows = parquet.metadata.row_group(rg_idx).num_rows
                if rg_rows == 0:
                    continue
                if (
                    can_wide_group
                    and pending_table is None
                    and pending_frame is None
                    and rg_rows <= 32768
                    and rg_rows * len(value_cols) <= _WIDE_ROW_GROUP_MAX_CELLS
                ):
                    rg_slices = _read_wide_row_group_slices(parquet, path=path, rg_idx=rg_idx, value_cols=value_cols)
                    if not rg_slices:
                        continue
                    first_date, first_slice = rg_slices[0]
                    start_idx = 0
                    if pending_date is not None:
                        if first_date < pending_date:
                            raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
                        if first_date == pending_date:
                            assert pending_matrix is not None
                            pending_matrix = _merge_matrix_slices(pending_matrix, first_slice)
                            if len(rg_slices) == 1:
                                continue
                            yield _emit_pending()
                            start_idx = 1
                        else:
                            yield _emit_pending()
                    for r_idx in range(start_idx, len(rg_slices) - 1):
                        r_date, r_slice = rg_slices[r_idx]
                        if previous is not None and r_date <= previous:
                            raise TrainingDataError("unity_dates_overlap_or_unsorted")
                        yield r_date, _verify_unique(r_slice)
                        previous = r_date
                    pending_date, pending_matrix = rg_slices[-1]
                    continue

                if rg_rows <= 32768:
                    chunk_batches: Iterator[pa.Table | pa.RecordBatch] = iter(
                        (_typed_read(path, parquet.read_row_group, rg_idx, requested, False),)
                    )
                else:
                    chunk_batches = parquet.iter_batches(
                        batch_size=32768, row_groups=[rg_idx], columns=requested, use_threads=False
                    )

                while (chunk := _typed_read(path, next, chunk_batches, None)) is not None:
                    n = chunk.num_rows
                    if n == 0:
                        continue
                    is_table = isinstance(chunk, pa.Table)
                    if is_table:
                        d_col = chunk.column("date")
                        t_col = chunk.column("numerai_ticker")
                        date_col = d_col.chunk(0) if d_col.num_chunks == 1 else d_col.combine_chunks()
                        ticker_col = t_col.chunk(0) if t_col.num_chunks == 1 else t_col.combine_chunks()
                    else:
                        date_col = chunk.column("date")
                        ticker_col = chunk.column("numerai_ticker")
                    if date_col.null_count > 0 or ticker_col.null_count > 0:
                        raise TrainingDataError("unity_identity_null")
                    starts, run_dates = _date_runs_from_arrow(date_col, path_name=path.name)
                    first_date = run_dates[0]
                    start_run_idx = 0
                    if pending_date is not None:
                        if first_date < pending_date:
                            raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
                        if first_date == pending_date:
                            first_stop = starts[1] if len(starts) > 1 else n
                            head_tbl = (
                                chunk.slice(0, first_stop)
                                if is_table
                                else pa.Table.from_batches([chunk.slice(0, first_stop)])
                            )
                            if pending_matrix is not None:
                                head_slice = _build_arrow_date_slice(pending_date, head_tbl, check_duplicates=False)
                                head_mat, head_fin = head_slice.matrix_float64_f_checked(value_cols)
                                pending_matrix = _merge_matrix_slices(
                                    pending_matrix,
                                    DateSlice(
                                        date=pending_date,
                                        tickers=head_slice.tickers,
                                        order=None,
                                        table=None,
                                        frame=None,
                                        matrix_f64=head_mat,
                                        matrix_cols=value_cols,
                                        matrix_all_finite=head_fin,
                                        tickers_verified_unique=head_slice.tickers_verified_unique,
                                    ),
                                )
                            elif pending_table is not None:
                                try:
                                    pending_table = _concat_arrow_tables(pending_table, head_tbl)
                                except (pa.ArrowTypeError, pa.ArrowInvalid):
                                    pending_frame = pd.concat(
                                        [pending_table.to_pandas(), head_tbl.to_pandas()],
                                        ignore_index=True,
                                    )
                                    pending_table = None
                            else:
                                assert pending_frame is not None
                                pending_frame = pd.concat([pending_frame, head_tbl.to_pandas()], ignore_index=True)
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
                        r_tbl = (
                            chunk.slice(r_start, r_stop - r_start)
                            if is_table
                            else pa.Table.from_batches([chunk.slice(r_start, r_stop - r_start)])
                        )
                        yield r_date, _build_arrow_date_slice(r_date, r_tbl)
                        previous = r_date
                    last_start = starts[-1]
                    pending_date = run_dates[-1]
                    pending_table = (
                        chunk.slice(last_start, n - last_start)
                        if is_table
                        else pa.Table.from_batches([chunk.slice(last_start, n - last_start)])
                    )
                    pending_matrix = None
                    pending_frame = None
        else:
            batches = parquet.iter_batches(batch_size=32768, columns=requested, use_threads=False)
            if pending_matrix is not None:
                pending_frame = pending_matrix.to_dataframe()
                pending_matrix = None
            elif pending_table is not None:
                pending_frame = pending_table.to_pandas()
                pending_table = None
            while (batch := _typed_read(path, next, batches, None)) is not None:
                frame = _typed_read(path, batch.to_pandas)
                if frame.empty:
                    continue
                if frame[KEYS].isna().any().any():
                    raise TrainingDataError("unity_identity_null")
                if isinstance(frame["date"].dtype, pd.CategoricalDtype):
                    frame = frame.copy()
                    frame["date"] = frame["date"].astype(str)
                if not frame["date"].is_monotonic_increasing:
                    raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
                if pending_frame is not None:
                    frame = pd.concat([pending_frame, frame], ignore_index=True)
                    if isinstance(frame["date"].dtype, pd.CategoricalDtype):
                        frame["date"] = frame["date"].astype(str)
                    if not frame["date"].is_monotonic_increasing:
                        raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
                dates = frame["date"].to_numpy()
                starts_arr = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1]
                for start, stop in zip(starts_arr[:-1], starts_arr[1:], strict=True):
                    group = frame.iloc[start:stop].copy()
                    date = str(group["date"].iloc[0])
                    if previous is not None and date <= previous:
                        raise TrainingDataError("unity_dates_overlap_or_unsorted")
                    yield date, _build_pandas_date_slice(date, group)
                    previous = date
                pending_frame = frame.iloc[starts_arr[-1] :].copy()
                pending_date = str(pending_frame["date"].iloc[0])
    if pending_date is not None:
        if (
            pending_matrix is not None
            or (pending_table is not None and pending_table.num_rows > 0)
            or (pending_frame is not None and not pending_frame.empty)
        ):
            yield _emit_pending()


class DatedSliceReader:
    """Advance a sorted columnar sidecar stream alongside increasing prediction dates."""

    def __init__(
        self,
        paths: Sequence[Path],
        columns: Sequence[str],
        *,
        preopened: dict[Path, pq.ParquetFile] | None = None,
    ) -> None:
        self.iterator = iter_date_slices(paths, columns, preopened=preopened)
        self.current: tuple[str, DateSlice] | None = next(self.iterator, None)

    def get(self, date: str) -> DateSlice | None:
        while self.current is not None and self.current[0] < date:
            self.current = next(self.iterator, None)
        return self.current[1] if self.current is not None and self.current[0] == date else None


def iter_dates(paths: Sequence[Path], columns: Sequence[str]) -> Iterator[tuple[str, pd.DataFrame]]:
    """Decode at most one Arrow batch plus one date; reject unsorted sources. The Parquet open, the batch iteration
    and every batch decode are typed (_typed_read) inline, so each batch and its decoded frame live exactly as long as
    in the unguarded loop: a decoded batch concatenated with the pending date is released then (a generator that held
    it raised the frozen bench's large-lane peak RSS, repair-26)."""
    requested = list(dict.fromkeys([*KEYS, *columns]))
    previous: str | None = None
    pending: pd.DataFrame | None = None
    for path in paths:
        parquet, _, _ = _validate_parquet_columns(path, requested)
        batches = parquet.iter_batches(batch_size=32768, columns=requested, use_threads=False)
        while (batch := _typed_read(path, next, batches, None)) is not None:
            frame = _typed_read(path, batch.to_pandas)
            if frame[KEYS].isna().any().any():
                raise TrainingDataError("unity_identity_null")
            if not frame["date"].is_monotonic_increasing:
                raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
            if pending is not None:
                frame = pd.concat([pending, frame], ignore_index=True)
                if not frame["date"].is_monotonic_increasing:
                    raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
            dates = frame["date"].to_numpy()
            starts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1]
            for start, stop in zip(starts[:-1], starts[1:], strict=True):
                group = frame.iloc[start:stop].copy()
                date = str(group["date"].iloc[0])
                if previous is not None and date <= previous:
                    raise TrainingDataError("unity_dates_overlap_or_unsorted")
                if group["numerai_ticker"].duplicated().any():
                    raise TrainingDataError("unity_identity_null_or_duplicate")
                yield date, group
                previous = date
            pending = frame.iloc[starts[-1] :].copy()
    if pending is not None and not pending.empty:
        date = str(pending["date"].iloc[0])
        if previous is not None and date <= previous:
            raise TrainingDataError("unity_dates_overlap_or_unsorted")
        if pending["numerai_ticker"].duplicated().any():
            raise TrainingDataError("unity_identity_null_or_duplicate")
        yield date, pending


class DatedReader:
    """Advance a sorted sidecar stream alongside increasing prediction dates."""

    def __init__(self, paths: Sequence[Path], columns: Sequence[str]) -> None:
        self.iterator = iter_dates(paths, columns)
        self.current: tuple[str, pd.DataFrame] | None = next(self.iterator, None)

    def get(self, date: str) -> pd.DataFrame | None:
        while self.current is not None and self.current[0] < date:
            self.current = next(self.iterator, None)
        return self.current[1] if self.current is not None and self.current[0] == date else None
