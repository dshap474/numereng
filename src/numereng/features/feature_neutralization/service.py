"""Feature-neutralization business logic."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq

from numereng.features.feature_neutralization._exact_rank import (
    RCOND,
    ExactRankResourceError,
    FastPathRankUncertifiedError,
    rank_neutralized_block,
)
from numereng.features.feature_neutralization._kernels import (
    CertifiedOlsResult,
    gather_f32_col_row_sq,
    gather_f64_col_row_sq,
    group_codes_i64,
    scan_and_gather_4_f32_by_order,
    scan_and_gather_f32_by_order,
    scan_and_gather_f64_by_order,
    scan_f32_finiteness,
    scan_f64_finiteness,
    solve_ols_certified,
)
from numereng.features.feature_neutralization.contracts import (
    NeutralizationMode,
    NeutralizationResult,
    NeutralizePredictionsRequest,
)
from numereng.features.feature_neutralization.io import (
    arrow_col_to_string_array,
    ensure_unique_join_keys,
    factorize_normalized_eras,
    factorize_normalized_eras_arrow,
    normalize_join_keys,
    read_table,
    resolve_neutralizer_path,
    resolve_output_path,
    resolve_predictions_path,
    resolve_run_predictions_path,
    write_arrow_table,
    write_table,
)
from numereng.features.scoring._fastops import _rank_average_fraction_full_1d

_pc: Any = cast(Any, _pc_mod)

_KEY_COLS = ("era", "id")
_NEUT_PARQUET_COL_CHUNK = 4
_ORIG_NUMERAI_TOOLS_NEUTRALIZE: Any = None


def __getattr__(name: str) -> Any:
    global _ORIG_NUMERAI_TOOLS_NEUTRALIZE
    if name == "numerai_tools_neutralize":
        from numerai_tools.scoring import neutralize as _nt_neutralize

        _ORIG_NUMERAI_TOOLS_NEUTRALIZE = _nt_neutralize
        globals()["numerai_tools_neutralize"] = _nt_neutralize
        return _nt_neutralize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _has_custom_numerai_tools_neutralize() -> bool:
    fn = globals().get("numerai_tools_neutralize")
    return fn is not None and fn is not _ORIG_NUMERAI_TOOLS_NEUTRALIZE


class NeutralizationError(Exception):
    """Base error for feature-neutralization workflows."""


class NeutralizationValidationError(NeutralizationError):
    """Raised when neutralization inputs are invalid."""


class NeutralizationDataError(NeutralizationError):
    """Raised when neutralization data cannot be aligned/processed."""


class NeutralizationExecutionError(NeutralizationError):
    """Raised when neutralization math fails."""


def _is_numeric_arrow_type(dtype: pa.DataType) -> bool:
    return bool(pa.types.is_integer(dtype) or pa.types.is_floating(dtype))


def _is_key_arrow_type(dtype: pa.DataType) -> bool:
    if pa.types.is_dictionary(dtype):
        return _is_key_arrow_type(dtype.value_type)
    return bool(pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_integer(dtype))


def _parse_clean_pandas_meta(schema: pa.Schema) -> dict[str, Any] | None | bool:
    """Return parsed pandas metadata dict if clean (range-only index, unique names), None if absent, False if exotic."""
    names = schema.names
    if len(set(names)) != len(names):
        return False
    if not schema.metadata or b"pandas" not in schema.metadata:
        return None
    try:
        meta = json.loads(schema.metadata[b"pandas"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(meta, dict):
        return False
    index_cols = meta.get("index_columns", [])
    if not isinstance(index_cols, list):
        return False
    for idx_entry in index_cols:
        if not (isinstance(idx_entry, dict) and idx_entry.get("kind") == "range"):
            return False
    col_entries = meta.get("columns", [])
    if not isinstance(col_entries, list):
        return False
    for entry in col_entries:
        if not isinstance(entry, dict):
            return False
        if entry.get("field_name") != entry.get("name"):
            return False
        if entry.get("pandas_type") in {"categorical", "mixed", "mixed-integer", "complex"}:
            return False
    return meta


def _resolve_neutralizer_columns_from_schema(
    *,
    schema: pa.Schema,
    neutralizer_cols: tuple[str, ...] | None,
) -> tuple[tuple[str, ...] | None, str | None]:
    """Resolve neutralizer columns directly from an Arrow schema.

    Returns `(selected_cols, error_message)`:
    - `(tuple, None)` on clean Arrow resolution,
    - `(None, "error_msg")` when a deterministic validation error is known from the schema,
    - `(None, None)` when an ambiguous Arrow type requires falling back to pandas inspection.
    """
    name_to_field = {field.name: field for field in schema}
    if neutralizer_cols is not None:
        cleaned = tuple(col for col in (item.strip() for item in neutralizer_cols) if col)
        if not cleaned:
            return None, "neutralization_neutralizer_columns_empty"
        missing = [col for col in cleaned if col not in name_to_field]
        if missing:
            return None, f"neutralization_neutralizer_columns_missing:{','.join(missing)}"
        non_numeric: list[str] = []
        for col in cleaned:
            if col in _KEY_COLS:
                non_numeric.append(col)
                continue
            dtype = name_to_field[col].type
            if _is_numeric_arrow_type(dtype):
                continue
            if pa.types.is_null(dtype) or pa.types.is_dictionary(dtype) or pa.types.is_decimal(dtype):
                return None, None
            non_numeric.append(col)
        if non_numeric:
            return None, f"neutralization_neutralizer_columns_non_numeric:{','.join(non_numeric)}"
        return cleaned, None

    selected: list[str] = []
    for field in schema:
        if not field.name.startswith("feature_"):
            continue
        dtype = field.type
        if _is_numeric_arrow_type(dtype):
            selected.append(field.name)
        elif pa.types.is_null(dtype) or pa.types.is_dictionary(dtype) or pa.types.is_decimal(dtype):
            return None, None
    if not selected:
        return None, "neutralization_neutralizer_columns_missing_numeric"
    return tuple(selected), None


def _validate_arrow_unique_keys(
    era_col: pa.Array | pa.ChunkedArray,
    id_col: pa.Array | pa.ChunkedArray,
) -> tuple[np.ndarray, list[str], pa.Array, np.ndarray, np.ndarray]:
    """Validate non-null unique `(era, id)` Arrow keys; return era factorization, string IDs, and era grouping."""
    try:
        era_codes, era_uniques = factorize_normalized_eras_arrow(era_col, col_name="era")
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc
    if id_col.null_count > 0:
        raise NeutralizationValidationError("neutralization_join_key_contains_null:id")
    id_arr = arrow_col_to_string_array(id_col)
    n_eras = len(era_uniques)
    offsets, order = group_codes_i64(era_codes, n_eras)
    id_by_era = id_arr.take(order) if len(id_arr) > 0 else id_arr
    for g in range(n_eras):
        s, e = int(offsets[g]), int(offsets[g + 1])
        if e - s > 1:
            sub = id_by_era.slice(s, e - s)
            if len(_pc.unique(sub)) != (e - s):
                raise NeutralizationValidationError("neutralization_neutralizer_keys_duplicated")
    return era_codes, era_uniques, id_by_era, offsets, order


def _extract_arrow_numeric_col_spec(
    col: pa.ChunkedArray,
) -> tuple[np.ndarray, bool]:
    """Extract a compact single-chunk NumPy view of a numeric Arrow column and validate finiteness.

    Returns `(raw_array, has_nan_or_null)`. Raises `NeutralizationDataError` on +/-inf.
    """
    if col.num_chunks == 0:
        return np.empty(0, dtype=np.float64), False
    arr = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
    dtype = arr.type
    has_nulls = arr.null_count > 0
    if pa.types.is_float32(dtype):
        raw = arr.to_numpy(zero_copy_only=False)
        status = scan_f32_finiteness(np.ascontiguousarray(raw, dtype=np.float32))
        if status == 2:
            raise NeutralizationDataError("neutralization_neutralizers_non_finite")
        return raw, (status == 1 or has_nulls)
    if pa.types.is_float64(dtype):
        raw = arr.to_numpy(zero_copy_only=False)
        status = scan_f64_finiteness(np.ascontiguousarray(raw, dtype=np.float64))
        if status == 2:
            raise NeutralizationDataError("neutralization_neutralizers_non_finite")
        return raw, (status == 1 or has_nulls)
    if pa.types.is_floating(dtype):
        raw64 = np.asarray(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False), dtype=np.float64)
        status = scan_f64_finiteness(raw64)
        if status == 2:
            raise NeutralizationDataError("neutralization_neutralizers_non_finite")
        return raw64, (status == 1 or has_nulls)
    if pa.types.is_integer(dtype):
        if has_nulls:
            raw64 = np.asarray(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False), dtype=np.float64)
            return raw64, True
        return arr.to_numpy(zero_copy_only=False), False
    raw64 = np.asarray(arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False), dtype=np.float64)
    status = scan_f64_finiteness(raw64)
    if status == 2:
        raise NeutralizationDataError("neutralization_neutralizers_non_finite")
    return raw64, (status == 1 or has_nulls)


def _gather_design_block(
    *,
    col_specs: list[tuple[np.ndarray, bool]],
    neut_rows: np.ndarray,
    design_out: np.ndarray,
    row_sq_buf: np.ndarray,
) -> tuple[float, float]:
    """Gather selected neutralizer columns into F-contiguous `design_out`; return `(max_a, max_row_norm)`."""
    n = neut_rows.shape[0]
    m = design_out.shape[1]
    row_sq = row_sq_buf[:n]
    row_sq.fill(1.0)
    max_a = 1.0
    pos_i64 = neut_rows if neut_rows.dtype == np.int64 else np.ascontiguousarray(neut_rows, dtype=np.int64)
    for j, (raw, zero_fill_nan) in enumerate(col_specs):
        dst = design_out[:, j]
        if raw.dtype == np.float32 and raw.flags.c_contiguous:
            col_max = gather_f32_col_row_sq(raw, pos_i64, dst, row_sq, zero_fill_nan)
            if col_max > max_a:
                max_a = col_max
        elif raw.dtype == np.float64 and raw.flags.c_contiguous:
            col_max = gather_f64_col_row_sq(raw, pos_i64, dst, row_sq, zero_fill_nan)
            if col_max > max_a:
                max_a = col_max
        else:
            gathered = np.asarray(raw[pos_i64], dtype=np.float64)
            if zero_fill_nan:
                np.nan_to_num(gathered, copy=False, nan=0.0)
            dst[:] = gathered
            if n > 0:
                col_max = float(np.max(np.abs(dst)))
                if col_max > max_a:
                    max_a = col_max
            row_sq += dst * dst
    design_out[:, m - 1] = 1.0
    return max_a, (math.sqrt(float(np.max(row_sq))) if n > 0 else 0.0)


def load_neutralizer_table(
    *,
    neutralizer_path: str | Path,
    neutralizer_cols: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Load one neutralizer table and resolve selected neutralizer columns."""

    try:
        resolved_path = resolve_neutralizer_path(neutralizer_path)
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc

    try:
        pf = pq.ParquetFile(resolved_path, pre_buffer=False)
        schema = pf.schema_arrow
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{neutralizer_path}") from exc

    meta_state = _parse_clean_pandas_meta(schema)
    if meta_state is not False:
        required_cols = ["era", "id"]
        missing = [col for col in required_cols if col not in schema.names]
        if missing:
            raise NeutralizationValidationError(f"neutralization_neutralizer_missing_columns:{','.join(missing)}")

        era_t = schema.field("era").type
        id_t = schema.field("id").type
        if _is_key_arrow_type(era_t) and _is_key_arrow_type(id_t):
            selected_cols, col_err = _resolve_neutralizer_columns_from_schema(
                schema=schema,
                neutralizer_cols=neutralizer_cols,
            )
            if col_err is not None:
                # Preserve exact validation order: validate non-null unique (era, id) keys before raising col_err.
                try:
                    key_tbl = pf.read(columns=["era", "id"], use_threads=False)
                except Exception as exc:  # pragma: no cover - defensive IO guard
                    raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{neutralizer_path}") from exc
                _validate_arrow_unique_keys(key_tbl.column("era"), key_tbl.column("id"))
                raise NeutralizationValidationError(col_err)

            if selected_cols is not None:
                unique_cols = list(dict.fromkeys(selected_cols))
                try:
                    key_tbl = pf.read(columns=["era", "id"], use_threads=False)
                except Exception as exc:  # pragma: no cover - defensive IO guard
                    raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{neutralizer_path}") from exc

                era_codes, era_uniques, _, _, _ = _validate_arrow_unique_keys(
                    key_tbl.column("era"), key_tbl.column("id")
                )
                id_arr = arrow_col_to_string_array(key_tbl.column("id"))
                era_np = (
                    np.asarray(era_uniques, dtype=object)[era_codes] if era_codes.size else np.empty(0, dtype=object)
                )
                id_np = id_arr.to_pandas().to_numpy(dtype=object, copy=False)
                del key_tbl
                data: dict[str, Any] = {"era": era_np, "id": id_np}
                for start_c in range(0, len(unique_cols), _NEUT_PARQUET_COL_CHUNK):
                    chunk_cols = unique_cols[start_c : start_c + _NEUT_PARQUET_COL_CHUNK]
                    try:
                        chunk_tbl = pf.read(columns=chunk_cols, use_threads=False)
                    except Exception as exc:  # pragma: no cover - defensive IO guard
                        raise NeutralizationDataError(
                            f"neutralization_neutralizer_read_failed:{neutralizer_path}"
                        ) from exc
                    for col in chunk_cols:
                        raw, has_nan = _extract_arrow_numeric_col_spec(chunk_tbl.column(col))
                        if has_nan:
                            filled = np.array(raw, copy=True)
                            np.nan_to_num(filled, copy=False, nan=0.0)
                            data[col] = filled
                        else:
                            data[col] = np.array(raw, copy=True)
                    del chunk_tbl
                payload = pd.DataFrame(data)
                if len(unique_cols) != len(selected_cols):
                    payload = payload[["era", "id", *selected_cols]]
                return payload, selected_cols

    # Fallback path for exotic Parquet schemas (custom index columns, extension/null/dict types).
    try:
        frame = read_table(resolved_path)
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{neutralizer_path}") from exc

    required_cols = ["era", "id"]
    missing = [col for col in required_cols if col not in frame.columns]
    if missing:
        raise NeutralizationValidationError(f"neutralization_neutralizer_missing_columns:{','.join(missing)}")

    try:
        normalized = normalize_join_keys(frame)
        ensure_unique_join_keys(normalized, keys=_KEY_COLS)
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc

    selected_cols = _resolve_neutralizer_columns(frame=normalized, neutralizer_cols=neutralizer_cols)

    payload = normalized[["era", "id", *selected_cols]].copy()
    for col in selected_cols:
        col_values = pd.to_numeric(payload[col], errors="coerce").fillna(0.0)
        if not np.all(np.isfinite(col_values.to_numpy(dtype=float))):
            raise NeutralizationDataError("neutralization_neutralizers_non_finite")
        payload[col] = col_values
    return payload, selected_cols


def _series_to_id_arrow_array(series: pd.Series, *, col_name: str = "id") -> pa.Array:
    if bool(series.isna().any()):
        raise ValueError(f"neutralization_join_key_contains_null:{col_name}")
    if isinstance(series.dtype, pd.ArrowDtype) and pa.types.is_string(series.dtype.pyarrow_dtype):
        chunked = series.array._pa_array
        return chunked.chunk(0) if chunked.num_chunks == 1 else chunked.combine_chunks()
    str_series = series if isinstance(series.dtype, pd.StringDtype) else series.astype(str)
    arr = pa.array(str_series, from_pandas=True)
    return arrow_col_to_string_array(arr)


def _extract_pandas_neut_col_array(series: pd.Series) -> tuple[np.ndarray, np.ndarray | None]:
    """Return `(numeric_array, optional_na_bool_mask)` without copying clean float32/float64 columns."""
    if pd.api.types.is_extension_array_dtype(series.dtype):
        na_mask = series.isna().to_numpy(dtype=np.bool_, copy=False)
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        return arr, na_mask
    arr = series.to_numpy(copy=False)
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        return arr, None
    if np.issubdtype(arr.dtype, np.integer):
        return arr, None
    return np.asarray(arr, dtype=np.float64), None


def neutralize_prediction_frame(
    *,
    predictions: pd.DataFrame,
    neutralizers: pd.DataFrame,
    neutralizer_cols: tuple[str, ...],
    proportion: float = 0.5,
    mode: NeutralizationMode = "era",
    rank_output: bool = True,
) -> pd.DataFrame:
    """Neutralize one prediction dataframe using provided neutralizer data."""

    _validate_proportion(proportion)
    _validate_mode(mode)

    if predictions.empty:
        raise NeutralizationDataError("neutralization_predictions_empty")

    required_pred_cols = ["era", "id", "prediction"]
    missing_pred_cols = [col for col in required_pred_cols if col not in predictions.columns]
    if missing_pred_cols:
        raise NeutralizationValidationError(f"neutralization_predictions_missing_columns:{','.join(missing_pred_cols)}")

    if not neutralizer_cols:
        raise NeutralizationValidationError("neutralization_neutralizer_columns_empty")

    required_neutralizer_cols = ["era", "id", *neutralizer_cols]
    missing_neutralizer_cols = [col for col in required_neutralizer_cols if col not in neutralizers.columns]
    if missing_neutralizer_cols:
        raise NeutralizationValidationError(
            f"neutralization_neutralizer_missing_columns:{','.join(missing_neutralizer_cols)}"
        )

    unique_neut_cols = list(dict.fromkeys(neutralizer_cols))
    non_numeric_cols = [col for col in unique_neut_cols if not _is_numeric_neutralizer_series(neutralizers[col])]
    if non_numeric_cols:
        raise NeutralizationValidationError(
            f"neutralization_neutralizer_columns_non_numeric:{','.join(non_numeric_cols)}"
        )

    pred_series = predictions["prediction"]
    if (
        bool(pd.api.types.is_complex_dtype(pred_series))
        or bool(pd.api.types.is_bool_dtype(pred_series))
        or (
            pred_series.dtype == object
            and any(isinstance(v, (complex, np.complexfloating, bool, np.bool_)) for v in pred_series)
        )
    ):
        raise NeutralizationDataError("neutralization_predictions_non_numeric")
    pred_numeric = pd.to_numeric(pred_series, errors="coerce")
    if bool(pd.api.types.is_complex_dtype(pred_numeric)):
        raise NeutralizationDataError("neutralization_predictions_non_numeric")
    if bool(pred_numeric.isna().any()):
        raise NeutralizationDataError("neutralization_predictions_contains_nan")
    y_values = np.asarray(pred_numeric.to_numpy(dtype=float), dtype=float)
    if not np.all(np.isfinite(y_values)):
        raise NeutralizationDataError("neutralization_predictions_non_finite")

    try:
        p_era_codes, p_era_uniques = factorize_normalized_eras(predictions["era"], col_name="era")
        p_id_arr = _series_to_id_arrow_array(predictions["id"], col_name="id")
        n_era_codes, n_era_uniques = factorize_normalized_eras(neutralizers["era"], col_name="era")
        n_id_arr = _series_to_id_arrow_array(neutralizers["id"], col_name="id")
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc

    n_offsets, n_order = group_codes_i64(n_era_codes, len(n_era_uniques))
    n_id_by_era = n_id_arr.take(n_order) if len(n_id_arr) > 0 else n_id_arr
    for g in range(len(n_era_uniques)):
        s, e = int(n_offsets[g]), int(n_offsets[g + 1])
        if e - s > 1:
            sub = n_id_by_era.slice(s, e - s)
            if len(_pc.unique(sub)) != (e - s):
                raise NeutralizationValidationError("neutralization_neutralizer_keys_duplicated")

    p_offsets, p_order = group_codes_i64(p_era_codes, len(p_era_uniques))
    p_id_by_era = p_id_arr.take(p_order) if len(p_id_arr) > 0 else p_id_arr

    # Align per-era using Arrow hash lookups, tracking exact row-level missing + NaN counts.
    n_preds = len(predictions)
    neut_era_map = {era: idx for idx, era in enumerate(n_era_uniques)}
    positions = np.full(n_preds, -1, dtype=np.int64)
    per_era_aligned: list[tuple[np.ndarray, np.ndarray]] = []
    any_unmatched = False
    for p_g, era_str in enumerate(p_era_uniques):
        p_s, p_e = int(p_offsets[p_g]), int(p_offsets[p_g + 1])
        p_rows = p_order[p_s:p_e]
        n_g = neut_era_map.get(era_str)
        if n_g is None:
            any_unmatched = True
            continue
        n_s, n_e = int(n_offsets[n_g]), int(n_offsets[n_g + 1])
        rel_idx = _pc.index_in(p_id_by_era.slice(p_s, p_e - p_s), value_set=n_id_by_era.slice(n_s, n_e - n_s))
        n_slice_order = n_order[n_s:n_e]
        if rel_idx.null_count > 0:
            any_unmatched = True
            rel_pd = rel_idx.to_numpy(zero_copy_only=False)
            valid_m = ~np.isnan(rel_pd)
            if bool(np.any(valid_m)):
                positions[p_rows[valid_m]] = n_slice_order[rel_pd[valid_m].astype(np.int64)]
        else:
            n_rows = n_slice_order[rel_idx.to_numpy(zero_copy_only=False)]
            positions[p_rows] = n_rows
            per_era_aligned.append((p_rows, n_rows))

    col_cache: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        col: _extract_pandas_neut_col_array(neutralizers[col]) for col in unique_neut_cols
    }

    if any_unmatched:
        unmatched = positions < 0
        matched_pos = positions[~unmatched]
        if matched_pos.size:
            nan_any = np.zeros(matched_pos.size, dtype=np.bool_)
            for col in unique_neut_cols:
                arr, na_mask = col_cache[col]
                if na_mask is not None:
                    nan_any |= na_mask[matched_pos]
                elif np.issubdtype(arr.dtype, np.floating):
                    nan_any |= np.isnan(arr[matched_pos])
            matched_nan = int(nan_any.sum())
        else:
            matched_nan = 0
        missing_rows = int(unmatched.sum()) + matched_nan
    else:
        nan_any = np.zeros(n_preds, dtype=np.bool_)
        for col in unique_neut_cols:
            arr, na_mask = col_cache[col]
            if na_mask is not None:
                nan_any |= na_mask[positions]
            elif np.issubdtype(arr.dtype, np.floating):
                nan_any |= np.isnan(arr[positions])
        missing_rows = int(nan_any.sum())
    if missing_rows > 0:
        raise NeutralizationDataError(f"neutralization_missing_neutralizer_rows:{missing_rows}")

    for col in unique_neut_cols:
        arr, _ = col_cache[col]
        if np.issubdtype(arr.dtype, np.floating):
            matched_vals = arr[positions]
            if not bool(np.isfinite(matched_vals).all()):
                raise NeutralizationDataError("neutralization_neutralizers_non_finite")

    col_specs_ordered: list[tuple[np.ndarray, bool]] = [(col_cache[col][0], False) for col in neutralizer_cols]
    m = len(neutralizer_cols) + 1

    try:
        if not _has_custom_numerai_tools_neutralize():
            neutralized = _neutralize_aligned_compact(
                y_values=y_values,
                col_specs=col_specs_ordered,
                per_era_aligned=per_era_aligned,
                global_neut_positions=positions,
                m=m,
                proportion=proportion,
                mode=mode,
                rank_output=rank_output,
            )
        else:
            x_matrix = np.empty((n_preds, len(neutralizer_cols)), dtype=np.float64)
            for j, (raw, _) in enumerate(col_specs_ordered):
                x_matrix[:, j] = raw[positions]
            era_series = pd.Series(np.asarray(p_era_uniques, dtype=object)[p_era_codes], dtype=object)
            neutralized = _neutralize_values(
                values=y_values,
                neutralizers=x_matrix,
                eras=era_series,
                proportion=proportion,
                mode=mode,
                rank_output=rank_output,
            )
    except NeutralizationError:
        raise
    except Exception as exc:  # pragma: no cover - defensive math guard
        raise NeutralizationExecutionError("neutralization_math_failed") from exc

    output = predictions.copy()
    output["prediction"] = neutralized
    return output


def _neutralize_aligned_compact(
    *,
    y_values: np.ndarray,
    col_specs: list[tuple[np.ndarray, bool]],
    per_era_aligned: list[tuple[np.ndarray, np.ndarray]],
    global_neut_positions: np.ndarray | None,
    m: int,
    proportion: float,
    mode: NeutralizationMode,
    rank_output: bool,
) -> np.ndarray:
    """Execute neutralization directly from compact neutralizer column buffers using one reusable per-era workspace."""
    n_total = y_values.size
    if n_total == 0:
        return np.empty(0, dtype=np.float64)

    if mode == "global":
        if global_neut_positions is None:
            global_neut_positions = np.empty(n_total, dtype=np.int64)
            for p_rows, n_rows in per_era_aligned:
                global_neut_positions[p_rows] = n_rows
        if proportion == 0.0:
            resolved = _neutralize_zero_proportion_block(y_values, rank_output=rank_output)
        else:
            design = np.empty((n_total, m), dtype=np.float64, order="F")
            row_sq_buf = np.empty(n_total, dtype=np.float64)
            max_a, max_row_norm = _gather_design_block(
                col_specs=col_specs,
                neut_rows=global_neut_positions,
                design_out=design,
                row_sq_buf=row_sq_buf,
            )
            resolved = _neutralize_block_fast(
                design=design,
                y_block=y_values,
                proportion=proportion,
                rank_output=rank_output,
                max_row_norm=max_row_norm,
                max_a=max_a,
            )
    else:
        resolved = np.empty(n_total, dtype=np.float64)
        if proportion == 0.0:
            for p_rows, _ in per_era_aligned:
                if p_rows.size == 0:
                    continue
                resolved[p_rows] = _neutralize_zero_proportion_block(y_values[p_rows], rank_output=rank_output)
        else:
            max_n = max((p_rows.size for p_rows, _ in per_era_aligned), default=0)
            flat_design_buf = np.empty(max_n * m, dtype=np.float64)
            row_sq_buf = np.empty(max_n, dtype=np.float64)
            for p_rows, n_rows in per_era_aligned:
                n_e = p_rows.size
                if n_e == 0:
                    continue
                design_e = flat_design_buf[: n_e * m].reshape((n_e, m), order="F")
                max_a, max_row_norm = _gather_design_block(
                    col_specs=col_specs,
                    neut_rows=n_rows,
                    design_out=design_e,
                    row_sq_buf=row_sq_buf,
                )
                resolved[p_rows] = _neutralize_block_fast(
                    design=design_e,
                    y_block=y_values[p_rows],
                    proportion=proportion,
                    rank_output=rank_output,
                    max_row_norm=max_row_norm,
                    max_a=max_a,
                )

    if not np.all(np.isfinite(resolved)):
        raise NeutralizationExecutionError("neutralization_output_non_finite")
    return resolved


def _neutralize_zero_proportion_block(y_block: np.ndarray, *, rank_output: bool) -> np.ndarray:
    n = y_block.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n > 1 and float(np.min(y_block)) == float(np.max(y_block)):
        return np.full(n, np.nan, dtype=np.float64)
    if rank_output:
        return np.asarray(_rank_average_fraction_full_1d(y_block), dtype=np.float64)
    return y_block.copy()


def _raw_ols_wedin_safe(
    *,
    design: np.ndarray,
    ols: CertifiedOlsResult,
    y_work: np.ndarray,
    r_hat: np.ndarray,
) -> bool:
    """Verify Wedin subspace-tilt error between `col(B)` and `S_k(A)` cannot distort raw residuals."""
    sb = ols.spectral_bounds
    if ols.kept >= design.shape[1] or sb.s_drop_hi <= 0.0:
        return True
    tilt_factor = 2.0 * sb.s_drop_hi / max(sb.s_min_lo - sb.s_drop_hi, 0.5 * sb.s_min_lo)
    if y_work.ndim == 1:
        y_norm = float(np.linalg.norm(y_work))
        r_norm = float(np.linalg.norm(r_hat))
        return y_norm == 0.0 or (tilt_factor * y_norm <= 1e-8 * r_norm)
    y_norms = np.linalg.norm(y_work, axis=0)
    r_norms = np.linalg.norm(r_hat, axis=0)
    nz = y_norms > 0.0
    return not bool(np.any(nz)) or bool(np.all(tilt_factor * y_norms[nz] <= 1e-8 * r_norms[nz]))


def _neutralize_block_fast(
    *,
    design: np.ndarray,
    y_block: np.ndarray,
    proportion: float,
    rank_output: bool,
    max_row_norm: float | None = None,
    max_a: float | None = None,
) -> np.ndarray:
    n = y_block.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n > 1 and float(np.min(y_block)) == float(np.max(y_block)):
        return np.full(n, np.nan, dtype=np.float64)
    if proportion == 0.0:
        return _neutralize_zero_proportion_block(y_block, rank_output=rank_output)

    y_work, shift = _scale_y_pow2(y_block)
    ols = solve_ols_certified(design, y_work, rcond=RCOND, max_a=max_a)
    if ols is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            r_hat = y_work - proportion * ols.z_hat
        if not np.all(np.isfinite(r_hat)):
            raise NeutralizationExecutionError("neutralization_output_non_finite")
        if rank_output:
            try:
                return rank_neutralized_block(
                    design=design,
                    y_col=y_work,
                    r_col=r_hat,
                    proportion=proportion,
                    kept=ols.kept,
                    coeffs=ols.coeffs,
                    z_hat=ols.z_hat,
                    y_exact=y_block,
                    spectral_bounds=ols.spectral_bounds,
                    g_hat=ols.g_hat,
                    max_row_norm=max_row_norm,
                )
            except FastPathRankUncertifiedError:
                pass
            except ExactRankResourceError as exc:
                raise NeutralizationExecutionError(str(exc)) from exc
        elif _raw_ols_wedin_safe(design=design, ols=ols, y_work=y_work, r_hat=r_hat):
            if shift != 0:
                with np.errstate(over="ignore"):
                    r_hat = np.ldexp(r_hat, shift)
            return r_hat

    try:
        coeffs, _, kept, singular = np.linalg.lstsq(design, y_work.reshape(-1, 1), rcond=RCOND)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise NeutralizationExecutionError("neutralization_linalg_failed") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        z_hat = design.dot(coeffs)[:, 0]
        r_hat = y_work - proportion * z_hat
    if not np.all(np.isfinite(r_hat)):
        raise NeutralizationExecutionError("neutralization_output_non_finite")
    if rank_output:
        try:
            return rank_neutralized_block(
                design=design,
                y_col=y_work,
                r_col=r_hat,
                proportion=proportion,
                kept=int(kept),
                singular=singular,
                coeffs=coeffs[:, 0],
                z_hat=z_hat,
                y_exact=y_block,
                max_row_norm=max_row_norm,
            )
        except ExactRankResourceError as exc:
            raise NeutralizationExecutionError(str(exc)) from exc
    if shift != 0:
        with np.errstate(over="ignore"):
            r_hat = np.ldexp(r_hat, shift)
    return r_hat


def _replace_prediction_arrow_column(source_table: pa.Table, neutralized: np.ndarray) -> pa.Table:
    """Replace `prediction` with float64 `neutralized`, preserving exact Arrow schema & pandas metadata."""
    idx = source_table.schema.get_field_index("prediction")
    out_table = source_table.set_column(idx, "prediction", pa.array(neutralized, type=pa.float64()))
    if out_table.schema.metadata and b"pandas" in out_table.schema.metadata:
        try:
            meta = json.loads(out_table.schema.metadata[b"pandas"].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            meta = None
        if isinstance(meta, dict) and isinstance(meta.get("columns"), list):
            for col_meta in meta["columns"]:
                if isinstance(col_meta, dict) and col_meta.get("field_name") == "prediction":
                    col_meta["pandas_type"] = "float64"
                    col_meta["numpy_type"] = "float64"
                    col_meta["metadata"] = None
            new_meta = dict(out_table.schema.metadata)
            new_meta[b"pandas"] = json.dumps(meta).encode("utf-8")
            out_table = out_table.replace_schema_metadata(new_meta)
    return out_table


def _scan_neutralizer_cols_finiteness(
    *,
    neut_pf: pq.ParquetFile,
    unique_cols: list[str],
    neutralizer_path: str | Path,
) -> None:
    """Validate readability and finiteness (no +/-inf) across all neutralizer rows without buffering."""
    for start_c in range(0, len(unique_cols), _NEUT_PARQUET_COL_CHUNK):
        chunk_cols = unique_cols[start_c : start_c + _NEUT_PARQUET_COL_CHUNK]
        try:
            chunk_tbl = neut_pf.read(columns=chunk_cols, use_threads=False)
        except Exception as exc:  # pragma: no cover - defensive IO guard
            raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{neutralizer_path}") from exc
        for offset_c in range(len(chunk_cols)):
            _extract_arrow_numeric_col_spec(chunk_tbl.column(offset_c))
        del chunk_tbl
    pa.default_memory_pool().release_unused()


def _try_neutralize_predictions_file_arrow(
    *,
    request: NeutralizePredictionsRequest,
    source_path: Path,
    output_path: Path,
    resolved_neut_path: Path,
    run_id: str | None,
) -> NeutralizationResult | None:
    """Projected PyArrow low-RSS file path; returns None if either Parquet schema requires pandas fallback."""
    if _has_custom_numerai_tools_neutralize():
        return None

    try:
        neut_pf = pq.ParquetFile(resolved_neut_path, pre_buffer=False)
        neut_schema = neut_pf.schema_arrow
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{request.neutralizer_path}") from exc

    if _parse_clean_pandas_meta(neut_schema) is False:
        return None

    missing_neut_keys = [col for col in _KEY_COLS if col not in neut_schema.names]
    if missing_neut_keys:
        raise NeutralizationValidationError(f"neutralization_neutralizer_missing_columns:{','.join(missing_neut_keys)}")
    if not (_is_key_arrow_type(neut_schema.field("era").type) and _is_key_arrow_type(neut_schema.field("id").type)):
        return None

    selected_cols, col_err = _resolve_neutralizer_columns_from_schema(
        schema=neut_schema,
        neutralizer_cols=request.neutralizer_cols,
    )
    if col_err is not None:
        try:
            key_tbl = neut_pf.read(columns=["era", "id"], use_threads=False)
        except Exception as exc:  # pragma: no cover - defensive IO guard
            raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{request.neutralizer_path}") from exc
        _validate_arrow_unique_keys(key_tbl.column("era"), key_tbl.column("id"))
        raise NeutralizationValidationError(col_err)
    if selected_cols is None:
        return None

    # Pre-inspect source Parquet schema before reading neutralizer columns so exotic source files never double-read.
    try:
        src_pf = pq.ParquetFile(source_path, pre_buffer=False)
        src_schema = src_pf.schema_arrow
    except Exception:
        src_pf = None
        src_schema = None

    if src_schema is None or _parse_clean_pandas_meta(src_schema) is False:
        return None
    if all(col in src_schema.names for col in ("era", "id", "prediction")):
        pred_t = src_schema.field("prediction").type
        if not (
            _is_key_arrow_type(src_schema.field("era").type)
            and _is_key_arrow_type(src_schema.field("id").type)
            and (_is_numeric_arrow_type(pred_t) or pa.types.is_boolean(pred_t))
        ):
            return None

    # 1. Read only neutralizer join keys first, validate uniqueness, and group rows by era.
    try:
        neut_key_tbl = neut_pf.read(columns=["era", "id"], use_threads=False)
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise NeutralizationDataError(f"neutralization_neutralizer_read_failed:{request.neutralizer_path}") from exc

    neut_rows = int(neut_key_tbl.num_rows)
    if neut_rows > 2_147_483_647:
        return None
    _, n_era_uniques, n_id_by_era, n_offsets, n_order = _validate_arrow_unique_keys(
        neut_key_tbl.column("era"), neut_key_tbl.column("id")
    )
    del neut_key_tbl

    unique_cols = list(dict.fromkeys(selected_cols))

    # 2. Tentatively read, validate, and align source predictions BEFORE reading neutralizer feature columns so we can
    # gather matched rows directly into prediction order in ONE pass. Defer any source/alignment error until AFTER
    # scanning neutralizer columns so neutralizer read/non-finite errors always retain exact precedence.
    deferred_err: NeutralizationError | None = None
    source_table: pa.Table | None = None
    source_rows = 0
    y_values: np.ndarray | None = None
    p_offsets: np.ndarray | None = None
    p_order: np.ndarray | None = None
    pred_neut_idx: np.ndarray | None = None

    try:
        assert src_pf is not None
        source_table = src_pf.read(use_threads=False)
    except Exception as exc:  # pragma: no cover - defensive IO guard
        deferred_err = NeutralizationDataError(f"neutralization_predictions_read_failed:{source_path}")
        deferred_err.__cause__ = exc

    if deferred_err is None:
        assert source_table is not None
        source_rows = int(source_table.num_rows)
        if source_rows > 2_147_483_647:
            return None
        if source_rows == 0:
            deferred_err = NeutralizationDataError("neutralization_predictions_empty")
        else:
            missing_pred_cols = [col for col in ("era", "id", "prediction") if col not in source_table.column_names]
            if missing_pred_cols:
                deferred_err = NeutralizationValidationError(
                    f"neutralization_predictions_missing_columns:{','.join(missing_pred_cols)}"
                )

    if deferred_err is None:
        assert source_table is not None
        pred_col = source_table.column("prediction")
        if pa.types.is_boolean(pred_col.type):
            deferred_err = NeutralizationDataError("neutralization_predictions_non_numeric")
        elif pred_col.null_count > 0:
            deferred_err = NeutralizationDataError("neutralization_predictions_contains_nan")
        else:
            pred_arr = pred_col.chunk(0) if pred_col.num_chunks == 1 else pred_col.combine_chunks()
            y_values = np.asarray(pred_arr.to_numpy(zero_copy_only=False), dtype=np.float64)
            if bool(np.isnan(y_values).any()):
                deferred_err = NeutralizationDataError("neutralization_predictions_contains_nan")
            elif not bool(np.isfinite(y_values).all()):
                deferred_err = NeutralizationDataError("neutralization_predictions_non_finite")

    if deferred_err is None:
        assert source_table is not None
        try:
            p_era_codes, p_era_uniques = factorize_normalized_eras_arrow(source_table.column("era"), col_name="era")
        except ValueError as exc:
            deferred_err = NeutralizationValidationError(str(exc))
            deferred_err.__cause__ = exc
        else:
            pred_id_col = source_table.column("id")
            if pred_id_col.null_count > 0:
                deferred_err = NeutralizationValidationError("neutralization_join_key_contains_null:id")
            else:
                p_id_arr = arrow_col_to_string_array(pred_id_col)
                p_offsets, p_order = group_codes_i64(p_era_codes, len(p_era_uniques))
                p_id_by_era = p_id_arr.take(p_order) if len(p_id_arr) > 0 else p_id_arr

                # Build direct map `pred_neut_idx` in exact prediction row order:
                # - era mode: contiguous per era `[p_s:p_e]` matching `p_order[p_s:p_e]`
                # - global mode: exact global prediction row order `0..source_rows-1`
                neut_era_map = {era: idx for idx, era in enumerate(n_era_uniques)}
                pred_neut_idx = np.empty(source_rows, dtype=np.int32)
                missing_rows = 0
                is_era_mode = request.mode == "era"
                for p_g, era_str in enumerate(p_era_uniques):
                    p_s, p_e = int(p_offsets[p_g]), int(p_offsets[p_g + 1])
                    n_g = neut_era_map.get(era_str)
                    if n_g is None:
                        missing_rows += p_e - p_s
                        continue
                    n_s, n_e = int(n_offsets[n_g]), int(n_offsets[n_g + 1])
                    rel_idx = _pc.index_in(
                        p_id_by_era.slice(p_s, p_e - p_s), value_set=n_id_by_era.slice(n_s, n_e - n_s)
                    )
                    if rel_idx.null_count > 0:
                        missing_rows += int(rel_idx.null_count)
                        continue
                    rel_np = rel_idx.to_numpy(zero_copy_only=False)
                    matched_neut_rows = n_order[n_s:n_e][rel_np]
                    if is_era_mode:
                        pred_neut_idx[p_s:p_e] = matched_neut_rows
                    else:
                        pred_neut_idx[p_order[p_s:p_e]] = matched_neut_rows
                del p_id_by_era, p_id_arr
                if missing_rows > 0:
                    deferred_err = NeutralizationDataError(f"neutralization_missing_neutralizer_rows:{missing_rows}")

    del n_id_by_era, n_order, n_offsets

    if deferred_err is not None:
        del source_table, y_values, pred_neut_idx
        _scan_neutralizer_cols_finiteness(
            neut_pf=neut_pf,
            unique_cols=unique_cols,
            neutralizer_path=request.neutralizer_path,
        )
        raise deferred_err

    assert source_table is not None and y_values is not None and p_offsets is not None and p_order is not None
    assert pred_neut_idx is not None
    n_p_eras = int(p_offsets.size) - 1

    # Zero-proportion fast path: validate all neutralizer columns for readability & +/-inf without buffering features.
    if request.proportion == 0.0:
        del pred_neut_idx
        _scan_neutralizer_cols_finiteness(
            neut_pf=neut_pf,
            unique_cols=unique_cols,
            neutralizer_path=request.neutralizer_path,
        )
        if request.mode == "global":
            neutralized = _neutralize_zero_proportion_block(y_values, rank_output=request.rank_output)
        else:
            neutralized = np.empty(source_rows, dtype=np.float64)
            for p_g in range(n_p_eras):
                p_s, p_e = int(p_offsets[p_g]), int(p_offsets[p_g + 1])
                if p_e == p_s:
                    continue
                p_rows = p_order[p_s:p_e]
                neutralized[p_rows] = _neutralize_zero_proportion_block(
                    y_values[p_rows], rank_output=request.rank_output
                )
        if not np.all(np.isfinite(neutralized)):
            raise NeutralizationExecutionError("neutralization_output_non_finite")
        out_table = _replace_prediction_arrow_column(source_table, neutralized)
        try:
            write_arrow_table(table=out_table, path=output_path)
        except ValueError as exc:
            raise NeutralizationValidationError(str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive IO guard
            raise NeutralizationDataError(f"neutralization_output_write_failed:{output_path}") from exc
        del out_table, source_table
        pa.default_memory_pool().release_unused()
        return NeutralizationResult(
            source_path=source_path,
            output_path=output_path,
            run_id=run_id,
            neutralizer_path=resolved_neut_path,
            neutralizer_cols=selected_cols,
            proportion=request.proportion,
            mode=request.mode,
            rank_output=request.rank_output,
            source_rows=source_rows,
            neutralizer_rows=neut_rows,
            matched_rows=int(len(neutralized)),
        )

    # 3. Read requested neutralizer columns in small chunks, validating ALL `neut_rows` (including unmatched eras/rows)
    # for +/-inf + zero-filling NaNs + gathering directly into prediction-order compact storage in ONE pass.
    all_f32 = all(pa.types.is_float32(neut_schema.field(col).type) for col in unique_cols)
    if pred_neut_idx.size >= neut_rows:
        seen_neut = np.zeros(neut_rows, dtype=np.bool_)
        seen_neut[pred_neut_idx] = True
        all_neut_visited = bool(seen_neut.all())
        del seen_neut
    else:
        all_neut_visited = False
    f32_buf: np.ndarray | None = None
    f32_col_indices: np.ndarray | None = None
    f32_identity_cols = len(unique_cols) == len(selected_cols)
    pred_cols_ordered: list[np.ndarray] | None = None

    if all_f32:
        f32_buf = np.empty((source_rows, len(unique_cols)), dtype=np.float32, order="F")
        col_to_idx = {col: idx for idx, col in enumerate(unique_cols)}
        for start_c in range(0, len(unique_cols), _NEUT_PARQUET_COL_CHUNK):
            chunk_cols = unique_cols[start_c : start_c + _NEUT_PARQUET_COL_CHUNK]
            try:
                chunk_tbl = neut_pf.read(columns=chunk_cols, use_threads=False)
            except Exception as exc:  # pragma: no cover - defensive IO guard
                raise NeutralizationDataError(
                    f"neutralization_neutralizer_read_failed:{request.neutralizer_path}"
                ) from exc
            raws: list[np.ndarray] = []
            for offset_c in range(len(chunk_cols)):
                c_arr = chunk_tbl.column(offset_c)
                arr = c_arr.chunk(0) if c_arr.num_chunks == 1 else c_arr.combine_chunks()
                raw = np.ascontiguousarray(arr.to_numpy(zero_copy_only=False), dtype=np.float32)
                if not all_neut_visited and scan_f32_finiteness(raw) == 2:
                    raise NeutralizationDataError("neutralization_neutralizers_non_finite")
                raws.append(raw)
            n_ch = len(raws)
            off = 0
            while off + 4 <= n_ch:
                c0 = start_c + off
                ok = scan_and_gather_4_f32_by_order(
                    raws[off],
                    raws[off + 1],
                    raws[off + 2],
                    raws[off + 3],
                    pred_neut_idx,
                    f32_buf[:, c0],
                    f32_buf[:, c0 + 1],
                    f32_buf[:, c0 + 2],
                    f32_buf[:, c0 + 3],
                )
                if not ok:
                    raise NeutralizationDataError("neutralization_neutralizers_non_finite")
                off += 4
            while off < n_ch:
                ok = scan_and_gather_f32_by_order(raws[off], pred_neut_idx, f32_buf[:, start_c + off])
                if not ok:
                    raise NeutralizationDataError("neutralization_neutralizers_non_finite")
                off += 1
            del raws, chunk_tbl
        if not f32_identity_cols:
            f32_col_indices = np.array([col_to_idx[col] for col in selected_cols], dtype=np.int64)
    else:
        col_pred_map: dict[str, np.ndarray] = {}
        for start_c in range(0, len(unique_cols), _NEUT_PARQUET_COL_CHUNK):
            chunk_cols = unique_cols[start_c : start_c + _NEUT_PARQUET_COL_CHUNK]
            try:
                chunk_tbl = neut_pf.read(columns=chunk_cols, use_threads=False)
            except Exception as exc:  # pragma: no cover - defensive IO guard
                raise NeutralizationDataError(
                    f"neutralization_neutralizer_read_failed:{request.neutralizer_path}"
                ) from exc
            for offset_c, col in enumerate(chunk_cols):
                c_arr = chunk_tbl.column(offset_c)
                arr = c_arr.chunk(0) if c_arr.num_chunks == 1 else c_arr.combine_chunks()
                if pa.types.is_float32(arr.type):
                    raw32 = np.ascontiguousarray(arr.to_numpy(zero_copy_only=False), dtype=np.float32)
                    if not all_neut_visited and scan_f32_finiteness(raw32) == 2:
                        raise NeutralizationDataError("neutralization_neutralizers_non_finite")
                    dst32 = np.empty(source_rows, dtype=np.float32)
                    if not scan_and_gather_f32_by_order(raw32, pred_neut_idx, dst32):
                        raise NeutralizationDataError("neutralization_neutralizers_non_finite")
                    col_pred_map[col] = dst32
                elif pa.types.is_integer(arr.type) and arr.null_count == 0:
                    raw_int = arr.to_numpy(zero_copy_only=False)
                    col_pred_map[col] = np.ascontiguousarray(raw_int[pred_neut_idx])
                else:
                    raw64 = np.ascontiguousarray(
                        arr.cast(pa.float64(), safe=False).to_numpy(zero_copy_only=False), dtype=np.float64
                    )
                    if not all_neut_visited and scan_f64_finiteness(raw64) == 2:
                        raise NeutralizationDataError("neutralization_neutralizers_non_finite")
                    dst64 = np.empty(source_rows, dtype=np.float64)
                    if not scan_and_gather_f64_by_order(raw64, pred_neut_idx, dst64):
                        raise NeutralizationDataError("neutralization_neutralizers_non_finite")
                    col_pred_map[col] = dst64
            del chunk_tbl
        pred_cols_ordered = [col_pred_map[col] for col in selected_cols]
        del col_pred_map
    del pred_neut_idx
    pa.default_memory_pool().release_unused()

    # 4. Execute neutralization directly on contiguous prediction-order storage (ZERO second random gather).
    m = len(selected_cols) + 1
    p_cols = m - 1
    f32_max_a_bound = 3.5e38
    try:
        if request.mode == "era":
            neutralized = np.empty(source_rows, dtype=np.float64)
            max_n = max((int(p_offsets[g + 1] - p_offsets[g]) for g in range(n_p_eras)), default=0)
            flat_design_buf = np.empty(max_n * m, dtype=np.float64)
            if f32_buf is not None:
                for p_g in range(n_p_eras):
                    p_s, p_e = int(p_offsets[p_g]), int(p_offsets[p_g + 1])
                    n_p = p_e - p_s
                    if n_p == 0:
                        continue
                    p_rows = p_order[p_s:p_e]
                    design_e = flat_design_buf[: n_p * m].reshape((n_p, m), order="F")
                    if f32_identity_cols:
                        design_e[:, :p_cols] = f32_buf[p_s:p_e, :]
                    else:
                        assert f32_col_indices is not None
                        for j in range(p_cols):
                            design_e[:, j] = f32_buf[p_s:p_e, int(f32_col_indices[j])]
                    design_e[:, p_cols] = 1.0
                    neutralized[p_rows] = _neutralize_block_fast(
                        design=design_e,
                        y_block=y_values[p_rows],
                        proportion=request.proportion,
                        rank_output=request.rank_output,
                        max_a=f32_max_a_bound,
                    )
                    del design_e
            else:
                assert pred_cols_ordered is not None
                for p_g in range(n_p_eras):
                    p_s, p_e = int(p_offsets[p_g]), int(p_offsets[p_g + 1])
                    n_p = p_e - p_s
                    if n_p == 0:
                        continue
                    p_rows = p_order[p_s:p_e]
                    design_e = flat_design_buf[: n_p * m].reshape((n_p, m), order="F")
                    for j, raw_col in enumerate(pred_cols_ordered):
                        design_e[:, j] = raw_col[p_s:p_e]
                    design_e[:, p_cols] = 1.0
                    neutralized[p_rows] = _neutralize_block_fast(
                        design=design_e,
                        y_block=y_values[p_rows],
                        proportion=request.proportion,
                        rank_output=request.rank_output,
                    )
                    del design_e
            del flat_design_buf
        else:
            design = np.empty((source_rows, m), dtype=np.float64, order="F")
            if f32_buf is not None:
                if f32_identity_cols:
                    design[:, :p_cols] = f32_buf
                else:
                    assert f32_col_indices is not None
                    for j in range(p_cols):
                        design[:, j] = f32_buf[:, int(f32_col_indices[j])]
                design[:, p_cols] = 1.0
                neutralized = _neutralize_block_fast(
                    design=design,
                    y_block=y_values,
                    proportion=request.proportion,
                    rank_output=request.rank_output,
                    max_a=f32_max_a_bound,
                )
            else:
                assert pred_cols_ordered is not None
                for j, raw_col in enumerate(pred_cols_ordered):
                    design[:, j] = raw_col
                design[:, p_cols] = 1.0
                neutralized = _neutralize_block_fast(
                    design=design,
                    y_block=y_values,
                    proportion=request.proportion,
                    rank_output=request.rank_output,
                )
            del design
        if not np.all(np.isfinite(neutralized)):
            raise NeutralizationExecutionError("neutralization_output_non_finite")
    except NeutralizationError:
        raise
    except Exception as exc:  # pragma: no cover - defensive math guard
        raise NeutralizationExecutionError("neutralization_math_failed") from exc

    # Release all neutralizer buffers before writing output Parquet to keep peak RSS minimal.
    del f32_buf, pred_cols_ordered, p_offsets, p_order, y_values

    out_table = _replace_prediction_arrow_column(source_table, neutralized)
    try:
        write_arrow_table(table=out_table, path=output_path)
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise NeutralizationDataError(f"neutralization_output_write_failed:{output_path}") from exc
    del out_table, source_table
    pa.default_memory_pool().release_unused()

    return NeutralizationResult(
        source_path=source_path,
        output_path=output_path,
        run_id=run_id,
        neutralizer_path=resolved_neut_path,
        neutralizer_cols=selected_cols,
        proportion=request.proportion,
        mode=request.mode,
        rank_output=request.rank_output,
        source_rows=source_rows,
        neutralizer_rows=neut_rows,
        matched_rows=int(len(neutralized)),
    )


def neutralize_predictions_file(
    *,
    request: NeutralizePredictionsRequest,
    run_id: str | None = None,
) -> NeutralizationResult:
    """Neutralize one predictions file and persist sidecar output."""

    _validate_proportion(request.proportion)
    _validate_mode(request.mode)

    try:
        source_path = resolve_predictions_path(request.predictions_path)
        output_path = resolve_output_path(source_path=source_path, output_path=request.output_path)
        resolved_neut_path = resolve_neutralizer_path(request.neutralizer_path)
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc

    fast_result = _try_neutralize_predictions_file_arrow(
        request=request,
        source_path=source_path,
        output_path=output_path,
        resolved_neut_path=resolved_neut_path,
        run_id=run_id,
    )
    if fast_result is not None:
        return fast_result

    neutralizers, selected_cols = load_neutralizer_table(
        neutralizer_path=request.neutralizer_path,
        neutralizer_cols=request.neutralizer_cols,
    )

    try:
        source_frame = read_table(source_path)
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise NeutralizationDataError(f"neutralization_predictions_read_failed:{source_path}") from exc

    neutralized = neutralize_prediction_frame(
        predictions=source_frame,
        neutralizers=neutralizers,
        neutralizer_cols=selected_cols,
        proportion=request.proportion,
        mode=request.mode,
        rank_output=request.rank_output,
    )

    try:
        write_table(frame=neutralized, path=output_path)
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise NeutralizationDataError(f"neutralization_output_write_failed:{output_path}") from exc

    return NeutralizationResult(
        source_path=source_path,
        output_path=output_path,
        run_id=run_id,
        neutralizer_path=Path(request.neutralizer_path).expanduser().resolve(),
        neutralizer_cols=selected_cols,
        proportion=request.proportion,
        mode=request.mode,
        rank_output=request.rank_output,
        source_rows=int(len(source_frame)),
        neutralizer_rows=int(len(neutralizers)),
        matched_rows=int(len(neutralized)),
    )


def neutralize_run_predictions(
    *,
    run_id: str,
    neutralizer_path: str | Path,
    store_root: str | Path = ".numereng",
    output_path: str | Path | None = None,
    proportion: float = 0.5,
    mode: NeutralizationMode = "era",
    neutralizer_cols: tuple[str, ...] | None = None,
    rank_output: bool = True,
) -> NeutralizationResult:
    """Resolve run predictions and persist a neutralized sidecar file."""

    try:
        source_path = resolve_run_predictions_path(store_root=store_root, run_id=run_id)
    except ValueError as exc:
        raise NeutralizationValidationError(str(exc)) from exc

    return neutralize_predictions_file(
        request=NeutralizePredictionsRequest(
            predictions_path=source_path,
            neutralizer_path=Path(neutralizer_path),
            output_path=Path(output_path).expanduser().resolve() if output_path is not None else None,
            proportion=proportion,
            mode=mode,
            neutralizer_cols=neutralizer_cols,
            rank_output=rank_output,
        ),
        run_id=run_id,
    )


def _is_numeric_neutralizer_series(series: pd.Series) -> bool:
    return (
        bool(pd.api.types.is_numeric_dtype(series))
        and not bool(pd.api.types.is_bool_dtype(series))
        and not bool(pd.api.types.is_complex_dtype(series))
    )


def _resolve_neutralizer_columns(
    *,
    frame: pd.DataFrame,
    neutralizer_cols: tuple[str, ...] | None,
) -> tuple[str, ...]:
    if neutralizer_cols is not None:
        cleaned = tuple(col for col in (item.strip() for item in neutralizer_cols) if col)
        if not cleaned:
            raise NeutralizationValidationError("neutralization_neutralizer_columns_empty")

        missing = [col for col in cleaned if col not in frame.columns]
        if missing:
            raise NeutralizationValidationError(f"neutralization_neutralizer_columns_missing:{','.join(missing)}")

        non_numeric = [col for col in cleaned if not _is_numeric_neutralizer_series(frame[col])]
        if non_numeric:
            raise NeutralizationValidationError(
                f"neutralization_neutralizer_columns_non_numeric:{','.join(non_numeric)}"
            )
        return cleaned

    selected = tuple(
        str(col)
        for col in frame.columns
        if str(col).startswith("feature_") and _is_numeric_neutralizer_series(frame[col])
    )
    if not selected:
        raise NeutralizationValidationError("neutralization_neutralizer_columns_missing_numeric")
    return selected


def _group_era_series(eras: pd.Series) -> tuple[np.ndarray, np.ndarray, int]:
    codes, uniques = pd.factorize(eras.astype(str), sort=False)
    offsets, order = group_codes_i64(np.asarray(codes, dtype=np.int64), len(uniques))
    return offsets, order, len(uniques)


def _neutralize_values(
    *,
    values: np.ndarray,
    neutralizers: np.ndarray,
    eras: pd.Series,
    proportion: float,
    mode: NeutralizationMode,
    rank_output: bool,
) -> np.ndarray:
    if values.ndim != 1:
        raise NeutralizationExecutionError("neutralization_prediction_vector_invalid")
    if eras.shape[0] != values.shape[0]:
        raise NeutralizationExecutionError("neutralization_era_count_mismatch")
    if neutralizers.ndim != 2:
        raise NeutralizationExecutionError("neutralization_matrix_invalid")
    if neutralizers.shape[0] != values.shape[0]:
        raise NeutralizationExecutionError("neutralization_row_count_mismatch")

    if rank_output and proportion > 0.0 and values.size > 0 and neutralizers.shape[1] > 0:
        resolved = _neutralize_and_rank_by_mode(
            values=np.asarray(values, dtype=float),
            neutralizers=np.asarray(neutralizers, dtype=float),
            eras=eras,
            proportion=proportion,
            mode=mode,
        )
    else:
        matrix_values = np.asarray(values, dtype=float).reshape(-1, 1)
        resolved = _neutralize_matrix_by_mode(
            values=matrix_values,
            neutralizers=neutralizers,
            eras=eras,
            proportion=proportion,
            mode=mode,
        ).reshape(-1)
        resolved = np.asarray(resolved, dtype=float)
        if rank_output:
            if mode == "global":
                resolved = np.asarray(_rank_average_fraction_full_1d(resolved), dtype=float)
            else:
                offsets, order, n_groups = _group_era_series(eras)
                ranked = np.empty_like(resolved)
                for g in range(n_groups):
                    s, e = int(offsets[g]), int(offsets[g + 1])
                    idx = order[s:e]
                    ranked[idx] = _rank_average_fraction_full_1d(resolved[idx])
                resolved = ranked

    if not np.all(np.isfinite(resolved)):
        raise NeutralizationExecutionError("neutralization_output_non_finite")
    return resolved


def _neutralize_and_rank_by_mode(
    *,
    values: np.ndarray,
    neutralizers: np.ndarray,
    eras: pd.Series,
    proportion: float,
    mode: NeutralizationMode,
) -> np.ndarray:
    if mode == "global":
        return _neutralize_and_rank_block(values=values, neutralizers=neutralizers, proportion=proportion)

    resolved = np.empty(values.shape, dtype=float)
    offsets, order, n_groups = _group_era_series(eras)
    for g in range(n_groups):
        s, e = int(offsets[g]), int(offsets[g + 1])
        if e == s:
            continue
        idx = order[s:e]
        resolved[idx] = _neutralize_and_rank_block(
            values=values[idx],
            neutralizers=neutralizers[idx, :],
            proportion=proportion,
        )
    return resolved


def _scale_y_pow2(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Shift extreme-magnitude vectors by the minimal power of two needed to prevent overflow/underflow."""
    if values.size == 0:
        return values, 0
    max_abs = float(np.max(np.abs(values)))
    if max_abs == 0.0:
        return values, 0
    if max_abs > 2.0**300:
        _, exp = math.frexp(max_abs)
        shift = exp - 200
        return np.ldexp(values, -shift), shift
    if max_abs < 2.0**-300:
        _, exp = math.frexp(max_abs)
        return np.ldexp(values, -exp), exp
    return values, 0


def _neutralize_and_rank_block(
    *,
    values: np.ndarray,
    neutralizers: np.ndarray,
    proportion: float,
) -> np.ndarray:
    y_block = np.asarray(values, dtype=float)
    x_block = np.asarray(neutralizers, dtype=float)
    if not np.all(np.isfinite(x_block)) or not np.all(np.isfinite(y_block)):
        raise NeutralizationDataError("neutralization_input_non_finite")

    n = y_block.size
    if n == 0:
        return np.empty(0, dtype=float)

    if n > 1 and float(np.min(y_block)) == float(np.max(y_block)):
        return np.full(n, np.nan, dtype=float)

    m = x_block.shape[1] + 1
    design = np.empty((n, m), dtype=np.float64, order="F")
    design[:, : m - 1] = x_block
    design[:, m - 1] = 1.0
    if not _has_custom_numerai_tools_neutralize():
        return _neutralize_block_fast(
            design=design,
            y_block=y_block,
            proportion=proportion,
            rank_output=True,
        )

    y_work, _ = _scale_y_pow2(y_block)
    r_hat = _neutralize_matrix(
        values=y_work.reshape(-1, 1),
        neutralizers=x_block,
        proportion=proportion,
    ).reshape(-1)
    if not np.all(np.isfinite(r_hat)):
        return r_hat
    singular = np.linalg.svd(design, compute_uv=False)
    kept = int(np.sum(singular > RCOND * float(singular[0]))) if singular.size else 0
    try:
        return rank_neutralized_block(
            design=design,
            y_col=y_work,
            r_col=r_hat,
            proportion=proportion,
            kept=kept,
            singular=singular,
            y_exact=y_block,
        )
    except ExactRankResourceError as exc:
        raise NeutralizationExecutionError(str(exc)) from exc


def _neutralize_matrix_by_mode(
    *,
    values: np.ndarray,
    neutralizers: np.ndarray,
    eras: pd.Series,
    proportion: float,
    mode: NeutralizationMode,
) -> np.ndarray:
    if values.ndim != 2:
        raise NeutralizationExecutionError("neutralization_prediction_matrix_invalid")
    if neutralizers.ndim != 2:
        raise NeutralizationExecutionError("neutralization_matrix_invalid")
    if neutralizers.shape[0] != values.shape[0]:
        raise NeutralizationExecutionError("neutralization_row_count_mismatch")

    resolved = np.asarray(values, dtype=float).copy()
    if resolved.size == 0:
        return resolved
    if neutralizers.shape[1] == 0:
        return resolved

    if mode == "global":
        return _neutralize_matrix(values=resolved, neutralizers=neutralizers, proportion=proportion)

    offsets, order, n_groups = _group_era_series(eras)
    for g in range(n_groups):
        s, e = int(offsets[g]), int(offsets[g + 1])
        if e == s:
            continue
        idx = order[s:e]
        resolved[idx, :] = _neutralize_matrix(
            values=resolved[idx, :],
            neutralizers=neutralizers[idx, :],
            proportion=proportion,
        )
    return resolved


def _neutralize_matrix(
    *,
    values: np.ndarray,
    neutralizers: np.ndarray,
    proportion: float,
) -> np.ndarray:
    if values.ndim != 2:
        raise NeutralizationExecutionError("neutralization_prediction_matrix_invalid")
    if neutralizers.ndim != 2:
        raise NeutralizationExecutionError("neutralization_matrix_invalid")
    if values.shape[0] != neutralizers.shape[0]:
        raise NeutralizationExecutionError("neutralization_row_count_mismatch")
    if values.size == 0:
        return values
    if neutralizers.shape[1] == 0:
        return values

    matrix = np.asarray(neutralizers, dtype=float)
    payload = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(payload)):
        raise NeutralizationDataError("neutralization_input_non_finite")

    if not _has_custom_numerai_tools_neutralize():
        n, k = payload.shape
        out = np.empty((n, k), dtype=np.float64)
        const_cols = np.zeros(k, dtype=np.bool_)
        if n > 1:
            for col_idx in range(k):
                col = payload[:, col_idx]
                if float(np.min(col)) == float(np.max(col)):
                    const_cols[col_idx] = True
        if proportion == 0.0:
            out[:] = payload
            if bool(np.any(const_cols)):
                out[:, const_cols] = np.nan
            return out

        valid_cols = np.flatnonzero(~const_cols)
        if bool(np.any(const_cols)):
            out[:, const_cols] = np.nan
        if valid_cols.size == 0:
            return out

        scaled = payload[:, valid_cols].copy()
        col_exps = [0] * valid_cols.size
        for j in range(valid_cols.size):
            col_scaled, exp = _scale_y_pow2(scaled[:, j])
            if exp != 0:
                scaled[:, j] = col_scaled
                col_exps[j] = exp

        m = matrix.shape[1] + 1
        design = np.empty((n, m), dtype=np.float64, order="F")
        design[:, : m - 1] = matrix
        design[:, m - 1] = 1.0
        ols = solve_ols_certified(design, scaled, rcond=RCOND)
        res: np.ndarray | None = None
        if ols is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                cand = scaled - proportion * ols.z_hat
            if _raw_ols_wedin_safe(design=design, ols=ols, y_work=scaled, r_hat=cand):
                res = cand
        if res is None:
            try:
                coeffs = np.linalg.lstsq(design, scaled, rcond=RCOND)[0]
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise NeutralizationExecutionError("neutralization_linalg_failed") from exc
            with np.errstate(over="ignore", invalid="ignore"):
                res = scaled - proportion * design.dot(coeffs)

        for j, exp in enumerate(col_exps):
            if exp != 0:
                with np.errstate(over="ignore"):
                    res[:, j] = np.ldexp(res[:, j], exp)
        out[:, valid_cols] = res
        return out

    scaled_payload = payload.copy()
    col_exps = [0] * payload.shape[1]
    for col_idx in range(payload.shape[1]):
        col_scaled, exp = _scale_y_pow2(payload[:, col_idx])
        if exp != 0:
            scaled_payload[:, col_idx] = col_scaled
            col_exps[col_idx] = exp

    payload_frame = pd.DataFrame(scaled_payload)
    neutralizer_frame = pd.DataFrame(matrix, index=payload_frame.index)

    try:
        resolved = globals()["numerai_tools_neutralize"](
            payload_frame,
            neutralizer_frame,
            proportion=proportion,
        )
    except (AssertionError, ValueError) as exc:
        raise NeutralizationExecutionError("neutralization_linalg_failed") from exc
    except np.linalg.LinAlgError as exc:
        raise NeutralizationExecutionError("neutralization_linalg_failed") from exc

    out = np.asarray(resolved.to_numpy(dtype=float), dtype=float).copy()
    for col_idx, exp in enumerate(col_exps):
        if exp != 0:
            with np.errstate(over="ignore"):
                out[:, col_idx] = np.ldexp(out[:, col_idx], exp)
    return out


def _validate_proportion(proportion: float) -> None:
    if not np.isfinite(proportion):
        raise NeutralizationValidationError("neutralization_proportion_invalid")
    if proportion < 0.0 or proportion > 1.0:
        raise NeutralizationValidationError("neutralization_proportion_out_of_bounds")


def _validate_mode(mode: NeutralizationMode) -> None:
    if mode not in {"era", "global"}:
        raise NeutralizationValidationError(f"neutralization_mode_invalid:{mode}")
