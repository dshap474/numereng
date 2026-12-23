"""IO helpers for feature-neutralization workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq

from numereng.config.workspace import resolve_recorded_store_path, resolve_runtime_path
from numereng.features.feature_neutralization._kernels import group_codes_i64
from numereng.platform.parquet import PARQUET_COMPRESSION, PARQUET_COMPRESSION_LEVEL, write_parquet

_pc: Any = cast(Any, _pc_mod)

_PREDICTIONS_CANDIDATES = (
    "live_predictions.parquet",
    "predictions.parquet",
    "val_predictions.parquet",
)


def resolve_predictions_path(predictions_path: str | Path) -> Path:
    """Resolve one explicit predictions path."""

    path = resolve_runtime_path(predictions_path)
    if not path.is_file():
        raise ValueError(f"neutralization_predictions_file_not_found:{path}")
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"neutralization_predictions_format_unsupported:{path.suffix}")
    return path


def resolve_run_predictions_path(*, store_root: str | Path, run_id: str) -> Path:
    """Resolve one run-scoped predictions file from store artifacts."""

    root = resolve_runtime_path(store_root)
    run_dir = root / "runs" / run_id
    if not run_dir.is_dir():
        raise ValueError(f"neutralization_run_not_found:{run_id}")

    manifest_path = run_dir / "run.json"
    manifest_candidate = _resolve_manifest_predictions_path(run_dir=run_dir, manifest_path=manifest_path)
    if manifest_candidate is not None:
        return manifest_candidate

    predictions_dir = run_dir / "artifacts" / "predictions"
    if not predictions_dir.is_dir():
        raise ValueError(f"neutralization_run_predictions_not_found:{run_id}")

    for filename in _PREDICTIONS_CANDIDATES:
        candidate = predictions_dir / filename
        if candidate.is_file():
            return candidate.resolve()

    generic_candidates = sorted(
        path for path in predictions_dir.iterdir() if path.is_file() and path.suffix.lower() == ".parquet"
    )
    if len(generic_candidates) == 1:
        return generic_candidates[0].resolve()

    raise ValueError(f"neutralization_run_predictions_not_found:{run_id}")


def read_table(path: Path) -> pd.DataFrame:
    """Read parquet into a dataframe."""

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"neutralization_predictions_format_unsupported:{path.suffix}")


def write_table(*, frame: pd.DataFrame, path: Path) -> None:
    """Write dataframe to parquet using the canonical numereng policy."""

    suffix = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".parquet":
        write_parquet(frame, path, index=False)
        return
    raise ValueError(f"neutralization_output_format_unsupported:{path.suffix}")


def write_arrow_table(*, table: pa.Table, path: Path) -> None:
    """Write a PyArrow table directly to parquet using the canonical numereng ZSTD policy."""

    suffix = path.suffix.lower()
    if suffix != ".parquet":
        raise ValueError(f"neutralization_output_format_unsupported:{path.suffix}")
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        resolved,
        compression=PARQUET_COMPRESSION,
        compression_level=PARQUET_COMPRESSION_LEVEL,
    )


def default_sidecar_output_path(source_path: Path) -> Path:
    """Build default sidecar output path beside source predictions."""

    return source_path.with_name(f"{source_path.stem}.neutralized.parquet")


def _resolve_manifest_predictions_path(*, run_dir: Path, manifest_path: Path) -> Path | None:
    if not manifest_path.is_file():
        return None

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict):
        return None
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        return None

    predictions_ref = artifacts.get("predictions")
    if not isinstance(predictions_ref, str) or not predictions_ref.strip():
        return None

    resolved = resolve_recorded_store_path(predictions_ref, store_root=run_dir.parent.parent, relative_to=run_dir)
    if resolved.is_file():
        return resolved
    return None


def resolve_neutralizer_path(neutralizer_path: str | Path) -> Path:
    """Resolve and validate one neutralizer table path."""

    path = resolve_runtime_path(neutralizer_path)
    if not path.is_file():
        raise ValueError(f"neutralization_neutralizer_file_not_found:{path}")
    if path.suffix.lower() != ".parquet":
        raise ValueError(f"neutralization_predictions_format_unsupported:{path.suffix}")
    return path


def resolve_output_path(*, source_path: Path, output_path: str | Path | None) -> Path:
    """Resolve requested or default neutralization output path."""

    if output_path is None:
        return default_sidecar_output_path(source_path)
    resolved = resolve_runtime_path(output_path)
    if resolved.suffix.lower() != ".parquet":
        raise ValueError(f"neutralization_output_format_unsupported:{resolved.suffix}")
    return resolved


def _dedup_normalized_eras(raw_codes: np.ndarray, raw_uniques: list[object]) -> tuple[np.ndarray, list[str]]:
    canonical: dict[str, int] = {}
    uniq_norm: list[str] = []
    remap = np.empty(len(raw_uniques), dtype=np.int64)
    need_remap = False
    for idx, raw_val in enumerate(raw_uniques):
        norm = _normalize_era_key(str(raw_val))
        cid = canonical.get(norm)
        if cid is None:
            cid = len(uniq_norm)
            canonical[norm] = cid
            uniq_norm.append(norm)
        else:
            need_remap = True
        remap[idx] = cid
    codes_i64 = np.asarray(raw_codes, dtype=np.int64)
    if need_remap and codes_i64.size > 0:
        codes_i64 = remap[codes_i64]
    return codes_i64, uniq_norm


def factorize_normalized_eras(series: pd.Series, *, col_name: str = "era") -> tuple[np.ndarray, list[str]]:
    """Factorize a pandas era Series into canonical normalized era codes `0..E-1`, rejecting nulls."""

    if series.dtype == object:
        if bool(series.isna().any()):
            raise ValueError(f"neutralization_join_key_contains_null:{col_name}")
        codes, uniques = pd.factorize(series.astype(str), sort=False, use_na_sentinel=True)
        return _dedup_normalized_eras(codes, uniques.tolist())
    codes, uniques = pd.factorize(series, sort=False, use_na_sentinel=True)
    if codes.size > 0 and bool((codes < 0).any()):
        raise ValueError(f"neutralization_join_key_contains_null:{col_name}")
    uniques_idx = uniques if isinstance(uniques, pd.Index) else pd.Index(uniques)
    return _dedup_normalized_eras(codes, uniques_idx.astype(str).tolist())


def factorize_normalized_eras_arrow(
    col: pa.Array | pa.ChunkedArray,
    *,
    col_name: str = "era",
) -> tuple[np.ndarray, list[str]]:
    """Factorize an Arrow era column into canonical normalized era codes `0..E-1`, rejecting nulls."""

    if col.null_count > 0:
        raise ValueError(f"neutralization_join_key_contains_null:{col_name}")
    arr = (
        col.chunk(0)
        if isinstance(col, pa.ChunkedArray) and col.num_chunks == 1
        else (col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col)
    )
    if len(arr) == 0:
        return np.empty(0, dtype=np.int64), []
    dict_arr = arr if pa.types.is_dictionary(arr.type) else _pc.dictionary_encode(arr)
    codes = dict_arr.indices.to_numpy(zero_copy_only=False)
    dict_vals = dict_arr.dictionary
    if pa.types.is_string(dict_vals.type) or pa.types.is_large_string(dict_vals.type):
        raw_uniques = dict_vals.to_pylist()
    else:
        raw_uniques = dict_vals.to_pandas().astype(str).tolist()
    return _dedup_normalized_eras(codes, raw_uniques)


def arrow_col_to_string_array(col: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Return a single-chunk `pa.string()` Arrow array (zero-copy when already single-chunk string)."""

    arr = (
        col.chunk(0)
        if isinstance(col, pa.ChunkedArray) and col.num_chunks == 1
        else (col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col)
    )
    if pa.types.is_string(arr.type):
        return arr
    return cast(pa.Array, _pc.cast(arr, pa.string()))


def ensure_unique_join_keys(frame: pd.DataFrame, *, keys: tuple[str, str] = ("era", "id")) -> None:
    """Ensure key columns are unique in the provided dataframe."""

    n = len(frame)
    if n <= 1:
        return
    if keys == ("era", "id") and n > 64:
        era_codes, era_uniques = pd.factorize(frame["era"], sort=False, use_na_sentinel=True)
        if not bool((era_codes < 0).any()):
            offsets, order = group_codes_i64(np.asarray(era_codes, dtype=np.int64), len(era_uniques))
            id_pa = arrow_col_to_string_array(pa.array(frame["id"].astype(str), from_pandas=True))
            id_grouped = id_pa.take(order)
            for g in range(len(era_uniques)):
                s, e = int(offsets[g]), int(offsets[g + 1])
                if e - s > 1:
                    sub = id_grouped.slice(s, e - s)
                    if len(_pc.unique(sub)) != (e - s):
                        raise ValueError("neutralization_neutralizer_keys_duplicated")
            return
    if frame.duplicated(list(keys)).any():
        raise ValueError("neutralization_neutralizer_keys_duplicated")


def normalize_join_keys(frame: pd.DataFrame, *, era_col: str = "era", id_col: str = "id") -> pd.DataFrame:
    """Return a copy with normalized join key dtypes, rejecting null keys."""

    era_codes, era_uniques = factorize_normalized_eras(frame[era_col], col_name=era_col)
    if bool(frame[id_col].isna().any()):
        raise ValueError(f"neutralization_join_key_contains_null:{id_col}")
    payload = frame.copy()
    if era_codes.size == 0:
        payload[era_col] = pd.Series([], dtype=object, index=frame.index)
    else:
        uniq_arr = np.asarray(era_uniques, dtype=object)
        payload[era_col] = pd.Series(uniq_arr[era_codes], index=frame.index, dtype=object)
    payload[id_col] = frame[id_col].astype(str)
    return payload


def _normalize_era_key(value: str) -> str:
    normalized = value.strip()
    if normalized.isdigit():
        return str(int(normalized))
    return normalized


def json_safe(value: Any) -> Any:
    """Serialize helper for config snapshots."""

    if isinstance(value, Path):
        return str(value)
    return value
