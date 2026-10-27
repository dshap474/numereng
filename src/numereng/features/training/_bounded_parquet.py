"""Load Numerai features once, with bounded Parquet decoding buffers.

USAGE:
    frame = read_training_parquet(
        [(Path("train.parquet"), False), (Path("validation.parquet"), True)],
        columns=["era", "target", "feature_one", "id"], era_col="era",
    )

Numeric feature columns are filled directly into their final NumPy storage.
Identifiers, labels, and unusual/nullable feature types retain pandas conversion
semantics. Reading small column groups trades throughput for bounded decoder RAM.
"""

from __future__ import annotations

import json
import mmap
import shutil
import tempfile
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Read budget and source metadata
# --------------------------------------------------------------------------- #

_BATCH_ROWS = 8_192
_COLUMN_GROUP_SIZE = 32


@dataclass
class _Source:
    path: Path
    dataset: Any
    validation_only: bool
    predicate: Any
    dtypes: dict[str, np.dtype[Any]]
    index_columns: list[str]
    target_col: str | None
    keep_validation_nulls: bool
    metadata: pd.DataFrame | None = None
    row_mask: np.ndarray | None = None


def _source(
    path: Path,
    *,
    validation_only: bool,
    eras: Sequence[object] | None,
    era_col: str,
    keep_validation_nulls: bool,
    target_col: str | None,
) -> _Source:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    empty = schema.empty_table().to_pandas()
    dtypes: dict[str, np.dtype[Any]] = {}
    for column in empty.columns:
        if not str(column).startswith("feature_"):
            continue
        try:
            dtype = np.dtype(empty[column].dtype)
        except TypeError:
            continue
        if dtype.kind not in "biuf":
            continue
        if dtype.kind in "biu":
            # Arrow promotes nullable integers/bools when converting to pandas.
            # Keep that conversion on the metadata path if nulls are possible.
            column_index = parquet.schema.names.index(column)
            if any(
                (stats := parquet.metadata.row_group(group).column(column_index).statistics) is None
                or stats.null_count != 0
                for group in range(parquet.num_row_groups)
            ):
                continue
        dtypes[str(column)] = dtype

    predicate = None
    if eras is not None:
        if era_col not in schema.names:
            raise TrainingDataError(f"training_data_era_col_not_found:{era_col}")
        predicate = ds.field(era_col).isin(list(eras))
    if validation_only and "data_type" in schema.names:
        validation_filter = ds.field("data_type") == "validation"
        if target_col is not None:
            if target_col not in schema.names:
                raise TrainingDataError(f"training_data_columns_missing:{target_col}")
            validation_filter = validation_filter | (
                (ds.field("data_type") == "test") & ~ds.field(target_col).is_null(nan_is_null=True)
            )
        if keep_validation_nulls:
            validation_filter = validation_filter | ds.field("data_type").is_null()
        predicate = validation_filter if predicate is None else predicate & validation_filter

    pandas_metadata = json.loads((schema.metadata or {}).get(b"pandas", b"{}"))
    index_columns = [name for name in pandas_metadata.get("index_columns", []) if isinstance(name, str)]
    return _Source(
        path,
        ds.dataset(path, format="parquet"),
        validation_only,
        predicate,
        dtypes,
        index_columns,
        target_col,
        keep_validation_nulls,
    )


def _scanner(source: _Source, columns: list[str], *, predicate: Any) -> Any:
    return source.dataset.scanner(
        columns=columns,
        filter=predicate,
        batch_size=_BATCH_ROWS,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    )


def _read_metadata(
    source: _Source,
    *,
    columns: list[str],
    feature_columns: set[str],
    preserve_validation_index: bool,
    include_index: bool = True,
) -> pd.DataFrame:
    available = set(source.dataset.schema.names)
    projected = [name for name in columns if name in available and name not in feature_columns]
    if include_index:
        projected = list(dict.fromkeys([*projected, *source.index_columns]))
    if source.validation_only and "data_type" in available:
        projected = list(dict.fromkeys([*projected, "data_type", *([source.target_col] if source.target_col else [])]))
    # A projected metadata column also carries the row count/RangeIndex when
    # callers request only features from a file without a physical index.
    if not projected:
        projected = [source.dataset.schema.names[0]]

    filter_after_read = preserve_validation_index and source.validation_only and "data_type" in available
    predicate = None if filter_after_read else source.predicate
    frame = _scanner(source, projected, predicate=predicate).to_table().to_pandas()
    if filter_after_read:
        mask = frame["data_type"].eq("validation")
        if source.target_col is not None:
            mask = mask | (frame["data_type"].eq("test") & frame[source.target_col].notna())
        if source.keep_validation_nulls:
            mask = mask | frame["data_type"].isna()
        frame = frame.loc[mask]
    # Constructing from Series with copy=False avoids consolidating/copying the
    # numeric columns. The source frame is owned by this read, not by a caller.
    keep = [name for name in columns if name in frame.columns and name not in feature_columns]
    if source.validation_only:
        keep = [name for name in keep if name != "data_type"]
    return pd.DataFrame({name: frame[name] for name in keep}, index=frame.index, copy=False)


# --------------------------------------------------------------------------- #
# Direct writes into final feature storage
# --------------------------------------------------------------------------- #


def _fill_features(
    sources: list[_Source],
    columns: list[str],
    storage: np.ndarray,
) -> None:
    for start in range(0, len(columns), _COLUMN_GROUP_SIZE):
        names = columns[start : start + _COLUMN_GROUP_SIZE]
        source_offset = 0
        for source in sources:
            assert source.metadata is not None
            expected_rows = len(source.metadata)
            cursor = source_offset
            scanned_rows = 0
            if expected_rows:
                for batch in _scanner(source, names, predicate=source.predicate).to_batches():
                    mask = (
                        source.row_mask[scanned_rows : scanned_rows + batch.num_rows]
                        if source.row_mask is not None
                        else None
                    )
                    scanned_rows += batch.num_rows
                    stop = cursor + (int(mask.sum()) if mask is not None else batch.num_rows)
                    if stop > source_offset + expected_rows:
                        raise TrainingDataError(f"training_data_rows_changed_during_read:{source.path}")
                    for column_index in range(len(names)):
                        values = batch.column(column_index).to_numpy(zero_copy_only=False)
                        storage[start + column_index, cursor:stop] = values[mask] if mask is not None else values
                    cursor = stop
            if cursor != source_offset + expected_rows:
                raise TrainingDataError(f"training_data_rows_changed_during_read:{source.path}")
            if expected_rows and source.row_mask is not None and scanned_rows != len(source.row_mask):
                raise TrainingDataError(f"training_data_rows_changed_during_read:{source.path}")
            source_offset += expected_rows
        if isinstance(storage, np.memmap):
            storage.flush()
            if hasattr(mmap, "MADV_DONTNEED"):
                storage._mmap.madvise(mmap.MADV_DONTNEED)


def _remove_feature_storage(mapping: mmap.mmap, path: Path) -> None:
    """Close the mapping before unlinking its owned temporary file on Windows."""
    mapping.close()
    path.unlink(missing_ok=True)


def _feature_storage(shape: tuple[int, int], dtype: np.dtype[Any], directory: Path | None) -> np.ndarray:
    if directory is None or not all(shape):
        return np.empty(shape, dtype=dtype)
    directory.mkdir(parents=True, exist_ok=True)
    size = int(np.prod(shape)) * dtype.itemsize
    if shutil.disk_usage(directory).free < size + 2**30:
        raise TrainingDataError("training_feature_storage_insufficient_disk")
    with tempfile.NamedTemporaryFile(dir=directory, prefix="features-", suffix=".dat", delete=False) as handle:
        path = Path(handle.name)
    try:
        storage = np.memmap(path, mode="w+", shape=shape, dtype=dtype)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    weakref.finalize(storage, _remove_feature_storage, storage._mmap, path)
    return storage


def read_training_parquet(
    source_specs: Sequence[tuple[Path, bool]],
    *,
    columns: Sequence[str],
    era_col: str,
    target_col: str | None = None,
    eras: Sequence[object] | None = None,
    keep_validation_nulls: bool = False,
    required_columns: Sequence[str] = (),
    row_ids: pd.Index | None = None,
    id_col: str | None = None,
    feature_storage_dir: Path | None = None,
    labeled_only: bool = False,
) -> pd.DataFrame:
    """Read ordered sources with one final allocation per feature dtype.

    Each source tuple is (path, validation_only). Validation sources also admit
    test rows with a mature target_col when supplied. With an era filter, preserve
    the existing Arrow-filtered fold semantics; whole-source reads preserve the
    pandas index through validation filtering. No global pandas/Arrow options
    are changed, and returned columns keep their ordinary NumPy/pandas dtypes.
    An explicit feature_storage_dir uses temporary disk-backed buffers, removed
    when the last array view is released. Callers own process resource limits.
    """
    selected = list(dict.fromkeys(columns))
    sources: list[_Source] = []
    try:
        sources = [
            _source(
                path,
                validation_only=validation_only,
                eras=eras,
                era_col=era_col,
                keep_validation_nulls=keep_validation_nulls,
                target_col=target_col,
            )
            for path, validation_only in source_specs
        ]
        if not sources:
            return pd.DataFrame(columns=selected)
        for source in sources:
            missing = [name for name in required_columns if name not in source.dataset.schema.names]
            if missing:
                raise TrainingDataError(f"training_data_columns_missing:{','.join(missing)}")

        feature_dtypes: dict[str, np.dtype[Any]] = {}
        for name in selected:
            if all(name in source.dtypes for source in sources):
                feature_dtypes[name] = np.result_type(*(source.dtypes[name] for source in sources))
        feature_columns = {
            name
            for name in selected
            if name.startswith("feature_") and any(name in source.dataset.schema.names for source in sources)
        }
        for source in sources:
            source.metadata = _read_metadata(
                source,
                columns=selected,
                feature_columns=feature_columns,
                preserve_validation_index=eras is None and not keep_validation_nulls,
                # pandas reads restore stored indexes automatically; the old
                # Arrow fold projection restores only explicitly selected IDs.
                include_index=eras is None,
            )
            if row_ids is not None:
                if isinstance(row_ids, pd.MultiIndex) and id_col and id_col in source.metadata.columns:
                    ids = pd.MultiIndex.from_frame(source.metadata[[era_col, id_col]])
                elif id_col and id_col in source.metadata.columns:
                    ids = pd.Index(source.metadata[id_col])
                elif id_col and source.metadata.index.name == id_col:
                    ids = source.metadata.index
                else:
                    raise TrainingDataError(f"training_data_id_col_not_found:{id_col}")
                source.row_mask = ids.isin(row_ids)
                source.metadata = source.metadata.loc[source.row_mask]
            if labeled_only:
                if target_col is None:
                    raise TrainingDataError("training_labeled_read_requires_target")
                targets = pd.to_numeric(source.metadata[target_col], errors="coerce")
                labeled = np.isfinite(targets.to_numpy(dtype=float, na_value=np.nan))
                if source.row_mask is None:
                    source.row_mask = labeled
                else:
                    source.row_mask[np.flatnonzero(source.row_mask)] = labeled
                source.metadata = source.metadata.iloc[np.flatnonzero(labeled)]
        if eras is not None:
            sources = [source for source in sources if source.metadata is not None and len(source.metadata)]
        if not sources:
            return pd.DataFrame(columns=selected)

        metadata = pd.concat([source.metadata for source in sources if source.metadata is not None], axis=0)
        arrays: dict[str, Any] = {name: metadata[name] for name in metadata.columns}
        # Missing statistics, nullable integers, and extension dtypes must not
        # silently send a wide matrix back through the unbounded metadata read.
        # Convert these one column at a time, preserving pandas' dtype rules.
        for name in selected:
            if name not in feature_columns or name in feature_dtypes:
                continue
            pieces = []
            for source in sources:
                assert source.metadata is not None
                if name in source.dataset.schema.names:
                    column = _read_metadata(
                        source,
                        columns=[name],
                        feature_columns=set(),
                        preserve_validation_index=eras is None and not keep_validation_nulls,
                        include_index=False,
                    )[name]
                    if source.row_mask is not None:
                        column = column.iloc[np.flatnonzero(source.row_mask)]
                    if len(column) != len(source.metadata):
                        raise TrainingDataError(f"training_data_rows_changed_during_read:{source.path}")
                    pieces.append(pd.Series(column.array, copy=False))
                else:
                    pieces.append(pd.Series(np.nan, index=pd.RangeIndex(len(source.metadata))))
            arrays[name] = pd.concat(pieces, ignore_index=True).array
            del pieces

        dtype_columns: dict[np.dtype[Any], list[str]] = {}
        for name, dtype in feature_dtypes.items():
            dtype_columns.setdefault(dtype, []).append(name)
        for dtype, names in dtype_columns.items():
            # Column-major storage keeps each Parquet column contiguous. Views
            # handed to pandas own this single buffer; no feature concat follows.
            storage = _feature_storage((len(names), len(metadata)), dtype, feature_storage_dir)
            _fill_features(sources, names, storage)
            arrays.update({name: np.asarray(storage[index]) for index, name in enumerate(names)})

        ordered = {name: arrays[name] for name in selected if name in arrays}
        return pd.DataFrame(ordered, index=metadata.index, copy=False)
    except TrainingDataError:
        raise
    except Exception as exc:
        paths = ",".join(str(path) for path, _ in source_specs)
        raise TrainingDataError(f"training_data_parquet_read_failed:{paths}") from exc
