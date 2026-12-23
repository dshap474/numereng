"""Load Numerai features once, with bounded Parquet decoding buffers.

USAGE:
    frame = read_training_parquet(
        [(Path("train.parquet"), False), (Path("validation.parquet"), True)],
        columns=["era", "target", "feature_one", "id"], era_col="era",
    )

Numeric feature columns are filled directly into their final NumPy storage.
Identifiers, labels, and unusual/nullable feature types retain pandas conversion
semantics. Reading small column groups trades throughput for bounded decoder RAM.

A caller may bind its sources (bound_parquet_sources): inside the binding every
source is decoded from the file-like the caller supplies for its resolved path
(say, bytes pinned and verified against a frozen digest), and a source the binding
does not name fails closed. Decoding is otherwise identical.

    with bound_parquet_sources({str(path.resolve()): lambda: PinnedReader(pinned)}):
        frame = read_training_parquet([(path, False)], columns=["era", "target"], era_col="era")

A caller that must compare values as stored (carried-target verification) names them in
`exact_columns`: a column there is decoded from its stored Arrow type alone (decode_stored:
integers and nulls kept, a DOUBLE as float64, a DECIMAL as Decimals), never through a
pandas-metadata dtype that could narrow it (nullable INT64 widened to float64 above 2**53,
a DOUBLE declared Float32). The role decides, not the name: a named column is read as a
value column even when it is spelled `feature_*` (a configured scoring target may be),
never through the feature storage. Every other column, and every column of an ordinary
read, keeps its usual decode.

Every requested column is read from the one Parquet field the full pandas decode names it
from (decoded_fields): a field stored as `disk_target` and recorded in the pandas metadata
for `target` is `target` for the ordinary and the exact decode, the era filter, the
validation filters and the feature storage alike. A binding that is not one field to one
name (two fields decoding as the column, or a field spelled as the column that decodes as
another name while none decodes as it) is refused (`training_data_column_ambiguous:<column>`),
and metadata pandas cannot decode is `training_data_parquet_read_failed:<path>`.

Rows are selected on decoded values (since repair-26). The era filter and the validation filter
(data_type, the maturity target) use a predicate on the physical fields only where that predicate is
proven to select the decoded rows (_physically_selectable: the decode is the field's own conversion,
and the field type, its nulls, the operand types and the operator agree with the pandas comparison);
otherwise every row's decoded role keys are read (those fields alone) and one row mask selects the
metadata and the features. A DOUBLE era declared Float32, a nullable INT64 era, a binary data_type
or a text query against an integer era therefore select exactly the rows whose decoded values match.

Each source is made logical before sources are concatenated (since repair-27): every role the file
stores as a pandas index level and, when the caller names the id (id_col), every other requested
column stored as one is returned as a column (the id is copied and keeps the index, as the id-index
contract holds it; any other level leaves the index; without an id the pandas layout is kept), and
an exact column is installed positionally from its own field after that, an index level included. So
a train file storing the id as its index and a validation file storing it as a column yield one
complete id column, and a target stored as an index level is read like any column.

    labels = read_training_parquet([(path, False)], columns=["era", "id", "target"], era_col="era",
                                   exact_columns=["target"])
"""

from __future__ import annotations

import json
import mmap
import shutil
import tempfile
import weakref
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Caller-bound sources
# --------------------------------------------------------------------------- #

_BOUND_SOURCES: ContextVar[Mapping[str, Callable[[], Any]] | None] = ContextVar("bound_parquet_sources", default=None)


@contextmanager
def bound_parquet_sources(openers: Mapping[str, Callable[[], Any]] | None) -> Iterator[None]:
    """Decode every source in this context from `openers` (resolved path -> a fresh file-like over the bytes the
    caller bound); a source it does not name fails closed (`training_data_source_unbound:<path>`). None runs an
    independent call with no binding, whatever an enclosing context bound."""
    token = _BOUND_SOURCES.set(openers)
    try:
        yield
    finally:
        _BOUND_SOURCES.reset(token)


def _bound_opener(path: Path) -> Callable[[], Any] | None:
    openers = _BOUND_SOURCES.get()
    if openers is None:
        return None
    opener = openers.get(str(Path(path).expanduser().resolve()))
    if opener is None:
        raise TrainingDataError(f"training_data_source_unbound:{path}")
    return opener


def _dataset(path: Path, opener: Callable[[], Any] | None) -> Any:
    """The Arrow dataset over the path, or over the caller's bound bytes (one fragment, same scan semantics)."""
    if opener is None:
        return ds.dataset(path, format="parquet")
    parquet_format = ds.ParquetFileFormat()
    fragment = parquet_format.make_fragment(opener())
    return ds.FileSystemDataset([fragment], schema=fragment.physical_schema, format=parquet_format)


# --------------------------------------------------------------------------- #
# Decode-named fields
# --------------------------------------------------------------------------- #


def schema_decode(
    schema: pa.Schema, columns: Sequence[str], *, source: object, code: str = "training_data_column_ambiguous"
) -> tuple[pd.DataFrame, dict[str, str]]:
    """The full pandas decode of `schema` with no rows, and the Parquet field each requested column is read from.

    pandas names a field through its metadata (a field stored as `disk_field` and recorded for `id` decodes as `id`),
    while a projection, a filter or a statistics lookup names fields physically. So each column binds to the one field
    the decode names it from: a non-index field decoded under its name, or a stored index level the decode names so
    (paired in order with the metadata's `index_columns`). A column nothing decodes as, and that names no field, is
    absent (not in the mapping). Anything else cannot be read as the full decode reads it and is refused
    (`<code>:<column>`): two fields decoding under the name, a bound field whose physical name is not unique, a field
    spelled as the column that decodes under another name while none decodes as it, or a decode whose names do not
    correspond one to one with the non-index fields. Metadata pandas cannot parse or apply (malformed JSON, a
    declared dtype the stored type cannot take) is `training_data_parquet_read_failed:<source>`."""
    names = list(schema.names)
    counts = Counter(names)
    for column in dict.fromkeys(columns):
        if counts[column] > 1:
            raise TrainingDataError(f"{code}:{column}")
    try:
        metadata = json.loads((schema.metadata or {}).get(b"pandas", b"{}"))
        index = [entry for entry in metadata.get("index_columns", []) if isinstance(entry, str)]
        empty = schema.empty_table().to_pandas()
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{source}") from exc
    fields = [name for name in names if name not in index]
    decoded = list(empty.columns)
    levels = list(empty.index.names) if len(index) == empty.index.nlevels else []
    decoders: dict[object, list[str]] = {}
    for field, name in [*zip(fields, decoded, strict=False), *zip(index, levels, strict=False)]:
        decoders.setdefault(name, []).append(field)
    bound: dict[str, str] = {}
    for column in dict.fromkeys(columns):
        matches = decoders.get(column, [])
        if (
            len(fields) != len(decoded)
            or len(matches) > 1
            or (not matches and column in counts)
            or (matches and counts[matches[0]] > 1)
        ):
            raise TrainingDataError(f"{code}:{column}")
        if matches:
            bound[column] = matches[0]
    return empty, bound


def decoded_fields(
    schema: pa.Schema, columns: Sequence[str], *, source: object, code: str = "training_data_column_ambiguous"
) -> dict[str, str]:
    """The Parquet field each requested column present in `schema` is read from (schema_decode)."""
    return schema_decode(schema, columns, source=source, code=code)[1]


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
    predicate: Any  # the physical row selection, only where it is proven to select the decoded rows (else None)
    dtypes: dict[str, np.dtype[Any]]
    index_columns: list[str]
    target_col: str | None
    keep_validation_nulls: bool
    fields: dict[str, str]  # each requested logical column present in the source -> its one Parquet field
    era_col: str = ""
    eras: Sequence[object] | None = None
    decoded: bool = False  # rows are selected on the decoded role keys (row_mask over every row), not physically
    metadata: pd.DataFrame | None = None
    row_mask: np.ndarray | None = None  # over the rows `predicate` scans (every row when it is None)
    id_col: str | None = None  # the row id: copied to a column when stored as an index level, the index kept

    def roles(self) -> list[str]:
        """The logical columns this read selects rows by: the era (an era filter) and, for a validation source,
        data_type and the maturity target."""
        names = [self.era_col] if self.eras is not None else []
        if self.validation_only and "data_type" in self.fields:
            names += ["data_type", *([self.target_col] if self.target_col is not None else [])]
        return [name for name in dict.fromkeys(names) if name in self.fields]

    def role_levels(self) -> list[str]:
        """Every bound role name (era, data_type, target) the decode may hold as a stored index level."""
        names = [self.era_col, "data_type", *([self.target_col] if self.target_col is not None else [])]
        return [name for name in dict.fromkeys(names) if name in self.fields]


def _decodes_physically(schema: pa.Schema, empty: pd.DataFrame, name: str, field: str) -> bool:
    """Whether the full decode of `name` (a column, or a stored index level) has the field's own Arrow conversion
    dtype. Metadata that changes the decode (a DOUBLE declared Float32, an integer declared nullable) leaves
    membership unproven: two stored DOUBLEs 2 and 2 + 2**-30 both decode as the Float32 era 2. Necessary, not
    sufficient (_physically_selectable)."""
    decoded = empty[name].dtype if name in empty.columns else empty.index.get_level_values(name).dtype
    plain = pa.schema([schema.field(field)]).empty_table().to_pandas().iloc[:, 0].dtype
    return bool(decoded == plain)


def _is_text(kind: pa.DataType) -> bool:
    return bool(pa.types.is_string(kind) or pa.types.is_large_string(kind))


def _is_integer_operand(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _leaf_index(parquet: pq.ParquetFile, field: str) -> int | None:
    """The physical column of the top-level field `field`: the one leaf whose path is exactly that field, for a field
    that is not nested. None (nothing proven) for a nested field or when another leaf spells the same path (a dotted
    top-level name beside a nested child). Before repair-28 the first leaf *name* matched, so the statistics of a
    nested `metadata.era` certified the top-level nullable `era` and those of a nested `feature_1` the top-level one."""
    if pa.types.is_nested(parquet.schema_arrow.field(field).type):
        return None
    schema = parquet.schema
    matches = [index for index in range(len(schema)) if schema.column(index).path == field]
    return matches[0] if len(matches) == 1 else None


def _null_free(parquet: pq.ParquetFile, field: str) -> bool:
    """Whether every row group's statistics of the field's own leaf (_leaf_index) prove it holds no null (an empty
    decode cannot show the float widening pandas applies to a nullable integer that holds one). Unproven without
    that leaf."""
    column = _leaf_index(parquet, field)
    return column is not None and all(
        (stats := parquet.metadata.row_group(group).column(column).statistics) is not None and stats.null_count == 0
        for group in range(parquet.num_row_groups)
    )


def _physically_selectable(parquet: pq.ParquetFile, empty: pd.DataFrame, source: _Source) -> bool:
    """Whether the physical predicate (_source) selects exactly the rows _decoded_mask selects on decoded values.
    Proven only when, for every role the read selects by, the decode is the field's own conversion and:

    - era `isin`: a text field queried with text operands only, or an integer field queried with integer operands
      only (bool excluded) that the field type can hold, the field null-free in every row group (a null widens the
      decode to float64, merging 2**53 and 2**53 + 1). Arrow would otherwise coerce the operands (the text '2' finds
      the integer era 2, which pandas `isin` never matches) or compare values the decode no longer holds;
    - data_type `== "validation"` / `== "test"` / `is_null`: a text field (a binary field equals the literal's
      bytes in Arrow, never in the decoded `eq`);
    - the maturity target `~is_null(nan_is_null=True)`: an integer, floating or decimal field, whose nulls and NaNs
      are exactly the decoded frame's missing values.

    Anything else is selected on decoded keys (no epsilon, no coercion)."""
    schema = parquet.schema_arrow
    fields = source.fields

    def kind(name: str) -> pa.DataType:
        return schema.field(fields[name]).type

    if any(not _decodes_physically(schema, empty, name, fields[name]) for name in source.roles()):
        return False
    if source.eras is not None:
        operands = list(source.eras)
        era = kind(source.era_col)
        if _is_text(era):
            if not all(isinstance(value, str) for value in operands):
                return False
        elif pa.types.is_integer(era):
            if not all(_is_integer_operand(value) for value in operands):
                return False
            try:
                pa.array([int(value) for value in operands], type=era)
            except (OverflowError, pa.ArrowInvalid):
                return False
            if not _null_free(parquet, fields[source.era_col]):
                return False
        else:
            return False
    if source.validation_only and "data_type" in fields:
        if not _is_text(kind("data_type")):
            return False
        if source.target_col is not None:
            target = kind(source.target_col)
            if not (pa.types.is_integer(target) or pa.types.is_floating(target) or pa.types.is_decimal(target)):
                return False
    return True


def _source(
    path: Path,
    *,
    columns: Sequence[str],
    validation_only: bool,
    eras: Sequence[object] | None,
    era_col: str,
    keep_validation_nulls: bool,
    target_col: str | None,
    id_col: str | None = None,
    exact_columns: Sequence[str] = (),
) -> _Source:
    opener = _bound_opener(path)
    parquet = pq.ParquetFile(path if opener is None else opener())
    schema = parquet.schema_arrow
    validation = validation_only and target_col is not None
    wanted = [*columns, *([era_col] if eras is not None else []), *(["data_type"] if validation_only else [])]
    empty, fields = schema_decode(schema, [*wanted, *([target_col] if validation else [])], source=path)
    dtypes: dict[str, np.dtype[Any]] = {}
    exact = set(exact_columns)
    for column in dict.fromkeys(columns):
        # Direct feature storage only for a stored value column: an exact role keeps its stored values (read for that
        # role), and an index-backed name is read from its decoded level on the metadata path (before repair-28 both
        # reached `empty[column]` and failed with KeyError).
        if not str(column).startswith("feature_") or column not in fields or column in exact:
            continue
        if column not in empty.columns:
            continue
        try:
            dtype = np.dtype(empty[column].dtype)
        except TypeError:
            continue
        if dtype.kind not in "biuf":
            continue
        # Arrow promotes nullable integers/bools when converting to pandas. Keep that conversion on the metadata path
        # unless the field's own leaf statistics prove no null (_null_free).
        if dtype.kind in "biu" and not _null_free(parquet, fields[column]):
            continue
        dtypes[str(column)] = dtype

    if eras is not None and era_col not in fields:
        raise TrainingDataError(f"training_data_era_col_not_found:{era_col}")
    if validation_only and "data_type" in fields and target_col is not None and target_col not in fields:
        raise TrainingDataError(f"training_data_columns_missing:{target_col}")
    pandas_metadata = json.loads((schema.metadata or {}).get(b"pandas", b"{}"))
    index_columns = [name for name in pandas_metadata.get("index_columns", []) if isinstance(name, str)]
    source = _Source(
        path,
        _dataset(path, opener),
        validation_only,
        None,
        dtypes,
        index_columns,
        target_col,
        keep_validation_nulls,
        fields,
        era_col=era_col,
        eras=None if eras is None else list(eras),
        id_col=id_col,
    )
    # The roles' requested values are logical (decoded) values. A predicate on their physical fields is used only
    # where it is proven to select the decoded rows; otherwise every row's decoded keys are read (a bounded
    # projection of the role fields) and one row mask selects the metadata and the features alike.
    if not _physically_selectable(parquet, empty, source):
        source.decoded = True
        return source
    predicate = None
    if eras is not None:
        # The operands as one array of the era field's own type (_physically_selectable proved they fit it): Arrow
        # never infers a type of its own (before repair-28 a UINT64 era 2**63 + 1 became a signed list and overflowed).
        era_type = schema.field(fields[era_col]).type
        typed = [int(value) for value in eras] if pa.types.is_integer(era_type) else list(eras)  # type: ignore[call-overload]
        predicate = ds.field(fields[era_col]).isin(pa.array(typed, type=era_type))
    if validation_only and "data_type" in fields:
        validation_filter = ds.field(fields["data_type"]) == "validation"
        if target_col is not None:
            validation_filter = validation_filter | (
                (ds.field(fields["data_type"]) == "test") & ~ds.field(fields[target_col]).is_null(nan_is_null=True)
            )
        if keep_validation_nulls:
            validation_filter = validation_filter | ds.field(fields["data_type"]).is_null()
        predicate = validation_filter if predicate is None else predicate & validation_filter
    source.predicate = predicate
    return source


def _scanner(source: _Source, columns: list[str], *, predicate: Any) -> Any:
    return source.dataset.scanner(
        columns=columns,
        filter=predicate,
        batch_size=_BATCH_ROWS,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    )


# Every Arrow integer type, as the pandas masked type that holds its values and nulls exactly.
_MASKED_INTEGERS = {
    pa.int8(): pd.Int8Dtype(),
    pa.int16(): pd.Int16Dtype(),
    pa.int32(): pd.Int32Dtype(),
    pa.int64(): pd.Int64Dtype(),
    pa.uint8(): pd.UInt8Dtype(),
    pa.uint16(): pd.UInt16Dtype(),
    pa.uint32(): pd.UInt32Dtype(),
    pa.uint64(): pd.UInt64Dtype(),
}


def _install_exact(table: pa.Table, frame: pd.DataFrame, exact: Mapping[str, str]) -> pd.DataFrame:
    """Replace each exact column of `frame` (decoded from `table`, row for row) with its field's stored values."""
    for name, field in exact.items():
        if name in frame.columns and table.schema.names.count(field) == 1:
            column = table.column(field).to_pandas(types_mapper=_MASKED_INTEGERS.get)
            frame[name] = pd.Series(column.array, index=frame.index, copy=False)
    return frame


def decode_stored(table: pa.Table, exact: Mapping[str, str]) -> pd.DataFrame:
    """`table.to_pandas()`, except that each exact column (logical name -> its physical field in `table`) is decoded
    from its stored Arrow type alone, never through a pandas-metadata dtype: integers keep their values and nulls (a
    masked Int*/UInt* array; pandas widens a nullable 64-bit integer to float64, rounding above 2**53), a DOUBLE stays
    float64 (metadata may declare Float32), a DECIMAL stays Decimals. Only the named columns change; each is decoded
    on its own from its own field, and the frame's index and other columns are the ordinary decode's."""
    return _install_exact(table, table.to_pandas(), exact)


def _concat_exact(pieces: list[pd.DataFrame], exact_columns: Collection[str]) -> list[pd.DataFrame]:
    """Pieces whose exact columns concatenate without narrowing: where the sources store one exact column in
    different types (INT64 and UINT64, an integer and a double), pandas would unify them as Float64, so each piece
    holds that column as Python numbers (None where missing) instead. Same-typed pieces are unchanged."""
    for name in exact_columns:
        dtypes = {str(piece[name].dtype) for piece in pieces if name in piece.columns}
        if len(dtypes) < 2:
            continue
        for index, piece in enumerate(pieces):
            if name in piece.columns:
                values = piece[name].astype(object)
                pieces[index] = piece.assign(**{name: values.where(piece[name].notna(), None)})
    return pieces


def _logical_frame(
    source: _Source, table: pa.Table, names: Sequence[str], exact: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """One source's decoded frame in its logical layout, before any concatenation: every bound role (era, data_type,
    target) the file stores as a pandas index level becomes a column, and, when the caller names the id
    (source.id_col), so does every other requested name stored as a level: the id is copied and keeps the index (the
    id-index contract), any other level leaves the index. Without an id the requested non-role levels keep the pandas
    layout (they stay the index). schema_decode refuses a name that is both a column and a level, so neither can
    collide. Exact columns (decode_stored) are installed after that, positionally from their own fields, so an exact
    name stored as an index level keeps its stored values too."""
    frame = table.to_pandas()
    requested = names if source.id_col is not None else ()
    levels = [
        name
        for name in dict.fromkeys([*source.role_levels(), *requested])
        if name is not None and name not in frame.columns and name in frame.index.names
    ]
    if source.id_col is not None and source.id_col in levels:
        ids = frame.index.get_level_values(source.id_col).to_numpy(copy=True)
        frame[source.id_col] = pd.Series(ids, index=frame.index, copy=False)
    moved = [name for name in levels if name != source.id_col]
    if moved:
        frame = frame.reset_index(level=moved)
    return _install_exact(table, frame, exact or {})


def _decoded_mask(source: _Source, frame: pd.DataFrame) -> np.ndarray:
    """The rows a read selects, judged on decoded values exactly as the full pandas decode names them: the era among
    the requested eras, and for a validation source a validation row, a test row whose target is present, or (when
    kept) a row without data_type."""
    mask = np.ones(len(frame), dtype=bool)
    if source.eras is not None:
        mask &= frame[source.era_col].isin(source.eras).to_numpy(dtype=bool, na_value=False)
    if source.validation_only and "data_type" in source.fields:
        data_type = frame["data_type"]
        keep = data_type.eq("validation")
        if source.target_col is not None:
            keep = keep | (data_type.eq("test") & frame[source.target_col].notna())
        if source.keep_validation_nulls:
            keep = keep | data_type.isna()
        mask &= keep.to_numpy(dtype=bool, na_value=False)
    return mask


def _filtered_table(source: _Source, projected: list[str], mask: np.ndarray) -> pa.Table:
    """The projection's rows selected by `mask` (over every row), filtered batch by batch so no more than one batch
    of unselected rows is held."""
    scanner = _scanner(source, projected, predicate=None)
    batches: list[pa.RecordBatch] = []
    offset = 0
    for batch in scanner.to_batches():
        batches.append(batch.filter(pa.array(mask[offset : offset + batch.num_rows])))
        offset += batch.num_rows
    if offset != len(mask):
        raise TrainingDataError(f"training_data_rows_changed_during_read:{source.path}")
    return pa.Table.from_batches(batches, schema=scanner.projected_schema)


def _narrow(source: _Source, keep: np.ndarray) -> None:
    """Narrow the source's selected rows to those of its current metadata that `keep` marks."""
    if source.row_mask is None:
        source.row_mask = np.asarray(keep, dtype=bool).copy()
    else:
        source.row_mask[np.flatnonzero(source.row_mask)] = keep


def _read_metadata(
    source: _Source,
    *,
    columns: list[str],
    feature_columns: set[str],
    preserve_validation_index: bool,
    include_index: bool = True,
    exact_columns: Collection[str] = (),
    primary: bool = False,
) -> pd.DataFrame:
    """Read the requested non-feature columns of the source's selected rows. The primary read of a source selected on
    decoded keys (source.decoded) sets its row mask, over every row; any later read of that source returns every row
    for the caller to select with that mask."""
    fields = source.fields  # logical name -> physical field (schema_decode); the decoded frame is named logically
    requested = [name for name in columns if name in fields and name not in feature_columns]
    projected = [fields[name] for name in requested]
    if include_index:
        projected = list(dict.fromkeys([*projected, *source.index_columns]))
    filter_after_read = preserve_validation_index and source.validation_only and "data_type" in fields
    select = primary if source.decoded else filter_after_read
    roles = source.roles() if select else []
    if source.validation_only and "data_type" in fields and not source.decoded:
        roles = list(dict.fromkeys([*roles, *source.roles()]))
    projected = list(dict.fromkeys([*projected, *(fields[name] for name in roles)]))
    # A projected metadata column also carries the row count/RangeIndex when
    # callers request only features from a file without a physical index.
    if not projected:
        projected = [source.dataset.schema.names[0]]
    exact = {name: fields[name] for name in exact_columns if name in fields}

    if source.decoded and select and not filter_after_read:
        # Keys first (the role fields alone), then the projection filtered batch by batch: the fold's rows and its
        # fresh index, as a physical predicate would have produced them.
        keys = _logical_frame(
            source, _scanner(source, [fields[name] for name in roles], predicate=None).to_table(), roles
        )
        mask = _decoded_mask(source, keys)
        del keys
        source.row_mask = mask
        frame = _logical_frame(source, _filtered_table(source, projected, mask), requested, exact)
    else:
        predicate = None if filter_after_read or source.decoded else source.predicate
        frame = _logical_frame(source, _scanner(source, projected, predicate=predicate).to_table(), requested, exact)
        if select:
            mask = _decoded_mask(source, frame)
            if source.decoded:
                source.row_mask = mask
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
                fields = [source.fields[name] for name in names]
                for batch in _scanner(source, fields, predicate=source.predicate).to_batches():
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
    exact_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Read ordered sources with one final allocation per feature dtype.

    Each source tuple is (path, validation_only). Validation sources also admit
    test rows with a mature target_col when supplied. With an era filter, preserve
    the existing Arrow-filtered fold semantics; whole-source reads preserve the
    pandas index through validation filtering. No global pandas/Arrow options
    are changed, and returned columns keep their ordinary NumPy/pandas dtypes.
    An explicit feature_storage_dir uses temporary disk-backed buffers, removed
    when the last array view is released. Callers own process resource limits.
    `exact_columns` keep their stored values (decode_stored), across differently typed
    sources too (_concat_exact); a named `feature_*` column is read as a value column
    for that role, never through the feature storage. Every column is read from the
    field the pandas decode names it from (schema_decode), never by its spelling alone.
    """
    selected = list(dict.fromkeys(columns))
    sources: list[_Source] = []
    try:
        sources = [
            _source(
                path,
                columns=[*selected, *required_columns, *([id_col] if row_ids is not None and id_col else [])],
                validation_only=validation_only,
                eras=eras,
                era_col=era_col,
                keep_validation_nulls=keep_validation_nulls,
                target_col=target_col,
                id_col=id_col,
                exact_columns=[name for name in exact_columns if name in selected],
            )
            for path, validation_only in source_specs
        ]
        if not sources:
            return pd.DataFrame(columns=selected)
        for source in sources:
            missing = [name for name in required_columns if name not in source.fields]
            if missing:
                raise TrainingDataError(f"training_data_columns_missing:{','.join(missing)}")

        # A column the caller names for exact verification is read for that role, whatever its name: a configured
        # scoring target may be spelled `feature_*`, and the feature paths below (direct float storage, or pandas'
        # per-column decode of a nullable integer) would round its stored integers before they are compared.
        exact = [name for name in dict.fromkeys(exact_columns) if name in selected]
        feature_dtypes: dict[str, np.dtype[Any]] = {}
        for name in selected:
            if name not in exact and all(name in source.dtypes for source in sources):
                feature_dtypes[name] = np.result_type(*(source.dtypes[name] for source in sources))
        feature_columns = {
            name
            for name in selected
            if name.startswith("feature_") and name not in exact and any(name in source.fields for source in sources)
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
                exact_columns=exact,
                primary=True,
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
                wanted = np.asarray(ids.isin(row_ids), dtype=bool)
                _narrow(source, wanted)
                source.metadata = source.metadata.loc[wanted]
            if labeled_only:
                if target_col is None:
                    raise TrainingDataError("training_labeled_read_requires_target")
                targets = pd.to_numeric(source.metadata[target_col], errors="coerce")
                labeled = np.isfinite(targets.to_numpy(dtype=float, na_value=np.nan))
                _narrow(source, labeled)
                source.metadata = source.metadata.iloc[np.flatnonzero(labeled)]
        if eras is not None:
            sources = [source for source in sources if source.metadata is not None and len(source.metadata)]
        if not sources:
            return pd.DataFrame(columns=selected)

        metadata = pd.concat(
            _concat_exact([source.metadata for source in sources if source.metadata is not None], exact), axis=0
        )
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
                if name in source.fields:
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
