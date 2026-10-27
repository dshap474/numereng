"""Verify bounded loading preserves the existing Parquet/pandas data contract.

USAGE:
    uv run pytest -q tests/unit/numereng/features/training/test_bounded_parquet.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest
from pandas.testing import assert_frame_equal

from numereng.features.training import _bounded_parquet as reader
from numereng.features.training import models
from numereng.features.training.errors import TrainingDataError
from numereng.features.training.repo import load_fold_data_lazy

# --------------------------------------------------------------------------- #
# Independent legacy results and mixed data fixtures
# --------------------------------------------------------------------------- #


def _write_sources(tmp_path: Path, *, indexed: bool, statistics: bool = True) -> tuple[Path, Path]:
    rng = np.random.default_rng(14)
    columns = {f"feature_{i}": rng.integers(0, 5, 11, dtype=np.int8) for i in range(7)}
    frame = pd.DataFrame(columns)
    frame["feature_float"] = np.linspace(0, 1, 11, dtype=np.float32)
    frame.loc[3, "feature_float"] = np.nan
    frame["feature_nullable"] = pd.Series([1, None, 3, 2, 0, 1, None, 4, 0, 2, 1], dtype="Int8")
    frame["feature_category"] = pd.Categorical(["a", "b", "a", "b", "c", "a", "c", "a", "b", "c", "a"])
    frame["id"] = [f"row_{i}" for i in range(11)]
    frame["era"] = ["0001", "0001", "0002", "0002", "0003", "0003", "0004", "0004", "0005", "0005", "0006"]
    frame["target"] = np.linspace(0.1, 0.9, 11, dtype=np.float32)
    frame["data_type"] = ["train"] * 5 + ["validation", "live", "validation", None, "validation", "live"]
    if indexed:
        frame = frame.set_index("id")
    paths = (tmp_path / "train.parquet", tmp_path / "validation.parquet")
    frame.iloc[:5].to_parquet(paths[0], index=indexed, row_group_size=2, write_statistics=statistics)
    frame.iloc[5:].to_parquet(paths[1], index=indexed, row_group_size=2, write_statistics=statistics)
    return paths


def _columns() -> list[str]:
    return [
        "era",
        "target",
        "feature_6",
        "feature_1",
        "feature_float",
        "feature_0",
        "feature_nullable",
        "feature_5",
        "feature_category",
        "id",
    ]


def _legacy_fold(paths: tuple[Path, Path], columns: list[str], eras: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        dataset = ds.dataset(path)
        predicate = ds.field("era").isin(eras)
        projected = list(columns)
        if path.name == "validation.parquet":
            predicate = predicate & ((ds.field("data_type") == "validation") | ds.field("data_type").is_null())
            projected.append("data_type")
        frame = dataset.to_table(columns=projected, filter=predicate).to_pandas()
        if path.name == "validation.parquet":
            frame = frame.drop(columns=["data_type"])
        frame = frame[[name for name in columns if name in frame.columns]]
        if len(frame):
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=columns)
    result = pd.concat(frames)
    if "id" in columns and "id" not in result.columns:
        result["id"] = result.index
    return result


# --------------------------------------------------------------------------- #
# Row, value, dtype, index, and filtering parity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("eras", [["0002", "0004", "0005"], ["0001"], ["9999"]])
@pytest.mark.parametrize("statistics", [True, False])
@pytest.mark.parametrize("include_id", [True, False])
def test_fold_matches_legacy_for_small_batches_and_column_groups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    indexed: bool,
    eras: list[str],
    statistics: bool,
    include_id: bool,
) -> None:
    paths = _write_sources(tmp_path, indexed=indexed, statistics=statistics)
    monkeypatch.setattr(reader, "_BATCH_ROWS", 2)
    monkeypatch.setattr(reader, "_COLUMN_GROUP_SIZE", 2)
    columns = [name for name in _columns() if include_id or name != "id"]
    expected = _legacy_fold(paths, columns, eras)
    actual = load_fold_data_lazy(
        paths,
        columns=columns,
        eras=[*eras],
        era_col="era",
        id_col="id" if include_id else None,
        keep_validation_nulls=True,
    )
    assert_frame_equal(actual, expected, check_exact=True)


def test_required_columns_are_checked_in_each_source_before_loading(tmp_path: Path) -> None:
    paths = (tmp_path / "train.parquet", tmp_path / "validation.parquet")
    pd.DataFrame({"era": ["0001"], "feature_one": [1]}).to_parquet(paths[0])
    pd.DataFrame({"era": ["0002"]}).to_parquet(paths[1])
    with pytest.raises(TrainingDataError, match="training_data_columns_missing:feature_one"):
        reader.read_training_parquet(
            [(path, False) for path in paths],
            columns=["era", "feature_one"],
            era_col="era",
            required_columns=["feature_one"],
        )


@pytest.mark.parametrize("indexed", [False, True])
def test_full_sources_match_pandas_including_validation_index(tmp_path: Path, indexed: bool) -> None:
    paths = _write_sources(tmp_path, indexed=indexed)
    frames = []
    for path in paths:
        columns = [*_columns(), "data_type"] if path.name == "validation.parquet" else _columns()
        frame = pd.read_parquet(path, columns=columns)
        if path.name == "validation.parquet":
            frame = frame.loc[frame["data_type"] == "validation"].drop(columns=["data_type"])
        frames.append(frame)
    expected = pd.concat(frames)
    actual = reader.read_training_parquet([(paths[0], False), (paths[1], True)], columns=_columns(), era_col="era")
    assert_frame_equal(actual, expected, check_exact=True)


def test_missing_and_nullable_primitive_features_keep_pandas_promotion(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = (tmp_path / "train.parquet", tmp_path / "validation.parquet")
    pq.write_table(
        pa.table(
            {
                "era": ["0001", "0002"],
                "feature_nullable": pa.array([1, None], type=pa.int8()),
                "feature_missing": pa.array([2, 3], type=pa.int8()),
                "feature_widen": pa.array([1, 4], type=pa.int8()),
            }
        ),
        paths[0],
    )
    pq.write_table(
        pa.table(
            {
                "era": ["0003"],
                "feature_nullable": pa.array([2], type=pa.int8()),
                "feature_widen": pa.array([300], type=pa.int16()),
            }
        ),
        paths[1],
    )
    columns = ["era", "feature_nullable", "feature_missing", "feature_widen"]
    expected = pd.concat([pd.read_parquet(path) for path in paths])[columns]
    actual = reader.read_training_parquet([(path, False) for path in paths], columns=columns, era_col="era")
    assert_frame_equal(actual, expected, check_exact=True)


# --------------------------------------------------------------------------- #
# Ownership across the final provider boundary
# --------------------------------------------------------------------------- #


def test_lazy_provider_does_not_copy_the_completed_feature_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"era": ["0001", "0001"], "target": [0.1, 0.2], "feature_1": np.array([1, 2], dtype=np.int8)})
    monkeypatch.setattr(models, "load_fold_data_lazy", lambda *args, **kwargs: frame)
    loader = models.LazyParquetFoldDataProvider(
        source_paths=(Path("train.parquet"),),
        era_col="era",
        target_col="target",
        id_col=None,
        x_cols=("feature_1",),
    )
    batch = loader.load(["0001"])
    assert np.shares_memory(batch.X["feature_1"].to_numpy(), frame["feature_1"].to_numpy())


def test_materialized_batch_is_independent_of_the_source_frame() -> None:
    frame = pd.DataFrame(
        {"era": ["0001", "0002", "0002"], "target": [0.1, 0.2, 0.3], "feature_1": np.array([1, 2, 3], dtype=np.int8)}
    )
    loader = models.build_model_data_loader(
        full=frame,
        era_col="era",
        target_col="target",
        id_col=None,
        x_cols=["feature_1"],
    )
    batch = loader.load(["0002"])
    batch.X.iloc[0, 0] = 4
    assert frame["feature_1"].tolist() == [1, 2, 3]
    assert batch.y.tolist() == [0.2, 0.3]


# --------------------------------------------------------------------------- #
# Opt-in disk-backed storage retains values, views, and temporary-file lifetime
# --------------------------------------------------------------------------- #


def test_disk_backed_features_match_memory_and_live_until_last_view(tmp_path: Path) -> None:
    import gc

    sources = _write_sources(tmp_path, indexed=False)
    columns = ["id", "era", "target", "feature_0", "feature_1", "feature_float"]
    specs = [(sources[0], False), (sources[1], True)]
    expected = reader.read_training_parquet(specs, columns=columns, era_col="era")
    directory = tmp_path / "mapped"
    actual = reader.read_training_parquet(specs, columns=columns, era_col="era", feature_storage_dir=directory)
    assert_frame_equal(actual, expected)
    paths = list(directory.glob("features-*.dat"))
    assert paths
    view = actual["feature_0"].to_numpy(copy=False)
    del actual
    gc.collect()
    np.testing.assert_array_equal(view, expected.feature_0.to_numpy())
    assert list(directory.glob("features-*.dat"))
    del view
    gc.collect()
    assert not list(directory.glob("features-*.dat"))
