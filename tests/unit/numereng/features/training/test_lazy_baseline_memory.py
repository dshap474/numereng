"""Check baseline-filtered feature allocation and sequential CV input lifetimes.

USAGE:
    uv run pytest -q tests/unit/numereng/features/training/test_lazy_baseline_memory.py
"""

from __future__ import annotations

import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numereng.features.scoring.metrics import attach_benchmark_predictions
from numereng.features.training import _bounded_parquet as reader
from numereng.features.training import _pipeline as pipeline
from numereng.features.training import cv, model_factory
from numereng.features.training.errors import TrainingDataError
from numereng.features.training.models import FoldJoinColumn, LazyParquetFoldDataProvider, build_model_data_loader
from numereng.features.training.repo import load_full_data

# --------------------------------------------------------------------------- #
# Small real Parquet fixtures and independent materialized reference
# --------------------------------------------------------------------------- #


class _NoDownload:
    def download_dataset(self, filename: str, *, dest_path: str | None = None, round_num: int | None = None) -> str:
        raise AssertionError("Tests must use their local fixture")


def _fixture(tmp_path: Path, indexed: bool = False) -> tuple[tuple[Path, Path], pd.DataFrame]:
    folder = tmp_path / "v5.3"
    folder.mkdir()
    frame = pd.DataFrame(
        {
            "id": [f"id_{i}" for i in range(12)],
            "era": np.repeat(["0001", "0002", "0003"], 4),
            "target": np.linspace(0, 1, 12),
            "feature_a": np.arange(12, dtype=np.int8) % 5,
            "feature_b": pd.Series([1, None, 2, 3] * 3, dtype="Int8"),
        }
    )
    benchmark = frame.loc[[1, 3, 4, 6, 7, 8, 10, 11], ["id", "era"]].copy()
    benchmark["baseline"] = np.linspace(0.1, 0.8, len(benchmark))
    benchmark = benchmark.set_index("id").iloc[::-1]
    if indexed:
        frame = frame.set_index("id")
    paths = (folder / "train.parquet", folder / "validation.parquet")
    frame.iloc[:8].to_parquet(paths[0], index=indexed, row_group_size=3)
    validation = frame.iloc[8:].copy()
    validation["data_type"] = ["validation", None, "validation", "live"]
    validation.to_parquet(paths[1], index=indexed, row_group_size=2)
    return paths, benchmark


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("eras", [["0001", "0003"], ["0002"], ["0099"]])
def test_baseline_join_allocates_only_selected_feature_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indexed: bool, eras: list[str]
) -> None:
    paths, benchmark = _fixture(tmp_path, indexed)
    full = load_full_data(
        _NoDownload(),
        "v5.3",
        "non_downsampled",
        ["feature_a", "feature_b"],
        "era",
        "target",
        "id",
        "train_plus_validation",
        data_root=tmp_path,
    )
    joined = attach_benchmark_predictions(full, benchmark, "baseline")
    expected = build_model_data_loader(
        full=joined, x_cols=["feature_a", "feature_b", "baseline"], era_col="era", target_col="target", id_col="id"
    ).load(eras)
    allocations: list[np.ndarray] = []
    fill = reader._fill_features

    def record(sources, columns, storage):
        allocations.append(storage)
        return fill(sources, columns, storage)

    monkeypatch.setattr(reader, "_fill_features", record)
    loader = LazyParquetFoldDataProvider(
        paths,
        "era",
        "target",
        "id",
        ("feature_a", "feature_b", "baseline"),
        join_columns=(FoldJoinColumn(benchmark, "baseline"),),
        keep_validation_nulls=False,
    )
    actual = loader.load(eras)
    pd.testing.assert_frame_equal(
        actual.X.reset_index(drop=True), expected.X.reset_index(drop=True), check_dtype=bool(len(actual.X))
    )
    pd.testing.assert_series_equal(
        actual.y.reset_index(drop=True), expected.y.reset_index(drop=True), check_dtype=bool(len(actual.X))
    )
    assert actual.id is not None and expected.id is not None
    assert actual.id.tolist() == expected.id.tolist()
    if len(actual.X):
        assert all(array.shape[1] == len(actual.X) for array in allocations)
        assert any(np.shares_memory(actual.X["feature_a"].to_numpy(), array) for array in allocations)


def test_metadata_only_read_still_validates_required_features(tmp_path: Path) -> None:
    _fixture(tmp_path)
    with pytest.raises(TrainingDataError, match="training_data_columns_missing:feature_missing"):
        load_full_data(
            _NoDownload(),
            "v5.3",
            "non_downsampled",
            ["feature_missing"],
            "era",
            "target",
            "id",
            data_root=tmp_path,
            metadata_only=True,
        )


# --------------------------------------------------------------------------- #
# Pipeline routing and train/validation lifetime guarantees
# --------------------------------------------------------------------------- #


def test_cv_releases_training_features_before_loading_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths, benchmark = _fixture(tmp_path)
    loader = LazyParquetFoldDataProvider(
        paths,
        "era",
        "target",
        "id",
        ("feature_a", "baseline"),
        join_columns=(FoldJoinColumn(benchmark, "baseline"),),
        keep_validation_nulls=False,
    )
    training_frame = None
    validated_release = []
    original = LazyParquetFoldDataProvider.load

    def load(self, eras):
        nonlocal training_frame
        if "feature_a" in self.x_cols and list(eras) == ["0003"]:
            assert training_frame is not None and training_frame() is None
            validated_release.append(True)
        batch = original(self, eras)
        if "feature_a" in self.x_cols and list(eras) == ["0001", "0002"]:
            training_frame = weakref.ref(batch.X)
        return batch

    class Model:
        def fit(self, X, y):
            assert len(X) == 5
            return self

        def predict(self, X):
            return X["feature_a"].to_numpy(dtype=float)

    monkeypatch.setattr(LazyParquetFoldDataProvider, "load", load)
    monkeypatch.setattr(cv, "build_model", lambda *args, **kwargs: Model())
    predictions, meta = cv.build_oof_predictions(
        ["0001", "0002", "0003"],
        loader,
        "test",
        {},
        {},
        {"mode": "train_validation_holdout", "embargo": 0, "train_eras": ["0001", "0002"], "val_eras": ["0003"]},
        "id",
        "era",
        "target",
    )
    assert validated_release == [True]
    assert len(predictions) == 2 and meta["folds_used"] == 1


@pytest.mark.parametrize(
    "model_type, readonly",
    [("custom", False), ("custom", True), ("LGBMRegressor", True), ("XGBoostRegressor", True)],
)
def test_pipeline_keeps_raw_era_coverage_and_joins_before_feature_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_type: str, readonly: bool
) -> None:
    paths, benchmark = _fixture(tmp_path)
    benchmark.reset_index().rename(columns={"baseline": "prediction"}).to_parquet(tmp_path / "benchmark.parquet")

    class Model:
        read_only_inputs = readonly

    if model_type == "custom":
        monkeypatch.setattr(model_factory, "_resolve_model_class", lambda *args: Model)
    monkeypatch.setattr(pipeline, "load_features", lambda *args, **kwargs: ["feature_a", "feature_b"])
    monkeypatch.setattr(
        pipeline, "load_full_data", lambda *args, **kwargs: load_full_data(*args, **{**kwargs, "data_root": tmp_path})
    )
    monkeypatch.setattr(pipeline, "resolve_fold_lazy_source_paths", lambda *args, **kwargs: paths)
    monkeypatch.setattr(pipeline, "_record_telemetry_stage", lambda *args, **kwargs: None)
    state = pipeline.TrainingPipelineState(Path("test.json"), None, None, None, None, None, None, None, None)
    state.training_client = _NoDownload()
    state.data_root = tmp_path  # fit loaders read the run store's datasets, never the CWD default
    state.model_type = model_type
    state.dataset_scope = "train_plus_validation"
    state.x_groups = ["features", "baseline"]
    state.baselines_dir = tmp_path
    state.model_config = {"baseline": {"name": "baseline", "predictions_path": "benchmark.parquet"}}
    pipeline.load_training_data(state)
    assert state.all_eras == ["0001", "0002", "0003"]
    assert state.full_rows == 10  # excludes validation null/live rows, before baseline intersection
    lazy = model_type == "custom" and readonly
    assert isinstance(state.data_loader, LazyParquetFoldDataProvider) == lazy
    assert (state.full is None) == lazy
    assert state.data_loader is not None
    actual = state.data_loader.load(["0003"])
    assert actual.id is not None and actual.id.tolist() == ["id_8", "id_10"]


@pytest.mark.parametrize("with_baseline", [False, True])
def test_full_history_filters_labels_before_allocating_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_baseline: bool
) -> None:
    paths, benchmark = _fixture(tmp_path)
    train = pd.read_parquet(paths[0])
    train.loc[1, "target"] = np.nan
    train.loc[4, "target"] = np.inf
    train.to_parquet(paths[0], index=False)
    joins = (FoldJoinColumn(benchmark, "baseline"),) if with_baseline else ()
    columns = ("feature_a", "baseline") if with_baseline else ("feature_a",)
    loader = LazyParquetFoldDataProvider(
        paths, "era", "target", "id", columns, join_columns=joins, keep_validation_nulls=False
    )
    eras = ["0001", "0002", "0003"]
    reference, dropped = cv._filter_labeled_batch(loader.load(eras), target_col="target", split="full_history")
    allocations = []
    fill = reader._fill_features

    def record(sources, names, storage):
        allocations.append(storage.shape[1])
        return fill(sources, names, storage)

    class Model:
        def fit(self, X, y):
            pd.testing.assert_frame_equal(X.reset_index(drop=True), reference.X.reset_index(drop=True))
            pd.testing.assert_series_equal(y.reset_index(drop=True), reference.y.reset_index(drop=True))
            return self

        def predict(self, X):
            return X["feature_a"].to_numpy(dtype=float)

    monkeypatch.setattr(reader, "_fill_features", record)
    monkeypatch.setattr(cv, "build_model", lambda *args, **kwargs: Model())
    result = cv.fit_full_history_model(
        eras=eras,
        data_loader=loader,
        model_type="test",
        model_params={},
        model_config={},
        id_col="id",
        era_col="era",
        target_col="target",
    )
    assert dropped == 2
    assert result.meta["folds"][0]["train_rows_unlabeled_dropped"] == dropped
    assert result.predictions["id"].tolist() == reference.id.tolist()
    assert allocations and all(rows == len(reference.X) for rows in allocations)
