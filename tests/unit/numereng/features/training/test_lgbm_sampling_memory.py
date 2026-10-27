"""Check bounded sampling against LightGBM's original samples, bins and predictions.

USAGE: uv run pytest tests/unit/numereng/features/training/test_lgbm_sampling_memory.py
"""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from numereng.features.models import lgbm as lgbm_module
from numereng.features.models.lgbm import LGBMRegressor, _sample_columns
from numereng.features.training.errors import TrainingModelError

# --------------------------------------------------------------------------- #
# Upstream reference constructor
# --------------------------------------------------------------------------- #


class _Sequence(lgb.Sequence):
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: Any) -> np.ndarray:
        return self.values[index]


class _Dataset(lgb.Dataset):
    def get_params(self) -> dict[str, Any]:
        return dict(self.params or {})


# --------------------------------------------------------------------------- #
# Sampling values, bin layout and prediction parity
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [0, 43])
def test_samples_match_upstream_with_nullable_and_boundary_values(seed: int) -> None:
    rng = np.random.default_rng(8)
    columns = [
        rng.integers(0, 5, 2049, dtype=np.int8),
        rng.normal(size=2049).astype(np.float32),
        pd.array(rng.normal(size=2049), dtype="Float32"),
    ]
    columns[1][:9] = [np.nan, np.inf, -np.inf, 0, -0.0, 1e-40, -1e-40, 1e-10, -1e-10]
    columns[2][::7] = pd.NA
    values = np.column_stack(
        [c.to_numpy(dtype=np.float64, na_value=np.nan) if hasattr(c, "to_numpy") else c for c in columns]
    ).astype(np.float64)
    dataset = _Dataset(None, params={"data_random_seed": seed, "bin_construct_sample_cnt": 521})
    indices = dataset._create_sample_indices(len(values))
    expected, expected_indices = dataset._Dataset__sample([_Sequence(values)], len(values))
    actual, actual_indices = _sample_columns(columns, indices, lgb.basic.ZERO_THRESHOLD)
    for old, new, old_indices, new_indices in zip(expected, actual, expected_indices, actual_indices, strict=True):
        np.testing.assert_array_equal(new, old)
        np.testing.assert_array_equal(new_indices, old_indices)
        assert new.dtype == np.float64
        assert new_indices.dtype == np.int32


def test_native_bins_and_predictions_match_upstream_sequence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rng = np.random.default_rng(41)
    features = pd.DataFrame(rng.normal(size=(4097, 11)).astype(np.float32))
    features.columns = [f"feature_{i}" for i in features]
    features.iloc[::9, 1] = np.nan
    features.iloc[::11, 2] = 0
    target = pd.Series(rng.normal(size=len(features)))
    original_train = lgb.train
    reference = []
    sample_references = []
    original_push = lgb.Dataset._push_rows

    def record_samples(*args: Any) -> Any:
        samples, indices = _sample_columns(*args)
        sample_references.extend(weakref.ref(array) for array in [*samples, *indices])
        return samples, indices

    def check_released(self: Any, data: Any) -> Any:
        assert all(reference() is None for reference in sample_references)
        return original_push(self, data)

    monkeypatch.setattr(lgbm_module, "_sample_columns", record_samples)
    monkeypatch.setattr(lgb.Dataset, "_push_rows", check_released)

    def compare_train(params: dict[str, Any], dataset: Any, **kwargs: Any) -> Any:
        legacy = _Dataset(
            _Sequence(features.to_numpy(dtype=np.float64)),
            label=target.to_numpy(),
            params=params,
            feature_name=list(features.columns),
        )
        legacy.construct().save_binary(str(tmp_path / "legacy.bin"))
        dataset.construct().save_binary(str(tmp_path / "bounded.bin"))
        assert (tmp_path / "bounded.bin").read_bytes() == (tmp_path / "legacy.bin").read_bytes()
        reference.append(original_train(params, legacy, **kwargs))
        return original_train(params, dataset, **kwargs)

    monkeypatch.setattr(lgb, "train", compare_train)
    model = LGBMRegressor(
        device_type="cpu",
        n_estimators=12,
        num_leaves=7,
        max_depth=3,
        min_child_samples=4,
        subsample_for_bin=521,
        random_state=43,
        n_jobs=2,
        deterministic=True,
        force_col_wise=True,
    )
    # Exercise the same constructor on CPU so ordinary CI does not need a GPU.
    model._fit_native(features, target)
    np.testing.assert_array_equal(model.booster_.predict(features), reference[0].predict(features))
    assert model.booster_.model_to_string() == reference[0].model_to_string()


def test_unvalidated_sequence_backend_version_fails_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    model = LGBMRegressor(device_type="cuda")
    monkeypatch.setattr(lgb, "__version__", "99.0.0")
    with pytest.raises(TrainingModelError, match="sequence_version_unsupported"):
        model.fit(pd.DataFrame({"feature_a": [0.0, 1.0]}), pd.Series([0.0, 1.0]))


def test_sampling_mapped_columns_preserves_values_and_releases_each_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import mmap

    storage = np.memmap(tmp_path / "features.dat", mode="w+", dtype=np.float32, shape=(3, 8193))
    storage[:] = np.arange(storage.size).reshape(storage.shape) % 5
    storage.flush()
    before = (tmp_path / "features.dat").read_bytes()
    indices = np.arange(0, storage.shape[1], 7, dtype=np.int32)
    original = lgbm_module._mapped_storage
    released = []

    class Mapping:
        def __init__(self, mapping: Any) -> None:
            self.mapping = mapping

        def madvise(self, advice: int) -> None:
            released.append(advice)
            self.mapping.madvise(advice)

    monkeypatch.setattr(lgbm_module, "_mapped_storage", lambda array: Mapping(original(array)))
    samples, positions = _sample_columns(list(storage), indices, lgb.basic.ZERO_THRESHOLD)
    for column, sample, position in zip(storage, samples, positions, strict=True):
        values = column[indices].astype(np.float64)
        keep = values != 0
        np.testing.assert_array_equal(sample, values[keep])
        np.testing.assert_array_equal(position, np.flatnonzero(keep).astype(np.int32))
    if hasattr(mmap, "MADV_DONTNEED"):
        assert released == [mmap.MADV_DONTNEED] * len(storage)
    assert (tmp_path / "features.dat").read_bytes() == before
