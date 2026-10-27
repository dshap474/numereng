"""Verify opt-in fold sharing and default input ownership through training.

USAGE:
    uv run pytest -q tests/unit/numereng/features/training/test_shared_fold_views.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from numereng.features.models.lgbm import LGBMRegressor
from numereng.features.models.xgboost import XGBoostRegressor
from numereng.features.training import cv
from numereng.features.training.models import build_model_data_loader
from numereng.features.training.target_transforms import TargetTransformWrapper

# --------------------------------------------------------------------------- #
# Loader ownership and selection correctness
# --------------------------------------------------------------------------- #


def _source_frame() -> pd.DataFrame:
    storage = np.arange(36, dtype=np.int8).reshape(3, 12) % 5
    frame = pd.DataFrame({f"feature_{i}": storage[i] for i in range(3)}, copy=False)
    frame["era"] = np.repeat(["0001", "0002", "0003"], 4)
    frame["target"] = np.linspace(0, 1, 12)
    frame.index = pd.Index([f"id_{i}" for i in range(12)], name="id")
    return frame


@pytest.mark.parametrize("eras, shares", [(["0002"], True), (["0001", "0003"], False), ([], False)])
def test_shared_selection_matches_independent_batch(eras: list[str], shares: bool) -> None:
    full = _source_frame()
    loader = build_model_data_loader(
        full=full, x_cols=["feature_0", "feature_2"], era_col="era", target_col="target", id_col="id"
    )
    ordinary = loader.load(eras)
    shared = loader.load(eras, allow_shared_views=True)
    pd.testing.assert_frame_equal(shared.X, ordinary.X)
    pd.testing.assert_series_equal(shared.y, ordinary.y)
    pd.testing.assert_series_equal(shared.era, ordinary.era)
    assert shared.id is not None and ordinary.id is not None
    pd.testing.assert_series_equal(shared.id, ordinary.id)
    for name in shared.X:
        assert np.shares_memory(shared.X[name].to_numpy(), full[name].to_numpy()) == shares
        assert not np.shares_memory(ordinary.X[name].to_numpy(), full[name].to_numpy())
    if len(ordinary.X):
        before = full.copy(deep=True)
        ordinary.X.iloc[0, 0] = 99
        ordinary.y.iloc[0] = -1
        pd.testing.assert_frame_equal(full, before)


# --------------------------------------------------------------------------- #
# Capability routing through CV, full-history fitting, and target wrappers
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("full_history", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_training_shares_only_for_opted_in_models(
    monkeypatch: pytest.MonkeyPatch, read_only: bool, full_history: bool, wrapped: bool
) -> None:
    full = _source_frame()
    before = full.copy(deep=True)
    observed: list[bool] = []

    class Model:
        read_only_inputs = read_only

        def fit(self, X: pd.DataFrame, y: pd.Series) -> Model:
            observed.append(np.shares_memory(X["feature_0"].to_numpy(), full["feature_0"].to_numpy()))
            assert len(X) == len(y)
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            observed.append(np.shares_memory(X["feature_0"].to_numpy(), full["feature_0"].to_numpy()))
            return np.full(len(X), 0.42)

    model = TargetTransformWrapper(Model(), {}) if wrapped else Model()
    monkeypatch.setattr(cv, "build_model", lambda *args, **kwargs: model)
    loader = build_model_data_loader(
        full=full, x_cols=["feature_0", "feature_2"], era_col="era", target_col="target", id_col="id"
    )
    if full_history:
        fitted = cv.fit_full_history_model(
            eras=full["era"],
            data_loader=loader,
            model_type="test_model",
            model_params={},
            model_config={},
            id_col="id",
            era_col="era",
            target_col="target",
        )
        assert len(fitted.predictions) == 12
    else:
        predictions, _ = cv.build_oof_predictions(
            eras=full["era"],
            data_loader=loader,
            model_type="test_model",
            model_params={},
            model_config={},
            id_col="id",
            era_col="era",
            target_col="target",
            cv_config={
                "mode": "train_validation_holdout",
                "embargo": 0,
                "train_eras": ["0001", "0002"],
                "val_eras": ["0003"],
            },
        )
        assert len(predictions) == 4
    assert observed == [read_only, read_only]
    pd.testing.assert_frame_equal(full, before)


# --------------------------------------------------------------------------- #
# Built-in feature filtering preserves pandas selection semantics
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("model_cls", [LGBMRegressor, XGBoostRegressor])
@pytest.mark.parametrize(
    "columns, features, shared",
    [
        (["feature_a", "feature_b"], ["feature_a", "feature_b"], True),
        (["feature_b", "feature_a"], ["feature_a", "feature_b"], False),
        (["feature_a", "feature_b"], ["feature_a"], False),
        (["feature_a", "feature_a"], ["feature_a", "feature_a"], False),
        (["feature_a", "feature_b"], ["feature_a", "feature_a"], False),
    ],
)
def test_builtin_feature_filter_shares_only_exact_unique_columns(
    model_cls: type[LGBMRegressor] | type[XGBoostRegressor],
    columns: list[str],
    features: list[str],
    shared: bool,
) -> None:
    frame = pd.DataFrame(np.arange(8, dtype=np.float32).reshape(4, 2), columns=columns)
    actual = model_cls._filter_features(frame, features)
    pd.testing.assert_frame_equal(actual, frame[features])
    assert (actual is frame) == shared
    assert model_cls.read_only_inputs
