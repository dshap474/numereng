"""Verify disk-backed CV resumption, released frames and unchanged OOF results.

USAGE: uv run pytest tests/unit/numereng/features/training/test_cv_checkpoint_memory.py
"""

from __future__ import annotations

import gc
import hashlib
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from numereng.features.training import cv
from numereng.features.training.errors import TrainingError
from numereng.features.training.fold_checkpoints import FoldCheckpoints
from numereng.features.training.models import build_model_data_loader

# --------------------------------------------------------------------------- #
# Interrupted CV and checkpoint integrity
# --------------------------------------------------------------------------- #


def test_checkpointed_cv_releases_completed_frames_and_resumes_identically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    frame = pd.DataFrame(
        {
            "era": np.repeat(np.arange(1, 9), 2),
            "id": [f"id_{i}" for i in range(16)],
            "feature_a": np.arange(16, dtype=np.float32),
            "target": np.arange(16, dtype=np.float32) / 16,
        }
    )
    references: list[weakref.ReferenceType[pd.DataFrame]] = []
    fits: list[int] = []
    interrupt = False

    class Model:
        def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
            gc.collect()
            assert all(reference() is None for reference in references)
            fits.append(len(X))
            if interrupt and len(fits) == 2:
                raise RuntimeError("interrupted fold")

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return X["feature_a"].to_numpy() / 16

    monkeypatch.setattr(cv, "build_model", lambda *args, **kwargs: Model())
    kwargs: dict[str, Any] = {
        "eras": frame["era"],
        "data_loader": build_model_data_loader(
            full=frame,
            x_cols=["feature_a"],
            era_col="era",
            target_col="target",
            id_col="id",
        ),
        "model_type": "LGBMRegressor",
        "model_params": {},
        "model_config": {},
        "cv_config": {"embargo": 0, "mode": "official_walkforward", "chunk_size": 2, "min_train_size": 1},
        "id_col": "id",
        "era_col": "era",
        "target_col": "target",
    }
    expected, expected_meta = cv.build_oof_predictions(**kwargs)
    save, load = FoldCheckpoints.save, FoldCheckpoints.load

    def record_save(self: FoldCheckpoints, fold: int, signature: str, frame: pd.DataFrame, metadata: Any) -> None:
        save(self, fold, signature, frame, metadata)
        references.append(weakref.ref(frame))

    def record_load(self: FoldCheckpoints, fold: int, signature: str) -> Any:
        result = load(self, fold, signature)
        if result is not None:
            references.append(weakref.ref(result[0]))
        return result

    monkeypatch.setattr(FoldCheckpoints, "save", record_save)
    monkeypatch.setattr(FoldCheckpoints, "load", record_load)
    kwargs["checkpoint_dir"] = tmp_path / "checkpoints"
    events = []

    def callback(frame: pd.DataFrame, metadata: dict[str, Any]) -> None:
        events.append(metadata)
        frame["prediction"] = -99  # callbacks must not mutate committed output

    kwargs["on_fold_complete"] = callback
    fits.clear()
    interrupt = True
    with pytest.raises(RuntimeError, match="interrupted fold"):
        cv.build_oof_predictions(**kwargs)
    first = tmp_path / "checkpoints/fold_0000.parquet"
    checksum = hashlib.sha256(first.read_bytes()).hexdigest()
    assert len(list(first.parent.glob("fold_*.parquet"))) == 1
    fits.clear()
    events.clear()
    interrupt = False
    actual, actual_meta = cv.build_oof_predictions(**kwargs)
    assert fits == [8, 12]
    assert events[0]["resumed"] is True
    assert hashlib.sha256(first.read_bytes()).hexdigest() == checksum
    pd.testing.assert_frame_equal(actual, expected)
    assert actual_meta == expected_meta

    fits.clear()
    reused, reused_meta = cv.build_oof_predictions(**kwargs)
    assert fits == []
    pd.testing.assert_frame_equal(reused, expected)
    assert reused_meta == expected_meta

    # Reuse still fails closed when a committed parquet is changed.
    first.write_bytes(first.read_bytes() + b"corruption")
    with pytest.raises(TrainingError, match="checkpoint_corrupt"):
        cv.build_oof_predictions(**kwargs)


def test_checkpointed_cv_rejects_changed_identity(tmp_path: Path) -> None:
    directory = tmp_path / "checkpoints"
    FoldCheckpoints(directory, {"settings": "original"}, {})
    with pytest.raises(TrainingError, match="checkpoint_identity_mismatch"):
        FoldCheckpoints(directory, {"settings": "changed"}, {})
