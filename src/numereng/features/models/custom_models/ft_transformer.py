"""Numerical Numerai adapter around the authors' pinned FT-Transformer.

USAGE: model.type="FTTransformer", model.params={"device":"cuda", "seed":17}.
Labels are supplied by Numereng; only feature_* columns enter the official model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from numereng.features.training.errors import TrainingModelError

# --------------------------------------------------------------------------- #
# Configuration and optional backend
# --------------------------------------------------------------------------- #

_DEFAULT_PARAMS = {
    "device": "cpu",
    "seed": 17,
    "epochs": 1,
    "microbatch_size": 32,
    "accumulation_eras": 4,
    "learning_rate": 0.0005,
    "weight_decay": 0.0001,
    "n_blocks": 2,
    "d_block": 64,
    "attention_n_heads": 4,
    "attention_dropout": 0.1,
    "ffn_d_hidden_multiplier": 4 / 3,
    "ffn_dropout": 0.1,
    "residual_dropout": 0.0,
}


def _validated_params(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - _DEFAULT_PARAMS.keys()
    if unknown:
        raise TrainingModelError(f"training_model_ft_transformer_unknown_params:{sorted(unknown)}")
    result = {**_DEFAULT_PARAMS, **params}
    for key in ("seed", "epochs", "microbatch_size", "accumulation_eras", "n_blocks", "d_block", "attention_n_heads"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "seed" else 1):
            raise TrainingModelError(f"training_model_ft_transformer_invalid:{key}")
    if result["microbatch_size"] > 32:
        raise TrainingModelError("training_model_ft_transformer_microbatch_limit:32")
    for key in (
        "learning_rate",
        "weight_decay",
        "attention_dropout",
        "ffn_d_hidden_multiplier",
        "ffn_dropout",
        "residual_dropout",
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TrainingModelError(f"training_model_ft_transformer_invalid:{key}")
        if value < 0 or (key in ("learning_rate", "ffn_d_hidden_multiplier") and value == 0):
            raise TrainingModelError(f"training_model_ft_transformer_invalid:{key}")
        if key.endswith("dropout") and value >= 1:
            raise TrainingModelError(f"training_model_ft_transformer_invalid:{key}")
    if result["d_block"] % result["attention_n_heads"]:
        raise TrainingModelError("training_model_ft_transformer_invalid:attention_n_heads")
    if int(result["d_block"] * result["ffn_d_hidden_multiplier"]) < 1:
        raise TrainingModelError("training_model_ft_transformer_invalid:ffn_d_hidden_multiplier")
    if result["device"] not in ("cpu", "cuda"):
        raise TrainingModelError("training_model_ft_transformer_invalid:device")
    return result


def _backend():
    try:
        import torch
        from rtdl_revisiting_models import FTTransformer
    except ImportError as exc:
        raise TrainingModelError("training_model_backend_missing_rtdl_revisiting_models") from exc
    return torch, FTTransformer


# --------------------------------------------------------------------------- #
# Adapter
# --------------------------------------------------------------------------- #


class FTTransformerModel:
    accepts_era = True
    read_only_inputs = True

    def __init__(self, feature_cols: list[str] | None = None, **params: Any):
        self.params = _validated_params(params)
        if feature_cols is not None and (
            not feature_cols
            or len(set(feature_cols)) != len(feature_cols)
            or any(not isinstance(c, str) or not c.startswith("feature_") for c in feature_cols)
        ):
            raise TrainingModelError("training_model_ft_transformer_invalid:feature_cols")
        self.feature_cols = list(feature_cols) if feature_cols is not None else None
        self.model_ = None
        self.training_history_: list[dict[str, Any]] = []

    def _filter_features(self, X: pd.DataFrame, *, fitting: bool = False) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise TrainingModelError("training_model_ft_transformer_invalid:frame")
        if self.feature_cols is None and fitting:
            self.feature_cols = [c for c in X.columns if isinstance(c, str) and c.startswith("feature_")]
        if not self.feature_cols or any(c not in X.columns for c in self.feature_cols):
            raise TrainingModelError("training_model_ft_transformer_missing_features")
        frame = X.loc[:, self.feature_cols]
        try:
            # Check host rows in bounded chunks too; never cast an entire fold to float32.
            for start in range(0, len(frame), self.params["microbatch_size"]):
                values = frame.iloc[start : start + self.params["microbatch_size"]].to_numpy(dtype=np.float32)
                if not np.isfinite(values).all():
                    raise TrainingModelError("training_model_ft_transformer_nonfinite_features")
        except (TypeError, ValueError) as exc:
            raise TrainingModelError("training_model_ft_transformer_nonnumeric_features") from exc
        return frame

    def _new_model(self):
        _, official = _backend()
        return official(
            n_cont_features=len(self.feature_cols),
            cat_cardinalities=[],
            d_out=1,
            **{
                k: self.params[k]
                for k in (
                    "n_blocks",
                    "d_block",
                    "attention_n_heads",
                    "attention_dropout",
                    "ffn_d_hidden_multiplier",
                    "ffn_dropout",
                    "residual_dropout",
                )
            },
        )

    def _tensor(self, frame, rows, torch, device):
        values = frame.iloc[rows].to_numpy(dtype=np.float32, copy=True)
        return torch.from_numpy((values - 2.0) / 2.0).to(device)

    def fit(self, X: pd.DataFrame, y, *, era=None, **kwargs):
        torch, _ = _backend()
        device = self.params["device"]
        if device == "cuda" and not torch.cuda.is_available():
            raise TrainingModelError("training_model_ft_transformer_cuda_unavailable")
        frame = self._filter_features(X, fitting=True)
        for value, name in ((y, "labels"), (era, "era")):
            if value is None or len(value) != len(frame):
                raise TrainingModelError(f"training_model_ft_transformer_unaligned:{name}")
            if isinstance(value, pd.Series) and not value.index.equals(X.index):
                raise TrainingModelError(f"training_model_ft_transformer_unaligned:{name}")
        labels = np.asarray(y, dtype=np.float32)
        eras = np.asarray(era)
        if labels.ndim != 1 or eras.ndim != 1 or not len(frame):
            raise TrainingModelError("training_model_ft_transformer_invalid:training_shape")
        if not np.isfinite(labels).all() or pd.isna(eras).any():
            raise TrainingModelError("training_model_ft_transformer_nonfinite_labels_or_era")
        torch.manual_seed(self.params["seed"])
        rng = np.random.default_rng(self.params["seed"])
        self.model_ = self._new_model().to(device)
        optimizer = torch.optim.AdamW(
            self.model_.make_parameter_groups(),
            lr=self.params["learning_rate"],
            weight_decay=self.params["weight_decay"],
        )
        groups = [np.flatnonzero(eras == value) for value in pd.unique(eras)]
        self.training_history_ = []
        steps = 0
        for epoch in range(self.params["epochs"]):
            self.model_.train()
            order = rng.permutation(len(groups))
            total_loss = 0.0
            for offset in range(0, len(order), self.params["accumulation_eras"]):
                selected = order[offset : offset + self.params["accumulation_eras"]]
                optimizer.zero_grad(set_to_none=True)
                for group_index in selected:
                    rows = rng.permutation(groups[group_index])
                    for start in range(0, len(rows), self.params["microbatch_size"]):
                        batch = rows[start : start + self.params["microbatch_size"]]
                        pred = self.model_(self._tensor(frame, batch, torch, device), None).squeeze(-1)
                        target = torch.from_numpy(labels[batch].copy()).to(device)
                        loss = (pred - target).square().sum() / (len(rows) * len(selected))
                        if not torch.isfinite(loss):
                            raise TrainingModelError("training_model_ft_transformer_nonfinite_loss")
                        loss.backward()
                        total_loss += float(loss.detach().cpu()) * len(selected)
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model_.parameters()):
                    raise TrainingModelError("training_model_ft_transformer_nonfinite_gradient")
                optimizer.step()
                steps += 1
            self.training_history_.append(
                {
                    "epoch": epoch + 1,
                    "equal_era_mse": total_loss / len(groups),
                    "optimizer_steps": steps,
                    "device": device,
                }
            )
        self.model_.eval()
        return self

    def predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        if self.model_ is None:
            raise TrainingModelError("training_model_ft_transformer_not_fitted")
        torch, _ = _backend()
        frame = self._filter_features(X)
        device = next(self.model_.parameters()).device
        predictions = []
        self.model_.eval()
        with torch.no_grad():
            for start in range(0, len(frame), self.params["microbatch_size"]):
                batch = slice(start, start + self.params["microbatch_size"])
                predictions.append(
                    self.model_(self._tensor(frame, batch, torch, device), None).squeeze(-1).cpu().numpy()
                )
        result = np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float32)
        if not np.isfinite(result).all():
            raise TrainingModelError("training_model_ft_transformer_nonfinite_predictions")
        return result

    def __getstate__(self):
        state = self.__dict__.copy()
        model = state.pop("model_")
        state["_cpu_state_dict"] = (
            None if model is None else {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        )
        return state

    def __setstate__(self, state):
        weights = state.pop("_cpu_state_dict")
        self.__dict__.update(state)
        self.model_ = None
        if weights is not None:
            self.model_ = self._new_model()
            self.model_.load_state_dict(weights)
            self.model_.eval()


# --------------------------------------------------------------------------- #
# Plugin entry point
# --------------------------------------------------------------------------- #

MODEL_REGISTRY = {"FTTransformer": FTTransformerModel}
