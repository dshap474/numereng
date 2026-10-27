"""Official adapter contract and independently computed training-loss checks.

USAGE: uv run pytest tests/unit/numereng/features/models/test_ft_transformer.py -q
"""

from __future__ import annotations

import builtins
import pickle
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
import pytest

from numereng.features.models.custom_models import ft_transformer as adapter
from numereng.features.training.errors import TrainingModelError
from numereng.features.training.model_artifacts import ModelArtifactManifest, load_model_artifact, save_model_artifact
from numereng.features.training.model_factory import build_model, prefers_lazy_fold_loading

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

torch = pytest.importorskip("torch")
pytest.importorskip("rtdl_revisiting_models")


@pytest.fixture(autouse=True)
def small_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def frame():
    return pd.DataFrame(
        {
            "feature_a": np.arange(11) % 5,
            "feature_b": np.arange(11) % 3,
            "target": np.ones(11),
            "benchmark": np.arange(11),
            "era": ["a"] * 2 + ["b"] * 4 + ["c"] * 5,
        }
    )


def model(**params):
    defaults = dict(
        n_blocks=1,
        d_block=8,
        attention_n_heads=2,
        attention_dropout=0.0,
        ffn_dropout=0.0,
        residual_dropout=0.0,
        seed=17,
        learning_rate=0.01,
        accumulation_eras=2,
    )
    return adapter.FTTransformerModel(**(defaults | params))


def fitted(**params):
    X = frame()
    return model(**params).fit(X, np.full(len(X), 0.2), era=X.era)


# --------------------------------------------------------------------------- #
# Architecture, training and batching
# --------------------------------------------------------------------------- #


def test_official_output_optimizer_groups_and_updates():
    from rtdl_revisiting_models import FTTransformer

    X = frame()
    m = fitted(epochs=8)
    assert isinstance(m.model_, FTTransformer)
    official = m._new_model()
    official.load_state_dict(m.model_.state_dict())
    official.eval()
    expected = official(torch.tensor((X[["feature_a", "feature_b"]].to_numpy(np.float32) - 2) / 2), None)
    np.testing.assert_allclose(m.predict(X), expected.detach().numpy().ravel(), atol=1e-7)
    groups = m.model_.make_parameter_groups()
    assert len(groups) == 2 and any(g.get("weight_decay") == 0 for g in groups)
    torch.manual_seed(17)
    initial = m._new_model()
    assert any(not torch.equal(v, initial.state_dict()[k]) for k, v in m.model_.state_dict().items())
    assert m.training_history_[-1]["equal_era_mse"] < m.training_history_[0]["equal_era_mse"]


def test_equal_era_gradient_partition_and_tail(monkeypatch):
    # Capture the actual gradient before each AdamW step, independently recreate each
    # full equal-era objective with the recorded shuffled group order at fixed weights.
    captured = []
    original = torch.optim.AdamW.step
    original_new = adapter.FTTransformerModel._new_model
    active = []

    def track(wrapper):
        network = original_new(wrapper)
        active[:] = [network]
        return network

    monkeypatch.setattr(adapter.FTTransformerModel, "_new_model", track)

    def capture(optimizer, *args, **kwargs):
        captured.append([p.grad.clone() for p in active[0].parameters()])
        return original(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", capture)
    small = fitted(microbatch_size=1)
    small_gradients = captured.copy()
    captured.clear()
    large = fitted(microbatch_size=32)
    assert len(captured) == 2  # three unequal eras, accumulation two => one tail update
    for left, right in zip(small_gradients, captured, strict=True):
        for a, b in zip(left, right, strict=True):
            torch.testing.assert_close(a, b, atol=3e-6, rtol=3e-5)
    np.testing.assert_allclose(small.predict(frame()), large.predict(frame()), atol=2e-6)
    # Independent reference optimizer, complete era losses, actual tail denominator.
    X = frame()
    reference = model()
    reference._filter_features(X, fitting=True)
    torch.manual_seed(17)
    reference.model_ = reference._new_model()
    optimizer = torch.optim.AdamW(reference.model_.make_parameter_groups(), lr=0.01, weight_decay=0.0001)
    rng = np.random.default_rng(17)
    order = rng.permutation(3)
    for start in range(0, 3, 2):
        selected = order[start : start + 2]
        optimizer.zero_grad()
        losses = []
        for idx in selected:
            rows = np.flatnonzero(X.era.to_numpy() == ["a", "b", "c"][idx])
            pred = reference.model_(reference._tensor(X[["feature_a", "feature_b"]], rows, torch, "cpu"), None)
            losses.append((pred - 0.2).square().mean())
        torch.stack(losses).mean().backward()
        optimizer.step()
    np.testing.assert_allclose(reference.predict(X), large.predict(X), atol=2e-6)


def test_training_forward_rows_are_bounded(monkeypatch):
    sizes = []
    original = adapter.FTTransformerModel._new_model

    def observe(wrapper):
        official = original(wrapper)
        official.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
        return official

    monkeypatch.setattr(adapter.FTTransformerModel, "_new_model", observe)
    X = frame()
    snapshot = X.copy(deep=True)
    model(microbatch_size=2).fit(X, np.full(len(X), 0.2), era=X.era)
    assert sizes and max(sizes) <= 2
    pd.testing.assert_frame_equal(X, snapshot)


def test_bounded_rows_reorder_no_leakage_and_read_only():
    X = frame()
    snapshot = X.copy(deep=True)
    m = fitted(microbatch_size=3)
    sizes = []
    hook = m.model_.register_forward_pre_hook(lambda module, args: sizes.append(len(args[0])))
    pred = m.predict(X)
    changed = X.iloc[::-1].copy()
    changed["target"] = -100
    changed["benchmark"] = 999
    changed = changed[["benchmark", "feature_b", "era", "target", "feature_a"]]
    np.testing.assert_allclose(m.predict(changed), pred[::-1], atol=1e-7)
    assert max(sizes) <= 3
    hook.remove()
    pd.testing.assert_frame_equal(X, snapshot)
    assert m.predict(X.iloc[:0]).shape == (0,)
    np.testing.assert_array_equal(fitted(microbatch_size=3).predict(X), pred)


# --------------------------------------------------------------------------- #
# Configuration, errors and serialization
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "params",
    [
        {"unknown": 1},
        {"device": "auto"},
        {"microbatch_size": 33},
        {"d_block": 7},
        {"epochs": True},
        {"attention_dropout": 1},
        {"learning_rate": float("nan")},
        {"seed": -1},
    ],
)
def test_config_rejection(params):
    with pytest.raises(TrainingModelError):
        model(**params)


def test_feature_and_alignment_errors():
    X = frame()
    with pytest.raises(TrainingModelError, match="feature_cols"):
        adapter.FTTransformerModel(feature_cols=["feature_a", "benchmark"])
    with pytest.raises(TrainingModelError, match="missing_features"):
        fitted().predict(X.drop(columns="feature_a"))
    bad = X.astype({"feature_a": float}).copy()
    bad.loc[0, "feature_a"] = np.inf
    with pytest.raises(TrainingModelError, match="nonfinite_features"):
        model().fit(bad, np.ones(11), era=X.era)
    with pytest.raises(TrainingModelError, match="unaligned:era"):
        model().fit(X, np.ones(11), era=X.era.iloc[::-1])
    with pytest.raises(TrainingModelError, match="unaligned:labels"):
        model().fit(X, pd.Series(np.ones(11), index=X.index[::-1]), era=X.era)
    with pytest.raises(TrainingModelError, match="nonfinite_labels"):
        model().fit(X, np.full(11, np.nan), era=X.era)
    with pytest.raises(TrainingModelError, match="cuda_unavailable"):
        monkey_cuda_model(X)


def monkey_cuda_model(X):
    from unittest.mock import patch

    with patch.object(torch.cuda, "is_available", return_value=False):
        return model(device="cuda").fit(X, np.ones(11), era=X.era)


def test_optional_backend_missing(monkeypatch):
    real_import = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "rtdl_revisiting_models":
            raise ImportError("absent")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(TrainingModelError, match="backend_missing"):
        adapter._backend()


def test_factory_artifact_and_pickle_parity(tmp_path: Path):
    assert prefers_lazy_fold_loading("FTTransformer")
    X = frame()
    m = build_model("FTTransformer", model().params, feature_cols=["feature_b", "feature_a"])
    m.fit(X, np.ones(11), era=X.era)
    expected = m.predict(X)
    for serializer in (pickle, cloudpickle):
        restored = serializer.loads(serializer.dumps(m))
        assert next(restored.model_.parameters()).device.type == "cpu"
        np.testing.assert_array_equal(restored.predict(X), expected)
    manifest = ModelArtifactManifest(
        run_id="test",
        model_type="FTTransformer",
        data_version="v5.3",
        dataset_variant="test",
        feature_set="small",
        target_col="target",
        era_col="era",
        id_col="id",
        feature_cols=("feature_b", "feature_a"),
        model_upload_compatible=False,
        uses_custom_module=True,
    )
    save_model_artifact(run_dir=tmp_path, model=m, manifest=manifest)
    restored = load_model_artifact(run_dir=tmp_path)
    np.testing.assert_array_equal(restored.model.predict(X), expected)
