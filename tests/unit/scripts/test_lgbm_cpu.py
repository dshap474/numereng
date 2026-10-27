"""Regression checks for the guarded Windows full-feature LightGBM workflow.

USAGE: uv run pytest tests/unit/scripts/test_lgbm_cpu.py
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

# --------------------------------------------------------------------------- #
# Isolated script imports and representative config
# --------------------------------------------------------------------------- #


@pytest.fixture
def runner(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    directory = root / "scripts/lgbm_cpu"
    for name in ("guard", "dataset", "full_history", "native_runtime", "train"):
        spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def config():
    return {
        "data": {
            "feature_set": "all",
            "dataset_variant": "non_downsampled",
            "dataset_scope": "train_plus_validation",
            "era_col": "era",
            "id_col": "id",
            "benchmark_source": {"source": "path"},
        },
        "model": {
            "type": "LGBMRegressor",
            "x_groups": ["features"],
            "params": {
                "n_jobs": 12,
                "n_estimators": 12,
                "device_type": "cpu",
                "force_col_wise": True,
                "min_child_samples": 25,
                "num_leaves": 7,
                "random_state": 42,
            },
        },
        "preprocessing": {"nan_missing_all_twos": False},
        "training": {
            "engine": {"profile": "purged_walk_forward"},
            "post_training_scoring": "none",
            "resources": {"parallel_folds": 1, "max_threads_per_worker": 12},
        },
    }


# --------------------------------------------------------------------------- #
# Population correctness, resource selection and native prediction parity
# --------------------------------------------------------------------------- #


def test_labeled_population_allows_empty_era_but_rejects_changed_rows(runner):
    runner.TARGET = "target"
    labeled = pd.DataFrame({"id": ["a", "b"], "era": ["1218", "1218"], "target": [0.25, 0.75]})
    frame = labeled.assign(prediction=[0.3, 0.7], cv_fold=6)
    spec = {"validation_rows": 2, "val_eras": ["1218", "1219"]}
    runner.validate_predictions(frame, labeled, spec, 6)
    for bad in (
        frame.iloc[::-1],
        frame.assign(id=["a", "c"]),
        frame.assign(prediction=[np.nan, 0.7]),
        frame.assign(cv_fold=5),
        frame.assign(era=["1220", "1218"]),
    ):
        with pytest.raises(AssertionError):
            runner.validate_predictions(bad, labeled, spec, 6)


def test_resource_contract_rejects_unsupported_paths(runner, config):
    runner.validate_config(config)
    for section, field, value in (
        ("params", "device_type", "cuda"),
        ("resources", "parallel_folds", 2),
        ("params", "force_row_wise", True),
        ("params", "n_jobs", 32),
    ):
        changed = copy.deepcopy(config)
        changed["model" if section == "params" else "training"][section][field] = value
        with pytest.raises(AssertionError):
            runner.validate_config(changed)


def test_four_thread_build_twelve_thread_fit_matches_native(runner, config, tmp_path):
    lgb = pytest.importorskip("lightgbm")
    if lgb.__version__ != "4.6.0":
        pytest.skip("Private Sequence adapter is pinned to 4.6.0")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    runner.bounded.configure(path, tmp_path)
    assert runner.bounded.params(build=True)["num_threads"] == 4
    assert runner.bounded.params()["num_threads"] == 12
    rng = np.random.default_rng(5)
    x = rng.integers(0, 5, size=(6000, 20), dtype=np.int8)
    y = x[:, 0] * 0.1 + rng.normal(0, 0.1, len(x))
    names = [f"feature_{i}" for i in range(x.shape[1])]
    raw = tmp_path / "train.raw"
    x.tofile(raw)
    seq = runner.bounded.sequence(raw, len(x), len(names))
    dataset = runner.bounded.dataset(seq, y, names, build=True)
    dataset.construct()
    dataset.save_binary(str(tmp_path / "train.bin"))
    seq.close()
    actual = lgb.train(runner.bounded.params(), runner.bounded.dataset(str(tmp_path / "train.bin")), num_boost_round=12)
    reference = lgb.LGBMRegressor(**config["model"]["params"], verbosity=-1)
    reference.fit(pd.DataFrame(x, columns=names), y)
    unseen = rng.integers(0, 5, size=(500, len(names)), dtype=np.int8)
    np.testing.assert_allclose(
        actual.predict(unseen), reference.predict(pd.DataFrame(unseen, columns=names)), rtol=0, atol=1e-12
    )


# --------------------------------------------------------------------------- #
# Stage separation and fail-closed execution without real worker processes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("profile", ["purged_walk_forward", "full_history_refit"])
def test_heavy_stages_finish_before_native_assembly(runner, monkeypatch, tmp_path, config, profile):
    root = tmp_path
    (root / ".numereng").mkdir()
    work = root / ".numereng/experiments/example/analysis/attempt"
    runner.ROOT = root
    runner.EXP = work.parents[1]
    runner.ARGS = SimpleNamespace(preflight=False)
    config["training"]["engine"]["profile"] = profile
    (root / "config.json").write_text(json.dumps(config))
    runner.configure(root / "config.json", work)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_NBLCK=1, locking=lambda *args: None))
    monkeypatch.setattr(runner.psutil, "Process", lambda: SimpleNamespace(parents=lambda: []))
    monkeypatch.setattr(runner.psutil, "process_iter", lambda *args: [])
    monkeypatch.setattr(runner.guard, "cap_memory", lambda: object())
    monkeypatch.setattr(runner.guard, "job_peak", lambda job: 1.0)
    calls = []

    def stage(name, directory, job):
        calls.append(name)
        if name == "preflight":
            (work / "folds.json").write_text(json.dumps([{"fold": 0}, {"fold": 1}]))
        if name == "predict":
            (directory / "complete.json").write_text("{}")

    monkeypatch.setattr(runner, "run_stage", stage)
    runner.supervise()
    rounds = 1 if profile == "full_history_refit" else 2
    assert calls == ["preflight", "parity", *(["prepare", "build", "train", "predict"] * rounds), "assemble"]
    assert json.loads((work / "status.json").read_text())["status"] == "completed"


def test_changed_frozen_source_blocks_worker(runner, tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}")
    source = tmp_path / "source"
    source.write_text("old")
    runner.ARGS = SimpleNamespace(config=config)
    runner.configure(config, tmp_path)
    stat = source.stat()
    (tmp_path / "inputs.json").write_text(
        json.dumps(
            {
                "config_sha256": runner.bounded.digest(config),
                "files": {str(source): {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}},
                "code": {},
            }
        )
    )
    source.write_text("changed")
    with pytest.raises(AssertionError, match="Input changed"):
        runner.check_frozen()


def test_low_system_ram_terminates_stage_and_records_reason(runner, monkeypatch, tmp_path):
    work = tmp_path / "attempt"
    runner.configure(tmp_path / "recipe.json", work)
    runner.EXP = tmp_path
    runner.DISCOVERY = None
    runner.ARGS = SimpleNamespace(config=tmp_path / "recipe.json", preflight=False)
    child = SimpleNamespace(pid=123, returncode=None)
    child.poll = lambda: child.returncode
    child.wait = lambda: child.returncode
    proc = SimpleNamespace(children=lambda **kw: [], memory_info=lambda: SimpleNamespace(rss=1, private=1))
    availability = iter([9, 9, 3])
    monkeypatch.setattr(
        runner.psutil, "virtual_memory", lambda: SimpleNamespace(available=next(availability) * runner.GIB)
    )
    monkeypatch.setattr(runner.psutil, "Process", lambda *args: proc)
    monkeypatch.setattr(runner.psutil, "process_iter", lambda *args: [])
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kw: child)
    monkeypatch.setattr(runner.guard, "job_peak", lambda job: 1.0)
    killed = []

    def terminate(process):
        killed.append(process)
        child.returncode = -9

    monkeypatch.setattr(runner, "terminate_tree", terminate)
    with pytest.raises(RuntimeError):
        runner.run_stage("train", work, object())
    assert killed == [proc]
    receipt = json.loads((work / "train-status.json").read_text())
    assert receipt["reason"] == "free_ram_limit" and receipt["exit_code"] == -9


def test_full_history_saved_adapter_matches_booster_and_pickle(runner, tmp_path, config):
    lgb = pytest.importorskip("lightgbm")
    if lgb.__version__ != "4.6.0":
        pytest.skip("Private adapter is pinned to 4.6.0")
    config["training"]["engine"]["profile"] = "full_history_refit"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    runner.configure(path, tmp_path)
    runner.TARGET = "target"
    rng = np.random.default_rng(7)
    x = rng.integers(0, 5, (9001, 20), dtype=np.int8)
    y = x[:, 0] * 0.1 + rng.normal(0, 0.1, len(x))
    names = [f"feature_{i}" for i in range(x.shape[1])]
    model = lgb.train(
        runner.bounded.params(),
        lgb.Dataset(x.astype(np.float32), label=y, feature_name=names),
        num_boost_round=config["model"]["params"]["n_estimators"],
    )
    model.save_model(str(tmp_path / "model.txt"))
    runner.save("prepared.json", {"features": names})
    x.tofile(tmp_path / "train.raw")
    meta = pd.DataFrame({"id": [f"n{i}" for i in range(len(x))], "era": "0001", "target": y})
    for name in ("train-metadata.parquet", "expected-metadata.parquet"):
        meta.to_parquet(tmp_path / name, index=False)
    runner.predict()
    predictions = pd.read_parquet(tmp_path / "predictions.parquet")
    pd.testing.assert_frame_equal(predictions[["id", "era", "target"]], meta)
    np.testing.assert_array_equal(predictions.prediction, model.predict(x.astype(np.float32)))
    assert runner.load_json(tmp_path / "prediction-complete.json")["adapter_pickle_parity_max_error"] == 0


def test_native_runtime_rejects_unvalidated_and_modified_builds(runner, tmp_path, monkeypatch):
    native = runner.native_runtime
    monkeypatch.setenv("NUMERENG_LGBM_NATIVE", str(tmp_path))
    dll = tmp_path / "python/lightgbm/lib/lib_lightgbm.dll"
    dll.parent.mkdir(parents=True)
    dll.write_bytes(b"fixture-only")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": "4.6.0", "dll_sha256": native.digest(dll), "python_files": {}}))
    with pytest.raises(FileNotFoundError):
        native.activate()
    (tmp_path / "validation.json").write_text(json.dumps({"passed": True, "manifest_sha256": "wrong"}))
    with pytest.raises(RuntimeError, match="no matching parity"):
        native.activate()
    dll.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="library digest"):
        native.activate()
