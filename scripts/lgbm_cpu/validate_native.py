"""Compare isolated native scratch storage against stock LightGBM on Windows.

USAGE: python scripts/lgbm_cpu/validate_native.py --native <build> --output <new-dir>
Exercises odd/even rows, dense/sparse/constant/missing features, threaded pushes,
binary reload and exact tree/prediction parity. Creates a native validation gate.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import guard
import native_runtime
import psutil

# --------------------------------------------------------------------------- #
# Independent stock and modified-library fixture processes
# --------------------------------------------------------------------------- #


def fixture(output, mode):
    import numpy as np

    if mode != "stock":
        native_runtime.activate(require_validation=False)
    if mode == "mapped":
        native_runtime.configure_scratch(output)
    else:
        os.environ.pop("NUMERENG_LGBM_SCRATCH_DIR", None)
    import lightgbm as lgb
    from lightgbm.libpath import _LIB

    assert lgb.__version__ == "4.6.0"
    results = []
    for rows, threads in [(6000, 1), (8193, 4), (240123, 4)]:
        rng = np.random.default_rng(20260927)
        x = rng.integers(0, 5, (rows, 40)).astype(np.float32)
        x[:, 0] = rng.normal(size=rows)
        x[:, 1] = (rng.random(rows) < 0.001).astype(np.float32)
        x[:, 2] = 2
        x[::17, 3] = np.nan
        x[:, 4] = 0
        # Mutually exclusive sparse columns exercise native feature grouping.
        which = rng.integers(0, 8, rows)
        for i in range(8):
            x[:, 5 + i] = (which == i).astype(np.float32)
        y = 0.5 + 0.1 * x[:, 0] + 0.03 * x[:, 13] + rng.normal(0, 0.05, rows)
        params = dict(
            objective="regression",
            verbosity=-1,
            device_type="cpu",
            force_col_wise=True,
            deterministic=True,
            seed=43,
            num_leaves=31,
            max_depth=6,
            min_data_in_leaf=25,
            feature_fraction=0.1,
            learning_rate=0.01,
            num_threads=threads,
        )
        names = [f"feature_{i}" for i in range(x.shape[1])]
        data = lgb.Dataset(x, label=y, feature_name=names, params=params)
        data.construct()
        bins = [data.feature_num_bin(i) for i in range(len(names))]
        binary = output / f"{rows}.bin"
        data.save_binary(str(binary))
        fit_params = dict(params, num_threads=12)
        model = lgb.train(fit_params, data, num_boost_round=80)
        reloaded = lgb.train(fit_params, lgb.Dataset(str(binary), params=params), num_boost_round=80)
        expected = model.predict(x, num_threads=12)
        actual = reloaded.predict(x, num_threads=12)
        np.testing.assert_array_equal(actual, expected)
        np.save(output / f"{rows}.npy", expected)
        trees = model.dump_model()["tree_info"]
        (output / f"{rows}-trees.json").write_text(json.dumps(trees, sort_keys=True))
        (output / f"{rows}-reloaded-trees.json").write_text(
            json.dumps(reloaded.dump_model()["tree_info"], sort_keys=True)
        )
        assert reloaded.dump_model()["tree_info"] == trees
        assert np.isfinite(actual).all()
        results.append(
            {
                "rows": rows,
                "build_threads": threads,
                "bins": bins,
                "features": data.feature_name,
                "trees": model.current_iteration(),
            }
        )
        if mode == "mapped":
            assert not list((output / "native-scratch").iterdir()), "Scratch handles were not released"
        del data, model, reloaded
    (output / "result.json").write_text(
        json.dumps(
            {
                "cases": results,
                "library": _LIB._name,
                "library_sha256": native_runtime.digest(_LIB._name),
                "mode": mode,
            },
            indent=2,
        )
    )


# --------------------------------------------------------------------------- #
# Bounded supervision and comparison gate
# --------------------------------------------------------------------------- #


def validate(native, output):
    import numpy as np

    assert os.name == "nt", "Run native parity on the Windows training host"
    output.mkdir(parents=True, exist_ok=False)
    guard.OUT = output
    job = guard.cap_memory()
    os.environ["NUMERENG_LGBM_NATIVE"] = str(native.resolve())
    os.environ["OMP_NUM_THREADS"] = "12"
    minimum = psutil.virtual_memory().available / 2**30
    assert minimum >= 8
    for mode in ["stock", "memory", "mapped"]:
        directory = output / mode
        directory.mkdir()
        with (directory / "worker.log").open("x") as log:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--worker", mode, "--output", str(directory)],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            started = time.monotonic()
            try:
                while child.poll() is None:
                    free = psutil.virtual_memory().available / 2**30
                    minimum = min(minimum, free)
                    if free < 4 or time.monotonic() - started > 600:
                        for process in reversed(
                            [psutil.Process(child.pid), *psutil.Process(child.pid).children(recursive=True)]
                        ):
                            process.kill()
                        raise RuntimeError("Native validation resource guard")
                    time.sleep(0.5)
            finally:
                child.wait()
            assert child.returncode == 0, f"{mode} failed; inspect {directory / 'worker.log'}"
    stock = json.loads((output / "stock/result.json").read_text())
    for mode in ["memory", "mapped"]:
        actual = json.loads((output / mode / "result.json").read_text())
        assert actual["cases"] == stock["cases"]
        for case in stock["cases"]:
            rows = case["rows"]
            np.testing.assert_array_equal(
                np.load(output / mode / f"{rows}.npy"), np.load(output / "stock" / f"{rows}.npy")
            )
            assert (output / mode / f"{rows}-trees.json").read_bytes() == (
                output / "stock" / f"{rows}-trees.json"
            ).read_bytes(), f"Tree difference: {mode}/{rows}"
    result = {
        "passed": True,
        "fixture_deterministic": True,
        "validator_sha256": native_runtime.digest(__file__),
        "manifest_sha256": native_runtime.digest(native / "manifest.json"),
        "stock_library_sha256": stock["library_sha256"],
        "cases": stock["cases"],
        "peak_job_commit_gib": guard.job_peak(job),
        "minimum_free_gib": minimum,
        "prediction_error": 0.0,
        "trees_identical": True,
        "at": guard.now(),
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2))
    (native / "validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=["stock", "memory", "mapped"])
    args = parser.parse_args()
    if args.worker:
        guard.OUT = args.output
        guard.cap_memory()
        fixture(args.output, args.worker)
    else:
        validate(args.native, args.output)
