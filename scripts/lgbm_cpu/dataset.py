"""Disk-backed LightGBM sampling and a native-wrapper parity check.

USAGE: configure(config_path, work_dir); parity(); dataset(sequence(...), build=True).
The private sampling override is pinned to LightGBM 4.6.0; no training math changes.
"""

import gc
import hashlib
import json
import os
import time
from pathlib import Path

from guard import now

# --------------------------------------------------------------------------- #
# Worker-local configuration
# --------------------------------------------------------------------------- #
OUT = None
CONFIG = None
BATCH = 8192


def configure(config_path, work_dir):
    global OUT, CONFIG
    OUT, CONFIG = Path(work_dir), Path(config_path)
    OUT.mkdir(parents=True, exist_ok=True)


def config():
    return json.loads(CONFIG.read_text())


def save(name, payload):
    path = OUT / name
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    for attempt in range(20):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def params(*, build=False):
    import lightgbm as lgb

    result = lgb.LGBMRegressor(**config()["model"]["params"], verbosity=-1)._process_params("fit")
    result["force_col_wise"] = True
    result["device_type"] = "cpu"
    if build:
        result["num_threads"] = 4
    return result


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


# --------------------------------------------------------------------------- #
# Bounded sampling and prediction-parity fixture
# --------------------------------------------------------------------------- #
def sequence(path, rows, columns, dtype="int8", order=None):
    import lightgbm as lgb
    import numpy as np

    class DiskSequence(lgb.Sequence):
        batch_size = BATCH

        def __init__(self):
            self.file = Path(path).open("rb")
            self.dtype = np.dtype(dtype)

        def __len__(self):
            return rows

        def __getitem__(self, key):
            single = isinstance(key, (int, np.integer))
            start, stop = (int(key), int(key) + 1) if single else (key.start or 0, key.stop)
            assert 0 <= start < stop <= rows
            size = (stop - start) * columns * self.dtype.itemsize
            self.file.seek(start * columns * self.dtype.itemsize)
            raw = self.file.read(size)
            if len(raw) != size:
                raise RuntimeError("short feature read")
            block = np.frombuffer(raw, dtype=self.dtype).reshape(stop - start, columns)
            # Sequence sampling requires doubles; regular pushes accept float32.
            if order is not None:
                block = block[:, order]
            return block[0].astype(np.float64) if single else block.astype(np.float32)

        def close(self):
            self.file.close()

    return DiskSequence()


def dataset(data, label=None, feature_name="auto", *, build=False):
    import lightgbm as lgb

    assert lgb.__version__ == "4.6.0", "Sampling adapter reviewed for LightGBM 4.6.0 only"

    class RecipeDataset(lgb.Dataset):
        def _Dataset__sample(self, seqs, total_nrow):
            import numpy as np
            from lightgbm.basic import ZERO_THRESHOLD

            indices = self._create_sample_indices(total_nrow)
            sampled = None
            # Same native indices and row order, without retaining 200k separate
            # float64 rows plus another full stacked float64 matrix. Inputs to
            # this experiment are int8 or float32, so float32 is lossless here.
            for i, row in enumerate(self._yield_row_from_seqlist(seqs, indices)):
                if sampled is None:
                    sampled = np.memmap(OUT / "sample.raw", mode="w+", shape=(len(indices), len(row)), dtype=np.float32)
                sampled[i] = row
            assert sampled is not None
            row_range = np.arange(len(indices), dtype=np.int32)
            values, positions = [], []
            value_store = np.memmap(
                OUT / "sample-values.raw", mode="w+", shape=(sampled.shape[1], len(indices)), dtype=np.float64
            )
            index_store = np.memmap(
                OUT / "sample-indices.raw", mode="w+", shape=(sampled.shape[1], len(indices)), dtype=np.int32
            )
            for column, col in enumerate(sampled.T):
                mask = (np.abs(col) > ZERO_THRESHOLD) | np.isnan(col)
                count = int(mask.sum())
                value_store[column, :count] = col[mask]
                index_store[column, :count] = row_range[mask]
                values.append(value_store[column, :count])
                positions.append(index_store[column, :count])
                if column % 64 == 0:
                    value_store.flush()
                    index_store.flush()
            value_store.flush()
            index_store.flush()
            return values, positions

        def get_params(self):
            # Sequence calls get_params during sampling and native construction.
            # The stock filter omits seed, min_child_samples, and thread count.
            return dict(self.params or {})

    return RecipeDataset(data, label=label, feature_name=feature_name, params=params(build=build), free_raw_data=True)


# --------------------------------------------------------------------------- #
# Correctness gate, larger than the default 200k binning sample
# --------------------------------------------------------------------------- #
def parity():
    import lightgbm as lgb
    import numpy as np
    import pandas as pd

    from numereng.features.models.lgbm import LGBMRegressor

    rng = np.random.default_rng(1209)
    X = rng.integers(0, 5, size=(240123, 24), dtype=np.int8).astype(np.float32)
    X[:, 0] = rng.normal(size=len(X))
    X[:, 1] = (rng.random(len(X)) < 0.002).astype(np.float32)
    X[:, 2] = 2
    y = 0.5 + 0.03 * X[:, 3] - 0.04 * X[:, 4] + 0.02 * X[:, 0] + rng.normal(0, 0.1, len(X))
    names = [f"feature_{i}" for i in range(X.shape[1])]
    recipe = dict(config()["model"]["params"], n_estimators=80, n_jobs=12)
    reference = LGBMRegressor(feature_cols=names, **recipe)
    reference.fit(pd.DataFrame(X, columns=names), pd.Series(y))
    raw = OUT / "parity.raw"
    X[:, ::-1].tofile(raw)
    seq = sequence(raw, len(X), X.shape[1], "float32", order=list(range(X.shape[1] - 1, -1, -1)))
    data = dataset(seq, y, names, build=True)
    data.construct()
    binary = OUT / "parity.bin"
    data.save_binary(str(binary))
    del data
    seq.close()
    gc.collect()
    model = lgb.train(params(), dataset(str(binary)), num_boost_round=80)
    test_X = rng.integers(0, 5, size=(10000, 24), dtype=np.int8).astype(np.float32)
    test_X[:, 0] = rng.normal(size=len(test_X))
    test_X[:, 1] = (rng.random(len(test_X)) < 0.002).astype(np.float32)
    test_X[:, 2] = 2
    compare_X = np.concatenate([X, test_X])
    expected = reference.predict(pd.DataFrame(compare_X, columns=names))
    actual = model.predict(compare_X, num_threads=12)
    max_error = float(np.max(np.abs(actual - expected)))
    trees_equal = reference.booster_.dump_model()["tree_info"] == model.dump_model()["tree_info"]
    result = {
        "rows": len(X),
        "columns": X.shape[1],
        "rounds": 80,
        "max_prediction_error": max_error,
        "compared_rows": len(compare_X),
        "unseen_fixture_rows": len(test_X),
        "permuted_disk_columns_restored": True,
        "tree_dumps_identical": trees_equal,
        "lightgbm_version": lgb.__version__,
        "passes": bool(np.allclose(actual, expected, rtol=0, atol=1e-12)),
        "params": params(),
        "at": now(),
    }
    save("parity.json", result)
    if not result["passes"]:
        raise RuntimeError("Parity gate failed; refusing full-size work")
