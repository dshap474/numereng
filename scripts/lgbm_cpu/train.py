"""Train full-feature LightGBM CV or full-history fits with guarded CPU stages.

USAGE (Windows PC, repository root):
  .venv/Scripts/python.exe <this-file> --config <config.json> --preflight
  .venv/Scripts/python.exe <this-file> --config <config.json>
The parent stays small. Native result assembly starts only after every fit exits.
Use --score-era-start/--score-era-end to explicitly restrict research scoring.
"""

import argparse
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import dataset as bounded
import full_history
import guard
import native_runtime
import psutil

from numereng.config.workspace import resolve_runtime_root

NATIVE_RUNTIME = native_runtime.activate()

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4" if "--stage" in sys.argv and "build" in sys.argv else "12"

# --------------------------------------------------------------------------- #
# Paths, receipts and source identity
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]
EXP = None
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT / "src"))
GIB = 2**30
DISCOVERY = None
SOURCE = None
SOURCES = ()
TARGET = None
ARGS = None
WORK = None
ATTEMPT = None


def save(name, data):
    bounded.save(name, data)


def stage_dir(fold):
    return WORK / f"fold-{fold + 1:02d}"


def select_discovery(frame):
    return frame.copy() if DISCOVERY is None else frame.loc[frame.era.astype(str).isin(DISCOVERY)].copy()


def configure(config, work):
    global WORK
    WORK = Path(work).resolve()
    bounded.configure(config, WORK)
    guard.OUT = WORK
    native_runtime.configure_scratch(WORK)


def load_json(path):
    return json.loads(Path(path).read_text())


def validate_config(config):
    assert config["model"]["type"] == "LGBMRegressor"
    assert config["model"]["x_groups"] == ["features"]
    assert config["data"]["feature_set"] == "all"
    assert config["data"]["dataset_variant"] == "non_downsampled"
    assert config["data"]["dataset_scope"] == "train_plus_validation"
    assert config["data"]["era_col"] == "era" and config["data"]["id_col"] == "id"
    assert config["training"]["engine"]["profile"] in ("purged_walk_forward", "full_history_refit")
    assert config["training"]["resources"]["parallel_folds"] == 1
    assert config["training"]["resources"]["max_threads_per_worker"] == 12
    assert config["training"]["post_training_scoring"] == "none"
    assert not config["preprocessing"]["nan_missing_all_twos"]
    assert config["model"]["params"]["device_type"] == "cpu"
    assert config["model"]["params"]["force_col_wise"]
    assert not config["model"]["params"].get("force_row_wise", False)
    assert config["model"]["params"]["n_jobs"] == 12
    assert isinstance(config["model"]["params"]["n_estimators"], int)
    assert config["model"]["params"]["n_estimators"] > 0
    assert config["data"]["benchmark_source"]["source"] == "path"


def source_inventory():
    config = bounded.config()
    validate_config(config)
    features = load_json(SOURCE / "features.json")["feature_sets"]["all"]
    assert len(features) == len(set(features)) and features
    path = Path(config["data"]["benchmark_source"]["predictions_path"])
    benchmark = path if path.is_absolute() else resolve_runtime_root(ROOT) / "datasets" / path
    paths = [*SOURCES, SOURCE / "features.json", benchmark, SOURCE / "meta_model.parquet"]
    code = sorted((ROOT / "src/numereng").rglob("*.py")) + sorted(SCRIPT.parent.glob("*.py"))
    receipt = {
        "config_sha256": bounded.digest(ARGS.config),
        "files": {},
        "code": {},
        "benchmark": str(benchmark),
        "scoring_eras": sorted(DISCOVERY) if DISCOVERY else None,
        "native_runtime": NATIVE_RUNTIME,
    }
    for path in paths:
        stat = path.stat()
        receipt["files"][str(path)] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": bounded.digest(path),
        }
    for path in code:
        receipt["code"][str(path)] = bounded.digest(path)
    return receipt


def check_frozen():
    frozen = load_json(WORK / "inputs.json")
    assert frozen.get("native_runtime") == native_runtime.activate(), "Native runtime changed after preflight"
    assert bounded.digest(ARGS.config) == frozen["config_sha256"], "Config changed after preflight"
    for path, expected in frozen["files"].items():
        stat = Path(path).stat()
        assert (stat.st_size, stat.st_mtime_ns) == (expected["size"], expected["mtime_ns"]), f"Input changed: {path}"
    for path, expected in frozen["code"].items():
        assert bounded.digest(path) == expected, f"Code changed: {path}"


def trim_working_set(threshold):
    stop = threading.Event()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
    psapi.EmptyWorkingSet.restype = ctypes.c_int

    def trim():
        while not stop.wait(0.5):
            if psutil.Process().memory_info().rss > threshold * GIB:
                if not psapi.EmptyWorkingSet(kernel.GetCurrentProcess()):
                    return

    threading.Thread(target=trim, daemon=True).start()
    return stop


# --------------------------------------------------------------------------- #
# Narrow preflight, native fold inventory and scoring population
# --------------------------------------------------------------------------- #


def preflight():
    if bounded.config()["training"]["engine"]["profile"] == "full_history_refit":
        return full_history.preflight(sys.modules[__name__])
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    from numereng.features.training._bounded_parquet import read_training_parquet
    from numereng.features.training.cv import era_cv_splits
    from numereng.features.training.repo import _restore_id_column, list_lazy_source_eras

    assert lgb.__version__ == "4.6.0"
    if shutil.disk_usage(WORK).free < 100 * GIB:
        raise RuntimeError("Require 100 GiB free disk before the baseline")
    from numereng.features.training._pipeline import preview_training_run

    preview = preview_training_run(config_path=ARGS.config, experiment_id=EXP.name)
    if not ARGS.preflight and preview.run_dir.exists():
        assert not any(preview.run_dir.iterdir()), "Canonical run exists; use a new recipe or explicit recovery"
    assert load_json(EXP / "experiment.json").get("status") != "archived"
    receipt = source_inventory()
    receipt["run_id"] = preview.run_id
    eras = list_lazy_source_eras(SOURCES, era_col="era", include_validation_only=True)
    folds = era_cv_splits(eras, embargo=bounded.config()["data"]["embargo_eras"], chunk_size=156)
    assert folds, "No CV folds"
    frame = read_training_parquet(
        [(SOURCES[0], False), (SOURCES[1], True)],
        columns=["id", "era", TARGET],
        era_col="era",
        id_col="id",
        keep_validation_nulls=False,
    )
    frame = _restore_id_column(frame, "id")
    labeled = frame.loc[np.isfinite(frame[TARGET])]
    assert labeled.id.is_unique and labeled.id.notna().all()
    counts = labeled.groupby("era").size()
    inventory = []
    for i, (tr, va) in enumerate(folds):
        inventory.append(
            {
                "fold": i,
                "train_eras": tr,
                "val_eras": va,
                "train_rows": int(counts.reindex(tr).sum()),
                "validation_rows": int(counts.reindex(va).sum()),
            }
        )
    oof_eras = {era for _, val_eras in folds for era in val_eras}
    discovery = select_discovery(labeled.loc[labeled.era.isin(oof_eras)])
    if DISCOVERY is not None:
        assert set(discovery.era.astype(str)) == DISCOVERY
    benchmark = pd.read_parquet(receipt["benchmark"])
    benchmark = _restore_id_column(benchmark, "id")
    assert (
        benchmark.id.is_unique
        and np.isfinite(benchmark[bounded.config()["data"]["benchmark_source"]["pred_col"]]).all()
    )
    assert discovery.id.isin(benchmark.id).all(), "Discovery benchmark coverage incomplete"
    target_columns = set(pq.ParquetFile(SOURCES[1]).schema_arrow.names)
    assert TARGET in target_columns
    # Verify the separate meta-model asset exists before beginning an hours-long run.
    meta = SOURCE / "meta_model.parquet"
    assert meta.is_file(), "Missing v5.3 meta_model.parquet for MMC scoring"
    save("inputs.json", receipt)
    save("folds.json", inventory)
    save(
        "preflight.json",
        {
            "status": "passed",
            "folds": len(folds),
            "features": len(load_json(SOURCE / "features.json")["feature_sets"]["all"]),
            "discovery_rows": len(discovery),
            "discovery_eras": discovery.era.nunique(),
            "benchmark_coverage": 1.0,
            "lightgbm": lgb.__version__,
            "at": guard.now(),
        },
    )


# --------------------------------------------------------------------------- #
# Bounded preparation, native dataset construction, fit and prediction
# --------------------------------------------------------------------------- #


def prepare():
    if bounded.config()["training"]["engine"]["profile"] == "full_history_refit":
        return full_history.prepare(sys.modules[__name__])
    import numpy as np

    from numereng.features.training._bounded_parquet import read_training_parquet
    from numereng.features.training.repo import _restore_id_column

    spec = load_json(WORK / "spec.json")
    features = load_json(SOURCE / "features.json")["feature_sets"]["all"]
    receipt = {"features": features, "feature_count": len(features), "splits": {}}
    stop = trim_working_set(12)
    try:
        for name in ("train", "validation"):
            eras = spec["train_eras" if name == "train" else "val_eras"]
            frame = read_training_parquet(
                [(SOURCES[0], False), (SOURCES[1], True)],
                columns=["id", "era", TARGET, *features],
                era_col="era",
                eras=eras,
                id_col="id",
                feature_storage_dir=WORK / "scratch",
                keep_validation_nulls=False,
            )
            frame = _restore_id_column(frame, "id")
            selected = np.flatnonzero(np.isfinite(frame[TARGET].to_numpy()))
            assert len(selected) == spec[name + "_rows"]
            assert all(str(frame[f].dtype) == "int8" for f in features)
            meta = frame[["id", "era", TARGET]].iloc[selected]
            assert meta.id.is_unique and meta.id.notna().all()
            meta.to_parquet(WORK / f"{name}-metadata.parquet", index=False)
            values = [frame[f].to_numpy(copy=False) for f in features]
            with (WORK / f"{name}.raw").open("xb") as f:
                for start in range(0, len(selected), bounded.BATCH):
                    rows = selected[start : start + bounded.BATCH]
                    block = np.empty((len(rows), len(features)), dtype=np.int8)
                    for col, value in enumerate(values):
                        block[:, col] = value[rows]
                    f.write(block.tobytes())
            receipt["splits"][name] = {
                "rows": len(selected),
                "dropped": len(frame) - len(selected),
                "metadata_sha256": bounded.digest(WORK / f"{name}-metadata.parquet"),
            }
            assert (WORK / f"{name}.raw").stat().st_size == len(selected) * len(features)
            del frame, values, value, block, meta
            gc.collect()
        save("prepared.json", receipt)
    finally:
        stop.set()


def build():
    import pyarrow.parquet as pq

    receipt = load_json(WORK / "prepared.json")
    y = pq.read_table(WORK / "train-metadata.parquet", columns=[TARGET]).column(0).to_numpy()
    seq = bounded.sequence(WORK / "train.raw", len(y), receipt["feature_count"])
    stop = trim_working_set(14)
    try:
        data = bounded.dataset(seq, y, receipt["features"], build=True)
        data.construct()
        assert data.num_data() == len(y) and data.num_feature() == receipt["feature_count"]
        data.save_binary(str(WORK / "train.bin"))
        save(
            "built.json",
            {
                "rows": len(y),
                "features": receipt["feature_count"],
                "params": bounded.params(build=True),
                "binary_bytes": (WORK / "train.bin").stat().st_size,
                "at": guard.now(),
            },
        )
    finally:
        seq.close()
        stop.set()


def train():
    import lightgbm as lgb

    count = bounded.config()["model"]["params"]["n_estimators"]
    started = time.monotonic()

    def progress(env):
        n = env.iteration + 1
        if n == 1 or n % 25 == 0 or n == count:
            save(
                "progress.json",
                {
                    "stage": "train",
                    "trees": n,
                    "total": count,
                    "elapsed_seconds": time.monotonic() - started,
                    "at": guard.now(),
                },
            )

    model = lgb.train(
        bounded.params(), bounded.dataset(str(WORK / "train.bin")), num_boost_round=count, callbacks=[progress]
    )
    assert model.current_iteration() == count
    model.save_model(str(WORK / "model.txt"))
    save(
        "trained.json",
        {
            "trees": count,
            "model_sha256": bounded.digest(WORK / "model.txt"),
            "seconds": time.monotonic() - started,
            "at": guard.now(),
        },
    )


def predict():
    if bounded.config()["training"]["engine"]["profile"] == "full_history_refit":
        return full_history.predict(sys.modules[__name__])
    import lightgbm as lgb
    import numpy as np
    import pandas as pd

    receipt = load_json(WORK / "prepared.json")
    frame = pd.read_parquet(WORK / "validation-metadata.parquet")
    model = lgb.Booster(model_file=str(WORK / "model.txt"), params={"num_threads": 12})
    assert model.feature_name() == receipt["features"]
    seq = bounded.sequence(WORK / "validation.raw", len(frame), receipt["feature_count"])
    pred = np.empty(len(frame))
    for start in range(0, len(frame), bounded.BATCH):
        end = min(start + bounded.BATCH, len(frame))
        pred[start:end] = model.predict(seq[start:end], num_threads=12)
    seq.close()
    assert np.isfinite(pred).all()
    frame["prediction"] = pred
    frame["cv_fold"] = load_json(WORK / "spec.json")["fold"]
    frame.to_parquet(WORK / "predictions.parquet", index=False)
    save(
        "complete.json",
        {
            "rows": len(frame),
            "predictions_sha256": bounded.digest(WORK / "predictions.parquet"),
            "model_sha256": bounded.digest(WORK / "model.txt"),
            "at": guard.now(),
        },
    )


# --------------------------------------------------------------------------- #
# Fresh stage processes and native CV integration (only this process)
# --------------------------------------------------------------------------- #


def validate_predictions(frame, labeled, expected, fold):
    import numpy as np

    columns = ["id", "era", TARGET]
    assert len(frame) == expected["validation_rows"] == len(labeled)
    assert frame.id.is_unique and frame.id.notna().all()
    assert frame[columns].reset_index(drop=True).equals(labeled[columns].reset_index(drop=True))
    assert np.isfinite(frame.prediction).all() and np.isfinite(labeled[TARGET]).all()
    assert set(frame.era.astype(str)) <= set(expected["val_eras"])
    assert (frame.cv_fold == fold).all()


def bounded_fold(**kw):
    import pandas as pd

    idx = kw["fold_idx"]
    expected = load_json(WORK / "folds.json")[idx]
    assert list(kw["train_eras"]) == expected["train_eras"]
    assert list(kw["val_eras"]) == expected["val_eras"]
    assert kw["feature_cols"] == load_json(SOURCE / "features.json")["feature_sets"]["all"]
    directory = stage_dir(idx)
    complete = load_json(directory / "complete.json")
    prep = load_json(directory / "prepared.json")
    assert load_json(directory / "spec.json") == expected
    for name, key in [("predictions.parquet", "predictions_sha256"), ("model.txt", "model_sha256")]:
        assert bounded.digest(directory / name) == complete[key], "Saved fold changed"
    assert bounded.digest(directory / "validation-metadata.parquet") == prep["splits"]["validation"]["metadata_sha256"]
    frame = pd.read_parquet(directory / "predictions.parquet")
    labeled = pd.read_parquet(directory / "validation-metadata.parquet")
    validate_predictions(frame, labeled, expected, idx)
    metadata = {
        "fold": idx,
        "train_eras": len(expected["train_eras"]),
        "val_eras": len(expected["val_eras"]),
        "train_rows": expected["train_rows"],
        "val_rows": len(frame),
        "train_rows_unlabeled_dropped": prep["splits"]["train"]["dropped"],
        "val_rows_unlabeled_dropped": prep["splits"]["validation"]["dropped"],
        **kw["descriptor"],
    }
    return frame, metadata


def canonical_run():
    if bounded.config()["training"]["engine"]["profile"] == "full_history_refit":
        return full_history.assemble(sys.modules[__name__])
    from numereng.cli import main
    from numereng.features.holdout import EraFilter
    from numereng.features.scoring import run_service as scoring
    from numereng.features.training import _pipeline as pipeline
    from numereng.features.training import cv

    native_support = pipeline.prefers_lazy_fold_loading
    pipeline.prefers_lazy_fold_loading = lambda model_type, config: (
        model_type == "LGBMRegressor" or native_support(model_type, config)
    )
    cv._run_fold_prediction = bounded_fold
    native_append = pipeline.append_post_fold_artifacts

    def discovery_append(**kw):
        frame = select_discovery(kw["predictions"])
        if len(frame):
            native_append(**dict(kw, predictions=frame))

    pipeline.append_post_fold_artifacts = discovery_append
    # Use the supported scorer's filter seam and native persistence; do not alter
    # prediction artifacts or let generic last-200 scoring see the excluded suffix.
    native_filter = scoring._resolve_loop_visible_era_filter

    def discovery_filter(*, store_root, run_manifest):
        if DISCOVERY is not None and run_manifest.get("experiment_id") == EXP.name:
            return EraFilter(mode="restrict", eras=DISCOVERY)
        return native_filter(store_root=store_root, run_manifest=run_manifest)

    scoring._resolve_loop_visible_era_filter = discovery_filter
    code = main(
        ["experiment", "train", "--id", EXP.name, "--config", str(ARGS.config), "--post-training-scoring", "none"]
    )
    if code:
        raise RuntimeError(f"Canonical training failed with exit {code}")
    manifest = load_json(EXP / "experiment.json")
    matching = []
    for rid in manifest["runs"]:
        run = load_json(resolve_runtime_root(ROOT) / "runs" / rid / "run.json")
        if Path(run["config"]["path"]).name == ARGS.config.name:
            matching.append(rid)
    assert len(matching) == 1, "Ambiguous completed run identity"
    save("training-complete.json", {"run_id": matching[0], "at": guard.now()})
    scoring.score_run(run_id=matching[0], store_root=resolve_runtime_root(ROOT), stage="post_training_core")
    save(
        "result.json",
        {
            "status": "completed",
            "run_id": matching[0],
            "folds": len(load_json(WORK / "folds.json")),
            "scoring_eras": sorted(DISCOVERY) if DISCOVERY else None,
            "at": guard.now(),
        },
    )


# --------------------------------------------------------------------------- #
# Supervisor: aggregate RSS/free-RAM guard, STOP and exclusive ownership
# --------------------------------------------------------------------------- #


def terminate_tree(proc):
    try:
        group = [proc, *proc.children(recursive=True)]
    except psutil.NoSuchProcess:
        return
    for member in reversed(group):
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass


def run_stage(name, work, job):
    if (WORK / "STOP").exists() or (EXP / "STOP").exists():
        raise RuntimeError("STOP requested")
    assert psutil.virtual_memory().available >= 8 * GIB
    if name in ("prepare", "build"):
        assert shutil.disk_usage(WORK).free >= 64 * GIB
    save("active-stage.json", {"stage": name, "work": str(work), "at": guard.now()})
    command = [
        sys.executable,
        "-u",
        str(SCRIPT),
        "--config",
        str(ARGS.config),
        "--work",
        str(work),
        "--attempt",
        str(WORK),
        "--stage",
        name,
    ]
    if ARGS.preflight:
        command += ["--preflight"]
    if DISCOVERY:
        command += ["--score-era-start", str(int(min(DISCOVERY))), "--score-era-end", str(int(max(DISCOVERY)))]
    with (work / f"{name}.log").open("x") as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        proc = psutil.Process(child.pid)
        started = time.monotonic()
        peak, minimum, reason = 0.0, psutil.virtual_memory().available / GIB, None
        try:
            while child.poll() is None:
                try:
                    group = [psutil.Process(), proc, *proc.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                infos = []
                for member in group:
                    try:
                        infos.append(member.memory_info())
                    except psutil.NoSuchProcess:
                        pass
                rss = sum(x.rss for x in infos) / GIB
                private = sum(x.private for x in infos) / GIB
                free = psutil.virtual_memory().available / GIB
                peak, minimum = max(peak, rss), min(minimum, free)
                if free < 6 and not (work / "low-memory-processes.json").exists():
                    consumers = []
                    for member in psutil.process_iter(["pid", "name", "memory_info"]):
                        info = member.info.get("memory_info")
                        if info is not None:
                            consumers.append(
                                {
                                    "pid": member.pid,
                                    "name": member.info["name"],
                                    "rss_gib": info.rss / GIB,
                                    "private_gib": getattr(info, "private", 0) / GIB,
                                }
                            )
                    bounded.save(
                        str((work / "low-memory-processes.json").relative_to(WORK)),
                        {
                            "at": guard.now(),
                            "free_gib": free,
                            "largest_processes": sorted(consumers, key=lambda p: p["private_gib"], reverse=True)[:15],
                        },
                    )
                if rss > 22 or free < 4 or time.monotonic() - started > 21600:
                    reason = "rss_limit" if rss > 22 else "free_ram_limit" if free < 4 else "stage_timeout"
                if (WORK / "STOP").exists() or (EXP / "STOP").exists():
                    reason = "stop_file"
                save(
                    "status.json",
                    {
                        "status": "stopping" if reason else "running",
                        "stage": name,
                        "work": str(work),
                        "pid": child.pid,
                        "rss_gib": rss,
                        "private_commit_gib": private,
                        "peak_job_commit_gib": guard.job_peak(job),
                        "free_gib": free,
                        "minimum_free_gib": minimum,
                        "at": guard.now(),
                    },
                )
                if reason:
                    terminate_tree(proc)
                    break
                time.sleep(2)
        finally:
            if child.poll() is None:
                terminate_tree(proc)
            child.wait()
        result = {
            "stage": name,
            "exit_code": child.returncode,
            "reason": reason,
            "seconds": time.monotonic() - started,
            "peak_rss_gib": peak,
            "peak_job_commit_gib": guard.job_peak(job),
            "minimum_free_gib": minimum,
            "at": guard.now(),
        }
        bounded.save(str((work / f"{name}-status.json").relative_to(WORK)), result)
        if child.returncode or reason:
            raise RuntimeError(result)


def supervise():
    import msvcrt

    # One bounded training job per checkout, including different experiments.
    lock_path = resolve_runtime_root(ROOT) / "lgbm-cpu.lock"
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        ancestors = {p.pid for p in psutil.Process().parents()}
        others = [
            p.pid
            for p in psutil.process_iter(["name", "cmdline"])
            if p.pid not in {os.getpid(), *ancestors}
            and "python" in (p.info["name"] or "").lower()
            and any(
                t in " ".join(p.info["cmdline"] or []).lower()
                for t in (
                    "run_bounded",
                    "recover_baseline",
                    "chunked_capacity",
                    "speed_screen",
                    "cuda_wsl_screen",
                    "experiment train",
                    "research run",
                )
            )
        ]
        assert not others, f"Other training workers: {others}"
        assert not (WORK / "preflight.log").exists(), "Attempt already started; inspect before retrying"
        job = guard.cap_memory()
        run_stage("preflight", WORK, job)
        parity_dir = WORK / "parity"
        parity_dir.mkdir()
        run_stage("parity", parity_dir, job)
        if not ARGS.preflight and bounded.config()["training"]["engine"]["profile"] == "full_history_refit":
            for name in ("prepare", "build", "train", "predict", "assemble"):
                run_stage(name, WORK, job)
        elif not ARGS.preflight:
            for i, expected in enumerate(load_json(WORK / "folds.json")):
                directory = stage_dir(i)
                directory.mkdir()
                (directory / "spec.json").write_text(json.dumps(expected, indent=2) + "\n")
                for name in ("prepare", "build", "train", "predict"):
                    run_stage(name, directory, job)
                # Delete only reproducible scratch belonging to this completed fold.
                assert (directory / "complete.json").exists()
                for name in (
                    "train.raw",
                    "validation.raw",
                    "train.bin",
                    "sample.raw",
                    "sample-values.raw",
                    "sample-indices.raw",
                ):
                    (directory / name).unlink(missing_ok=True)
            run_stage("assemble", WORK, job)
        save(
            "status.json",
            {
                "status": "preflight_passed" if ARGS.preflight else "completed",
                "peak_job_commit_gib": guard.job_peak(job),
                "at": guard.now(),
            },
        )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main():
    global ARGS, EXP, ATTEMPT, SOURCE, SOURCES, TARGET, DISCOVERY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--score-era-start", type=int)
    parser.add_argument("--score-era-end", type=int)
    parser.add_argument("--attempt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--stage",
        choices=["preflight", "prepare", "build", "train", "predict", "parity", "assemble"],
        help=argparse.SUPPRESS,
    )
    ARGS = parser.parse_args()
    if not __debug__:
        parser.error("Python optimization disables validation; run without -O")
    if os.name != "nt":
        parser.error("This guarded CPU workflow requires Windows")
    ARGS.config = ARGS.config.resolve()
    EXP = ARGS.config.parent.parent
    assert ARGS.config.parent.name == "configs" and EXP.parent == resolve_runtime_root(ROOT) / "experiments"
    from numereng.config.training import load_training_config_json

    config = load_training_config_json(ARGS.config)
    validate_config(config)
    SOURCE = resolve_runtime_root(ROOT) / "datasets" / config["data"]["data_version"]
    SOURCES = (SOURCE / "train.parquet", SOURCE / "validation.parquet")
    TARGET = config["data"]["target_col"]
    assert (ARGS.score_era_start is None) == (ARGS.score_era_end is None)
    if ARGS.score_era_start is not None:
        assert config["training"]["engine"]["profile"] != "full_history_refit", "FHR is not OOF scoring"
        assert ARGS.score_era_start <= ARGS.score_era_end
        DISCOVERY = frozenset(f"{i:04d}" for i in range(ARGS.score_era_start, ARGS.score_era_end + 1))
    work = ARGS.work or EXP / "analysis" / f"bounded-{ARGS.config.stem}-{time.time_ns()}"
    ATTEMPT = (ARGS.attempt or work).resolve()
    configure(ARGS.config, work)
    try:
        if ARGS.stage:
            _handle = guard.cap_memory()
            psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            if ARGS.stage != "preflight":
                stage_work = WORK
                configure(ARGS.config, ATTEMPT)
                check_frozen()
                saved_scope = load_json(WORK / "inputs.json")["scoring_eras"]
                DISCOVERY = frozenset(saved_scope) if saved_scope else None
                configure(ARGS.config, stage_work)
            if ARGS.stage == "parity":
                bounded.parity()
            elif ARGS.stage == "assemble":
                canonical_run()
            else:
                globals()[ARGS.stage]()
        else:
            supervise()
    except BaseException:
        save("error.json", {"at": guard.now(), "traceback": traceback.format_exc()})
        save("status.json", {"status": "failed", "at": guard.now(), "error": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
