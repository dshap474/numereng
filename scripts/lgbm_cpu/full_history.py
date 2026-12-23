"""Full-history stages for the guarded CPU runner, retaining native run assembly.

USAGE: train.py dispatches here when the config profile is full_history_refit.
These predictions are in-sample artifacts, never new OOF evidence.
"""

import shutil

from numereng.config.workspace import resolve_runtime_root

# --------------------------------------------------------------------------- #
# Native metadata, source identity and exact production population
# --------------------------------------------------------------------------- #


def metadata(runner):
    from numereng.features.training._bounded_parquet import read_training_parquet
    from numereng.features.training.repo import _restore_id_column

    frame = read_training_parquet(
        [(runner.SOURCES[0], False), (runner.SOURCES[1], True)],
        columns=["id", "era", runner.TARGET],
        era_col="era",
        id_col="id",
        keep_validation_nulls=False,
    )
    return _restore_id_column(frame, "id")[["id", "era", runner.TARGET]].reset_index(drop=True)


def preflight(runner):
    import lightgbm as lgb
    import numpy as np

    from numereng.features.training._pipeline import preview_training_run

    assert lgb.__version__ == "4.6.0"
    assert shutil.disk_usage(runner.WORK).free >= 100 * runner.GIB
    assert runner.load_json(runner.EXP / "experiment.json")["status"] != "archived"
    preview = preview_training_run(config_path=runner.ARGS.config, experiment_id=runner.EXP.name)
    assert not preview.run_dir.exists(), "Production run exists; inspect before retrying"
    inputs = runner.source_inventory()
    inputs["run_id"] = preview.run_id
    frame = metadata(runner)
    mask = np.isfinite(frame[runner.TARGET])
    assert frame.id.is_unique and frame.id.notna().all() and mask.any()
    labeled = frame.loc[mask].reset_index(drop=True)
    labeled.to_parquet(runner.WORK / "expected-metadata.parquet", index=False)
    features = runner.load_json(runner.SOURCE / "features.json")["feature_sets"]["all"]
    runner.save(
        "spec.json",
        {
            "all_eras": sorted(frame.era.unique()),
            "rows": len(labeled),
            "labeled_eras": int(labeled.era.nunique()),
            "unlabeled_rows_dropped": int((~mask).sum()),
            "features": len(features),
            "run_id": preview.run_id,
            "expected_metadata_sha256": runner.bounded.digest(runner.WORK / "expected-metadata.parquet"),
            "evaluation_scope": "full-history in-sample; not OOF",
        },
    )
    runner.save("inputs.json", inputs)
    runner.save(
        "preflight.json",
        {
            "status": "passed",
            "rows": len(labeled),
            "features": len(features),
            "profile": "full_history_refit",
            "at": runner.guard.now(),
        },
    )


# --------------------------------------------------------------------------- #
# Disk-backed features and saved fitted-model reconstruction
# --------------------------------------------------------------------------- #


def prepare(runner):
    import numpy as np
    import pandas as pd

    from numereng.features.training._bounded_parquet import read_training_parquet
    from numereng.features.training.repo import _restore_id_column

    work = runner.WORK
    spec = runner.load_json(work / "spec.json")
    features = runner.load_json(runner.SOURCE / "features.json")["feature_sets"]["all"]
    stop = runner.trim_working_set(12)
    try:
        frame = read_training_parquet(
            [(runner.SOURCES[0], False), (runner.SOURCES[1], True)],
            columns=["id", "era", runner.TARGET, *features],
            era_col="era",
            eras=spec["all_eras"],
            id_col="id",
            feature_storage_dir=work / "scratch",
            keep_validation_nulls=False,
        )
        frame = _restore_id_column(frame, "id")
        selected = np.flatnonzero(np.isfinite(frame[runner.TARGET].to_numpy()))
        assert len(selected) == spec["rows"]
        assert all(str(frame[f].dtype) == "int8" for f in features)
        meta = frame[["id", "era", runner.TARGET]].iloc[selected].reset_index(drop=True)
        assert runner.bounded.digest(work / "expected-metadata.parquet") == spec["expected_metadata_sha256"]
        pd.testing.assert_frame_equal(meta, pd.read_parquet(work / "expected-metadata.parquet"), check_exact=True)
        meta.to_parquet(work / "train-metadata.parquet", index=False)
        values = [frame[f].to_numpy(copy=False) for f in features]
        with (work / "train.raw").open("xb") as handle:
            for start in range(0, len(selected), runner.bounded.BATCH):
                rows = selected[start : start + runner.bounded.BATCH]
                block = np.empty((len(rows), len(features)), dtype=np.int8)
                for column, value in enumerate(values):
                    block[:, column] = value[rows]
                handle.write(block.tobytes())
        assert (work / "train.raw").stat().st_size == spec["rows"] * len(features)
        runner.save(
            "prepared.json",
            {
                "features": features,
                "feature_count": len(features),
                "splits": {
                    "train": {
                        "rows": len(meta),
                        "dropped": spec["unlabeled_rows_dropped"],
                        "metadata_sha256": runner.bounded.digest(work / "train-metadata.parquet"),
                    }
                },
            },
        )
    finally:
        stop.set()


def fitted_model(runner):
    import lightgbm as lgb

    from numereng.features.models.lgbm import LGBMRegressor

    features = runner.load_json(runner.WORK / "prepared.json")["features"]
    params = runner.bounded.config()["model"]["params"]
    model = LGBMRegressor(feature_cols=features, **params)
    booster = lgb.Booster(model_file=str(runner.WORK / "model.txt"), params={"num_threads": 12})
    assert booster.feature_name() == features and booster.current_iteration() == params["n_estimators"]
    fitted = model._model
    fitted._Booster = booster
    fitted._n_features = fitted._n_features_in = len(features)
    fitted._objective = "regression"
    fitted._best_iteration = booster.best_iteration
    fitted._best_score = booster.best_score
    fitted.fitted_ = True
    return model


def predict(runner):
    import cloudpickle
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    work = runner.WORK
    meta = pd.read_parquet(work / "train-metadata.parquet")
    pd.testing.assert_frame_equal(meta, pd.read_parquet(work / "expected-metadata.parquet"), check_exact=True)
    model = fitted_model(runner)
    restored = cloudpickle.loads(cloudpickle.dumps(model))
    names = model._feature_cols
    seq = runner.bounded.sequence(work / "train.raw", len(meta), len(names))
    writer = None
    try:
        for start in range(0, len(meta), runner.bounded.BATCH):
            end = min(start + runner.bounded.BATCH, len(meta))
            x = pd.DataFrame(seq[start:end], columns=names)
            values = np.asarray(model.predict(x))
            assert np.isfinite(values).all()
            if start == 0 or end == len(meta):
                expected = model.booster_.predict(x, num_threads=12)
                np.testing.assert_array_equal(values, expected)
                np.testing.assert_array_equal(restored.predict(x), expected)
            frame = meta.iloc[start:end].copy()
            frame["prediction"] = values
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(work / "predictions.parquet", table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        seq.close()
        if writer is not None:
            writer.close()
    assert pq.ParquetFile(work / "predictions.parquet").metadata.num_rows == len(meta)
    runner.save(
        "prediction-complete.json",
        {
            "rows": len(meta),
            "adapter_pickle_parity_max_error": 0.0,
            "model_sha256": runner.bounded.digest(work / "model.txt"),
            "predictions_sha256": runner.bounded.digest(work / "predictions.parquet"),
            "at": runner.guard.now(),
        },
    )


# --------------------------------------------------------------------------- #
# Native canonical registration without fitting a second time
# --------------------------------------------------------------------------- #


def assemble(runner):
    import numpy as np
    import pandas as pd

    from numereng.cli import main
    from numereng.features.training import _pipeline as pipeline
    from numereng.features.training.cv import FullHistoryFitResult

    work = runner.WORK
    spec = runner.load_json(work / "spec.json")
    receipt = runner.load_json(work / "prediction-complete.json")
    for name, key in [("model.txt", "model_sha256"), ("predictions.parquet", "predictions_sha256")]:
        assert runner.bounded.digest(work / name) == receipt[key]
    native_support = pipeline.prefers_lazy_fold_loading
    pipeline.prefers_lazy_fold_loading = lambda typ, cfg: typ == "LGBMRegressor" or native_support(typ, cfg)

    def saved_fit(**kw):
        assert list(kw["eras"]) == spec["all_eras"]
        assert kw["feature_cols"] == runner.load_json(work / "prepared.json")["features"]
        assert kw["model_type"] == "LGBMRegressor" and kw["target_col"] == runner.TARGET
        for key, value in runner.bounded.config()["model"]["params"].items():
            assert kw["model_params"][key] == value
        expected = pd.read_parquet(work / "expected-metadata.parquet")
        actual = kw["data_loader"].load_metadata(kw["eras"])
        native_meta = pd.DataFrame(
            {"id": np.asarray(actual.id), "era": np.asarray(actual.era), runner.TARGET: np.asarray(actual.y)}
        )
        native_meta = native_meta.loc[np.isfinite(native_meta[runner.TARGET])].reset_index(drop=True)
        pd.testing.assert_frame_equal(native_meta, expected, check_exact=True)
        frame = pd.read_parquet(work / "predictions.parquet")
        pd.testing.assert_frame_equal(frame[["id", "era", runner.TARGET]], expected, check_exact=True)
        meta = {
            "n_splits": 0,
            "embargo": 0,
            "mode": "full_history_refit",
            "min_train_size": 0,
            "folds_used": 1,
            "folds": [
                {
                    "fold": 0,
                    "train_eras": len(kw["eras"]),
                    "val_eras": len(kw["eras"]),
                    "train_rows": len(frame),
                    "val_rows": len(frame),
                    "train_rows_unlabeled_dropped": spec["unlabeled_rows_dropped"],
                    "val_rows_unlabeled_dropped": spec["unlabeled_rows_dropped"],
                }
            ],
        }
        return FullHistoryFitResult(model=fitted_model(runner), predictions=frame, meta=meta)

    pipeline.fit_full_history_model = saved_fit
    code = main(
        [
            "experiment",
            "train",
            "--id",
            runner.EXP.name,
            "--config",
            str(runner.ARGS.config),
            "--post-training-scoring",
            "none",
        ]
    )
    assert code == 0
    run = runner.load_json(resolve_runtime_root(runner.ROOT) / "runs" / spec["run_id"] / "run.json")
    assert run["status"] == "FINISHED" and "model_artifact" in run["artifacts"]
    runner.save(
        "result.json",
        {
            "status": "completed",
            "run_id": spec["run_id"],
            "evaluation_scope": "full-history in-sample; not OOF",
            "at": runner.guard.now(),
        },
    )
