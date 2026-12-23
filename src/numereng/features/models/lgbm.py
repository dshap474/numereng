"""LightGBM model adapter for training workflows.

USAGE:
    model = LGBMRegressor(feature_cols=["feature_a"], n_estimators=100)
"""

from __future__ import annotations

import mmap
from typing import Any

import numpy as np
import pandas as pd
from joblib import cpu_count, effective_n_jobs

from numereng.features.training.errors import TrainingModelError

# --------------------------------------------------------------------------- #
# Model adapter
# --------------------------------------------------------------------------- #


class LGBMRegressor:
    """Minimal wrapper exposing fit/predict for training pipeline usage."""

    read_only_inputs = True
    _batch_rows = 8_192

    def __init__(self, feature_cols: list[str] | None = None, **params: Any) -> None:
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise TrainingModelError("training_model_backend_missing_lightgbm") from exc

        self._lgb = lgb
        resolved_params = dict(params)
        if "verbosity" not in resolved_params and "verbose" not in resolved_params:
            resolved_params["verbosity"] = -1
        self._params: dict[str, Any] = resolved_params
        self._model = lgb.LGBMRegressor(**resolved_params)
        self._feature_cols = feature_cols
        self._device_type = str(resolved_params.get("device_type", "")).lower()

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> LGBMRegressor:
        """Fit the selected backend; unavailable legacy OpenCL builds may use CPU."""
        filtered_X = self._filter_features(X, self._feature_cols, shared=self._device_type == "cuda")
        if self._device_type == "cuda" and (filtered_X is None or y is None):
            raise TrainingModelError("training_model_cuda_fit_failed")
        try:
            if self._device_type == "cuda":
                self._fit_native(filtered_X, y, **kwargs)
            else:
                self._model.fit(filtered_X, y, **kwargs)
        except self._lgb.basic.LightGBMError as exc:
            if self._should_fallback_to_cpu(exc):
                self._params["device_type"] = "cpu"
                self._device_type = "cpu"
                self._model = self._lgb.LGBMRegressor(**self._params)
                self._model.fit(filtered_X, y, **kwargs)
            elif self._device_type == "cuda":
                raise TrainingModelError("training_model_cuda_fit_failed") from exc
            else:
                raise TrainingModelError("training_model_fit_failed") from exc
        return self

    def predict(self, X: pd.DataFrame) -> Any:
        """Predict model outputs for feature matrix."""
        filtered_X = self._filter_features(X, self._feature_cols, shared=self._device_type == "cuda")
        if self._device_type == "cuda":
            prediction_params = {
                name: self._model.params[name]
                for name in ("num_threads", "num_thread", "nthread", "nthreads")
                if name in self._model.params
            }
            predictions = []
            for start in range(0, len(filtered_X), self._batch_rows):
                batch = filtered_X.iloc[start : start + self._batch_rows]
                predictions.append(self._model.predict(batch, **prediction_params))
                _release_mapped_pages(filtered_X)
            return np.concatenate(predictions) if predictions else np.empty(0)
        return self._model.predict(filtered_X)

    @property
    def booster_(self) -> Any:
        """Expose the fitted native booster for hosted model serialization."""
        if isinstance(self._model, self._lgb.Booster):
            return self._model
        return self._model.booster_

    def _fit_native(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> None:
        """Construct native bins from bounded batches, without a full dense copy."""
        lgb = self._lgb
        if lgb.__version__ != "4.6.0":
            raise TrainingModelError("training_model_cuda_sequence_version_unsupported")
        batch_rows = self._batch_rows
        columns = [
            X[name].array
            if isinstance(X[name].dtype, pd.api.extensions.ExtensionDtype)
            else X[name].to_numpy(copy=False)
            for name in X
        ]

        class FrameSequence(lgb.Sequence):
            batch_size = batch_rows

            def __init__(self) -> None:
                self._start = -1
                self._cache = np.empty((0, len(columns)))

            def __len__(self) -> int:
                return len(X)

            def __getitem__(self, index: Any) -> np.ndarray:
                # Sequence sampling requires float64. Widening float32 preserves
                # every value, including NaNs; only the requested rows are copied.
                if isinstance(index, (int, np.integer)):
                    if not self._start <= index < self._start + len(self._cache):
                        self._start = index // batch_rows * batch_rows
                        self._cache = self._batch(slice(self._start, self._start + batch_rows))
                        _release_mapped_pages(X)
                    # Sampling retains returned rows; copies avoid retaining every
                    # cached contiguous batch until the sample has been assembled.
                    return self._cache[index - self._start].copy()
                batch = self._batch(index)
                _release_mapped_pages(X)
                return batch

            def _batch(self, index: Any) -> np.ndarray:
                pieces = [column[index] for column in columns]
                return np.column_stack(
                    [
                        piece.to_numpy(dtype=np.float64, na_value=np.nan) if hasattr(piece, "to_numpy") else piece
                        for piece in pieces
                    ]
                ).astype(np.float64, copy=False)

        class BoundedDataset(lgb.Dataset):
            def get_params(self) -> dict[str, Any]:
                # Sequence construction in LightGBM 4.6 uses get_params() for
                # sampling and native Dataset allocation. Its default projection
                # drops device, global seeds, filtering and thread settings; that
                # changes bins and leaves CUDA metadata uninitialized. Preserve
                # the same complete parameters that dense construction receives.
                return dict(self.params or {})

            def _Dataset__init_from_seqs(self, seqs: list[Any], ref_dataset: Any) -> Any:
                # LightGBM's Sequence constructor first builds a list of sampled
                # rows, copies it into a dense matrix, then copies each column.
                # Sample the original columns with exactly the same native row
                # indices instead. This private hook is covered by parity checks
                # against the upstream Sequence constructor.
                if len(seqs) != 1 or not isinstance(seqs[0], FrameSequence):
                    raise TrainingModelError("training_model_cuda_sequence_invalid")
                total_rows = len(seqs[0])
                if ref_dataset is not None:
                    self._init_from_ref_dataset(total_rows, ref_dataset)
                else:
                    indices = self._create_sample_indices(total_rows)
                    sample_data, column_indices = _sample_columns(columns, indices, lgb.basic.ZERO_THRESHOLD)
                    self._init_from_sample(sample_data, column_indices, len(indices), total_rows)
                    # Native construction owns its bins after this call. Keeping
                    # samples during the full-row push needlessly overlaps them
                    # with the growing native Dataset.
                    del sample_data, column_indices, indices
                for start in range(0, total_rows, batch_rows):
                    self._push_rows(seqs[0][start : min(start + batch_rows, total_rows)])
                return self

        estimator = lgb.LGBMRegressor(**self._params)
        params = dict(estimator.get_params())
        rounds = params.pop("n_estimators")
        params.pop("importance_type", None)
        if params.pop("class_weight", None) is not None:
            raise TrainingModelError("training_model_cuda_class_weight_unsupported")
        params["objective"] = params.get("objective") or "regression"
        if callable(params["objective"]):
            raise TrainingModelError("training_model_cuda_callable_objective_unsupported")
        if params.get("random_state") is not None and not isinstance(params["random_state"], int):
            raise TrainingModelError("training_model_cuda_random_state_requires_integer")
        jobs = params.pop("n_jobs", None)
        if not any(name in params for name in ("num_threads", "num_thread", "nthread", "nthreads")):
            params["num_threads"] = (
                cpu_count(only_physical_cores=True) if jobs is None else (effective_n_jobs(jobs) if jobs < 0 else jobs)
            )
        callbacks = kwargs.pop("callbacks", None)
        init_model = kwargs.pop("init_model", None)
        metrics = kwargs.pop("eval_metric", None)
        if callable(metrics) or (isinstance(metrics, list) and any(callable(metric) for metric in metrics)):
            raise TrainingModelError("training_model_cuda_callable_metric_unsupported")
        if metrics is not None:
            params["metric"] = metrics
        dataset_kwargs = {key: kwargs.pop(key) for key in ("feature_name", "categorical_feature") if key in kwargs}
        dataset_kwargs.setdefault("feature_name", list(X.columns))
        weight = kwargs.pop("sample_weight", None)
        init_score = kwargs.pop("init_score", None)
        # Canonical CV scores after fitting; unsupported sklearn evaluation
        # options must fail explicitly instead of changing stopping semantics.
        if kwargs:
            raise TrainingModelError("training_model_cuda_fit_kwargs_unsupported:" + ",".join(sorted(kwargs)))
        dataset = BoundedDataset(
            FrameSequence(),
            label=y.to_numpy(),
            weight=weight,
            init_score=init_score,
            params=params,
            free_raw_data=True,
            **dataset_kwargs,
        )
        self._model = lgb.train(params, dataset, num_boost_round=rounds, callbacks=callbacks, init_model=init_model)

    def _should_fallback_to_cpu(self, exc: Exception) -> bool:
        message = str(exc)
        return self._device_type == "gpu" and (
            "GPU Tree Learner was not enabled" in message or "No OpenCL device found" in message
        )

    @staticmethod
    def _filter_features(X: pd.DataFrame, feature_cols: list[str] | None, *, shared: bool = False) -> pd.DataFrame:
        if not feature_cols or not hasattr(X, "columns"):
            return X

        missing = [col for col in feature_cols if col not in X.columns]
        if missing:
            raise TrainingModelError(
                "training_model_feature_columns_missing:" + ",".join(missing[:5]) + (",..." if len(missing) > 5 else "")
            )

        # Duplicate labels must retain pandas' repeated-selection behavior.
        if X.columns.is_unique and list(X.columns) == feature_cols:
            return X
        if shared and X.columns.is_unique and len(feature_cols) == len(set(feature_cols)):
            return pd.DataFrame({name: X[name] for name in feature_cols}, index=X.index, copy=False)
        return X[feature_cols]

    def __getattr__(self, name: str) -> Any:
        model = self.__dict__.get("_model")
        if model is None:
            raise AttributeError(name)
        return getattr(model, name)


# --------------------------------------------------------------------------- #
# Runtime validation
# --------------------------------------------------------------------------- #


def _sample_columns(
    columns: list[Any], indices: np.ndarray, zero_threshold: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Match LightGBM Sequence samples without materializing a sampled row matrix."""
    samples, positions = [], []
    sample_rows = np.arange(len(indices), dtype=np.int32)
    for column in columns:
        selected = column[indices]
        values = (
            selected.to_numpy(dtype=np.float64, na_value=np.nan)
            if hasattr(selected, "to_numpy")
            else np.asarray(selected, dtype=np.float64)
        )
        keep = (np.abs(values) > zero_threshold) | np.isnan(values)
        samples.append(values[keep])
        positions.append(sample_rows[keep])
        # Fancy indexing has copied the sampled values. Drop the source pages
        # now, before sampling the next column of a multi-GiB mapped matrix.
        mapping = _mapped_storage(column)
        if mapping is not None and hasattr(mmap, "MADV_DONTNEED"):
            mapping.madvise(mmap.MADV_DONTNEED)
    return samples, positions


def validate_cuda_runtime(params: dict[str, Any]) -> None:
    """Exercise the actual CUDA learner before loading a large training matrix."""
    try:
        probe_params = {key: params[key] for key in ("gpu_device_id", "num_gpu") if key in params}
        probe_params.update(
            device_type="cuda",
            objective="regression",
            verbosity=-1,
            n_jobs=1,
            n_estimators=1,
            min_child_samples=1,
            min_data_in_bin=1,
            num_leaves=2,
        )
        values = pd.DataFrame(
            np.arange(64, dtype=np.float32).reshape(32, 2), columns=["feature_probe_a", "feature_probe_b"]
        )
        # Exercise the same Sequence Dataset constructor as the large fit, so
        # this gate also detects incorrect native CUDA Dataset initialization.
        LGBMRegressor(**probe_params).fit(values, pd.Series(np.arange(32) % 3))
    except Exception as exc:
        raise TrainingModelError("training_model_cuda_runtime_unavailable") from exc


def _release_mapped_pages(frame: pd.DataFrame) -> None:
    """Drop clean mapped pages from RSS after a bounded consumer copies a batch."""
    if not hasattr(mmap, "MADV_DONTNEED"):
        return
    mappings = {}
    for name in frame:
        # Extension columns are not mapped by the reader; converting them here
        # could allocate an entire object column just to look for a mapping.
        if isinstance(frame[name].dtype, pd.api.extensions.ExtensionDtype):
            continue
        mapping = _mapped_storage(frame[name].to_numpy(copy=False))
        if mapping is not None:
            mappings[id(mapping)] = mapping
    for mapping in mappings.values():
        mapping.madvise(mmap.MADV_DONTNEED)


def _mapped_storage(array: Any) -> Any:
    """Find a shared NumPy mapping without converting extension columns."""
    while array is not None:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            return mapping
        array = getattr(array, "base", None)
    return None
