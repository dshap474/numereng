"""Reusable Numerai scoring helpers for training pipelines.

USAGE: per_era_fnc_targets(frame, ["prediction"], features, ["target", "target_ender_20"])
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from importlib import import_module
from itertools import accumulate
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq

from numereng.config.datasets import is_unity
from numereng.config.workspace import runtime_spelling
from numereng.features.holdout import EraFilter
from numereng.features.scoring._fastops import (
    DesignProjector,
    center_target_for_corr,
    center_target_for_mmc_like,
    correlation_contribution_from_gauss_1d,
    correlation_contribution_matrix,
    cwmm_matrix_vs_reference,
    feature_exposure_matrices,
    gather_f32_col_to_f64,
    gaussianize_centered_rank_vector,
    neutralize_and_normalize_for_fnc,
    numerai_corr_matrix_vs_target,
    pearson_corr_1d,
    signed_power_1p5,
    transform_predictions_for_corr,
)
from numereng.features.scoring.artifacts import SCORING_STAGE_FILENAMES
from numereng.features.scoring.dated import attach_dated_columns, dated_index
from numereng.features.scoring.frozen_benchmark import (
    UNFROZEN,
    anchor_alias,
    benchmark_bound,
    bound_benchmark,
    bound_derivative,
    bound_feature_catalog,
    classic_call,
    declared_derivative,
    labels_bound,
    metadata_unfrozen,
    pinned_file,
    require_unassociated,
    require_usable_association,
    unbound_reads,
)
from numereng.features.scoring.models import (
    BenchmarkSource,
    CanonicalScoringStage,
    ResolvedScoringPolicy,
    ScoringArtifactBundle,
)
from numereng.features.scoring.models import (
    default_scoring_policy as default_scoring_policy,
)
from numereng.features.scoring.pearson_replay import two_row_replays
from numereng.features.scoring.unity_sources import (
    NameNotAcquired,
    PinnedReader,
    PinnedSource,
    acquire_named,
    held_source,
    reach_held,
    still_held,
)
from numereng.features.training._bounded_parquet import _BOUND_SOURCES, decode_stored
from numereng.features.training._bounded_parquet import decoded_fields as _decoded_fields
from numereng.features.training.client import TrainingDataClient
from numereng.features.training.errors import TrainingDataError, TrainingError, TrainingMetricsError
from numereng.features.training.repo import (
    DEFAULT_BENCHMARK_MODEL,
    DEFAULT_DATASET_VARIANT,
    DEFAULT_DATASETS_DIR,
    data_path_spelling,
    default_benchmark_model,
    feature_set_columns,
    load_features,
    load_fold_data_lazy,
    resolve_data_path,
    resolve_data_version_root,
    resolve_derived_dataset_path,
    resolve_fold_lazy_source_paths,
    resolve_variant_dataset_filename,
)
from numereng.platform.parquet import write_parquet

DEFAULT_META_MODEL_COL = "numerai_meta_model"
DEFAULT_PAYOUT_TARGET_COL = "target_ender_20"
_pc: Any = cast(Any, _pc_mod)


def _resolve_scoring_policy(scoring_policy: ResolvedScoringPolicy | None) -> ResolvedScoringPolicy:
    return scoring_policy or default_scoring_policy()


def _resolve_scoring_targets(
    *,
    target_col: str,
    scoring_target_cols: Sequence[str] | None,
) -> tuple[list[str], set[str]]:
    optional_targets: set[str] = set()
    if scoring_target_cols is None:
        resolved = [target_col]
        if target_col != "target_ender_20":
            optional_targets.add("target_ender_20")
        return _dedupe_scoring_targets([*resolved, *sorted(optional_targets)]), optional_targets

    resolved = _normalize_requested_scoring_targets(scoring_target_cols)
    if not resolved:
        raise TrainingDataError("training_scoring_targets_empty")
    if any(not col for col in resolved):
        raise TrainingDataError("training_scoring_targets_invalid")
    if "target_ender_20" not in resolved:
        optional_targets.add("target_ender_20")
    # Canonical summaries always include native diagnostics. Explicit targets still
    # control contribution metrics through _resolve_contribution_scoring_targets.
    return _dedupe_scoring_targets([target_col, *resolved, *sorted(optional_targets)]), optional_targets


def _normalize_requested_scoring_targets(scoring_target_cols: Sequence[str] | None) -> list[str]:
    if scoring_target_cols is None:
        return []
    return [str(col).strip() for col in scoring_target_cols]


def _resolve_contribution_scoring_targets(
    *,
    available_scoring_targets: Sequence[str],
    requested_scoring_targets: Sequence[str],
    scoring_targets_explicit: bool,
    payout_target_col: str,
) -> list[str]:
    available = {str(col) for col in available_scoring_targets}
    if not scoring_targets_explicit:
        return [payout_target_col] if payout_target_col in available else []

    requested_non_payout = [str(col) for col in requested_scoring_targets if str(col) != payout_target_col]
    resolved: list[str] = []
    if payout_target_col in available:
        resolved.append(payout_target_col)
    for target_col in requested_non_payout:
        if target_col in available:
            resolved.append(target_col)
    return _dedupe_scoring_targets(resolved)


def _dedupe_scoring_targets(target_cols: Sequence[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for col in target_cols:
        if col in seen:
            continue
        seen.add(col)
        deduped.append(col)
    return deduped


def _filter_missing_scoring_targets(
    *,
    resolved_scoring_targets: Sequence[str],
    missing_scoring_targets: Sequence[str],
    optional_scoring_targets: set[str],
    available_columns: Sequence[str],
) -> tuple[list[str], list[str]]:
    available_column_set = {str(col) for col in available_columns}
    available_missing_targets = [col for col in missing_scoring_targets if col in available_column_set]
    unavailable_required = [
        col
        for col in missing_scoring_targets
        if col not in available_column_set and col not in optional_scoring_targets
    ]
    if unavailable_required:
        raise TrainingDataError(f"training_scoring_target_missing_cols:{','.join(unavailable_required)}")
    resolved_available_targets = [
        col for col in resolved_scoring_targets if col in available_column_set or col not in optional_scoring_targets
    ]
    return resolved_available_targets, available_missing_targets


def _target_metric_alias(target_col: str) -> str:
    alias = target_col
    if alias.startswith("target_"):
        alias = alias[len("target_") :]
    parts = [part for part in alias.split("_") if part]
    if not parts:
        return alias.replace("_", "")
    return "".join(parts)


def _validate_target_aliases(target_cols: Sequence[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    seen: dict[str, str] = {}
    for target_col in target_cols:
        alias = _target_metric_alias(target_col)
        prior = seen.get(alias)
        if prior is not None and prior != target_col:
            raise TrainingDataError(f"training_scoring_target_alias_collision:{prior},{target_col}->{alias}")
        seen[alias] = target_col
        aliases[target_col] = alias
    return aliases


def _target_metric_key(*, metric_name: str, target_col: str, native_target_col: str, aliases: dict[str, str]) -> str:
    if target_col == native_target_col:
        return metric_name
    return f"{metric_name}_{aliases[target_col]}"


def _contribution_metric_key(
    *,
    metric_name: str,
    target_col: str,
    payout_target_col: str,
    aliases: dict[str, str],
) -> str:
    if target_col == payout_target_col:
        return metric_name
    return f"{metric_name}_{aliases[target_col]}"


def _validate_min_overlap_ratio(
    *,
    source_name: str,
    predictions_count: int,
    source_count: int,
    overlap_count: int,
    min_overlap_ratio: float,
) -> float:
    if predictions_count < 1:
        raise TrainingDataError("training_predictions_missing_rows")
    overlap_ratio = overlap_count / predictions_count
    if overlap_ratio < min_overlap_ratio:
        raise TrainingDataError(
            f"training_{source_name}_partial_id_overlap:"
            f"predictions={predictions_count},"
            f"{source_name}={source_count},"
            f"overlap={overlap_count},"
            f"min_overlap_ratio={min_overlap_ratio:.2f}"
        )
    return overlap_ratio


def _load_scoring_functions() -> tuple[Callable[..., pd.Series], Callable[..., pd.Series]]:
    try:
        from numerai_tools.scoring import (
            correlation_contribution,
            numerai_corr,
        )
    except ImportError as exc:
        raise TrainingMetricsError("training_metrics_dependency_missing_numerai_tools") from exc
    return correlation_contribution, numerai_corr


def _load_feature_neutral_corr() -> Callable[..., pd.Series]:
    try:
        from numerai_tools.scoring import feature_neutral_corr
    except ImportError as exc:
        raise TrainingMetricsError("training_metrics_dependency_missing_numerai_tools") from exc
    return feature_neutral_corr


def _load_prediction_corr_functions() -> tuple[Callable[..., pd.DataFrame], Callable[..., float]]:
    try:
        from numerai_tools.scoring import (
            pearson_correlation,
            tie_kept_rank__gaussianize__pow_1_5,
        )
    except ImportError as exc:
        raise TrainingMetricsError("training_metrics_dependency_missing_numerai_tools") from exc
    return tie_kept_rank__gaussianize__pow_1_5, pearson_correlation


def _load_max_feature_correlation() -> Callable[..., tuple[str, float]]:
    try:
        from numerai_tools.scoring import max_feature_correlation
    except ImportError as exc:
        raise TrainingMetricsError("training_metrics_dependency_missing_numerai_tools") from exc
    return max_feature_correlation


def _is_native_numerai_tools_callable(func: object) -> bool:
    module_name = getattr(func, "__module__", "")
    return isinstance(module_name, str) and module_name.startswith("numerai_tools.")


def _as_list(cols: Iterable[object]) -> list[object]:
    if isinstance(cols, (list, tuple, pd.Index, np.ndarray)):
        return list(cols)
    return [cols]


def _sort_era_index(scores: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    n = len(scores.index)
    if n <= 1:
        return scores
    dtype = scores.index.dtype
    if (
        dtype == np.dtype("object")
        or isinstance(dtype, (pd.StringDtype, pd.CategoricalDtype))
        or pd.api.types.is_string_dtype(dtype)
    ):
        try:
            int(scores.index[0])
            vals = scores.index.tolist()
            int_vals = [int(v) for v in vals]
            if all(int_vals[i] <= int_vals[i + 1] for i in range(n - 1)):
                return scores
            order_idx = sorted(range(n), key=int_vals.__getitem__)
            return scores.iloc[order_idx]
        except (TypeError, ValueError):
            if scores.index.is_monotonic_increasing:
                return scores
            return scores.sort_index()
    if scores.index.is_monotonic_increasing:
        return scores
    return scores.sort_index()


def _last_n_eras(per_era_scores: pd.DataFrame | pd.Series, n: int) -> pd.DataFrame | pd.Series:
    if n <= 0:
        raise TrainingMetricsError("training_metrics_last_n_eras_invalid")

    sorted_scores = _sort_era_index(per_era_scores)
    return sorted_scores.tail(n)


def _groupby_apply_per_era(
    frame: pd.DataFrame,
    *,
    era_col: str,
    fn: Callable[[pd.DataFrame], pd.Series | float],
) -> object:
    """Apply per-era callback without including grouping columns in the payload."""

    grouped = frame.groupby(era_col, observed=True)
    apply_fn = cast(Callable[..., object], grouped.apply)
    try:
        return apply_fn(fn, include_groups=False)
    except TypeError as exc:
        if "include_groups" not in str(exc):
            raise
        return apply_fn(fn)


def _sort_frame_by_era_stable(frame: pd.DataFrame, *, era_col: str) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    era_series = frame[era_col]
    if pd.api.types.is_integer_dtype(era_series.dtype):
        return frame.sort_values(era_col, kind="mergesort").reset_index(drop=True)
    numeric_keys = pd.to_numeric(era_series, errors="coerce")
    if numeric_keys.notna().all():
        sort_keys = numeric_keys
    else:
        sort_keys = era_series.astype(str)
    sorted_frame = frame.assign(_era_sort_key__=sort_keys).sort_values("_era_sort_key__", kind="mergesort")
    return sorted_frame.drop(columns="_era_sort_key__").reset_index(drop=True)


def _era_group_slices(era_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(era_values) == 0:
        empty = np.empty(0, dtype=np.int64)
        return np.empty(0, dtype=era_values.dtype), empty, empty
    boundaries = np.flatnonzero(era_values[1:] != era_values[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), boundaries.astype(np.int64, copy=False)))
    stops = np.concatenate((boundaries.astype(np.int64, copy=False), np.array([len(era_values)], dtype=np.int64)))
    return era_values[starts], starts, stops


def _single_prediction_metric_per_era(
    *,
    frame: pd.DataFrame,
    pred_col: str,
    required_cols: Sequence[str],
    era_col: str,
    scorer: Callable[[np.ndarray, np.ndarray], float],
) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype="float64", name=pred_col)

    pred_arr = _column_float64(frame[pred_col])
    req_arrs = [_column_float64(frame[col]) for col in required_cols]
    valid = ~np.isnan(pred_arr)
    for arr in req_arrs:
        valid &= ~np.isnan(arr)
    if not bool(valid.any()):
        return pd.Series(dtype="float64", name=pred_col)

    all_valid = bool(valid.all())
    n_req = len(req_arrs)
    eras_out: list[object] = []
    scores_out: list[float] = []
    for era, positions in frame.groupby(era_col, sort=False, observed=True).indices.items():
        pos = np.asarray(positions, dtype=np.intp)
        if pos.size == 0:
            continue
        if not all_valid:
            v = valid[pos]
            if not bool(v.any()):
                continue
            pos = pos[v]
        n_pos = int(pos.size)
        is_slice = n_pos > 0 and int(pos[-1] - pos[0] + 1) == n_pos and bool(np.all(pos[1:] == pos[:-1] + 1))
        if is_slice:
            slc = slice(int(pos[0]), int(pos[-1]) + 1)
            pred_chunk = pred_arr[slc]
            if n_req == 1:
                extra = req_arrs[0][slc][:, None]
            else:
                extra = np.column_stack([arr[slc] for arr in req_arrs])
        else:
            pred_chunk = pred_arr[pos]
            if n_req == 1:
                extra = req_arrs[0][pos][:, None]
            else:
                extra = np.column_stack([arr[pos] for arr in req_arrs])
        eras_out.append(era)
        scores_out.append(scorer(pred_chunk, extra))

    if not eras_out:
        return pd.Series(dtype="float64", name=pred_col)
    era_dtype = frame[era_col].dtype
    result = pd.Series(
        np.asarray(scores_out, dtype=np.float64),
        index=pd.Index(eras_out, dtype=era_dtype if isinstance(era_dtype, np.dtype) else None, name=era_col),
        name=pred_col,
        dtype="float64",
    )
    return cast(pd.Series, _sort_era_index(result))


_CLASSIC_CACHE_MAX_BYTES = 32 * 1024 * 1024
_CACHE_KIND_GAUSS = 0
_CACHE_KIND_POW15 = 1
_CACHE_KIND_TARGET_CORR = 2
_CACHE_KIND_TARGET_MMC = 3


class _ClassicEraCache:
    """Request-local pre-grouped era slices and bounded mask-keyed transforms shared across metrics in one call."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        era_col: str,
        max_cache_bytes: int = _CLASSIC_CACHE_MAX_BYTES,
    ) -> None:
        self._base_frame = frame
        self.era_col = era_col
        self.n_rows = len(frame)
        self.index_monotonic = bool(frame.index.is_monotonic_increasing)
        self._max_cache_bytes = max(0, int(max_cache_bytes))
        self._cache_bytes = 0
        era_dtype = frame[era_col].dtype
        self._era_index_dtype: np.dtype[Any] | None = era_dtype if isinstance(era_dtype, np.dtype) else None
        raw_groups: list[tuple[object, np.ndarray, slice | None]] = []
        for era, positions in frame.groupby(era_col, sort=False, observed=True).indices.items():
            pos = np.asarray(positions, dtype=np.intp)
            n_pos = int(pos.size)
            if n_pos == 0:
                continue
            is_slice = int(pos[-1] - pos[0] + 1) == n_pos and bool(np.all(pos[1:] == pos[:-1] + 1))
            slc = slice(int(pos[0]), int(pos[-1]) + 1) if is_slice else None
            raw_groups.append((era, pos, slc))
        self._sorted_by_int = False
        if raw_groups:
            raw_eras = [item[0] for item in raw_groups]
            if (
                era_dtype == np.dtype("object")
                or isinstance(era_dtype, (pd.StringDtype, pd.CategoricalDtype))
                or pd.api.types.is_string_dtype(era_dtype)
            ):
                try:
                    int_keys = [int(cast(Any, era)) for era in raw_eras]
                except (TypeError, ValueError):
                    order_idx = sorted(range(len(raw_eras)), key=lambda idx: cast(Any, raw_eras[idx]))
                else:
                    self._sorted_by_int = True
                    order_idx = sorted(range(len(raw_eras)), key=int_keys.__getitem__)
            else:
                order_idx = sorted(range(len(raw_eras)), key=lambda idx: cast(Any, raw_eras[idx]))
            raw_groups = [raw_groups[idx] for idx in order_idx]
        self.groups: list[tuple[object, np.ndarray, slice | None]] = raw_groups
        self.era_index: pd.Index = pd.Index(
            [item[0] for item in raw_groups],
            dtype=self._era_index_dtype,
            name=era_col,
        )
        self._cols: dict[str, tuple[object, np.ndarray, np.ndarray, bool]] = {}
        # Maps (kind, col_key, era_idx, is_masked) -> (mask_key, array).
        # At most 1 unmasked slot and 1 masked slot per (kind, col_key, era_idx), capped globally by _max_cache_bytes.
        self._transforms: dict[tuple[int, str, int, bool], tuple[bytes | None, np.ndarray]] = {}

    def _invalidate_col_transforms(self, key: str) -> None:
        stale = [slot for slot in self._transforms if slot[1] == key]
        for slot in stale:
            m_key, evicted = self._transforms.pop(slot)
            self._cache_bytes -= int(evicted.nbytes) + (len(m_key) if m_key is not None else 0)

    def register(self, key: str, series: pd.Series) -> None:
        raw_ref: object = getattr(series, "_values", series)
        entry = self._cols.get(key)
        if entry is not None and entry[0] is raw_ref:
            return
        if entry is not None:
            self._invalidate_col_transforms(key)
        arr = _column_float64(series)
        valid = ~np.isnan(arr)
        self._cols[key] = (raw_ref, arr, valid, bool(valid.all()))

    def _resolve_col(
        self,
        frame: pd.DataFrame,
        col_name: str,
        overrides: Mapping[str, str] | None = None,
    ) -> tuple[str, np.ndarray, np.ndarray, bool]:
        if overrides is not None and col_name in overrides:
            key = overrides[col_name]
            source_frame = frame
        elif frame is self._base_frame:
            key = f"base:{col_name}"
            source_frame = frame
        elif overrides is not None:
            key = f"base:{col_name}"
            source_frame = self._base_frame
        else:
            key = f"frame:{id(frame)}:{col_name}"
            source_frame = frame
        series = source_frame[col_name]
        raw_ref: object = getattr(series, "_values", series)
        entry = self._cols.get(key)
        if entry is not None and entry[0] is raw_ref:
            return key, entry[1], entry[2], entry[3]
        if entry is not None:
            self._invalidate_col_transforms(key)
        arr = _column_float64(series)
        valid = ~np.isnan(arr)
        all_valid = bool(valid.all())
        self._cols[key] = (raw_ref, arr, valid, all_valid)
        return key, arr, valid, all_valid

    def _store_transform(
        self,
        slot: tuple[int, str, int, bool],
        mask_key: bytes | None,
        arr: np.ndarray,
    ) -> np.ndarray:
        entry_bytes = int(arr.nbytes) + (len(mask_key) if mask_key is not None else 0)
        if entry_bytes > self._max_cache_bytes:
            return arr
        old = self._transforms.pop(slot, None)
        if old is not None:
            self._cache_bytes -= int(old[1].nbytes) + (len(old[0]) if old[0] is not None else 0)
        while self._cache_bytes + entry_bytes > self._max_cache_bytes and self._transforms:
            oldest_key = next(iter(self._transforms))
            ev_mask, evicted = self._transforms.pop(oldest_key)
            self._cache_bytes -= int(evicted.nbytes) + (len(ev_mask) if ev_mask is not None else 0)
        self._transforms[slot] = (mask_key, arr)
        self._cache_bytes += entry_bytes
        return arr

    def get_gauss(self, key: str, era_idx: int, mask_key: bytes | None, values: np.ndarray) -> np.ndarray:
        slot = (_CACHE_KIND_GAUSS, key, era_idx, mask_key is not None)
        cached = self._transforms.get(slot)
        if cached is not None and cached[0] == mask_key:
            return cached[1]
        arr = gaussianize_centered_rank_vector(values)
        return self._store_transform(slot, mask_key, arr)

    def get_pow15(self, key: str, era_idx: int, mask_key: bytes | None, values: np.ndarray) -> np.ndarray:
        slot = (_CACHE_KIND_POW15, key, era_idx, mask_key is not None)
        cached = self._transforms.get(slot)
        if cached is not None and cached[0] == mask_key:
            return cached[1]
        gauss = self.get_gauss(key, era_idx, mask_key, values)
        arr = signed_power_1p5(gauss)
        return self._store_transform(slot, mask_key, arr)

    def get_target_corr(self, key: str, era_idx: int, mask_key: bytes | None, values: np.ndarray) -> np.ndarray:
        slot = (_CACHE_KIND_TARGET_CORR, key, era_idx, mask_key is not None)
        cached = self._transforms.get(slot)
        if cached is not None and cached[0] == mask_key:
            return cached[1]
        arr = center_target_for_corr(values, target_pow15=True)
        return self._store_transform(slot, mask_key, arr)

    def get_target_mmc(self, key: str, era_idx: int, mask_key: bytes | None, values: np.ndarray) -> np.ndarray:
        slot = (_CACHE_KIND_TARGET_MMC, key, era_idx, mask_key is not None)
        cached = self._transforms.get(slot)
        if cached is not None and cached[0] == mask_key:
            return cached[1]
        arr = center_target_for_mmc_like(values)
        return self._store_transform(slot, mask_key, arr)

    def _build_frame(
        self,
        pred_cols: Sequence[str],
        series_list: list[pd.Series],
        *,
        all_groups_emitted: bool = False,
    ) -> pd.DataFrame:
        if not series_list:
            return pd.DataFrame()
        if len(series_list) == 1:
            s = series_list[0]
            if s.empty:
                return pd.DataFrame({pred_cols[0]: s})
            frame = pd.DataFrame({pred_cols[0]: s.to_numpy(copy=False)}, index=s.index)
            if all_groups_emitted or self._sorted_by_int:
                return frame
            return cast(pd.DataFrame, _sort_era_index(frame))
        return cast(pd.DataFrame, _sort_era_index(pd.concat(series_list, axis=1)))

    def per_era_corr(
        self,
        frame: pd.DataFrame,
        pred_cols: Sequence[str],
        target_col: str,
        *,
        pred_prefix: str | None = None,
        target_prefix: str | None = None,
        overrides: Mapping[str, str] | None = None,
    ) -> pd.DataFrame:
        _ = pred_prefix, target_prefix
        t_key, t_arr, t_valid, t_all = self._resolve_col(frame, target_col, overrides)
        per_col: list[pd.Series] = []
        n_groups = len(self.groups)
        for pred_col in pred_cols:
            p_key, p_arr, p_valid, p_all = self._resolve_col(frame, pred_col, overrides)
            all_valid = p_all and t_all
            valid = p_valid if all_valid else (p_valid & t_valid)
            if not all_valid and not bool(valid.any()):
                per_col.append(pd.Series(dtype="float64", name=pred_col))
                continue
            eras_out: list[object] = []
            scores_out: list[float] = []
            for era_idx, (era, pos, slc) in enumerate(self.groups):
                if all_valid:
                    p_chunk = p_arr[slc] if slc is not None else p_arr[pos]
                    t_chunk = t_arr[slc] if slc is not None else t_arr[pos]
                    mask_key: bytes | None = None
                else:
                    v = valid[slc] if slc is not None else valid[pos]
                    if not bool(v.any()):
                        continue
                    if bool(v.all()):
                        p_chunk = p_arr[slc] if slc is not None else p_arr[pos]
                        t_chunk = t_arr[slc] if slc is not None else t_arr[pos]
                        mask_key = None
                    else:
                        sub_pos = pos[v]
                        p_chunk = p_arr[sub_pos]
                        t_chunk = t_arr[sub_pos]
                        mask_key = v.tobytes()
                eras_out.append(era)
                if t_chunk.size < 2 or not bool(np.isfinite(t_chunk).all()):
                    scores_out.append(float("nan"))
                    continue
                p_pow = self.get_pow15(p_key, era_idx, mask_key, p_chunk)
                t_trans = self.get_target_corr(t_key, era_idx, mask_key, t_chunk)
                scores_out.append(pearson_corr_1d(p_pow, t_trans))
            if not eras_out:
                per_col.append(pd.Series(dtype="float64", name=pred_col))
            else:
                idx = (
                    self.era_index
                    if len(eras_out) == n_groups
                    else pd.Index(eras_out, dtype=self._era_index_dtype, name=self.era_col)
                )
                per_col.append(pd.Series(np.asarray(scores_out, dtype=np.float64), index=idx, name=pred_col))
        all_emitted = len(per_col) == 1 and len(per_col[0]) == n_groups
        return self._build_frame(pred_cols, per_col, all_groups_emitted=all_emitted)

    def per_era_cwmm(
        self,
        frame: pd.DataFrame,
        pred_cols: Sequence[str],
        reference_col: str,
        *,
        pred_prefix: str | None = None,
        ref_prefix: str | None = None,
        overrides: Mapping[str, str] | None = None,
    ) -> pd.DataFrame:
        _ = pred_prefix, ref_prefix
        r_key, r_arr, r_valid, r_all = self._resolve_col(frame, reference_col, overrides)
        per_col: list[pd.Series] = []
        n_groups = len(self.groups)
        for pred_col in pred_cols:
            p_key, p_arr, p_valid, p_all = self._resolve_col(frame, pred_col, overrides)
            all_valid = p_all and r_all
            valid = p_valid if all_valid else (p_valid & r_valid)
            if not all_valid and not bool(valid.any()):
                per_col.append(pd.Series(dtype="float64", name=pred_col))
                continue
            eras_out: list[object] = []
            scores_out: list[float] = []
            for era_idx, (era, pos, slc) in enumerate(self.groups):
                if all_valid:
                    p_chunk = p_arr[slc] if slc is not None else p_arr[pos]
                    r_chunk = r_arr[slc] if slc is not None else r_arr[pos]
                    mask_key: bytes | None = None
                else:
                    v = valid[slc] if slc is not None else valid[pos]
                    if not bool(v.any()):
                        continue
                    if bool(v.all()):
                        p_chunk = p_arr[slc] if slc is not None else p_arr[pos]
                        r_chunk = r_arr[slc] if slc is not None else r_arr[pos]
                        mask_key = None
                    else:
                        sub_pos = pos[v]
                        p_chunk = p_arr[sub_pos]
                        r_chunk = r_arr[sub_pos]
                        mask_key = v.tobytes()
                eras_out.append(era)
                p_pow = self.get_pow15(p_key, era_idx, mask_key, p_chunk)
                scores_out.append(pearson_corr_1d(p_pow, r_chunk))
            if not eras_out:
                per_col.append(pd.Series(dtype="float64", name=pred_col))
            else:
                idx = (
                    self.era_index
                    if len(eras_out) == n_groups
                    else pd.Index(eras_out, dtype=self._era_index_dtype, name=self.era_col)
                )
                per_col.append(pd.Series(np.asarray(scores_out, dtype=np.float64), index=idx, name=pred_col))
        all_emitted = len(per_col) == 1 and len(per_col[0]) == n_groups
        return self._build_frame(pred_cols, per_col, all_groups_emitted=all_emitted)

    def per_era_contribution(
        self,
        frame: pd.DataFrame,
        pred_cols: Sequence[str],
        ref_col: str,
        target_col: str,
        *,
        pred_prefix: str | None = None,
        ref_prefix: str | None = None,
        target_prefix: str | None = None,
        overrides: Mapping[str, str] | None = None,
    ) -> pd.DataFrame:
        _ = pred_prefix, ref_prefix, target_prefix
        r_key, r_arr, r_valid, r_all = self._resolve_col(frame, ref_col, overrides)
        t_key, t_arr, t_valid, t_all = self._resolve_col(frame, target_col, overrides)
        per_col: list[pd.Series] = []
        n_groups = len(self.groups)
        for pred_col in pred_cols:
            p_key, p_arr, p_valid, p_all = self._resolve_col(frame, pred_col, overrides)
            all_valid = p_all and r_all and t_all
            valid = p_valid if all_valid else (p_valid & r_valid & t_valid)
            if not all_valid and not bool(valid.any()):
                per_col.append(pd.Series(dtype="float64", name=pred_col))
                continue
            eras_out: list[object] = []
            scores_out: list[float] = []
            for era_idx, (era, pos, slc) in enumerate(self.groups):
                if all_valid:
                    p_chunk = p_arr[slc] if slc is not None else p_arr[pos]
                    r_chunk = r_arr[slc] if slc is not None else r_arr[pos]
                    t_chunk = t_arr[slc] if slc is not None else t_arr[pos]
                    mask_key: bytes | None = None
                else:
                    v = valid[slc] if slc is not None else valid[pos]
                    if not bool(v.any()):
                        continue
                    if bool(v.all()):
                        p_chunk = p_arr[slc] if slc is not None else p_arr[pos]
                        r_chunk = r_arr[slc] if slc is not None else r_arr[pos]
                        t_chunk = t_arr[slc] if slc is not None else t_arr[pos]
                        mask_key = None
                    else:
                        sub_pos = pos[v]
                        p_chunk = p_arr[sub_pos]
                        r_chunk = r_arr[sub_pos]
                        t_chunk = t_arr[sub_pos]
                        mask_key = v.tobytes()
                eras_out.append(era)
                p_gauss = self.get_gauss(p_key, era_idx, mask_key, p_chunk)
                r_gauss = self.get_gauss(r_key, era_idx, mask_key, r_chunk)
                t_mmc = self.get_target_mmc(t_key, era_idx, mask_key, t_chunk)
                scores_out.append(correlation_contribution_from_gauss_1d(p_gauss, r_gauss, t_mmc))
            if not eras_out:
                per_col.append(pd.Series(dtype="float64", name=pred_col))
            else:
                idx = (
                    self.era_index
                    if len(eras_out) == n_groups
                    else pd.Index(eras_out, dtype=self._era_index_dtype, name=self.era_col)
                )
                per_col.append(pd.Series(np.asarray(scores_out, dtype=np.float64), index=idx, name=pred_col))
        all_emitted = len(per_col) == 1 and len(per_col[0]) == n_groups
        return self._build_frame(pred_cols, per_col, all_groups_emitted=all_emitted)


def _single_prediction_per_era(
    *,
    frame: pd.DataFrame,
    pred_col: str,
    required_cols: Sequence[str],
    era_col: str,
    scorer: Callable[[pd.DataFrame, str], pd.Series],
) -> pd.Series:
    """Compute per-era scores for one prediction column with column-local NaN filtering."""
    filtered = frame.dropna(subset=[pred_col, *required_cols])
    if filtered.empty:
        return pd.Series(dtype="float64", name=pred_col)

    def _score(group: pd.DataFrame) -> float:
        scores = scorer(group, pred_col)
        if pred_col in scores.index:
            return float(scores[pred_col])
        if len(scores.index) == 1:
            return float(scores.iloc[0])
        raise TrainingMetricsError("training_metrics_unexpected_per_era_type")

    per_era = _groupby_apply_per_era(filtered, era_col=era_col, fn=_score)
    if not isinstance(per_era, pd.Series):
        raise TrainingMetricsError("training_metrics_unexpected_per_era_type")
    result = cast(pd.Series, _sort_era_index(per_era.astype("float64", copy=False)))
    result.name = pred_col
    return result


def per_era_corr(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    target_col: str,
    era_col: str = "era",
) -> pd.DataFrame:
    """Compute per-era Numerai correlation for one or more prediction columns."""
    _, numerai_corr = _load_scoring_functions()
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    if not _is_native_numerai_tools_callable(numerai_corr):
        fallback_per_col: list[pd.Series] = []
        for pred_col in resolved_pred_cols:
            fallback_per_col.append(
                _single_prediction_per_era(
                    frame=df,
                    pred_col=pred_col,
                    required_cols=(target_col,),
                    era_col=era_col,
                    scorer=lambda group, col: numerai_corr(group[[col]], group[target_col]),
                )
            )
        if not fallback_per_col:
            return pd.DataFrame()
        return cast(pd.DataFrame, _sort_era_index(pd.concat(fallback_per_col, axis=1)))

    per_col: list[pd.Series] = []
    for pred_col in resolved_pred_cols:
        per_col.append(
            _single_prediction_metric_per_era(
                frame=df,
                pred_col=pred_col,
                required_cols=(target_col,),
                era_col=era_col,
                scorer=lambda pred, extra: float(numerai_corr_matrix_vs_target(pred.reshape(-1, 1), extra[:, 0])[0]),
            )
        )
    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


def per_era_cwmm(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    reference_col: str,
    era_col: str = "era",
) -> pd.DataFrame:
    """Compute per-era CWMM-style correlation against a raw reference series."""
    transform_predictions, pearson_correlation = _load_prediction_corr_functions()
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    if not _is_native_numerai_tools_callable(pearson_correlation):
        fallback_per_col: list[pd.Series] = []
        for pred_col in resolved_pred_cols:
            fallback_per_col.append(
                _single_prediction_per_era(
                    frame=df,
                    pred_col=pred_col,
                    required_cols=(reference_col,),
                    era_col=era_col,
                    scorer=lambda group, col: _prediction_reference_corr(
                        predictions=group[[col]],
                        reference=group[reference_col],
                        transform_predictions=transform_predictions,
                        pearson_correlation=pearson_correlation,
                    ),
                )
            )
        if not fallback_per_col:
            return pd.DataFrame()
        return cast(pd.DataFrame, _sort_era_index(pd.concat(fallback_per_col, axis=1)))

    per_col: list[pd.Series] = []
    for pred_col in resolved_pred_cols:
        per_col.append(
            _single_prediction_metric_per_era(
                frame=df,
                pred_col=pred_col,
                required_cols=(reference_col,),
                era_col=era_col,
                scorer=lambda pred, extra: float(cwmm_matrix_vs_reference(pred.reshape(-1, 1), extra[:, 0])[0]),
            )
        )
    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


def per_era_reference_corr(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    reference_col: str,
    era_col: str = "era",
) -> pd.DataFrame:
    """Compute per-era Numerai correlation between predictions and a reference series."""
    _, numerai_corr = _load_scoring_functions()
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    if not _is_native_numerai_tools_callable(numerai_corr):
        fallback_per_col: list[pd.Series] = []
        for pred_col in resolved_pred_cols:
            fallback_per_col.append(
                _single_prediction_per_era(
                    frame=df,
                    pred_col=pred_col,
                    required_cols=(reference_col,),
                    era_col=era_col,
                    scorer=lambda group, col: numerai_corr(group[[col]], group[reference_col]),
                )
            )
        if not fallback_per_col:
            return pd.DataFrame()
        return cast(pd.DataFrame, _sort_era_index(pd.concat(fallback_per_col, axis=1)))

    per_col: list[pd.Series] = []
    for pred_col in resolved_pred_cols:
        per_col.append(
            _single_prediction_metric_per_era(
                frame=df,
                pred_col=pred_col,
                required_cols=(reference_col,),
                era_col=era_col,
                scorer=lambda pred, extra: float(numerai_corr_matrix_vs_target(pred.reshape(-1, 1), extra[:, 0])[0]),
            )
        )
    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


def _prediction_reference_corr(
    *,
    predictions: pd.DataFrame,
    reference: pd.Series,
    transform_predictions: Callable[..., pd.DataFrame],
    pearson_correlation: Callable[..., float],
) -> pd.Series:
    transformed_predictions = transform_predictions(predictions)
    scores = transformed_predictions.apply(lambda submission: pearson_correlation(reference, submission))
    return cast(pd.Series, scores)


def per_era_bmc(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    benchmark_col: str,
    target_col: str,
    era_col: str = "era",
) -> pd.DataFrame:
    """Compute per-era benchmark contribution scores."""
    correlation_contribution, _ = _load_scoring_functions()
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    if not _is_native_numerai_tools_callable(correlation_contribution):
        fallback_per_col: list[pd.Series] = []
        for pred_col in resolved_pred_cols:
            fallback_per_col.append(
                _single_prediction_per_era(
                    frame=df,
                    pred_col=pred_col,
                    required_cols=(benchmark_col, target_col),
                    era_col=era_col,
                    scorer=lambda group, col: correlation_contribution(
                        group[[col]],
                        group[benchmark_col],
                        group[target_col],
                    ),
                )
            )
        if not fallback_per_col:
            return pd.DataFrame()
        return cast(pd.DataFrame, _sort_era_index(pd.concat(fallback_per_col, axis=1)))

    per_col: list[pd.Series] = []
    for pred_col in resolved_pred_cols:
        per_col.append(
            _single_prediction_metric_per_era(
                frame=df,
                pred_col=pred_col,
                required_cols=(benchmark_col, target_col),
                era_col=era_col,
                scorer=lambda pred, extra: float(
                    correlation_contribution_matrix(pred.reshape(-1, 1), extra[:, 0], extra[:, 1])[0]
                ),
            )
        )
    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


def per_era_mmc(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    meta_model_col: str,
    target_col: str,
    era_col: str = "era",
) -> pd.DataFrame:
    """Compute per-era meta model contribution scores."""
    correlation_contribution, _ = _load_scoring_functions()
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    if not _is_native_numerai_tools_callable(correlation_contribution):
        fallback_per_col: list[pd.Series] = []
        for pred_col in resolved_pred_cols:
            fallback_per_col.append(
                _single_prediction_per_era(
                    frame=df,
                    pred_col=pred_col,
                    required_cols=(meta_model_col, target_col),
                    era_col=era_col,
                    scorer=lambda group, col: correlation_contribution(
                        group[[col]],
                        group[meta_model_col],
                        group[target_col],
                    ),
                )
            )
        if not fallback_per_col:
            return pd.DataFrame()
        return cast(pd.DataFrame, _sort_era_index(pd.concat(fallback_per_col, axis=1)))

    per_col: list[pd.Series] = []
    for pred_col in resolved_pred_cols:
        per_col.append(
            _single_prediction_metric_per_era(
                frame=df,
                pred_col=pred_col,
                required_cols=(meta_model_col, target_col),
                era_col=era_col,
                scorer=lambda pred, extra: float(
                    correlation_contribution_matrix(pred.reshape(-1, 1), extra[:, 0], extra[:, 1])[0]
                ),
            )
        )
    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


def per_era_fnc(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    feature_cols: Sequence[str],
    target_col: str,
    era_col: str = "era",
) -> pd.DataFrame:
    """Compute per-era feature neutral correlation for one or more prediction columns."""
    feature_neutral_corr = _load_feature_neutral_corr()
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    resolved_feature_cols = [str(col) for col in feature_cols]
    if not resolved_feature_cols:
        raise TrainingDataError("training_fnc_feature_cols_empty")
    if not resolved_pred_cols:
        return pd.DataFrame()
    if not _is_native_numerai_tools_callable(feature_neutral_corr):
        per_col: list[pd.Series] = []
        required_cols = [target_col, *resolved_feature_cols]
        for pred_col in resolved_pred_cols:
            per_col.append(
                _single_prediction_per_era(
                    frame=df,
                    pred_col=pred_col,
                    required_cols=required_cols,
                    era_col=era_col,
                    scorer=lambda group, col: feature_neutral_corr(
                        group[[col]],
                        group[resolved_feature_cols],
                        group[target_col],
                    ),
                ),
            )
        return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))
    return per_era_fnc_targets(
        df,
        resolved_pred_cols,
        resolved_feature_cols,
        [target_col],
        era_col=era_col,
    )[target_col]


# --------------------------------------------------------------------------- #
# Feature-neutral correlation with per-population reuse
# --------------------------------------------------------------------------- #


def _column_float64(series: pd.Series) -> np.ndarray:
    if isinstance(series.dtype, np.dtype) and np.issubdtype(series.dtype, np.number):
        return series.to_numpy(dtype=np.float64, copy=False)
    return series.to_numpy(dtype=np.float64, na_value=np.nan)


def _column_raw_numeric(series: pd.Series) -> np.ndarray:
    if isinstance(series.dtype, np.dtype) and np.issubdtype(series.dtype, np.number):
        return series.to_numpy(copy=False)
    return series.to_numpy(dtype=np.float64, na_value=np.nan)


def _column_raw_target(series: pd.Series) -> np.ndarray:
    if isinstance(series.dtype, np.dtype) and np.issubdtype(series.dtype, np.floating):
        return series.to_numpy(copy=False)
    if isinstance(series.dtype, pd.Float32Dtype):
        return series.to_numpy(dtype=np.float32, na_value=np.nan)
    return _column_float64(series)


def _score_fnc_era(
    *,
    era: object,
    feat_era: np.ndarray,
    feature_valid: np.ndarray,
    era_preds: dict[str, np.ndarray],
    era_targets: dict[str, np.ndarray],
    era_target_valid: dict[str, np.ndarray],
    pred_cols: Sequence[str],
    target_cols: Sequence[str],
    scores: dict[str, dict[str, dict[object, float]]],
    features_all_finite: bool = False,
    era_cache: _ClassicEraCache | None = None,
    era_idx: int = -1,
    can_reuse_pred_gauss: bool = False,
) -> None:
    """Group `(pred, target)` pairs by eligibility mask and stream one `DesignProjector` at a time."""
    n_era, n_feat = feat_era.shape
    mask_groups: dict[bytes | None, tuple[np.ndarray | None, dict[str, list[str]]]] = {}
    for pred in pred_cols:
        pred_era = era_preds[pred]
        valid = feature_valid & ~np.isnan(pred_era)
        for target in target_cols:
            eligible = valid & era_target_valid[target]
            count = int(eligible.sum())
            if count <= n_feat + 1:
                scores[target][pred][era] = float("nan")
                continue
            all_eligible = count == n_era
            pred_elig = pred_era if all_eligible else pred_era[eligible]
            if not bool(np.isfinite(pred_elig).all()) or float(pred_elig.min()) == float(pred_elig.max()):
                scores[target][pred][era] = float("nan")
                continue
            key: bytes | None = None if all_eligible else eligible.tobytes()
            group = mask_groups.get(key)
            if group is None:
                group = (None if all_eligible else eligible, {})
                mask_groups[key] = group
            group[1].setdefault(pred, []).append(target)

    for eligible_mask, pred_targets in mask_groups.values():
        all_eligible = eligible_mask is None
        feat_elig = feat_era if all_eligible else np.asfortranarray(feat_era[eligible_mask])
        known_finite = features_all_finite and all_eligible
        if not known_finite and not bool(np.isfinite(feat_elig).all()):
            for pred, targets_for_pred in pred_targets.items():
                for target in targets_for_pred:
                    scores[target][pred][era] = float("nan")
            continue
        projector = DesignProjector(feat_elig)
        for pred, targets_for_pred in pred_targets.items():
            pred_era = era_preds[pred]
            pred_elig = pred_era if all_eligible else pred_era[eligible_mask]
            pre_gauss: np.ndarray | None = None
            if all_eligible and can_reuse_pred_gauss and era_cache is not None and era_idx >= 0:
                pre_gauss = era_cache.get_gauss(f"base:{pred}", era_idx, None, pred_elig)[:, None]
            normalized = neutralize_and_normalize_for_fnc(
                pred_elig,
                feat_elig,
                projector=projector,
                precomputed_pred_gauss=pre_gauss,
                features_all_finite=known_finite,
            )
            if not bool(np.isfinite(normalized).all()):
                for target in targets_for_pred:
                    scores[target][pred][era] = float("nan")
                continue
            transformed_pred = transform_predictions_for_corr(normalized)
            transformed_pred_1d = transformed_pred[:, 0]
            for target in targets_for_pred:
                target_era = era_targets[target]
                target_elig = target_era if all_eligible else target_era[eligible_mask]
                if not bool(np.isfinite(target_elig).all()):
                    scores[target][pred][era] = float("nan")
                    continue
                target_trans = center_target_for_corr(target_elig, target_pow15=True)
                scores[target][pred][era] = pearson_corr_1d(transformed_pred_1d, target_trans)
        del projector
        if not all_eligible:
            del feat_elig


def per_era_fnc_targets(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    era_col: str = "era",
) -> dict[str, pd.DataFrame]:
    """Reuse official neutralization only across targets with identical eligible rows.

    The cache lasts one era and mask group. Target-dependent missing rows
    change ranking and the least-squares projection, so they must never share it.
    """
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    resolved_feature_cols = [str(col) for col in feature_cols]
    if not resolved_feature_cols:
        raise TrainingDataError("training_fnc_feature_cols_empty")
    scores: dict[str, dict[str, dict[object, float]]] = {
        target: {pred: {} for pred in resolved_pred_cols} for target in target_cols
    }
    if df.empty or not resolved_pred_cols or not target_cols:
        frames: dict[str, pd.DataFrame] = {}
        for target, values in scores.items():
            frame = pd.DataFrame({pred: pd.Series(eras, dtype="float64") for pred, eras in values.items()})
            frame.index.name = era_col
            frames[target] = cast(pd.DataFrame, _sort_era_index(frame))
        return frames

    n_feat = len(resolved_feature_cols)
    feature_raw = [_column_raw_numeric(df[col]) for col in resolved_feature_cols]
    pred_arrays = {pred: _column_float64(df[pred]) for pred in resolved_pred_cols}
    target_arrays = {target: _column_raw_target(df[target]) for target in target_cols}
    index_monotonic = bool(df.index.is_monotonic_increasing)

    # Index only the current era to keep extra float64 feature allocation bounded to one era.
    for era, positions in df.groupby(era_col, sort=False, observed=True).indices.items():
        pos = np.asarray(positions, dtype=np.intp)
        n_era = int(pos.size)
        if n_era == 0:
            continue
        if not index_monotonic and n_era > 1:
            pos = pos[df.index.take(pos).argsort(kind="mergesort")]
        is_slice = int(pos[-1] - pos[0] + 1) == n_era and bool(np.all(pos[1:] == pos[:-1] + 1))
        slc = slice(int(pos[0]), int(pos[-1]) + 1) if is_slice else None

        feat_era = np.empty((n_era, n_feat), dtype=np.float64, order="F")
        for col_idx, raw_col in enumerate(feature_raw):
            feat_era[:, col_idx] = raw_col[slc] if slc is not None else raw_col[pos]
        feature_valid = ~np.isnan(feat_era).any(axis=1)
        era_preds = {pred: (arr[slc] if slc is not None else arr[pos]) for pred, arr in pred_arrays.items()}
        era_targets = {target: (arr[slc] if slc is not None else arr[pos]) for target, arr in target_arrays.items()}
        era_target_valid = {target: ~np.isnan(arr) for target, arr in era_targets.items()}

        _score_fnc_era(
            era=era,
            feat_era=feat_era,
            feature_valid=feature_valid,
            era_preds=era_preds,
            era_targets=era_targets,
            era_target_valid=era_target_valid,
            pred_cols=resolved_pred_cols,
            target_cols=target_cols,
            scores=scores,
        )
    frames = {}
    for target, values in scores.items():
        frame = pd.DataFrame({pred: pd.Series(eras, dtype="float64") for pred, eras in values.items()})
        frame.index.name = era_col
        frames[target] = cast(pd.DataFrame, _sort_era_index(frame))
    return frames


def _per_era_fnc_targets_aligned(
    predictions: pd.DataFrame,
    feature_frame: pd.DataFrame | None,
    feat_pos: np.ndarray,
    pred_cols: Sequence[str],
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    era_col: str = "era",
    *,
    feature_raw: Sequence[np.ndarray] | None = None,
    era_cache: _ClassicEraCache | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute per_era_fnc_targets using a precomputed 1-to-1 row alignment without copying 150+ feature columns."""
    scores: dict[str, dict[str, dict[object, float]]] = {
        target: {pred: {} for pred in pred_cols} for target in target_cols
    }
    if predictions.empty or not pred_cols or not target_cols:
        frames: dict[str, pd.DataFrame] = {}
        for target, values in scores.items():
            frame = pd.DataFrame({pred: pd.Series(eras, dtype="float64") for pred, eras in values.items()})
            frame.index.name = era_col
            frames[target] = cast(pd.DataFrame, _sort_era_index(frame))
        return frames

    n_feat = len(feature_cols)
    if feature_raw is None:
        assert feature_frame is not None
        resolved_feature_raw: Sequence[np.ndarray] = [_column_raw_numeric(feature_frame[col]) for col in feature_cols]
    else:
        resolved_feature_raw = feature_raw
    feat_col_idx = {col: idx for idx, col in enumerate(feature_cols)}
    pred_arrays: dict[str, np.ndarray] = {}
    has_pred_feature_collision = False
    for pred in pred_cols:
        if pred in feat_col_idx:
            has_pred_feature_collision = True
            pred_arrays[pred] = np.asarray(resolved_feature_raw[feat_col_idx[pred]][feat_pos], dtype=np.float64)
        else:
            pred_arrays[pred] = _column_float64(predictions[pred])
    if has_pred_feature_collision:
        era_cache = None
    target_arrays = {target: _column_raw_target(predictions[target]) for target in target_cols}
    index_monotonic = bool(predictions.index.is_monotonic_increasing)
    can_use_numba_gather = all(
        raw_col.dtype == np.float32 and raw_col.flags.c_contiguous for raw_col in resolved_feature_raw
    )

    if era_cache is not None:
        era_iter: list[tuple[int, object, np.ndarray]] = [
            (era_idx, era, pos) for era_idx, (era, pos, _) in enumerate(era_cache.groups)
        ]
    else:
        era_iter = [
            (-1, era, np.asarray(positions, dtype=np.intp))
            for era, positions in predictions.groupby(era_col, sort=False, observed=True).indices.items()
        ]

    feat_buf: np.ndarray | None = None
    for era_idx, era, pos in era_iter:
        n_era = int(pos.size)
        if n_era == 0:
            continue
        if not index_monotonic and n_era > 1:
            pos = pos[predictions.index.take(pos).argsort(kind="mergesort")]
        f_pos = feat_pos[pos]
        if feat_buf is not None and feat_buf.shape[0] == n_era:
            feat_era = feat_buf
        else:
            feat_era = np.empty((n_era, n_feat), dtype=np.float64, order="F")
            feat_buf = feat_era
        if can_use_numba_gather and n_era >= 1024:
            f_pos_i64 = np.ascontiguousarray(f_pos, dtype=np.int64)
            feature_valid = np.ones(n_era, dtype=np.bool_)
            features_all_finite = True
            for col_idx, raw_col in enumerate(resolved_feature_raw):
                if not gather_f32_col_to_f64(raw_col, f_pos_i64, feat_era[:, col_idx], feature_valid, True):
                    features_all_finite = False
        else:
            for col_idx, raw_col in enumerate(resolved_feature_raw):
                feat_era[:, col_idx] = raw_col[f_pos]
            feature_valid = ~np.isnan(feat_era).any(axis=1)
            features_all_finite = False
        era_preds = {pred: arr[pos] for pred, arr in pred_arrays.items()}
        era_targets = {target: arr[pos] for target, arr in target_arrays.items()}
        era_target_valid = {target: ~np.isnan(arr) for target, arr in era_targets.items()}

        _score_fnc_era(
            era=era,
            feat_era=feat_era,
            feature_valid=feature_valid,
            era_preds=era_preds,
            era_targets=era_targets,
            era_target_valid=era_target_valid,
            pred_cols=pred_cols,
            target_cols=target_cols,
            scores=scores,
            features_all_finite=features_all_finite,
            era_cache=era_cache,
            era_idx=era_idx,
            can_reuse_pred_gauss=index_monotonic,
        )
    frames = {}
    for target, values in scores.items():
        frame = pd.DataFrame({pred: pd.Series(eras, dtype="float64") for pred, eras in values.items()})
        frame.index.name = era_col
        frames[target] = cast(pd.DataFrame, _sort_era_index(frame))
    return frames


def per_era_feature_exposure(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    feature_cols: Sequence[str],
    era_col: str = "era",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute local rank-based RMS and max feature exposure diagnostics.

    This helper is kept for research/debugging workflows. It is not the
    Numerai-style max feature correlation metric.
    """
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    resolved_feature_cols = [str(col) for col in feature_cols]
    if not resolved_feature_cols:
        raise TrainingDataError("training_feature_exposure_feature_cols_empty")

    rms_series: list[pd.Series] = []
    max_series: list[pd.Series] = []
    required_cols = resolved_feature_cols
    for pred_col in resolved_pred_cols:
        subset = df[[era_col, pred_col, *required_cols]].dropna(subset=[pred_col, *required_cols])
        if subset.empty:
            rms_series.append(pd.Series(dtype="float64", name=pred_col))
            max_series.append(pd.Series(dtype="float64", name=pred_col))
            continue

        sorted_subset = _sort_frame_by_era_stable(subset, era_col=era_col)
        era_values, starts, stops = _era_group_slices(sorted_subset[era_col].to_numpy(copy=False))
        values = sorted_subset[[pred_col, *required_cols]].to_numpy(dtype=np.float64, copy=False)
        rms_out = np.empty(len(era_values), dtype=np.float64)
        max_out = np.empty(len(era_values), dtype=np.float64)
        for idx, (start, stop) in enumerate(zip(starts, stops)):
            chunk = values[start:stop]
            rms_val, max_val = feature_exposure_matrices(chunk[:, :1], chunk[:, 1:])
            rms_out[idx] = rms_val[0]
            max_out[idx] = max_val[0]

        rms_result = pd.Series(rms_out, index=pd.Index(era_values, name=era_col), name=pred_col, dtype="float64")
        max_result = pd.Series(max_out, index=pd.Index(era_values, name=era_col), name=pred_col, dtype="float64")
        rms_series.append(cast(pd.Series, _sort_era_index(rms_result)))
        max_series.append(cast(pd.Series, _sort_era_index(max_result)))

    if not rms_series:
        return pd.DataFrame(), pd.DataFrame()
    return (
        cast(pd.DataFrame, _sort_era_index(pd.concat(rms_series, axis=1))),
        cast(pd.DataFrame, _sort_era_index(pd.concat(max_series, axis=1))),
    )


def per_era_max_feature_correlation(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    feature_cols: Sequence[str],
    era_col: str = "era",
) -> pd.DataFrame:
    """Compute per-era max absolute Pearson feature correlation."""
    max_feature_correlation = _load_max_feature_correlation()
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    resolved_feature_cols = [str(col) for col in feature_cols]
    if not resolved_feature_cols:
        raise TrainingDataError("training_max_feature_correlation_feature_cols_empty")

    per_col: list[pd.Series] = []
    for pred_col in resolved_pred_cols:
        subset_cols = list(dict.fromkeys([era_col, pred_col, *resolved_feature_cols]))
        subset = df[subset_cols].dropna(subset=[pred_col])
        if subset.empty:
            per_col.append(pd.Series(dtype="float64", name=pred_col))
            continue

        aligned_cols = list(dict.fromkeys([pred_col, *resolved_feature_cols]))
        values: dict[object, float] = {}
        for era_value, group in subset.groupby(era_col, sort=False, observed=True):
            aligned = group[aligned_cols].dropna().reset_index(drop=True)
            if len(aligned) < 2:
                values[era_value] = float(np.nan)
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    warnings.simplefilter("ignore", category=FutureWarning)
                    _, corr = max_feature_correlation(aligned[pred_col], aligned[resolved_feature_cols])
            except (KeyError, ValueError):
                corr = float(np.nan)
            values[era_value] = float(corr) if pd.notna(corr) else float(np.nan)

        result = pd.Series(values, name=pred_col, dtype="float64")
        result.index.name = era_col
        per_col.append(cast(pd.Series, _sort_era_index(result)))

    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


def max_drawdown(scores: pd.Series) -> float:
    """The largest peak-to-trough loss of the cumulative score curve, the first observed cumulative score being the
    first peak (no initial zero level): max over k of (max over j <= k of S_j) - S_k, S_k the sum of the first k
    observed scores.

    For a finite series the cumulative levels and every loss are exact (_exact_terms: integer multiples of one
    common power of two) and only the largest loss is rounded, once, to the nearest binary64. Rounded cumulative
    sums lost a real decline after a large peak (0.94 then -3.8e-200 gave 0, the exact loss being 3.8e-200) and an
    overflowing nondecreasing curve gave inf - inf = NaN (its exact drawdown is 0). A loss beyond the binary64 range
    rounds to inf. Integer observations enter as the integers they are, before any conversion to binary64
    (_exact_terms: int64 [0, -(2**53 + 1), -1] loses 2**53 + 2, not the 2**53 of its rounded binary64 view, and the
    object integers [-2**1100, 2**1100 + 2] draw down 0 instead of overflowing the conversion). A series with an
    infinite value keeps the rounded cumulative evaluation of its binary64 view (_binary_view)."""
    observed = scores.dropna()
    if len(observed) == 0:
        return float(np.nan)
    exact = _exact_terms(observed)
    return _drawdown(_binary_view(observed) if exact is None else None, exact)


def _drawdown(values: np.ndarray | None, exact: _ExactTerms | None) -> float:
    """max_drawdown of a non-empty series from its exact terms (_exact_terms), or, for a series with a non-finite value
    (`exact` None), from the rounded cumulative sums of its binary64 values."""
    if exact is None:
        assert values is not None
        cumsum = np.cumsum(values)
        running_max = np.maximum.accumulate(cumsum)
        return float(np.max(running_max - cumsum))
    worst = 0
    peak: int | None = None
    for level in accumulate(exact.terms):
        peak = level if peak is None or level > peak else peak
        worst = max(worst, peak - level)
    return _rounded(worst, 1, exact.unit)


def score_summary(scores: pd.Series) -> dict[str, float]:
    """Return mean/std/sharpe/max_drawdown summary for one score series.

    Every statistic of a finite series starts from its exact terms (_exact_terms), taken before any conversion to
    binary64: integer observations (an integer or Boolean dtype, or Python, NumPy and Boolean integers in an object
    column) as the integers they are, binary floats as the binary64 values they are. `mean` is the exact sum
    rounded once (_exact_mean) and `max_drawdown` the exact peak-to-trough loss rounded once (max_drawdown), so
    neither overflows nor cancels a real value away.

    `std` is the population deviation (ddof 0). A series with an integer observation has it from its exact terms,
    rounded once (_exact_deviation): int64 [2**53, 2**53 + 1] deviates exactly 0.5, which its binary64 view (2**53
    twice) erased to 0 and an undefined Sharpe, and a mathematically constant integer series deviates exactly 0. A
    series of binary floats keeps the binary64 evaluation it always had (_population_deviation): centered on its first
    value before the variance is evaluated, so identical values give exactly 0 (169 equal binary64 values once gave
    1.1e-16 and a Sharpe near 9e15) while a genuine near-tie keeps its true, nonzero deviation (one value d away from
    168 others: d * sqrt(168) / 169), range-safe for every finite series. `sharpe` is the binary64 quotient of the
    reported mean and std, undefined (NaN) when std is 0. A series with an infinite value keeps the rounded evaluation
    of its binary64 view (_binary_view; an integer beyond the binary64 range is the infinity it rounds to). No
    tolerance or clipping is involved."""
    observed = scores.dropna()
    if len(observed) == 0:
        return {
            "mean": float(np.nan),
            "std": float(np.nan),
            "sharpe": float(np.nan),
            "max_drawdown": float(np.nan),
        }

    exact = _exact_terms(observed)
    values = None if exact is not None and exact.integral else _binary_view(observed)
    mean = _exact_mean(exact) if exact is not None else float(np.mean(values))
    if exact is not None and exact.integral:
        std = _exact_deviation(exact)
    else:
        assert values is not None
        std = _population_deviation(values)
    sharpe = float(mean / std) if std != 0.0 else float(np.nan)
    return {
        "mean": mean,
        "std": std,
        "sharpe": sharpe,
        "max_drawdown": _drawdown(values, exact),
    }


def _population_deviation(values: np.ndarray) -> float:
    """The population deviation (ddof 0) of a non-empty series, centered on its first value (score_summary), with
    the subtraction and squaring done at a common power-of-two scale: a finite series is first scaled by 2**-e, e
    the binary exponent of its largest magnitude (so every value lies in (-1, 1), every centered difference in
    (-2, 2), and no difference or square can overflow or be lost to underflow merely because the series is very large
    or very small: two finite eras 0 and 3.77e-200 once gave std 0, and 0 and 9.4e154 an infinite std), and the
    deviation is scaled back by 2**e. Scaling by a power of two is exact and commutes with every correctly rounded
    step (difference, mean, square, sum, quotient, square root), so wherever the unscaled evaluation neither
    overflowed nor underflowed the result is bit-identical to it: exact ties still give exactly 0 and the one-ULP
    near tie its analytic d * sqrt(n - 1) / n. A series with an infinite value keeps the unscaled evaluation."""
    exponent = 0
    if bool(np.isfinite(values).all()):
        peak = float(np.max(np.abs(values)))
        if peak != 0.0:
            exponent = math.frexp(peak)[1]  # peak = m * 2**exponent with 0.5 <= m < 1
    scaled = np.ldexp(values, -exponent) if exponent else values
    return float(np.ldexp(np.std(scaled - scaled[0], ddof=0), exponent))


def _exact_deviation(exact: _ExactTerms) -> float:
    """The population deviation (ddof 0) of exact terms (values[i] == terms[i] * 2**unit), rounded once to the nearest
    binary64, ties to even, subnormal and overflowing results included.

    With n terms, S1 their sum and S2 the sum of their squares, n**2 * variance / 4**unit is the non-negative integer
    D = n * S2 - S1**2 (exact: Python integers), so deviation = sqrt(D) / n * 2**unit. q = floor(sqrt(D * 4**s) / n)
    is isqrt(floor(D * 4**s / n**2)) (floor(sqrt(x)) = isqrt(floor(x)) for every real x >= 0), with s chosen so that q
    carries at least 55 significant bits; the root is exact precisely when (q * n)**2 == D * 4**s. Rounding
    2q + (1 if inexact else 0) scaled by 2**(unit - s - 1) is then the correct rounding of the exact deviation: the
    sticky low bit lies two places below binary64's last place, so an inexact root is never mistaken for a tie. D == 0
    (every term equal: a mathematically constant series) gives exactly 0."""
    terms, unit = exact.terms, exact.unit
    count = len(terms)
    total = sum(terms)
    spread = count * sum(term * term for term in terms) - total * total
    if spread == 0:
        return 0.0
    shift = max(0, 57 + count.bit_length() - spread.bit_length() // 2)
    scaled = spread << (2 * shift)
    root = math.isqrt(scaled // (count * count))
    inexact = (root * count) ** 2 != scaled
    return _rounded((root << 1) | int(inexact), 1, unit - shift - 1)


def _binary_terms(values: np.ndarray) -> tuple[list[int], int]:
    """Every value of a finite series as an exact integer multiple of one common power of two: values[i] ==
    terms[i] * 2**unit. Each binary64 value is a 53-bit integer significand times a power of two (np.frexp); the
    smallest such power is the common unit. Python integers have unbounded range, so every sum, prefix sum and
    difference of the terms is exact (no overflow, underflow or cancellation)."""
    significands, exponents = np.frexp(values)
    digits = np.ldexp(significands, 53).astype(np.int64).tolist()
    powers = (exponents.astype(np.int64) - 53).tolist()
    return _common_scale(digits, powers)


def _common_scale(digits: list[int], powers: list[int]) -> tuple[list[int], int]:
    """digits[i] * 2**powers[i] as integer multiples of the smallest of those powers (exact: a left shift)."""
    unit = min(powers)
    return [digit << (power - unit) for digit, power in zip(digits, powers)], unit


_BINARY_FLOATS = (float, np.float16, np.float32, np.float64)  # each value is exactly a binary64 (np.longdouble is not)
_INTEGERS = (int, np.integer, np.bool_)  # Python int (bool included), NumPy integers and NumPy Booleans


class _ExactTerms(NamedTuple):
    """A finite series as exact integer multiples of one power of two (values[i] == terms[i] * 2**unit). `integral`:
    an integer observation is among them (its deviation is then evaluated exactly too: _exact_deviation).
    `negative_zero`: every observation is -0.0 (the sign an exactly zero rounded sum carries)."""

    terms: list[int]
    unit: int
    integral: bool
    negative_zero: bool


def _exact_terms(observed: pd.Series) -> _ExactTerms | None:
    """Every observed (non-missing) score as an exact integer multiple of one power of two, taken BEFORE any conversion
    to binary64, or None when one is not finite (the rounded evaluations of the binary64 view then apply).

    - An integer or Boolean dtype (signed or unsigned NumPy, pandas nullable after its missing values are dropped)
      enters as its integers: int64 [2**53 + 1, -2**53] has the exact mean 0.5, which its binary64 view (2**53 twice)
      would turn into 0.
    - An object series whose every element is an integer (Python int or bool, NumPy integer or numpy.bool_: one
      classification, so [2**53 + 1, True, -2**53] and [2**53 + 1, numpy.bool_(True), -2**53] both have mean 2/3) or
      a binary float (Python float, NumPy float16/32/64) enters element by element: integers exactly, whatever their
      magnitude (pandas holds integers beyond the int64 and uint64 ranges this way, and -2**1100 and 2**1100 + 2 have
      the exact mean 1 although neither converts to binary64), floats as the binary64 values they are.
    - Every other series (float16/32/64, nullable float, an object element of any other type such as Decimal or
      longdouble) enters as its binary64 view, as it always has: a float32 value is exactly a binary64, and no
      precision beyond the binary64 conversion is assumed for an element that is not a binary number or an integer.

    A series of real scorer output (binary64) is therefore unchanged."""
    if pd.api.types.is_integer_dtype(observed.dtype) or pd.api.types.is_bool_dtype(observed.dtype):
        return _ExactTerms([int(value) for value in observed.tolist()], 0, True, False)
    if observed.dtype == object:
        items = observed.tolist()
        if all(isinstance(item, _INTEGERS) for item in items):
            return _ExactTerms([int(item) for item in items], 0, True, False)
        if all(isinstance(item, (*_INTEGERS, *_BINARY_FLOATS)) for item in items):
            digits: list[int] = []
            powers: list[int] = []
            integral, negative_zero = False, True
            for item in items:
                if isinstance(item, _INTEGERS):
                    digits.append(int(item))
                    powers.append(0)
                    integral, negative_zero = True, False
                    continue
                number = float(item)
                if not math.isfinite(number):
                    return None
                negative_zero = negative_zero and number == 0.0 and math.copysign(1.0, number) < 0
                significand, exponent = math.frexp(number)
                digits.append(int(math.ldexp(significand, 53)))
                powers.append(exponent - 53)
            terms, unit = _common_scale(digits, powers)
            return _ExactTerms(terms, unit, integral, negative_zero)
    values = _binary_view(observed)
    if not bool(np.isfinite(values).all()):
        return None
    terms, unit = _binary_terms(values)
    return _ExactTerms(terms, unit, False, bool(np.signbit(values).all()))


def _binary_view(observed: pd.Series) -> np.ndarray:
    """The binary64 view of observed scores, each value correctly rounded: an object integer beyond the binary64 range
    is the infinity round-to-nearest gives it (Python's conversion raises instead), every other element converts as
    it always has."""
    try:
        return observed.to_numpy(dtype=np.float64, copy=False)
    except OverflowError:
        return np.array([_binary64(item) for item in observed.tolist()], dtype=np.float64)


def _binary64(item: object) -> float:
    if isinstance(item, _INTEGERS):
        try:
            return float(int(item))
        except OverflowError:
            return math.inf if int(item) > 0 else -math.inf
    return float(cast(Any, item))


def _rounded(numerator: int, denominator: int, unit: int) -> float:
    """numerator / denominator * 2**unit rounded once to the nearest binary64, ties to even (CPython's integer true
    division is correctly rounded, subnormal results included); a magnitude beyond the binary64 range rounds to an
    infinity, as round-to-nearest does."""
    if unit >= 0:
        numerator <<= unit
    else:
        denominator <<= -unit
    try:
        return numerator / denominator
    except OverflowError:
        return math.inf if numerator > 0 else -math.inf


def _exact_mean(exact: _ExactTerms) -> float:
    """The arithmetic mean of a finite non-empty series from its exact terms (_exact_terms): summed exactly and
    divided by the count with one correct rounding. The sum of 64 finite eras alternating 0 and 9.4e306 once
    overflowed to an infinite mean, [0.94, 3.8e-200, -0.94] cancelled to 0 although the exact mean is 1.3e-200, and
    int64 [2**53 + 1, -2**53] gave 0 for 0.5. An exactly zero sum is -0.0 only when every value is -0.0 (as a rounded
    sum is). A series with an infinite value keeps the rounded evaluation (np.mean of its binary64 view, in
    score_summary)."""
    total = sum(exact.terms)
    if total == 0:
        return -0.0 if exact.negative_zero else 0.0
    return _rounded(total, len(exact.terms), exact.unit)


def summarize_scores(per_era_scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-era score dataframe into aggregate metrics."""
    sorted_scores = cast(pd.DataFrame, _sort_era_index(per_era_scores))
    cols = sorted_scores.columns.tolist()
    if not cols:
        return pd.DataFrame().T
    if sorted_scores.columns.has_duplicates:
        return pd.DataFrame({col: score_summary(sorted_scores[col]) for col in sorted_scores}).T
    rows = [score_summary(sorted_scores[col]) for col in cols]
    return pd.DataFrame(rows, index=pd.Index(cols))


def build_cumulative_scores(per_era_scores: pd.DataFrame) -> pd.DataFrame:
    """Build cumulative scores for one per-era score dataframe."""

    sorted_scores = cast(pd.DataFrame, _sort_era_index(per_era_scores))
    return sorted_scores.cumsum()


def build_scoring_artifact_bundle(
    *,
    run_id: str,
    config_hash: str,
    seed: int | None,
    predictions_path: str | Path,
    pred_cols: Sequence[object],
    target_col: str,
    scoring_target_cols: Sequence[str],
    scoring_targets_explicit: bool = False,
    summaries: dict[str, pd.DataFrame],
    metric_frames: dict[str, pd.DataFrame],
    benchmark_source: BenchmarkSource,
    client: TrainingDataClient,
    data_version: str,
    dataset_variant: str,
    feature_set: str,
    feature_source_paths: Sequence[Path] | None,
    dataset_scope: str,
    meta_model_col: str,
    meta_model_data_path: str | Path | None,
    era_col: str = "era",
    id_col: str = "id",
    data_root: Path = DEFAULT_DATASETS_DIR,
    requested_stage: CanonicalScoringStage = "all",
    scoring_policy: ResolvedScoringPolicy | None = None,
    era_filter: EraFilter | None = None,
    scored: PinnedSource | None = None,
) -> tuple[ScoringArtifactBundle, dict[str, object]]:
    """Build all canonical per-era, cumulative, and staged scoring artifact frames.

    The predictions come from `scored`, the explicit loan of the run service that owns this call; without it this is
    a fresh public call that acquires its own image (see score_prediction_file_with_details)."""

    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    if len(resolved_pred_cols) != 1:
        raise TrainingMetricsError("training_scoring_artifacts_single_prediction_required")
    prediction_col = resolved_pred_cols[0]
    if requested_stage == "fnc":
        public_frames = _public_run_metric_frames(metric_frames)
        feature_summary = _build_post_training_features_summary_frame(
            run_id=run_id,
            config_hash=config_hash,
            seed=seed,
            target_col=target_col,
            payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
            prediction_col=prediction_col,
            summaries=summaries,
        )
        if feature_summary is None or feature_summary.empty:
            raise TrainingMetricsError("training_fnc_no_eligible_scores:insufficient_rows_or_constant_predictions")
        series = _build_run_metric_series_frame(
            metric_frames=public_frames,
            run_id=run_id,
            config_hash=config_hash,
            seed=seed,
            target_col=target_col,
            payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
            prediction_col=prediction_col,
        )
        return ScoringArtifactBundle(
            series_frames={},
            stage_frames={"run_metric_series": series, "fnc_summary": feature_summary},
            manifest={
                "schema_version": "3",
                "metric_keys": sorted(public_frames),
                "cumulative_derivation": "cumsum_over_sorted_era",
                "target_families": {"native_target": target_col},
                "stages": {
                    "emitted": ["run_metric_series", "fnc_summary"],
                    "fnc_available": True,
                    "omissions": {},
                },
                "fnc_available": True,
            },
        ), {}
    with classic_call(predictions_path, scored=scored) as scored_source:
        return _scored_artifact_bundle(
            run_id=run_id,
            config_hash=config_hash,
            seed=seed,
            prediction_col=prediction_col,
            resolved_pred_cols=resolved_pred_cols,
            target_col=target_col,
            scoring_target_cols=scoring_target_cols,
            scoring_targets_explicit=scoring_targets_explicit,
            summaries=summaries,
            metric_frames=metric_frames,
            benchmark_source=benchmark_source,
            client=client,
            data_version=data_version,
            dataset_variant=dataset_variant,
            feature_set=feature_set,
            feature_source_paths=feature_source_paths,
            dataset_scope=dataset_scope,
            meta_model_col=meta_model_col,
            meta_model_data_path=meta_model_data_path,
            era_col=era_col,
            id_col=id_col,
            data_root=data_root,
            requested_stage=requested_stage,
            scoring_policy=scoring_policy,
            era_filter=era_filter,
            scored=scored_source,
        )


@dataclass
class _ClassicPreparedState:
    """Request-local in-memory state passed from scoring to artifact building inside one run_scoring call."""

    predictions: pd.DataFrame | None = None
    resolved_scoring_targets: list[str] | None = None
    resolved_contribution_targets: list[str] | None = None
    benchmark_raw_col: str | None = None
    benchmark_col: str | None = None
    predictions_for_benchmark: pd.DataFrame | None = None
    benchmark_overlap: dict[str, int | float] | None = None
    era_groups: list[tuple[object, np.ndarray, slice | None]] | None = None


def _scored_artifact_bundle(
    *,
    run_id: str,
    config_hash: str,
    seed: int | None,
    prediction_col: str,
    resolved_pred_cols: list[str],
    target_col: str,
    scoring_target_cols: Sequence[str],
    scoring_targets_explicit: bool,
    summaries: dict[str, pd.DataFrame],
    metric_frames: dict[str, pd.DataFrame],
    benchmark_source: BenchmarkSource,
    client: TrainingDataClient,
    data_version: str,
    dataset_variant: str,
    feature_set: str,
    feature_source_paths: Sequence[Path] | None,
    dataset_scope: str,
    meta_model_col: str,
    meta_model_data_path: str | Path | None,
    era_col: str,
    id_col: str,
    data_root: Path,
    requested_stage: CanonicalScoringStage,
    scoring_policy: ResolvedScoringPolicy | None,
    era_filter: EraFilter | None,
    scored: PinnedSource,
    prepared_state: _ClassicPreparedState | None = None,
) -> tuple[ScoringArtifactBundle, dict[str, object]]:
    """The artifact stage of one Classic call over its scored image."""
    requested_scoring_targets = _normalize_requested_scoring_targets(scoring_target_cols)

    benchmark_frame: pd.DataFrame | None = None
    benchmark_col: str | None = None
    prepared_for_benchmark: pd.DataFrame | None = None
    precomputed_benchmark_overlap: dict[str, int | float] | None = None
    can_reuse_benchmark_metrics = False

    if (
        prepared_state is not None
        and prepared_state.predictions is not None
        and prepared_state.resolved_scoring_targets is not None
        and prepared_state.resolved_contribution_targets is not None
    ):
        prepared = prepared_state.predictions
        resolved_scoring_targets = list(prepared_state.resolved_scoring_targets)
        resolved_contribution_targets = list(prepared_state.resolved_contribution_targets)
        if resolved_contribution_targets:
            if (
                prepared_state.benchmark_raw_col == benchmark_source.pred_col
                and prepared_state.benchmark_col == benchmark_source.name
                and prepared_state.predictions_for_benchmark is not None
                and prepared_state.benchmark_overlap is not None
            ):
                benchmark_col = prepared_state.benchmark_col
                prepared_for_benchmark = prepared_state.predictions_for_benchmark
                precomputed_benchmark_overlap = dict(prepared_state.benchmark_overlap)
                can_reuse_benchmark_metrics = True
            else:
                benchmark_frame, benchmark_col = load_custom_benchmark_predictions(
                    benchmark_source.predictions_path,
                    benchmark_source.name,
                    pred_col=benchmark_source.pred_col,
                    era_col=era_col,
                    id_col=id_col,
                )
                prepared_for_benchmark = attach_benchmark_predictions(
                    prepared,
                    benchmark_frame,
                    benchmark_col,
                    era_col=era_col,
                    id_col=id_col,
                    min_overlap_ratio=0.0,
                )
    else:
        resolved_scoring_targets, optional_scoring_targets = _resolve_scoring_targets(
            target_col=target_col,
            scoring_target_cols=scoring_target_cols,
        )

        _bind_scored_roles(scored, [era_col, id_col, *resolved_pred_cols, *resolved_scoring_targets])
        predictions = _read_image_parquet(scored)
        if era_filter is not None:
            with unbound_reads():  # caller code runs outside the call: a scorer it calls is an independent call
                predictions = era_filter.apply(predictions, era_col=era_col)
        prediction_target_cols = [col for col in resolved_scoring_targets if col in predictions.columns]
        prepared = _prepare_predictions_for_scoring(
            predictions,
            pred_cols=resolved_pred_cols,
            target_cols=prediction_target_cols or [target_col],
            era_col=era_col,
            id_col=id_col,
        )

        missing_scoring_targets = [col for col in resolved_scoring_targets if col not in prepared.columns]
        carried_targets = _bound_carried_targets(prepared, resolved_scoring_targets)
        if missing_scoring_targets or carried_targets:
            fnc_source_paths, fnc_include_validation_only = resolve_fnc_source_paths(
                client=client,
                data_version=data_version,
                dataset_variant=dataset_variant,
                feature_source_paths=feature_source_paths,
                dataset_scope=dataset_scope,
                data_root=data_root,
            )
            verify_carried_targets(
                prepared,
                carried_targets,
                source_paths=fnc_source_paths,
                include_validation_only=fnc_include_validation_only,
                era_col=era_col,
                id_col=id_col,
                stored=scored,
            )
        if missing_scoring_targets:
            try:
                target_frame = load_fold_data_lazy(
                    fnc_source_paths,
                    eras=sorted(set(prepared[era_col].tolist()), key=_era_sort_key),
                    columns=[era_col, id_col, *missing_scoring_targets],
                    era_col=era_col,
                    id_col=id_col,
                    include_validation_only=fnc_include_validation_only,
                )
            except TrainingDataError:
                if any(col not in optional_scoring_targets for col in missing_scoring_targets):
                    raise
                target_frame = pd.DataFrame(columns=[era_col, id_col])
            resolved_scoring_targets, available_missing_targets = _filter_missing_scoring_targets(
                resolved_scoring_targets=resolved_scoring_targets,
                missing_scoring_targets=missing_scoring_targets,
                optional_scoring_targets=optional_scoring_targets,
                available_columns=[str(col) for col in target_frame.columns],
            )
            if available_missing_targets:
                prepared = attach_scoring_targets(
                    prepared,
                    target_frame,
                    target_cols=available_missing_targets,
                    era_col=era_col,
                    id_col=id_col,
                )

        resolved_contribution_targets = _resolve_contribution_scoring_targets(
            available_scoring_targets=resolved_scoring_targets,
            requested_scoring_targets=requested_scoring_targets,
            scoring_targets_explicit=scoring_targets_explicit,
            payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
        )

        if resolved_contribution_targets:
            benchmark_frame, benchmark_col = load_custom_benchmark_predictions(
                benchmark_source.predictions_path,
                benchmark_source.name,
                pred_col=benchmark_source.pred_col,
                era_col=era_col,
                id_col=id_col,
            )
            prepared_for_benchmark = attach_benchmark_predictions(
                prepared,
                benchmark_frame,
                benchmark_col,
                era_col=era_col,
                id_col=id_col,
                min_overlap_ratio=0.0,
            )

    public_metric_frames = _public_run_metric_frames(metric_frames)
    stage_frames: dict[str, pd.DataFrame] = {}
    payout_target_col = DEFAULT_PAYOUT_TARGET_COL
    series_manifest: dict[str, object] = {
        "schema_version": "3",
        "cumulative_derivation": "cumsum_over_sorted_era",
        "target_families": {
            "native_target": target_col,
            "ender20_available": payout_target_col in prepared.columns,
            "corr_target_cols": list(resolved_scoring_targets),
            "contribution_target_cols": list(resolved_contribution_targets),
            "requested_scoring_target_cols": requested_scoring_targets,
            "scoring_targets_explicit": scoring_targets_explicit,
        },
        "benchmark_source": {
            "mode": benchmark_source.mode,
            "name": benchmark_source.name,
            "predictions_path": str(benchmark_source.predictions_path),
            "source_pred_col": benchmark_source.pred_col,
            "scoring_col": benchmark_source.name,
            "metadata_path": str(benchmark_source.metadata_path) if benchmark_source.metadata_path else None,
        },
    }
    stage_frames["run_metric_series"] = _build_run_metric_series_frame(
        metric_frames=public_metric_frames,
        run_id=run_id,
        config_hash=config_hash,
        seed=seed,
        target_col=target_col,
        payout_target_col=payout_target_col,
        prediction_col=prediction_col,
    )

    post_fold_per_era = _build_post_fold_per_era_frame(
        predictions=prepared,
        benchmark_predictions=prepared_for_benchmark,
        prediction_col=prediction_col,
        run_id=run_id,
        config_hash=config_hash,
        seed=seed,
        target_col=target_col,
        payout_target_col=payout_target_col,
        benchmark_col=benchmark_col or "",
        era_col=era_col,
        metric_frames=metric_frames if prepared_state is not None else None,
        can_reuse_benchmark_metrics=can_reuse_benchmark_metrics,
        era_groups=prepared_state.era_groups if prepared_state is not None else None,
    )
    if post_fold_per_era is not None and not post_fold_per_era.empty:
        stage_frames["post_fold_per_era"] = post_fold_per_era
        stage_frames["post_fold_snapshots"] = _build_post_fold_snapshot_frame(post_fold_per_era)

    stage_frames["post_training_core_summary"] = _build_post_training_summary_frame(
        run_id=run_id,
        config_hash=config_hash,
        seed=seed,
        target_col=target_col,
        payout_target_col=payout_target_col,
        prediction_col=prediction_col,
        summaries=summaries,
    )
    post_training_features = _build_post_training_features_summary_frame(
        run_id=run_id,
        config_hash=config_hash,
        seed=seed,
        target_col=target_col,
        payout_target_col=payout_target_col,
        prediction_col=prediction_col,
        summaries=summaries,
    )
    if post_training_features is not None and not post_training_features.empty:
        stage_frames["post_training_full_summary"] = post_training_features

    benchmark_overlap: dict[str, object] = {}
    if (
        prepared_state is not None
        and prepared_state.era_groups is not None
        and (prepared_for_benchmark is None or len(prepared_for_benchmark) == len(prepared))
    ):
        scoring_eras_count = len(prepared_state.era_groups)
    elif prepared_for_benchmark is not None:
        scoring_eras_count = int(prepared_for_benchmark[era_col].nunique())
    else:
        scoring_eras_count = int(prepared[era_col].nunique())
    series_manifest["joins"] = {
        "benchmark": benchmark_overlap,
        "scoring_rows": int(len(prepared_for_benchmark)) if prepared_for_benchmark is not None else int(len(prepared)),
        "scoring_eras": scoring_eras_count,
    }
    if precomputed_benchmark_overlap is not None:
        benchmark_overlap = dict(precomputed_benchmark_overlap)
        series_manifest["joins"]["benchmark"] = benchmark_overlap
    elif benchmark_frame is not None:
        benchmark_overlap = validate_join_source_coverage(
            prepared,
            benchmark_frame,
            source_name="benchmark",
            era_col=era_col,
            id_col=id_col,
            min_overlap_ratio=0.0,
            include_missing_counts=True,
        )
        series_manifest["joins"]["benchmark"] = benchmark_overlap
    series_manifest["metric_keys"] = sorted(public_metric_frames.keys())
    stage_omissions: dict[str, str] = {}
    if "post_fold_per_era" not in stage_frames:
        stage_omissions["post_fold"] = "cv_fold_missing_or_not_applicable"
    if "post_training_full_summary" not in stage_frames:
        if requested_stage in {"all", "post_training_full"}:
            stage_omissions["post_training_full"] = "feature_diagnostics_unavailable"
        else:
            stage_omissions["post_training_full"] = "not_requested"
    if payout_target_col not in prepared.columns:
        stage_omissions["ender20"] = "payout_target_missing"
    series_manifest["stages"] = {
        "emitted": sorted(stage_frames.keys()),
        "post_fold_available": "post_fold_per_era" in stage_frames,
        "post_training_full_available": "post_training_full_summary" in stage_frames,
        "omissions": stage_omissions,
    }
    series_manifest["post_fold_available"] = "post_fold_per_era" in stage_frames
    series_manifest["post_training_full_available"] = "post_training_full_summary" in stage_frames
    return ScoringArtifactBundle(series_frames={}, manifest=series_manifest, stage_frames=stage_frames), cast(
        dict[str, object], benchmark_overlap
    )


def append_post_fold_artifacts(
    *,
    predictions: pd.DataFrame,
    run_id: str,
    config_hash: str,
    seed: int | None,
    target_col: str,
    benchmark_source: BenchmarkSource,
    client: TrainingDataClient,
    data_version: str,
    dataset_variant: str,
    feature_source_paths: Sequence[Path] | None,
    dataset_scope: str,
    era_col: str = "era",
    id_col: str = "id",
    data_root: Path = DEFAULT_DATASETS_DIR,
    scoring_dir: Path,
) -> None:
    """Naively append fold-time scoring artifacts for one newly completed fold."""
    if is_unity(data_version):
        # Neutral scoring needs complete dated neutralizer universes. Its fold
        # artifacts are produced by the canonical deferred scoring pass.
        return
    if "cv_fold" not in predictions.columns or predictions.empty:
        return

    resolved = _prepare_predictions_for_scoring(
        predictions,
        pred_cols=["prediction"],
        target_cols=[target_col] if target_col in predictions.columns else [],
        era_col=era_col,
        id_col=id_col,
    )
    if id_col not in resolved.columns:
        return

    if DEFAULT_PAYOUT_TARGET_COL not in resolved.columns:
        source_paths, include_validation_only = resolve_fnc_source_paths(
            client=client,
            data_version=data_version,
            dataset_variant=dataset_variant,
            feature_source_paths=feature_source_paths,
            dataset_scope=dataset_scope,
            data_root=data_root,
        )
        target_frame = load_fold_data_lazy(
            source_paths,
            eras=sorted(set(resolved[era_col].tolist()), key=_era_sort_key),
            columns=[era_col, id_col, DEFAULT_PAYOUT_TARGET_COL],
            era_col=era_col,
            id_col=id_col,
            include_validation_only=include_validation_only,
        )
        if DEFAULT_PAYOUT_TARGET_COL in target_frame.columns:
            resolved = attach_scoring_targets(
                resolved,
                target_frame,
                target_cols=[DEFAULT_PAYOUT_TARGET_COL],
                era_col=era_col,
                id_col=id_col,
            )

    benchmark_col: str | None = None
    prepared: pd.DataFrame | None = None
    if DEFAULT_PAYOUT_TARGET_COL in resolved.columns:
        benchmark_frame, benchmark_col = load_custom_benchmark_predictions(
            benchmark_source.predictions_path,
            benchmark_source.name,
            pred_col=benchmark_source.pred_col,
            era_col=era_col,
            id_col=id_col,
        )
        prepared = attach_benchmark_predictions(
            resolved,
            benchmark_frame,
            benchmark_col,
            era_col=era_col,
            id_col=id_col,
            min_overlap_ratio=0.0,
        )

    post_fold_per_era = _build_post_fold_per_era_frame(
        predictions=resolved,
        benchmark_predictions=prepared,
        prediction_col="prediction",
        run_id=run_id,
        config_hash=config_hash,
        seed=seed,
        target_col=target_col,
        payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
        benchmark_col=benchmark_col,
        era_col=era_col,
    )
    if post_fold_per_era is None or post_fold_per_era.empty:
        return

    scoring_dir.mkdir(parents=True, exist_ok=True)
    per_era_path = scoring_dir / SCORING_STAGE_FILENAMES["post_fold_per_era"]
    if per_era_path.exists():
        existing = pd.read_parquet(per_era_path)
        post_fold_per_era = pd.concat([existing, post_fold_per_era], ignore_index=True)
        post_fold_per_era = post_fold_per_era.drop_duplicates(subset=["cv_fold", "era"], keep="last")
        if "corr_ender20" in post_fold_per_era.columns or "bmc" in post_fold_per_era.columns:
            ordered_cols = [
                "run_id",
                "config_hash",
                "seed",
                "target_col",
                "payout_target_col",
                "cv_fold",
                "era",
                "corr_native",
            ]
            for col in ("corr_ender20", "bmc"):
                if col in post_fold_per_era.columns:
                    ordered_cols.append(col)
            post_fold_per_era = post_fold_per_era[ordered_cols]
    write_parquet(post_fold_per_era, per_era_path, index=False)

    snapshot_path = scoring_dir / SCORING_STAGE_FILENAMES["post_fold_snapshots"]
    post_fold_snapshots = _build_post_fold_snapshot_frame(post_fold_per_era)
    write_parquet(post_fold_snapshots, snapshot_path, index=False)


def _single_series_frame(per_era_scores: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in per_era_scores.columns:
        raise TrainingMetricsError("training_metrics_unexpected_per_era_type")
    if isinstance(per_era_scores.index, pd.MultiIndex):
        frame = per_era_scores[[column]].rename(columns={column: "value"}).reset_index()
        if frame.columns[0] != "era":
            frame = frame.rename(columns={frame.columns[0]: "era"})
        return frame[["era", "value"]]
    return pd.DataFrame(
        {
            "era": per_era_scores.index.array,
            "value": per_era_scores[column].array,
        }
    )


def _cumulative_series_frame(frame: pd.DataFrame) -> pd.DataFrame:
    sorted_frame = frame.copy()
    sorted_frame["_era_sort"] = sorted_frame["era"].map(_era_sort_key)
    sorted_frame = sorted_frame.sort_values("_era_sort").drop(columns="_era_sort")
    sorted_frame["value"] = sorted_frame["value"].cumsum()
    return sorted_frame.reset_index(drop=True)


def _delta_series(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    if (
        len(left) == len(right)
        and len(left) > 0
        and left["era"].is_unique
        and left["era"].equals(right["era"])
        and isinstance(left["value"].dtype, np.dtype)
        and isinstance(right["value"].dtype, np.dtype)
    ):
        diff = left["value"].to_numpy(copy=False) - right["value"].to_numpy(copy=False)
        return pd.DataFrame({"era": left["era"].array, "value": diff})
    aligned = left.merge(right, on="era", how="inner", suffixes=("_left", "_right"))
    aligned["value"] = aligned["value_left"] - aligned["value_right"]
    return aligned[["era", "value"]].reset_index(drop=True)


def _era_key_kind(era: object) -> tuple[str, str] | None:
    """The type family and format of one era key (None for a missing or boolean key): integers, digit strings and
    other strings are the three formats the scorer's era order (_era_sort_key) knows."""
    if era is None or era is pd.NA or era is pd.NaT or isinstance(era, (bool, np.bool_)):
        return None
    if isinstance(era, (int, np.integer)):
        return ("int", "int")
    if isinstance(era, str):
        return ("str", "digits" if era.isdigit() else "text")
    if isinstance(era, (float, np.floating)) and np.isnan(era):
        return None
    return (type(era).__name__, type(era).__name__)


# A per-era correlation lies in [-1, 1]. Computed in binary64, Pearson's ratio can leave that interval only by its
# accumulated rounding, which a dot product and two norms over n rows bound by about 2 * n * u (u = 2**-53): within
# 2**-26 for every era of up to 2**26 rows. A value within this bound is accepted in any storage and never clipped; a
# value beyond it is a correlation of its era only when the documented float32 two-row calculation replays it exactly
# on the era's verified rows (pearson_replay, _scored_derivative_series).
CORRELATION_BOUND = 1.0 + 2.0**-26
_CORRELATION_BOUND = Fraction(CORRELATION_BOUND)


def correlation_bound(encoding: object) -> Fraction:
    """The largest magnitude accepted as one era's correlation WITHOUT a replay, whatever the value's storage:
    CORRELATION_BOUND, exactly, for every encoding (binary16/32/64, integers, Decimals and any other).

    Repair-15 to repair-18 provisionally widened this for narrower binary floats (a binary32 value up to four ULPs
    above 1, a binary16 one to about 1 + 2**-8): a property of the stored format, which neither proved the arithmetic
    nor the sign (a lossless DOUBLE copy of the same float32 value was refused, a wrong-sign FLOAT accepted). The
    approved policy replaces it: a value beyond CORRELATION_BOUND is accepted only by an exact, storage-independent
    replay of the documented float32 two-row calculation on the era's verified rows (pearson_replay). `encoding` is
    kept for callers; it no longer decides anything."""
    del encoding
    return _CORRELATION_BOUND


def _real_cell(value: object) -> bool:
    """A native real number (an integer, a binary float or a Decimal); never a bool, a complex number or a string."""
    return isinstance(value, (int, np.integer, float, np.floating, Decimal)) and not isinstance(value, (bool, np.bool_))


def _null_cell(value: object) -> bool:
    """A missing cell: None, pandas NA, or a binary or Decimal NaN (judged natively: a Decimal signaling NaN must
    never be compared)."""
    if value is None or value is pd.NA:
        return True
    if isinstance(value, Decimal):
        return value.is_nan()
    return isinstance(value, (float, np.floating)) and math.isnan(value)


def _real_numeric_column(values: pd.Series) -> bool:
    """A real numeric encoding of per-era correlations: a real numeric dtype (never bool or complex), or an object
    column (Parquet DECIMAL decodes to Decimal objects) whose every non-null cell is a native real number.
    Numeric-looking strings, booleans, complex values and other objects are not real numbers, and nothing is coerced
    into one."""
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_complex_dtype(values):
        return False
    if pd.api.types.is_numeric_dtype(values):
        return True
    return values.dtype == object and all(_null_cell(value) or _real_cell(value) for value in values)


def _any_real_value(values: pd.Series) -> bool:
    """At least one non-missing cell in a real numeric column (_real_numeric_column)."""
    if values.dtype == object:
        return not all(_null_cell(value) for value in values)
    return bool(values.notna().any())


def _value_candidate(values: pd.Series, stored: object | None) -> bool:
    """A column that may be the unnamed per-era value column: a real numeric encoding first (_real_numeric_column:
    never a Boolean, nullable Boolean or complex column, which pandas also calls numeric, so a Boolean flag, constant
    or entirely null, is an annotation and cannot make the fallback ambiguous), then a real numeric dtype (as decoded:
    an integer or binary float, physical typed nulls included), or an object column with evidence of real numbers: a
    stored real numeric type (`stored`: its Parquet/Arrow type, so a typed-null DECIMAL counts exactly as a typed-null
    DOUBLE does) or at least one native real cell, and nothing but reals and nulls. An object column of nulls with no
    numeric storage type (a `null`-typed annotation) holds no evidence of a real, so it is not a candidate either."""
    if not _real_numeric_column(values):
        return False
    if pd.api.types.is_numeric_dtype(values):
        return True
    types = import_module("pyarrow").types
    if stored is not None and (types.is_integer(stored) or types.is_floating(stored) or types.is_decimal(stored)):
        return True
    return _any_real_value(values)


def _derivative_table(path: Path, derivative: PinnedSource | None) -> tuple[pd.DataFrame, dict[str, object]]:
    """One decode of a derivative artifact: the frame and its stored column types, both from the same bytes (the
    frozen image, the call's image of a file it already holds, or one read of the live file)."""
    if path.suffix.lower() != ".parquet":
        raise TrainingDataError(f"training_predictions_file_extension_not_supported:{path}")
    held = derivative if derivative is not None else pinned_file(path)
    content = PinnedReader(held).readall() if held is not None else path.resolve().read_bytes()
    schema = import_module("pyarrow.parquet").read_schema(io.BytesIO(content))
    return pd.read_parquet(io.BytesIO(content)), {name: schema.field(name).type for name in schema.names}


def _exact_real(value: object) -> Fraction | None:
    """The exact rational value of one real cell, or None when it holds no finite real (null, NaN, an infinity, or a
    Decimal NaN, signaling NaN or infinity): binary floats and Decimals are compared exactly, never after rounding one
    of them, and nothing converts a nonfinite value."""
    if isinstance(value, Decimal):
        return Fraction(value) if value.is_finite() else None
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return Fraction(int(value))
    if isinstance(value, (float, np.floating)) and math.isfinite(value):
        return Fraction(float(value))
    return None


def _scored_derivative_series(
    scored: pd.DataFrame,
    derivative: pd.DataFrame,
    replay: Callable[[object], Fraction | None] | None = None,
) -> tuple[pd.DataFrame | None, str | None]:
    """A shared per-era correlation derivative as the baseline of exactly the scored CORR eras (`scored`'s eras).

    Every era key must be present and of one format, in the type family of the scored eras. The derivative is
    required exactly where the target's own CORR is defined (a finite scored value): each such era must have exactly
    one finite real value that is a correlation of the era, identical repeats of one era's value, compared exactly in
    their native encoding, being that one value. A correlation is a value within CORRELATION_BOUND (any storage), or
    beyond it a value `replay` reproduces EXACTLY for that era (pearson_replay.two_row_replays: the documented float32
    two-row calculation on the era's proven benchmark/target rows, with the sign of their exact correlation), compared
    as rationals so a FLOAT, a lossless DOUBLE and an exact DECIMAL of one value are judged alike. Nothing is clipped
    and no tolerance decides: a wrong sign, another value, more than two rows or rows not proven to be the
    benchmark's whole era are out of range. An era whose CORR is undefined
    (NaN) keeps an undefined delta whatever the derivative holds there, so it is neither required nor read, and eras
    the call does not score are not consumed.
    Returns (one row per scored era in the scored order, each value correctly rounded to binary64, NaN where CORR is
    undefined; None), or (None, cause): `benchmark_corr_artifact_era_type` (a missing key, mixed key formats or another
    type than the scored eras), `_value_nonfinite` (null, NaN or infinite on a defined era), `_value_out_of_range`
    (no correlation of its era: beyond CORRELATION_BOUND without an exact replay; a sum of such values can
    overflow), `_era_conflict` (two different values for one defined era), `_no_scored_eras` (no defined era
    covered) or `_scored_era_missing` (some covered). The values column is a real numeric encoding
    (_load_shared_benchmark_corr_series_frame)."""
    scored_eras = list(scored["era"])
    kinds = {_era_key_kind(era) for era in derivative["era"]}
    families = {kind[0] for kind in map(_era_key_kind, scored_eras) if kind is not None}
    if None in kinds or len(kinds) != 1 or (families and {kind[0] for kind in kinds if kind is not None} != families):
        return None, "benchmark_corr_artifact_era_type"
    defined = {era for era, value in zip(scored_eras, scored["value"], strict=True) if np.isfinite(value)}
    values: dict[object, Fraction] = {}
    for era, value in zip(derivative["era"], derivative["value"], strict=True):
        if era not in defined:
            continue
        exact = _exact_real(value)
        if exact is None:
            return None, "benchmark_corr_artifact_value_nonfinite"
        if abs(exact) > _CORRELATION_BOUND and (replay is None or replay(era) != exact):
            return None, "benchmark_corr_artifact_value_out_of_range"
        if values.setdefault(era, exact) != exact:
            return None, "benchmark_corr_artifact_era_conflict"
    if defined and not values:
        return None, "benchmark_corr_artifact_no_scored_eras"
    if len(values) != len(defined):
        return None, "benchmark_corr_artifact_scored_era_missing"
    baseline = [float(values[era]) if era in values else np.nan for era in scored_eras]
    return pd.DataFrame({"era": scored["era"].to_numpy(), "value": baseline}), None


def _verified_two_row_replays(
    benchmark: pd.DataFrame,
    scored: pd.DataFrame,
    *,
    benchmark_col: str,
    target_col: str,
    verified_targets: set[str],
    era_col: str,
    id_col: str,
) -> Callable[[object], Fraction | None] | None:
    """The per-era replay of the approved two-row policy (pearson_replay.two_row_replays) for a call with positive
    evidence that it verified BOTH inputs the replay reads, or None:
    - the benchmark: decoded from the frozen image this call pinned and checked against its frozen digest
      (benchmark_bound: inside such a binding every benchmark read is that image or is refused);
    - the target: every value of `target_col` this call scores proven equal to its pinned frozen label rows
      (`verified_targets`: carried values checked by verify_carried_targets, missing ones attached from the bound
      label images).
    two_row_replays then proves, era by era, that the scored rows are the benchmark's whole era (ids and values).
    Without that evidence (an unbound call, a freeze that pinned no label file, a target the call did not verify) a
    value beyond CORRELATION_BOUND has no replay: it takes the existing associated refusal or computed fallback, never a
    replay of rows nothing verified (carried targets of an unbound run are the run's own claim). Values within the
    bound never consult the replay."""
    if not benchmark_bound() or target_col not in verified_targets:
        return None
    return two_row_replays(
        benchmark, scored, benchmark_col=benchmark_col, target_col=target_col, era_col=era_col, id_col=id_col
    )


def _summarize_single_series_frame(frame: pd.DataFrame, *, prediction_col: str) -> pd.DataFrame:
    if "era" not in frame.columns or "value" not in frame.columns:
        raise TrainingMetricsError("training_metrics_unexpected_per_era_type")
    summary_input = frame[["era", "value"]].rename(columns={"value": prediction_col}).set_index("era")
    return summarize_scores(summary_input)


def _public_run_metric_frames(metric_frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    public: dict[str, pd.DataFrame] = {}
    for metric_key, frame in metric_frames.items():
        if metric_key.startswith("baseline_corr"):
            continue
        if metric_key.startswith("bmc_"):
            continue
        if metric_key.startswith("mmc_"):
            continue
        if metric_key.startswith("corr_delta_vs_baseline_"):
            continue
        public[metric_key] = frame
    return public


def _benchmark_metadata_artifact_candidates(
    *,
    metadata_path: Path,
    artifact_ref: object,
    data_root: Path,
) -> list[Path]:
    """Every location a metadata artifact reference can name, in discovery order."""
    if not isinstance(artifact_ref, str) or not artifact_ref.strip():
        return []
    raw_path = Path(artifact_ref).expanduser()
    if raw_path.is_absolute():
        return [raw_path.resolve()]
    return [
        (metadata_path.parent / raw_path).resolve(),
        resolve_data_path(raw_path, data_root=data_root).resolve(),
    ]


def acquire_shared_benchmark_derivative(
    *, benchmark_metadata_path: str | Path | None, data_root: Path, era_col: str = "era"
) -> None:
    """The scorer's own derivative acquisition without scoring (service.acquired_predictions): the payout target's
    shared per-era benchmark series resolved exactly as scoring resolves it (_load_shared_benchmark_corr_series_frame,
    the same metadata spelling), so a declared derivative that went missing or was replaced is refused with the
    scorer's own token (`training_score_benchmark_derivative_missing|mismatch:<path>`), and under a frozen binding its
    pinned bytes are held and verified with the binding. Before repair-33 recovery never invoked this consumer."""
    _load_shared_benchmark_corr_series_frame(
        benchmark_metadata_path=(
            resolve_data_path(benchmark_metadata_path, data_root=data_root)
            if benchmark_metadata_path is not None
            else None
        ),
        target_col=DEFAULT_PAYOUT_TARGET_COL,
        data_root=data_root,
        era_col=era_col,
    )


def _load_shared_benchmark_corr_series_frame(
    *,
    benchmark_metadata_path: Path | None,
    target_col: str,
    data_root: Path,
    era_col: str = "era",
) -> tuple[pd.DataFrame | None, dict[str, object] | None]:
    # Every exit before the metadata's `artifacts` map is read establishes no reference: a target the freeze
    # explicitly associated with a derivative is refused there instead of computed (require_unassociated).
    if benchmark_metadata_path is None or metadata_unfrozen():
        require_unassociated(target_col)
        return None, None
    pinned = bound_benchmark(benchmark_metadata_path, role="metadata")
    if pinned is None and not benchmark_metadata_path.is_file():
        require_unassociated(target_col)
        return None, None

    try:
        if pinned is None:
            metadata = json.loads(benchmark_metadata_path.read_text(encoding="utf-8"))
        else:
            metadata = json.loads(PinnedReader(pinned).readall().decode("utf-8"))
    except Exception:
        require_unassociated(target_col)
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_metadata_invalid",
            "metadata_path": str(benchmark_metadata_path),
        }
    if not isinstance(metadata, dict):
        require_unassociated(target_col)
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_metadata_invalid",
            "metadata_path": str(benchmark_metadata_path),
        }

    artifacts = metadata.get("artifacts")
    if not isinstance(artifacts, dict):
        require_unassociated(target_col)
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_artifacts_missing",
            "metadata_path": str(benchmark_metadata_path),
        }

    artifact_ref = artifacts.get(f"per_era_corr_{target_col}")
    default_target = metadata.get("default_target")
    if artifact_ref is None and default_target == target_col:
        artifact_ref = artifacts.get("per_era_corr_default")
    # A derivative the freeze declares (derivative role) is bound first (missing or replaced: refused); a freeze that
    # declares none computes the series from its frozen rows, and a legacy declaration that cannot be tied to this
    # target's reference is refused before any read (declared_derivative).
    candidates = _benchmark_metadata_artifact_candidates(
        metadata_path=benchmark_metadata_path, artifact_ref=artifact_ref, data_root=data_root
    )
    references = [  # every per-era derivative reference string of this frozen metadata (default included)
        ref for key, ref in artifacts.items() if str(key).startswith("per_era_corr_") and isinstance(ref, str)
    ]
    declared = declared_derivative(
        candidates,
        references=references,
        target=target_col,
        reference=artifact_ref if isinstance(artifact_ref, str) else None,
    )

    def computed(reason: str, artifact: Path | None = None) -> tuple[None, dict[str, object]]:
        # A target whose associated derivative was bound is never computed instead (require_usable_association).
        require_usable_association(target_col, reason)
        provenance: dict[str, object] = {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": reason,
            "metadata_path": str(benchmark_metadata_path),
        }
        if artifact is not None:
            provenance["artifact_path"] = str(artifact)
        return None, provenance

    if declared is UNFROZEN:  # the freeze associates no derivative with this target: computed from frozen rows
        return computed("benchmark_corr_artifact_unfrozen")
    artifact_path = (
        Path(declared.resolved)
        if isinstance(declared, PinnedSource)
        else next((candidate for candidate in candidates if candidate.is_file()), None)
    )
    if artifact_path is None:
        return computed("benchmark_corr_artifact_missing")

    # Under a frozen binding the artifact is consumed only as bytes the freeze names; otherwise the caller derives the
    # baseline series from the frozen benchmark rows of the scored population.
    derivative = declared if isinstance(declared, PinnedSource) else bound_derivative(artifact_path)
    if derivative is UNFROZEN:
        return computed("benchmark_corr_artifact_unfrozen", artifact_path)
    try:
        frame, stored = _derivative_table(artifact_path, derivative if isinstance(derivative, PinnedSource) else None)
    except Exception:
        return computed("benchmark_corr_artifact_unreadable", artifact_path)

    if era_col not in frame.columns:
        return computed("benchmark_corr_artifact_missing_era", artifact_path)

    value_col: str | None = None
    if "corr" in frame.columns:
        value_col = "corr"
    elif "value" in frame.columns:
        value_col = "value"
    else:
        numeric_candidates = [
            str(col)
            for col in frame.columns
            if str(col) != era_col and _value_candidate(frame[col], stored.get(str(col)))
        ]
        if len(numeric_candidates) == 1:
            value_col = numeric_candidates[0]
    if value_col is None:
        return computed("benchmark_corr_artifact_missing_value", artifact_path)

    normalized = frame[[era_col, value_col]].rename(columns={value_col: "value"}).copy()
    normalized["era"] = normalized[era_col]
    normalized = normalized[["era", "value"]].reset_index(drop=True)
    values = normalized["value"]
    if not _real_numeric_column(values) or not _any_real_value(values):
        # No real per-era correlation at all: refused when associated, otherwise computed from the frozen rows.
        return computed("benchmark_corr_artifact_no_numeric_values", artifact_path)
    # Rows are judged against the scored CORR eras by the caller (_scored_derivative_series), never sorted, dropped or
    # converted here: a malformed era key, or a missing, non-finite, out-of-range or conflicting value on a defined
    # scored era, must reach that one boundary in its native encoding (a Decimal is compared and rounded exactly).
    return normalized, {
        "mode": "shared_artifact",
        "target_col": target_col,
        "metadata_path": str(benchmark_metadata_path),
        "artifact_path": str(artifact_path),
    }


def _canonical_target_metric_key(
    *,
    metric_name: str,
    scoring_target_col: str,
    native_target_col: str,
    payout_target_col: str,
    aliases: dict[str, str],
) -> str:
    if scoring_target_col == native_target_col:
        return f"{metric_name}_native"
    if scoring_target_col == payout_target_col:
        return f"{metric_name}_ender20"
    alias = aliases.get(scoring_target_col, _target_metric_alias(scoring_target_col))
    return f"{metric_name}_{alias}"


def _canonical_contribution_metric_key(
    *,
    metric_name: str,
    scoring_target_col: str,
    payout_target_col: str,
    aliases: dict[str, str],
) -> str:
    if scoring_target_col == payout_target_col:
        return metric_name
    alias = aliases.get(scoring_target_col, _target_metric_alias(scoring_target_col))
    return f"{metric_name}_{alias}"


def _build_run_metric_series_frame(
    *,
    metric_frames: dict[str, pd.DataFrame],
    run_id: str,
    config_hash: str,
    seed: int | None,
    target_col: str,
    payout_target_col: str,
    prediction_col: str,
) -> pd.DataFrame:
    base_columns = [
        "run_id",
        "config_hash",
        "seed",
        "target_col",
        "payout_target_col",
        "prediction_col",
        "era",
        "metric_key",
        "series_type",
        "value",
    ]
    non_empty: list[tuple[str, pd.DataFrame]] = [
        (metric_key, metric_frames[metric_key])
        for metric_key in sorted(metric_frames.keys())
        if not metric_frames[metric_key].empty
    ]
    if not non_empty:
        return pd.DataFrame(columns=base_columns)

    first_era_dtype = non_empty[0][1]["era"].dtype
    first_val_dtype = non_empty[0][1]["value"].dtype
    uniform_fast = (
        isinstance(first_era_dtype, np.dtype)
        and isinstance(first_val_dtype, np.dtype)
        and np.issubdtype(first_val_dtype, np.floating)
        and all(df["era"].dtype == first_era_dtype and df["value"].dtype == first_val_dtype for _, df in non_empty)
    )
    if uniform_fast:
        era_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        metric_keys_col: list[str] = []
        series_types_col: list[str] = []
        for metric_key, per_era in non_empty:
            era_arr = per_era["era"].to_numpy(copy=False)
            val_arr = per_era["value"].to_numpy(copy=False)
            n = len(era_arr)
            era_list = era_arr.tolist()
            sort_keys = [_era_sort_key(e) for e in era_list]
            try:
                is_strictly_sorted = n <= 1 or all(
                    cast(Any, sort_keys[idx]) < cast(Any, sort_keys[idx + 1]) for idx in range(n - 1)
                )
            except TypeError:
                is_strictly_sorted = False
            if is_strictly_sorted:
                cum_era = era_arr
                if bool(np.isnan(val_arr).any()):
                    cum_vals = pd.Series(val_arr, copy=False).cumsum().to_numpy(copy=False)
                else:
                    cum_vals = np.cumsum(val_arr)
            else:
                cum_df = _cumulative_series_frame(per_era)
                cum_era = cum_df["era"].to_numpy(copy=False)
                cum_vals = cum_df["value"].to_numpy(copy=False)
            era_parts.append(era_arr)
            era_parts.append(cum_era)
            val_parts.append(val_arr)
            val_parts.append(cum_vals)
            metric_keys_col.extend([metric_key] * (2 * n))
            series_types_col.extend(["per_era"] * n)
            series_types_col.extend(["cumulative"] * n)
        return pd.DataFrame(
            {
                "run_id": run_id,
                "config_hash": config_hash,
                "seed": seed,
                "target_col": target_col,
                "payout_target_col": payout_target_col,
                "prediction_col": prediction_col,
                "era": np.concatenate(era_parts),
                "metric_key": metric_keys_col,
                "series_type": series_types_col,
                "value": np.concatenate(val_parts),
            }
        )

    frames: list[pd.DataFrame] = []
    for metric_key, per_era in non_empty:
        base = per_era[["era", "value"]].copy()
        base.insert(0, "series_type", "per_era")
        cumulative = _cumulative_series_frame(per_era)
        cumulative.insert(0, "series_type", "cumulative")
        combined = pd.concat([base, cumulative], ignore_index=True)
        combined.insert(0, "metric_key", metric_key)
        combined.insert(0, "prediction_col", prediction_col)
        combined.insert(0, "payout_target_col", payout_target_col)
        combined.insert(0, "target_col", target_col)
        combined.insert(0, "seed", seed)
        combined.insert(0, "config_hash", config_hash)
        combined.insert(0, "run_id", run_id)
        frames.append(combined[base_columns])
    return pd.concat(frames, ignore_index=True)


def load_custom_benchmark_predictions(
    predictions_path: str | Path,
    benchmark_name: str,
    pred_col: str = "prediction",
    era_col: str = "era",
    id_col: str = "id",
) -> tuple[pd.DataFrame, str]:
    """Load local predictions file and expose it as one benchmark column (inside a frozen binding, from its pinned,
    verified bytes rather than the path-keyed caches)."""
    spelling = runtime_spelling(predictions_path)
    resolved_path = spelling.resolve()
    anchor_alias(spelling, resolved_path)
    available_columns = _benchmark_columns(resolved_path)
    requested = [col for col in [pred_col, id_col, era_col] if col in available_columns]
    benchmark = _read_benchmark_table(resolved_path, columns=requested or None)
    if pred_col not in benchmark.columns:
        raise TrainingDataError(f"training_benchmark_predictions_missing_col:{pred_col}")
    if pred_col != benchmark_name:
        benchmark = benchmark.rename(columns={pred_col: benchmark_name})
    return benchmark, benchmark_name


def load_verified_benchmark_predictions(
    predictions_path: str | Path,
    benchmark_name: str,
    pred_col: str = "prediction",
    era_col: str = "era",
    id_col: str = "id",
    *,
    name: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    """Like load_custom_benchmark_predictions, but the sha256, schema and decoded frame all come from ONE read of
    the file's bytes, bypassing the path-keyed caches, and the digest of those bytes is returned with the frame.

    `predictions_path` is the file already selected (attach_baseline_predictions_frame selects the configured
    spelling once; it is never put through workspace selection again, which is not idempotent for a physical
    `.numereng` path beside a configured `db` store). When the active request already holds that file (the catalog
    producer pins its model-baseline selection, so a file that is also its benchmark is one image), the bytes are that
    image; otherwise one live read. For inputs bound to a frozen digest (the model baseline): a replacement before,
    during or after the read can only change the returned digest along with the frame, never pair one file's digest
    with another file's rows.

    `name` (the model baseline's configured name, as the kernel must look it up: baseline_predictions_name) makes a
    live read acquire the file THROUGH that name (acquire_named): the name's own lookup opens it, the descriptor must be
    the selected file while held, and the bytes come from it, unchanged while read. A held image (the producer's pin,
    or a saved replay's label image that is also the teacher) serves the bytes only once the name's own lookup reaches
    the held file with its pin-time status (reach_held), and still reaches it once they are read (still_held: the
    lifetime acquire_named holds a live name for): the image is shared, never the name's proof. A name that reaches no
    file, or another one, at either check is `training_data_file_not_found:<file>` like an unreadable file. Before
    repair-24 a held image was served without looking the name up, so `published/../train.parquet` with `published`
    missing attached the held label file; before repair-25 the name was checked only before the read, so a name lost
    just after that check was still served by the full saved API."""
    resolved_path = Path(predictions_path)
    if resolved_path.suffix.lower() != ".parquet":
        raise TrainingDataError(f"training_predictions_file_extension_not_supported:{resolved_path}")
    held = held_source(resolved_path)
    try:
        if held is not None:
            if name is not None:
                reach_held(name, held)
            content = PinnedReader(held).read()
            if name is not None:
                still_held(name, held)  # the name held for the read, as acquire_named holds a live name
        elif name is not None:
            chunks: list[bytes] = []
            acquire_named(name, resolved_path, chunks.append)
            content = b"".join(chunks)
        else:
            content = resolved_path.read_bytes()
    except (OSError, NameNotAcquired) as exc:
        raise TrainingDataError(f"training_data_file_not_found:{resolved_path}") from exc
    digest = hashlib.sha256(content).hexdigest()
    available_columns = _parquet_columns(lambda: io.BytesIO(content))
    requested = [col for col in [pred_col, id_col, era_col] if col in available_columns]
    try:
        benchmark = pd.read_parquet(io.BytesIO(content), columns=requested or None)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{resolved_path}") from exc
    if pred_col not in benchmark.columns:
        raise TrainingDataError(f"training_benchmark_predictions_missing_col:{pred_col}")
    if pred_col != benchmark_name:
        benchmark = benchmark.rename(columns={pred_col: benchmark_name})
    return benchmark, benchmark_name, digest


def ensure_full_benchmark_models(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> Path:
    """Ensure full benchmark model parquet exists in derived cache."""
    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    full_filename = resolve_variant_dataset_filename(
        dataset_variant=dataset_variant,
        filename="full_benchmark_models.parquet",
    )

    if dataset_variant == "downsampled":
        downsampled_full_benchmark_path = (version_root / full_filename).resolve()
        if downsampled_full_benchmark_path.exists():
            return downsampled_full_benchmark_path
        downsampled_full_benchmark_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_download(
            client,
            filename=f"{data_version}/{full_filename}",
            dest_path=str(downsampled_full_benchmark_path),
        )
        return downsampled_full_benchmark_path

    full_path = resolve_derived_dataset_path(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
        filename="full_benchmark_models.parquet",
    )
    if full_path.exists():
        return full_path

    train_filename = resolve_variant_dataset_filename(
        dataset_variant=dataset_variant,
        filename="train_benchmark_models.parquet",
    )
    validation_filename = resolve_variant_dataset_filename(
        dataset_variant=dataset_variant,
        filename="validation_benchmark_models.parquet",
    )
    validation_data_filename = resolve_variant_dataset_filename(
        dataset_variant=dataset_variant,
        filename="validation.parquet",
    )
    train_path = (version_root / train_filename).resolve()
    validation_path = (version_root / validation_filename).resolve()
    validation_data_path = (version_root / validation_data_filename).resolve()

    if not train_path.exists():
        train_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_download(
            client,
            filename=f"{data_version}/train_benchmark_models.parquet",
            dest_path=str(train_path),
        )

    if not validation_path.exists():
        validation_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_download(
            client,
            filename=f"{data_version}/validation_benchmark_models.parquet",
            dest_path=str(validation_path),
        )

    if not validation_data_path.exists():
        validation_data_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_download(
            client,
            filename=f"{data_version}/validation.parquet",
            dest_path=str(validation_data_path),
        )

    validation_meta = _read_parquet(validation_data_path, columns=["data_type"])
    validation_meta = validation_meta[validation_meta["data_type"] == "validation"]
    validation_ids = validation_meta.index

    train = _read_parquet(train_path)
    validation = _read_parquet(validation_path)
    if "id" in train.columns:
        train = train.set_index("id")
    if "id" in validation.columns:
        validation = validation.set_index("id")
    validation = validation.loc[validation.index.intersection(validation_ids)]

    full = pd.concat([train, validation], axis=0)
    full_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_parquet(full, full_path, index=True)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_write_failed:{full_path}") from exc
    return full_path


def resolve_benchmark_predictions_path(
    client: TrainingDataClient,
    data_version: str,
    split: str = "full",
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> Path:
    """Resolve local parquet path for benchmark model predictions."""
    if split == "full":
        return ensure_full_benchmark_models(
            client,
            data_version,
            dataset_variant=dataset_variant,
            data_root=data_root,
        )

    remote_name = f"{data_version}/{split}_benchmark_models.parquet"
    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    local_filename = resolve_variant_dataset_filename(
        dataset_variant=dataset_variant,
        filename=f"{split}_benchmark_models.parquet",
    )
    local_path = (version_root / local_filename).resolve()
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if not local_path.exists():
        _safe_download(client, filename=remote_name, dest_path=str(local_path))
    return local_path


def load_benchmark_predictions_from_path(
    benchmark_path: str | Path,
    benchmark_model: str,
    benchmark_name: str | None = None,
    prediction_cols: Sequence[str] | None = None,
    era_col: str = "era",
    id_col: str = "id",
    *,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> tuple[pd.DataFrame, str]:
    """Load benchmark predictions from local parquet path (inside a frozen binding, from its pinned, verified bytes
    rather than the path-keyed caches; index and join semantics are the same decode)."""
    spelling = data_path_spelling(benchmark_path, data_root=data_root)
    return _benchmark_predictions_at(
        spelling,
        spelling.resolve(),
        benchmark_model,
        benchmark_name=benchmark_name,
        prediction_cols=prediction_cols,
        era_col=era_col,
        id_col=id_col,
    )


def _benchmark_predictions_at(
    spelling: Path,
    path: Path,
    benchmark_model: str,
    *,
    benchmark_name: str | None,
    prediction_cols: Sequence[str] | None,
    era_col: str,
    id_col: str,
) -> tuple[pd.DataFrame, str]:
    """load_benchmark_predictions_from_path for an already selected file `path` named by `spelling`."""
    anchor_alias(spelling, path)
    columns = _benchmark_columns(path)
    raw_benchmark_col = _resolve_benchmark_column(columns, benchmark_model)
    benchmark_col = _resolve_benchmark_output_col(
        benchmark_name=benchmark_name,
        raw_benchmark_col=raw_benchmark_col,
        prediction_cols=prediction_cols,
    )

    read_cols = [raw_benchmark_col]
    if id_col in columns:
        read_cols.append(id_col)
    if era_col in columns:
        read_cols.append(era_col)

    benchmark = _read_benchmark_table(path, columns=read_cols)
    if raw_benchmark_col != benchmark_col:
        benchmark = benchmark.rename(columns={raw_benchmark_col: benchmark_col})

    if id_col in benchmark.columns:
        benchmark = benchmark.set_index(id_col)

    if benchmark.index.name is None:
        benchmark.index.name = id_col

    return benchmark, benchmark_col


def filter_common_benchmark_rows(
    frame: pd.DataFrame,
    *,
    source: BenchmarkSource,
    era_col: str,
    id_col: str,
    data_root: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Intersect research validation rows with unique, finite benchmark observations. `source` is already
    selected (resolve_benchmark_source: its predictions path is the file its configured name selected under the one
    data root), so it is read as is and never selected again; `data_root` is accepted for compatibility."""
    # Unlike metric column discovery, physical schema includes pandas index columns.
    pq = import_module("pyarrow.parquet")
    pinned = bound_benchmark(source.predictions_path)
    try:
        columns = pq.read_schema(source.predictions_path if pinned is None else PinnedReader(pinned)).names
    except (OSError, ValueError) as exc:
        raise TrainingDataError(f"training_benchmark_schema_unreadable:{source.predictions_path}") from exc
    missing = [col for col in (id_col, era_col) if col not in columns]
    if missing:
        raise TrainingDataError(f"training_benchmark_identity_columns_missing:{','.join(missing)}")
    benchmark, benchmark_col = _benchmark_predictions_at(
        source.predictions_path,
        source.predictions_path,
        source.pred_col,
        benchmark_name=source.name,
        prediction_cols=None,
        era_col=era_col,
        id_col=id_col,
    )
    if id_col == "numerai_ticker":
        dated_index(benchmark)
        dated_index(frame)
    elif benchmark.index.has_duplicates:
        # The scoring join is keyed by id, so even cross-era duplicate ids are ambiguous.
        raise TrainingDataError("training_benchmark_duplicate_ids")
    if benchmark.index.isna().any() or benchmark[era_col].isna().any():
        raise TrainingDataError("training_benchmark_identity_null")
    finite = np.isfinite(pd.to_numeric(benchmark[benchmark_col], errors="coerce").to_numpy(dtype=float))
    benchmark_keys = pd.MultiIndex.from_arrays([benchmark.index.astype(str), benchmark[era_col].astype(str)])
    row_keys = pd.MultiIndex.from_arrays([frame[id_col].astype(str), frame[era_col].astype(str)])
    present = row_keys.isin(benchmark_keys)
    eligible = row_keys.isin(benchmark_keys[finite])
    filtered = frame if eligible.all() else frame.loc[eligible]
    excluded_eras = set(frame[era_col].astype(str)) - set(filtered[era_col].astype(str))
    coverage: dict[str, object] = {
        "policy": "finite_benchmark_intersection",
        "label_population_rows": len(frame),
        "eligible_rows": len(filtered),
        "excluded_rows": int((~eligible).sum()),
        "excluded_missing_rows": int((~present).sum()),
        "excluded_nonfinite_rows": int((present & ~eligible).sum()),
        "excluded_eras": sorted(excluded_eras, key=_era_sort_key),
    }
    return filtered, coverage


def _assert_common_benchmark_population(
    frame: pd.DataFrame,
    *,
    era_filter: EraFilter | None,
    era_col: str,
    id_col: str,
    benchmark_col: str,
    payout_target_col: str,
    prediction_cols: Sequence[str],
) -> None:
    """Reject any post-join narrowing or nonfinite values in frozen research scores."""
    if era_filter is None or era_filter.row_keys is None:
        return
    keys = [f"{era}\0{row_id}" for era, row_id in zip(frame[era_col], frame[id_col], strict=True)]
    if len(keys) != len(era_filter.row_keys) or frozenset(keys) != era_filter.row_keys:
        raise TrainingDataError("training_scoring_common_benchmark_population_mismatch")
    columns = [benchmark_col, payout_target_col, *prediction_cols]
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise TrainingDataError("training_scoring_common_benchmark_nonfinite")


def resolve_meta_model_path(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    meta_model_data_path: str | Path | None = None,
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> Path:
    """Resolve local parquet path for meta model predictions."""
    return _meta_model_spelling(
        client,
        data_version,
        dataset_variant=dataset_variant,
        meta_model_data_path=meta_model_data_path,
        data_root=data_root,
    ).resolve()


def _meta_model_spelling(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str,
    meta_model_data_path: str | Path | None,
    data_root: Path,
) -> Path:
    """The meta-model path resolve_meta_model_path reads, symlinks kept (its own name for the call to anchor)."""
    if meta_model_data_path is not None:
        return data_path_spelling(meta_model_data_path, data_root=data_root)

    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    filename = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="meta_model.parquet")
    spelling = version_root / filename
    path = spelling.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _safe_download(client, filename=f"{data_version}/meta_model.parquet", dest_path=str(path))
    return spelling


def load_meta_model_predictions(
    client: TrainingDataClient,
    data_version: str,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    meta_model_col: str = DEFAULT_META_MODEL_COL,
    meta_model_data_path: str | Path | None = None,
    era_col: str = "era",
    id_col: str = "id",
    data_root: Path = DEFAULT_DATASETS_DIR,
) -> tuple[pd.DataFrame, str, Path]:
    """Load meta model predictions from local parquet path. When the meta-model is a file the call already holds
    (an alias of its scored predictions or a frozen input), the configured name itself is pinned beside the resolved
    file and verified when the call returns (anchor_alias)."""
    spelling = _meta_model_spelling(
        client,
        data_version,
        dataset_variant=dataset_variant,
        meta_model_data_path=meta_model_data_path,
        data_root=data_root,
    )
    path = spelling.resolve()
    anchor_alias(spelling, path)
    columns = _table_columns(path)
    resolved_col = _resolve_meta_model_column(columns, meta_model_col, era_col=era_col, id_col=id_col)

    read_cols = [resolved_col]
    if era_col in columns:
        read_cols.append(era_col)
    if "data_type" in columns:
        read_cols.append("data_type")
    if id_col in columns:
        read_cols.append(id_col)

    meta_model = _read_table(path, columns=read_cols)
    if id_col in meta_model.columns:
        meta_model = meta_model.set_index(id_col)

    if meta_model.index.name is None:
        meta_model.index.name = id_col

    return meta_model, resolved_col, path


def _extract_id_index(
    frame: pd.DataFrame,
    *,
    id_col: str,
    source_name: str | None,
    prefer_index: bool = True,
) -> pd.Index:
    if prefer_index:
        if frame.index.name == id_col:
            return frame.index
        if id_col in frame.columns:
            return pd.Index(frame[id_col])
    else:
        if id_col in frame.columns:
            return pd.Index(frame[id_col])
        if frame.index.name == id_col:
            return frame.index
    if source_name is None:
        raise TrainingDataError(f"training_predictions_missing_columns:{id_col}")
    raise TrainingDataError(f"training_{source_name}_missing_id_col:{id_col}")


def _era_series_equal_as_str(
    left: pd.Series,
    right: pd.Series,
    *,
    left_pos: np.ndarray,
    right_mask: np.ndarray | None = None,
) -> bool:
    l_dt = left.dtype
    r_dt = right.dtype
    if isinstance(l_dt, np.dtype) and l_dt == r_dt and np.issubdtype(l_dt, np.integer):
        l_arr = left.to_numpy(copy=False)[left_pos]
        r_arr = right.to_numpy(copy=False) if right_mask is None else right.to_numpy(copy=False)[right_mask]
        return bool(np.array_equal(l_arr, r_arr))
    if (l_dt == np.dtype("object") or isinstance(l_dt, pd.StringDtype)) and (
        r_dt == np.dtype("object") or isinstance(r_dt, pd.StringDtype)
    ):
        l_arr = left.to_numpy(copy=False)[left_pos]
        r_arr = right.to_numpy(copy=False) if right_mask is None else right.to_numpy(copy=False)[right_mask]
        if (
            pd.api.types.infer_dtype(l_arr, skipna=False) == "string"
            and pd.api.types.infer_dtype(r_arr, skipna=False) == "string"
        ):
            return bool(np.array_equal(l_arr, r_arr))
    l_slice = left.iloc[left_pos]
    r_slice = right if right_mask is None else right.iloc[right_mask]
    return bool(np.array_equal(l_slice.astype(str).to_numpy(), r_slice.astype(str).to_numpy()))


def _era_dtypes_compatible_for_exact_join(left_dtype: object, right_dtype: object) -> bool:
    left_str = left_dtype == np.dtype("object") or isinstance(left_dtype, pd.StringDtype)
    right_str = right_dtype == np.dtype("object") or isinstance(right_dtype, pd.StringDtype)
    if left_str and right_str:
        return True
    return isinstance(left_dtype, np.dtype) and isinstance(right_dtype, np.dtype) and left_dtype == right_dtype


def _build_attached_frame(
    predictions: pd.DataFrame,
    *,
    id_col: str,
    hit_mask: np.ndarray | None,
    new_columns: dict[str, Any],
) -> pd.DataFrame:
    """Attach aligned columns in `preds.reset_index()` column order (`id_col` first) preserving extension dtypes."""
    ordered_existing = [id_col, *[col for col in predictions.columns if col != id_col and col not in new_columns]]
    if hit_mask is None:
        data: dict[str, Any] = {col: predictions[col].array for col in ordered_existing}
    else:
        data = {col: predictions[col].array[hit_mask] for col in ordered_existing}
    data.update(new_columns)
    return pd.DataFrame(data)


@dataclass(frozen=True)
class _PredictionJoinContext:
    """Request-local precomputed join keys for one immutable Classic predictions frame."""

    pred_ids: pd.Index
    ids_unique_no_na: bool
    ids_all_strings: bool
    era_dtype: Any
    era_arr: np.ndarray
    era_no_na: bool
    era_all_strings: bool
    era_int_dtype: bool
    n_eras: int


def _build_prediction_join_context(
    predictions: pd.DataFrame,
    *,
    id_col: str,
    era_col: str,
) -> _PredictionJoinContext | None:
    if (
        id_col == "numerai_ticker"
        or predictions.empty
        or id_col not in predictions.columns
        or era_col not in predictions.columns
    ):
        return None
    pred_ids = pd.Index(predictions[id_col])
    ids_unique_no_na = bool(pred_ids.is_unique and not pred_ids.hasnans)
    id_dtype = pred_ids.dtype
    id_is_str_dtype = id_dtype == np.dtype("object") or isinstance(id_dtype, pd.StringDtype)
    ids_all_strings = bool(
        ids_unique_no_na
        and id_is_str_dtype
        and pd.api.types.infer_dtype(
            pred_ids.to_numpy(dtype=object if isinstance(id_dtype, pd.StringDtype) else None, copy=False),
            skipna=False,
        )
        == "string"
    )
    era_series = predictions[era_col]
    era_dtype = era_series.dtype
    era_no_na = not bool(era_series.isna().any())
    era_arr = era_series.to_numpy(dtype=object if isinstance(era_dtype, pd.StringDtype) else None, copy=False)
    era_is_str_dtype = era_dtype == np.dtype("object") or isinstance(era_dtype, pd.StringDtype)
    era_all_strings = bool(
        era_no_na and era_is_str_dtype and pd.api.types.infer_dtype(era_arr, skipna=False) == "string"
    )
    era_int_dtype = bool(isinstance(era_dtype, np.dtype) and np.issubdtype(era_dtype, np.integer))
    n_eras = int(era_series.nunique())
    return _PredictionJoinContext(
        pred_ids=pred_ids,
        ids_unique_no_na=ids_unique_no_na,
        ids_all_strings=ids_all_strings,
        era_dtype=era_dtype,
        era_arr=era_arr,
        era_no_na=era_no_na,
        era_all_strings=era_all_strings,
        era_int_dtype=era_int_dtype,
        n_eras=n_eras,
    )


def _validate_and_align_unique_join(
    join_ctx: _PredictionJoinContext | None,
    source: pd.DataFrame,
    *,
    coverage_source_name: str,
    era_col: str,
    id_col: str,
    min_overlap_ratio: float = 1.0,
    include_missing_counts: bool = False,
    allow_zero_overlap: bool = False,
) -> tuple[dict[str, int | float], np.ndarray, np.ndarray, bool] | None:
    """Fused unique-ID coverage validation and alignment indexer (returns None to fall back on edge cases)."""
    if join_ctx is None or not join_ctx.ids_unique_no_na or not join_ctx.era_no_na:
        return None
    if source.empty or era_col not in source.columns:
        return None
    if source.index.name == id_col and id_col in source.columns:
        return None  # preserve separate prefer_index=False vs prefer_index=True semantics
    if source.index.name == id_col:
        src_ids = source.index
    elif id_col in source.columns:
        src_ids = pd.Index(source[id_col])
    else:
        return None
    src_era_series = source[era_col]
    src_era_dtype = src_era_series.dtype
    if not (
        src_ids.is_unique
        and not src_ids.hasnans
        and not bool(src_era_series.isna().any())
        and _era_dtypes_compatible_for_exact_join(join_ctx.era_dtype, src_era_dtype)
    ):
        return None
    src_era_arr = src_era_series.to_numpy(
        dtype=object if isinstance(src_era_dtype, pd.StringDtype) else None,
        copy=False,
    )
    if join_ctx.era_all_strings:
        if pd.api.types.infer_dtype(src_era_arr, skipna=False) != "string":
            return None
    elif not (join_ctx.era_int_dtype and isinstance(src_era_dtype, np.dtype) and src_era_dtype == join_ctx.era_dtype):
        return None

    pos = src_ids.get_indexer(join_ctx.pred_ids)
    hit = pos >= 0
    all_hit = bool(hit.all())
    if all_hit:
        if not bool(np.array_equal(src_era_arr[pos], join_ctx.era_arr)):
            return None  # era mismatch on an ID hit -> let separate validate/attach enforce exact error order
        n_overlap = len(join_ctx.pred_ids)
    else:
        n_overlap = int(hit.sum())
        if n_overlap > 0 and not bool(np.array_equal(src_era_arr[pos[hit]], join_ctx.era_arr[hit])):
            return None

    n_pred = len(join_ctx.pred_ids)
    if n_overlap == 0 and not allow_zero_overlap:
        raise TrainingDataError(f"training_{coverage_source_name}_no_overlapping_ids")
    if n_overlap == 0:
        overlap_ratio = 0.0
    else:
        overlap_ratio = _validate_min_overlap_ratio(
            source_name=coverage_source_name,
            predictions_count=n_pred,
            source_count=len(src_ids),
            overlap_count=n_overlap,
            min_overlap_ratio=min_overlap_ratio,
        )
    n_missing = n_pred - n_overlap
    if n_overlap == n_pred:
        overlap_eras = join_ctx.n_eras
        missing_eras = 0
    elif n_overlap == 0:
        overlap_eras = 0
        missing_eras = join_ctx.n_eras
    else:
        overlap_eras = int(pd.Series(join_ctx.era_arr[hit], copy=False).nunique())
        missing_eras = int(pd.Series(join_ctx.era_arr[~hit], copy=False).nunique())
    stats: dict[str, int | float] = {
        f"{coverage_source_name}_source_rows": int(len(src_ids)),
        f"{coverage_source_name}_overlap_rows": int(n_overlap),
        f"{coverage_source_name}_overlap_eras": int(overlap_eras),
        f"{coverage_source_name}_overlap_ratio": float(overlap_ratio),
    }
    if include_missing_counts:
        stats[f"{coverage_source_name}_missing_rows"] = int(n_missing)
        stats[f"{coverage_source_name}_missing_eras"] = int(missing_eras)
    return stats, pos, hit, all_hit


def _is_plain_arrow_string_type(dtype: pa.DataType) -> bool:
    return bool(pa.types.is_string(dtype) or pa.types.is_large_string(dtype))


def _arrow_schema_plain_for_columns(schema: pa.Schema, requested_cols: Sequence[str]) -> bool:
    """True when Parquet schema decodes every requested column directly from its own physical field."""
    names = schema.names
    if len(set(names)) != len(names):
        return False
    raw_meta = (schema.metadata or {}).get(b"pandas")
    if raw_meta is None:
        return True
    try:
        meta = json.loads(raw_meta.decode("utf-8"))
    except Exception:
        return False
    if not isinstance(meta, dict):
        return False
    for entry in meta.get("index_columns", []):
        if isinstance(entry, str):
            return False
        if not (isinstance(entry, dict) and entry.get("kind") == "range"):
            return False
    col_entries = meta.get("columns")
    if not isinstance(col_entries, list) or len(col_entries) != len(names):
        return False
    by_name: dict[str, dict[str, Any]] = {}
    for item in col_entries:
        if not isinstance(item, dict):
            return False
        field_name = item.get("field_name")
        col_name = item.get("name")
        if not isinstance(field_name, str) or field_name != col_name:
            return False
        by_name[field_name] = item
    for col in requested_cols:
        info = by_name.get(col)
        if info is None:
            return False
        arrow_type = schema.field(col).type
        pd_type = info.get("pandas_type")
        np_type = info.get("numpy_type")
        if _is_plain_arrow_string_type(arrow_type):
            if not (pd_type == "unicode" and np_type == "object"):
                return False
        elif arrow_type == pa.float32():
            if np_type != "float32":
                return False
        elif arrow_type == pa.float64():
            if np_type != "float64":
                return False
        elif pa.types.is_integer(arrow_type):
            if np_type != str(arrow_type):
                return False
        else:
            return False
    return True


@dataclass
class _ArrowSourceBundle:
    """Single-pass Arrow source data aligned 1-to-1 to predictions rows for targets and/or FNC features."""

    n_source_rows: int
    pos: np.ndarray
    available_columns: set[str]
    target_arrays: dict[str, np.ndarray]
    feature_arrays: list[np.ndarray]
    feature_matrix_f32: np.ndarray | None = None


_ARROW_FEATURE_COL_GROUP = 16


def _try_load_arrow_source_bundle(
    source_paths: Sequence[Path],
    *,
    join_ctx: _PredictionJoinContext | None,
    era_col: str,
    id_col: str,
    missing_targets: Sequence[str],
    optional_targets: set[str],
    feature_cols: Sequence[str],
    include_validation_only: bool,
) -> _ArrowSourceBundle | None:
    """Bounded column-grouped Arrow reader for plain Parquet dataset sources; returns None to fall back."""
    if (
        include_validation_only
        or labels_bound()
        or _BOUND_SOURCES.get() is not None
        or not source_paths
        or join_ctx is None
        or not join_ctx.ids_unique_no_na
        or not join_ctx.ids_all_strings
        or not join_ctx.era_no_na
        or not (join_ctx.era_all_strings or join_ctx.era_int_dtype)
    ):
        return None

    n_pred = len(join_ctx.pred_ids)
    max_direct_rows = max(200_000, 4 * n_pred)
    try:
        parquet_files: list[pq.ParquetFile] = []
        total_file_rows = 0
        present_targets: list[str] | None = None
        all_features_f32 = True
        for path in source_paths:
            pf = pq.ParquetFile(path)
            total_file_rows += pf.metadata.num_rows
            if total_file_rows > max_direct_rows:
                return None
            schema = pf.schema_arrow
            schema_names = set(schema.names)
            if era_col not in schema_names or id_col not in schema_names:
                return None
            if any(col not in schema_names for col in feature_cols):
                return None
            file_targets = [col for col in missing_targets if col in schema_names]
            if any(col not in schema_names and col not in optional_targets for col in missing_targets):
                return None
            if present_targets is None:
                present_targets = file_targets
            elif file_targets != present_targets:
                return None
            id_type = schema.field(id_col).type
            if not _is_plain_arrow_string_type(id_type):
                return None
            era_type = schema.field(era_col).type
            if join_ctx.era_all_strings:
                if not _is_plain_arrow_string_type(era_type):
                    return None
            else:
                if not pa.types.is_integer(era_type) or np.dtype(era_type.to_pandas_dtype()) != join_ctx.era_dtype:
                    return None
            for col in file_targets:
                ftype = schema.field(col).type
                if ftype != pa.float32() and ftype != pa.float64():
                    return None
            for col in feature_cols:
                ftype = schema.field(col).type
                if ftype == pa.float32():
                    continue
                if ftype == pa.float64():
                    all_features_f32 = False
                else:
                    return None
            req_cols = list(dict.fromkeys([era_col, id_col, *file_targets, *feature_cols]))
            if not _arrow_schema_plain_for_columns(schema, req_cols):
                return None
            parquet_files.append(pf)

        assert present_targets is not None
        meta_cols = list(dict.fromkeys([era_col, id_col, *present_targets]))
        pred_ids_np = join_ctx.pred_ids.to_numpy(
            dtype=object if isinstance(join_ctx.pred_ids.dtype, pd.StringDtype) else None,
            copy=False,
        )
        first_schema = parquet_files[0].schema_arrow
        id_arrow_type = (
            pa.large_string()
            if any(pa.types.is_large_string(pf.schema_arrow.field(id_col).type) for pf in parquet_files)
            else pa.string()
        )
        era_arrow_type = (
            (
                pa.large_string()
                if any(pa.types.is_large_string(pf.schema_arrow.field(era_col).type) for pf in parquet_files)
                else pa.string()
            )
            if join_ctx.era_all_strings
            else first_schema.field(era_col).type
        )
        pred_ids_pa = pa.array(pred_ids_np, type=id_arrow_type)
        pred_era_pa = pa.array(join_ctx.era_arr, type=era_arrow_type)

        # Step 1: Read only metadata + target columns first to validate alignment and compute row masks.
        # Each entry in `rg_specs` is `(pf, rg_idx, keep_mask_np_or_None, kept_count)`.
        rg_specs: list[tuple[pq.ParquetFile, int, np.ndarray | None, int]] = []
        if len(parquet_files) == 1 and total_file_rows == n_pred:
            pf = parquet_files[0]
            meta_tbl = (
                pf.read_row_group(0, columns=meta_cols, use_threads=False)
                if pf.num_row_groups == 1
                else pf.read(columns=meta_cols, use_threads=False)
            )
            src_id_col = meta_tbl.column(id_col)
            src_era_col = meta_tbl.column(era_col)
            src_id = src_id_col.chunk(0) if src_id_col.num_chunks == 1 else src_id_col.combine_chunks()
            src_era = src_era_col.chunk(0) if src_era_col.num_chunks == 1 else src_era_col.combine_chunks()
            if src_id.null_count > 0 or src_era.null_count > 0:
                return None
            if len(_pc.unique(src_id)) != n_pred:
                return None
            pos_pa = _pc.index_in(pred_ids_pa, value_set=src_id)
            if pos_pa.null_count > 0:
                return None
            if not src_era.take(pos_pa).equals(pred_era_pa):
                return None
            pos = pos_pa.to_numpy(zero_copy_only=False).astype(np.intp, copy=False)
            n_src = n_pred
            for rg_idx in range(pf.num_row_groups):
                rg_rows = pf.metadata.row_group(rg_idx).num_rows
                if rg_rows > 0:
                    rg_specs.append((pf, rg_idx, None, rg_rows))
        else:
            eras_pa = _pc.unique(pred_era_pa)
            meta_chunks: list[pa.Table] = []
            for pf in parquet_files:
                for rg_idx in range(pf.num_row_groups):
                    rg_rows = pf.metadata.row_group(rg_idx).num_rows
                    if rg_rows == 0:
                        continue
                    tbl = pf.read_row_group(rg_idx, columns=meta_cols, use_threads=False)
                    c_era = tbl.column(era_col).combine_chunks()
                    c_id = tbl.column(id_col).combine_chunks()
                    if c_era.null_count > 0 or c_id.null_count > 0:
                        return None
                    if c_era.type != era_arrow_type:
                        c_era = _pc.cast(c_era, era_arrow_type)
                    if c_id.type != id_arrow_type:
                        c_id = _pc.cast(c_id, id_arrow_type)
                    keep = _pc.and_(_pc.is_in(c_era, value_set=eras_pa), _pc.is_in(c_id, value_set=pred_ids_pa))
                    keep_count = int(_pc.sum(keep).as_py() or 0)
                    if keep_count == 0:
                        continue
                    if keep_count == rg_rows:
                        meta_chunks.append(tbl)
                        rg_specs.append((pf, rg_idx, None, rg_rows))
                    else:
                        meta_chunks.append(tbl.filter(keep))
                        rg_specs.append((pf, rg_idx, keep.to_numpy(zero_copy_only=False), keep_count))
            if not meta_chunks:
                return None
            if len(meta_chunks) == 1:
                meta_tbl = meta_chunks[0]
            elif all(chunk.schema == meta_chunks[0].schema for chunk in meta_chunks[1:]):
                meta_tbl = pa.concat_tables(meta_chunks)
            else:
                for col in present_targets:
                    col_types = {chunk.schema.field(col).type for chunk in meta_chunks}
                    if len(col_types) > 1:
                        for chunk in meta_chunks:
                            if chunk.schema.field(col).type == pa.float64():
                                arr = chunk.column(col).combine_chunks()
                                if arr.null_count == len(arr) or bool(
                                    _pc.all(_pc.or_kleene(_pc.is_null(arr), _pc.is_nan(arr))).as_py()
                                ):
                                    return None
                meta_tbl = pa.concat_tables(meta_chunks, promote_options="permissive")
            n_src = meta_tbl.num_rows
            src_id = meta_tbl.column(id_col).combine_chunks()
            src_era = meta_tbl.column(era_col).combine_chunks()
            if src_id.type != id_arrow_type:
                src_id = _pc.cast(src_id, id_arrow_type)
            if src_era.type != era_arrow_type:
                src_era = _pc.cast(src_era, era_arrow_type)
            if len(_pc.unique(src_id)) != n_src:
                return None
            pos_pa = _pc.index_in(pred_ids_pa, value_set=src_id)
            if pos_pa.null_count > 0:
                return None
            if not src_era.take(pos_pa).equals(pred_era_pa):
                return None
            pos = pos_pa.to_numpy(zero_copy_only=False).astype(np.intp, copy=False)

        target_arrays: dict[str, np.ndarray] = {}
        for col in present_targets:
            t_col = meta_tbl.column(col)
            raw = (
                t_col.chunk(0).to_numpy(zero_copy_only=False)
                if t_col.num_chunks == 1
                else t_col.combine_chunks().to_numpy(zero_copy_only=False)
            )
            target_arrays[col] = raw[pos]
        del meta_tbl

        # Step 2: Stream feature columns in cache-resident groups of 16 directly into compact NumPy storage.
        n_feat = len(feature_cols)
        feature_arrays: list[np.ndarray] = []
        feature_matrix_f32: np.ndarray | None = None
        if n_feat > 0:
            storage_dtype = np.float32 if all_features_f32 else np.float64
            storage = np.empty((n_feat, n_src), dtype=storage_dtype)
            for start in range(0, n_feat, _ARROW_FEATURE_COL_GROUP):
                group_cols = list(feature_cols[start : start + _ARROW_FEATURE_COL_GROUP])
                row_cursor = 0
                for pf, rg_idx, keep_mask, kept_count in rg_specs:
                    sub = pf.read_row_group(rg_idx, columns=group_cols, use_threads=False)
                    stop = row_cursor + kept_count
                    for offset_idx in range(len(group_cols)):
                        col_arr = sub.column(offset_idx)
                        raw = (
                            col_arr.chunk(0).to_numpy(zero_copy_only=False)
                            if col_arr.num_chunks == 1
                            else col_arr.combine_chunks().to_numpy(zero_copy_only=False)
                        )
                        storage[start + offset_idx, row_cursor:stop] = raw if keep_mask is None else raw[keep_mask]
                    del sub
                    row_cursor = stop
            if all_features_f32:
                feature_matrix_f32 = storage
            feature_arrays = [storage[idx] for idx in range(n_feat)]

        return _ArrowSourceBundle(
            n_source_rows=n_src,
            pos=pos,
            available_columns=set([*meta_cols, *feature_cols]),
            target_arrays=target_arrays,
            feature_arrays=feature_arrays,
            feature_matrix_f32=feature_matrix_f32,
        )
    except Exception:
        return None


def attach_benchmark_predictions(
    predictions: pd.DataFrame,
    benchmark: pd.DataFrame,
    benchmark_col: str,
    era_col: str = "era",
    id_col: str = "id",
    min_overlap_ratio: float = 0.0,
) -> pd.DataFrame:
    """Align and attach benchmark predictions to model predictions."""
    if id_col == "numerai_ticker":
        return attach_dated_columns(predictions, benchmark, [benchmark_col], min_overlap_ratio=min_overlap_ratio)
    if id_col in predictions.columns:
        pred_ids = pd.Index(predictions[id_col])
        bench_ids = _extract_id_index(benchmark, id_col=id_col, source_name="benchmark")
        if pred_ids.is_unique and bench_ids.is_unique and not pred_ids.hasnans and not bench_ids.hasnans:
            pos = bench_ids.get_indexer(pred_ids)
            hit = pos >= 0
            overlap_count = int(hit.sum())
            if overlap_count == 0:
                raise TrainingDataError("training_benchmark_no_overlapping_ids")
            _validate_min_overlap_ratio(
                source_name="benchmark",
                predictions_count=len(pred_ids),
                source_count=len(bench_ids),
                overlap_count=overlap_count,
                min_overlap_ratio=min_overlap_ratio,
            )
            all_hit = overlap_count == len(pred_ids)
            aligned_pos = pos if all_hit else pos[hit]
            if era_col in benchmark.columns and not _era_series_equal_as_str(
                benchmark[era_col],
                predictions[era_col],
                left_pos=aligned_pos,
                right_mask=None if all_hit else hit,
            ):
                raise TrainingDataError("training_benchmark_eras_misaligned")
            bench_vals = benchmark[benchmark_col].array.take(aligned_pos)
            return _build_attached_frame(
                predictions,
                id_col=id_col,
                hit_mask=None if all_hit else hit,
                new_columns={benchmark_col: bench_vals},
            )

        preds = predictions.set_index(id_col)
        bench = benchmark

        if bench.index.name != id_col:
            if id_col in bench.columns:
                bench = bench.set_index(id_col)
            else:
                raise TrainingDataError(f"training_benchmark_missing_id_col:{id_col}")

        common_ids = preds.index.intersection(bench.index)
        if common_ids.empty:
            raise TrainingDataError("training_benchmark_no_overlapping_ids")
        _validate_min_overlap_ratio(
            source_name="benchmark",
            predictions_count=len(preds.index),
            source_count=len(bench.index),
            overlap_count=len(common_ids),
            min_overlap_ratio=min_overlap_ratio,
        )

        preds = preds.loc[common_ids]
        bench = bench.loc[common_ids]

        if era_col in bench.columns and not np.array_equal(
            bench[era_col].astype(str).to_numpy(),
            preds[era_col].astype(str).to_numpy(),
        ):
            raise TrainingDataError("training_benchmark_eras_misaligned")

        preds[benchmark_col] = bench[benchmark_col].to_numpy()
        return preds.reset_index()

    bench = benchmark[benchmark[era_col].isin(predictions[era_col])]
    if len(bench) != len(predictions):
        raise TrainingDataError("training_benchmark_rows_mismatch")

    if not np.array_equal(bench[era_col].to_numpy(), predictions[era_col].to_numpy()):
        raise TrainingDataError("training_benchmark_eras_misaligned")

    enriched = predictions.copy()
    enriched[benchmark_col] = bench[benchmark_col].to_numpy()
    return enriched


def attach_meta_model_predictions(
    predictions: pd.DataFrame,
    meta_model: pd.DataFrame,
    meta_model_col: str,
    *,
    era_col: str = "era",
    id_col: str = "id",
    min_overlap_ratio: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Align and attach meta model predictions to model predictions."""
    if id_col == "numerai_ticker":
        attached = attach_dated_columns(predictions, meta_model, [meta_model_col], min_overlap_ratio=min_overlap_ratio)
        return attached, {
            "predictions_rows": len(predictions),
            "meta_source_rows": len(meta_model),
            "meta_overlap_rows": len(attached),
            "meta_overlap_eras": int(attached[era_col].nunique()),
            "meta_overlap_ratio": len(attached) / len(predictions),
        }
    if id_col not in predictions.columns:
        raise TrainingDataError(f"training_predictions_missing_columns:{id_col}")

    pred_ids = pd.Index(predictions[id_col])
    meta_ids = _extract_id_index(meta_model, id_col=id_col, source_name="meta_model")
    if pred_ids.is_unique and meta_ids.is_unique and not pred_ids.hasnans and not meta_ids.hasnans:
        pos = meta_ids.get_indexer(pred_ids)
        hit = pos >= 0
        overlap_count = int(hit.sum())
        if overlap_count == 0:
            raise TrainingDataError("training_meta_model_no_overlapping_ids")
        overlap_ratio = _validate_min_overlap_ratio(
            source_name="meta_model",
            predictions_count=len(pred_ids),
            source_count=len(meta_ids),
            overlap_count=overlap_count,
            min_overlap_ratio=min_overlap_ratio,
        )
        all_hit = overlap_count == len(pred_ids)
        aligned_pos = pos if all_hit else pos[hit]
        if era_col in meta_model.columns and not _era_series_equal_as_str(
            meta_model[era_col],
            predictions[era_col],
            left_pos=aligned_pos,
            right_mask=None if all_hit else hit,
        ):
            raise TrainingDataError("training_meta_model_eras_misaligned")
        meta_vals = meta_model[meta_model_col].array.take(aligned_pos)
        attached = _build_attached_frame(
            predictions,
            id_col=id_col,
            hit_mask=None if all_hit else hit,
            new_columns={meta_model_col: meta_vals},
        )
        stats = {
            "predictions_rows": int(len(predictions)),
            "meta_source_rows": int(len(meta_model)),
            "meta_overlap_rows": int(overlap_count),
            "meta_overlap_eras": int(attached[era_col].nunique()) if era_col in attached.columns else 0,
            "meta_overlap_ratio": float(overlap_ratio),
        }
        return attached, stats

    preds = predictions.set_index(id_col)
    meta = meta_model
    if meta.index.name != id_col:
        if id_col in meta.columns:
            meta = meta.set_index(id_col)
        else:
            raise TrainingDataError(f"training_meta_model_missing_id_col:{id_col}")

    common_ids = preds.index.intersection(meta.index)
    if common_ids.empty:
        raise TrainingDataError("training_meta_model_no_overlapping_ids")
    overlap_ratio = _validate_min_overlap_ratio(
        source_name="meta_model",
        predictions_count=len(preds.index),
        source_count=len(meta.index),
        overlap_count=len(common_ids),
        min_overlap_ratio=min_overlap_ratio,
    )

    preds = preds.loc[common_ids]
    meta = meta.loc[common_ids]
    if era_col in meta.columns and not np.array_equal(
        meta[era_col].astype(str).to_numpy(),
        preds[era_col].astype(str).to_numpy(),
    ):
        raise TrainingDataError("training_meta_model_eras_misaligned")

    preds[meta_model_col] = meta[meta_model_col].to_numpy()
    attached = preds.reset_index()
    stats = {
        "predictions_rows": int(len(predictions)),
        "meta_source_rows": int(len(meta_model)),
        "meta_overlap_rows": int(len(common_ids)),
        "meta_overlap_eras": int(attached[era_col].nunique()) if era_col in attached.columns else 0,
        "meta_overlap_ratio": float(overlap_ratio),
    }
    return attached, stats


def validate_join_source_coverage(
    predictions: pd.DataFrame,
    source: pd.DataFrame,
    *,
    source_name: str,
    era_col: str,
    id_col: str,
    min_overlap_ratio: float = 1.0,
    include_missing_counts: bool = False,
    allow_zero_overlap: bool = False,
) -> dict[str, int | float]:
    """Validate `(id, era)` coverage for one scoring join source."""
    if id_col != "numerai_ticker":
        pred_ids = _extract_id_index(predictions, id_col=id_col, source_name=None, prefer_index=False)
        if era_col not in predictions.columns:
            raise TrainingDataError(f"training_predictions_missing_columns:{era_col}")
        src_ids = _extract_id_index(source, id_col=id_col, source_name=source_name, prefer_index=False)
        if era_col not in source.columns:
            raise TrainingDataError(f"training_{source_name}_missing_era_col:{era_col}")
        pred_era_series = predictions[era_col]
        src_era_series = source[era_col]
        if (
            len(pred_ids) > 0
            and len(src_ids) > 0
            and pred_ids.is_unique
            and src_ids.is_unique
            and not pred_ids.hasnans
            and not src_ids.hasnans
            and not bool(pred_era_series.isna().any())
            and not bool(src_era_series.isna().any())
            and _era_dtypes_compatible_for_exact_join(pred_era_series.dtype, src_era_series.dtype)
        ):
            pos = src_ids.get_indexer(pred_ids)
            hit = pos >= 0
            pred_era_arr = pred_era_series.to_numpy(
                dtype=object if isinstance(pred_era_series.dtype, pd.StringDtype) else None, copy=False
            )
            src_era_arr = src_era_series.to_numpy(
                dtype=object if isinstance(src_era_series.dtype, pd.StringDtype) else None, copy=False
            )
            if bool(hit.all()):
                matched = src_era_arr[pos] == pred_era_arr
            else:
                matched = hit.copy()
                if bool(hit.any()):
                    matched[hit] = src_era_arr[pos[hit]] == pred_era_arr[hit]
            n_pred = len(pred_ids)
            n_overlap = int(matched.sum())
            if n_overlap == 0 and not allow_zero_overlap:
                raise TrainingDataError(f"training_{source_name}_no_overlapping_ids")
            if n_overlap == 0:
                overlap_ratio = 0.0
            else:
                overlap_ratio = _validate_min_overlap_ratio(
                    source_name=source_name,
                    predictions_count=n_pred,
                    source_count=len(src_ids),
                    overlap_count=n_overlap,
                    min_overlap_ratio=min_overlap_ratio,
                )
            n_missing = n_pred - n_overlap
            if n_overlap == n_pred:
                overlap_eras = int(pred_era_series.nunique())
                missing_eras = 0
            elif n_overlap == 0:
                overlap_eras = 0
                missing_eras = int(pred_era_series.nunique())
            else:
                overlap_eras = int(pd.Series(pred_era_arr[matched], copy=False).nunique())
                missing_eras = int(pd.Series(pred_era_arr[~matched], copy=False).nunique())
            stats: dict[str, int | float] = {
                f"{source_name}_source_rows": int(len(src_ids)),
                f"{source_name}_overlap_rows": int(n_overlap),
                f"{source_name}_overlap_eras": int(overlap_eras),
                f"{source_name}_overlap_ratio": float(overlap_ratio),
            }
            if include_missing_counts:
                stats[f"{source_name}_missing_rows"] = int(n_missing)
                stats[f"{source_name}_missing_eras"] = int(missing_eras)
            return stats

    prediction_frame = _normalize_join_keys_frame(predictions, id_col=id_col, era_col=era_col, source_name=None)
    source_frame = _normalize_join_keys_frame(source, id_col=id_col, era_col=era_col, source_name=source_name)

    prediction_keys = prediction_frame[[id_col, era_col]].copy()
    source_keys = source_frame[[id_col, era_col]].copy()
    prediction_key_index = pd.MultiIndex.from_frame(prediction_keys)
    source_key_index = pd.MultiIndex.from_frame(source_keys)
    overlap = prediction_key_index.intersection(source_key_index)
    missing = prediction_key_index.difference(source_key_index)
    if overlap.empty and not allow_zero_overlap:
        raise TrainingDataError(f"training_{source_name}_no_overlapping_ids")
    if overlap.empty:
        overlap_ratio = 0.0
    else:
        overlap_ratio = _validate_min_overlap_ratio(
            source_name=source_name,
            predictions_count=len(prediction_key_index),
            source_count=len(source_key_index),
            overlap_count=len(overlap),
            min_overlap_ratio=min_overlap_ratio,
        )

    stats = {
        f"{source_name}_source_rows": int(len(source_keys)),
        f"{source_name}_overlap_rows": int(len(overlap)),
        f"{source_name}_overlap_eras": int(overlap.to_frame(index=False)[era_col].nunique()),
        f"{source_name}_overlap_ratio": float(overlap_ratio),
    }
    if include_missing_counts:
        stats[f"{source_name}_missing_rows"] = int(len(missing))
        stats[f"{source_name}_missing_eras"] = (
            int(missing.to_frame(index=False)[era_col].nunique()) if len(missing) else 0
        )
    return stats


def _normalize_join_keys_frame(
    frame: pd.DataFrame,
    *,
    id_col: str,
    era_col: str,
    source_name: str | None,
) -> pd.DataFrame:
    normalized = frame
    if id_col == "numerai_ticker":
        return dated_index(frame).reset_index()
    if id_col not in normalized.columns:
        if normalized.index.name == id_col:
            normalized = normalized.reset_index()
        else:
            if source_name is None:
                raise TrainingDataError(f"training_predictions_missing_columns:{id_col}")
            raise TrainingDataError(f"training_{source_name}_missing_id_col:{id_col}")
    if era_col not in normalized.columns:
        if source_name is None:
            raise TrainingDataError(f"training_predictions_missing_columns:{era_col}")
        raise TrainingDataError(f"training_{source_name}_missing_era_col:{era_col}")
    return normalized


def resolve_fnc_feature_columns(
    *,
    client: TrainingDataClient,
    data_version: str,
    dataset_variant: str,
    scoring_policy: ResolvedScoringPolicy,
    data_root: Path,
) -> list[str]:
    """Resolve feature columns used as neutralizers for FNC. Inside a frozen binding that recorded the catalog's
    digest, the selection is decoded from the frozen features.json bytes (bound_feature_catalog), never a live file."""
    version_root = resolve_data_version_root(
        data_root=data_root, data_version=data_version, dataset_variant=dataset_variant
    )
    catalog = version_root / resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="features.json")
    pinned = bound_feature_catalog(catalog)
    if pinned is not None:
        try:
            metadata = json.loads(PinnedReader(pinned).readall().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrainingDataError("training_features_json_invalid") from exc
        return feature_set_columns(metadata, scoring_policy.fnc_feature_set)
    return load_features(
        client,
        data_version,
        scoring_policy.fnc_feature_set,
        dataset_variant=dataset_variant,
        data_root=data_root,
    )


def resolve_fnc_source_paths(
    *,
    client: TrainingDataClient,
    data_version: str,
    dataset_variant: str,
    feature_source_paths: Sequence[Path] | None,
    dataset_scope: str,
    data_root: Path,
) -> tuple[tuple[Path, ...], bool]:
    """Resolve fold-lazy source paths and validation-row filter policy for FNC feature reads."""
    if feature_source_paths:
        source_paths = tuple(path.expanduser().resolve() for path in feature_source_paths)
    else:
        source_paths = resolve_fold_lazy_source_paths(
            client,
            data_version,
            dataset_variant=dataset_variant,
            dataset_scope=dataset_scope,
            data_root=data_root,
        )
    # Predictions define the evaluation population. Filtering source rows to the
    # validation split would drop training-era OOF or full-history refit IDs.
    return source_paths, False


def attach_fnc_features(
    predictions: pd.DataFrame,
    feature_frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    era_col: str,
    id_col: str,
) -> pd.DataFrame:
    """Attach feature neutralizer columns to prediction rows by id and validate era alignment."""
    if id_col == "numerai_ticker":
        return attach_dated_columns(predictions, feature_frame, feature_cols)
    if id_col not in predictions.columns:
        raise TrainingDataError(f"training_predictions_missing_columns:{id_col}")

    preds = predictions.set_index(id_col)
    features = feature_frame
    if features.index.name != id_col:
        if id_col in features.columns:
            features = features.set_index(id_col)
        else:
            raise TrainingDataError(f"training_fnc_missing_id_col:{id_col}")

    common_ids = preds.index.intersection(features.index)
    if common_ids.empty:
        raise TrainingDataError("training_fnc_no_overlapping_ids")
    if len(common_ids) != len(preds.index):
        raise TrainingDataError(
            "training_fnc_partial_id_overlap:"
            f"predictions={len(preds.index)},features={len(features.index)},overlap={len(common_ids)}"
        )

    preds = preds.loc[common_ids]
    features = features.loc[common_ids]

    if era_col in features.columns and not np.array_equal(
        features[era_col].astype(str).to_numpy(),
        preds[era_col].astype(str).to_numpy(),
    ):
        raise TrainingDataError("training_fnc_eras_misaligned")

    resolved_feature_cols = [str(col) for col in feature_cols]
    missing_features = [col for col in resolved_feature_cols if col not in features.columns]
    if missing_features:
        raise TrainingDataError(f"training_fnc_missing_feature_cols:{','.join(missing_features)}")

    # Attach the full neutralizer block in one shot to avoid pandas fragmentation warnings
    # from repeated internal column insertions.
    if any(col in preds.columns for col in resolved_feature_cols):
        preds = preds.drop(columns=[col for col in resolved_feature_cols if col in preds.columns])
    feature_block = features[resolved_feature_cols]
    attached = pd.concat([preds, feature_block], axis=1)
    return attached.reset_index()


def attach_scoring_targets(
    predictions: pd.DataFrame,
    target_frame: pd.DataFrame,
    *,
    target_cols: Sequence[str],
    era_col: str,
    id_col: str,
) -> pd.DataFrame:
    """Attach target columns to prediction rows by id and validate full coverage."""
    if id_col == "numerai_ticker":
        return attach_dated_columns(predictions, target_frame, target_cols)
    if id_col not in predictions.columns:
        raise TrainingDataError(f"training_predictions_missing_columns:{id_col}")

    pred_ids = pd.Index(predictions[id_col])
    target_ids = _extract_id_index(target_frame, id_col=id_col, source_name="scoring_target")
    if pred_ids.is_unique and target_ids.is_unique and not pred_ids.hasnans and not target_ids.hasnans:
        pos = target_ids.get_indexer(pred_ids)
        overlap_count = int((pos >= 0).sum())
        if overlap_count == 0:
            raise TrainingDataError("training_scoring_target_no_overlapping_ids")
        if overlap_count != len(pred_ids):
            raise TrainingDataError(
                "training_scoring_target_partial_id_overlap:"
                f"predictions={len(pred_ids)},targets={len(target_ids)},overlap={overlap_count}"
            )
        if era_col in target_frame.columns and not _era_series_equal_as_str(
            target_frame[era_col],
            predictions[era_col],
            left_pos=pos,
        ):
            raise TrainingDataError("training_scoring_target_eras_misaligned")
        resolved_target_cols = [str(col) for col in target_cols]
        missing_targets = [col for col in resolved_target_cols if col not in target_frame.columns]
        if missing_targets:
            raise TrainingDataError(f"training_scoring_target_missing_cols:{','.join(missing_targets)}")
        new_cols = {col: target_frame[col].array.take(pos) for col in resolved_target_cols}
        return _build_attached_frame(predictions, id_col=id_col, hit_mask=None, new_columns=new_cols)

    preds = predictions.set_index(id_col)
    targets = target_frame
    if targets.index.name != id_col:
        if id_col in targets.columns:
            targets = targets.set_index(id_col)
        else:
            raise TrainingDataError(f"training_scoring_target_missing_id_col:{id_col}")

    common_ids = preds.index.intersection(targets.index)
    if common_ids.empty:
        raise TrainingDataError("training_scoring_target_no_overlapping_ids")
    if len(common_ids) != len(preds.index):
        raise TrainingDataError(
            "training_scoring_target_partial_id_overlap:"
            f"predictions={len(preds.index)},targets={len(targets.index)},overlap={len(common_ids)}"
        )

    preds = preds.loc[common_ids]
    targets = targets.loc[common_ids]

    if era_col in targets.columns and not np.array_equal(
        targets[era_col].astype(str).to_numpy(),
        preds[era_col].astype(str).to_numpy(),
    ):
        raise TrainingDataError("training_scoring_target_eras_misaligned")

    resolved_target_cols = [str(col) for col in target_cols]
    missing_targets = [col for col in resolved_target_cols if col not in targets.columns]
    if missing_targets:
        raise TrainingDataError(f"training_scoring_target_missing_cols:{','.join(missing_targets)}")

    if any(col in preds.columns for col in resolved_target_cols):
        preds = preds.drop(columns=[col for col in resolved_target_cols if col in preds.columns])
    target_block = targets[resolved_target_cols]
    attached = pd.concat([preds, target_block], axis=1)
    return attached.reset_index()


def _bound_carried_targets(predictions: pd.DataFrame, scoring_targets: Sequence[str]) -> list[str]:
    """Scoring targets the predictions file carries itself, when this call's labels are bound to frozen bytes."""
    if not labels_bound():
        return []
    return [str(col) for col in scoring_targets if col in predictions.columns]


def verify_carried_targets(
    predictions: pd.DataFrame,
    carried: Sequence[str],
    *,
    source_paths: Sequence[Path],
    include_validation_only: bool,
    era_col: str,
    id_col: str,
    stored: PinnedSource | None = None,
) -> None:
    """A frozen call scores labels only from its pinned label rows: every target value the predictions file carries
    must equal the pinned label of its row (NaN only where the pinned label is NaN), joined exactly as a missing
    target would be (load_fold_data_lazy + attach_scoring_targets), or the call is refused before any score
    (`training_scoring_carried_target_mismatch:<target>`). Unbound calls are not checked.

    Equal means the same number, whatever the storage: a value is compared as stored, never after a narrowing that
    could round two different numbers together (_same_stored_values). DECIMAL 1.00000000000000000001 and an integer
    2**53 + 1 are not the label 1 or 2**53, although both become those binary64 values; DECIMAL 1.00000000000000000000,
    DOUBLE 1.0 and FLOAT 1.0 are all the label 1. Missing values keep their rule: a value whose binary64 conversion is
    NaN (NaN, null, DECIMAL NaN) is missing; one that has no binary64 conversion (bytes, an out-of-range number, a
    non-numeric string) is a mismatch.

    Two equalities are required, so that a carried target passes only where scoring it is scoring the attached label:
    the frame's own (scored) values must equal, as binary64, the labels as attachment decodes them (the ordinary
    decode, pandas metadata kept), and the carried values as stored must equal the labels as stored. The stored side
    of each image is read from its Parquet type alone, never through a metadata dtype that can narrow it (a nullable
    INT64 widened to float64, a DOUBLE declared Float32): the labels through load_fold_data_lazy `exact_columns`, the
    predictions image `stored` through _stored_carried_rows. Both equalities compare across the two images. A label
    the metadata narrows (DOUBLE 2 + 2**-30 declared Float32, decoded 2.0) is therefore carried only by a predictions
    image that stores the label's exact value and decodes it as the label decodes: the same narrowing on both images,
    which scores exactly as attachment does. A plain value equal to only one form (2.0, or 2 + 2**-30 without the
    narrowing) and a different stored value with the same decode are refused. Without `stored` (a caller holding only
    a frame) the frame's values are the stored ones. (Until repair-26 this docstring said such a label could never be
    carried; the code always accepted the paired narrowing.)"""
    if not carried:
        return
    carried_values = predictions.set_index(id_col)

    def labels(*, exact: bool) -> pd.DataFrame:
        pinned = load_fold_data_lazy(
            tuple(source_paths),
            eras=sorted(set(predictions[era_col].tolist()), key=_era_sort_key),
            columns=[era_col, id_col, *carried],
            era_col=era_col,
            id_col=id_col,
            include_validation_only=include_validation_only,
            row_ids=pd.Index(predictions[id_col]),
            exact_columns=list(carried) if exact else [],
        )
        joined = attach_scoring_targets(
            predictions[[era_col, id_col]], pinned, target_cols=carried, era_col=era_col, id_col=id_col
        ).set_index(id_col)
        return joined if joined.index.equals(carried_values.index) else joined.reindex(carried_values.index)

    attached = labels(exact=False)  # what attachment would score
    stored_labels = labels(exact=True)  # what the label files store
    stored_values: dict[str, pd.Series | None] = {target: carried_values[target] for target in carried}
    if stored is not None:
        stored_values.update(_stored_carried_rows(predictions, stored, carried=carried, era_col=era_col, id_col=id_col))
    for target in carried:
        refused = TrainingDataError(f"training_scoring_carried_target_mismatch:{target}")
        try:
            expected = attached[target].to_numpy(dtype=np.float64)
            actual = carried_values[target].to_numpy(dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:  # no binary64 value: no number the label can equal
            raise refused from exc
        if not np.array_equal(expected, actual, equal_nan=True):
            raise refused
        values = stored_values[target]
        if values is None or not _same_stored_values(stored_labels[target], values, present=~np.isnan(actual)):
            raise refused


def _decodes_as_stored(dtype: object, stored_type: pa.DataType) -> bool:
    """Whether a column decoded as `dtype` holds exactly the values its Parquet type `stored_type` stores: a NumPy
    number or Boolean dtype that is the type's own natural decode. Anything else (a nullable 64-bit integer widened to
    float64, a DOUBLE declared Float32, a masked or object column) may differ from the stored values."""
    try:
        natural = np.dtype(stored_type.to_pandas_dtype())
    except (NotImplementedError, TypeError):
        return False
    return isinstance(dtype, np.dtype) and dtype.kind in "biuf" and dtype == natural


def _stored_carried_rows(
    predictions: pd.DataFrame, stored: PinnedSource, *, carried: Sequence[str], era_col: str, id_col: str
) -> dict[str, pd.Series | None]:
    """The carried columns whose scored decode may differ from what the predictions image `stored` stores
    (_decodes_as_stored: a 64-bit integer, a metadata-declared dtype, a Decimal), read again from that image as stored
    (decode_stored, its Parquet type alone), one value per row of `predictions` (decoded from that image, then
    era-filtered). Only the image's schema is read when every carried column already decodes as stored.

    Each logical column (a carried target, era, id) is bound to the one physical field the scored decode names it from
    (decoded_fields over the same image's metadata): a target stored as `disk_field` and recorded for
    `target_ender_20` is that target's stored values, compared exactly; an ambiguous binding is refused.

    Each image row's key is decoded exactly as the scored frame decoded it (_read_image_parquet over the same image:
    pandas' own decode, its metadata kept), and its stored values come from a metadata-free read of only those
    columns from the same image; both reads are positional over one immutable image, so row i of one is row i of the
    other. A key decoded any other way can differ from the scored one for the very same row: a nullable Int64 id
    that the scored frame decodes as `0` decodes as float64 `0.0` without the metadata once any row of the image, even
    one the selection then excludes, holds a null. Rows are matched by era and id, both as text of those identically
    decoded keys; a column is None (no stored value: a mismatch) when a scored row has no single match, so an
    ambiguous scored key stays refused and no two distinct decoded keys are merged."""
    try:
        schema = pq.read_schema(PinnedReader(stored))
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{stored.path}") from exc
    fields = decoded_fields(schema, [*carried, era_col, id_col], source=stored.path)  # refused before any score
    if any(name not in fields for name in (*carried, era_col, id_col)):
        return dict.fromkeys(carried)
    reread = {
        name: fields[name]
        for name in carried
        if not _decodes_as_stored(predictions[name].dtype, schema.field(fields[name]).type)
    }
    if not reread:
        return {}
    try:
        table = pq.read_table(PinnedReader(stored), columns=list(reread.values()))
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{stored.path}") from exc
    # Without the pandas metadata every read column stays a column (no restored index), keeps its physical field name
    # and decodes by its Parquet type; each is then named as the scored frame names it.
    values = decode_stored(table.replace_schema_metadata(None), {field: field for field in reread.values()})
    values = values.rename(columns={field: name for name, field in reread.items()})
    del table
    image = _read_image_parquet(stored, columns=list(dict.fromkeys([fields[era_col], fields[id_col]])))
    if len(image) != len(values) or era_col not in image.columns or id_col not in image.columns:
        return dict.fromkeys(reread)

    def keys(frame: pd.DataFrame) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays([frame[era_col].astype(str), frame[id_col].astype(str)])

    wanted = keys(predictions)
    image_keys = keys(image)
    present = np.flatnonzero(image_keys.isin(wanted))
    image_keys = image_keys[present]
    if not image_keys.is_unique:
        return dict.fromkeys(reread)
    positions = image_keys.get_indexer(wanted)
    if (positions < 0).any():
        return dict.fromkeys(reread)
    rows = present[positions]
    return {name: pd.Series(values[name].array[rows], copy=False) for name in reread}


# Storage whose every value binary64 holds exactly (a binary float of at most 64 bits, a Boolean, an integer of at most
# 32 bits): their binary64 conversions are then the stored values.
_BINARY64_EXACT_KINDS = {"f": 8, "b": 1, "i": 4, "u": 4}


def _same_stored_values(expected: pd.Series, actual: pd.Series, *, present: np.ndarray) -> bool:
    """Whether the carried values `actual` equal the pinned labels `expected` AS STORED at every `present` row. Where
    both storages convert to binary64 exactly, their binary64 values are compared. Otherwise (an object column of
    Decimals, Python integers or strings, a 64-bit integer, an extension type) each pair is compared exactly as
    numbers: Python compares int, float, Decimal and Fraction exactly across types, a numeric string is read as the
    Decimal it spells, and anything else is no number and no match. No tolerance; nothing is narrowed."""
    rows = np.flatnonzero(present)
    if all(
        isinstance(dtype, np.dtype) and dtype.itemsize <= _BINARY64_EXACT_KINDS.get(dtype.kind, 0)
        for dtype in (expected.dtype, actual.dtype)
    ):
        pinned_numbers = expected.to_numpy(dtype=np.float64)[rows]
        return bool(np.array_equal(pinned_numbers, actual.to_numpy(dtype=np.float64)[rows]))
    pinned, carried = expected.iloc[rows].tolist(), actual.iloc[rows].tolist()
    return all(_stored_number(value) == _stored_number(label) for value, label in zip(carried, pinned, strict=True))


def _stored_number(value: object) -> object:
    """A stored value as the exact number it holds: Python numbers as they are, a numpy scalar as its exact Python
    number, a string as the Decimal it spells; anything else (bytes, a missing marker) as an object equal to no
    number."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (bool, int, float, Decimal, Fraction)):
        return value
    if isinstance(value, str):
        try:
            return Decimal(value)
        except ArithmeticError:
            return object()
    return object()


def _prepare_predictions_for_scoring(
    predictions: pd.DataFrame,
    *,
    pred_cols: Sequence[str],
    target_cols: Sequence[str],
    era_col: str,
    id_col: str = "id",
) -> pd.DataFrame:
    """Validate and subset prediction rows needed for metric calculations."""
    required_cols: list[str] = []
    for col in [era_col, *target_cols, *pred_cols]:
        if col not in required_cols:
            required_cols.append(col)

    if id_col in predictions.columns and id_col not in required_cols:
        required_cols.append(id_col)
    if "cv_fold" in predictions.columns and "cv_fold" not in required_cols:
        required_cols.append("cv_fold")

    missing = [col for col in required_cols if col not in predictions.columns]
    if missing:
        raise TrainingDataError(f"training_predictions_missing_columns:{','.join(missing)}")

    return predictions[required_cols]


def _flatten_summary_metric(
    summary: pd.DataFrame,
    *,
    output_metric: str,
    prediction_col: str,
) -> dict[str, object]:
    row: pd.Series
    if prediction_col not in summary.index:
        if len(summary.index) != 1:
            return {}
        row = summary.iloc[0]
    else:
        row = cast(pd.Series, summary.loc[prediction_col])

    payload: dict[str, object] = {}
    for field in ("mean", "std", "sharpe", "max_drawdown"):
        if field not in row.index:
            continue
        payload[f"{output_metric}_{field}"] = row[field]
    return payload


def _summary_scalar(
    summary: pd.DataFrame,
    *,
    field: str,
    prediction_col: str,
) -> object | None:
    row: pd.Series
    if prediction_col not in summary.index:
        if len(summary.index) != 1:
            return None
        row = summary.iloc[0]
    else:
        row = cast(pd.Series, summary.loc[prediction_col])
    if field not in row.index:
        return None
    return row[field]


def _resolve_summary_metric_key(
    summaries: dict[str, pd.DataFrame],
    *,
    native_key: str,
    payout_key: str,
    target_col: str,
    payout_target_col: str,
) -> str | None:
    if payout_key in summaries:
        return payout_key
    if target_col == payout_target_col and native_key in summaries:
        return native_key
    return None


def _build_post_training_summary_frame(
    *,
    run_id: str,
    config_hash: str,
    seed: int | None,
    target_col: str,
    payout_target_col: str,
    prediction_col: str,
    summaries: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    row: dict[str, object] = {
        "run_id": run_id,
        "config_hash": config_hash,
        "seed": seed,
        "target_col": target_col,
        "payout_target_col": payout_target_col,
        "prediction_col": prediction_col,
    }
    corr_summary = summaries.get("corr")
    if corr_summary is not None:
        row.update(
            _flatten_summary_metric(
                corr_summary,
                output_metric="corr_native",
                prediction_col=prediction_col,
            )
        )

    for native_key, output_metric in {
        "corr": "corr_ender20",
    }.items():
        resolved_key = _resolve_summary_metric_key(
            summaries,
            native_key=native_key,
            payout_key=output_metric,
            target_col=target_col,
            payout_target_col=payout_target_col,
        )
        if resolved_key is None:
            continue
        row.update(
            _flatten_summary_metric(
                summaries[resolved_key],
                output_metric=output_metric,
                prediction_col=prediction_col,
            )
        )

    for metric_key in ("mmc", "bmc"):
        summary = summaries.get(metric_key)
        if summary is None:
            continue
        row.update(
            _flatten_summary_metric(
                summary,
                output_metric=metric_key,
                prediction_col=prediction_col,
            )
        )

    bmc_recent_summary = summaries.get("bmc_last_200_eras")
    if bmc_recent_summary is not None:
        row.update(
            _flatten_summary_metric(
                bmc_recent_summary,
                output_metric="bmc_last_200_eras",
                prediction_col=prediction_col,
            )
        )

    bmc_summary = summaries.get("bmc")
    if bmc_summary is not None:
        avg_corr_with_benchmark = _summary_scalar(
            bmc_summary,
            field="avg_corr_with_benchmark",
            prediction_col=prediction_col,
        )
        if avg_corr_with_benchmark is not None:
            row["avg_corr_with_benchmark"] = avg_corr_with_benchmark

    corr_delta_summary = summaries.get("corr_delta_vs_baseline")
    if corr_delta_summary is not None:
        row.update(
            _flatten_summary_metric(
                corr_delta_summary,
                output_metric="corr_delta_vs_baseline",
                prediction_col=prediction_col,
            )
        )

    return pd.DataFrame([row])


def _build_post_training_features_summary_frame(
    *,
    run_id: str,
    config_hash: str,
    seed: int | None,
    target_col: str,
    payout_target_col: str,
    prediction_col: str,
    summaries: dict[str, pd.DataFrame],
) -> pd.DataFrame | None:
    row: dict[str, object] = {
        "run_id": run_id,
        "config_hash": config_hash,
        "seed": seed,
        "target_col": target_col,
        "payout_target_col": payout_target_col,
        "prediction_col": prediction_col,
    }

    has_feature_metrics = False
    if "fnc" in summaries:
        has_feature_metrics = True
        row.update(
            _flatten_summary_metric(
                summaries["fnc"],
                output_metric="fnc_native",
                prediction_col=prediction_col,
            )
        )

    resolved_fnc_ender_key = _resolve_summary_metric_key(
        summaries,
        native_key="fnc",
        payout_key="fnc_ender20",
        target_col=target_col,
        payout_target_col=payout_target_col,
    )
    if resolved_fnc_ender_key is not None:
        has_feature_metrics = True
        row.update(
            _flatten_summary_metric(
                summaries[resolved_fnc_ender_key],
                output_metric="fnc_ender20",
                prediction_col=prediction_col,
            )
        )

    if not has_feature_metrics:
        return None

    return pd.DataFrame([row])


def _try_post_fold_from_metric_frames(
    *,
    predictions: pd.DataFrame,
    benchmark_predictions: pd.DataFrame | None,
    run_id: str,
    config_hash: str,
    seed: int | None,
    target_col: str,
    payout_target_col: str,
    benchmark_col: str,
    era_col: str,
    metric_frames: dict[str, pd.DataFrame],
    can_reuse_benchmark_metrics: bool,
    era_groups: list[tuple[object, np.ndarray, slice | None]] | None = None,
) -> pd.DataFrame | None:
    """Build post_fold_per_era directly from already-scored per-era metric_frames when every era maps to 1 fold."""
    if predictions.empty or not bool(predictions["cv_fold"].notna().all()):
        return None
    include_payout_metrics = payout_target_col in predictions.columns
    if "corr_native" not in metric_frames:
        return None
    payout_key = "corr_native" if target_col == payout_target_col else "corr_ender20"
    if include_payout_metrics and payout_key not in metric_frames:
        return None
    include_bmc = False
    bench_eras: set[object] | None = None
    if benchmark_predictions is not None:
        if (
            not can_reuse_benchmark_metrics
            or "bmc" not in metric_frames
            or (
                len(benchmark_predictions) != len(predictions)
                and not bool(benchmark_predictions["cv_fold"].notna().all())
            )
        ):
            return None
        if (
            not benchmark_predictions.empty
            and payout_target_col in benchmark_predictions.columns
            and benchmark_col in benchmark_predictions.columns
        ):
            include_bmc = True
            if len(benchmark_predictions) < len(predictions):
                bench_eras = set(benchmark_predictions[era_col].tolist())

    fold_arr = predictions["cv_fold"].to_numpy(copy=False)
    era_to_fold: list[tuple[object, object]] = []
    if era_groups is not None:
        for era, pos, slc in era_groups:
            if pos.size == 0:
                continue
            chunk = fold_arr[slc] if slc is not None else fold_arr[pos]
            first_fold = chunk[0]
            if chunk.size > 1 and not bool(np.all(chunk == first_fold)):
                return None  # era spans multiple folds -> must score each fold slice separately
            era_to_fold.append((first_fold, era))
    else:
        for era, positions in predictions.groupby(era_col, sort=False, observed=True).indices.items():
            pos = np.asarray(positions, dtype=np.intp)
            if pos.size == 0:
                continue
            first_fold = fold_arr[pos[0]]
            if pos.size > 1 and not bool(np.all(fold_arr[pos] == first_fold)):
                return None  # era spans multiple folds -> must score each fold slice separately
            era_to_fold.append((first_fold, era))
    if not era_to_fold:
        return None

    era_to_fold.sort(key=lambda item: (cast(Any, item[0]), _era_sort_key(item[1])))
    folds_col = [item[0] for item in era_to_fold]
    eras_col = [item[1] for item in era_to_fold]
    fold_dtype = predictions["cv_fold"].dtype
    fold_series = (
        pd.Series(folds_col) if isinstance(fold_dtype, pd.CategoricalDtype) else pd.Series(folds_col, dtype=fold_dtype)
    )
    cn_df = metric_frames["corr_native"]
    ce_df = metric_frames[payout_key] if include_payout_metrics else None
    bm_df = metric_frames["bmc"] if include_bmc else None
    can_direct_lookup = (
        cn_df["era"].is_unique
        and (ce_df is None or ce_df["era"].is_unique)
        and (bm_df is None or bm_df["era"].is_unique)
    )
    if can_direct_lookup:
        data: dict[str, Any] = {
            "run_id": run_id,
            "config_hash": config_hash,
            "seed": seed,
            "target_col": target_col,
            "payout_target_col": payout_target_col,
            "cv_fold": fold_series,
            "era": eras_col,
        }
        cn_map = dict(
            zip(cn_df["era"].tolist(), cn_df["value"].to_numpy(dtype=np.float64, copy=False).tolist(), strict=True)
        )
        data["corr_native"] = np.asarray([cn_map.get(e, float("nan")) for e in eras_col], dtype=np.float64)
        if ce_df is not None:
            ce_map = dict(
                zip(ce_df["era"].tolist(), ce_df["value"].to_numpy(dtype=np.float64, copy=False).tolist(), strict=True)
            )
            data["corr_ender20"] = np.asarray([ce_map.get(e, float("nan")) for e in eras_col], dtype=np.float64)
        if bm_df is not None:
            bm_map = dict(
                zip(bm_df["era"].tolist(), bm_df["value"].to_numpy(dtype=np.float64, copy=False).tolist(), strict=True)
            )
            if bench_eras is not None and len(bench_eras) < len(era_to_fold):
                data["bmc"] = np.asarray(
                    [bm_map.get(e, float("nan")) if e in bench_eras else float("nan") for e in eras_col],
                    dtype=np.float64,
                )
            else:
                data["bmc"] = np.asarray([bm_map.get(e, float("nan")) for e in eras_col], dtype=np.float64)
        return pd.DataFrame(data)

    out = pd.DataFrame(
        {
            "run_id": run_id,
            "config_hash": config_hash,
            "seed": seed,
            "target_col": target_col,
            "payout_target_col": payout_target_col,
            "cv_fold": fold_series,
            "era": eras_col,
        }
    )
    corr_native_df = cn_df[["era", "value"]].rename(columns={"value": "corr_native"})
    out = out.merge(corr_native_df, on="era", how="left")
    if ce_df is not None:
        corr_ender_df = ce_df[["era", "value"]].rename(columns={"value": "corr_ender20"})
        out = out.merge(corr_ender_df, on="era", how="left")
    if bm_df is not None:
        bmc_df = bm_df[["era", "value"]].rename(columns={"value": "bmc"})
        if bench_eras is not None and len(bench_eras) < len(era_to_fold):
            bmc_df = bmc_df.loc[bmc_df["era"].isin(bench_eras)]
        out = out.merge(bmc_df, on="era", how="left")
    return out.reset_index(drop=True)


def _build_post_fold_per_era_frame(
    *,
    predictions: pd.DataFrame,
    benchmark_predictions: pd.DataFrame | None,
    prediction_col: str,
    run_id: str,
    config_hash: str,
    seed: int | None,
    target_col: str,
    payout_target_col: str,
    benchmark_col: str,
    era_col: str,
    metric_frames: dict[str, pd.DataFrame] | None = None,
    can_reuse_benchmark_metrics: bool = False,
    era_groups: list[tuple[object, np.ndarray, slice | None]] | None = None,
) -> pd.DataFrame | None:
    if "cv_fold" not in predictions.columns:
        return None

    if metric_frames is not None:
        reused = _try_post_fold_from_metric_frames(
            predictions=predictions,
            benchmark_predictions=benchmark_predictions,
            run_id=run_id,
            config_hash=config_hash,
            seed=seed,
            target_col=target_col,
            payout_target_col=payout_target_col,
            benchmark_col=benchmark_col,
            era_col=era_col,
            metric_frames=metric_frames,
            can_reuse_benchmark_metrics=can_reuse_benchmark_metrics,
            era_groups=era_groups,
        )
        if reused is not None:
            return reused

    rows: list[pd.DataFrame] = []
    include_payout_metrics = payout_target_col in predictions.columns

    for fold_value, fold_frame in predictions.groupby("cv_fold", sort=True, observed=True):
        if fold_frame.empty:
            continue

        base = pd.DataFrame(
            {
                "era": sorted(set(fold_frame[era_col].tolist()), key=_era_sort_key),
            }
        )
        corr_native = _single_series_frame(
            per_era_corr(fold_frame, [prediction_col], target_col, era_col),
            prediction_col,
        ).rename(columns={"value": "corr_native"})
        fold_rows = base.merge(corr_native, on="era", how="left")

        if include_payout_metrics:
            corr_ender = _single_series_frame(
                per_era_corr(fold_frame, [prediction_col], payout_target_col, era_col),
                prediction_col,
            ).rename(columns={"value": "corr_ender20"})
            fold_rows = fold_rows.merge(corr_ender, on="era", how="left")

        if benchmark_predictions is not None:
            benchmark_fold = benchmark_predictions[benchmark_predictions["cv_fold"] == fold_value]
            if (
                not benchmark_fold.empty
                and payout_target_col in benchmark_fold.columns
                and benchmark_col in benchmark_fold.columns
            ):
                bmc_ender = _single_series_frame(
                    per_era_bmc(benchmark_fold, [prediction_col], benchmark_col, payout_target_col, era_col),
                    prediction_col,
                ).rename(columns={"value": "bmc"})
                fold_rows = fold_rows.merge(bmc_ender, on="era", how="left")

        fold_rows.insert(0, "cv_fold", fold_value)
        fold_rows.insert(0, "payout_target_col", payout_target_col)
        fold_rows.insert(0, "target_col", target_col)
        fold_rows.insert(0, "seed", seed)
        fold_rows.insert(0, "config_hash", config_hash)
        fold_rows.insert(0, "run_id", run_id)
        rows.append(fold_rows)

    if not rows:
        return None
    out = pd.concat(rows, ignore_index=True)
    out["_era_sort"] = out["era"].map(_era_sort_key)
    out = out.sort_values(["cv_fold", "_era_sort"]).drop(columns="_era_sort").reset_index(drop=True)
    return out


def _build_post_fold_snapshot_frame(post_fold_per_era: pd.DataFrame) -> pd.DataFrame:
    value_map = {
        "corr_native": "corr_native_fold_mean",
        "corr_ender20": "corr_ender20_fold_mean",
        "bmc": "bmc_fold_mean",
    }
    present_sources = [source for source in value_map if source in post_fold_per_era.columns]
    meta_cols = ("run_id", "config_hash", "seed", "target_col", "payout_target_col")
    cv_series = post_fold_per_era["cv_fold"]
    if (
        not post_fold_per_era.empty
        and not isinstance(cv_series.dtype, pd.CategoricalDtype)
        and bool(cv_series.notna().all())
        and all(
            isinstance(post_fold_per_era[col].dtype, np.dtype)
            and bool(post_fold_per_era[col].notna().all())
            and post_fold_per_era[col].nunique(dropna=False) == 1
            for col in meta_cols
        )
    ):
        fold_vals = cv_series.tolist()
        fold_indices: dict[object, list[int]] = {}
        for idx, fv in enumerate(fold_vals):
            fold_indices.setdefault(fv, []).append(idx)
        try:
            sorted_folds = sorted(fold_indices.keys(), key=cast(Any, None))
        except TypeError:
            sorted_folds = []
        if sorted_folds:
            out_data: dict[str, Any] = {col: post_fold_per_era[col].iloc[0] for col in meta_cols}
            out_data["cv_fold"] = pd.Series(sorted_folds, dtype=cv_series.dtype)
            for source in present_sources:
                arr = post_fold_per_era[source].to_numpy(dtype=np.float64, copy=False)
                means = np.empty(len(sorted_folds), dtype=np.float64)
                for out_idx, fv in enumerate(sorted_folds):
                    sub = arr[fold_indices[fv]]
                    valid = sub[~np.isnan(sub)]
                    means[out_idx] = float(np.mean(valid)) if valid.size > 0 else float("nan")
                out_data[value_map[source]] = means
            return pd.DataFrame(out_data)

    agg_map = {source: "mean" for source in present_sources}
    snapshots = (
        post_fold_per_era.groupby(
            ["run_id", "config_hash", "seed", "target_col", "payout_target_col", "cv_fold"],
            as_index=False,
            dropna=False,
            observed=True,
        )
        .agg(agg_map)
        .rename(columns=value_map)
        .sort_values("cv_fold")
        .reset_index(drop=True)
    )
    return snapshots


def _summarize_prediction_file_with_scores_materialized(
    predictions_path: str | Path,
    pred_cols: Sequence[object],
    target_col: str,
    scoring_target_cols: Sequence[str],
    data_version: str,
    scoring_targets_explicit: bool = False,
    *,
    dataset_variant: str,
    client: TrainingDataClient,
    feature_set: str,
    feature_source_paths: Sequence[Path] | None = None,
    dataset_scope: str = "train_plus_validation",
    benchmark_model: str = DEFAULT_BENCHMARK_MODEL,
    benchmark_name: str | None = None,
    benchmark_data_path: str | Path | None = None,
    benchmark_metadata_path: str | Path | None = None,
    meta_model_data_path: str | Path | None = None,
    meta_model_col: str = DEFAULT_META_MODEL_COL,
    era_col: str = "era",
    id_col: str = "id",
    data_root: Path = DEFAULT_DATASETS_DIR,
    include_feature_neutral_metrics: bool = True,
    fnc_only: bool = False,
    scoring_policy: ResolvedScoringPolicy | None = None,
    era_filter: EraFilter | None = None,
    scored: PinnedSource,
    state_out: _ClassicPreparedState | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, object], dict[str, pd.DataFrame]]:
    """Summarize prediction metrics and build per-run scoring provenance from the call's scored image (`scored`)."""
    if benchmark_model == DEFAULT_BENCHMARK_MODEL:
        benchmark_model = default_benchmark_model(data_version)
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    requested_scoring_targets = _normalize_requested_scoring_targets(scoring_target_cols)
    resolved_scoring_targets, optional_scoring_targets = _resolve_scoring_targets(
        target_col=target_col,
        scoring_target_cols=scoring_target_cols,
    )

    _bind_scored_roles(scored, [era_col, id_col, *resolved_pred_cols, *resolved_scoring_targets])
    prediction_frame = _read_image_parquet(scored)
    if era_filter is not None:
        with unbound_reads():  # caller code runs outside the call: a scorer it calls is an independent call
            prediction_frame = era_filter.apply(prediction_frame, era_col=era_col)
    prediction_target_cols = [col for col in resolved_scoring_targets if col in prediction_frame.columns]
    predictions = _prepare_predictions_for_scoring(
        prediction_frame,
        pred_cols=resolved_pred_cols,
        target_cols=prediction_target_cols or [target_col],
        era_col=era_col,
        id_col=id_col,
    )

    del prediction_frame

    if id_col not in predictions.columns:
        raise TrainingDataError(f"training_predictions_missing_columns:{id_col}")

    resolved_scoring_policy = _resolve_scoring_policy(scoring_policy)
    feature_neutral_metrics_enabled = include_feature_neutral_metrics
    missing_scoring_targets = [col for col in resolved_scoring_targets if col not in predictions.columns]
    carried_targets = _bound_carried_targets(predictions, resolved_scoring_targets)
    fnc_source_paths: tuple[Path, ...] = ()
    fnc_include_validation_only = False
    if missing_scoring_targets or feature_neutral_metrics_enabled or carried_targets:
        fnc_source_paths, fnc_include_validation_only = resolve_fnc_source_paths(
            client=client,
            data_version=data_version,
            dataset_variant=dataset_variant,
            feature_source_paths=feature_source_paths,
            dataset_scope=dataset_scope,
            data_root=data_root,
        )
    verify_carried_targets(
        predictions,
        carried_targets,
        source_paths=fnc_source_paths,
        include_validation_only=fnc_include_validation_only,
        era_col=era_col,
        id_col=id_col,
        stored=scored,
    )
    # The scoring targets whose every value THIS call proved to be its pinned frozen label rows: carried ones checked
    # above, and missing ones attached below from the bound label images (labels_bound: the bounded reader serves only
    # those). Outside such a binding (an unbound call, a freeze that pinned no label file) nothing is proven, so no
    # per-era replay may rest on these values (_verified_two_row_replays).
    verified_targets: set[str] = set(carried_targets)
    join_ctx = _build_prediction_join_context(predictions, id_col=id_col, era_col=era_col)
    resolved_feature_cols: list[str] = []
    fnc_feature_cols_error: Exception | None = None
    if feature_neutral_metrics_enabled:
        try:
            resolved_feature_cols = resolve_fnc_feature_columns(
                client=client,
                data_version=data_version,
                dataset_variant=dataset_variant,
                scoring_policy=resolved_scoring_policy,
                data_root=data_root,
            )
        except Exception as exc:
            if not missing_scoring_targets:
                raise
            fnc_feature_cols_error = exc

    arrow_bundle: _ArrowSourceBundle | None = None
    combined_source_frame: pd.DataFrame | None = None
    combined_source_pos: np.ndarray | None = None
    combined_source_rows: int | None = None
    if (missing_scoring_targets or feature_neutral_metrics_enabled) and fnc_feature_cols_error is None:
        arrow_bundle = _try_load_arrow_source_bundle(
            fnc_source_paths,
            join_ctx=join_ctx,
            era_col=era_col,
            id_col=id_col,
            missing_targets=missing_scoring_targets,
            optional_targets=optional_scoring_targets,
            feature_cols=resolved_feature_cols if feature_neutral_metrics_enabled else (),
            include_validation_only=fnc_include_validation_only,
        )

    target_join_stats: dict[str, int | float] = {}
    if missing_scoring_targets:
        if arrow_bundle is not None:
            resolved_scoring_targets, available_missing_targets = _filter_missing_scoring_targets(
                resolved_scoring_targets=resolved_scoring_targets,
                missing_scoring_targets=missing_scoring_targets,
                optional_scoring_targets=optional_scoring_targets,
                available_columns=list(arrow_bundle.available_columns),
            )
            if available_missing_targets:
                assert join_ctx is not None
                target_join_stats = {
                    "scoring_target_source_rows": int(arrow_bundle.n_source_rows),
                    "scoring_target_overlap_rows": int(len(predictions)),
                    "scoring_target_overlap_eras": int(join_ctx.n_eras),
                    "scoring_target_overlap_ratio": 1.0,
                    "scoring_target_missing_rows": 0,
                    "scoring_target_missing_eras": 0,
                }
                predictions = _build_attached_frame(
                    predictions,
                    id_col=id_col,
                    hit_mask=None,
                    new_columns={col: arrow_bundle.target_arrays[col] for col in available_missing_targets},
                )
                if labels_bound():
                    verified_targets.update(available_missing_targets)
            if not feature_neutral_metrics_enabled:
                arrow_bundle = None
        else:
            pred_eras_sorted = sorted(set(predictions[era_col].tolist()), key=_era_sort_key)
            pred_row_ids = join_ctx.pred_ids if join_ctx is not None else pd.Index(predictions[id_col])
            target_keys: pd.DataFrame | None = None
            if feature_neutral_metrics_enabled and fnc_feature_cols_error is None and resolved_feature_cols:
                combined_cols = list(dict.fromkeys([era_col, id_col, *missing_scoring_targets, *resolved_feature_cols]))
                try:
                    combined_source_frame = load_fold_data_lazy(
                        fnc_source_paths,
                        eras=pred_eras_sorted,
                        columns=combined_cols,
                        era_col=era_col,
                        id_col=id_col,
                        include_validation_only=fnc_include_validation_only,
                        row_ids=pred_row_ids,
                    )
                    target_keys = combined_source_frame
                except TrainingDataError:
                    combined_source_frame = None
            if target_keys is None:
                try:
                    target_keys = load_fold_data_lazy(
                        fnc_source_paths,
                        eras=pred_eras_sorted,
                        columns=[era_col, id_col, *missing_scoring_targets],
                        era_col=era_col,
                        id_col=id_col,
                        include_validation_only=fnc_include_validation_only,
                        row_ids=pred_row_ids,
                    )
                except TrainingDataError:
                    if any(col not in optional_scoring_targets for col in missing_scoring_targets):
                        raise
                    target_keys = pd.DataFrame(columns=[era_col, id_col])
            resolved_scoring_targets, available_missing_targets = _filter_missing_scoring_targets(
                resolved_scoring_targets=resolved_scoring_targets,
                missing_scoring_targets=missing_scoring_targets,
                optional_scoring_targets=optional_scoring_targets,
                available_columns=[str(col) for col in target_keys.columns],
            )
            if available_missing_targets:
                fused_target = _validate_and_align_unique_join(
                    join_ctx,
                    target_keys,
                    coverage_source_name="scoring_target",
                    era_col=era_col,
                    id_col=id_col,
                    min_overlap_ratio=1.0,
                    include_missing_counts=True,
                )
                if fused_target is not None and fused_target[3]:
                    target_join_stats, tgt_pos, _, _ = fused_target
                    new_target_cols = {col: target_keys[col].array.take(tgt_pos) for col in available_missing_targets}
                    predictions = _build_attached_frame(
                        predictions,
                        id_col=id_col,
                        hit_mask=None,
                        new_columns=new_target_cols,
                    )
                    if combined_source_frame is target_keys:
                        combined_source_pos = tgt_pos
                        combined_source_rows = int(target_join_stats["scoring_target_source_rows"])
                else:
                    target_join_stats = validate_join_source_coverage(
                        predictions,
                        target_keys,
                        source_name="scoring_target",
                        era_col=era_col,
                        id_col=id_col,
                        include_missing_counts=True,
                    )
                    predictions = attach_scoring_targets(
                        predictions,
                        target_keys,
                        target_cols=available_missing_targets,
                        era_col=era_col,
                        id_col=id_col,
                    )
                    join_ctx = _build_prediction_join_context(predictions, id_col=id_col, era_col=era_col)
                if labels_bound():
                    verified_targets.update(available_missing_targets)
            if combined_source_frame is not target_keys:
                del target_keys

    resolved_contribution_targets = _resolve_contribution_scoring_targets(
        available_scoring_targets=resolved_scoring_targets,
        requested_scoring_targets=requested_scoring_targets,
        scoring_targets_explicit=scoring_targets_explicit,
        payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
    )
    target_aliases = _validate_target_aliases(resolved_scoring_targets)

    summaries: dict[str, pd.DataFrame] = {}
    metric_frames: dict[str, pd.DataFrame] = {}
    era_cache: _ClassicEraCache | None = (
        _ClassicEraCache(predictions, era_col=era_col)
        if not predictions.empty and not predictions.columns.has_duplicates
        else None
    )
    use_native_corr: bool | None = None
    use_native_contrib: bool | None = None
    for scoring_target_col in [] if fnc_only else resolved_scoring_targets:
        if use_native_corr is None:
            _cc_fn, _nc_fn = _load_scoring_functions()
            use_native_corr = _is_native_numerai_tools_callable(_nc_fn)
            use_native_contrib = _is_native_numerai_tools_callable(_cc_fn)
        if era_cache is not None and use_native_corr:
            corr_per_era = era_cache.per_era_corr(predictions, resolved_pred_cols, scoring_target_col)
        else:
            corr_per_era = per_era_corr(predictions, resolved_pred_cols, scoring_target_col, era_col)
        corr_key = _target_metric_key(
            metric_name="corr",
            target_col=scoring_target_col,
            native_target_col=target_col,
            aliases=target_aliases,
        )
        summaries[corr_key] = summarize_scores(corr_per_era)
        metric_frames[
            _canonical_target_metric_key(
                metric_name="corr",
                scoring_target_col=scoring_target_col,
                native_target_col=target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
        ] = _single_series_frame(corr_per_era, resolved_pred_cols[0])

    fnc_preflight: dict[str, int | float] = {}
    fnc_overlap_rows = 0
    fnc_overlap_eras_count = 0
    if feature_neutral_metrics_enabled:
        if fnc_feature_cols_error is not None:
            raise fnc_feature_cols_error
        if arrow_bundle is not None:
            assert join_ctx is not None
            fnc_preflight = {
                "fnc_source_rows": int(arrow_bundle.n_source_rows),
                "fnc_overlap_rows": int(len(predictions)),
                "fnc_overlap_eras": int(join_ctx.n_eras),
                "fnc_overlap_ratio": 1.0,
            }
            fnc_overlap_rows = int(len(predictions))
            fnc_overlap_eras_count = int(join_ctx.n_eras)
            fnc_frames = _per_era_fnc_targets_aligned(
                predictions,
                None,
                arrow_bundle.pos,
                resolved_pred_cols,
                resolved_feature_cols,
                resolved_scoring_targets,
                era_col,
                feature_raw=arrow_bundle.feature_arrays,
                era_cache=era_cache,
            )
            arrow_bundle = None
        else:
            if combined_source_frame is not None:
                feature_frame = combined_source_frame
                combined_source_frame = None
            else:
                feature_frame = load_fold_data_lazy(
                    fnc_source_paths,
                    eras=sorted(set(predictions[era_col].tolist()), key=_era_sort_key),
                    columns=[era_col, *resolved_feature_cols, id_col],
                    era_col=era_col,
                    id_col=id_col,
                    include_validation_only=fnc_include_validation_only,
                    row_ids=join_ctx.pred_ids if join_ctx is not None else pd.Index(predictions[id_col]),
                )
            aligned_fnc_pos: np.ndarray | None = None
            if combined_source_pos is not None and combined_source_rows is not None and join_ctx is not None:
                missing_features = [col for col in resolved_feature_cols if col not in feature_frame.columns]
                if missing_features:
                    raise TrainingDataError(f"training_fnc_missing_feature_cols:{','.join(missing_features)}")
                fnc_preflight = {
                    "fnc_source_rows": int(combined_source_rows),
                    "fnc_overlap_rows": int(len(predictions)),
                    "fnc_overlap_eras": int(join_ctx.n_eras),
                    "fnc_overlap_ratio": 1.0,
                }
                aligned_fnc_pos = combined_source_pos
            else:
                fused_fnc = _validate_and_align_unique_join(
                    join_ctx,
                    feature_frame,
                    coverage_source_name="fnc",
                    era_col=era_col,
                    id_col=id_col,
                    min_overlap_ratio=1.0,
                    include_missing_counts=False,
                )
                if fused_fnc is not None and fused_fnc[3]:
                    missing_features = [col for col in resolved_feature_cols if col not in feature_frame.columns]
                    if missing_features:
                        raise TrainingDataError(f"training_fnc_missing_feature_cols:{','.join(missing_features)}")
                    fnc_preflight, aligned_fnc_pos, _, _ = fused_fnc
                else:
                    fnc_preflight = validate_join_source_coverage(
                        predictions,
                        feature_frame,
                        source_name="fnc",
                        era_col=era_col,
                        id_col=id_col,
                    )
                    if id_col != "numerai_ticker" and id_col in predictions.columns:
                        p_ids = join_ctx.pred_ids if join_ctx is not None else pd.Index(predictions[id_col])
                        f_ids = _extract_id_index(feature_frame, id_col=id_col, source_name="fnc")
                        if p_ids.is_unique and f_ids.is_unique and not p_ids.hasnans and not f_ids.hasnans:
                            pos = f_ids.get_indexer(p_ids)
                            overlap_count = int((pos >= 0).sum())
                            if overlap_count == 0:
                                raise TrainingDataError("training_fnc_no_overlapping_ids")
                            if overlap_count != len(p_ids):
                                raise TrainingDataError(
                                    "training_fnc_partial_id_overlap:"
                                    f"predictions={len(p_ids)},features={len(f_ids)},overlap={overlap_count}"
                                )
                            if era_col in feature_frame.columns and not _era_series_equal_as_str(
                                feature_frame[era_col],
                                predictions[era_col],
                                left_pos=pos,
                            ):
                                raise TrainingDataError("training_fnc_eras_misaligned")
                            missing_features = [
                                col for col in resolved_feature_cols if col not in feature_frame.columns
                            ]
                            if missing_features:
                                raise TrainingDataError(
                                    f"training_fnc_missing_feature_cols:{','.join(missing_features)}"
                                )
                            aligned_fnc_pos = pos
            if aligned_fnc_pos is not None:
                fnc_overlap_rows = int(len(predictions))
                fnc_overlap_eras_count = (
                    int(join_ctx.n_eras) if join_ctx is not None else int(predictions[era_col].nunique())
                )
                fnc_frames = _per_era_fnc_targets_aligned(
                    predictions,
                    feature_frame,
                    aligned_fnc_pos,
                    resolved_pred_cols,
                    resolved_feature_cols,
                    resolved_scoring_targets,
                    era_col,
                    era_cache=era_cache,
                )
                del feature_frame
            else:
                predictions_for_fnc = attach_fnc_features(
                    predictions,
                    feature_frame,
                    feature_cols=resolved_feature_cols,
                    era_col=era_col,
                    id_col=id_col,
                )
                del feature_frame
                fnc_overlap_rows = int(len(predictions_for_fnc))
                fnc_overlap_eras_count = int(predictions_for_fnc[era_col].nunique())
                fnc_frames = per_era_fnc_targets(
                    predictions_for_fnc, resolved_pred_cols, resolved_feature_cols, resolved_scoring_targets, era_col
                )
                del predictions_for_fnc
        for scoring_target_col, fnc_per_era in fnc_frames.items():
            if fnc_only and scoring_target_col == target_col and not np.isfinite(fnc_per_era.to_numpy()).any():
                raise TrainingMetricsError("training_fnc_no_eligible_scores:insufficient_rows_or_constant_predictions")
            fnc_key = _target_metric_key(
                metric_name="fnc",
                target_col=scoring_target_col,
                native_target_col=target_col,
                aliases=target_aliases,
            )
            summaries[fnc_key] = summarize_scores(fnc_per_era)
            metric_frames[
                _canonical_target_metric_key(
                    metric_name="fnc",
                    scoring_target_col=scoring_target_col,
                    native_target_col=target_col,
                    payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                    aliases=target_aliases,
                )
            ] = _single_series_frame(fnc_per_era, resolved_pred_cols[0])

    if fnc_only:
        from importlib.metadata import version

        return (
            summaries,
            {
                "schema_version": "2",
                "data_version": data_version,
                "dataset_variant": dataset_variant,
                "definition": "numerai_tools.scoring.feature_neutral_corr",
                "numerai_tools_version": version("numerai-tools"),
                "columns": {
                    "prediction_cols": resolved_pred_cols,
                    "target_col": target_col,
                    "fnc_target_cols": resolved_scoring_targets,
                    "id_col": id_col,
                    "era_col": era_col,
                    "fnc_feature_set": resolved_scoring_policy.fnc_feature_set,
                    "fnc_feature_count": len(resolved_feature_cols),
                },
                "sources": {
                    "predictions": _scored_fingerprint(scored),
                    "fnc_feature_sources": [
                        {"path": str(path), "size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                        for path in fnc_source_paths
                    ],
                },
                "joins": {
                    "predictions_rows": int(len(predictions)),
                    "predictions_eras": int(predictions[era_col].nunique()),
                    **target_join_stats,
                    **fnc_preflight,
                },
            },
            metric_frames,
        )

    benchmark_path: Path | None = None
    benchmark_col: str | None = None
    benchmark_raw_col: str | None = None
    predictions_for_benchmark: pd.DataFrame | None = None
    benchmark_stats: dict[str, int | float] = {}
    if resolved_contribution_targets:
        if benchmark_data_path is not None:
            benchmark_path = resolve_data_path(benchmark_data_path, data_root=data_root)
        else:
            benchmark_path = resolve_benchmark_predictions_path(
                client,
                data_version,
                dataset_variant=dataset_variant,
                data_root=data_root,
            )
        benchmark, benchmark_col = load_benchmark_predictions_from_path(
            benchmark_path,
            benchmark_model,
            benchmark_name=benchmark_name,
            prediction_cols=resolved_pred_cols,
            era_col=era_col,
            id_col=id_col,
            data_root=data_root,
        )
        benchmark_raw_col = _resolve_benchmark_column(_benchmark_columns(benchmark_path), benchmark_model)
        fused_bench = _validate_and_align_unique_join(
            join_ctx,
            benchmark,
            coverage_source_name="benchmark",
            era_col=era_col,
            id_col=id_col,
            min_overlap_ratio=resolved_scoring_policy.benchmark_min_overlap_ratio,
            include_missing_counts=True,
        )
        if fused_bench is not None:
            benchmark_stats, bench_pos, bench_hit, bench_all_hit = fused_bench
            aligned_bench_pos = bench_pos if bench_all_hit else bench_pos[bench_hit]
            bench_vals = benchmark[benchmark_col].array.take(aligned_bench_pos)
            predictions_for_benchmark = _build_attached_frame(
                predictions,
                id_col=id_col,
                hit_mask=None if bench_all_hit else bench_hit,
                new_columns={benchmark_col: bench_vals},
            )
        else:
            benchmark_stats = validate_join_source_coverage(
                predictions,
                benchmark,
                source_name="benchmark",
                era_col=era_col,
                id_col=id_col,
                min_overlap_ratio=resolved_scoring_policy.benchmark_min_overlap_ratio,
                include_missing_counts=True,
            )

            predictions_for_benchmark = attach_benchmark_predictions(
                predictions,
                benchmark,
                benchmark_col,
                era_col=era_col,
                id_col=id_col,
                min_overlap_ratio=resolved_scoring_policy.benchmark_min_overlap_ratio,
            )

        _assert_common_benchmark_population(
            predictions_for_benchmark,
            era_filter=era_filter,
            era_col=era_col,
            id_col=id_col,
            benchmark_col=benchmark_col,
            payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
            prediction_cols=resolved_pred_cols,
        )

        bench_aligned_to_preds = bool(fused_bench is not None and bench_all_hit)
        if use_native_corr is None or use_native_contrib is None:
            _cc_fn, _nc_fn = _load_scoring_functions()
            use_native_corr = _is_native_numerai_tools_callable(_nc_fn)
            use_native_contrib = _is_native_numerai_tools_callable(_cc_fn)
        can_use_bench_cache = bool(
            bench_aligned_to_preds
            and era_cache is not None
            and predictions_for_benchmark is not None
            and benchmark_col != era_col
            and len(predictions_for_benchmark) == era_cache.n_rows
        )
        bench_overrides = {benchmark_col: f"bench:{benchmark_col}"}
        if can_use_bench_cache:
            assert era_cache is not None and predictions_for_benchmark is not None
            era_cache.register(f"bench:{benchmark_col}", predictions_for_benchmark[benchmark_col])

        if can_use_bench_cache and use_native_corr:
            assert era_cache is not None and predictions_for_benchmark is not None
            benchmark_corr = era_cache.per_era_corr(
                predictions_for_benchmark,
                resolved_pred_cols,
                benchmark_col,
                overrides=bench_overrides,
            )
        else:
            benchmark_corr = per_era_reference_corr(
                predictions_for_benchmark,
                resolved_pred_cols,
                benchmark_col,
                era_col=era_col,
            )
        metric_frames["corr_with_benchmark"] = _single_series_frame(benchmark_corr, resolved_pred_cols[0])
        benchmark_corr_mean = benchmark_corr.mean()
        benchmark_corr_recent = cast(pd.DataFrame, _last_n_eras(benchmark_corr, 200))
        benchmark_corr_recent_mean = benchmark_corr_recent.mean()
        shared_payout_baseline_frame, shared_payout_baseline_provenance = _load_shared_benchmark_corr_series_frame(
            benchmark_metadata_path=(
                resolve_data_path(benchmark_metadata_path, data_root=data_root)
                if benchmark_metadata_path is not None
                else None
            ),
            target_col=DEFAULT_PAYOUT_TARGET_COL,
            data_root=data_root,
            era_col=era_col,
        )
        baseline_corr_provenance: dict[str, object] | None = shared_payout_baseline_provenance
        for scoring_target_col in resolved_contribution_targets:
            bmc_key = _contribution_metric_key(
                metric_name="bmc",
                target_col=scoring_target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
            bmc_recent_key = _contribution_metric_key(
                metric_name="bmc_last_200_eras",
                target_col=scoring_target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
            if can_use_bench_cache and use_native_contrib:
                assert era_cache is not None and predictions_for_benchmark is not None
                per_era = era_cache.per_era_contribution(
                    predictions_for_benchmark,
                    resolved_pred_cols,
                    benchmark_col,
                    scoring_target_col,
                    overrides=bench_overrides,
                )
            else:
                per_era = per_era_bmc(
                    predictions_for_benchmark,
                    resolved_pred_cols,
                    benchmark_col,
                    scoring_target_col,
                    era_col,
                )
            metric_frames[
                _canonical_contribution_metric_key(
                    metric_name="bmc",
                    scoring_target_col=scoring_target_col,
                    payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                    aliases=target_aliases,
                )
            ] = _single_series_frame(per_era, resolved_pred_cols[0])
            bmc_summary = summarize_scores(per_era)
            for col in bmc_summary.index:
                bmc_summary.loc[col, "avg_corr_with_benchmark"] = float(benchmark_corr_mean.get(col, np.nan))
            summaries[bmc_key] = bmc_summary

            per_era_recent = cast(pd.DataFrame, _last_n_eras(per_era, 200))
            bmc_recent_summary = summarize_scores(per_era_recent)
            for col in bmc_recent_summary.index:
                bmc_recent_summary.loc[col, "avg_corr_with_benchmark"] = float(
                    benchmark_corr_recent_mean.get(col, np.nan)
                )
            summaries[bmc_recent_key] = bmc_recent_summary
            if scoring_target_col != DEFAULT_PAYOUT_TARGET_COL:
                continue
            corr_metric_key = _canonical_target_metric_key(
                metric_name="corr",
                scoring_target_col=scoring_target_col,
                native_target_col=target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
            baseline_metric_frame: pd.DataFrame | None = None
            if shared_payout_baseline_frame is not None:
                # The derivative must supply one finite real value for every scored CORR era, before anything is
                # published: an associated one that cannot is refused; an unassociated one (legacy declaration or an
                # unfrozen call) is never published over another population and is computed from the rows instead.
                baseline_metric_frame, unusable = _scored_derivative_series(
                    metric_frames[corr_metric_key],
                    shared_payout_baseline_frame,
                    _verified_two_row_replays(
                        benchmark,
                        predictions_for_benchmark,
                        benchmark_col=benchmark_col,
                        target_col=scoring_target_col,
                        verified_targets=verified_targets,
                        era_col=era_col,
                        id_col=id_col,
                    ),
                )
                if unusable is not None:
                    require_usable_association(scoring_target_col, unusable)
                    baseline_corr_provenance = None
            if baseline_metric_frame is None:
                if can_use_bench_cache and use_native_corr:
                    assert era_cache is not None and predictions_for_benchmark is not None
                    baseline_per_era = era_cache.per_era_corr(
                        predictions_for_benchmark,
                        [benchmark_col],
                        scoring_target_col,
                        overrides=bench_overrides,
                    )
                else:
                    baseline_per_era = per_era_corr(
                        predictions_for_benchmark,
                        [benchmark_col],
                        scoring_target_col,
                        era_col,
                    )
                baseline_metric_frame = _single_series_frame(baseline_per_era, benchmark_col)
                if baseline_corr_provenance is None or baseline_corr_provenance.get("reason") not in {
                    "benchmark_corr_artifact_unfrozen"
                }:
                    baseline_corr_provenance = {
                        "mode": "transient_computed",
                        "target_col": scoring_target_col,
                        "reason": "shared_artifact_unavailable",
                    }
            corr_delta_key = _canonical_contribution_metric_key(
                metric_name="corr_delta_vs_baseline",
                scoring_target_col=scoring_target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
            corr_delta_series = _delta_series(metric_frames[corr_metric_key], baseline_metric_frame)
            metric_frames[corr_delta_key] = corr_delta_series
            summaries[
                _contribution_metric_key(
                    metric_name="corr_delta_vs_baseline",
                    target_col=scoring_target_col,
                    payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                    aliases=target_aliases,
                )
            ] = _summarize_single_series_frame(corr_delta_series, prediction_col=resolved_pred_cols[0])

    meta_model, resolved_meta_model_col, meta_model_path = load_meta_model_predictions(
        client,
        data_version,
        dataset_variant=dataset_variant,
        meta_model_col=meta_model_col,
        meta_model_data_path=meta_model_data_path,
        era_col=era_col,
        id_col=id_col,
        data_root=data_root,
    )
    fused_meta = _validate_and_align_unique_join(
        join_ctx,
        meta_model,
        coverage_source_name="meta",
        era_col=era_col,
        id_col=id_col,
        min_overlap_ratio=0.0,
        include_missing_counts=True,
        allow_zero_overlap=True,
    )
    if fused_meta is not None:
        preflight_meta_stats, meta_pos, meta_hit, meta_all_hit = fused_meta
    else:
        preflight_meta_stats = validate_join_source_coverage(
            predictions,
            meta_model,
            source_name="meta",
            era_col=era_col,
            id_col=id_col,
            min_overlap_ratio=0.0,
            include_missing_counts=True,
            allow_zero_overlap=True,
        )
    meta_metrics_emitted = False
    meta_metrics_reason: str | None = None
    if int(preflight_meta_stats["meta_overlap_rows"]) > 0:
        if fused_meta is not None:
            aligned_meta_pos = meta_pos if meta_all_hit else meta_pos[meta_hit]
            meta_vals = meta_model[resolved_meta_model_col].array.take(aligned_meta_pos)
            predictions_for_meta = _build_attached_frame(
                predictions,
                id_col=id_col,
                hit_mask=None if meta_all_hit else meta_hit,
                new_columns={resolved_meta_model_col: meta_vals},
            )
            meta_stats = {
                "predictions_rows": int(len(predictions)),
                "meta_source_rows": int(preflight_meta_stats["meta_source_rows"]),
                "meta_overlap_rows": int(preflight_meta_stats["meta_overlap_rows"]),
                "meta_overlap_eras": int(preflight_meta_stats["meta_overlap_eras"]),
                "meta_overlap_ratio": float(preflight_meta_stats["meta_overlap_ratio"]),
            }
        else:
            predictions_for_meta, meta_stats = attach_meta_model_predictions(
                predictions,
                meta_model,
                resolved_meta_model_col,
                era_col=era_col,
                id_col=id_col,
                min_overlap_ratio=0.0,
            )
        meta_aligned_to_preds = bool(fused_meta is not None and meta_all_hit)
        can_use_meta_cache = bool(
            meta_aligned_to_preds
            and era_cache is not None
            and resolved_meta_model_col != era_col
            and len(predictions_for_meta) == era_cache.n_rows
        )
        meta_overrides = {resolved_meta_model_col: f"meta:{resolved_meta_model_col}"}
        if can_use_meta_cache:
            assert era_cache is not None
            era_cache.register(f"meta:{resolved_meta_model_col}", predictions_for_meta[resolved_meta_model_col])
        if use_native_contrib is None and resolved_contribution_targets:
            _cc_fn, _nc_fn = _load_scoring_functions()
            use_native_corr = _is_native_numerai_tools_callable(_nc_fn)
            use_native_contrib = _is_native_numerai_tools_callable(_cc_fn)
        for scoring_target_col in resolved_contribution_targets:
            mmc_key = _contribution_metric_key(
                metric_name="mmc",
                target_col=scoring_target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
            if can_use_meta_cache and use_native_contrib:
                assert era_cache is not None
                mmc_per_era = era_cache.per_era_contribution(
                    predictions_for_meta,
                    resolved_pred_cols,
                    resolved_meta_model_col,
                    scoring_target_col,
                    overrides=meta_overrides,
                )
            else:
                mmc_per_era = per_era_mmc(
                    predictions_for_meta,
                    resolved_pred_cols,
                    resolved_meta_model_col,
                    scoring_target_col,
                    era_col,
                )
            summaries[mmc_key] = summarize_scores(mmc_per_era)
            metric_frames[
                _canonical_contribution_metric_key(
                    metric_name="mmc",
                    scoring_target_col=scoring_target_col,
                    payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                    aliases=target_aliases,
                )
            ] = _single_series_frame(mmc_per_era, resolved_pred_cols[0])

        _, _pc_fn = _load_prediction_corr_functions()
        if can_use_meta_cache and _is_native_numerai_tools_callable(_pc_fn):
            assert era_cache is not None
            cwmm_per_era = era_cache.per_era_cwmm(
                predictions_for_meta,
                resolved_pred_cols,
                resolved_meta_model_col,
                overrides=meta_overrides,
            )
        else:
            cwmm_per_era = per_era_cwmm(
                predictions_for_meta,
                resolved_pred_cols,
                resolved_meta_model_col,
                era_col=era_col,
            )
        summaries["cwmm"] = summarize_scores(cwmm_per_era)
        metric_frames["cwmm"] = _single_series_frame(cwmm_per_era, resolved_pred_cols[0])
        meta_metrics_emitted = True
    else:
        meta_stats = {
            "predictions_rows": int(len(predictions)),
            "meta_source_rows": int(preflight_meta_stats["meta_source_rows"]),
            "meta_overlap_rows": 0,
            "meta_overlap_eras": 0,
            "meta_overlap_ratio": 0.0,
        }
        meta_metrics_reason = "no_meta_overlap"

    provenance: dict[str, object] = {
        "schema_version": "2",
        "data_version": data_version,
        "dataset_variant": dataset_variant,
        "columns": {
            "prediction_cols": resolved_pred_cols,
            "target_col": target_col,
            "scoring_target_cols": resolved_scoring_targets,
            "corr_target_cols": resolved_scoring_targets,
            "fnc_target_cols": resolved_scoring_targets,
            "contribution_target_cols": resolved_contribution_targets,
            "requested_scoring_target_cols": requested_scoring_targets,
            "scoring_targets_explicit": scoring_targets_explicit,
            "target_metric_aliases": target_aliases,
            "id_col": id_col,
            "era_col": era_col,
            "training_feature_set": feature_set,
            "meta_model_col": resolved_meta_model_col,
            "benchmark_col": benchmark_col,
        },
        "policy": {
            "fnc_feature_set": resolved_scoring_policy.fnc_feature_set,
            "fnc_target_policy": resolved_scoring_policy.fnc_target_policy,
            "benchmark_min_overlap_ratio": resolved_scoring_policy.benchmark_min_overlap_ratio,
        },
        "meta_metrics": {
            "emitted": meta_metrics_emitted,
            "reason": meta_metrics_reason,
        },
        "sources": {
            "predictions": _scored_fingerprint(scored),
            "meta_model": _file_fingerprint(meta_model_path),
            "benchmark": _file_fingerprint(benchmark_path) if benchmark_path is not None else None,
        },
        "joins": {
            "predictions_rows": int(len(predictions)),
            "predictions_eras": (
                int(join_ctx.n_eras)
                if join_ctx is not None
                else (int(predictions[era_col].nunique()) if era_col in predictions.columns else 0)
            ),
            **target_join_stats,
            **benchmark_stats,
            **preflight_meta_stats,
            **meta_stats,
        },
    }
    if resolved_contribution_targets and DEFAULT_PAYOUT_TARGET_COL in resolved_contribution_targets:
        provenance["baseline_corr"] = baseline_corr_provenance or {
            "mode": "transient_computed",
            "target_col": DEFAULT_PAYOUT_TARGET_COL,
            "reason": "shared_artifact_unavailable",
        }
    if feature_neutral_metrics_enabled:
        provenance_columns = cast(dict[str, object], provenance["columns"])
        provenance_columns["fnc_feature_set"] = resolved_scoring_policy.fnc_feature_set
        provenance_columns["fnc_feature_count"] = len(resolved_feature_cols)
        provenance_sources = cast(dict[str, object], provenance["sources"])
        provenance_sources["fnc_feature_sources"] = [str(path) for path in fnc_source_paths]
        provenance_joins = cast(dict[str, object], provenance["joins"])
        provenance_joins["fnc_overlap_rows"] = fnc_overlap_rows
        provenance_joins["fnc_overlap_eras"] = int(fnc_overlap_eras_count)
        provenance_joins.update(fnc_preflight)
    if state_out is not None:
        state_out.predictions = predictions
        state_out.resolved_scoring_targets = list(resolved_scoring_targets)
        state_out.resolved_contribution_targets = list(resolved_contribution_targets)
        state_out.benchmark_raw_col = benchmark_raw_col
        state_out.benchmark_col = benchmark_col
        state_out.predictions_for_benchmark = predictions_for_benchmark
        state_out.benchmark_overlap = dict(benchmark_stats) if benchmark_stats else None
        state_out.era_groups = era_cache.groups if era_cache is not None else None
    return summaries, provenance, metric_frames


def summarize_prediction_file_with_scores(
    predictions_path: str | Path,
    pred_cols: Sequence[object],
    target_col: str,
    scoring_target_cols: Sequence[str],
    data_version: str,
    scoring_targets_explicit: bool = False,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    client: TrainingDataClient,
    feature_set: str = "small",
    feature_source_paths: Sequence[Path] | None = None,
    dataset_scope: str = "train_plus_validation",
    benchmark_model: str = DEFAULT_BENCHMARK_MODEL,
    benchmark_name: str | None = None,
    benchmark_data_path: str | Path | None = None,
    benchmark_metadata_path: str | Path | None = None,
    meta_model_data_path: str | Path | None = None,
    meta_model_col: str = DEFAULT_META_MODEL_COL,
    era_col: str = "era",
    id_col: str = "id",
    data_root: Path = DEFAULT_DATASETS_DIR,
    include_feature_neutral_metrics: bool = True,
    scoring_policy: ResolvedScoringPolicy | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Summarize prediction metrics using the canonical materialized scorer."""
    summaries, provenance, _ = score_prediction_file_with_details(
        predictions_path,
        pred_cols,
        target_col,
        scoring_target_cols,
        data_version,
        scoring_targets_explicit,
        dataset_variant=dataset_variant,
        client=client,
        feature_set=feature_set,
        feature_source_paths=feature_source_paths,
        dataset_scope=dataset_scope,
        benchmark_model=benchmark_model,
        benchmark_name=benchmark_name,
        benchmark_data_path=benchmark_data_path,
        benchmark_metadata_path=benchmark_metadata_path,
        meta_model_data_path=meta_model_data_path,
        meta_model_col=meta_model_col,
        era_col=era_col,
        id_col=id_col,
        data_root=data_root,
        include_feature_neutral_metrics=include_feature_neutral_metrics,
        scoring_policy=scoring_policy,
    )
    return summaries, provenance


def score_prediction_file_with_details(
    predictions_path: str | Path,
    pred_cols: Sequence[object],
    target_col: str,
    scoring_target_cols: Sequence[str],
    data_version: str,
    scoring_targets_explicit: bool = False,
    *,
    dataset_variant: str = DEFAULT_DATASET_VARIANT,
    client: TrainingDataClient,
    feature_set: str = "small",
    feature_source_paths: Sequence[Path] | None = None,
    dataset_scope: str = "train_plus_validation",
    benchmark_model: str = DEFAULT_BENCHMARK_MODEL,
    benchmark_name: str | None = None,
    benchmark_data_path: str | Path | None = None,
    benchmark_metadata_path: str | Path | None = None,
    meta_model_data_path: str | Path | None = None,
    meta_model_col: str = DEFAULT_META_MODEL_COL,
    era_col: str = "era",
    id_col: str = "id",
    data_root: Path = DEFAULT_DATASETS_DIR,
    include_feature_neutral_metrics: bool = True,
    fnc_only: bool = False,
    scoring_policy: ResolvedScoringPolicy | None = None,
    era_filter: EraFilter | None = None,
    scored: PinnedSource | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, object], dict[str, pd.DataFrame]]:
    """Summarize prediction metrics and return canonical per-era metric frames.

    Classic: `scored` is the explicit loan of the run service that owns this call (its predictions image, consumed by
    every stage); without it this is a fresh public call, nested or not, that acquires its own image of
    `predictions_path` (workspace-rebased and anchored once) and inherits nothing from an enclosing call."""
    if is_unity(data_version):
        from numereng.features.scoring.unity import score_unity_predictions

        if fnc_only:  # same contract as run_scoring(stage="fnc"): Unity reports NCORR, never Classic FNC
            raise TrainingError("unity_uses_ncorr_not_classic_fnc")
        return score_unity_predictions(
            predictions_path=Path(predictions_path),
            pred_cols=[str(x) for x in pred_cols],
            data_root=data_root,
            data_version=data_version,
            scoring_targets=scoring_target_cols,
            target_paths=feature_source_paths,
            benchmark_path=Path(benchmark_data_path) if benchmark_data_path else None,
            benchmark_col=benchmark_model if benchmark_model != DEFAULT_BENCHMARK_MODEL else "lgbm_jupiter_60",
            meta_model_path=Path(meta_model_data_path) if meta_model_data_path else None,
            meta_model_col=meta_model_col,
            era_filter=era_filter,
        )
    # The scored object: one image of the predictions per call (the run service's explicit loan, else this public
    # call's own) that every read and the provenance digest consume.
    with classic_call(predictions_path, scored=scored) as scored_source:
        return _summarize_prediction_file_with_scores_materialized(
            predictions_path,
            pred_cols,
            target_col,
            scoring_target_cols,
            data_version,
            scoring_targets_explicit,
            dataset_variant=dataset_variant,
            client=client,
            feature_set=feature_set,
            feature_source_paths=feature_source_paths,
            dataset_scope=dataset_scope,
            benchmark_model=benchmark_model,
            benchmark_name=benchmark_name,
            benchmark_data_path=benchmark_data_path,
            benchmark_metadata_path=benchmark_metadata_path,
            meta_model_data_path=meta_model_data_path,
            meta_model_col=meta_model_col,
            era_col=era_col,
            id_col=id_col,
            data_root=data_root,
            include_feature_neutral_metrics=include_feature_neutral_metrics,
            fnc_only=fnc_only,
            scoring_policy=_resolve_scoring_policy(scoring_policy),
            era_filter=era_filter,
            scored=scored_source,
        )


_AMBIGUOUS = "training_predictions_column_ambiguous"


def decoded_fields(schema: pa.Schema, columns: Sequence[str], *, source: object) -> dict[str, str]:
    """The Parquet field a projected read must name for each logical column present in a predictions-side schema, so
    that the projection decodes the column exactly as the full decode (pandas metadata kept) names and decodes it: the
    one non-index field decoded under its name, or the stored index level the decode names so. An absent column is not
    in the mapping. Shared with the label reader (_bounded_parquet.schema_decode); an ambiguous binding is
    `training_predictions_column_ambiguous:<column>`, undecodable metadata
    `training_data_parquet_read_failed:<source>`."""
    return _decoded_fields(schema, columns, source=source, code=_AMBIGUOUS)


def scored_fields(source: Callable[[], Any], columns: Sequence[str], *, label: object) -> dict[str, str]:
    """decoded_fields over one Parquet source's schema (`source` yields a fresh path or buffer): every requested
    binding is validated before any decode of the source, and a schema that cannot be read is
    `training_data_parquet_read_failed:<label>`."""
    try:
        schema = pq.read_schema(source())
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{label}") from exc
    return decoded_fields(schema, columns, source=label)


def _bind_scored_roles(scored: PinnedSource, columns: Sequence[str]) -> None:
    """Validate every role column's binding in the scored image before the image is decoded and any role is
    discovered from the decode: a column decoded from two fields, from a duplicated physical field, or spelled as a
    field that decodes under another name is `training_predictions_column_ambiguous:<column>`, never silently absent
    or a generic read failure; metadata the decode cannot apply is `training_data_parquet_read_failed:<path>`."""
    scored_fields(lambda: PinnedReader(scored), columns, label=scored.path)


def read_decoded_columns(source: Callable[[], Any], columns: Sequence[str], *, label: object) -> pd.DataFrame:
    """Only `columns` of one Parquet source, each named and decoded as the full decode (pd.read_parquet, pandas
    metadata kept) names and decodes it: the projection names the fields decoded_fields selects, and a column the
    decode does not name is not projected (the frame then lacks it, so its consumer gives its own typed refusal; a
    stored index is restored as the index, as the full decode restores it). `source` yields a fresh path or buffer
    for each read; any read failure is `training_data_parquet_read_failed:<label>`."""
    fields = scored_fields(source, columns, label=label)
    projected = list(dict.fromkeys(fields[column] for column in columns if column in fields))
    try:
        return pd.read_parquet(source(), columns=projected)
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{label}") from exc


@lru_cache(maxsize=8)
def _cached_pyarrow_dataset(path_str: str) -> Any:
    ds = import_module("pyarrow.dataset")
    return ds.dataset(path_str, format="parquet")


@lru_cache(maxsize=32)
def _cached_table_columns(path_str: str) -> tuple[str, ...]:
    path = Path(path_str)
    if path.suffix.lower() == ".parquet":
        return _parquet_columns(lambda: path)
    raise TrainingDataError(f"training_predictions_file_extension_not_supported:{path}")


def _parquet_columns(source: Callable[[], Any]) -> tuple[str, ...]:
    """Physical data columns of one parquet source (pandas index columns excluded); `source` yields a fresh path or
    buffer for each read."""
    try:
        pq = import_module("pyarrow.parquet")
    except ImportError:
        return tuple(str(col) for col in _read_parquet_uncached(source()).columns)

    try:
        schema = pq.read_schema(source())
        columns = [str(name) for name in schema.names]
        metadata = schema.metadata or {}
        pandas_metadata_raw = metadata.get(b"pandas")
        if pandas_metadata_raw is None:
            return tuple(columns)

        pandas_metadata = json.loads(pandas_metadata_raw.decode("utf-8"))
        index_columns_raw = pandas_metadata.get("index_columns", [])
        index_columns: set[str] = set()
        for entry in index_columns_raw:
            if isinstance(entry, str):
                index_columns.add(entry)
                continue
            if isinstance(entry, dict):
                name = entry.get("name")
                if isinstance(name, str):
                    index_columns.add(name)
        return tuple(col for col in columns if col not in index_columns)
    except Exception:
        return tuple(str(col) for col in _read_parquet_uncached(source()).columns)


def _era_sort_key(era: object) -> int | str:
    if isinstance(era, (int, np.integer)):
        return int(era)
    if isinstance(era, str) and era.isdigit():
        return int(era)
    return str(era)


def _resolve_benchmark_column(columns: Iterable[str], benchmark_model: str) -> str:
    if benchmark_model in columns:
        return benchmark_model

    suffix = f"_{benchmark_model}"
    matches = [col for col in columns if col.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise TrainingDataError(f"training_benchmark_model_col_not_found:{benchmark_model}")
    raise TrainingDataError(f"training_benchmark_model_col_ambiguous:{benchmark_model}")


def _resolve_benchmark_output_col(
    *,
    benchmark_name: str | None,
    raw_benchmark_col: str,
    prediction_cols: Sequence[str] | None,
) -> str:
    prediction_names = {str(col) for col in prediction_cols or ()}
    requested = str(benchmark_name).strip() if benchmark_name else raw_benchmark_col
    if requested and requested not in prediction_names:
        return requested

    fallback = f"benchmark__{requested or raw_benchmark_col}"
    if fallback not in prediction_names:
        return fallback
    raise TrainingDataError(f"training_benchmark_output_col_conflict:{fallback}")


def _resolve_meta_model_column(
    columns: Iterable[str],
    requested_col: str,
    *,
    era_col: str,
    id_col: str,
) -> str:
    columns_list = [str(col) for col in columns]
    if requested_col in columns_list:
        return requested_col

    excluded = {era_col, id_col, "data_type"}
    candidates = [col for col in columns_list if col not in excluded]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise TrainingDataError(f"training_meta_model_col_not_found:{requested_col}")
    raise TrainingDataError(f"training_meta_model_col_ambiguous:{requested_col}")


def _safe_download(client: TrainingDataClient, *, filename: str, dest_path: str) -> None:
    try:
        client.download_dataset(filename=filename, dest_path=dest_path)
    except Exception as exc:
        raise TrainingDataError(f"training_dataset_download_failed:{filename}") from exc


def _file_fingerprint(path: Path) -> dict[str, object]:
    pinned = pinned_file(path)
    # The image this call decoded (scored predictions, frozen inputs), never a re-hash of the path.
    if pinned is not None:
        identity = pinned.fingerprint()
        return {"path": str(path), "sha256": identity["sha256"], "size_bytes": int(cast(int, identity["bytes"]))}
    if not path.exists():
        raise TrainingDataError(f"training_data_file_not_found:{path}")
    try:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
    except AttributeError:
        sha = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                sha.update(chunk)
        digest = sha.hexdigest()

    stat = path.stat()
    return {
        "path": str(path),
        "sha256": digest,
        "size_bytes": int(stat.st_size),
    }


def _scored_fingerprint(scored: PinnedSource) -> dict[str, object]:
    """The provenance identity of the call's scored image: the resolved name it was acquired under and the digest of
    exactly the bytes every stage decoded (the caller's spelling is judged by the call's final check, not here)."""
    digest, size = scored.image_identity()
    return {"path": scored.resolved, "sha256": digest, "size_bytes": size}


def _table_columns(path: Path) -> list[str]:
    pinned = pinned_file(path)
    if pinned is not None and path.suffix.lower() == ".parquet":
        return list(_parquet_columns(lambda: PinnedReader(pinned)))
    return list(_cached_table_columns(str(path.resolve())))


def _read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a table by path; a file this call already pinned (the scored predictions, a frozen input in any role) is
    decoded from its image. Every read is a fresh decode (_read_image_parquet, _read_parquet)."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        pinned = pinned_file(path)
        if pinned is not None:
            return _read_image_parquet(pinned, columns=columns)
        return _read_parquet(path, columns=columns)
    raise TrainingDataError(f"training_predictions_file_extension_not_supported:{path}")


def _read_image_parquet(pinned: PinnedSource, columns: list[str] | None = None) -> pd.DataFrame:
    """Decode a pinned image afresh on every call. No decoded frame is cached or shared: a frame (its blocks, and the
    Python objects and extension storage inside them: struct dicts, list arrays, strings) belongs to the caller that
    received it, so caller code that keeps a frame and later edits it, its nested cells or a numpy view of it cannot
    change what any later call decodes. The image bytes are immutable; they are the only thing reused. A decode that
    fails is `training_data_parquet_read_failed:<the image's path>`."""
    try:
        return pd.read_parquet(PinnedReader(pinned), columns=columns)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{pinned.path}") from exc


def _benchmark_columns(path: Path) -> list[str]:
    pinned = bound_benchmark(path)
    if pinned is None:
        return _table_columns(path)
    return list(_parquet_columns(lambda: PinnedReader(pinned)))


def _read_benchmark_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    pinned = bound_benchmark(path)
    if pinned is None:
        return _read_table(path, columns=columns)
    if path.suffix.lower() != ".parquet":
        raise TrainingDataError(f"training_predictions_file_extension_not_supported:{path}")
    try:
        return pd.read_parquet(PinnedReader(pinned), columns=columns)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{path}") from exc


def _read_parquet_uncached(path: Path | io.BytesIO | PinnedReader, columns: list[str] | None = None) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=columns)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{path}") from exc


def _read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """A fresh decode of the file at `path` (no path-keyed frame cache: nothing decoded is shared between reads)."""
    return _read_parquet_uncached(path.resolve(), columns=columns)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    try:
        write_parquet(df, path, index=False)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_write_failed:{path}") from exc
