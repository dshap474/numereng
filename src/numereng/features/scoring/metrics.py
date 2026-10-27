"""Reusable Numerai scoring helpers for training pipelines.

USAGE: per_era_fnc_targets(frame, ["prediction"], features, ["target", "target_ender_20"])
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from numereng.config.datasets import is_unity
from numereng.features.holdout import EraFilter
from numereng.features.scoring._fastops import (
    correlation_contribution_matrix,
    cwmm_matrix_vs_reference,
    feature_exposure_matrices,
    numerai_corr_matrix_vs_target,
)
from numereng.features.scoring.artifacts import SCORING_STAGE_FILENAMES
from numereng.features.scoring.dated import attach_dated_columns, dated_index
from numereng.features.scoring.models import (
    BenchmarkSource,
    CanonicalScoringStage,
    ResolvedScoringPolicy,
    ScoringArtifactBundle,
)
from numereng.features.scoring.models import (
    default_scoring_policy as default_scoring_policy,
)
from numereng.features.training.client import TrainingDataClient
from numereng.features.training.errors import TrainingDataError, TrainingMetricsError
from numereng.features.training.repo import (
    DEFAULT_BENCHMARK_MODEL,
    DEFAULT_DATASET_VARIANT,
    DEFAULT_DATASETS_DIR,
    default_benchmark_model,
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
    if scores.index.dtype == object:
        try:
            order = sorted(scores.index, key=lambda value: int(value))
            return scores.loc[order]
        except (TypeError, ValueError):
            return scores.sort_index()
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

    grouped = frame.groupby(era_col)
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
    subset = frame[[era_col, pred_col, *required_cols]].dropna(subset=[pred_col, *required_cols])
    if subset.empty:
        return pd.Series(dtype="float64", name=pred_col)

    sorted_subset = _sort_frame_by_era_stable(subset, era_col=era_col)
    era_values, starts, stops = _era_group_slices(sorted_subset[era_col].to_numpy(copy=False))
    values = sorted_subset[[pred_col, *required_cols]].to_numpy(dtype=np.float64, copy=False)
    scores = np.empty(len(era_values), dtype=np.float64)
    for idx, (start, stop) in enumerate(zip(starts, stops)):
        chunk = values[start:stop]
        scores[idx] = scorer(chunk[:, 0], chunk[:, 1:])

    result = pd.Series(scores, index=pd.Index(era_values, name=era_col), name=pred_col, dtype="float64")
    return cast(pd.Series, _sort_era_index(result))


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
    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


# --------------------------------------------------------------------------- #
# Feature-neutral correlation with per-population reuse
# --------------------------------------------------------------------------- #


def per_era_fnc_targets(
    df: pd.DataFrame,
    pred_cols: Sequence[object],
    feature_cols: Sequence[str],
    target_cols: Sequence[str],
    era_col: str = "era",
) -> dict[str, pd.DataFrame]:
    """Reuse official neutralization only across targets with identical eligible rows.

    The cache lasts one era and prediction column. Target-dependent missing rows
    change ranking and the least-squares projection, so they must never share it.
    """
    from numerai_tools.scoring import (
        numerai_corr,
        tie_kept_rank__gaussianize__neutralize__variance_normalize,
    )

    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    resolved_feature_cols = [str(col) for col in feature_cols]
    if not resolved_feature_cols:
        raise TrainingDataError("training_fnc_feature_cols_empty")
    scores: dict[str, dict[str, dict[object, float]]] = {
        target: {pred: {} for pred in resolved_pred_cols} for target in target_cols
    }
    # Iterating grouped frames sorts/copies the entire wide input in pandas.
    # Index only the current era to keep the extra allocation bounded.
    for era, positions in df.groupby(era_col, sort=False).indices.items():
        group = df.iloc[positions]
        feature_valid = group[resolved_feature_cols].notna().all(axis=1).to_numpy()
        for pred in resolved_pred_cols:
            valid = feature_valid & group[pred].notna().to_numpy()
            neutralized: dict[bytes, pd.DataFrame] = {}
            for target in target_cols:
                eligible = valid & group[target].notna().to_numpy()
                if eligible.sum() <= len(resolved_feature_cols) + 1:
                    scores[target][pred][era] = float("nan")
                    continue
                if group.loc[eligible, pred].nunique() < 2:
                    scores[target][pred][era] = float("nan")
                    continue
                key = eligible.tobytes()
                if key not in neutralized:
                    subset = group.loc[eligible, [pred, *resolved_feature_cols]].sort_index()
                    neutralized[key] = tie_kept_rank__gaussianize__neutralize__variance_normalize(
                        subset[[pred]], subset[resolved_feature_cols]
                    )
                    del subset
                target_values = group.loc[eligible, target].sort_index()
                scores[target][pred][era] = float(numerai_corr(neutralized[key], target_values)[pred])
    frames: dict[str, pd.DataFrame] = {}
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
        subset = df[[era_col, pred_col, *resolved_feature_cols]].dropna(subset=[pred_col])
        if subset.empty:
            per_col.append(pd.Series(dtype="float64", name=pred_col))
            continue

        values: dict[object, float] = {}
        for era_value, group in subset.groupby(era_col, sort=False):
            aligned = group[[pred_col, *resolved_feature_cols]].dropna()
            if len(aligned) < 2:
                values[era_value] = float(np.nan)
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    warnings.simplefilter("ignore", category=FutureWarning)
                    _, corr = max_feature_correlation(aligned[pred_col], aligned[resolved_feature_cols])
            except (AssertionError, KeyError, ValueError):
                corr = float(np.nan)
            values[era_value] = float(corr) if pd.notna(corr) else float(np.nan)

        result = pd.Series(values, name=pred_col, dtype="float64")
        result.index.name = era_col
        per_col.append(cast(pd.Series, _sort_era_index(result)))

    if not per_col:
        return pd.DataFrame()
    return cast(pd.DataFrame, _sort_era_index(pd.concat(per_col, axis=1)))


def max_drawdown(scores: pd.Series) -> float:
    """Compute max drawdown for one score series."""
    values = scores.dropna().to_numpy(dtype=np.float64, copy=False)
    if values.size == 0:
        return float(np.nan)
    cumsum = np.cumsum(values)
    running_max = np.maximum.accumulate(cumsum)
    return float(np.max(running_max - cumsum))


def score_summary(scores: pd.Series) -> dict[str, float]:
    """Return mean/std/sharpe/max_drawdown summary for one score series."""
    values = scores.dropna().to_numpy(dtype=np.float64, copy=False)
    if values.size == 0:
        return {
            "mean": float(np.nan),
            "std": float(np.nan),
            "sharpe": float(np.nan),
            "max_drawdown": float(np.nan),
        }

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=0))
    sharpe = float(mean / std) if std != 0.0 else float(np.nan)
    return {
        "mean": mean,
        "std": std,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown(pd.Series(values)),
    }


def summarize_scores(per_era_scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize per-era score dataframe into aggregate metrics."""
    sorted_scores = cast(pd.DataFrame, _sort_era_index(per_era_scores))
    summary = {col: score_summary(sorted_scores[col]) for col in sorted_scores}
    return pd.DataFrame(summary).T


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
) -> tuple[ScoringArtifactBundle, dict[str, object]]:
    """Build all canonical per-era, cumulative, and staged scoring artifact frames."""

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
    requested_scoring_targets = _normalize_requested_scoring_targets(scoring_target_cols)
    resolved_scoring_targets, optional_scoring_targets = _resolve_scoring_targets(
        target_col=target_col,
        scoring_target_cols=scoring_target_cols,
    )

    predictions = _read_table(Path(predictions_path).expanduser().resolve())
    if era_filter is not None:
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
    if missing_scoring_targets:
        fnc_source_paths, fnc_include_validation_only = resolve_fnc_source_paths(
            client=client,
            data_version=data_version,
            dataset_variant=dataset_variant,
            feature_source_paths=feature_source_paths,
            dataset_scope=dataset_scope,
            data_root=data_root,
        )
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

    benchmark_frame: pd.DataFrame | None = None
    benchmark_col: str | None = None
    prepared_for_benchmark: pd.DataFrame | None = None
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
        benchmark_col=benchmark_col,
        era_col=era_col,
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
    series_manifest["joins"] = {
        "benchmark": benchmark_overlap,
        "scoring_rows": int(len(prepared_for_benchmark)) if prepared_for_benchmark is not None else int(len(prepared)),
        "scoring_eras": (
            int(prepared_for_benchmark[era_col].nunique())
            if prepared_for_benchmark is not None
            else int(prepared[era_col].nunique())
        ),
    }
    if benchmark_frame is not None:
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
    frame = per_era_scores[[column]].rename(columns={column: "value"}).reset_index()
    if frame.columns[0] != "era":
        frame = frame.rename(columns={frame.columns[0]: "era"})
    return frame[["era", "value"]]


def _cumulative_series_frame(frame: pd.DataFrame) -> pd.DataFrame:
    sorted_frame = frame.copy()
    sorted_frame["_era_sort"] = sorted_frame["era"].map(_era_sort_key)
    sorted_frame = sorted_frame.sort_values("_era_sort").drop(columns="_era_sort")
    sorted_frame["value"] = sorted_frame["value"].cumsum()
    return sorted_frame.reset_index(drop=True)


def _delta_series(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    aligned = left.merge(right, on="era", how="inner", suffixes=("_left", "_right"))
    aligned["value"] = aligned["value_left"] - aligned["value_right"]
    return aligned[["era", "value"]].reset_index(drop=True)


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


def _resolve_benchmark_metadata_artifact_path(
    *,
    metadata_path: Path,
    artifact_ref: object,
    data_root: Path,
) -> Path | None:
    if not isinstance(artifact_ref, str) or not artifact_ref.strip():
        return None
    raw_path = Path(artifact_ref).expanduser()
    candidates: list[Path]
    if raw_path.is_absolute():
        candidates = [raw_path.resolve()]
    else:
        candidates = [
            (metadata_path.parent / raw_path).resolve(),
            resolve_data_path(raw_path, data_root=data_root).resolve(),
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _load_shared_benchmark_corr_series_frame(
    *,
    benchmark_metadata_path: Path | None,
    target_col: str,
    data_root: Path,
    era_col: str = "era",
) -> tuple[pd.DataFrame | None, dict[str, object] | None]:
    if benchmark_metadata_path is None or not benchmark_metadata_path.is_file():
        return None, None

    try:
        metadata = json.loads(benchmark_metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_metadata_invalid",
            "metadata_path": str(benchmark_metadata_path),
        }
    if not isinstance(metadata, dict):
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_metadata_invalid",
            "metadata_path": str(benchmark_metadata_path),
        }

    artifacts = metadata.get("artifacts")
    if not isinstance(artifacts, dict):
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
    artifact_path = _resolve_benchmark_metadata_artifact_path(
        metadata_path=benchmark_metadata_path,
        artifact_ref=artifact_ref,
        data_root=data_root,
    )
    if artifact_path is None:
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_corr_artifact_missing",
            "metadata_path": str(benchmark_metadata_path),
        }

    try:
        frame = _read_table(artifact_path)
    except Exception:
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_corr_artifact_unreadable",
            "metadata_path": str(benchmark_metadata_path),
            "artifact_path": str(artifact_path),
        }

    if era_col not in frame.columns:
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_corr_artifact_missing_era",
            "metadata_path": str(benchmark_metadata_path),
            "artifact_path": str(artifact_path),
        }

    value_col: str | None = None
    if "corr" in frame.columns:
        value_col = "corr"
    elif "value" in frame.columns:
        value_col = "value"
    else:
        numeric_candidates = [
            str(col) for col in frame.columns if str(col) != era_col and pd.api.types.is_numeric_dtype(frame[col])
        ]
        if len(numeric_candidates) == 1:
            value_col = numeric_candidates[0]
    if value_col is None:
        return None, {
            "mode": "transient_computed",
            "target_col": target_col,
            "reason": "benchmark_corr_artifact_missing_value",
            "metadata_path": str(benchmark_metadata_path),
            "artifact_path": str(artifact_path),
        }

    normalized = frame[[era_col, value_col]].rename(columns={value_col: "value"}).copy()
    normalized["era"] = normalized[era_col]
    normalized = normalized[["era", "value"]].dropna(subset=["era", "value"])
    normalized = normalized.sort_values("era", key=lambda series: series.map(_era_sort_key)).reset_index(drop=True)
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
    frames: list[pd.DataFrame] = []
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
    for metric_key in sorted(metric_frames.keys()):
        per_era = metric_frames[metric_key]
        if per_era.empty:
            continue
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
    if not frames:
        return pd.DataFrame(columns=base_columns)
    return pd.concat(frames, ignore_index=True)


def load_custom_benchmark_predictions(
    predictions_path: str | Path,
    benchmark_name: str,
    pred_col: str = "prediction",
    era_col: str = "era",
    id_col: str = "id",
) -> tuple[pd.DataFrame, str]:
    """Load local predictions file and expose it as one benchmark column."""
    resolved_path = Path(predictions_path).expanduser().resolve()
    available_columns = _table_columns(resolved_path)
    requested = [col for col in [pred_col, id_col, era_col] if col in available_columns]
    benchmark = _read_table(resolved_path, columns=requested or None)
    if pred_col not in benchmark.columns:
        raise TrainingDataError(f"training_benchmark_predictions_missing_col:{pred_col}")
    if pred_col != benchmark_name:
        benchmark = benchmark.rename(columns={pred_col: benchmark_name})
    return benchmark, benchmark_name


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
    """Load benchmark predictions from local parquet path."""
    path = resolve_data_path(benchmark_path, data_root=data_root)
    columns = _table_columns(path)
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

    benchmark = _read_table(path, columns=read_cols)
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
    """Intersect research validation rows with unique, finite benchmark observations."""
    # Unlike metric column discovery, physical schema includes pandas index columns.
    pq = import_module("pyarrow.parquet")
    try:
        columns = pq.read_schema(source.predictions_path).names
    except (OSError, ValueError) as exc:
        raise TrainingDataError(f"training_benchmark_schema_unreadable:{source.predictions_path}") from exc
    missing = [col for col in (id_col, era_col) if col not in columns]
    if missing:
        raise TrainingDataError(f"training_benchmark_identity_columns_missing:{','.join(missing)}")
    benchmark, benchmark_col = load_benchmark_predictions_from_path(
        source.predictions_path,
        source.pred_col,
        benchmark_name=source.name,
        era_col=era_col,
        id_col=id_col,
        data_root=data_root,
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
    if meta_model_data_path is not None:
        return resolve_data_path(meta_model_data_path, data_root=data_root)

    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=data_version,
        dataset_variant=dataset_variant,
    )
    filename = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="meta_model.parquet")
    path = (version_root / filename).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _safe_download(client, filename=f"{data_version}/meta_model.parquet", dest_path=str(path))
    return path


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
    """Load meta model predictions from local parquet path."""
    path = resolve_meta_model_path(
        client,
        data_version,
        dataset_variant=dataset_variant,
        meta_model_data_path=meta_model_data_path,
        data_root=data_root,
    )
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
    """Resolve feature columns used as neutralizers for FNC."""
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
) -> pd.DataFrame | None:
    if "cv_fold" not in predictions.columns:
        return None

    rows: list[pd.DataFrame] = []
    include_payout_metrics = payout_target_col in predictions.columns

    for fold_value, fold_frame in predictions.groupby("cv_fold", sort=True):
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
    agg_map = {source: "mean" for source in value_map if source in post_fold_per_era.columns}
    snapshots = (
        post_fold_per_era.groupby(
            ["run_id", "config_hash", "seed", "target_col", "payout_target_col", "cv_fold"],
            as_index=False,
            dropna=False,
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
) -> tuple[dict[str, pd.DataFrame], dict[str, object], dict[str, pd.DataFrame]]:
    """Summarize prediction metrics and build per-run scoring provenance."""
    if benchmark_model == DEFAULT_BENCHMARK_MODEL:
        benchmark_model = default_benchmark_model(data_version)
    resolved_pred_cols = [str(col) for col in _as_list(pred_cols)]
    requested_scoring_targets = _normalize_requested_scoring_targets(scoring_target_cols)
    resolved_scoring_targets, optional_scoring_targets = _resolve_scoring_targets(
        target_col=target_col,
        scoring_target_cols=scoring_target_cols,
    )

    predictions_path_resolved = Path(predictions_path).expanduser().resolve()
    prediction_frame = _read_table(predictions_path_resolved)
    if era_filter is not None:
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
    fnc_source_paths: tuple[Path, ...] = ()
    fnc_include_validation_only = False
    if missing_scoring_targets or feature_neutral_metrics_enabled:
        fnc_source_paths, fnc_include_validation_only = resolve_fnc_source_paths(
            client=client,
            data_version=data_version,
            dataset_variant=dataset_variant,
            feature_source_paths=feature_source_paths,
            dataset_scope=dataset_scope,
            data_root=data_root,
        )
    target_join_stats: dict[str, int | float] = {}
    if missing_scoring_targets:
        try:
            target_keys = load_fold_data_lazy(
                fnc_source_paths,
                eras=sorted(set(predictions[era_col].tolist()), key=_era_sort_key),
                columns=[era_col, id_col, *missing_scoring_targets],
                era_col=era_col,
                id_col=id_col,
                include_validation_only=fnc_include_validation_only,
                row_ids=pd.Index(predictions[id_col]),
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
    for scoring_target_col in [] if fnc_only else resolved_scoring_targets:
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
    fnc_overlap_eras: set[object] = set()
    resolved_feature_cols: list[str] = []
    if feature_neutral_metrics_enabled:
        resolved_feature_cols = resolve_fnc_feature_columns(
            client=client,
            data_version=data_version,
            dataset_variant=dataset_variant,
            scoring_policy=resolved_scoring_policy,
            data_root=data_root,
        )
        feature_frame = load_fold_data_lazy(
            fnc_source_paths,
            eras=sorted(set(predictions[era_col].tolist()), key=_era_sort_key),
            columns=[era_col, *resolved_feature_cols, id_col],
            era_col=era_col,
            id_col=id_col,
            include_validation_only=fnc_include_validation_only,
            row_ids=pd.Index(predictions[id_col]),
        )
        fnc_preflight = validate_join_source_coverage(
            predictions,
            feature_frame,
            source_name="fnc",
            era_col=era_col,
            id_col=id_col,
        )
        predictions_for_fnc = attach_fnc_features(
            predictions,
            feature_frame,
            feature_cols=resolved_feature_cols,
            era_col=era_col,
            id_col=id_col,
        )
        del feature_frame
        fnc_overlap_rows = int(len(predictions_for_fnc))
        fnc_overlap_eras.update(predictions_for_fnc[era_col].tolist())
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
                    "predictions": _file_fingerprint(predictions_path_resolved),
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
            if shared_payout_baseline_frame is not None:
                baseline_metric_frame = shared_payout_baseline_frame
            else:
                baseline_per_era = per_era_corr(
                    predictions_for_benchmark,
                    [benchmark_col],
                    scoring_target_col,
                    era_col,
                )
                baseline_metric_frame = _single_series_frame(baseline_per_era, benchmark_col)
                if baseline_corr_provenance is None or baseline_corr_provenance.get("mode") != "shared_artifact":
                    baseline_corr_provenance = {
                        "mode": "transient_computed",
                        "target_col": scoring_target_col,
                        "reason": "shared_artifact_unavailable",
                    }
            corr_metric_key = _canonical_target_metric_key(
                metric_name="corr",
                scoring_target_col=scoring_target_col,
                native_target_col=target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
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
        predictions_for_meta, meta_stats = attach_meta_model_predictions(
            predictions,
            meta_model,
            resolved_meta_model_col,
            era_col=era_col,
            id_col=id_col,
            min_overlap_ratio=0.0,
        )
        for scoring_target_col in resolved_contribution_targets:
            mmc_key = _contribution_metric_key(
                metric_name="mmc",
                target_col=scoring_target_col,
                payout_target_col=DEFAULT_PAYOUT_TARGET_COL,
                aliases=target_aliases,
            )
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
            "predictions": _file_fingerprint(predictions_path_resolved),
            "meta_model": _file_fingerprint(meta_model_path),
            "benchmark": _file_fingerprint(benchmark_path) if benchmark_path is not None else None,
        },
        "joins": {
            "predictions_rows": int(len(predictions)),
            "predictions_eras": int(predictions[era_col].nunique()) if era_col in predictions.columns else 0,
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
        provenance_joins["fnc_overlap_eras"] = int(len(fnc_overlap_eras))
        provenance_joins.update(fnc_preflight)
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
) -> tuple[dict[str, pd.DataFrame], dict[str, object], dict[str, pd.DataFrame]]:
    """Summarize prediction metrics and return canonical per-era metric frames."""
    if is_unity(data_version):
        from numereng.features.scoring.unity import score_unity_predictions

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
    )


@lru_cache(maxsize=8)
def _cached_pyarrow_dataset(path_str: str) -> Any:
    ds = import_module("pyarrow.dataset")
    return ds.dataset(path_str, format="parquet")


@lru_cache(maxsize=32)
def _cached_table_columns(path_str: str) -> tuple[str, ...]:
    path = Path(path_str)
    if path.suffix.lower() == ".parquet":
        try:
            pq = import_module("pyarrow.parquet")
        except ImportError:
            return tuple(str(col) for col in _read_parquet_uncached(path).columns)

        try:
            schema = pq.read_schema(path)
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
            return tuple(str(col) for col in _read_parquet_uncached(path).columns)

    raise TrainingDataError(f"training_predictions_file_extension_not_supported:{path}")


@lru_cache(maxsize=16)
def _cached_read_parquet(path_str: str, columns_key: tuple[str, ...] | None) -> pd.DataFrame:
    path = Path(path_str)
    columns = list(columns_key) if columns_key is not None else None
    return _read_parquet_uncached(path, columns=columns)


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


def _table_columns(path: Path) -> list[str]:
    return list(_cached_table_columns(str(path.resolve())))


def _read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return _read_parquet(path, columns=columns)
    raise TrainingDataError(f"training_predictions_file_extension_not_supported:{path}")


def _read_parquet_uncached(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=columns)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_read_failed:{path}") from exc


def _read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    columns_key = tuple(columns) if columns is not None else None
    cached = _cached_read_parquet(str(path.resolve()), columns_key)
    return cached.copy(deep=False)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    try:
        write_parquet(df, path, index=False)
    except ImportError as exc:
        raise TrainingDataError("training_data_parquet_engine_missing") from exc
    except Exception as exc:
        raise TrainingDataError(f"training_data_parquet_write_failed:{path}") from exc
