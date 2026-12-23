"""Data structures and memory-conscious batch extraction for training workflows.

USAGE:
    batch = build_model_data_loader(full=frame, x_cols=features, era_col="era",
                                    target_col="target", id_col="id").load(["0001"])
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from numereng.features.scoring.metrics import attach_benchmark_predictions
from numereng.features.scoring.models import CanonicalScoringStage
from numereng.features.training.errors import TrainingDataError
from numereng.features.training.repo import list_lazy_source_eras, load_fold_data_lazy

_KNOWN_X_GROUPS = {
    "features",
    "baseline",
}
_DEFAULT_X_GROUPS = ("features",)


# --------------------------------------------------------------------------- #
# Data batches and providers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelDataBatch:
    """Typed training batch for one train/validation fold."""

    X: pd.DataFrame
    y: pd.Series
    era: pd.Series
    id: pd.Series | None


@dataclass(frozen=True)
class ModelDataLoader:
    """Era-based batch loader over a single prepared full dataset."""

    full: pd.DataFrame
    era_col: str
    target_col: str
    id_col: str | None
    x_cols: tuple[str, ...]

    def load(self, eras: Sequence[object], *, allow_shared_views: bool = False) -> ModelDataBatch:
        """Load one batch for a set of eras."""
        rows = np.flatnonzero(self.full[self.era_col].isin(eras).to_numpy())
        if allow_shared_views and (len(rows) == 0 or rows[-1] - rows[0] + 1 == len(rows)):
            # Opt-in for models that treat their inputs as read-only. A regular
            # walk-forward fold is a contiguous slice of the loaded era table.
            start, stop = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 0)
            subset = self.full.iloc[start:stop]
            X = pd.DataFrame({name: subset[name] for name in self.x_cols}, index=subset.index, copy=False)
            return ModelDataBatch(
                X=X,
                y=subset[self.target_col],
                era=subset[self.era_col],
                id=_subset_id_series(subset, self.id_col),
            )
        index = self.full.index.take(rows)
        # Copy each selected column only once. A wide intermediate row subset
        # followed by X = subset[features] otherwise duplicates the whole fold.
        X = pd.DataFrame({name: self.full[name].array.take(rows) for name in self.x_cols}, index=index, copy=False)
        y = pd.Series(self.full[self.target_col].array.take(rows), index=index, name=self.target_col, copy=False)
        era = pd.Series(self.full[self.era_col].array.take(rows), index=index, name=self.era_col, copy=False)
        full_ids = _subset_id_series(self.full, self.id_col)
        ids = (
            pd.Series(full_ids.array.take(rows), index=index, name=self.id_col, copy=False)
            if full_ids is not None
            else None
        )
        return ModelDataBatch(X=X, y=y, era=era, id=ids)

    def list_eras(self) -> list[object]:
        """Return sorted unique eras available to this provider."""
        return sorted(set(self.full[self.era_col].tolist()), key=_era_sort_key)


@dataclass(frozen=True)
class LazyParquetFoldDataProvider:
    """Fold-scoped parquet reader with era/column pushdown."""

    source_paths: tuple[Path, ...]
    era_col: str
    target_col: str
    id_col: str | None
    x_cols: tuple[str, ...]
    include_validation_only: bool = True
    join_columns: tuple[FoldJoinColumn, ...] = ()
    keep_validation_nulls: bool = False
    feature_storage_dir: Path | None = None

    def load(
        self, eras: Sequence[object], *, row_ids: pd.Index | None = None, labeled_only: bool = False
    ) -> ModelDataBatch:
        """Load one fold batch directly from parquet sources."""
        columns = _dedupe_columns([self.era_col, self.target_col, *self.x_cols])
        if self.id_col:
            columns.append(self.id_col)
        join_names = {join.column for join in self.join_columns}
        source_columns = [name for name in columns if name not in join_names]
        metadata_columns = [self.era_col, self.target_col, *([self.id_col] if self.id_col else [])]
        frame = load_fold_data_lazy(
            self.source_paths,
            eras=[*eras],
            columns=metadata_columns if self.join_columns else source_columns,
            era_col=self.era_col,
            target_col=self.target_col,
            id_col=self.id_col,
            include_validation_only=self.include_validation_only,
            keep_validation_nulls=self.keep_validation_nulls,
            row_ids=row_ids,
            feature_storage_dir=self.feature_storage_dir,
            labeled_only=labeled_only,
        )
        if self.join_columns:
            if not self.id_col:
                raise ValueError("id_col is required for lazy join columns")
            for join_column in self.join_columns:
                benchmark = join_column.frame
                benchmark_ids = (
                    benchmark.index if benchmark.index.name == self.id_col else pd.Index(benchmark[self.id_col])
                )
                frame = frame.loc[frame[self.id_col].isin(benchmark_ids)]
                if frame.empty:
                    frame[join_column.column] = pd.Series(index=frame.index, dtype=float)
                    continue
                frame = attach_benchmark_predictions(
                    frame,
                    join_column.frame,
                    join_column.column,
                    era_col=self.era_col,
                    id_col=self.id_col,
                )
            if any(name not in frame.columns for name in source_columns):
                # Join identifiers before allocating features. The reader writes
                # only surviving rows, so a baseline join never copies a wide fold.
                features = load_fold_data_lazy(
                    self.source_paths,
                    eras=[*eras],
                    columns=source_columns,
                    feature_storage_dir=self.feature_storage_dir,
                    labeled_only=labeled_only,
                    row_ids=(
                        pd.MultiIndex.from_frame(frame[[self.era_col, self.id_col]])
                        if self.id_col == "numerai_ticker"
                        else pd.Index(frame[self.id_col])
                    ),
                    era_col=self.era_col,
                    target_col=self.target_col,
                    id_col=self.id_col,
                    include_validation_only=self.include_validation_only,
                    keep_validation_nulls=self.keep_validation_nulls,
                )
                if not np.array_equal(features[self.id_col].to_numpy(), frame[self.id_col].to_numpy()):
                    raise TrainingDataError("training_baseline_row_order_changed")
                if not np.array_equal(features[self.era_col].to_numpy(), frame[self.era_col].to_numpy()):
                    raise TrainingDataError("training_baseline_date_order_changed")
                frame = pd.DataFrame(
                    {
                        **{name: features[name].array for name in source_columns},
                        **{name: frame[name].array for name in join_names},
                    },
                    index=frame.index,
                    copy=False,
                )
        # This frame is private to this load; share its final feature buffers
        # instead of copying them again just to remove labels/identifiers.
        X = pd.DataFrame({name: frame[name] for name in self.x_cols}, index=frame.index, copy=False)
        y = frame[self.target_col]
        era = frame[self.era_col]
        ids = frame[self.id_col] if self.id_col else None
        return ModelDataBatch(X=X, y=y, era=era, id=ids)

    def load_metadata(self, eras: Sequence[object]) -> ModelDataBatch:
        """Load labels and join columns for validation before allocating features."""
        return replace(self, x_cols=tuple(join.column for join in self.join_columns)).load(eras)

    def list_eras(self) -> list[object]:
        """Return sorted unique eras from lazy parquet sources."""
        return list_lazy_source_eras(
            self.source_paths,
            era_col=self.era_col,
            target_col=self.target_col,
            include_validation_only=self.include_validation_only,
        )


@runtime_checkable
class ModelDataLoaderProtocol(Protocol):
    """Protocol for loader objects used by CV routines."""

    def load(self, eras: Sequence[object]) -> ModelDataBatch:
        """Load one train/validation batch for a list of eras."""

    def list_eras(self) -> list[object]:
        """Return sorted unique eras available to this loader."""


@dataclass(frozen=True)
class TrainingRunResult:
    """Top-level training run outputs."""

    run_id: str
    predictions_path: Path
    results_path: Path
    model_artifact_path: Path | None = None
    model_manifest_path: Path | None = None


@dataclass(frozen=True)
class TrainingRunPreview:
    """Deterministic preview of one training run before execution starts."""

    run_id: str
    run_hash: str
    config_hash: str
    run_dir: Path
    predictions_path: Path
    results_path: Path
    scoring_dir: Path
    run_manifest_path: Path


@dataclass(frozen=True)
class ScoreRunResult:
    """Top-level score-only run outputs."""

    run_id: str
    predictions_path: Path
    results_path: Path
    metrics_path: Path
    score_provenance_path: Path
    requested_stage: CanonicalScoringStage = "all"
    refreshed_stages: tuple[str, ...] = ()


@dataclass(frozen=True)
class FoldJoinColumn:
    """Fold-time join source attached by `(id, era)`."""

    frame: pd.DataFrame
    column: str


@dataclass(frozen=True)
class BaselineAttachment:
    """Training frame with the configured baseline column joined on, plus resolved provenance."""

    frame: pd.DataFrame
    baseline: pd.DataFrame
    baseline_col: str
    baseline_name: str
    baseline_predictions_path: str
    baseline_pred_col: str
    baseline_predictions_sha256: str | None = None

    def identity(self) -> dict[str, object]:
        """The consumed baseline's identity, in resolve_model_baseline_identity's shape, from the joined bytes."""
        return {
            "name": self.baseline_name,
            "pred_col": self.baseline_pred_col,
            "predictions_sha256": self.baseline_predictions_sha256,
        }


def build_model_data_loader(
    *,
    full: pd.DataFrame,
    x_cols: Iterable[str],
    era_col: str,
    target_col: str,
    id_col: str | None,
) -> ModelDataLoader:
    """Create validated data loader for CV batches."""
    resolved_x_cols = tuple(x_cols)
    if not resolved_x_cols:
        raise ValueError("x_cols must be a non-empty list")
    return ModelDataLoader(
        full=full,
        era_col=era_col,
        target_col=target_col,
        id_col=id_col,
        x_cols=resolved_x_cols,
    )


def build_lazy_parquet_data_loader(
    *,
    source_paths: Sequence[Path],
    x_cols: Iterable[str],
    era_col: str,
    target_col: str,
    id_col: str | None,
    include_validation_only: bool = True,
    join_columns: Sequence[FoldJoinColumn] | None = None,
    keep_validation_nulls: bool = False,
    feature_storage_dir: Path | None = None,
) -> LazyParquetFoldDataProvider:
    """Create fold-lazy parquet loader for era-scoped reads."""
    resolved_x_cols = tuple(x_cols)
    if not resolved_x_cols:
        raise ValueError("x_cols must be a non-empty list")
    if not source_paths:
        raise ValueError("source_paths must be non-empty")
    return LazyParquetFoldDataProvider(
        source_paths=tuple(source_paths),
        era_col=era_col,
        target_col=target_col,
        id_col=id_col,
        x_cols=resolved_x_cols,
        include_validation_only=include_validation_only,
        join_columns=tuple(join_columns or []),
        keep_validation_nulls=keep_validation_nulls,
        feature_storage_dir=feature_storage_dir,
    )


def normalize_x_groups(x_groups: Iterable[str] | None) -> list[str]:
    """Normalize requested model x groups with defaults."""
    if not x_groups:
        x_groups = list(_DEFAULT_X_GROUPS)

    normalized: list[str] = []
    for key in x_groups:
        resolved = key
        if resolved in {"target", "y"}:
            continue
        if resolved in {"era", "id"}:
            raise ValueError(f"training_model_x_groups_not_supported:{resolved}")
        # Benchmark model predictions are metrics/ensemble inputs, not model
        # training features.
        if resolved in {"benchmark", "benchmarks", "benchmark_models"}:
            raise ValueError("training_model_x_groups_benchmark_not_supported")

        if resolved not in _KNOWN_X_GROUPS:
            raise ValueError(f"Unknown x_group '{resolved}'. Supported keys: {sorted(_KNOWN_X_GROUPS)}")

        if resolved not in normalized:
            normalized.append(resolved)

    for required in _DEFAULT_X_GROUPS:
        if required not in normalized:
            normalized.append(required)

    return normalized


def build_x_cols(
    *,
    x_groups: Sequence[str],
    features: Sequence[str],
    era_col: str,
    id_col: str | None,
    baseline_col: str | None = None,
) -> list[str]:
    """Expand x groups into explicit ordered feature columns."""
    x_cols: list[str] = []

    for key in x_groups:
        if key == "features":
            x_cols.extend(features)
        elif key == "baseline":
            if not baseline_col:
                raise ValueError("baseline requested but no baseline column provided")
            x_cols.append(baseline_col)
        else:
            raise ValueError(f"Unknown x_group '{key}'")

    seen: set[str] = set()
    ordered: list[str] = []
    for col in x_cols:
        if col in seen:
            continue
        seen.add(col)
        ordered.append(col)
    return ordered


def _era_sort_key(era: object) -> int | str:
    if isinstance(era, str) and era.isdigit():
        return int(era)
    if isinstance(era, int):
        return era
    return str(era)


def _subset_id_series(subset: pd.DataFrame, id_col: str | None) -> pd.Series | None:
    if not id_col:
        return None
    if id_col in subset.columns:
        return subset[id_col]
    if subset.index.name == id_col:
        return subset.index.to_series(index=subset.index, name=id_col)
    return None


def _dedupe_columns(columns: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for col in columns:
        if col in seen:
            continue
        seen.add(col)
        ordered.append(col)
    return ordered
