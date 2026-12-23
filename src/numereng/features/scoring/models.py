"""Data structures for canonical run-scoring workflows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

from numereng.features.holdout import EraFilter

CanonicalScoringStage = Literal[
    "all",
    "fnc",
    "run_metric_series",
    "post_fold",
    "post_training_core",
    "post_training_full",
]


@dataclass(frozen=True)
class BenchmarkSource:
    """Resolved benchmark prediction source used during one scoring pass.

    `predictions_path` / `metadata_path` are the selected terminal files. `predictions_spelling` /
    `metadata_spelling` are the configured names that selected them (the config's own path, or the active-benchmark
    location, absolute under the resolved data root and NOT resolved), kept so a reader that acquires the terminal can
    also hold the configured name to it until it emits (a later retarget of the name is a change of the source, not a
    silently stale selection). Provenance only: they take no part in equality."""

    mode: str
    name: str
    predictions_path: Path
    pred_col: str
    metadata_path: Path | None = None
    predictions_spelling: Path | None = field(default=None, compare=False)
    metadata_spelling: Path | None = field(default=None, compare=False)


@dataclass(frozen=True)
class FrozenSource:
    """One input a frozen evaluation names, with the role and split it was frozen for.

    Roles: `labels`, `neutralizer`, `benchmark`, `benchmark_metadata`, `meta_model`, `derivative`, `feature_catalog`.
    `split` is `train`/`validation` for an official split file and None for a source that serves every scored split (a
    configured benchmark, its metadata, a meta-model, a derivative, the feature catalog). `path` is the resolved path
    the digest was taken from. `column` is the column the role reads from that file when the freeze recorded it (a
    benchmark or meta-model column), else None. One path may appear once per role it was frozen for.

    A `derivative` the freeze associated with a scored target (`scoring_derivative_associations`) also carries that
    `target` and the frozen metadata `reference` (the artifact string naming it): the target's reference must yield
    exactly these bytes, whatever path it resolves to today."""

    role: str
    split: str | None
    path: str
    sha256: str
    column: str | None = None
    target: str | None = None
    reference: str | None = None


@dataclass(frozen=True)
class PredictionsRecord:
    """The prediction-neutralization record a run's own manifest names for its predictions
    (`run.json artifacts.prediction_neutralization`, written by training together with them), as read when the
    saved receipt was decided: its logical name today (`spelling`, symlinks kept), the file that name reached then
    (`path`), the sha256 of the record bytes read then (`sha256`) and the output predictions digest they record
    (`predictions_sha256`: the digest that selects among a receipt's candidate histories). The scorer consumes this
    record, never a guessed sibling, and holds the scored predictions image to `predictions_sha256`."""

    spelling: Path
    path: Path
    sha256: str
    predictions_sha256: str


@dataclass(frozen=True)
class ScoringArtifactBundle:
    """All persisted scoring-side parquet/json artifacts for one run."""

    series_frames: dict[str, pd.DataFrame]
    manifest: dict[str, object]
    stage_frames: dict[str, pd.DataFrame] = field(default_factory=dict)


@dataclass(frozen=True)
class PostTrainingScoringRequest:
    """Inputs required to compute canonical run-scoring artifacts."""

    run_id: str
    config_hash: str
    seed: int | None
    predictions_path: Path
    pred_cols: tuple[str, ...]
    target_col: str
    scoring_target_cols: tuple[str, ...]
    data_version: str
    dataset_variant: str
    feature_set: str
    feature_source_paths: tuple[Path, ...] | None
    dataset_scope: str
    benchmark_source: BenchmarkSource
    meta_model_col: str
    meta_model_data_path: str | Path | None
    era_col: str
    id_col: str
    data_root: Path
    scoring_targets_explicit: bool = False
    stage: CanonicalScoringStage = "all"
    era_filter: EraFilter | None = None
    # A frozen experiment's scientific inputs (resolved path -> sha256: label files, Unity sidecars, the benchmark and
    # its metadata). When set, the scorer compares the identity of the bytes it actually consumes against this map
    # before it returns a result, so nothing unfrozen can reach persistence. None outside a frozen evaluation.
    frozen_sources: Mapping[str, str] | None = None
    # The same frozen inputs by role and split (FrozenSource): what the scorer must read for the splits it scores,
    # present or not on disk, and in which role each shared path may be consumed. None outside a frozen evaluation.
    frozen_inventory: tuple[FrozenSource, ...] | None = None
    # The receipt's own logical spelling of `predictions_path` when it differs (a saved receipt naming a symlink or
    # through a linked directory): pinned beside the resolved selection, it must name that same file when acquired
    # and when the call returns, so a persistent retarget is refused rather than published. None when they agree.
    predictions_alias: Path | None = None
    # The manifest-named neutralization record of these predictions (a saved Unity run that names one): consumed as
    # named and pinned under both its names, its bytes must still be the ones read at the decision, and the scored
    # predictions image must carry the digest it records. None: no named record (a direct call may still find the
    # sibling `<predictions>.neutralization.json`).
    predictions_record: PredictionsRecord | None = None


@dataclass(frozen=True)
class ResolvedScoringPolicy:
    """Explicit scoring semantics resolved for a post-training run."""

    fnc_feature_set: str
    fnc_target_policy: str
    benchmark_min_overlap_ratio: float
    scoring_contract: str = "classic-v5-v1"


_DEFAULT_SCORING_POLICY = ResolvedScoringPolicy(
    fnc_feature_set="fncv3_features",
    fnc_target_policy="scoring_target",
    benchmark_min_overlap_ratio=0.0,
)


def default_scoring_policy() -> ResolvedScoringPolicy:
    """Return the canonical scoring policy for training metrics."""
    return _DEFAULT_SCORING_POLICY


@dataclass(frozen=True)
class PostTrainingScoringResult:
    """Computed summaries, provenance, and artifact payloads from one scoring run."""

    summaries: dict[str, pd.DataFrame]
    score_provenance: dict[str, object]
    policy: ResolvedScoringPolicy
    artifacts: ScoringArtifactBundle
    requested_stage: CanonicalScoringStage = "all"
    refreshed_stages: tuple[str, ...] = ()


RunScoringRequest = PostTrainingScoringRequest
RunScoringResult = PostTrainingScoringResult
