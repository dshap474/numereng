"""Service orchestration for canonical run-scoring workflows.

USAGE:
    result = run_scoring(request=request, client=client)
    with acquired_predictions(request) as (sha256, size):   # the acquisition alone, verified again on exit
        ...
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from numereng.config.datasets import is_unity
from numereng.features import holdout
from numereng.features.scoring.artifacts import executed_canonical_stages
from numereng.features.scoring.frozen_benchmark import (
    frozen_benchmark_reads,
    scored_predictions,
    unbound_reads,
)
from numereng.features.scoring.metrics import (
    _ClassicPreparedState,
    _resolve_scoring_policy,
    _scored_artifact_bundle,
    _summarize_prediction_file_with_scores_materialized,
    acquire_shared_benchmark_derivative,
    build_scoring_artifact_bundle,
    read_decoded_columns,
    score_prediction_file_with_details,
)
from numereng.features.scoring.models import (
    PostTrainingScoringRequest,
    PostTrainingScoringResult,
    RunScoringRequest,
    RunScoringResult,
    default_scoring_policy,
)
from numereng.features.scoring.unity_sources import PinnedReader, PinnedSource, parquet_source
from numereng.features.training.client import TrainingDataClient
from numereng.features.training.errors import TrainingError, TrainingMetricsError

_DEFAULT_SCORE_PREDICTION_FILE_WITH_DETAILS = score_prediction_file_with_details
_DEFAULT_BUILD_SCORING_ARTIFACT_BUNDLE = build_scoring_artifact_bundle


def run_scoring(
    *,
    request: RunScoringRequest,
    client: TrainingDataClient,
) -> RunScoringResult:
    """Compute canonical run-scoring outputs from persisted predictions.

    A frozen request (`frozen_sources`) consumes only frozen bytes: Unity compares every pinned source inside its own
    request; Classic decodes its benchmark (and frozen metadata) and, with the role inventory, its label and feature
    files from request-owned, digest-verified images, for scoring and artifact generation alike. Every Classic call,
    frozen or not, anchors its predictions spelling once (workspace-rebased, symlinks kept) and acquires that file
    once into an image that its population check, metric stage, artifact stage and provenance digest all consume,
    handed to each stage as an explicit loan (scored_predictions; never looked up again by name). Every call owns its
    binding: an unfrozen call (even one nested in a frozen call) reads live paths and inherits no pins, and the
    caller's binding holds again when it returns."""

    if is_unity(request.data_version):  # the Unity adapter owns the stage guard (stage="fnc" is rejected there)
        from numereng.features.scoring.unity_artifacts import run_unity_scoring

        with unbound_reads():
            return run_unity_scoring(request=request)
    with _classic_acquisition(request) as scored:
        return _run_classic_scoring(request=request, client=client, scored=scored)


@contextmanager
def acquired_predictions(request: RunScoringRequest) -> Iterator[tuple[str, int]]:
    """run_scoring's own acquisition of a request's scored inputs, without scoring: the same adapter choice, record
    guard, frozen binding, predictions spelling and receipt alias checks (Unity: unity_artifacts
    acquired_unity_predictions; Classic: _classic_acquisition), yielding the (sha256, size) of the acquired predictions
    image. The acquisition is held until the context exits, where it is verified exactly as a scoring call verifies it
    on return (the live names still reach the acquired files with their content), so a holder that exits inside a
    decision (closeout's seal) makes that decision on the very bytes it verified. A frozen Classic acquisition also
    resolves the declared benchmark derivative the metric stage consumes (acquire_shared_benchmark_derivative), held
    and verified with the binding (repair-33). A refusal is the scorer's own token
    (`prediction_neutralization_requires_unity`, `training_predictions_source_changed:<spelling>`, ...)."""
    if is_unity(request.data_version):
        from numereng.features.scoring.unity_artifacts import acquired_unity_predictions

        with unbound_reads(), acquired_unity_predictions(request) as identity:
            yield identity
        return
    with _classic_acquisition(request) as scored:
        if request.frozen_sources is not None:  # the frozen derivative the metric stage acquires, held with the binding
            acquire_shared_benchmark_derivative(
                benchmark_metadata_path=request.benchmark_source.metadata_path,
                data_root=request.data_root,
                era_col=request.era_col,
            )
        yield scored.image_identity()


@contextmanager
def _classic_acquisition(request: RunScoringRequest) -> Iterator[PinnedSource]:
    """A Classic call's acquisition: the record guard, then (frozen) the benchmark, metadata and label binding, then
    the scored predictions with the receipt's alias (scored_predictions), each verified again when the context
    exits."""
    if request.predictions_record is not None:  # only Unity training neutralizes predictions and writes this record
        raise TrainingError("prediction_neutralization_requires_unity")
    alias = request.predictions_alias  # the receipt's own name, pinned beside the selection it resolved to
    if request.frozen_sources is None:
        with unbound_reads(), scored_predictions(request.predictions_path, alias=alias) as scored:
            yield scored
        return
    with (
        frozen_benchmark_reads(request.benchmark_source, request.frozen_sources, request.frozen_inventory),
        scored_predictions(request.predictions_path, alias=alias) as scored,
    ):
        yield scored


def _run_classic_scoring(
    *, request: RunScoringRequest, client: TrainingDataClient, scored: PinnedSource
) -> RunScoringResult:
    policy = default_scoring_policy()
    population = _validate_requested_population(request, scored)

    if (
        score_prediction_file_with_details is _DEFAULT_SCORE_PREDICTION_FILE_WITH_DETAILS
        and build_scoring_artifact_bundle is _DEFAULT_BUILD_SCORING_ARTIFACT_BUNDLE
        and request.stage != "fnc"
    ):
        prepared_state = _ClassicPreparedState()
        resolved_pred_cols = [str(col) for col in request.pred_cols]
        summaries, score_provenance, metric_frames = _summarize_prediction_file_with_scores_materialized(
            predictions_path=request.predictions_path,
            pred_cols=resolved_pred_cols,
            target_col=request.target_col,
            scoring_target_cols=list(request.scoring_target_cols),
            scoring_targets_explicit=request.scoring_targets_explicit,
            data_version=request.data_version,
            dataset_variant=request.dataset_variant,
            feature_set=request.feature_set,
            feature_source_paths=request.feature_source_paths,
            dataset_scope=request.dataset_scope,
            client=client,
            benchmark_model=request.benchmark_source.pred_col,
            benchmark_name=request.benchmark_source.name,
            benchmark_data_path=request.benchmark_source.predictions_path,
            benchmark_metadata_path=request.benchmark_source.metadata_path,
            meta_model_data_path=request.meta_model_data_path,
            meta_model_col=request.meta_model_col,
            era_col=request.era_col,
            id_col=request.id_col,
            data_root=request.data_root,
            include_feature_neutral_metrics=request.stage in {"all", "post_training_full", "fnc"},
            fnc_only=False,
            scoring_policy=_resolve_scoring_policy(policy),
            era_filter=request.era_filter,
            scored=scored,
            state_out=prepared_state,
        )
        if len(resolved_pred_cols) != 1:
            raise TrainingMetricsError("training_scoring_artifacts_single_prediction_required")
        artifacts, benchmark_joins = _scored_artifact_bundle(
            run_id=request.run_id,
            config_hash=request.config_hash,
            seed=request.seed,
            prediction_col=resolved_pred_cols[0],
            resolved_pred_cols=resolved_pred_cols,
            target_col=request.target_col,
            scoring_target_cols=list(request.scoring_target_cols),
            scoring_targets_explicit=request.scoring_targets_explicit,
            summaries=summaries,
            metric_frames=metric_frames,
            benchmark_source=request.benchmark_source,
            client=client,
            data_version=request.data_version,
            dataset_variant=request.dataset_variant,
            feature_set=request.feature_set,
            feature_source_paths=request.feature_source_paths,
            dataset_scope=request.dataset_scope,
            meta_model_col=request.meta_model_col,
            meta_model_data_path=request.meta_model_data_path,
            era_col=request.era_col,
            id_col=request.id_col,
            data_root=request.data_root,
            requested_stage=request.stage,
            scoring_policy=policy,
            era_filter=request.era_filter,
            scored=scored,
            prepared_state=prepared_state,
        )
    else:
        summaries, score_provenance, metric_frames = score_prediction_file_with_details(
            predictions_path=request.predictions_path,
            pred_cols=list(request.pred_cols),
            target_col=request.target_col,
            scoring_target_cols=list(request.scoring_target_cols),
            scoring_targets_explicit=request.scoring_targets_explicit,
            data_version=request.data_version,
            dataset_variant=request.dataset_variant,
            feature_set=request.feature_set,
            feature_source_paths=request.feature_source_paths,
            dataset_scope=request.dataset_scope,
            client=client,
            benchmark_model=request.benchmark_source.pred_col,
            benchmark_name=request.benchmark_source.name,
            benchmark_data_path=request.benchmark_source.predictions_path,
            benchmark_metadata_path=request.benchmark_source.metadata_path,
            meta_model_data_path=request.meta_model_data_path,
            meta_model_col=request.meta_model_col,
            era_col=request.era_col,
            id_col=request.id_col,
            data_root=request.data_root,
            include_feature_neutral_metrics=request.stage in {"all", "post_training_full", "fnc"},
            fnc_only=request.stage == "fnc",
            scoring_policy=policy,
            era_filter=request.era_filter,
            scored=scored,
        )
        artifacts, benchmark_joins = build_scoring_artifact_bundle(
            run_id=request.run_id,
            config_hash=request.config_hash,
            seed=request.seed,
            predictions_path=request.predictions_path,
            pred_cols=list(request.pred_cols),
            target_col=request.target_col,
            scoring_target_cols=list(request.scoring_target_cols),
            scoring_targets_explicit=request.scoring_targets_explicit,
            summaries=summaries,
            metric_frames=metric_frames,
            benchmark_source=request.benchmark_source,
            client=client,
            data_version=request.data_version,
            dataset_variant=request.dataset_variant,
            feature_set=request.feature_set,
            feature_source_paths=request.feature_source_paths,
            dataset_scope=request.dataset_scope,
            meta_model_col=request.meta_model_col,
            meta_model_data_path=request.meta_model_data_path,
            era_col=request.era_col,
            id_col=request.id_col,
            data_root=request.data_root,
            requested_stage=request.stage,
            scoring_policy=policy,
            era_filter=request.era_filter,
            scored=scored,
        )
    refreshed_stages = executed_canonical_stages(request.stage, artifacts.stage_frames)

    score_provenance["execution"] = {"requested_stage": request.stage}
    if request.era_filter is not None:
        score_provenance["era_filter"] = {
            "mode": request.era_filter.mode,
            "eras": sorted(request.era_filter.eras),
            "population_fingerprint": request.era_filter.population_fingerprint,
            "row_count": len(request.era_filter.row_keys) if request.era_filter.row_keys is not None else None,
            "scored_population": population,
        }
    score_provenance["benchmark_source"] = {
        "mode": request.benchmark_source.mode,
        "name": request.benchmark_source.name,
        "predictions_path": str(request.benchmark_source.predictions_path),
        "source_pred_col": request.benchmark_source.pred_col,
        "scoring_col": request.benchmark_source.name,
        "metadata_path": (
            str(request.benchmark_source.metadata_path) if request.benchmark_source.metadata_path else None
        ),
    }
    columns_payload = score_provenance.setdefault("columns", {})
    if isinstance(columns_payload, dict):
        columns_payload["benchmark_prediction_col"] = request.benchmark_source.pred_col
        columns_payload["benchmark_scoring_col"] = request.benchmark_source.name
        columns_payload["target_families_emitted"] = {
            "corr_fnc": sorted(
                {
                    "native",
                    *(["ender20"] if "corr_ender20" in metric_frames or "fnc_ender20" in metric_frames else []),
                }
            ),
            "contribution": sorted(
                {
                    *(["ender20"] if "mmc" in summaries or "bmc" in summaries else []),
                    *(
                        ["aliased"]
                        if any(key.startswith(("mmc_", "bmc_", "bmc_last_200_eras_")) for key in summaries)
                        else []
                    ),
                }
            ),
        }
    joins_payload = score_provenance.setdefault("joins", {})
    if isinstance(joins_payload, dict):
        joins_payload["benchmark_source"] = benchmark_joins
    score_provenance["artifacts"] = {
        "scoring_manifest": "artifacts/scoring/manifest.json",
        "charts": sorted(key for key in artifacts.stage_frames.keys() if key == "run_metric_series"),
        "stage_files": sorted(key for key in artifacts.stage_frames.keys()),
        "requested_stage": request.stage,
        "refreshed_canonical_stages": refreshed_stages,
    }
    score_provenance["stages"] = artifacts.manifest.get("stages", {})
    if any(key == "fnc" or key.startswith("fnc_") for key in summaries):
        sources_raw = score_provenance.get("sources", {})
        sources = dict(sources_raw) if isinstance(sources_raw, dict) else {}
        feature_sources = sources.get("fnc_feature_sources", [])
        fingerprinted_sources = []
        for source in feature_sources if isinstance(feature_sources, list) else []:
            if isinstance(source, str):
                path = Path(source)
                source = {"path": str(path), "size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            fingerprinted_sources.append(source)
        sources["fnc_feature_sources"] = fingerprinted_sources
        native_fnc = summaries.get("fnc")
        fnc_available = native_fnc is not None and native_fnc["mean"].notna().any()
        fnc_provenance = {
            "status": "succeeded" if fnc_available else "unavailable",
            "reason": None if fnc_available else "insufficient_rows_or_constant_predictions",
            "definition": "numerai_tools.scoring.feature_neutral_corr",
            "eligibility_policy": "rows_gt_features_plus_intercept_nonconstant_v1",
            "numerai_tools_version": version("numerai-tools"),
            "feature_set": policy.fnc_feature_set,
            "feature_count": columns_payload.get("fnc_feature_count") if isinstance(columns_payload, dict) else None,
            "data_version": request.data_version,
            "dataset_variant": request.dataset_variant,
            "target_col": request.target_col,
            "targets": columns_payload.get("fnc_target_cols", []) if isinstance(columns_payload, dict) else [],
            "sources": sources,
            "joins": dict(joins_payload) if isinstance(joins_payload, dict) else {},
            "era_filter": score_provenance.get("era_filter"),
        }
        score_provenance["fnc"] = fnc_provenance
        artifacts.manifest["fnc"] = fnc_provenance

    return RunScoringResult(
        summaries=summaries,
        score_provenance=score_provenance,
        policy=policy,
        artifacts=artifacts,
        requested_stage=request.stage,
        refreshed_stages=tuple(refreshed_stages),
    )


def _validate_requested_population(
    request: RunScoringRequest, scored: PinnedSource | None = None
) -> dict[str, object] | None:
    """The requested row keys against the scored rows: Classic reads its call's predictions image (`scored`, the
    explicit loan), Unity its request's pinned bytes. Era and id are projected as the scored decode names them
    (read_decoded_columns: a field stored under another name and recorded for `id` is the id), never by assuming the
    logical name is the physical field's. A column the decode does not name is not projected, so a missing era or id
    (or an id held as the index) is the holdout's typed refusal; an ambiguous binding or an unreadable schema is
    refused before any read."""
    era_filter = request.era_filter
    if era_filter is None or era_filter.row_keys is None:
        return None

    def source() -> object:
        return PinnedReader(scored) if scored is not None else parquet_source(request.predictions_path)

    label = scored.path if scored is not None else request.predictions_path
    frame = read_decoded_columns(source, [request.era_col, request.id_col], label=label)
    with unbound_reads():  # caller code runs outside the call
        filtered = era_filter.apply(frame, era_col=request.era_col)
    keys = holdout.prediction_row_keys(filtered, era_col=request.era_col, id_col=request.id_col)
    actual = frozenset(keys)
    if actual != era_filter.row_keys or len(keys) != len(era_filter.row_keys):
        raise TrainingError(
            f"scoring_common_population_mismatch:expected={len(era_filter.row_keys)}:actual={len(actual)}"
        )
    return {
        "rows": len(keys),
        "fingerprint": holdout.population_fingerprint(keys),
        "eras": sorted({str(value) for value in filtered[request.era_col].tolist()}),
    }


def run_post_training_scoring(
    *,
    request: PostTrainingScoringRequest,
    client: TrainingDataClient,
) -> PostTrainingScoringResult:
    """Backward-compatible alias for the canonical run scorer."""

    return run_scoring(request=request, client=client)
