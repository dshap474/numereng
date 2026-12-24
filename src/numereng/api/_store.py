"""Store API handlers."""

from __future__ import annotations

from numereng.api.contracts import (
    StoreDeleteRunsRequest,
    StoreDeleteRunsResponse,
    StoreDoctorRequest,
    StoreDoctorResponse,
    StoreIndexExperimentsRequest,
    StoreIndexExperimentsResponse,
    StoreIndexRequest,
    StoreIndexResponse,
    StoreInitRequest,
    StoreInitResponse,
    StoreMaterializeVizArtifactsFailureResponse,
    StoreMaterializeVizArtifactsRequest,
    StoreMaterializeVizArtifactsResponse,
    StorePrunePredictionsExcludedResponse,
    StorePrunePredictionsRequest,
    StorePrunePredictionsResponse,
    StorePrunePredictionsRunResponse,
    StorePublishUnityEvalRequest,
    StorePublishUnityEvalResponse,
    StorePublishUnityEvalRunResponse,
    StoreRebuildFailureResponse,
    StoreRebuildRequest,
    StoreRebuildResponse,
    StoreRunExecutionBackfillRequest,
    StoreRunExecutionBackfillResponse,
    StoreRunLifecycleRepairRequest,
    StoreRunLifecycleRepairResponse,
)
from numereng.features.experiments import ExperimentError
from numereng.features.store import StoreError
from numereng.platform.errors import PackageError


def store_init(request: StoreInitRequest | None = None) -> StoreInitResponse:
    """Bootstrap store DB and required filesystem directories."""
    from numereng import api as api_module

    resolved_request = StoreInitRequest() if request is None else request
    try:
        result = api_module.init_store_db(store_root=resolved_request.store_root)
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StoreInitResponse(
        store_root=str(result.store_root),
        db_path=str(result.db_path),
        created=result.created,
        schema_migration=result.schema_migration,
    )


def store_index_run(request: StoreIndexRequest) -> StoreIndexResponse:
    """Index one run directory into store DB tables."""
    from numereng import api as api_module

    try:
        result = api_module.index_run(store_root=request.store_root, run_id=request.run_id)
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StoreIndexResponse(
        run_id=result.run_id,
        status=result.status,
        metrics_indexed=result.metrics_indexed,
        artifacts_indexed=result.artifacts_indexed,
        run_path=str(result.run_path),
        warnings=list(result.warnings),
    )


def store_index_experiments(request: StoreIndexExperimentsRequest) -> StoreIndexExperimentsResponse:
    """Copy every experiment manifest into the store DB."""
    from numereng import api as api_module

    try:
        indexed = api_module.index_experiments(store_root=request.store_root)
    except (ExperimentError, StoreError) as exc:
        raise PackageError(str(exc)) from exc
    return StoreIndexExperimentsResponse(indexed=len(indexed))


def store_delete_runs(request: StoreDeleteRunsRequest) -> StoreDeleteRunsResponse:
    """Dry-run or delete runs with their index rows and manifest entries."""
    from numereng import api as api_module

    try:
        result = api_module.delete_runs(
            store_root=request.store_root,
            run_ids=request.run_ids,
            experiment_id=request.experiment_id,
            apply=request.apply,
            allow_shared=request.allow_shared,
        )
    except (ExperimentError, StoreError) as exc:
        raise PackageError(str(exc)) from exc
    return StoreDeleteRunsResponse(
        dry_run=result.dry_run,
        run_ids=list(result.run_ids),
        run_dirs=list(result.run_dirs),
        experiments=result.experiments,
        db_rows=result.db_rows,
        blocked=list(result.blocked),
    )


def store_rebuild(request: StoreRebuildRequest | None = None) -> StoreRebuildResponse:
    """Re-index all run directories into store DB tables."""
    from numereng import api as api_module

    resolved_request = StoreRebuildRequest() if request is None else request
    try:
        result = api_module.rebuild_run_index(store_root=resolved_request.store_root)
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StoreRebuildResponse(
        store_root=str(result.store_root),
        db_path=str(result.db_path),
        scanned_runs=result.scanned_runs,
        indexed_runs=result.indexed_runs,
        failed_runs=result.failed_runs,
        failures=[StoreRebuildFailureResponse(run_id=item.run_id, error=item.error) for item in result.failures],
    )


def store_doctor(request: StoreDoctorRequest | None = None) -> StoreDoctorResponse:
    """Run store consistency diagnostics against filesystem + DB state."""
    from numereng import api as api_module

    resolved_request = StoreDoctorRequest() if request is None else request
    try:
        result = api_module.doctor_store(
            store_root=resolved_request.store_root,
            fix_strays=resolved_request.fix_strays,
        )
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StoreDoctorResponse(
        store_root=str(result.store_root),
        db_path=str(result.db_path),
        ok=result.ok,
        issues=list(result.issues),
        stats=result.stats,
        stray_cleanup_applied=result.stray_cleanup_applied,
        deleted_paths=list(result.deleted_paths),
        missing_paths=list(result.missing_paths),
    )


def store_materialize_viz_artifacts(
    request: StoreMaterializeVizArtifactsRequest,
) -> StoreMaterializeVizArtifactsResponse:
    """Persist visualization artifacts for existing runs."""
    from numereng import api as api_module

    try:
        result = api_module.materialize_viz_artifacts(
            store_root=request.store_root,
            kind=request.kind,
            run_id=request.run_id,
            experiment_id=request.experiment_id,
            all_runs=request.all,
        )
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StoreMaterializeVizArtifactsResponse(
        store_root=str(result.store_root),
        kind=result.kind,
        scoped_run_count=result.scoped_run_count,
        created_count=result.created_count,
        skipped_count=result.skipped_count,
        failed_count=result.failed_count,
        failures=[
            StoreMaterializeVizArtifactsFailureResponse(run_id=item.run_id, error=item.error)
            for item in result.failures
        ],
    )


def store_prune_predictions(request: StorePrunePredictionsRequest) -> StorePrunePredictionsResponse:
    """Dry-run or delete persisted prediction artifacts for selected runs."""
    from numereng import api as api_module

    try:
        result = api_module.prune_predictions(
            store_root=request.store_root,
            run_ids=request.run_ids,
            experiment_id=request.experiment_id,
            all_runs=request.all,
            apply=request.apply,
        )
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StorePrunePredictionsResponse(
        store_root=str(result.store_root),
        dry_run=result.dry_run,
        candidate_count=result.candidate_count,
        pruned_count=result.pruned_count,
        excluded_count=result.excluded_count,
        reclaimable_bytes=result.reclaimable_bytes,
        reclaimed_bytes=result.reclaimed_bytes,
        pruned=[
            StorePrunePredictionsRunResponse(
                run_id=item.run_id,
                bytes=item.bytes,
                predictions_dir=str(item.predictions_dir),
            )
            for item in result.pruned
        ],
        excluded=[
            StorePrunePredictionsExcludedResponse(run_id=item.run_id, reason=item.reason) for item in result.excluded
        ],
    )


def store_repair_run_lifecycles(
    request: StoreRunLifecycleRepairRequest | None = None,
) -> StoreRunLifecycleRepairResponse:
    """Sweep local lifecycle rows and reconcile stale/orphaned active runs."""
    from numereng import api as api_module

    resolved_request = StoreRunLifecycleRepairRequest() if request is None else request
    try:
        result = api_module.reconcile_run_lifecycles_record(
            store_root=resolved_request.store_root,
            run_id=resolved_request.run_id,
            active_only=resolved_request.active_only,
        )
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StoreRunLifecycleRepairResponse(
        store_root=str(result.store_root),
        scanned_count=result.scanned_count,
        unchanged_count=result.unchanged_count,
        reconciled_count=result.reconciled_count,
        reconciled_stale_count=result.reconciled_stale_count,
        reconciled_canceled_count=result.reconciled_canceled_count,
        run_ids=list(result.run_ids),
    )


def store_backfill_run_execution(
    request: StoreRunExecutionBackfillRequest,
) -> StoreRunExecutionBackfillResponse:
    """Backfill durable run execution provenance into existing manifests."""
    from numereng import api as api_module

    try:
        result = api_module.backfill_run_execution(
            store_root=request.store_root,
            run_id=request.run_id,
            all_runs=request.all,
        )
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StoreRunExecutionBackfillResponse(
        store_root=str(result.store_root),
        scanned_count=result.scanned_runs,
        updated_count=result.updated_runs,
        skipped_count=result.skipped_runs,
        ambiguous_runs=list(result.ambiguous_runs),
        updated_run_ids=list(result.updated_run_ids),
        skipped_run_ids=list(result.skipped_run_ids),
    )


def store_publish_unity_eval(request: StorePublishUnityEvalRequest) -> StorePublishUnityEvalResponse:
    """Publish canonical Unity evaluation runs from per-date comparison parquets."""
    from numereng import api as api_module

    try:
        result = api_module.publish_unity_eval_runs(
            store_root=request.store_root,
            experiment_id=request.experiment_id,
            comparison_dir=request.comparison_dir,
            include_cols=request.include_cols or None,
            exclude_prefixes=request.exclude_prefixes,
            rename_map=request.rename_map or None,
            normalize_seed_suffix=request.normalize_seed_suffix,
            model_type=request.model_type,
            model_type_map=request.model_type_map or None,
            target_col=request.target_col,
            target_col_map=request.target_col_map or None,
            feature_set=request.feature_set,
            data_version=request.data_version,
            created_at=request.created_at,
            min_dates=request.min_dates,
            evaluation_partition=request.evaluation_partition,
            dry_run=request.dry_run,
        )
    except StoreError as exc:
        raise PackageError(str(exc)) from exc

    return StorePublishUnityEvalResponse(
        store_root=str(result.store_root),
        experiment_id=result.experiment_id,
        comparison_dir=str(result.comparison_dir),
        dry_run=result.dry_run,
        published_count=result.published_count,
        updated_count=result.updated_count,
        experiment_runs_total=result.experiment_runs_total,
        runs=[
            StorePublishUnityEvalRunResponse(
                run_id=item.run_id,
                source_column=item.source_column,
                run_name=item.run_name,
                seed=item.seed,
                model_type=item.model_type,
                target_col=item.target_col,
                n_dates=item.n_dates,
                first_date=item.first_date,
                last_date=item.last_date,
                nbmc_last_200_mean=item.nbmc_last_200_mean,
                nbmc_mean=item.nbmc_mean,
                ncorr_last_200_mean=item.ncorr_last_200_mean,
                neutral_churn_last_200_mean=item.neutral_churn_last_200_mean,
                action=item.action,
            )
            for item in result.runs
        ],
    )


__all__ = [
    "store_doctor",
    "store_backfill_run_execution",
    "store_delete_runs",
    "store_index_experiments",
    "store_index_run",
    "store_init",
    "store_materialize_viz_artifacts",
    "store_prune_predictions",
    "store_publish_unity_eval",
    "store_repair_run_lifecycles",
    "store_rebuild",
]
