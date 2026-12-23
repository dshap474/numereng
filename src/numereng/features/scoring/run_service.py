"""Score persisted predictions against canonical and frozen research populations.

USAGE:
    score_run(run_id="example-run", store_root=".numereng")
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from numereng.config.datasets import is_unity
from numereng.config.training.loader import (
    ConfigReceiptError,
    parse_training_config_bytes,
    read_config_receipt,
)
from numereng.config.workspace import (
    RecordedPathAmbiguousError,
    path_present,
    recorded_store_selection,
    resolve_runtime_path,
)
from numereng.features import holdout
from numereng.features.holdout import EraFilter
from numereng.features.scoring import score_events
from numereng.features.scoring.frozen_benchmark import frozen_benchmark_reads
from numereng.features.scoring.metrics import (
    DEFAULT_PAYOUT_TARGET_COL,
    filter_common_benchmark_rows,
    resolve_fnc_source_paths,
)
from numereng.features.scoring.models import (
    BenchmarkSource,
    CanonicalScoringStage,
    FrozenSource,
    PostTrainingScoringRequest,
    PredictionsRecord,
    RunScoringResult,
)
from numereng.features.scoring.service import acquired_predictions, run_scoring
from numereng.features.scoring.unity import (
    SPLIT_AMBIGUOUS,
    UNITY_BENCHMARK,
    UNITY_TARGET,
    official_split_identities,
    source_identity,
    unity_benchmark_paths,
)
from numereng.features.scoring.unity_population import filter_unity_benchmark_dates
from numereng.features.scoring.unity_sources import SourceScope, parquet_source, request_scope
from numereng.features.store import StoreError, index_run, resolve_store_root
from numereng.features.telemetry import (
    begin_local_training_session,
    emit_stage_event,
    mark_job_canceled,
    mark_job_completed,
    mark_job_failed,
    mark_job_running,
    mark_job_starting,
    start_local_resource_sampler,
    stop_local_resource_sampler,
)
from numereng.features.training._bounded_parquet import bound_parquet_sources, read_training_parquet
from numereng.features.training.client import TrainingDataClient, create_training_data_client
from numereng.features.training.cv import _era_sort_key, era_cv_splits
from numereng.features.training.errors import TrainingConfigError, TrainingError
from numereng.features.training.models import ScoreRunResult
from numereng.features.training.repo import (
    DEFAULT_DATASETS_DIR,
    baselines_dir_name,
    resolve_baselines_dir,
    resolve_data_version_root,
    resolve_metrics_path,
    resolve_run_manifest_path,
    resolve_score_provenance_path,
    resolve_variant_dataset_filename,
    save_metrics,
    save_results,
    save_run_manifest,
    save_score_provenance,
    save_scoring_artifacts,
)
from numereng.features.training.run_lock import acquire_run_lock, build_local_attempt_id, release_run_lock
from numereng.features.training.run_log import log_error, log_info, resolve_run_log_path
from numereng.features.training.run_store import compute_config_hash
from numereng.features.training.service import (
    _resolve_scoring_target_cols,
    _scoring_targets_explicit,
    attach_baseline_predictions_frame,
    build_results_benchmark_payload,
    resolve_benchmark_source,
    resolve_model_baseline_identity,
    select_model_baseline,
)
from numereng.features.training.strategies.core.config import default_embargo_for_horizon, infer_target_horizon

_SAFE_ID = re.compile(r"^[\w\-.]+$")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTITY_CHUNK = 8 * 1024 * 1024
_DEFAULT_DATASET_VARIANT = "non_downsampled"
_DEFAULT_DATASET_SCOPE = "train_plus_validation"
_EMITTED_STAGE_FILE_ORDER = (
    "run_metric_series",
    "post_fold_per_era",
    "post_fold_snapshots",
    "post_training_core_summary",
    "post_training_full_summary",
    "fnc_summary",
)


# --------------------------------------------------------------------------- #
# Scoring lifecycle
# --------------------------------------------------------------------------- #


def score_run(
    *,
    run_id: str,
    store_root: str | Path = ".numereng",
    stage: CanonicalScoringStage = "all",
    client: TrainingDataClient | None = None,
) -> ScoreRunResult:
    """Score a persisted run with exclusive ownership and live stage telemetry."""
    safe_run_id = _ensure_safe_run_id(run_id)
    root = resolve_store_root(store_root)
    run_dir = root / "runs" / safe_run_id
    if not run_dir.is_dir():
        raise TrainingError(f"training_score_run_not_found:{safe_run_id}")
    lock = acquire_run_lock(
        run_dir=run_dir, run_id=safe_run_id, attempt_id=build_local_attempt_id(safe_run_id), recover_stale=True
    )
    session = None
    sampler = None
    try:
        manifest = _load_required_json_mapping(
            resolve_run_manifest_path(run_dir),
            missing_code="training_score_run_manifest_not_found",
            invalid_code="training_score_run_manifest_invalid",
        )
        config = _as_mapping(manifest.get("config"))
        experiment_id = manifest.get("experiment_id")
        session = begin_local_training_session(
            store_root=root,
            config_path=str(config.get("path") or run_dir / "resolved.json"),
            run_id=safe_run_id,
            run_hash=str(manifest.get("run_hash") or safe_run_id),
            config_hash=str(config.get("hash") or ""),
            run_dir=run_dir,
            runtime_path=run_dir / "runtime.json",
            source="scoring.score_run",
            experiment_id=experiment_id if isinstance(experiment_id, str) else None,
            operation_type="run",
            job_type="scoring",
            request_payload={"stage": stage},
        )
        if session is not None:
            mark_job_starting(session, pid=os.getpid())
            mark_job_running(session)
            emit_stage_event(
                session,
                current_stage="score_predictions_post_run",
                completed_stages=[],
                extra_payload={"progress_label": "Scoring predictions"},
            )
            sampler = start_local_resource_sampler(session)
        result = _score_run(run_id=safe_run_id, store_root=root, stage=stage, client=client)
    except BaseException as exc:
        if session is not None:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                mark_job_canceled(session, terminal_reason="scoring_interrupted")
            else:
                mark_job_failed(session, error={"message": str(exc)}, terminal_reason="scoring_failed")
        raise
    else:
        if session is not None:
            mark_job_completed(session, canonical_run_id=safe_run_id, run_dir=str(run_dir))
        return result
    finally:
        stop_local_resource_sampler(sampler)
        release_run_lock(lock)


# --------------------------------------------------------------------------- #
# Scoring and artifact persistence
# --------------------------------------------------------------------------- #


def _score_run(
    *,
    run_id: str,
    store_root: str | Path = ".numereng",
    stage: CanonicalScoringStage = "all",
    client: TrainingDataClient | None = None,
) -> ScoreRunResult:
    """Recompute metrics/provenance for one persisted training run."""
    safe_run_id = _ensure_safe_run_id(run_id)
    root = resolve_store_root(store_root)
    run_dir = root / "runs" / safe_run_id
    run_log_path = resolve_run_log_path(run_dir)

    if not run_dir.is_dir():
        raise TrainingError(f"training_score_run_not_found:{safe_run_id}")

    run_manifest_path = resolve_run_manifest_path(run_dir)
    run_manifest = _load_required_json_mapping(
        run_manifest_path,
        missing_code="training_score_run_manifest_not_found",
        invalid_code="training_score_run_manifest_invalid",
    )
    resolved_path = run_dir / "resolved.json"
    resolved = _load_required_json_mapping(
        resolved_path,
        missing_code="training_score_run_resolved_not_found",
        invalid_code="training_score_run_resolved_invalid",
    )
    # One read of the owning experiment's policy (frozen identities and holdout) for every guard below.
    policy = experiment_policy(store_root=root, run_manifest=run_manifest)
    _assert_frozen_model_baseline_identity(store_root=root, run_manifest=run_manifest, resolved=resolved, policy=policy)
    results_path = run_dir / "results.json"
    results = _load_required_json_mapping(
        results_path,
        missing_code="training_score_run_results_not_found",
        invalid_code="training_score_run_results_invalid",
    )

    era_filter = _resolve_loop_visible_era_filter(
        store_root=root,
        run_manifest=run_manifest,
        policy=policy,
        run_teacher=lambda: _verified_run_teacher(run_manifest, resolved, data_root=store_datasets_root(root)),
    )
    request, predictions_path = _build_scoring_request(
        run_dir=run_dir,
        safe_run_id=safe_run_id,
        run_manifest=run_manifest,
        resolved=resolved,
        stage=stage,
        era_filter=era_filter,
        data_root=store_datasets_root(root),
    )
    request = _assert_frozen_benchmark_identity(
        store_root=root, run_manifest=run_manifest, request=request, policy=policy, resolved=resolved
    )

    # The run's scoring evidence is validated before anything is scored or written (score_events.prepare_event): a
    # malformed copy or log, or copies that disagree beyond an interrupted write the log explains, refuses here.
    try:
        events = score_events.prepare_event(run_dir)
    except score_events.ScoreEventError as exc:
        raise TrainingError(f"training_score_{exc}:{safe_run_id}") from exc

    log_info(
        run_log_path,
        event="run_scoring_started",
        message=f"stage={stage}",
    )

    try:
        scoring_result = run_scoring(
            request=request,
            client=client or create_training_data_client(),
        )
        if stage in {"post_training_core", "run_metric_series"}:
            feature_files = [
                run_dir / "artifacts/scoring/fnc_summary.parquet",
                run_dir / "artifacts/scoring/post_training_full_summary.parquet",
                run_dir / "artifacts/scoring/post_training_features_summary.parquet",
            ]
            if any(path.is_file() for path in feature_files) and not _retain_fnc(run_dir, scoring_result):
                # A changed evaluation population must not inherit stale FNC.
                try:
                    scoring_result = run_scoring(
                        request=replace(request, stage="post_training_full"),
                        client=client or create_training_data_client(),
                    )
                except Exception as fnc_exc:
                    # FNC is independent of core scoring; record it instead of discarding core metrics.
                    log_error(run_log_path, event="run_scoring_fnc_refresh_failed", message=str(fnc_exc))
                    fnc_failure = {"status": "failed", "reason": f"fnc_refresh_failed:{fnc_exc}"}
                    scoring_result.score_provenance["fnc"] = fnc_failure
                    scoring_result.artifacts.manifest["fnc"] = fnc_failure
                    scoring_result.artifacts.manifest["fnc_available"] = False
    except Exception as exc:
        log_error(run_log_path, event="run_scoring_failed", message=str(exc))
        raise

    metrics_payload = _metrics_payload_from_summaries(
        scoring_result.summaries,
    )
    metrics_path = resolve_metrics_path(run_dir)
    score_provenance_path = resolve_score_provenance_path(run_dir)
    existing_metrics = events.base or {}  # the validated current event (prepare_event), never one unchecked copy
    # The image this scoring consumed (its own provenance), recorded with the event before any copy is rewritten.
    scored_image = score_events.prediction_pin(
        _as_mapping(_as_mapping(scoring_result.score_provenance.get("sources")).get("predictions"))
    )
    carried: set[str] = set()  # top-level keys kept from the earlier event: attributed to their own producer
    if stage == "fnc":
        kept = {
            key: value
            for key, value in existing_metrics.items()
            if key not in {"status", "reason", "error"} and not (key == "fnc" or key.startswith("fnc_"))
        }
        carried = set(kept) - set(metrics_payload)
        metrics_payload = {**kept, **metrics_payload}
        if score_provenance_path.is_file():
            previous = json.loads(score_provenance_path.read_text())
            previous["fnc"] = scoring_result.score_provenance["fnc"]
            scoring_result.score_provenance.clear()
            scoring_result.score_provenance.update(previous)
    elif (
        _as_mapping(scoring_result.score_provenance.get("fnc")).get("status") == "succeeded"
        and "fnc" not in metrics_payload
    ):
        retained = {key: value for key, value in existing_metrics.items() if key == "fnc" or key.startswith("fnc_")}
        carried = set(retained)
        metrics_payload.update(retained)
    engine = _as_mapping(run_manifest.get("training")).get("engine")
    if isinstance(engine, dict):
        engine = engine.get("profile")
    evaluation_kind = "in_sample" if engine in ("full_history_refit", "full_history") else "out_of_sample"
    scoring_result.score_provenance["evaluation_kind"] = evaluation_kind
    fnc_provenance = _as_mapping(scoring_result.score_provenance.get("fnc"))
    if fnc_provenance:
        fnc_provenance["evaluation_kind"] = evaluation_kind
        scoring_result.score_provenance["fnc"] = fnc_provenance
        scoring_result.artifacts.manifest["fnc"] = fnc_provenance
    score_provenance_relative = score_provenance_path.relative_to(run_dir)
    predictions_relative = _receipt_relative(run_dir, request.predictions_alias, predictions_path)
    scoring_dir = run_dir / "artifacts" / "scoring"

    # The producer record (the event, the image it scored, carried keys' own images, the write intent) is appended
    # before any artifact or copy is rewritten, so an interrupted rewrite is reconciled against it (score_events).
    try:
        score_events.record_event(events, metrics=metrics_payload, predictions=scored_image, carried=carried)
    except (OSError, score_events.ScoreEventError) as exc:
        raise TrainingError(f"training_score_run_metrics:{safe_run_id}") from exc
    persisted_scoring = save_scoring_artifacts(
        scoring_result.artifacts,
        scoring_dir=scoring_dir,
        output_dir=run_dir,
        selected_stage=scoring_result.requested_stage,
    )
    manifest_payload = _refresh_persisted_artifacts_provenance(
        score_provenance=scoring_result.score_provenance,
        persisted_scoring=persisted_scoring,
    )
    save_score_provenance(scoring_result.score_provenance, score_provenance_path)
    save_metrics(metrics_payload, metrics_path)

    results_output = _as_mapping(results.get("output"))
    results_output["output_dir"] = str(run_dir)
    results_output["predictions_file"] = str(predictions_relative)
    results_output["score_provenance_file"] = str(score_provenance_relative)
    results["output"] = results_output
    results["benchmark"] = build_results_benchmark_payload(request.benchmark_source)
    results["metrics"] = metrics_payload
    results_training = _as_mapping(results.get("training"))
    results_training["scoring"] = _updated_scoring_payload(
        existing_payload=_as_mapping(results_training.get("scoring")),
        requested_stage=scoring_result.requested_stage,
        refreshed_stages=scoring_result.refreshed_stages,
        manifest_payload=manifest_payload,
        stage_metadata=_as_mapping(scoring_result.score_provenance.get("stages")),
    )
    results["training"] = results_training
    save_results(results, results_path)

    artifacts = _as_mapping(run_manifest.get("artifacts"))
    artifacts["predictions"] = str(predictions_relative)
    artifacts["results"] = "results.json"
    artifacts["metrics"] = "metrics.json"
    artifacts["score_provenance"] = str(score_provenance_relative)
    artifacts["scoring_manifest"] = str(persisted_scoring.manifest_relative)
    run_manifest["artifacts"] = artifacts
    run_manifest["metrics_summary"] = metrics_payload
    manifest_training = _as_mapping(run_manifest.get("training"))
    manifest_training["scoring"] = _updated_scoring_payload(
        existing_payload=_as_mapping(manifest_training.get("scoring")),
        requested_stage=scoring_result.requested_stage,
        refreshed_stages=scoring_result.refreshed_stages,
        manifest_payload=manifest_payload,
        stage_metadata=_as_mapping(scoring_result.score_provenance.get("stages")),
    )
    run_manifest["training"] = manifest_training
    save_run_manifest(run_manifest, run_manifest_path)

    try:
        index_run(store_root=root, run_id=safe_run_id)
    except StoreError as exc:
        raise TrainingError(f"training_score_store_index_failed:{safe_run_id}") from exc

    log_info(
        run_log_path,
        event="run_scoring_succeeded",
        message=(
            f"requested_stage={scoring_result.requested_stage} "
            f"refreshed_stages={','.join(scoring_result.refreshed_stages)}"
        ),
    )

    return ScoreRunResult(
        run_id=safe_run_id,
        predictions_path=predictions_path,
        results_path=results_path,
        metrics_path=metrics_path,
        score_provenance_path=score_provenance_path,
        requested_stage=scoring_result.requested_stage,
        refreshed_stages=scoring_result.refreshed_stages,
    )


# --------------------------------------------------------------------------- #
# Preserve compatible FNC during a lighter rescore
# --------------------------------------------------------------------------- #


def _retain_fnc(run_dir: Path, result: RunScoringResult) -> bool:
    """Keep FNC only when predictions, targets and the scored population match."""
    provenance_path = resolve_score_provenance_path(run_dir)
    series_path = run_dir / "artifacts/scoring/run_metric_series.parquet"
    if not provenance_path.is_file() or not series_path.is_file():
        return False
    previous = json.loads(provenance_path.read_text())
    fnc = _as_mapping(previous.get("fnc"))
    current = result.score_provenance
    old_prediction = _as_mapping(_as_mapping(fnc.get("sources")).get("predictions"))
    new_prediction = _as_mapping(_as_mapping(current.get("sources")).get("predictions"))
    columns = _as_mapping(current.get("columns"))
    if (
        not old_prediction.get("sha256")
        or old_prediction.get("sha256") != new_prediction.get("sha256")
        or fnc.get("data_version") != current.get("data_version")
        or fnc.get("dataset_variant") != current.get("dataset_variant")
        or fnc.get("target_col") != columns.get("target_col")
        or fnc.get("targets") != columns.get("fnc_target_cols")
        or fnc.get("era_filter") != current.get("era_filter")
        or fnc.get("numerai_tools_version") != version("numerai-tools")
        or fnc.get("eligibility_policy") != "rows_gt_features_plus_intercept_nonconstant_v1"
    ):
        return False
    feature_sources = _as_mapping(fnc.get("sources")).get("fnc_feature_sources")
    if not isinstance(feature_sources, list) or not feature_sources:
        return False
    for source in feature_sources:
        if not isinstance(source, dict) or not isinstance(source.get("path"), str):
            return False
        path = Path(source["path"])
        if not path.is_file() or (path.stat().st_size, path.stat().st_mtime_ns) != (
            source.get("size_bytes"),
            source.get("mtime_ns"),
        ):
            return False
    previous_series = pd.read_parquet(series_path)
    previous_series = previous_series.loc[previous_series["metric_key"].astype(str).str.startswith("fnc")]
    if previous_series.empty:
        return False
    result.artifacts.stage_frames["run_metric_series"] = pd.concat(
        [result.artifacts.stage_frames["run_metric_series"], previous_series], ignore_index=True
    )
    result.score_provenance["fnc"] = fnc
    result.artifacts.manifest["fnc"] = fnc
    result.artifacts.manifest["metric_keys"] = sorted(
        set(result.artifacts.manifest.get("metric_keys", [])) | set(previous_series["metric_key"])
    )
    stages = _as_mapping(result.artifacts.manifest.get("stages"))
    stages["fnc_available"] = fnc.get("status") == "succeeded"
    omissions = _as_mapping(stages.get("omissions"))
    omissions.pop("fnc", None)
    stages["omissions"] = omissions
    result.artifacts.manifest["stages"] = stages
    result.artifacts.manifest["fnc_available"] = fnc.get("status") == "succeeded"
    return True


def score_run_eras(
    *,
    run_id: str,
    era_filter: EraFilter,
    store_root: str | Path = ".numereng",
    stage: CanonicalScoringStage = "all",
    client: TrainingDataClient | None = None,
    admitted: tuple[str, holdout.ExperimentPolicy] | None = None,
    inputs: dict[str, object] | None = None,
    sources: dict[str, object] | None = None,
) -> dict[str, object]:
    """Score one persisted run over an explicit era filter WITHOUT persisting artifacts.

    Used for the one-time closeout holdout opening: it reuses the canonical scoring
    machinery restricted to the holdout eras and returns the metrics payload, leaving
    the run's own metrics.json / provenance untouched. Under a frozen evaluation the
    caller's filter is an assertion the frozen population must satisfy, not a hint:
    see _frozen_closeout_filter. A requested (unfrozen) holdout is refused, as in
    loop-visible scoring. Every check before the scoring itself is _prepared_eras_request, the verification
    verify_run_eras_inputs repeats without scoring.

    `admitted` is the caller's (experiment id, policy) already admitted (closeout: holdout.policy_from_metadata of the
    record it verified): the run must belong to that experiment and the policy scored is exactly it, never a second
    read. The owning manifest's strict read (duplicate keys, live/archived conflicts) must still yield that very
    policy (holdout.policy_identity), else `training_score_experiment_policy_changed`; before repair-29 an evaluation
    edited after closeout verified it was scored as read.

    `inputs` is the caller's pin of the run's predictions (closeout: the image the run's row was selected on, which it
    receipts, repair-33; run_predictions_identity pins the current file): exactly `sha256` (64 lowercase hex) and
    `size_bytes` (a non-negative integer), else `training_score_input_pin_invalid:<run>` before any scoring, and the
    image the scorer actually decoded (its provenance `sources.predictions`, Unity `bytes` or Classic `size_bytes` read
    by score_events.prediction_pin) must have exactly that digest and size, else `training_score_input_changed:<run>`,
    so a receipt never names bytes other than the ones scored (before repair-31 the size was never read: -1 or a
    missing size passed).

    `sources`, when given, receives the identity of every source the scoring consumed (_consumed_sources), so a
    holdout receipt names its scientific inputs, not only the predictions (repair-33).
    """
    pin = None if inputs is None else _input_pin(inputs, run_id)
    request = _prepared_eras_request(
        run_id=run_id, era_filter=era_filter, store_root=store_root, stage=stage, admitted=admitted
    )
    resolved_client = client or create_training_data_client()
    scoring_result = run_scoring(request=request, client=resolved_client)
    if pin is not None:
        scored = _as_mapping(_as_mapping(scoring_result.score_provenance.get("sources")).get("predictions"))
        if _identity_of(scored) != pin:
            raise TrainingError(f"training_score_input_changed:{request.run_id}")
    if sources is not None:
        sources.update(_consumed_sources(request, scoring_result.score_provenance, resolved_client))
    return _metrics_payload_from_summaries(scoring_result.summaries)


def _consumed_sources(
    request: PostTrainingScoringRequest, provenance: dict[str, object], client: TrainingDataClient
) -> dict[str, object]:
    """Each source one scoring call consumed, by role, as {path, sha256, size_bytes} (the identity
    score_events.prediction_pin normalizes, with the path it was read from): the scorer's own provenance (Classic:
    `predictions`, `benchmark`, `meta_model`; Unity: the `predictions` and every pinned source, `files`, in the
    scorer's order) and, for Classic, whose provenance names no label file, `labels`: the label sources by the scorer's
    own resolution (resolve_fnc_source_paths), each hashed whole. A role without an identity is null. Under a frozen
    binding these are the bytes the binding verified; an unfrozen call reads by path, so a raw writer racing the call
    is outside this record (cooperating writers hold the run lock)."""
    named = _as_mapping(provenance.get("sources"))
    consumed: dict[str, object] = {"predictions": _source_entry(named.get("predictions"))}
    if is_unity(request.data_version):
        files = named.get("files")
        consumed["files"] = [_source_entry(entry) for entry in files] if isinstance(files, list) else None
        return consumed
    for role in ("benchmark", "meta_model"):
        consumed[role] = _source_entry(named.get(role))
    paths, _ = resolve_fnc_source_paths(
        client=client,
        data_version=request.data_version,
        dataset_variant=request.dataset_variant,
        feature_source_paths=request.feature_source_paths,
        dataset_scope=request.dataset_scope,
        data_root=request.data_root,
    )
    consumed["labels"] = [{"path": str(path), **_source_pin(Path(path))} for path in paths]
    return consumed


def _source_entry(source: object) -> dict[str, object] | None:
    """A provenance source as {path, sha256, size_bytes}, None when it names no identity or no path."""
    pin = score_events.prediction_pin(source)
    path = source.get("path") if isinstance(source, dict) else None
    return {"path": path, **pin} if pin is not None and isinstance(path, str) else None


def verify_consumed_sources(sources: object) -> None:
    """Every source a receipt names (_consumed_sources) still holds exactly its identity at its path, else
    `training_score_source_changed:<path>` (a malformed record: `training_score_source_changed:record`). Closeout runs
    it inside its seal decision, so an opening is sealed only while the inputs its scoring consumed are unchanged,
    whether or not the evaluation was frozen (before repair-33 an unfrozen label inversion after scoring sealed
    +1.1892648284502445 where the scorer returned its negative). Raw writes after that decision are outside it."""
    entries: list[object] = []
    for value in sources.values() if isinstance(sources, dict) else [None]:
        if isinstance(value, dict):
            entries.extend(value.values())
        else:
            raise TrainingError("training_score_source_changed:record")
    for entry in entries:
        for item in entry if isinstance(entry, list) else [entry]:
            if item is None:
                continue
            path = item.get("path") if isinstance(item, dict) else None
            if not isinstance(path, str):
                raise TrainingError("training_score_source_changed:record")
            try:
                held = _source_pin(Path(path))
            except TrainingError as exc:
                raise TrainingError(f"training_score_source_changed:{path}") from exc
            if held != {"sha256": item.get("sha256"), "size_bytes": item.get("size_bytes")}:
                raise TrainingError(f"training_score_source_changed:{path}")


def _source_pin(path: Path) -> dict[str, object]:
    """{sha256, size_bytes} of exactly the bytes read from `path` (`training_score_source_missing:<path>`)."""
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(_IDENTITY_CHUNK):
                digest.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise TrainingError(f"training_score_source_missing:{path}") from exc
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def verify_run_eras_inputs(
    *,
    run_id: str,
    era_filter: EraFilter,
    store_root: str | Path = ".numereng",
    stage: CanonicalScoringStage = "all",
    admitted: tuple[str, holdout.ExperimentPolicy],
    inputs: dict[str, object],
    hold: ExitStack | None = None,
) -> None:
    """Everything score_run_eras verifies before it scores, without scoring: the typed pin (`input_pin_invalid`), the
    run's owner and the admitted policy's identity, the frozen closeout filter with its dataset, unity source and
    teacher identities, the model baseline identity, the scoring request with its predictions role selection, and the
    frozen benchmark identity (_prepared_eras_request, each with score_run_eras' own error), then scoring's own
    acquisition of the request (service.acquired_predictions: the adapter and its neutralization record guard, the
    frozen binding, the predictions spelling and the receipt alias, with the scorer's own refusals) whose acquired
    image must have exactly the pinned digest and size (`input_changed`).

    `hold` keeps that acquisition open: it is entered into the caller's stack and verified again when the caller
    closes the stack, and the whole non-scoring verification (_prepared_eras_request: owner, policy, dataset, unity
    source, teacher, model baseline and benchmark identities) is repeated after it there (closeout closes the stack
    inside its seal decision, so the snapshot a first or recovered opening is sealed on is the verified one: the
    acquisition held, every other identity re-verified under the manifest lock; a raw write after that decision is
    outside any check). Without it the acquisition is verified and released before returning. Before repair-33 the
    frozen derivative was never acquired here and a teacher change after verification still sealed.

    Closeout runs it for each receipted run before it recovers an opening: under a frozen evaluation the receipt's
    admission names every other consumed identity, so the recovered values are released only while every input the
    original scoring consumed is still the one it verified (before repair-31 only the predictions were compared;
    before repair-32 the predictions were hashed at their resolved selection, so a receipt alias the scorer refuses
    (`missing/../p.parquet`) or a Classic neutralization record the scorer refuses still recovered)."""
    pin = _input_pin(inputs, run_id)
    request = _prepared_eras_request(
        run_id=run_id, era_filter=era_filter, store_root=store_root, stage=stage, admitted=admitted
    )
    if hold is not None:  # at the seal decision, after the acquisition's own exit: every identity verified again
        hold.callback(
            _prepared_eras_request,
            run_id=run_id,
            era_filter=era_filter,
            store_root=store_root,
            stage=stage,
            admitted=admitted,
        )
    with ExitStack() as local:
        if _isolated(local if hold is None else hold, acquired_predictions(request)) != pin:
            raise TrainingError(f"training_score_input_changed:{request.run_id}")


def _isolated[T](stack: ExitStack, manager: AbstractContextManager[T]) -> T:
    """Enter `manager` into `stack` inside its own copy of the current context: the acquisition's reader bindings
    (the scored image, a frozen binding, a Unity request) never reach the holder's later calls, and its exit (run by
    the stack, in that same context) verifies and releases exactly what it acquired."""
    context = contextvars.copy_context()
    value = context.run(manager.__enter__)
    stack.push(lambda *exc: context.run(manager.__exit__, *exc))
    return value


def _prepared_eras_request(
    *,
    run_id: str,
    era_filter: EraFilter,
    store_root: str | Path,
    stage: CanonicalScoringStage,
    admitted: tuple[str, holdout.ExperimentPolicy] | None,
) -> PostTrainingScoringRequest:
    """score_run_eras' whole verification before scoring, shared with verify_run_eras_inputs: the run and its
    manifest, its owner and the admitted policy (`run_experiment_mismatch`, `experiment_policy_changed`), an
    unfrozen holdout refused, the frozen closeout filter (dataset, unity sources and teacher identities), the frozen
    model baseline identity, the request (predictions role selection, data contract) and the frozen benchmark
    identity. Returns the request scoring consumes."""
    safe_run_id = _ensure_safe_run_id(run_id)
    root = resolve_store_root(store_root)
    run_dir = root / "runs" / safe_run_id
    if not run_dir.is_dir():
        raise TrainingError(f"training_score_run_not_found:{safe_run_id}")

    run_manifest = _load_required_json_mapping(
        resolve_run_manifest_path(run_dir),
        missing_code="training_score_run_manifest_not_found",
        invalid_code="training_score_run_manifest_invalid",
    )
    policy = experiment_policy(store_root=root, run_manifest=run_manifest)
    if admitted is not None:
        experiment_id, admitted_policy = admitted
        if run_manifest.get("experiment_id") != experiment_id:
            raise TrainingError(f"training_score_run_experiment_mismatch:{safe_run_id}")
        if holdout.policy_identity(policy) != holdout.policy_identity(admitted_policy):
            raise TrainingError("training_score_experiment_policy_changed")
        policy = admitted_policy
    if policy.spec is not None and not policy.spec.is_frozen:
        raise TrainingError("training_score_holdout_not_frozen")
    if policy.evaluation is not None:

        def run_teacher() -> Path | None:  # read only if an unmarked teacher directory needs the run's evidence
            config = _load_required_json_mapping(
                run_dir / "resolved.json",
                missing_code="training_score_run_resolved_not_found",
                invalid_code="training_score_run_resolved_invalid",
            )
            return _verified_run_teacher(run_manifest, config, data_root=store_datasets_root(root))

        era_filter = _frozen_closeout_filter(
            policy.evaluation, era_filter, data_root=store_datasets_root(root), run_teacher=run_teacher
        )
    resolved = _load_required_json_mapping(
        run_dir / "resolved.json",
        missing_code="training_score_run_resolved_not_found",
        invalid_code="training_score_run_resolved_invalid",
    )
    _assert_frozen_model_baseline_identity(store_root=root, run_manifest=run_manifest, resolved=resolved, policy=policy)
    request, _ = _build_scoring_request(
        run_dir=run_dir,
        safe_run_id=safe_run_id,
        run_manifest=run_manifest,
        resolved=resolved,
        stage=stage,
        era_filter=era_filter,
        data_root=store_datasets_root(root),
    )
    return _assert_frozen_benchmark_identity(
        store_root=root, run_manifest=run_manifest, request=request, policy=policy, resolved=resolved
    )


def _input_pin(inputs: object, run_id: str) -> tuple[str, int]:
    """A caller's predictions pin, exactly {sha256: 64 lowercase hex, size_bytes: non-negative int (not bool)}, as
    (digest, size); anything else is `training_score_input_pin_invalid:<run>`."""
    digest = inputs.get("sha256") if isinstance(inputs, dict) else None
    size = inputs.get("size_bytes") if isinstance(inputs, dict) else None
    if (
        not isinstance(inputs, dict)
        or set(inputs) != {"sha256", "size_bytes"}
        or not isinstance(digest, str)
        or _SHA256.fullmatch(digest) is None
        or type(size) is not int
        or size < 0
    ):
        raise TrainingError(f"training_score_input_pin_invalid:{run_id}")
    return digest, size


def _identity_of(source: dict[str, object]) -> tuple[object, object]:
    """(sha256, size) of a scored source's provenance (score_events.prediction_pin: Classic's `size_bytes` or the
    Unity adapter's `bytes`, both present agreeing, a non-negative int, never a Boolean or float), compared exactly
    with a pin; (None, None) when the provenance is no identity. Before repair-33 only `size_bytes` was read, so a
    genuine Unity image (29,760 bytes, its digest equal to the pin) was `input_changed`."""
    pin = score_events.prediction_pin(source)
    return (None, None) if pin is None else (pin["sha256"], pin["size_bytes"])


def _file_identity(path: Path, *, run_dir: Path) -> tuple[str, int]:
    """(sha256, size) of one byte stream read from `path`: the size is the count of exactly the bytes hashed, never a
    separate stat of the file (before repair-32 an in-place append between the hash and an fstat paired the digest of
    12,826 bytes with a size of 12,827, an identity of neither image)."""
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(_IDENTITY_CHUNK):
                digest.update(chunk)
                size += len(chunk)
    except OSError as exc:
        raise TrainingError(f"training_score_predictions_path_missing:{run_dir}") from exc
    return digest.hexdigest(), size


def run_predictions_identity(*, run_id: str, store_root: str | Path = ".numereng") -> dict[str, object]:
    """The identity (`sha256`, `size_bytes`) of the predictions image saved scoring selects for one persisted run
    (_resolve_predictions_path, the selection score_run_eras scores; a run without resolved.json selects by its
    manifest alone), streamed from one open descriptor. Closeout receipts it before scoring (score_run_eras `inputs`
    then binds it to the bytes decoded)."""
    safe_run_id = _ensure_safe_run_id(run_id)
    run_dir = resolve_store_root(store_root) / "runs" / safe_run_id
    if not run_dir.is_dir():
        raise TrainingError(f"training_score_run_not_found:{safe_run_id}")
    run_manifest = _load_required_json_mapping(
        resolve_run_manifest_path(run_dir),
        missing_code="training_score_run_manifest_not_found",
        invalid_code="training_score_run_manifest_invalid",
    )
    resolved_path = run_dir / "resolved.json"
    resolved = (
        _load_required_json_mapping(
            resolved_path,
            missing_code="training_score_run_resolved_not_found",
            invalid_code="training_score_run_resolved_invalid",
        )
        if resolved_path.exists()
        else {}
    )
    _, selection, _ = _resolve_predictions_path(run_dir, run_manifest, resolved)
    digest, size = _file_identity(selection, run_dir=run_dir)
    return {"sha256": digest, "size_bytes": size}


def store_datasets_root(store_root: Path) -> Path:
    """Datasets and default benchmark sources of the run store, independent of the process CWD.

    Store roots arrive resolved and resolve_runtime_path is idempotent inside a workspace's configured store, so the
    concrete `<store>/datasets` is the spelling every downstream consumer resolves back to this store (default, `db`,
    nested `.numereng/active`, or a shared store behind a symlink). A store the workspace profile would rebase onto
    another store (a stray `.numereng` beside a configured `db`) is refused rather than silently redirected.
    """
    target = (Path(store_root) / "datasets").resolve()
    if resolve_runtime_path(target) != target:
        raise TrainingError(f"training_store_datasets_root_unresolvable:{target}")
    return target


def _build_scoring_request(
    *,
    run_dir: Path,
    safe_run_id: str,
    run_manifest: dict[str, object],
    resolved: dict[str, object],
    stage: CanonicalScoringStage,
    era_filter: EraFilter | None,
    data_root: Path,
) -> tuple[PostTrainingScoringRequest, Path]:
    spelling, predictions_path, record = _resolve_predictions_path(run_dir, run_manifest, resolved)
    if not predictions_path.is_file():
        raise TrainingError(f"training_score_predictions_not_found:{predictions_path}")

    data_config = _as_mapping(resolved.get("data"))
    target_col = _coerce_required_str(
        value=data_config.get("target_col") or _as_mapping(run_manifest.get("data")).get("target_col"),
        error_code="training_score_target_col_missing",
    )
    data_version = _coerce_required_str(
        value=data_config.get("data_version") or _as_mapping(run_manifest.get("data")).get("version"),
        error_code="training_score_data_version_missing",
    )
    feature_set = _coerce_required_str(
        value=data_config.get("feature_set") or _as_mapping(run_manifest.get("data")).get("feature_set"),
        error_code="training_score_feature_set_missing",
    )

    request = PostTrainingScoringRequest(
        run_id=safe_run_id,
        config_hash=str(_as_mapping(run_manifest.get("config")).get("hash", "")),
        seed=None,
        predictions_path=predictions_path,
        pred_cols=("prediction",),
        target_col=target_col,
        scoring_target_cols=_resolve_scoring_target_cols(data_config=data_config, target_col=target_col),
        scoring_targets_explicit=_scoring_targets_explicit(data_config=data_config),
        data_version=data_version,
        dataset_variant=str(data_config.get("dataset_variant", _DEFAULT_DATASET_VARIANT)),
        feature_set=feature_set,
        feature_source_paths=None,
        dataset_scope=str(data_config.get("dataset_scope", _DEFAULT_DATASET_SCOPE)),
        benchmark_source=resolve_benchmark_source(data_config=data_config, data_root=data_root),
        meta_model_col=str(data_config.get("meta_model_col", "numerai_meta_model")),
        meta_model_data_path=_optional_path(data_config.get("meta_model_data_path")),
        era_col=str(data_config.get("era_col", "era")),
        id_col=str(data_config.get("id_col", "id")),
        data_root=data_root,
        stage=stage,
        era_filter=era_filter,
        predictions_alias=spelling if spelling != predictions_path else None,
        predictions_record=record,
    )
    return request, predictions_path


def experiment_policy(*, store_root: Path, run_manifest: dict[str, object]) -> holdout.ExperimentPolicy:
    """Read the owning experiment's frozen policy once from the run's own store (none without an experiment id).

    An existing but unreadable or malformed manifest fails closed as a TrainingError before any scientific write."""
    experiment_id = run_manifest.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        return holdout.ExperimentPolicy()
    try:
        return holdout.read_experiment_policy(store_root=store_root, experiment_id=experiment_id)
    except holdout.HoldoutOverlapError as exc:
        raise TrainingError("training_score_evaluation_holdout_overlap") from exc
    except holdout.HoldoutError as exc:
        raise TrainingError(f"training_score_experiment_policy_invalid:{exc}") from exc


def _resolve_loop_visible_era_filter(
    *,
    store_root: Path,
    run_manifest: dict[str, object],
    policy: holdout.ExperimentPolicy | None = None,
    run_teacher: Callable[[], Path | None] | None = None,
) -> EraFilter | None:
    """Return the holdout exclusion filter for a run's experiment, or None when unset.

    Loop-visible scoring (both `run score` and `experiment score-round`) must never
    see the frozen holdout, so the exclusion is resolved from the experiment manifest
    rather than being passed by the caller. It is not LLM-mutable. A requested
    holdout must be frozen by training or score-round before direct scoring. `run_teacher` (a saved replay only) is
    the run's verified teacher evidence (_verified_run_teacher) an unmarked teacher directory may need.
    """
    policy = policy or experiment_policy(store_root=store_root, run_manifest=run_manifest)
    spec, evaluation = policy.spec, policy.evaluation
    if spec is not None and not spec.is_frozen:
        raise TrainingError("training_score_holdout_not_frozen")
    if evaluation is not None:
        if spec is not None and spec.is_frozen:
            search_eras = evaluation.get("search_eras")
            excluded = set(spec.holdout_eras or ()) | set(spec.gap_eras or ())
            if not isinstance(search_eras, list) or set(search_eras) & excluded:
                raise TrainingError("training_score_evaluation_holdout_overlap")
        return _common_evaluation_filter(evaluation, data_root=store_datasets_root(store_root), run_teacher=run_teacher)
    return holdout.exclusion_filter(spec) if spec is not None else None


def _frozen_closeout_filter(
    evaluation: dict[str, object],
    requested: EraFilter,
    *,
    data_root: Path,
    run_teacher: Callable[[], Path | None] | None = None,
) -> EraFilter:
    """The frozen population restricted to the caller's eras, with every assertion the caller made kept.

    Only a restriction is meaningful here; an explicit empty era set is refused rather than read as "no override"
    (which would score the broader search region). Supplied row keys and a supplied population fingerprint are
    independent assertions: each must equal the one rebuilt from the frozen labels, or scoring is refused."""
    if requested.mode != "restrict":
        raise TrainingError(f"training_score_era_filter_mode_invalid:{requested.mode}")
    rebuilt = _common_evaluation_filter(
        evaluation, eras_override=frozenset(requested.eras), data_root=data_root, run_teacher=run_teacher
    )
    if requested.row_keys is not None and frozenset(requested.row_keys) != rebuilt.row_keys:
        raise TrainingError("training_score_era_filter_row_keys_mismatch")
    if requested.population_fingerprint is not None and (
        requested.population_fingerprint != rebuilt.population_fingerprint
    ):
        raise TrainingError("training_score_era_filter_population_fingerprint_mismatch")
    return rebuilt


def _common_evaluation_filter(
    evaluation: dict[str, object],
    *,
    eras_override: frozenset[str] | None = None,
    data_root: Path | None = None,
    run_teacher: Callable[[], Path | None] | None = None,
) -> EraFilter:
    """Rebuild and verify the frozen common row population from bounded label columns.

    No override scores the frozen search region. An override (None is absence; an empty set is an explicit, refused
    request) must name frozen population eras only."""
    data_root = DEFAULT_DATASETS_DIR if data_root is None else data_root

    data_version = str(evaluation.get("data_version") or "")
    dataset_variant = str(evaluation.get("dataset_variant") or "non_downsampled")
    filenames = evaluation.get("dataset_files")
    targets = evaluation.get("admitted_targets")
    search_eras = evaluation.get("search_eras")
    era_col = str(evaluation.get("era_col") or "era")
    id_col = str(evaluation.get("id_col") or "id")
    if (
        not isinstance(filenames, list)
        or not isinstance(targets, list)
        or any(not isinstance(target, str) for target in targets)
        or len(set(targets)) != len(targets)
        or not isinstance(search_eras, list)
        or not search_eras
    ):
        raise TrainingError("training_score_evaluation_identity_invalid")
    # The admitted names and their horizon map are validated before any label column is selected by them: before
    # repair-30 an integer target was stringified into the column list first and escaped as a raw KeyError.
    _frozen_split_rules(evaluation)
    if eras_override is not None:
        population_eras = evaluation.get("population_eras")
        if not eras_override:
            raise TrainingError("training_score_era_filter_empty")
        if not isinstance(population_eras, list) or not eras_override <= {str(era) for era in population_eras}:
            raise TrainingError("training_score_era_filter_outside_population")
    version_root = resolve_data_version_root(
        data_root=data_root, data_version=data_version, dataset_variant=dataset_variant
    )
    unity = is_unity(data_version)
    if unity:
        sources = evaluation.get("scoring_source_fingerprints")
        if not isinstance(sources, dict) or not sources:
            raise TrainingError("training_score_unity_source_identity_missing")
        for source_path, digest in sources.items():  # pre-check; the scorer compares the bytes it consumes
            path = Path(str(source_path))
            if not path.is_file() or _file_sha256(path) != digest:
                raise TrainingError(f"training_score_unity_source_identity_mismatch:{path.name}")
    frozen = frozen_source_identities(evaluation, data_root=data_root, benchmark=None)
    # Every label and benchmark byte this replay decodes is read through a descriptor pinned here and compared with
    # the frozen digest, never through a path-keyed cache or a second open of a path hashed earlier.
    with request_scope() as scope:
        frames: list[pd.DataFrame] = []
        for filename in filenames:
            # The recorded name exactly as written, joined raw (never normalized by Path: `train.parquet/.` is no
            # name of the regular file `train.parquet`): the label selected, the file opened and its membership in
            # the digest map (keyed by the same raw join, frozen_source_identities) are all this one spelling.
            spelling = os.path.join(version_root, str(filename))
            if not _pinned_frozen(scope, spelling, frozen):
                raise TrainingError(f"training_score_evaluation_dataset_identity_mismatch:{filename}")
            # The producer's own read (pinned_label_frame): the same logical columns from the same pinned image.
            columns = [era_col, id_col, *([UNITY_TARGET] if unity else [str(target) for target in targets])]
            frames.append(pinned_label_frame([Path(spelling)], columns, era_col=era_col, id_col=id_col))
        common = _frozen_population(
            pd.concat(frames, ignore_index=True),
            evaluation,
            scope=scope,
            frozen=frozen,
            unity=unity,
            version_root=version_root,
            targets=targets,
            era_col=era_col,
            id_col=id_col,
            data_root=data_root,
            run_teacher=run_teacher,
        )
        scope.require_unchanged()
    eras = frozenset(str(era) for era in search_eras) if eras_override is None else eras_override
    common = common[common[era_col].astype(str).isin(eras)]
    row_keys = frozenset(holdout.prediction_row_keys(common, era_col=era_col, id_col=id_col))
    scored_population_fingerprint = holdout.population_fingerprint(row_keys)
    return EraFilter(
        mode="restrict",
        eras=eras,
        row_keys=row_keys,
        id_col=id_col,
        population_fingerprint=scored_population_fingerprint,
    )


def pinned_label_frame(paths: list[Path], columns: list[str], *, era_col: str, id_col: str) -> pd.DataFrame:
    """The era, id and label `columns` of each image, concatenated in order with a fresh index: the one population
    read of the producer's freeze and of every saved replay. Each image is decoded from the bytes the request pinned
    for its spelling (parquet_source) through the bounded label reader, which binds a column to the one field the full
    pandas decode names it from and decodes it as training and scoring do (read_training_parquet). Each image is made
    logical before the images are concatenated (id_col: a stored id index is copied as the id column, any requested
    label or era stored as an index level becomes a column), so images storing the id differently still yield every
    row's id (before repair-27 the concatenation came first and a train image's id index left its rows without one).
    Before repair-26 both read physical fields with the metadata ignored, so labels whose physical names were
    exchanged froze, and replayed, the spare column's missing rows as the payout's population."""
    openers = {str(Path(path).expanduser().resolve()): partial(parquet_source, Path(path)) for path in paths}
    with bound_parquet_sources(openers):
        frame = read_training_parquet(
            [(Path(path), False) for path in paths], columns=columns, era_col=era_col, id_col=id_col
        )
    ids = frame[id_col] if id_col in frame.columns else frame.index.get_level_values(id_col)
    return pd.DataFrame({name: (ids if name == id_col else frame[name]).array for name in dict.fromkeys(columns)})


def walk_forward_splits(eras: Iterable[object], split_policy: object) -> list[tuple[list[object], list[object]]]:
    """The evaluation's walk-forward folds over `eras`, from its split rules alone: the producer's and every saved
    replay's one fold rule. The rules must be a purged walk-forward profile with an integer window and embargo
    (`window_size_eras` >= 1, `embargo_eras` >= 0, optional `initial_train_eras` >= 1), folded as training folds them
    (official walk-forward, at least one training era); any other record is
    `training_score_evaluation_identity_invalid`."""
    profile = split_policy.get("profile") if isinstance(split_policy, dict) else None
    window = split_policy.get("window_size_eras") if isinstance(split_policy, dict) else None
    embargo = split_policy.get("embargo_eras") if isinstance(split_policy, dict) else None
    initial = split_policy.get("initial_train_eras") if isinstance(split_policy, dict) else None
    if (
        not isinstance(split_policy, dict)
        or profile not in {"purged_walk_forward", "purged_walk_forward_52w", "purged_walk_forward_104w"}
        or not isinstance(window, int)
        or isinstance(window, bool)
        or not isinstance(embargo, int)
        or isinstance(embargo, bool)
        or window < 1
        or embargo < 0
        or (initial is not None and (not isinstance(initial, int) or isinstance(initial, bool) or initial < 1))
        or (profile == "purged_walk_forward_52w" and (window != 52 or initial != 156))
        or (profile == "purged_walk_forward_104w" and (window != 104 or initial != 156))
    ):
        raise TrainingError("training_score_evaluation_identity_invalid")
    unique = sorted({str(era) for era in eras})
    return era_cv_splits(
        unique,
        embargo=embargo,
        mode="official_walkforward",
        min_train_size=1,
        chunk_size=window,
        initial_train_eras=initial,
    )


def _frozen_split_rules(evaluation: dict[str, object]) -> object:
    """The recorded split rules (`split_policy`), consistent with the redundant fields the producer records beside
    them, each checked only where the record holds it: `required_embargo_eras` is the split's integer embargo; the
    `target_horizons` map has exactly the `admitted_targets` as keys and each target's horizon is the producer's
    (infer_target_horizon of that target under the record's data version, as boundary._resolve_research_catalog
    derives it); and those horizons determine the split's horizon (the longest-embargo horizon) and embargo
    (default_embargo_for_horizon). Anything else is `training_score_evaluation_identity_invalid`, as program resume
    refuses it; a record missing the split (or holding a malformed one) is left to walk_forward_splits, which refuses
    it as before. Before repair-28 an embargo 16 -> 0 or a horizon 60d -> 20d scored in both saved APIs while resume
    refused it; before repair-29 only the longest horizon was checked, so an unadmitted, dropped or renamed target or
    a 20d/60d swap between targets scored."""
    split = evaluation.get("split_policy")
    if not isinstance(split, dict):
        return split
    invalid = TrainingError("training_score_evaluation_identity_invalid")
    embargo = split.get("embargo_eras")
    if "required_embargo_eras" in evaluation:
        required = evaluation["required_embargo_eras"]
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (required, embargo)):
            raise invalid
        if required != embargo:
            raise invalid
    if "target_horizons" in evaluation:
        horizons = evaluation["target_horizons"]
        if not isinstance(horizons, dict) or not horizons or any(h not in ("20d", "60d") for h in horizons.values()):
            raise invalid
        if "admitted_targets" in evaluation:
            admitted = evaluation["admitted_targets"]
            if (
                not isinstance(admitted, list)
                or any(not isinstance(target, str) for target in admitted)
                or len(set(admitted)) != len(admitted)
                or set(admitted) != set(horizons)
            ):
                raise invalid
        version = evaluation.get("data_version", "v5.3")
        for target, horizon in horizons.items():
            try:
                expected = infer_target_horizon({"target_col": target, "data_version": version, "target_horizon": None})
            except TrainingError as exc:
                raise invalid from exc
            if horizon != expected:
                raise invalid
        common = max((str(horizon) for horizon in horizons.values()), key=default_embargo_for_horizon)
        if split.get("target_horizon") != common or embargo != default_embargo_for_horizon(common):  # type: ignore[arg-type]
            raise invalid
    return split


def eligible_evaluation_eras(
    splits: list[tuple[list[object], list[object]]], model_eras: set[str] | None
) -> tuple[set[str], list[str]]:
    """The validation eras a model can be evaluated on, and those excluded: with no teacher every fold's; with one,
    the folds whose training eras hold a teacher era (`model_eras`), the others' validation eras excluded in fold
    order (`excluded_model_validation_eras`)."""
    eligible: set[str] = set()
    excluded: list[str] = []
    for train_eras, validation_eras in splits:
        if model_eras is None or model_eras.intersection(str(era) for era in train_eras):
            eligible.update(str(era) for era in validation_eras)
        else:
            excluded.extend(str(era) for era in validation_eras)
    return eligible, excluded


def mature_unity_dates(frame: pd.DataFrame, *, target: str, era_col: str) -> pd.DataFrame:
    """The rows of the dates holding at least two finite `target` labels (Unity's evaluation maturity)."""
    mature = np.isfinite(frame[target].to_numpy(dtype=float, na_value=np.nan))
    counts = frame.loc[mature].groupby(era_col).size()
    return frame.loc[frame[era_col].isin(counts[counts >= 2].index)]


def _pinned_frozen(scope: SourceScope, path: Path | str, frozen: dict[str, str]) -> bool:
    """Whether `path` (its raw spelling) names a frozen file whose bytes, pinned for this replay, carry the frozen
    digest. The spelling's own kernel-faithful identity (source_identity: a trailing `/` or `/.` after a regular file,
    an untraversable `..`, an over-long or over-linked spelling the kernel refuses name no file) must be a frozen
    file before anything is opened, and the pin must be that very file, so a spelling that names no file, or names
    another one, is a mismatch and never a raw lookup error. A frozen name that cannot be opened now (a required label
    file removed after the freeze, a spelling holding a NUL) is the same mismatch: the replay cannot read the bytes it
    froze."""
    named = source_identity(path)
    if named not in frozen:
        return False
    try:
        identity = scope.pin(Path(path)).fingerprint()
    except (OSError, ValueError):
        return False
    return identity["path"] == named and frozen[named] == identity["sha256"]


def _frozen_population(
    common: pd.DataFrame,
    evaluation: dict[str, object],
    *,
    scope: SourceScope,
    frozen: dict[str, str],
    unity: bool,
    version_root: Path,
    targets: list[object],
    era_col: str,
    id_col: str,
    data_root: Path,
    run_teacher: Callable[[], Path | None] | None = None,
) -> pd.DataFrame:
    """The frozen common population from the pinned labels, derived as the producer derives it (since repair-27,
    never restricted to the eras the record claims): the labeled rows' eras folded by the frozen split rules
    (walk_forward_splits), the teacher attached and the folds it cannot train dropped (eligible_evaluation_eras), the
    evaluation eras kept and, for Unity, the mature dates (mature_unity_dates); then benchmark coverage applied and
    the coverage and fingerprint compared with the frozen ones. A freeze whose recorded eras omit eligible ones
    (a producer that read other labels) is a population mismatch before any metric. The teacher record's
    relationships are validated first (_frozen_teacher_source), so a recorded teacher can never skip its attachment;
    the teacher and benchmark identities are checked before the split rules, as before repair-27."""
    split_rules = _frozen_split_rules(evaluation)
    if isinstance(split_rules, dict):
        raw_min = split_rules.get("min_era")
        raw_max = split_rules.get("max_era")
        if raw_min is not None or raw_max is not None:
            if (raw_min is not None and (not isinstance(raw_min, str) or not raw_min.strip())) or (
                raw_max is not None and (not isinstance(raw_max, str) or not raw_max.strip())
            ):
                raise TrainingError("training_score_evaluation_identity_invalid")
            min_str = raw_min.strip() if isinstance(raw_min, str) else None
            max_str = raw_max.strip() if isinstance(raw_max, str) else None
            min_key = _era_sort_key(min_str) if min_str is not None else None
            max_key = _era_sort_key(max_str) if max_str is not None else None
            if min_key is not None and max_key is not None:
                if type(min_key) is not type(max_key) or min_key > max_key:  # type: ignore[operator]
                    raise TrainingError("training_score_evaluation_identity_invalid")

            def _era_in_frozen_bounds(value: object) -> bool:
                isoformat = getattr(value, "isoformat", None)
                key = _era_sort_key(str(isoformat())[:10] if callable(isoformat) else value)
                if min_key is not None:
                    if type(key) is not type(min_key) or key < min_key:  # type: ignore[operator]
                        return False
                if max_key is not None:
                    if type(key) is not type(max_key) or key > max_key:  # type: ignore[operator]
                        return False
                return True

            common = common.loc[common[era_col].map(_era_in_frozen_bounds)]
    if not unity:
        common = common.dropna(subset=[str(target) for target in targets])
    labeled_eras = {str(era) for era in common[era_col].tolist()}  # folded, as the producer does, before attachment
    model_eras: set[str] | None = None
    model_source = _frozen_teacher_source(evaluation)
    if model_source is not None:
        # One directory for the frozen identity and the attachment it governs (_teacher_directory).
        baselines_dir, directory_name = _teacher_directory(
            evaluation, model_source, data_root=data_root, run_teacher=run_teacher
        )
        model_config = _as_mapping(model_source.get("model"))
        attachment = attach_baseline_predictions_frame(
            common,
            baseline_spec=_as_mapping(model_config.get("baseline")),
            era_col=era_col,
            id_col=id_col,
            baselines_dir=baselines_dir,
            baselines_dir_name=directory_name,
        )
        # The rows joined are bound to the frozen digest, not the path: a replacement between the check above and
        # the read (or a restoration after it) changes the consumed digest and is refused here.
        if attachment.identity() != evaluation.get("model_baseline"):
            raise TrainingError("training_score_model_baseline_identity_mismatch")
        common = attachment.frame
        model_eras = set(common[era_col].astype(str))
    population_eras = evaluation.get("population_eras")
    if not isinstance(population_eras, list):
        raise TrainingError("training_score_evaluation_identity_invalid")
    coverage = evaluation.get("benchmark_coverage")
    source = resolve_benchmark_source(
        data_config={"benchmark_source": evaluation.get("benchmark_source")}, data_root=data_root
    )
    if not isinstance(evaluation.get("benchmark"), dict) or not source.predictions_path.is_file():
        raise TrainingError("training_score_benchmark_identity_mismatch")
    frozen = frozen_source_identities(evaluation, data_root=data_root, benchmark=source)
    paths = unity_benchmark_paths(version_root, source.predictions_path, source.pred_col) if unity else []
    for path in paths:
        if not _pinned_frozen(scope, path, frozen):
            raise TrainingError("training_score_benchmark_identity_mismatch")
    eligible, excluded = eligible_evaluation_eras(
        walk_forward_splits(labeled_eras, _frozen_split_rules(evaluation)), model_eras
    )
    # The teacher's excluded folds, where the freeze records them, are those the frozen rules exclude (repair-28).
    if "excluded_model_validation_eras" in evaluation and evaluation["excluded_model_validation_eras"] != excluded:
        raise TrainingError("training_score_evaluation_identity_invalid")
    common = common[common[era_col].astype(str).isin(eligible)]
    if unity:
        common = mature_unity_dates(common, target=UNITY_TARGET, era_col=era_col)
        common, actual_coverage = filter_unity_benchmark_dates(common, paths=paths, column=source.pred_col)
    else:
        with frozen_benchmark_reads(source, frozen):
            common, actual_coverage = filter_common_benchmark_rows(
                common, source=source, era_col=era_col, id_col=id_col, data_root=data_root
            )
    if coverage is not None and actual_coverage != coverage:
        raise TrainingError("training_score_benchmark_coverage_mismatch")
    all_keys = holdout.prediction_row_keys(common, era_col=era_col, id_col=id_col)
    actual_fingerprint = holdout.population_fingerprint(all_keys)
    if actual_fingerprint != evaluation.get("population_fingerprint"):
        raise TrainingError(
            "training_score_evaluation_population_identity_mismatch:"
            f"expected={evaluation.get('population_fingerprint')}:actual={actual_fingerprint}:rows={len(all_keys)}"
        )
    # The rows match the frozen fingerprint; the declared order must name exactly their eras (the fingerprint binds
    # keys, not the declared list). Both checks precede any search or closeout restriction.
    _require_population_eras(common[era_col], population_eras)
    return common


# Keys only producers that also record the teacher's source write: the source's own companion (2026-09-10 onward),
# the Unity contract and population policy (2026-10-18 onward) and the role inventory; with its binding
# (INVENTORY_BINDING_KEY) and the marker (MODEL_BASELINE_DIR_SELECTED_KEY), checked beside them.
_POST_SOURCE_KEYS = (
    "excluded_model_validation_eras",
    "scoring_contract",
    "population_policy",
    "scoring_source_inventory",
)


def _frozen_teacher_source(evaluation: dict[str, object]) -> dict[str, object] | None:
    """The frozen teacher's recorded source config (`model_baseline_source`), after the relationships every producer
    writes are validated, or None when the freeze attaches no teacher. Since the source was introduced, a teacher
    (`model_baseline`) is always recorded with its source and its excluded validation eras, and (repair-18 onward)
    the selected-directory marker, true, beside an absolute recorded directory. So:
    - no teacher: no source and no marker;
    - a teacher: a mapping, with a source mapping; only a freeze written before the source existed (none of
      _POST_SOURCE_KEYS) records a teacher alone, and keeps its population without an attachment;
    - a marker: exactly true, with a source whose recorded `output.baselines_dir` is an absolute path name;
    - every recorded teacher spelling (`output.baselines_dir`, `data.baselines_dir`, `model.baseline.predictions_path`,
      marked or not) a path name: no NUL, which no file's name can hold.
    Anything else (a source or marker without its teacher, a teacher stripped of its source in a freeze that records
    a later key, a false or non-boolean marker, a relative marked directory, a spelling no path can hold) is a
    corrupt identity (`training_score_evaluation_identity_invalid`), refused before any attachment is or is not made
    and before any lookup of a recorded name. Program resume applies this same validation to its stored record
    (agentic_research _compare_resume_identity) before comparing it with the regenerated evaluation."""
    invalid = TrainingError("training_score_evaluation_identity_invalid")
    teacher, source = evaluation.get("model_baseline"), evaluation.get("model_baseline_source")
    marked = MODEL_BASELINE_DIR_SELECTED_KEY in evaluation
    if teacher is None:
        if "model_baseline_source" in evaluation or marked:
            raise invalid
        return None
    if not isinstance(teacher, dict):
        raise invalid
    if source is None:
        later = (*_POST_SOURCE_KEYS, INVENTORY_BINDING_KEY, MODEL_BASELINE_DIR_SELECTED_KEY)
        if "model_baseline_source" in evaluation or any(key in evaluation for key in later):
            raise invalid
        return None
    if not isinstance(source, dict):
        raise invalid
    record = _as_mapping(source)
    baseline = _as_mapping(_as_mapping(record.get("model")).get("baseline"))
    spellings = (
        _as_mapping(record.get("output")).get("baselines_dir"),
        _as_mapping(record.get("data")).get("baselines_dir"),
        baseline.get("predictions_path"),
    )
    if any(isinstance(spelling, str) and "\x00" in spelling for spelling in spellings):
        raise invalid
    if marked:
        recorded = spellings[0]
        if evaluation[MODEL_BASELINE_DIR_SELECTED_KEY] is not True or not isinstance(recorded, str):
            raise invalid
        if not Path(recorded).is_absolute():
            raise invalid
    return record


def _teacher_directory(
    evaluation: dict[str, object],
    source: dict[str, object],
    *,
    data_root: Path,
    run_teacher: Callable[[], Path | None] | None,
) -> tuple[Path, str | None]:
    """The teacher directory a validated source (_frozen_teacher_source) names, checked against the frozen teacher
    (`training_score_model_baseline_identity_mismatch` otherwise), with the name a relative teacher is looked up under
    by the attachment, as the identity looked it up: the configured directory's own name (baselines_dir_name) for a
    profile selection, None (the directory itself) for a recorded, already-selected directory.

    A marked freeze recorded the directory its producer selected: read as recorded (selecting that physical name
    again through a workspace profile could name another store's teachers). An unmarked freeze (written before the
    marker) recorded either of two historically supported forms: a config spelling the profile selects (every freeze
    before repair-16), or the physical directory its producer had already selected (repair-16 and -17). The profile
    selection is tried first, as it always was. Only when it does not reach the frozen teacher is the recorded
    directory read as already selected, and only when the evidence identifies it: its file must carry the frozen
    digest AND be the very file the run's own config, verified against the run's config receipt, selects
    (_verified_run_teacher). Without that proof (no evidence, no receipt, another file, an unreadable candidate) the
    profile selection's own outcome stands: never a second candidate merely because its bytes match."""
    frozen = evaluation.get("model_baseline")
    if evaluation.get(MODEL_BASELINE_DIR_SELECTED_KEY) is True:
        selected = Path(str(_as_mapping(source.get("output"))["baselines_dir"]))
        if resolve_model_baseline_identity(source, data_root=data_root, baselines_dir=selected) != frozen:
            raise TrainingError("training_score_model_baseline_identity_mismatch")
        return selected, None
    failure: TrainingError = TrainingError("training_score_model_baseline_identity_mismatch")
    try:
        if resolve_model_baseline_identity(source, data_root=data_root) == frozen:
            return resolve_baselines_dir(source, data_root=data_root), baselines_dir_name(source, data_root=data_root)
    except TrainingError as exc:
        if not isinstance(exc.__cause__, FileNotFoundError):  # unreadable is unproven, never a nonmatch
            raise
        failure = exc
    physical = _proven_physical_teacher(source, frozen, data_root=data_root, run_teacher=run_teacher)
    if physical is None:
        raise failure
    return physical, None


def _proven_physical_teacher(
    source: dict[str, object],
    frozen: object,
    *,
    data_root: Path,
    run_teacher: Callable[[], Path | None] | None,
) -> Path | None:
    """An unmarked source's recorded absolute directory, read as already selected, when the evidence identifies it
    (_teacher_directory): its selected file carries the frozen teacher and is the file the run's verified config
    selects. None otherwise."""
    recorded = _as_mapping(source.get("output")).get("baselines_dir")
    if run_teacher is None or not isinstance(recorded, str) or not Path(recorded).is_absolute():
        return None
    physical = Path(recorded)
    try:
        selection = select_model_baseline(source, data_root=data_root, baselines_dir=physical)
        identity = resolve_model_baseline_identity(source, data_root=data_root, baselines_dir=physical)
    except TrainingError:
        return None
    if selection is None or identity != frozen:
        return None
    witnessed = run_teacher()
    return physical if witnessed is not None and witnessed == selection.path else None


def _verified_run_teacher(
    run_manifest: dict[str, object], resolved: dict[str, object], *, data_root: Path
) -> Path | None:
    """The teacher file the run's own config selects (select_model_baseline, under the run store's datasets root),
    once that config is verified against the run's config receipt (_assert_run_config_receipt). None when the run
    records no config digest (nothing independent vouches for the config) or selects no teacher."""
    receipt = run_manifest.get("config")
    if not isinstance(receipt, dict) or "hash" not in receipt:
        return None
    _assert_run_config_receipt(run_manifest, resolved)
    try:
        selection = select_model_baseline(resolved, data_root=data_root)
    except TrainingError:
        return None
    return selection.path if selection is not None else None


def _require_population_eras(eras: pd.Series, population_eras: list[object]) -> None:
    """The frozen era order must be exactly the eras of the verified, benchmark-covered common rows, in chronological
    order: every declared era carries rows and every row's era is declared. The search/gap/holdout partition is a
    suffix cut of this order, so an era the data does not contain (an invented tail) would shift the holdout onto
    real dates; this is checked, after the row fingerprint, before any search or closeout restriction is
    interpreted."""
    actual = {str(era) for era in eras.unique()}
    declared = tuple(str(era) for era in population_eras)
    if len(set(declared)) != len(declared) or set(declared) != actual or not holdout.chronological_order(declared):
        missing = sorted(set(declared) - actual)
        extra = sorted(actual - set(declared))
        raise TrainingError(
            "training_score_evaluation_population_eras_mismatch:"
            f"declared={len(declared)}:actual={len(actual)}:missing={','.join(missing[:5])}:extra={','.join(extra[:5])}"
        )


def _assert_frozen_model_baseline_identity(
    *,
    store_root: Path,
    run_manifest: dict[str, object],
    resolved: dict[str, object],
    policy: holdout.ExperimentPolicy | None = None,
) -> None:
    """Keep deferred scoring and closeout tied to the frozen model baseline input. The freeze's teacher record is
    validated first (_frozen_teacher_source), so a corrupt record is refused as one by both saved consumers."""
    evaluation = (policy or experiment_policy(store_root=store_root, run_manifest=run_manifest)).evaluation
    if evaluation is None:
        return
    _frozen_teacher_source(evaluation)
    try:  # the baseline the run's fit consumed: same resolver, rooted at the run store's datasets
        actual = resolve_model_baseline_identity(resolved, data_root=store_datasets_root(store_root))
    except TrainingError as exc:
        raise TrainingError(f"training_score_model_baseline_invalid:{exc}") from exc
    if actual != evaluation.get("model_baseline"):
        raise TrainingError("training_score_model_baseline_identity_mismatch")


def frozen_source_identities(
    evaluation: dict[str, object], *, data_root: Path, benchmark: BenchmarkSource | None
) -> dict[str, str]:
    """Every scientific input a frozen evaluation names, as resolved path -> sha256: its label files
    (`dataset_fingerprints`, under the evaluation's own version root), its feature catalog (`feature_catalog_sha256`:
    the features.json whose feature-set selections FNC consumes), Unity sidecars (`scoring_source_fingerprints`:
    neutralizers, benchmark splits, meta-model) and, when `benchmark` is given, the configured benchmark with its
    frozen metadata. Every path is keyed by the scorer's kernel-faithful identity of its raw recorded spelling
    (source_identity). One path named with two digests is a corrupt freeze."""
    identities: dict[str, str] = {}

    def add(path: Path | str, digest: object) -> None:
        key = source_identity(path)  # the scorer's kernel-faithful identity of the raw recorded spelling
        if not isinstance(digest, str) or identities.setdefault(key, digest) != digest:
            raise TrainingError(f"training_score_frozen_identity_conflict:{key}")

    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=str(evaluation.get("data_version") or ""),
        dataset_variant=str(evaluation.get("dataset_variant") or "non_downsampled"),
    )
    for name, digest in _as_mapping(evaluation.get("dataset_fingerprints")).items():
        add(os.path.join(version_root, str(name)), digest)
    if evaluation.get("feature_catalog_sha256") is not None:
        add(_feature_catalog_path(evaluation, version_root), evaluation["feature_catalog_sha256"])
    for path, digest in _as_mapping(evaluation.get("scoring_source_fingerprints")).items():
        add(str(path), digest)
    frozen_benchmark = _as_mapping(evaluation.get("benchmark"))
    if frozen_benchmark and benchmark is not None:
        add(benchmark.predictions_path, frozen_benchmark.get("predictions_sha256"))
        if frozen_benchmark.get("metadata_sha256") is not None and benchmark.metadata_path is not None:
            add(benchmark.metadata_path, frozen_benchmark["metadata_sha256"])
    return identities


UNITY_SPLITS = ("train", "validation")


def _feature_catalog_path(evaluation: dict[str, object], version_root: Path) -> Path:
    variant = str(evaluation.get("dataset_variant") or "non_downsampled")
    return version_root / resolve_variant_dataset_filename(dataset_variant=variant, filename="features.json")


_RECORDED_ROLES = ("neutralizer", "benchmark", "meta_model")
_RECORDED_FIELDS = {"role", "split", "path", "sha256", "column"}


def _recorded_inventory(
    recorded: object,
    sidecars: dict[str, str],
    *,
    version_root: Path,
    benchmark: dict[str, object],
) -> list[FrozenSource]:
    """The producer's own role inventory of the Unity sidecars (`scoring_source_inventory`), validated against the
    frozen digests and the role shapes the producer (`_scoring_source_inventory`) always writes:

    - neutralizer: exactly one per split (train, validation), at `<version root>/<split>_neutralizer.parquet`,
      column null;
    - benchmark: a non-empty column, equal to the frozen `benchmark.pred_col` whenever that is recorded; split = s
      exactly for the official `<version root>/<s>_benchmark_models.parquet`, else null; both official splits when
      the frozen column is the official benchmark and either is used, else exactly one file; one of them carries the
      frozen `benchmark.predictions_sha256` whenever that is recorded;
    - meta_model: at most one, a non-empty column, split null.

    Every entry names a frozen sidecar with its digest, every frozen sidecar has at least one role, and no
    (role, path) repeats. Each recorded spelling is judged by the scorer's own kernel-faithful identity
    (source_identity), never a lexical resolution, before its role is joined to a digest: `absent/../x` or
    `features.json/../x` names no file and is no recorded `x` (a traversable `good/../x` is `x`). Anything else is a
    corrupt freeze, never a reason to fall back to inference. A path-set
    comparison cannot show that a shared path kept every role it had (deleting one of two roles of one path still
    covers the path); the checks above catch that only where an independent record exists (the benchmark column,
    files and digest), not for a dropped meta-model role."""

    def invalid() -> TrainingError:
        return TrainingError("training_score_frozen_inventory_invalid")

    def key(path: Path | str) -> str:
        return source_identity(path)

    frozen_col = benchmark.get("pred_col") if isinstance(benchmark.get("pred_col"), str) else None
    frozen_sha = benchmark.get("predictions_sha256") if isinstance(benchmark.get("predictions_sha256"), str) else None
    # The producer's and the scorer's one split rule; a file both official splits resolve to carries SPLIT_AMBIGUOUS,
    # which is no recorded split (a recorded split must be a single official split or none), so an entry naming a
    # coalesced file is refused whatever split it records, the marker itself included.
    canonical = official_split_identities(version_root)
    neutralizers, official = canonical["neutralizer"], canonical["benchmark"]

    if not isinstance(recorded, list) or not recorded:
        raise invalid()
    entries: list[FrozenSource] = []
    for item in recorded:
        if not isinstance(item, dict) or set(item) != _RECORDED_FIELDS:
            raise invalid()
        role, split, path, digest, column = (item[name] for name in ("role", "split", "path", "sha256", "column"))
        if role not in _RECORDED_ROLES or not isinstance(path, str) or not path.strip() or not isinstance(digest, str):
            raise invalid()
        resolved = key(path)
        named = isinstance(column, str) and bool(column.strip())
        if role == "neutralizer":
            shaped = column is None and split in UNITY_SPLITS and neutralizers.get(resolved) == split
        elif role == "benchmark":
            # Only a single official split or none is a recorded split; the ambiguity marker (or any other value) is
            # refused as such, never by comparing it with the layout's own marker for a coalesced file.
            shaped = (
                named
                and (frozen_col is None or column == frozen_col)
                and split in (None, *UNITY_SPLITS)
                and split == official.get(resolved)
            )
        else:
            shaped = named and split is None
        if not shaped or sidecars.get(resolved) != digest:
            raise invalid()
        if any(entry.role == role and entry.path == resolved for entry in entries):
            raise invalid()
        entries.append(FrozenSource(role, split, resolved, digest, column))
    if set(sidecars) - {entry.path for entry in entries}:
        raise invalid()
    if sorted(str(entry.split) for entry in entries if entry.role == "neutralizer") != sorted(UNITY_SPLITS):
        raise invalid()
    benchmarks = [entry for entry in entries if entry.role == "benchmark"]
    both = frozen_col == UNITY_BENCHMARK and any(entry.split is not None for entry in benchmarks)
    if (sorted(str(entry.split) for entry in benchmarks) != sorted(UNITY_SPLITS)) if both else len(benchmarks) != 1:
        raise invalid()
    if frozen_sha is not None and all(entry.sha256 != frozen_sha for entry in benchmarks):
        raise invalid()
    if sum(entry.role == "meta_model" for entry in entries) > 1:
        raise invalid()
    return entries


def frozen_source_inventory(
    evaluation: dict[str, object], *, data_root: Path, benchmark: BenchmarkSource | None
) -> tuple[FrozenSource, ...]:
    """The frozen inputs by role, split and (where frozen) column.

    Label files are `dataset_fingerprints` under the evaluation's version root (split = file stem when official); the
    feature catalog is `feature_catalog_sha256`. Unity sidecars come from the producer's recorded inventory
    (`scoring_source_inventory`: one entry per role a path was frozen for, with the column that role reads), which a
    replay must match role for role and column for column; a present inventory must have the producer's role shapes
    (_recorded_inventory), and a present null is corrupt, not legacy. A freeze that predates it (the field ABSENT) is
    classified by spelling: a neutralizer or official benchmark split by its canonical spelling under the version
    root, the evaluation's own
    configured benchmark by the frozen `benchmark_source`, anything else as the meta-model (a Classic freeze names no
    meta-model: any other frozen source there is a `derivative`, such as a per-era artifact). Such a legacy map kept
    ONE digest per path, so a path frozen in two roles (a benchmark parquet that was also the meta-model) lost every
    role but the inferred one: it cannot show that a role was absent. A legacy replay that reads a frozen path in a
    role its classification does not give is refused (unity_source_role_unfrozen), never downgraded; one that omits
    a role the legacy map cannot show is scored as the map reads. Benchmark entries carry the frozen benchmark column
    (`benchmark.pred_col`) whenever the freeze recorded it, legacy or not. The run's configured benchmark and its
    frozen metadata complete the inventory, as in frozen_source_identities.

    A Classic freeze may associate its derivatives with scored targets (`scoring_derivative_associations`, see
    _derivative_associations): each association becomes a `derivative` entry carrying its target and frozen metadata
    reference, which the scorer judges target by target. Without it, a map with several distinct derivative digests
    cannot say which belongs to which target and the scorer refuses that ambiguity before reading any of them."""
    frozen = frozen_source_identities(evaluation, data_root=data_root, benchmark=benchmark)
    version_root = resolve_data_version_root(
        data_root=data_root,
        data_version=str(evaluation.get("data_version") or ""),
        dataset_variant=str(evaluation.get("dataset_variant") or "non_downsampled"),
    )

    def key(path: Path | str) -> str:
        return source_identity(path)

    unity = is_unity(str(evaluation.get("data_version") or ""))
    frozen_benchmark = _as_mapping(evaluation.get("benchmark"))
    benchmark_col = frozen_benchmark.get("pred_col") if isinstance(frozen_benchmark.get("pred_col"), str) else None
    entries: dict[tuple[str, str], FrozenSource] = {}

    def add(role: str, split: str | None, path: Path | str, column: str | None = None) -> None:
        insert(role, split, key(path), column)

    def insert(role: str, split: str | None, resolved: str, column: str | None = None) -> None:
        # `resolved` is the one identity its split was judged by: a name that changed since the digest map was keyed
        # (an alias retargeted off the map) is no frozen source, refused typed rather than looked up raw.
        if resolved not in frozen:
            raise TrainingError("training_score_frozen_inventory_invalid")
        entries.setdefault((role, resolved), FrozenSource(role, split, resolved, frozen[resolved], column))

    # One split rule for producer, parser and scorer (official_split_identities). A Unity source behind both official
    # splits of its role has no single split: its split-dependent obligations cannot be replayed, so it is refused
    # here as on the scorer. Classic reads no split, so a Classic entry there just records none.
    canonical_splits = official_split_identities(version_root)

    def official_split(role: str, path: Path | str) -> str | None:
        return split_of(role, key(path))

    def split_of(role: str, resolved: str) -> str | None:
        split = canonical_splits[role].get(resolved)
        if split != SPLIT_AMBIGUOUS:
            return split
        if unity:
            raise TrainingError("training_score_frozen_inventory_invalid")
        return None

    for name in _as_mapping(evaluation.get("dataset_fingerprints")):
        # Joined raw, as frozen_source_identities keys it (a Path would normalize `train.parquet/.` into another name).
        spelling = os.path.join(version_root, str(name))
        stem = Path(str(name)).stem
        named_split = stem if stem in UNITY_SPLITS else None
        # A Unity label name carries the official split of the file it names (the scorer's rule): a name that is no
        # spelling of its split's file (`train.parquet/.` names nothing) is a corrupt freeze, refused typed here. The
        # name is resolved ONCE: its split, its map membership and its entry are judged by that one identity.
        resolved = key(spelling)
        if split_of("labels", resolved) != named_split and unity:
            raise TrainingError("training_score_frozen_inventory_invalid")
        insert("labels", named_split, resolved)
    if evaluation.get("feature_catalog_sha256") is not None:
        add("feature_catalog", None, _feature_catalog_path(evaluation, version_root))
    sidecars = {
        key(str(path)): str(digest)
        for path, digest in _as_mapping(evaluation.get("scoring_source_fingerprints")).items()
    }
    if "scoring_source_inventory" in evaluation:  # only an ABSENT inventory is a pre-inventory freeze; null is corrupt
        recorded = evaluation["scoring_source_inventory"]
        for entry in _recorded_inventory(recorded, sidecars, version_root=version_root, benchmark=frozen_benchmark):
            add(entry.role, entry.split, entry.path, entry.column)
    else:
        canonical: dict[str, str] = {}
        for role in ("neutralizer", "benchmark"):
            canonical.update(dict.fromkeys(canonical_splits[role], role))
        frozen_source = resolve_benchmark_source(
            data_config={"benchmark_source": evaluation.get("benchmark_source")}, data_root=data_root
        )
        canonical.setdefault(key(frozen_source.predictions_path), "benchmark")
        for path in sidecars:
            role = canonical.get(path, "meta_model" if unity else "derivative")
            split = official_split(role, path) if role in ("neutralizer", "benchmark") else None
            add(role, split, path, benchmark_col if role == "benchmark" else None)
    associations = _derivative_associations(evaluation, entries.values(), unity=unity)
    if frozen_benchmark and benchmark is not None:
        if not any(
            entry.role == "benchmark" and entry.path == key(benchmark.predictions_path) for entry in entries.values()
        ):
            split = official_split("benchmark", benchmark.predictions_path)
            add("benchmark", split, benchmark.predictions_path, benchmark_col)
        if frozen_benchmark.get("metadata_sha256") is not None and benchmark.metadata_path is not None:
            add("benchmark_metadata", None, benchmark.metadata_path)
    return (*entries.values(), *associations)


def _derivative_associations(
    evaluation: dict[str, object], entries: Iterable[FrozenSource], *, unity: bool
) -> list[FrozenSource]:
    """The freeze's target association of its Classic derivatives (`scoring_derivative_associations`: a list of
    {"target", "reference", "sha256"}, one per scored target whose frozen metadata reference names a declared
    derivative): one associated `derivative` entry each. Absent: none (a legacy map). Present, it must be a list of
    such items with distinct targets, every digest a declared derivative digest and every declared derivative digest
    associated; anything else (or the field on a Unity freeze or beside a producer inventory) is a corrupt freeze
    (`training_score_derivative_associations_invalid`)."""
    if "scoring_derivative_associations" not in evaluation:
        return []
    recorded = evaluation["scoring_derivative_associations"]
    invalid = TrainingError("training_score_derivative_associations_invalid")
    if unity or "scoring_source_inventory" in evaluation or not isinstance(recorded, list):
        raise invalid
    derivatives = sorted((entry.sha256, entry.path) for entry in entries if entry.role == "derivative")
    paths = {digest: path for digest, path in reversed(derivatives)}
    associated: list[FrozenSource] = []
    for item in recorded:
        if not isinstance(item, dict) or set(item) != {"target", "reference", "sha256"}:
            raise invalid
        target, reference, digest = item["target"], item["reference"], item["sha256"]
        if not all(isinstance(value, str) and value.strip() for value in (target, reference, digest)):
            raise invalid
        if digest not in paths or any(entry.target == target for entry in associated):
            raise invalid
        associated.append(FrozenSource("derivative", None, paths[digest], digest, None, target, reference))
    if set(paths) - {entry.sha256 for entry in associated}:
        raise invalid
    return associated


def _assert_frozen_benchmark_identity(
    *,
    store_root: Path,
    run_manifest: dict[str, object],
    request: PostTrainingScoringRequest,
    policy: holdout.ExperimentPolicy | None = None,
    resolved: dict[str, object] | None = None,
) -> PostTrainingScoringRequest:
    """Bind a frozen experiment's scoring to its frozen inputs and return the request to score.

    The path checks here only fail fast with the frozen error codes. The binding (`frozen_sources`) is what makes the
    result safe: the scorer compares the identity of the bytes it actually consumes (Unity: every pinned source but
    the predictions; Classic: the benchmark and its frozen metadata) before it returns, so a replacement after this
    check (at the start log, an A-B-A swap, a same-size/mtime rewrite) fails closed and is never persisted. A present
    Unity role inventory must also agree with its own freeze and the program's verified baseline config, and a saved
    replay's resolved config (`resolved`, the run's resolved.json the request was built from) with the run's own
    config receipt (_assert_frozen_role_receipts). In-process training scoring passes none: it scores the very config
    it just hashed.

    Without a frozen evaluation the request is scored as an unbound run, EXCEPT on a saved replay (`resolved` given:
    score_run and score_run_eras) of an experiment positively identified as a program (_program_context: a surviving
    program metadata key or its program document). Program initialization writes the evaluation in the same merge as
    those receipts and program resume requires it, so a program without one is a removed freeze, never a legacy run:
    refused (`training_score_program_evaluation_missing`) before anything is scored."""
    policy = policy or experiment_policy(store_root=store_root, run_manifest=run_manifest)
    evaluation = policy.evaluation
    if not isinstance(evaluation, dict):
        if resolved is not None and _program_context(policy):
            raise TrainingError("training_score_program_evaluation_missing")
        return request
    benchmark = evaluation.get("benchmark")
    if not isinstance(benchmark, dict):
        raise TrainingError("training_score_benchmark_identity_mismatch")
    expected = benchmark.get("predictions_sha256")
    if (
        not request.benchmark_source.predictions_path.is_file()
        or _file_sha256(request.benchmark_source.predictions_path) != expected
    ):
        raise TrainingError("training_score_benchmark_identity_mismatch")
    expected_metadata = benchmark.get("metadata_sha256")
    metadata_path = request.benchmark_source.metadata_path
    if expected_metadata is not None and (
        metadata_path is None or not metadata_path.is_file() or _file_sha256(metadata_path) != expected_metadata
    ):
        raise TrainingError("training_score_benchmark_metadata_identity_mismatch")
    frozen_column = benchmark.get("pred_col")
    if isinstance(frozen_column, str) and request.benchmark_source.pred_col != frozen_column:
        # The digest binds the file, not the column read from it: the frozen benchmark is that column of those bytes.
        raise TrainingError(f"training_score_benchmark_column_mismatch:{request.benchmark_source.pred_col}")
    frozen = frozen_source_identities(evaluation, data_root=request.data_root, benchmark=request.benchmark_source)
    inventory = frozen_source_inventory(evaluation, data_root=request.data_root, benchmark=request.benchmark_source)
    _assert_frozen_role_receipts(evaluation, policy, request, run_manifest=run_manifest, resolved=resolved)
    return replace(request, frozen_sources=frozen, frozen_inventory=inventory)


# --------------------------------------------------------------------------- #
# Evaluation identity and program receipts
# --------------------------------------------------------------------------- #

INVENTORY_BINDING_KEY = "fingerprint_binds_inventory"
# A freeze's model-baseline directory (`model_baseline_source.output.baselines_dir`) is the one its producer selected
# (_teacher_directory); a freeze without the key is judged by its recorded config and the evidence it has.
MODEL_BASELINE_DIR_SELECTED_KEY = "model_baseline_dir_selected"


def evaluation_fingerprint(evaluation: dict[str, object]) -> str:
    """The frozen evaluation identity over its recorded partition and inputs: the producer writes it as `fingerprint`
    (agentic_research refresh_evaluation_partition), program resume recomputes it, and saved scoring checks it for a
    freeze that binds its role inventory. A freeze recording `fingerprint_binds_inventory: true` also hashes its
    `scoring_source_inventory`, so a later edit to any role, split, path, digest or column (or deleting the inventory)
    changes the identity; a freeze without the flag keeps the formula it was written with."""
    payload = {
        "population": evaluation.get("population_fingerprint"),
        "search_eras": evaluation.get("search_eras"),
        "ranking_eras": evaluation.get("evaluation_eras"),
        "holdout": evaluation.get("holdout_fingerprint"),
        "benchmark": evaluation.get("benchmark"),
        "model_baseline": evaluation.get("model_baseline"),
        "split": evaluation.get("split_policy"),
        **(
            {
                "scoring_contract": evaluation["scoring_contract"],
                "scoring_sources": evaluation.get("scoring_source_fingerprints"),
            }
            if "scoring_contract" in evaluation
            else {}
        ),
        **(
            {
                "evaluation_target": evaluation.get("payout_target"),
                "primary_metric": evaluation.get("primary_metric"),
            }
            if evaluation.get("payout_target") not in (None, DEFAULT_PAYOUT_TARGET_COL)
            else {}
        ),
        **(
            {"scoring_inventory": evaluation.get("scoring_source_inventory")}
            if evaluation.get(INVENTORY_BINDING_KEY) is True
            else {}
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _assert_frozen_role_receipts(
    evaluation: dict[str, object],
    policy: holdout.ExperimentPolicy,
    request: PostTrainingScoringRequest,
    *,
    run_manifest: dict[str, object] | None = None,
    resolved: dict[str, object] | None = None,
) -> None:
    """Check a frozen evaluation's roles against the records that can vouch for them, after the inventory's own shape
    checks (frozen_source_inventory) and before any score:

    1. The freeze itself. An evaluation recording `fingerprint_binds_inventory` must reproduce its `fingerprint`
       (evaluation_fingerprint) from what it records now, so an inventory edited or deleted after the freeze is
       refused (training_score_evaluation_fingerprint_mismatch); any flag value but true is corrupt.
    2. The run's own config receipt, on a saved replay (`resolved` given: score_run and score_run_eras alike). Training
       records `config` in run.json as the pair {`path`, `hash`}, the hash being compute_config_hash of the very config
       it saves as resolved.json, so a recorded config digest must hash the resolved config this replay reads
       (training_score_run_config_identity_mismatch): a resolved config edited after training is refused whatever the
       experiment records say. Only a genuinely absent receipt (no `config` field, or one with neither `path` nor
       `hash`) has nothing to compare; a present receipt that is not a complete pair with a canonical digest (see
       _assert_run_config_receipt) is malformed, never legacy absence.
    3. The program's original baseline config, whenever ANY program context survives: a program receipt or another
       key program initialization writes with them (holdout.PROGRAM_CONTEXT_KEYS, e.g. the program sha256), or the
       experiment's program document (holdout.PROGRAM_DOCUMENT). Program context makes the baseline receipts
       required, as program resume requires them: the config named by `agentic_research_baseline_config` under the
       experiment's `configs/` must exist, load and hash to `agentic_research_baseline_sha256`
       (training_score_program_receipt_missing / _baseline_missing / _baseline_invalid /
       _baseline_identity_mismatch). The verified config derives the program's teacher as resume does, which must be
       the frozen teacher (training_score_model_baseline_program_mismatch), with or without a role inventory: a
       Classic program records none, and its absence never excuses the program's known teacher. For a PRESENT
       inventory it also derives the roles the producer froze from it (resolve_research_catalog; a program run cannot
       change its benchmark or meta-model settings): the benchmark files and column, and the meta-model's presence,
       resolved path and column. The inventory must name exactly those
       (training_score_frozen_inventory_program_mismatch). The run's own resolved config is never the witness.

    This re-derives from receipts training and resume already write and trust; it adds no trust anchor. A coordinated
    replacement of EVERY independent receipt (the run's config digest, every program key and the program document)
    is outside what records can detect. A non-program freeze whose run has no config digest has nothing independent
    beyond (1) and is scored as recorded (explicit compatibility), and a pre-inventory freeze (the field absent) keeps
    its separate compatibility rule in frozen_source_inventory."""
    if INVENTORY_BINDING_KEY in evaluation:
        if evaluation[INVENTORY_BINDING_KEY] is not True:
            raise TrainingError("training_score_evaluation_fingerprint_invalid")
        if evaluation.get("fingerprint") != evaluation_fingerprint(evaluation):
            raise TrainingError("training_score_evaluation_fingerprint_mismatch")
    if resolved is not None:
        _assert_run_config_receipt(run_manifest or {}, resolved)
    if not _program_context(policy):
        return
    payload = _program_baseline_config(policy)
    if "scoring_source_inventory" in evaluation:
        _assert_inventory_program_roles(evaluation, payload, request)
    # The program's teacher: the verified config's own selection (as program resume re-derives it, under the run
    # store's datasets root), which must be the frozen teacher. A self-consistent run and freeze of another teacher
    # (another population) is not this program's evaluation, inventory or not.
    try:
        program_teacher = resolve_model_baseline_identity(payload, data_root=request.data_root)
    except (TrainingError, OSError, ValueError) as exc:
        raise TrainingError("training_score_program_baseline_invalid") from exc
    if program_teacher != evaluation.get("model_baseline"):
        raise TrainingError("training_score_model_baseline_program_mismatch")


def _assert_inventory_program_roles(
    evaluation: dict[str, object], payload: dict[str, object], request: PostTrainingScoringRequest
) -> None:
    """A present role inventory names exactly the benchmark files and column and the meta-model presence, path and
    column the program's verified baseline config derives (_assert_frozen_role_receipts, step 3)."""
    data = cast(dict[str, object], payload["data"])

    def key(path: Path | str) -> str:
        return source_identity(path)

    version_root = resolve_data_version_root(
        data_root=request.data_root,
        data_version=str(evaluation.get("data_version") or ""),
        dataset_variant=str(evaluation.get("dataset_variant") or "non_downsampled"),
    )
    try:
        source = resolve_benchmark_source(data_config=data, data_root=request.data_root)
        benchmark_paths = sorted(
            key(path) for path in unity_benchmark_paths(version_root, source.predictions_path, source.pred_col)
        )
        meta = (
            (key(str(data["meta_model_data_path"])), str(data.get("meta_model_col") or "numerai_meta_model"))
            if data.get("meta_model_data_path")
            else None
        )
    except (TrainingError, TrainingConfigError, OSError, ValueError) as exc:
        raise TrainingError("training_score_program_baseline_invalid") from exc
    recorded = cast(list[dict[str, object]], evaluation["scoring_source_inventory"])
    benchmarks = [item for item in recorded if item["role"] == "benchmark"]
    metas = [(key(str(item["path"])), item["column"]) for item in recorded if item["role"] == "meta_model"]
    if (
        sorted(key(str(item["path"])) for item in benchmarks) != benchmark_paths
        or any(item["column"] != source.pred_col for item in benchmarks)
        or metas != ([meta] if meta is not None else [])
    ):
        raise TrainingError("training_score_frozen_inventory_program_mismatch")


def _assert_run_config_receipt(run_manifest: dict[str, object], resolved: dict[str, object]) -> None:
    """The run's resolved config against its own config receipt (_assert_frozen_role_receipts, step 2), with the
    producer's canonical semantics (compute_config_hash, as training computed the recorded digest).

    The producer (run_store.build_run_manifest, unchanged since the initial release) always writes the pair
    `config: {"path": <config path>, "hash": <lowercase sha256 hexdigest>}`. Accepted shapes:
    - absent: no `config` field, or a mapping with neither `path` nor `hash` (a legacy run.json): nothing to compare;
    - the producer pair: a non-empty `path` string and a canonical digest, compared with the resolved config;
    - a canonical digest without `path`: still a digest of this config, compared the same way.
    Anything else present is malformed and refused (`training_score_run_config_receipt_invalid`), not read as
    absence: a non-mapping `config`, a `path` without a digest, or a `hash` that is not a canonical digest (truncated,
    null, a number, a placeholder string). The recorded `path` names the original mutable config file; it corroborates
    that the receipt is the producer's and is never reopened or required to exist."""
    if "config" not in run_manifest:
        return
    receipt = run_manifest["config"]
    invalid = TrainingError("training_score_run_config_receipt_invalid")
    if not isinstance(receipt, dict):
        raise invalid
    if "path" not in receipt and "hash" not in receipt:
        return
    path, recorded = receipt.get("path"), receipt.get("hash")
    if "path" in receipt and (not isinstance(path, str) or not path.strip()):
        raise invalid
    if not isinstance(recorded, str) or _SHA256.fullmatch(recorded) is None:
        raise invalid
    try:
        actual = compute_config_hash(resolved)
    except ValueError as exc:  # not canonical JSON (e.g. a non-finite number): not the config training hashed
        raise TrainingError("training_score_run_config_identity_mismatch") from exc
    if actual != recorded:
        raise TrainingError("training_score_run_config_identity_mismatch")


def _program_context(policy: holdout.ExperimentPolicy) -> bool:
    """Whether anything identifies the experiment as a program: a surviving program metadata key (the projection
    holds only holdout.PROGRAM_CONTEXT_KEYS) or the experiment's program document. The document's absence must be a
    finding (path_present, as holdout judges an experiment manifest): an inaccessible or non-directory ancestor, or a
    dangling ancestor link, cannot pass as "no program" (`training_score_program_context_unreadable:<path>`)."""
    if policy.program_receipts:
        return True
    if policy.manifest_path is None:
        return False
    document = policy.manifest_path.parent / holdout.PROGRAM_DOCUMENT
    try:
        return path_present(document)
    except OSError as exc:
        raise TrainingError(f"training_score_program_context_unreadable:{document}") from exc


def _program_baseline_config(policy: holdout.ExperimentPolicy) -> dict[str, object]:
    """The program's original baseline config, verified as program resume verifies it (read_config_receipt, the
    reader program resume uses): the receipted name is one `.json` file directly under the experiment's `configs/`,
    the kernel's own lookup of the name as spelled reaches that file, its bytes (read through that lookup) load, their
    canonical content hashes to the receipted sha256, and it has a `data` block.

    Codes: no usable receipt, a NUL, a name leaving `configs/` or not one `.json` file directly under it
    `training_score_program_receipt_missing`; a name the lookup finds no file for (a missing or looping file, or
    `missing/..`, `file/..` or a loop before a genuine basename: ENOENT, ENOTDIR, ELOOP)
    `training_score_program_baseline_missing:<name>`; a lookup or read the environment refused (an unsearchable
    configs directory: EACCES) or bytes that do not load `training_score_program_baseline_invalid`. Before repair-22
    a lexical resolution (os.path.realpath) selected the file, so `missing/../baseline.json` named baseline.json,
    and an unsearchable directory raised PermissionError. The receipt is looked up exactly as recorded (a blank one is
    no receipt), as program resume looks it up; before repair-24 it was stripped, so an absent ` baseline.json` read
    `baseline.json`."""
    receipts = policy.program_receipts
    name, expected = receipts.get("agentic_research_baseline_config"), receipts.get("agentic_research_baseline_sha256")
    if not isinstance(name, str) or not name.strip() or not isinstance(expected, str) or policy.manifest_path is None:
        raise TrainingError("training_score_program_receipt_missing")
    try:
        receipt = read_config_receipt(policy.manifest_path.parent / "configs", name)
    except ConfigReceiptError as exc:
        if exc.kind == "missing":
            raise TrainingError(f"training_score_program_baseline_missing:{name}") from exc
        if exc.kind == "unreadable":
            raise TrainingError("training_score_program_baseline_invalid") from exc
        raise TrainingError("training_score_program_receipt_missing") from exc
    try:
        payload = parse_training_config_bytes(receipt.data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise TrainingError("training_score_program_baseline_invalid") from exc
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != expected:
        raise TrainingError("training_score_program_baseline_identity_mismatch")
    if not isinstance(payload.get("data"), dict):
        raise TrainingError("training_score_program_baseline_invalid")
    return payload


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_safe_run_id(run_id: str) -> str:
    candidate = run_id.strip()
    if not candidate or not _SAFE_ID.match(candidate):
        raise TrainingError(f"training_score_run_id_invalid:{run_id}")
    return candidate


def _load_required_json_mapping(path: Path, *, missing_code: str, invalid_code: str) -> dict[str, object]:
    if not path.is_file():
        raise TrainingError(f"{missing_code}:{path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingError(f"{invalid_code}:{path}") from exc
    if not isinstance(payload, dict):
        raise TrainingError(f"{invalid_code}:{path}")
    return cast(dict[str, object], payload)


def _manifest_record(run_dir: Path, artifacts: dict[str, object]) -> PredictionsRecord | None:
    """The prediction-neutralization record the run's OWN manifest names (`artifacts.prediction_neutralization`,
    written with the predictions by training and never by scoring), read once: its logical spelling, the file it
    reached, the digest of those record bytes and the output predictions sha256 they record. None when the manifest
    names no record, or the named record cannot be located, read or parsed into a producer digest (the caller refuses
    that once the receipt itself is decided: a named record is never silently dropped)."""
    record = artifacts.get("prediction_neutralization")
    if not isinstance(record, str) or not record.strip():
        return None
    try:
        spelling, path = recorded_store_selection(record, store_root=run_dir.parent.parent, relative_to=run_dir)
        data = path.read_bytes()
        payload = json.loads(data)
    except (RecordedPathAmbiguousError, OSError, ValueError):
        return None
    digest = _as_mapping(_as_mapping(payload).get("predictions")).get("sha256")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        return None
    return PredictionsRecord(spelling, path, hashlib.sha256(data).hexdigest(), digest)


def _resolve_predictions_path(
    run_dir: Path,
    run_manifest: dict[str, object],
    resolved: dict[str, object],
) -> tuple[Path, Path, PredictionsRecord | None]:
    """`(spelling, selection, record)` of the run's predictions: the receipt's own logical name today (symlinks
    kept), the file it names (recorded_store_selection) and the manifest-named neutralization record that carries the
    deciding predictions digest through acquisition (None when the manifest names none). A manifest that names a
    record which cannot be read as one is refused rather than scored without it."""
    artifacts = _as_mapping(run_manifest.get("artifacts"))
    record = _manifest_record(run_dir, artifacts)
    selection = _receipt_selection(run_dir, artifacts, resolved, record)
    if "prediction_neutralization" in artifacts and record is None:
        named = artifacts["prediction_neutralization"]
        raise TrainingError(f"training_score_prediction_neutralization_invalid:{named}")
    return (*selection, record)


def _receipt_selection(
    run_dir: Path, artifacts: dict[str, object], resolved: dict[str, object], record: PredictionsRecord | None
) -> tuple[Path, Path]:
    predictions_rel = artifacts.get("predictions")
    if isinstance(predictions_rel, str) and predictions_rel.strip():
        # A receipt with several possible store/run boundaries is decided only by evidence bound to this manifest
        # (the predictions digest its neutralization record carries). A scoring record (results.json output) is a
        # mutable latest output and decides nothing; without manifest evidence the receipt is refused before
        # anything is read.
        try:
            return recorded_store_selection(
                predictions_rel,
                store_root=run_dir.parent.parent,
                relative_to=run_dir,
                content_sha256=record.predictions_sha256 if record is not None else None,
            )
        except RecordedPathAmbiguousError as exc:
            raise TrainingError(f"training_score_predictions_path_ambiguous:{predictions_rel}") from exc

    predictions_dir = run_dir / "artifacts" / "predictions"
    parquet_files = sorted(predictions_dir.glob("*.parquet"))
    if len(parquet_files) == 1:
        return parquet_files[0], parquet_files[0].resolve()

    output = _as_mapping(resolved.get("output"))
    predictions_name = output.get("predictions_name")
    if isinstance(predictions_name, str) and predictions_name.strip():
        candidate = predictions_dir / f"{predictions_name}.parquet"
        if candidate.exists():
            return candidate, candidate.resolve()

    raise TrainingError(f"training_score_predictions_path_missing:{run_dir}")


def _receipt_relative(run_dir: Path, spelling: Path | None, selection: Path) -> Path:
    """The run-relative receipt a rescore persists: the receipt's own name when it lies in the run directory (an
    alias keeps its name), else the selected file's (as before)."""
    if spelling is not None and spelling.is_relative_to(run_dir):
        return spelling.relative_to(run_dir)
    return selection.relative_to(run_dir)


def _metrics_payload_from_summaries(
    summaries: dict[str, pd.DataFrame],
) -> dict[str, object]:
    payload: dict[str, object] = {}
    for metric_name, summary in summaries.items():
        if "prediction" in summary.index:
            payload[metric_name] = summary.loc["prediction"].to_dict()
            continue
        if len(summary.index) != 1:
            raise TrainingError(f"training_score_metric_row_missing_prediction:{metric_name}")
        payload[metric_name] = summary.iloc[0].to_dict()
    return payload


def _updated_scoring_payload(
    *,
    existing_payload: dict[str, object],
    requested_stage: CanonicalScoringStage,
    refreshed_stages: tuple[str, ...],
    manifest_payload: dict[str, object],
    stage_metadata: dict[str, object],
) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "succeeded",
        "requested_stage": requested_stage,
        "refreshed_stages": list(refreshed_stages),
    }
    if requested_stage == "fnc" and existing_payload:
        # An FNC-only backfill must not report deferred or failed core scoring as completed.
        previous_refreshed = existing_payload.get("refreshed_stages")
        payload = {
            **{key: value for key, value in existing_payload.items() if key != "fnc"},
            "refreshed_stages": sorted(
                {str(stage) for stage in (previous_refreshed if isinstance(previous_refreshed, list) else [])}
                | set(refreshed_stages)
            ),
        }
    fnc_state = _as_mapping(manifest_payload.get("fnc")) or _as_mapping(existing_payload.get("fnc"))
    if fnc_state:
        payload["fnc"] = {key: fnc_state[key] for key in ("status", "reason") if key in fnc_state}
    policy = existing_payload.get("policy")
    if isinstance(policy, str):
        payload["policy"] = policy
    refreshed_stage_files = _as_mapping(manifest_payload.get("refreshed_stage_files"))
    emitted = list(_as_mapping(manifest_payload.get("chart_files"))) + list(
        _as_mapping(manifest_payload.get("stage_files"))
    )
    omissions = _as_mapping(_as_mapping(manifest_payload.get("stages")).get("omissions")) or stage_metadata.get(
        "omissions"
    )
    if isinstance(emitted, list):
        payload["emitted_stage_files"] = _ordered_emitted_stage_files(emitted)
    elif refreshed_stage_files:
        payload["emitted_stage_files"] = _ordered_emitted_stage_files(refreshed_stage_files.keys())
    if isinstance(omissions, dict):
        payload["omissions"] = {str(key): str(value) for key, value in omissions.items()}
    return payload


def _as_mapping(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return {}


def _refresh_persisted_artifacts_provenance(
    *,
    score_provenance: dict[str, object],
    persisted_scoring: object,
) -> dict[str, object]:
    if not hasattr(persisted_scoring, "manifest_path") or not hasattr(persisted_scoring, "manifest_relative"):
        return {}
    manifest_path = cast(Path, getattr(persisted_scoring, "manifest_path"))
    manifest_relative = cast(Path, getattr(persisted_scoring, "manifest_relative"))
    try:
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(manifest_payload, dict):
        return {}
    chart_files = _as_mapping(manifest_payload.get("chart_files"))
    stage_files = _as_mapping(manifest_payload.get("stage_files"))
    refreshed = manifest_payload.get("refreshed_canonical_stages")
    refreshed_stages = [str(value) for value in refreshed] if isinstance(refreshed, list) else []
    score_provenance["artifacts"] = {
        "scoring_manifest": str(manifest_relative),
        "charts": sorted(chart_files.keys()),
        "stage_files": sorted(stage_files.keys()),
        "requested_stage": manifest_payload.get("requested_stage"),
        "refreshed_canonical_stages": refreshed_stages,
    }
    return manifest_payload


def _optional_path(value: object) -> str | Path | None:
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        return value
    raise TrainingConfigError("training_config_path_value_invalid")


def _ordered_emitted_stage_files(values: object) -> list[str]:
    if not isinstance(values, list) and not hasattr(values, "__iter__"):
        return []
    resolved = [str(value) for value in values]
    remaining = set(resolved)
    ordered: list[str] = []
    for item in _EMITTED_STAGE_FILE_ORDER:
        if item in remaining:
            ordered.append(item)
            remaining.remove(item)
    ordered.extend(sorted(remaining))
    return ordered


def _coerce_required_str(*, value: object, error_code: str) -> str:
    if isinstance(value, str):
        candidate = value.strip()
        if candidate:
            return candidate
    raise TrainingError(error_code)
