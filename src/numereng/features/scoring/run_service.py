"""Score persisted predictions against canonical and frozen research populations.

USAGE:
    score_run(run_id="example-run", store_root=".numereng")
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import cast

import pandas as pd

from numereng.features import holdout
from numereng.features.holdout import EraFilter
from numereng.features.scoring.metrics import filter_common_benchmark_rows
from numereng.features.scoring.models import (
    CanonicalScoringStage,
    PostTrainingScoringRequest,
)
from numereng.features.scoring.service import run_scoring
from numereng.features.store import StoreError, index_run, resolve_store_root
from numereng.features.training.client import TrainingDataClient, create_training_data_client
from numereng.features.training.errors import TrainingConfigError, TrainingError
from numereng.features.training.models import ScoreRunResult
from numereng.features.training.repo import (
    DEFAULT_DATASETS_DIR,
    resolve_data_version_root,
    resolve_metrics_path,
    resolve_output_locations,
    resolve_run_manifest_path,
    resolve_score_provenance_path,
    save_metrics,
    save_results,
    save_run_manifest,
    save_score_provenance,
    save_scoring_artifacts,
)
from numereng.features.training.run_log import log_error, log_info, resolve_run_log_path
from numereng.features.training.service import (
    attach_baseline_predictions_frame,
    build_results_benchmark_payload,
    resolve_benchmark_source,
    resolve_model_baseline_identity,
)

_SAFE_ID = re.compile(r"^[\w\-.]+$")
_DEFAULT_DATASET_VARIANT = "non_downsampled"
_DEFAULT_DATASET_SCOPE = "train_plus_validation"
_EMITTED_STAGE_FILE_ORDER = (
    "run_metric_series",
    "post_fold_per_era",
    "post_fold_snapshots",
    "post_training_core_summary",
    "post_training_full_summary",
)


def score_run(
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
    _assert_frozen_model_baseline_identity(store_root=root, run_manifest=run_manifest, resolved=resolved)
    results_path = run_dir / "results.json"
    results = _load_required_json_mapping(
        results_path,
        missing_code="training_score_run_results_not_found",
        invalid_code="training_score_run_results_invalid",
    )

    era_filter = _resolve_loop_visible_era_filter(store_root=root, run_manifest=run_manifest)
    request, predictions_path = _build_scoring_request(
        run_dir=run_dir,
        safe_run_id=safe_run_id,
        run_manifest=run_manifest,
        resolved=resolved,
        stage=stage,
        era_filter=era_filter,
    )
    _assert_frozen_benchmark_identity(store_root=root, run_manifest=run_manifest, request=request)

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
    except Exception as exc:
        log_error(run_log_path, event="run_scoring_failed", message=str(exc))
        raise

    metrics_payload = _metrics_payload_from_summaries(
        scoring_result.summaries,
    )
    metrics_path = resolve_metrics_path(run_dir)
    score_provenance_path = resolve_score_provenance_path(run_dir)
    score_provenance_relative = score_provenance_path.relative_to(run_dir)
    predictions_relative = predictions_path.relative_to(run_dir)
    scoring_dir = run_dir / "artifacts" / "scoring"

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


def score_run_eras(
    *,
    run_id: str,
    era_filter: EraFilter,
    store_root: str | Path = ".numereng",
    stage: CanonicalScoringStage = "all",
    client: TrainingDataClient | None = None,
) -> dict[str, object]:
    """Score one persisted run over an explicit era filter WITHOUT persisting artifacts.

    Used for the one-time closeout holdout opening: it reuses the canonical scoring
    machinery restricted to the holdout eras and returns the metrics payload, leaving
    the run's own metrics.json / provenance untouched.
    """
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
    experiment_id = run_manifest.get("experiment_id")
    if isinstance(experiment_id, str):
        evaluation = holdout.resolve_evaluation_identity(store_root=root, experiment_id=experiment_id)
        if evaluation is not None:
            era_filter = _common_evaluation_filter(evaluation, eras_override=era_filter.eras)
    resolved = _load_required_json_mapping(
        run_dir / "resolved.json",
        missing_code="training_score_run_resolved_not_found",
        invalid_code="training_score_run_resolved_invalid",
    )
    _assert_frozen_model_baseline_identity(store_root=root, run_manifest=run_manifest, resolved=resolved)
    request, _ = _build_scoring_request(
        run_dir=run_dir,
        safe_run_id=safe_run_id,
        run_manifest=run_manifest,
        resolved=resolved,
        stage=stage,
        era_filter=era_filter,
    )
    _assert_frozen_benchmark_identity(store_root=root, run_manifest=run_manifest, request=request)
    scoring_result = run_scoring(request=request, client=client or create_training_data_client())
    return _metrics_payload_from_summaries(scoring_result.summaries)


def _build_scoring_request(
    *,
    run_dir: Path,
    safe_run_id: str,
    run_manifest: dict[str, object],
    resolved: dict[str, object],
    stage: CanonicalScoringStage,
    era_filter: EraFilter | None,
) -> tuple[PostTrainingScoringRequest, Path]:
    predictions_path = _resolve_predictions_path(run_dir, run_manifest, resolved)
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
        benchmark_source=resolve_benchmark_source(data_config=data_config, data_root=DEFAULT_DATASETS_DIR),
        meta_model_col=str(data_config.get("meta_model_col", "numerai_meta_model")),
        meta_model_data_path=_optional_path(data_config.get("meta_model_data_path")),
        era_col=str(data_config.get("era_col", "era")),
        id_col=str(data_config.get("id_col", "id")),
        data_root=DEFAULT_DATASETS_DIR,
        stage=stage,
        era_filter=era_filter,
    )
    return request, predictions_path


def _resolve_loop_visible_era_filter(*, store_root: Path, run_manifest: dict[str, object]) -> EraFilter | None:
    """Return the holdout exclusion filter for a run's experiment, or None when unset.

    Loop-visible scoring (both `run score` and `experiment score-round`) must never
    see the frozen holdout, so the exclusion is resolved from the experiment manifest
    rather than being passed by the caller. It is not LLM-mutable.
    """
    experiment_id = run_manifest.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        return None
    evaluation = holdout.resolve_evaluation_identity(store_root=store_root, experiment_id=experiment_id)
    if evaluation is not None:
        spec = holdout.resolve_active_spec(store_root=store_root, experiment_id=experiment_id)
        if spec is not None and spec.is_frozen:
            search_eras = evaluation.get("search_eras")
            excluded = set(spec.holdout_eras or ()) | set(spec.gap_eras or ())
            if not isinstance(search_eras, list) or set(search_eras) & excluded:
                raise TrainingError("training_score_evaluation_holdout_overlap")
        return _common_evaluation_filter(evaluation)
    spec = holdout.resolve_active_spec(store_root=store_root, experiment_id=experiment_id)
    return holdout.exclusion_filter(spec) if spec is not None and spec.is_frozen else None


def _common_evaluation_filter(
    evaluation: dict[str, object], *, eras_override: frozenset[str] | None = None
) -> EraFilter:
    """Rebuild and verify the frozen common row population from bounded label columns."""
    import pyarrow.parquet as pq

    data_version = str(evaluation.get("data_version") or "")
    dataset_variant = str(evaluation.get("dataset_variant") or "non_downsampled")
    filenames = evaluation.get("dataset_files")
    targets = evaluation.get("admitted_targets")
    search_eras = evaluation.get("search_eras")
    fingerprints = evaluation.get("dataset_fingerprints")
    era_col = str(evaluation.get("era_col") or "era")
    id_col = str(evaluation.get("id_col") or "id")
    if (
        not isinstance(filenames, list)
        or not isinstance(targets, list)
        or not isinstance(search_eras, list)
        or not search_eras
    ):
        raise TrainingError("training_score_evaluation_identity_invalid")
    version_root = resolve_data_version_root(
        data_root=DEFAULT_DATASETS_DIR, data_version=data_version, dataset_variant=dataset_variant
    )
    frames: list[pd.DataFrame] = []
    for filename in filenames:
        path = version_root / str(filename)
        expected = fingerprints.get(str(filename)) if isinstance(fingerprints, dict) else None
        if not path.is_file() or not isinstance(expected, str) or _file_sha256(path) != expected:
            raise TrainingError(f"training_score_evaluation_dataset_identity_mismatch:{filename}")
        # Match startup: pandas index metadata must not remove the physical id column.
        columns = [era_col, id_col, *[str(target) for target in targets]]
        frames.append(pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True))
    common = pd.concat(frames, ignore_index=True).dropna(subset=[str(target) for target in targets])
    model_source = evaluation.get("model_baseline_source")
    if isinstance(model_source, dict):
        if resolve_model_baseline_identity(model_source) != evaluation.get("model_baseline"):
            raise TrainingError("training_score_model_baseline_identity_mismatch")
        _, baselines_dir, _, _, _ = resolve_output_locations(model_source, None, "research_identity")
        model_config = _as_mapping(model_source.get("model"))
        attachment = attach_baseline_predictions_frame(
            common,
            baseline_spec=_as_mapping(model_config.get("baseline")),
            era_col=era_col,
            id_col=id_col,
            baselines_dir=baselines_dir,
        )
        common = attachment.frame
    population_eras = evaluation.get("population_eras")
    if not isinstance(population_eras, list):
        raise TrainingError("training_score_evaluation_identity_invalid")
    coverage = evaluation.get("benchmark_coverage")
    excluded_eras = coverage.get("excluded_eras", []) if isinstance(coverage, dict) else []
    label_eras = {str(era) for era in population_eras} | {str(era) for era in excluded_eras}
    common = common[common[era_col].astype(str).isin(label_eras)]
    source = resolve_benchmark_source(
        data_config={"benchmark_source": evaluation.get("benchmark_source")}, data_root=DEFAULT_DATASETS_DIR
    )
    benchmark = evaluation.get("benchmark")
    if (
        not isinstance(benchmark, dict)
        or not source.predictions_path.is_file()
        or _file_sha256(source.predictions_path) != benchmark.get("predictions_sha256")
    ):
        raise TrainingError("training_score_benchmark_identity_mismatch")
    common, actual_coverage = filter_common_benchmark_rows(
        common, source=source, era_col=era_col, id_col=id_col, data_root=DEFAULT_DATASETS_DIR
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
    eras = eras_override or frozenset(str(era) for era in search_eras)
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


def _assert_frozen_model_baseline_identity(
    *, store_root: Path, run_manifest: dict[str, object], resolved: dict[str, object]
) -> None:
    """Keep deferred scoring and closeout tied to the frozen model baseline input."""
    experiment_id = run_manifest.get("experiment_id")
    if not isinstance(experiment_id, str):
        return
    evaluation = holdout.resolve_evaluation_identity(store_root=store_root, experiment_id=experiment_id)
    if evaluation is None:
        return
    try:
        actual = resolve_model_baseline_identity(resolved)
    except TrainingError as exc:
        raise TrainingError(f"training_score_model_baseline_invalid:{exc}") from exc
    if actual != evaluation.get("model_baseline"):
        raise TrainingError("training_score_model_baseline_identity_mismatch")


def _assert_frozen_benchmark_identity(
    *, store_root: Path, run_manifest: dict[str, object], request: PostTrainingScoringRequest
) -> None:
    experiment_id = run_manifest.get("experiment_id")
    if not isinstance(experiment_id, str):
        return
    evaluation = holdout.resolve_evaluation_identity(store_root=store_root, experiment_id=experiment_id)
    benchmark = evaluation.get("benchmark") if isinstance(evaluation, dict) else None
    if not isinstance(benchmark, dict):
        return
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


def _resolve_predictions_path(
    run_dir: Path,
    run_manifest: dict[str, object],
    resolved: dict[str, object],
) -> Path:
    artifacts = _as_mapping(run_manifest.get("artifacts"))
    predictions_rel = artifacts.get("predictions")
    if isinstance(predictions_rel, str) and predictions_rel.strip():
        return (run_dir / predictions_rel).resolve()

    predictions_dir = run_dir / "artifacts" / "predictions"
    parquet_files = sorted(predictions_dir.glob("*.parquet"))
    if len(parquet_files) == 1:
        return parquet_files[0].resolve()

    output = _as_mapping(resolved.get("output"))
    predictions_name = output.get("predictions_name")
    if isinstance(predictions_name, str) and predictions_name.strip():
        candidate = predictions_dir / f"{predictions_name}.parquet"
        if candidate.exists():
            return candidate.resolve()

    raise TrainingError(f"training_score_predictions_path_missing:{run_dir}")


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
    policy = existing_payload.get("policy")
    if isinstance(policy, str):
        payload["policy"] = policy
    refreshed_stage_files = _as_mapping(manifest_payload.get("refreshed_stage_files"))
    emitted = refreshed_stage_files.keys() if refreshed_stage_files else stage_metadata.get("emitted")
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


def _resolve_scoring_target_cols(*, data_config: dict[str, object], target_col: str) -> tuple[str, ...]:
    raw = data_config.get("scoring_targets")
    if raw is None:
        return tuple(_dedupe_preserve_order([target_col, "target_ender_20"]))
    if not isinstance(raw, list) or not raw:
        raise TrainingConfigError("training_scoring_targets_invalid")
    resolved = [str(item).strip() for item in raw]
    if any(not item for item in resolved):
        raise TrainingConfigError("training_scoring_targets_invalid")
    return tuple(_dedupe_preserve_order(resolved))


def _scoring_targets_explicit(*, data_config: dict[str, object]) -> bool:
    return data_config.get("scoring_targets") is not None


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered
