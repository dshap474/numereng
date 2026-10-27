"""Decision-to-config boundary: allowlist, caps, dedup and frozen evaluation.

USAGE:
    catalog = resolve_research_catalog(config, evaluation_target="target_ender_60")
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from numereng.agentic_research.engine import memory
from numereng.agentic_research.engine import types as ar_types
from numereng.config.datasets import UNITY_PRIMARY_METRIC, is_unity, scoring_contract
from numereng.config.training import TrainingConfig, load_training_config_json
from numereng.config.training.contracts import DataConfig
from numereng.features import holdout
from numereng.features.experiments import (
    ExperimentError,
    ExperimentRecord,
    ExperimentTrainResult,
    link_run_to_experiment,
)
from numereng.features.scoring.metrics import (
    DEFAULT_PAYOUT_TARGET_COL,
    _target_metric_alias,
    filter_common_benchmark_rows,
)
from numereng.features.scoring.unity import UNITY_TARGET, unity_benchmark_paths
from numereng.features.scoring.unity_population import filter_unity_benchmark_dates
from numereng.features.training.cv import era_cv_splits
from numereng.features.training.errors import TrainingError, TrainingModelError
from numereng.features.training.model_factory import resolve_research_seed_param, validate_research_model_params
from numereng.features.training.repo import (
    DEFAULT_DATASETS_DIR,
    resolve_data_version_root,
    resolve_output_locations,
    resolve_run_manifest_path,
    resolve_variant_dataset_filename,
)
from numereng.features.training.run_store import compute_config_hash, compute_run_hash, run_id_from_hash
from numereng.features.training.service import (
    attach_baseline_predictions_frame,
    resolve_benchmark_source,
    resolve_model_baseline_identity,
)
from numereng.features.training.strategies.core.config import default_embargo_for_horizon, infer_target_horizon
from numereng.features.training.strategies.core.dispatch import resolve_training_engine

# Global ceiling on what an experiment may let the model mutate; each manifest narrows it further.
# Deliberately absent: `data.dataset_variant` (never mix downsampled and full-data metrics) and the
# whole `training.engine.*` block — the evaluator's profile, window, and embargo are frozen by the
# seed config so no round can move the goalposts it is scored against.
ALLOWED_CHANGE_PATHS = ("data.feature_set", "data.target_col", "model.params.*")
GENERATED_CONFIG_PREFIX = "config_"
_SCORING_FROZEN_PREFIXES = ("scoring", "validation", "evaluation")
_TRAIN_RUN_DIR_NOT_FRESH_PREFIX = "training_run_dir_not_fresh:"
PROGRAM_FROZEN_PATHS = (
    "data.scoring_targets",
    "data.target_horizon",
    "data.embargo_eras",
    "data.benchmark_source",
    "data.dataset_variant",
    "data.dataset_scope",
    "training.engine",
    "training.engine.profile",
    "training.post_training_scoring",
    "model.type",
    "model.module_path",
    "model.device",
    "model.x_groups",
    "model.data_needed",
    "model.target_transform",
    "output",
)
_TARGET_PREFIX = "target"


def materialize_config(
    *, experiment: ExperimentRecord, round_label: str, decision: ar_types.ResearchDecision, seed: int | None = None
) -> Path:
    config_dir = memory.configs_dir(experiment)
    parent_path = _contained_config_path(config_dir, str(decision.parent_config))
    if not parent_path.is_file():
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_parent_config_not_found:{decision.parent_config}"
        )
    payload = load_training_config_json(parent_path)
    baseline_model = deepcopy(payload.get("model"))
    allowed_paths = program_allowed_paths(experiment)
    value_caps = program_value_caps(experiment)
    seed_path = seed_change_path(experiment)
    if seed is not None and not _matches_any_path(seed_path, allowed_paths):
        raise ar_types.AgenticResearchValidationError(f"agentic_research_seeds_path_not_allowed:{seed_path}")
    for change in decision.changes:
        if not _matches_any_path(change.path, allowed_paths):
            raise ar_types.AgenticResearchValidationError(f"agentic_research_change_path_not_allowed:{change.path}")
        if change.path in value_caps and change.value is not None:
            if isinstance(change.value, bool) or not isinstance(change.value, (int, float)):
                raise ar_types.AgenticResearchValidationError(
                    f"agentic_research_change_value_not_numeric:{change.path}"
                )
            lo, hi = value_caps[change.path]
            if not lo <= float(change.value) <= hi:
                raise ar_types.AgenticResearchValidationError(f"agentic_research_change_value_out_of_cap:{change.path}")
        _assign_dotted(payload, change.path.split("."), deepcopy(change.value))
    if seed is not None:
        _assign_dotted(payload, seed_path.split("."), seed)
    if is_program_workflow(experiment):
        for change in decision.changes:
            frozen = _matches_any_path(change.path, PROGRAM_FROZEN_PATHS)
            if frozen or change.path.split(".")[0] in _SCORING_FROZEN_PREFIXES:
                raise ar_types.AgenticResearchValidationError(f"agentic_research_change_path_frozen:{change.path}")
        _apply_program_evaluation(payload, experiment)
        _assert_catalog_choice(payload, experiment)
        _assert_model_identity_and_param_keys(payload, baseline_model, seed_path=seed_path)
    _derive_target_horizon(payload)
    try:
        validated = TrainingConfig.model_validate(payload).model_dump(mode="python", exclude_none=True)
    except Exception as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_config_schema_invalid:{exc}") from exc
    if is_program_workflow(experiment):
        _validate_wrapper_params(validated)
    candidate_hash = compute_config_hash(validated)
    existing = existing_config_hashes(config_dir)
    if candidate_hash in existing and memory.journal_has_recorded_run(experiment, existing[candidate_hash]):
        raise ar_types.AgenticResearchDuplicateCandidate(f"agentic_research_candidate_duplicate:{candidate_hash[:12]}")
    path = config_dir / _round_config_filename(round_label, seed=seed)
    ar_types.write_json(path, validated)
    return path


def seed_change_path(experiment: ExperimentRecord) -> str:
    """Dotted path trio-seed injection writes to (manifest override for non-`random_state` models)."""
    raw = experiment.metadata.get(ar_types.SEED_PATH_METADATA_KEY)
    path = raw.strip() if isinstance(raw, str) else ""
    return path or ar_types.DEFAULT_SEED_PATH


def resolve_seed_path_from_config(payload: dict[str, object]) -> str:
    """Resolve the seed field from the selected config; fail if missing or ambiguous."""
    model = payload.get("model")
    if not isinstance(model, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_seed_path_unsupported")
    model_type = model.get("type")
    params = model.get("params")
    if not isinstance(model_type, str) or not isinstance(params, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_seed_path_unsupported")
    try:
        seed_name = resolve_research_seed_param(model_type, params, model)
    except TrainingModelError as exc:
        raise ar_types.AgenticResearchValidationError(str(exc)) from exc
    return f"model.params.{seed_name}"


def is_generated_config(name: str) -> bool:
    """True for harness-minted round configs (``config_NNN.json``), false for authored seeds."""
    return name.startswith(GENERATED_CONFIG_PREFIX)


def seed_config_paths(configs_dir: Path) -> list[Path]:
    """Authored seed configs (sorted), excluding anything the harness minted itself."""
    return [path for path in sorted(configs_dir.glob("*.json")) if not is_generated_config(path.name)]


def baseline_config(experiment: ExperimentRecord, round_label: str) -> Path:
    config_dir = memory.configs_dir(experiment)
    config_dir.mkdir(parents=True, exist_ok=True)
    source = pinned_baseline_path(experiment)
    if source is None:
        # Legacy: prefer an authored seed so a generated config_NNN.json cannot sort first.
        configs = seed_config_paths(config_dir) or sorted(config_dir.glob("*.json"))
        if not configs:
            raise ar_types.AgenticResearchValidationError(f"agentic_research_config_missing:{experiment.experiment_id}")
        source = configs[0]
    payload = load_training_config_json(source)
    if is_program_workflow(experiment):
        _apply_program_evaluation(payload, experiment)
        _derive_target_horizon(payload)
    path = config_dir / _round_config_filename(round_label)
    ar_types.write_json(path, payload)
    return path


def is_program_workflow(experiment: ExperimentRecord) -> bool:
    return experiment.metadata.get(ar_types.WORKFLOW_VERSION_METADATA_KEY) == ar_types.PROGRAM_WORKFLOW_VERSION


def pinned_baseline_path(experiment: ExperimentRecord) -> Path | None:
    name = experiment.metadata.get(ar_types.BASELINE_CONFIG_METADATA_KEY)
    if not isinstance(name, str) or not name.strip():
        return None
    path = _contained_config_path(memory.configs_dir(experiment), name.strip())
    if not path.is_file():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_baseline_config_missing:{name}")
    return path


def copy_baseline_config(*, experiment: ExperimentRecord, source: Path) -> Path:
    """Copy an existing training JSON into the experiment without modifying the source."""
    if not source.is_file():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_config_source_missing:{source}")
    if source.suffix.lower() != ".json":
        raise ar_types.AgenticResearchValidationError(f"agentic_research_config_source_not_json:{source}")
    payload = load_training_config_json(source)
    config_dir = memory.configs_dir(experiment)
    config_dir.mkdir(parents=True, exist_ok=True)
    source_hash = config_sha256(payload)
    destination = config_dir / source.name
    if destination.exists() and destination.resolve() != source.resolve():
        try:
            same_identity = config_sha256(load_training_config_json(destination)) == source_hash
        except Exception:
            same_identity = False
        if not same_identity:
            destination = config_dir / f"baseline_{source_hash[:12]}.json"
    if destination.resolve() != source.resolve():
        if destination.exists():
            try:
                same_identity = config_sha256(load_training_config_json(destination)) == source_hash
            except Exception as exc:
                raise ar_types.AgenticResearchValidationError(
                    f"agentic_research_baseline_destination_conflict:{destination.name}"
                ) from exc
            if not same_identity:
                raise ar_types.AgenticResearchValidationError(
                    f"agentic_research_baseline_destination_conflict:{destination.name}"
                )
        else:
            ar_types.write_json(destination, payload)
    return destination


def config_sha256(payload: dict[str, object]) -> str:
    """Stable content identity for a validated training configuration."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _contained_config_path(config_dir: Path, name: str) -> Path:
    """Resolve one experiment config name without allowing traversal or external files."""
    if not name.strip():
        raise ar_types.AgenticResearchValidationError("agentic_research_config_name_invalid")
    root = config_dir.resolve()
    candidate = (root / name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_config_outside_experiment:{name}") from exc
    if candidate.parent != root or candidate.suffix.lower() != ".json":
        raise ar_types.AgenticResearchValidationError(f"agentic_research_config_name_invalid:{name}")
    return candidate


def reuse_finished_run_on_hash_collision(
    *, root: Path, experiment: ExperimentRecord, exc: TrainingError, index_run: Callable[..., object]
) -> ExperimentTrainResult | None:
    msg = str(exc)
    if not msg.startswith(_TRAIN_RUN_DIR_NOT_FRESH_PREFIX):
        return None
    parts = msg.split(":")
    if len(parts) < 3:
        return None
    run_id = parts[1]
    run_dir = root / "runs" / run_id
    try:
        run_manifest = json.loads(resolve_run_manifest_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if run_manifest.get("status") != "FINISHED":
        return None
    source_experiment_id = run_manifest.get("experiment_id")
    if source_experiment_id != experiment.experiment_id:
        raise ar_types.AgenticResearchValidationError(
            "agentic_research_stale_run_reuse_blocked:"
            f"{run_id}:source_experiment={source_experiment_id or 'unknown'}:"
            f"current_experiment={experiment.experiment_id}"
        )
    output = run_manifest.get("output")
    predictions_name = output.get("predictions_name") if isinstance(output, dict) else None
    if not isinstance(predictions_name, str) or not predictions_name:
        predictions_name = "predictions"
    link_reused_run_to_experiment(root=root, experiment=experiment, run_id=run_id)
    try:
        index_run(store_root=root, run_id=run_id)
    except Exception:
        pass
    return ExperimentTrainResult(
        experiment_id=experiment.experiment_id,
        run_id=run_id,
        predictions_path=run_dir / "artifacts" / "predictions" / f"{predictions_name}.parquet",
        results_path=run_dir / "results.json",
    )


def link_reused_run_to_experiment(*, root: Path, experiment: ExperimentRecord, run_id: str) -> None:
    """Link a reused run through the canonical service path so the store index stays in sync.

    Kept tolerant of an unreadable/missing manifest: reuse is an optimization, not the round.
    """
    try:
        link_run_to_experiment(root=root, manifest_path=experiment.manifest_path, run_id=run_id)
    except ExperimentError:
        return


def record_round_config_in_run_plan(*, experiment: ExperimentRecord, round_label: str, config_path: Path) -> None:
    path = experiment.manifest_path.parent / "run_plan.csv"
    rows: list[dict[str, str]] = []
    fieldnames: list[str] = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = [{key: value or "" for key, value in row.items()} for row in reader]
    fieldnames.extend(field for field in ar_types.RUN_PLAN_FIELDS if field not in fieldnames)
    if any(
        row.get("round", "").strip() == round_label and Path(row.get("config_path", "")).stem == config_path.stem
        for row in rows
    ):
        return
    rows.append(
        {
            **{field: "" for field in fieldnames},
            "plan_index": str(
                max(
                    (int(row.get("plan_index", "")) for row in rows if row.get("plan_index", "").isdigit()),
                    default=len(rows),
                )
                + 1
            ),
            "round": round_label,
            "config_path": _relative_to_experiment(experiment, config_path),
            "score_stage_default": ar_types.SCORING_STAGE,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def intended_run_id(config_path: Path) -> str:
    """Resolve the deterministic run id the normal research training call will own."""
    payload = load_training_config_json(config_path)
    data = payload.get("data")
    model = payload.get("model")
    training = payload.get("training")
    if not isinstance(data, dict) or not isinstance(model, dict) or not isinstance(training, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_config_identity_invalid")
    plan = resolve_training_engine(training_config=training, data_config=data)
    run_hash = compute_run_hash(
        config=payload,
        data_version=str(data.get("data_version") or "v5.3"),
        feature_set=str(data.get("feature_set") or "small"),
        target_col=str(data.get("target_col") or "target"),
        model_type=str(model.get("type") or "LGBMRegressor"),
        engine_mode=plan.mode,
        engine_settings=plan.resolved_config,
    )
    return run_id_from_hash(run_hash)


def assert_scoring_paths_frozen(experiment: ExperimentRecord) -> None:
    raw = experiment.metadata.get(ar_types.ALLOWED_PATHS_METADATA_KEY)
    if not isinstance(raw, list):
        return
    for item in raw:
        if isinstance(item, str) and item.strip().split(".")[0] in _SCORING_FROZEN_PREFIXES:
            raise ar_types.AgenticResearchValidationError(f"agentic_research_scoring_path_frozen:{item.strip()}")


def program_allowed_paths(experiment: ExperimentRecord) -> tuple[str, ...]:
    raw = experiment.metadata.get(ar_types.ALLOWED_PATHS_METADATA_KEY)
    if not isinstance(raw, list):
        return ALLOWED_CHANGE_PATHS
    narrowed: list[str] = []
    for item in raw:
        entry = item.strip() if isinstance(item, str) else item
        if not isinstance(entry, str) or not entry or not _matches_any_path(entry, ALLOWED_CHANGE_PATHS):
            raise ar_types.AgenticResearchValidationError(f"agentic_research_allowed_path_invalid:{entry!r}")
        narrowed.append(entry)
    if not narrowed:
        raise ar_types.AgenticResearchValidationError("agentic_research_allowed_paths_empty")
    return tuple(narrowed)


def program_value_caps(experiment: ExperimentRecord) -> dict[str, tuple[float, float]]:
    raw = experiment.metadata.get(ar_types.VALUE_CAPS_METADATA_KEY)
    if not isinstance(raw, dict):
        return {}
    caps: dict[str, tuple[float, float]] = {}
    for key, bounds in raw.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(bounds, list) or len(bounds) != 2:
            continue
        lo, hi = bounds
        if (
            not isinstance(lo, bool)
            and not isinstance(hi, bool)
            and isinstance(lo, (int, float))
            and isinstance(hi, (int, float))
        ):
            caps[key.strip()] = (float(lo), float(hi))
    return caps


def existing_config_hashes(config_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(config_dir.glob("*.json")):
        try:
            hashes[compute_config_hash(load_training_config_json(path))] = path.name
        except Exception:
            continue
    return hashes


def _assign_dotted(payload: dict[str, object], parts: list[str], value: object) -> None:
    cursor = payload
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            raise ar_types.AgenticResearchValidationError(
                f"agentic_research_change_target_not_mapping:{'.'.join(parts)}"
            )
        cursor = child
    cursor[parts[-1]] = value


def _matches_any_path(path: str, allowed: tuple[str, ...]) -> bool:
    return any(path == entry or entry.endswith(".*") and path.startswith(entry[:-1]) for entry in allowed)


def _round_config_filename(round_label: str, *, seed: int | None = None) -> str:
    suffix = round_label.removeprefix("r")
    stem = f"{GENERATED_CONFIG_PREFIX}{suffix}" if suffix.isdigit() else f"{round_label}_config"
    return f"{stem}_s{seed}.json" if seed is not None else f"{stem}.json"


def _relative_to_experiment(experiment: ExperimentRecord, path: Path) -> str:
    try:
        return str(path.relative_to(experiment.manifest_path.parent))
    except ValueError:
        return str(path)


def evaluation_identity(experiment: ExperimentRecord) -> dict[str, object]:
    raw = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    if not isinstance(raw, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_evaluation_identity_missing")
    return raw


def contribution_metric_path(metric: str, target: str) -> str:
    """Resolve an existing scorer metric without changing the global payout target."""
    suffix = "" if target == DEFAULT_PAYOUT_TARGET_COL else f"_{_target_metric_alias(target)}"
    return f"{metric}{suffix}.mean"


def resolve_research_catalog(
    payload: dict[str, object],
    *,
    data_root: Path | None = None,
    evaluation_target: str | None = None,
    frozen_primary_metric: str | None = None,
) -> dict[str, object]:
    """Resolve the finite catalog and one common, content-addressed ranking population."""
    seed_path = resolve_seed_path_from_config(payload)
    _validate_wrapper_params(payload)
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_data_config_missing")
    data_version = str(data.get("data_version") or "")
    unity = is_unity(data_version)
    if unity:
        data = DataConfig.model_validate(data).model_dump(exclude_none=True)
        payload = {**payload, "data": data}
        if evaluation_target not in (None, UNITY_TARGET):
            raise ar_types.AgenticResearchValidationError("agentic_research_unity_evaluation_requires_jupiter60")
    dataset_variant = str(data.get("dataset_variant") or "non_downsampled")
    era_col = str(data.get("era_col") or "era")
    root = data_root or DEFAULT_DATASETS_DIR
    training = payload.get("training")
    if not isinstance(training, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_training_config_missing")
    try:
        engine_plan = resolve_training_engine(training_config=training, data_config=data)
    except Exception as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_split_policy_invalid:{exc}") from exc
    if engine_plan.mode != "purged_walk_forward":
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_profile_unsupported:{engine_plan.mode}:requires_purged_walk_forward"
        )
    dataset_scope = "train_plus_validation"
    version_root = resolve_data_version_root(data_root=root, data_version=data_version, dataset_variant=dataset_variant)
    features_name = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="features.json")
    features_path = version_root / features_name
    if not features_path.is_file():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_feature_catalog_missing:{features_path}")
    try:
        features_payload = json.loads(features_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_feature_catalog_invalid:{features_path}"
        ) from exc
    feature_sets = features_payload.get("feature_sets")
    if not isinstance(feature_sets, dict) or not feature_sets:
        raise ar_types.AgenticResearchValidationError("agentic_research_feature_sets_empty")
    parquet_paths = _evaluation_parquet_paths(version_root, dataset_variant)
    if not parquet_paths:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_catalog_missing:{version_root}")
    columns = sorted(set.intersection(*(set(_parquet_column_names(path)) for path in parquet_paths)))
    named_feature_sets: list[str] = []
    feature_exclusions: list[dict[str, object]] = []
    for name, feature_names in sorted(feature_sets.items()):
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(feature_names, list)
            or not feature_names
            or any(not isinstance(feature, str) or not feature.startswith("feature_") for feature in feature_names)
        ):
            raise ar_types.AgenticResearchValidationError(f"agentic_research_feature_set_invalid:{name}")
        missing = sorted(set(feature_names) - set(columns))
        if missing:
            feature_exclusions.append({"feature_set": name, "reason": "columns_missing", "columns": missing})
        else:
            named_feature_sets.append(name)
    if not named_feature_sets:
        raise ar_types.AgenticResearchValidationError("agentic_research_feature_sets_unavailable")
    if data.get("feature_set") not in named_feature_sets:
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_feature_set_unavailable:{data.get('feature_set')}"
        )
    targets = [name for name in columns if name == "target" or name.startswith("target_")]
    if not targets:
        raise ar_types.AgenticResearchValidationError("agentic_research_targets_empty")
    payout = (
        evaluation_target if evaluation_target is not None else (UNITY_TARGET if unity else DEFAULT_PAYOUT_TARGET_COL)
    )
    if unity:
        targets = [target for target in targets if target != "target"]
    if payout not in columns and payout != "target":
        raise ar_types.AgenticResearchValidationError(f"agentic_research_payout_target_missing:{payout}")
    source_frame = _common_label_frame(
        parquet_paths, era_col=era_col, id_col=str(data.get("id_col") or "id"), targets=targets
    )
    horizons: dict[str, str] = {}
    exclusions: list[dict[str, object]] = []
    admitted: list[dict[str, object]] = []
    for target in targets:
        try:
            horizon = infer_target_horizon({**data, "target_col": target, "target_horizon": None})
        except Exception as exc:
            exclusions.append({"target": target, "reason": f"horizon_unresolved:{exc}"})
            continue
        if not bool(source_frame[target].notna().any()):
            exclusions.append({"target": target, "reason": "no_labeled_rows"})
            continue
        horizons[target] = horizon
        admitted.append({"target": target, "horizon": horizon})
    if not admitted:
        raise ar_types.AgenticResearchValidationError("agentic_research_no_admitted_targets")
    if payout not in horizons:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_evaluation_target_not_admitted:{payout}")
    if data.get("target_col") not in horizons:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_not_admitted:{data.get('target_col')}")
    required_embargo = max(default_embargo_for_horizon(item["horizon"]) for item in admitted)  # type: ignore[arg-type]
    common_horizon = max((str(item["horizon"]) for item in admitted), key=default_embargo_for_horizon)
    common_split_policy = {
        **engine_plan.resolved_config,
        "target_horizon": common_horizon,
        "embargo_eras": required_embargo,
    }
    admitted_targets = [str(item["target"]) for item in admitted]
    # Unity predicts every row of a date. Each training target filters only its
    # fitting labels; evaluation maturity is determined solely by Jupiter60.
    common = source_frame if unity else source_frame.dropna(subset=admitted_targets)
    common_eras = sorted({str(value) for value in common[era_col].tolist()}, key=_era_sort_key)
    if not common_eras:
        raise ar_types.AgenticResearchValidationError("agentic_research_evaluation_coverage_missing")
    cv_config = dict(engine_plan.cv_config)
    cv_config["embargo"] = required_embargo
    try:
        splits = era_cv_splits(
            common_eras,
            embargo=required_embargo,
            mode=str(cv_config.get("mode", "official_walkforward")),
            min_train_size=int(cv_config.get("min_train_size", 1)),
            chunk_size=int(cv_config.get("chunk_size", 156)),
        )
    except Exception as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_common_split_unavailable:{exc}") from exc
    try:
        model_baseline = resolve_model_baseline_identity(payload)
    except TrainingError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_model_baseline_invalid:{exc}") from exc
    model_baseline_source = None
    excluded_model_validation_eras: list[str] = []
    if model_baseline is not None:
        model = payload["model"]
        assert isinstance(model, dict)
        _, baselines_dir, _, _, _ = resolve_output_locations(payload, None, "research_identity")
        baseline_spec = dict(model["baseline"])
        model_baseline_source = {
            "model": {"x_groups": ["baseline"], "baseline": baseline_spec},
            "output": {"baselines_dir": str(baselines_dir)},
        }
        attachment = attach_baseline_predictions_frame(
            common,
            baseline_spec=baseline_spec,
            era_col=era_col,
            id_col=str(data.get("id_col") or "id"),
            baselines_dir=baselines_dir,
        )
        if unity:
            before = common.groupby(era_col).size()
            after = attachment.frame.groupby(era_col).size()
            if not after.eq(before.reindex(after.index)).all():
                raise ar_types.AgenticResearchValidationError("agentic_research_unity_partial_baseline_date")
        common = attachment.frame
        available_model_eras = set(common[era_col].astype(str))
        usable_splits = []
        for train_eras, validation_eras in splits:
            if available_model_eras.intersection(str(era) for era in train_eras):
                usable_splits.append((train_eras, validation_eras))
            else:
                excluded_model_validation_eras.extend(str(era) for era in validation_eras)
        splits = usable_splits
    evaluation_eras = sorted(
        {str(era) for _train_eras, validation_eras in splits for era in validation_eras}, key=_era_sort_key
    )
    if not evaluation_eras:
        raise ar_types.AgenticResearchValidationError("agentic_research_common_split_empty")
    common = common[common[era_col].astype(str).isin(evaluation_eras)]
    if unity:
        import numpy as np

        mature = np.isfinite(common[payout].to_numpy(dtype=float))
        mature_counts = common.loc[mature].groupby(era_col).size()
        common = common.loc[common[era_col].isin(mature_counts[mature_counts >= 2].index)]
    id_col = str(data.get("id_col") or "id")
    common_keys = holdout.prediction_row_keys(common, era_col=era_col, id_col=id_col)
    if len(common_keys) != len(set(common_keys)):
        raise ar_types.AgenticResearchValidationError("agentic_research_evaluation_population_duplicate_rows")
    del common_keys
    benchmark = _benchmark_identity(data=data, data_root=root)
    # Derive CV windows from label availability first; benchmark coverage only narrows scoring rows.
    try:
        source = resolve_benchmark_source(data_config=data, data_root=root)
        if unity:
            common, benchmark_coverage = filter_unity_benchmark_dates(
                common,
                paths=unity_benchmark_paths(version_root, source.predictions_path, source.pred_col),
                column=source.pred_col,
            )
        else:
            common, benchmark_coverage = filter_common_benchmark_rows(
                common, source=source, era_col=era_col, id_col=id_col, data_root=root
            )
    except TrainingError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_benchmark_coverage_invalid:{exc}") from exc
    if common.empty:
        raise ar_types.AgenticResearchValidationError("agentic_research_benchmark_population_empty")
    if bool((common.groupby(era_col).size() < 2).any()):
        raise ar_types.AgenticResearchValidationError("agentic_research_benchmark_population_era_too_small")
    evaluation_eras = sorted({str(era) for era in common[era_col]}, key=_era_sort_key)
    ranking_eras = evaluation_eras[-200:]
    common_keys = holdout.prediction_row_keys(common, era_col=era_col, id_col=id_col)
    population_fingerprint = holdout.population_fingerprint(common_keys)
    identity = {
        "primary_metric": frozen_primary_metric
        or (UNITY_PRIMARY_METRIC if unity else contribution_metric_path("bmc_last_200_eras", payout)),
        "payout_target": payout if payout in columns else targets[0],
        "scoring_targets": [payout if payout in columns else targets[0]],
        "required_embargo_eras": required_embargo,
        "last_n_eras": len(ranking_eras),
        "population_eras": evaluation_eras,
        "search_eras": evaluation_eras,
        "evaluation_eras": ranking_eras,
        "population_rows": len(common_keys),
        "population_fingerprint": population_fingerprint,
        "split_policy": common_split_policy,
        "dataset_variant": dataset_variant,
        "data_version": data_version,
        "dataset_scope": dataset_scope,
        "era_col": era_col,
        "id_col": id_col,
        "dataset_files": [path.name for path in parquet_paths],
        "dataset_fingerprints": {path.name: _file_sha256(path) for path in parquet_paths},
        "benchmark": benchmark,
        "benchmark_source": data.get("benchmark_source"),
        "benchmark_coverage": benchmark_coverage,
        "feature_sets": named_feature_sets,
        "feature_catalog_sha256": _file_sha256(features_path),
        "feature_exclusions": feature_exclusions,
        "admitted_targets": [item["target"] for item in admitted],
        "target_horizons": horizons,
        "target_exclusions": exclusions,
    }
    if unity:
        identity["scoring_contract"] = scoring_contract(data_version)
        identity["population_policy"] = "complete_dates_then_jupiter60_maturity"
        sidecars = [version_root / f"{split}_neutralizer.parquet" for split in ("train", "validation")]
        sidecars.extend(unity_benchmark_paths(version_root, source.predictions_path, source.pred_col))
        if data.get("meta_model_data_path"):
            sidecars.append(Path(str(data["meta_model_data_path"])).expanduser().resolve())
        identity["scoring_source_fingerprints"] = {str(path.resolve()): _file_sha256(path) for path in sidecars}
    if model_baseline is not None:
        identity["model_baseline"] = model_baseline
        identity["model_baseline_source"] = model_baseline_source
        identity["excluded_model_validation_eras"] = excluded_model_validation_eras
    refresh_evaluation_partition(identity)
    return {
        "feature_sets": named_feature_sets,
        "targets": admitted,
        "exclusions": exclusions,
        "seed_path": seed_path,
        "evaluation": identity,
    }


def assert_model_baseline_identity(experiment: ExperimentRecord, payload: dict[str, object]) -> None:
    """Reject changed auxiliary model inputs before training or reusing scored artifacts."""
    if not is_program_workflow(experiment):
        return
    try:
        actual = resolve_model_baseline_identity(payload)
    except TrainingError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_model_baseline_invalid:{exc}") from exc
    if actual != evaluation_identity(experiment).get("model_baseline"):
        raise ar_types.AgenticResearchValidationError("agentic_research_model_baseline_identity_mismatch")


def refresh_evaluation_partition(evaluation: dict[str, object], spec: holdout.HoldoutSpec | None = None) -> None:
    """Pin the actual search/ranking partition and its holdout identity in one place."""
    population = [str(era) for era in ar_types.as_list(evaluation.get("population_eras"))]
    excluded = set(spec.holdout_eras or ()) | set(spec.gap_eras or ()) if spec is not None else set()
    search = [era for era in population if era not in excluded]
    if not search:
        raise ar_types.AgenticResearchValidationError("agentic_research_search_population_empty_after_holdout")
    evaluation["search_eras"] = search
    ranking = search if evaluation.get("primary_metric") == "ncorr.mean" else search[-200:]
    if evaluation.get("primary_metric") == UNITY_PRIMARY_METRIC and len(ranking) < 200:
        raise ar_types.AgenticResearchValidationError("agentic_research_nbmc200_requires_200_search_dates")
    evaluation["evaluation_eras"] = ranking
    evaluation["last_n_eras"] = len(ranking)
    evaluation["holdout_fingerprint"] = spec.fingerprint if spec is not None else None
    evaluation["fingerprint"] = config_sha256(
        {
            "population": evaluation.get("population_fingerprint"),
            "search_eras": search,
            "ranking_eras": evaluation["evaluation_eras"],
            "holdout": evaluation["holdout_fingerprint"],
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
        }
    )


def _evaluation_parquet_paths(version_root: Path, dataset_variant: str) -> list[Path]:
    paths = [
        version_root / resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename=filename)
        for filename in ("train.parquet", "validation.parquet")
    ]
    if all(path.is_file() for path in paths):
        return paths
    full = version_root / resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="full.parquet")
    return [full] if full.is_file() else []


def _parquet_column_names(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ar_types.AgenticResearchValidationError("agentic_research_parquet_backend_missing") from exc
    try:
        return [str(name) for name in pq.ParquetFile(path).schema_arrow.names]
    except OSError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_catalog_unreadable:{path}") from exc


def _common_label_frame(paths: list[Path], *, era_col: str, id_col: str, targets: list[str]) -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ar_types.AgenticResearchValidationError("agentic_research_parquet_backend_missing") from exc
    import pandas as pd

    columns = [era_col, id_col, *targets]
    frames = []
    for path in paths:
        names = set(_parquet_column_names(path))
        missing = [name for name in columns if name not in names]
        if missing:
            raise ar_types.AgenticResearchValidationError(
                f"agentic_research_evaluation_columns_missing:{path.name}:{','.join(missing)}"
            )
        try:
            # Keep physical id columns even when pandas metadata marks them as an index.
            frames.append(pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True))
        except OSError as exc:
            raise ar_types.AgenticResearchValidationError(f"agentic_research_evaluation_unreadable:{path}") from exc
    return pd.concat(frames, ignore_index=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_evaluation_unreadable:{path}") from exc
    return digest.hexdigest()


def _benchmark_identity(*, data: dict[str, object], data_root: Path) -> dict[str, object]:
    try:
        source = resolve_benchmark_source(data_config=data, data_root=data_root)
    except Exception as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_benchmark_invalid:{exc}") from exc
    if not source.predictions_path.is_file():
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_benchmark_predictions_missing:{source.predictions_path}"
        )
    return {
        "mode": source.mode,
        "name": source.name,
        "pred_col": source.pred_col,
        "predictions_sha256": _file_sha256(source.predictions_path),
        "metadata_sha256": _file_sha256(source.metadata_path)
        if source.metadata_path and source.metadata_path.is_file()
        else None,
    }


def _era_sort_key(value: str) -> tuple[int, str]:
    digits = "".join(ch for ch in value if ch.isdigit())
    return (int(digits) if digits else 0, value)


def _derive_target_horizon(payload: dict[str, object]) -> None:
    data = payload.get("data")
    if not isinstance(data, dict):
        return
    target = data.get("target_col")
    if not isinstance(target, str) or not target:
        return
    data["target_horizon"] = infer_target_horizon({**data, "target_col": target, "target_horizon": None})


def _apply_program_evaluation(payload: dict[str, object], experiment: ExperimentRecord) -> None:
    identity = evaluation_identity(experiment)
    data = payload.setdefault("data", {})
    if not isinstance(data, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_data_config_missing")
    scoring_targets = identity.get("scoring_targets")
    if isinstance(scoring_targets, list):
        data["scoring_targets"] = list(scoring_targets)
    embargo = identity.get("required_embargo_eras")
    if isinstance(embargo, int) and not isinstance(embargo, bool):
        data["embargo_eras"] = embargo
    dataset_scope = identity.get("dataset_scope")
    if isinstance(dataset_scope, str):
        data["dataset_scope"] = dataset_scope


def _assert_catalog_choice(payload: dict[str, object], experiment: ExperimentRecord) -> None:
    identity = evaluation_identity(experiment)
    catalog_targets = identity.get("admitted_targets")
    catalog_features = identity.get("feature_sets")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    target = data.get("target_col") if isinstance(data, dict) else None
    feature_set = data.get("feature_set") if isinstance(data, dict) else None
    if isinstance(catalog_targets, list) and target not in catalog_targets:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_not_admitted:{target}")
    if isinstance(catalog_features, list) and feature_set not in catalog_features:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_feature_set_unknown:{feature_set}")


def _validate_wrapper_params(payload: dict[str, object]) -> None:
    model = payload.get("model")
    if not isinstance(model, dict):
        return
    model_type = model.get("type")
    params = model.get("params")
    if not isinstance(model_type, str) or not isinstance(params, dict):
        return
    try:
        validate_research_model_params(model_type, params, model)
    except TrainingModelError as exc:
        raise ar_types.AgenticResearchValidationError(str(exc)) from exc


def _assert_model_identity_and_param_keys(
    payload: dict[str, object], baseline_model: object, *, seed_path: str
) -> None:
    """Keep wrapper identity frozen and limit mutation to the selected config's declared params."""
    model = payload.get("model")
    if not isinstance(model, dict) or not isinstance(baseline_model, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_model_config_missing")
    for key in ("type", "module_path", "device", "x_groups", "data_needed", "target_transform"):
        if model.get(key) != baseline_model.get(key):
            raise ar_types.AgenticResearchValidationError(f"agentic_research_model_identity_frozen:{key}")
    params = model.get("params")
    baseline_params = baseline_model.get("params")
    if not isinstance(params, dict) or not isinstance(baseline_params, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_model_params_missing")
    seed_name = seed_path.removeprefix("model.params.")
    unknown = sorted(set(params) - set(baseline_params) - {seed_name})
    if unknown:
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_model_param_not_configured:{','.join(unknown)}"
        )
