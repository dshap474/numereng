"""Decision-to-config boundary: allowlist, caps, dedup, and reuse guard."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from numereng.agentic_research.engine import memory
from numereng.agentic_research.engine import types as ar_types
from numereng.config.training import TrainingConfig, load_training_config_json
from numereng.features.experiments import (
    ExperimentError,
    ExperimentRecord,
    ExperimentTrainResult,
    link_run_to_experiment,
)
from numereng.features.scoring.metrics import DEFAULT_PAYOUT_TARGET_COL
from numereng.features.training.errors import TrainingError, TrainingModelError
from numereng.features.training.model_factory import resolve_research_seed_param, validate_research_model_params
from numereng.features.training.repo import (
    DEFAULT_DATASETS_DIR,
    resolve_data_version_root,
    resolve_run_manifest_path,
    resolve_variant_dataset_filename,
)
from numereng.features.training.run_store import compute_config_hash
from numereng.features.training.strategies.core.config import default_embargo_for_horizon, infer_target_horizon

# Global ceiling on what an experiment may let the model mutate; each manifest narrows it further.
# Deliberately absent: `data.dataset_variant` (never mix downsampled and full-data metrics) and the
# whole `training.engine.*` block — the evaluator's profile, window, and embargo are frozen by the
# seed config so no round can move the goalposts it is scored against.
ALLOWED_CHANGE_PATHS = tuple(
    "data.feature_set data.target_col data.scoring_targets "
    "preprocessing.nan_missing_all_twos preprocessing.missing_value "
    "model.type model.module_path model.device model.params.* model.x_groups "
    "model.data_needed model.target_transform.* "
    "training.resources.parallel_folds training.resources.max_threads_per_worker output.predictions_name".split()
)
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
)
_TARGET_PREFIX = "target"


def materialize_config(
    *, experiment: ExperimentRecord, round_label: str, decision: ar_types.ResearchDecision, seed: int | None = None
) -> Path:
    config_dir = memory.configs_dir(experiment)
    parent_path = config_dir / str(decision.parent_config)
    if not parent_path.is_file():
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_parent_config_not_found:{decision.parent_config}"
        )
    payload = load_training_config_json(parent_path)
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
    _derive_target_horizon(payload)
    _assert_horizon_matches_target(payload)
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
    path = memory.configs_dir(experiment) / name.strip()
    if not path.is_file():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_baseline_config_missing:{name}")
    return path


def copy_baseline_config(*, experiment: ExperimentRecord, source: Path) -> Path:
    """Copy an existing training JSON into the experiment without modifying the source."""
    if not source.is_file():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_config_source_missing:{source}")
    payload = load_training_config_json(source)
    config_dir = memory.configs_dir(experiment)
    config_dir.mkdir(parents=True, exist_ok=True)
    destination = config_dir / source.name
    if destination.resolve() != source.resolve():
        ar_types.write_json(destination, payload)
    return destination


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


def _assert_horizon_matches_target(payload: dict[str, object]) -> None:
    data = payload.get("data")
    if not isinstance(data, dict):
        return
    horizon, target = data.get("target_horizon"), data.get("target_col")
    if horizon is None or not isinstance(target, str):
        return
    expected = "20d" if target.endswith("_20") else "60d" if target.endswith("_60") else None
    if expected is not None and horizon != expected:
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_horizon_target_mismatch:{target}:{horizon}:expected_{expected}"
        )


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


def resolve_research_catalog(payload: dict[str, object], *, data_root: Path | None = None) -> dict[str, object]:
    """Named feature sets and supported targets from local dataset metadata, no matrix load."""
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_data_config_missing")
    data_version = str(data.get("data_version") or "")
    dataset_variant = str(data.get("dataset_variant") or "non_downsampled")
    era_col = str(data.get("era_col") or "era")
    root = data_root or DEFAULT_DATASETS_DIR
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
    named_feature_sets = sorted(str(name) for name in feature_sets if str(name).strip())
    parquet_path = _first_existing_parquet(version_root, dataset_variant)
    if parquet_path is None:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_catalog_missing:{version_root}")
    columns = _parquet_column_names(parquet_path)
    targets = [name for name in columns if name == "target" or name.startswith("target_")]
    if not targets:
        raise ar_types.AgenticResearchValidationError("agentic_research_targets_empty")
    payout = DEFAULT_PAYOUT_TARGET_COL
    if payout not in columns and payout != "target":
        raise ar_types.AgenticResearchValidationError(f"agentic_research_payout_target_missing:{payout}")
    horizons: dict[str, str] = {}
    exclusions: list[dict[str, object]] = []
    admitted: list[dict[str, object]] = []
    for target in targets:
        try:
            horizon = infer_target_horizon({"target_col": target, "target_horizon": None})
        except Exception as exc:
            exclusions.append({"target": target, "reason": f"horizon_unresolved:{exc}"})
            continue
        horizons[target] = horizon
        admitted.append({"target": target, "horizon": horizon})
    if not admitted:
        raise ar_types.AgenticResearchValidationError("agentic_research_no_admitted_targets")
    required_embargo = max(default_embargo_for_horizon(item["horizon"]) for item in admitted)  # type: ignore[arg-type]
    evaluation_eras = _evaluation_eras(
        parquet_path, era_col=era_col, payout_target=payout if payout in columns else targets[0]
    )
    if not evaluation_eras:
        raise ar_types.AgenticResearchValidationError("agentic_research_evaluation_coverage_missing")
    ranking_eras = evaluation_eras[-200:] if len(evaluation_eras) > 200 else evaluation_eras
    identity = {
        "primary_metric": ar_types.PRIMARY_METRIC,
        "payout_target": payout if payout in columns else targets[0],
        "scoring_targets": [payout if payout in columns else targets[0]],
        "required_embargo_eras": required_embargo,
        "last_n_eras": min(200, len(evaluation_eras)),
        "evaluation_eras": ranking_eras,
        "split_policy": (
            (payload.get("training") or {}).get("engine") if isinstance(payload.get("training"), dict) else {}
        ),
        "dataset_variant": dataset_variant,
        "data_version": data_version,
        "benchmark_source": data.get("benchmark_source"),
        "fingerprint": hashlib.sha256("|".join(ranking_eras).encode("utf-8")).hexdigest()[:16],
        "feature_sets": named_feature_sets,
        "admitted_targets": [item["target"] for item in admitted],
        "target_horizons": horizons,
    }
    return {
        "feature_sets": named_feature_sets,
        "targets": admitted,
        "exclusions": exclusions,
        "seed_path": resolve_seed_path_from_config(payload),
        "evaluation": identity,
    }


def _first_existing_parquet(version_root: Path, dataset_variant: str) -> Path | None:
    for filename in ("validation.parquet", "train.parquet", "full.parquet"):
        resolved = version_root / resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename=filename)
        if resolved.is_file():
            return resolved
    return None


def _parquet_column_names(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ar_types.AgenticResearchValidationError("agentic_research_parquet_backend_missing") from exc
    try:
        return [str(name) for name in pq.ParquetFile(path).schema_arrow.names]
    except OSError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_catalog_unreadable:{path}") from exc


def _evaluation_eras(path: Path, *, era_col: str, payout_target: str) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ar_types.AgenticResearchValidationError("agentic_research_parquet_backend_missing") from exc
    columns = [era_col]
    names = set(_parquet_column_names(path))
    if payout_target in names:
        columns.append(payout_target)
    try:
        table = pq.read_table(path, columns=columns)
    except OSError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_evaluation_unreadable:{path}") from exc
    frame = table.to_pandas()
    if era_col not in frame.columns:
        return []
    if payout_target in frame.columns:
        frame = frame[frame[payout_target].notna()]
    eras = [str(value) for value in frame[era_col].tolist() if str(value).strip()]
    return sorted(dict.fromkeys(eras), key=_era_sort_key)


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
    data["target_horizon"] = infer_target_horizon({"target_col": target, "target_horizon": None})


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
