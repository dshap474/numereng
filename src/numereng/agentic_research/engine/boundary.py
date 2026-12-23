"""Decision-to-config boundary: allowlist, caps, dedup and frozen evaluation.

USAGE:
    catalog = resolve_research_catalog(config, evaluation_target="target_ender_60")
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from numereng.agentic_research.engine import aggregate, memory
from numereng.agentic_research.engine import types as ar_types
from numereng.config.datasets import UNITY_PRIMARY_METRIC, is_unity, scoring_contract
from numereng.config.training import TrainingConfig, load_training_config_json
from numereng.config.training.contracts import DataConfig
from numereng.config.training.loader import (
    ConfigReceipt,
    ConfigReceiptError,
    parse_training_config_bytes,
    read_config_receipt,
    validate_training_config_payload,
)
from numereng.config.workspace import resolve_runtime_path
from numereng.features import holdout
from numereng.features.experiments import (
    ExperimentError,
    ExperimentRecord,
    ExperimentTrainResult,
    link_run_to_experiment,
)
from numereng.features.scoring.frozen_benchmark import frozen_benchmark_reads
from numereng.features.scoring.metrics import (
    DEFAULT_PAYOUT_TARGET_COL,
    _target_metric_alias,
    filter_common_benchmark_rows,
)
from numereng.features.scoring.models import BenchmarkSource
from numereng.features.scoring.run_service import (
    INVENTORY_BINDING_KEY,
    MODEL_BASELINE_DIR_SELECTED_KEY,
    eligible_evaluation_eras,
    evaluation_fingerprint,
    mature_unity_dates,
    pinned_label_frame,
    walk_forward_splits,
)
from numereng.features.scoring.unity import (
    SPLIT_AMBIGUOUS,
    UNITY_TARGET,
    official_split_identities,
    unity_benchmark_paths,
)
from numereng.features.scoring.unity_population import filter_unity_benchmark_dates
from numereng.features.scoring.unity_sources import (
    IDENTITY_ERRNOS,
    PinnedReader,
    PinnedSource,
    SourceScope,
    parquet_source,
    pin_alias,
    pinned_source,
    request_scope,
)
from numereng.features.training.cv import era_order_error
from numereng.features.training.errors import TrainingDataError, TrainingError, TrainingModelError
from numereng.features.training.model_factory import resolve_research_seed_param, validate_research_model_params
from numereng.features.training.repo import (
    DEFAULT_DATASETS_DIR,
    resolve_data_version_root,
    resolve_run_manifest_path,
    resolve_variant_dataset_filename,
)
from numereng.features.training.run_store import compute_config_hash, compute_run_hash, run_id_from_hash
from numereng.features.training.service import (
    attach_baseline_predictions_frame,
    resolve_benchmark_source,
    resolve_model_baseline_identity,
    select_model_baseline,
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
    parent = _contained_config(
        config_dir,
        str(decision.parent_config),
        missing=f"agentic_research_parent_config_not_found:{decision.parent_config}",
    )
    payload = parse_training_config_bytes(parent.data)
    program = program_workflow(experiment)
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
    if program:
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
    if program:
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


def assert_admitted_seed_path(experiment: ExperimentRecord, baseline: dict[str, object]) -> str:
    """The program's seed path, verified: the admitted `agentic_research_seed_path` must be exactly the producer's
    path for the verified baseline config `baseline` (resolve_seed_path_from_config, the path startup's catalog
    records). An absent key is the path seed injection then uses (ar_types.DEFAULT_SEED_PATH), so it passes only when
    the producer's path is that default; a present key must be the exact string (null, blank or another spelling
    refuses), else `agentic_research_seed_path_changed`. Resume and standalone closeout share this rule: recipe keys
    strip the seed path, so an unverified path (`model.params.epochs`) folds a nine-epoch alias into the two-epoch
    baseline's recipe (before repair-30 closeout used it unverified). Returns the verified path."""
    expected = resolve_seed_path_from_config(baseline)
    recorded = experiment.metadata.get(ar_types.SEED_PATH_METADATA_KEY, ar_types.DEFAULT_SEED_PATH)
    if ar_types.json_identity(recorded) != ar_types.json_identity(expected):
        raise ar_types.AgenticResearchValidationError("agentic_research_seed_path_changed")
    return expected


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


def baseline_round_payload(experiment: ExperimentRecord) -> dict[str, object]:
    """The baseline round's config, derived deterministically: the program's receipted baseline config, validated
    against its recorded identity (verified_baseline, read first: a receipt its lookup cannot reach is its typed
    missing code, as in resume and the saved APIs, even when the configs directory is a broken alias), with the frozen
    evaluation applied and the target horizon derived; or, in a genuine unmarked experiment (program_workflow), the
    legacy first seed. The directory is created only on that legacy path, which may be the first to use it."""
    config_dir = memory.configs_dir(experiment)
    verified = verified_baseline(experiment)
    if verified is None:
        config_dir.mkdir(parents=True, exist_ok=True)
        # Legacy: prefer an authored seed so a generated config_NNN.json cannot sort first.
        configs = seed_config_paths(config_dir) or sorted(config_dir.glob("*.json"))
        if not configs:
            raise ar_types.AgenticResearchValidationError(f"agentic_research_config_missing:{experiment.experiment_id}")
        payload = load_training_config_json(configs[0])
    else:
        payload = verified[1]
    if program_workflow(experiment):
        _apply_program_evaluation(payload, experiment)
        _derive_target_horizon(payload)
    return payload


def baseline_config(experiment: ExperimentRecord, round_label: str) -> Path:
    """The round's baseline config (baseline_round_payload), written under the configs directory."""
    payload = baseline_round_payload(experiment)
    path = memory.configs_dir(experiment) / _round_config_filename(round_label)
    ar_types.write_json(path, payload)
    return path


def assert_baseline_round_config(experiment: ExperimentRecord, payload: dict[str, object], name: str) -> None:
    """The baseline round trains only its deterministic config: `payload` (the loaded config about to be dispatched,
    a fresh round's copy or a recovered proposal's generated file) must be canonically equal (config_sha256 of the
    loader's validated dump) to baseline_round_payload, derived again from the verified seed and the frozen
    evaluation; else `agentic_research_baseline_round_config_mismatch:<name>`. Before repair-26 a recovered
    baseline proposal trained its generated file as written, so a copy edited from two to nine epochs was fit."""
    expected = parse_training_config_bytes(json.dumps(baseline_round_payload(experiment), default=str).encode("utf-8"))
    if config_sha256(payload) != config_sha256(expected):
        raise ar_types.AgenticResearchValidationError(f"agentic_research_baseline_round_config_mismatch:{name}")


def is_program_workflow(experiment: ExperimentRecord) -> bool:
    """The program workflow marker alone (startup's classification), exactly the producer's integer
    (ar_types.is_program_marker). Consumers choosing a baseline use program_workflow, which also refuses damaged
    identity, so a float or Boolean marker beside program receipts is `agentic_research_program_identity_invalid`."""
    return ar_types.is_program_marker(experiment.metadata.get(ar_types.WORKFLOW_VERSION_METADATA_KEY))


# Every metadata key admission fixes for a whole research invocation or closeout: the program context (marker,
# baseline receipts, program receipt, baseline source), the frozen evaluation, the holdout, the seed path and the
# evaluation target. The budget and the search allowlists stay the operator's.
ADMITTED_KEYS = (
    *holdout.PROGRAM_CONTEXT_KEYS,
    ar_types.EVALUATION_METADATA_KEY,
    holdout.METADATA_KEY,
    ar_types.SEED_PATH_METADATA_KEY,
    ar_types.EVALUATION_TARGET_METADATA_KEY,
)


def admitted_values(metadata: dict[str, object]) -> dict[str, object]:
    """The admitted keys (ADMITTED_KEYS) present in `metadata`, raw."""
    return {key: metadata[key] for key in ADMITTED_KEYS if key in metadata}


def admission_identity(metadata: dict[str, object]) -> str:
    """The type-sensitive identity (ar_types.json_identity) of the admitted keys present in `metadata`, absences
    included (an absent key is absent from the identity, so a holdout added later changes it): an immutable string
    compared, whole, by every research round, closeout's locked reload and its conditional seal or confirmation."""
    return ar_types.json_identity(admitted_values(metadata))


def program_context(experiment: ExperimentRecord) -> dict[str, object]:
    """The program context keys present in the experiment's metadata, raw (holdout.PROGRAM_CONTEXT_KEYS: the workflow
    marker, the baseline receipts and every other key program initialization writes with them)."""
    return {key: experiment.metadata[key] for key in holdout.PROGRAM_CONTEXT_KEYS if key in experiment.metadata}


def verified_program_text(experiment: ExperimentRecord) -> str:
    """The program document's text (memory.read_program_text: newline-normalized UTF-8, the text its receipt hashes)
    when its SHA-256 equals the admitted receipt (`agentic_research_program_sha256`), else
    `agentic_research_program_mismatch`. Every consumer of the program (resume, each round's prompt, closeout's memo)
    uses the text returned here, never a second read."""
    text = memory.read_program_text(experiment)
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != experiment.metadata.get(ar_types.PROGRAM_SHA_METADATA_KEY):
        raise ar_types.AgenticResearchValidationError("agentic_research_program_mismatch")
    return text


def candidate_recipe_group(
    experiment: ExperimentRecord,
    candidate: str,
    groups: list[aggregate.RecipeGroup],
    *,
    accepted_key: str | None = None,
) -> aggregate.RecipeGroup | None:
    """The completed recipe group a finish candidate names: the finish validator's and closeout's one rule. The
    candidate's own config is read by its exact filename through the contained lookup (_contained_config) and
    validated, keyed as its recipe (aggregate.recipe_key under the experiment's seed path) and matched among `groups`
    (completed journal entries grouped by recipe); eligible only with at least one completed run and a trio mean.
    A name that reaches no valid config is `agentic_research_finish_candidate_unknown:<name>`; None when no eligible
    group holds its recipe. So an exact alias (` config_001.json`, the same content) resolves to its recipe's group
    in both stages, and a distinct sibling never takes another file's group (before repair-27 the finish accepted
    the alias and closeout, reading only completed names, left it unresolved).

    `accepted_key` is the recipe the finish accepted and recorded (closeout): the file must still key to it, else
    `agentic_research_finish_candidate_changed:<name>`, so a same-recipe alias stays valid while a name rewritten to
    another completed recipe after the finish can no longer select that recipe's group (before repair-28 replacing
    the alias with a completed trio's recipe switched closeout from the selected baseline to the trio)."""
    unknown = f"agentic_research_finish_candidate_unknown:{candidate}"
    try:
        receipt = _contained_config(memory.configs_dir(experiment), candidate, missing=unknown)
        payload = parse_training_config_bytes(receipt.data)
    except (ar_types.AgenticResearchValidationError, ValueError, OSError) as exc:  # loader errors: ValueError
        raise ar_types.AgenticResearchValidationError(unknown) from exc
    key = aggregate.recipe_key(payload, seed_path=seed_change_path(experiment))
    if accepted_key is not None and key != accepted_key:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_finish_candidate_changed:{candidate}")
    group = next((group for group in groups if group.recipe_key == key), None)
    if group is None or group.count < 1 or group.trio_mean is None:
        return None
    return group


def program_baseline_dispatch(experiment: ExperimentRecord) -> aggregate.BaselineDispatch | None:
    """The program's baseline-round dispatch every consumer of completed rows recognizes (aggregate.entry_recipe
    `baseline`): the deterministic baseline round config (baseline_round_payload, normalized as
    assert_baseline_round_config compares it) keyed under the experiment's seed path, and the keys the round driver
    gives that dispatch alone: round 1 (the first round, which _run_one_round makes the baseline), its label and the
    `baseline` action. None where that identity is unavailable: a
    genuine unmarked experiment (program_workflow) or a program without its baseline receipt (pinned_baseline), which
    the consumers' own program verification (runner.verified_program, resume) refuses as
    `agentic_research_baseline_identity_missing` first."""
    if not program_workflow(experiment) or pinned_baseline(experiment) is None:
        return None
    expected = parse_training_config_bytes(json.dumps(baseline_round_payload(experiment), default=str).encode("utf-8"))
    return aggregate.BaselineDispatch(
        recipe_key=aggregate.recipe_key(expected, seed_path=seed_change_path(experiment)),
        round=1,
        round_label=memory.round_label(1),
    )


def program_workflow(experiment: ExperimentRecord) -> bool:
    """Whether a consumer choosing between the program's verified baseline and the legacy first seed (the baseline
    round, fixed context, seed prevalidation, a round's parent, the pre-fit teacher check) serves a program: the marker
    (is_program_workflow) is a program; an experiment with no program context key (holdout.PROGRAM_CONTEXT_KEYS, the
    keys saved scoring reads as program context) is the genuine unmarked legacy experiment; a context key surviving
    beside a missing or wrong marker is damaged identity, `agentic_research_program_identity_invalid`, never a legacy
    seed. The program document alone is not judged here: it is also the launch state before startup marks it. Before
    repair-26 the marker alone decided, so removing it with the receipt selected an edited legacy seed."""
    if is_program_workflow(experiment):
        return True
    if program_context(experiment):
        raise ar_types.AgenticResearchValidationError("agentic_research_program_identity_invalid")
    return False


def pinned_baseline(experiment: ExperimentRecord) -> ConfigReceipt | None:
    """The program's receipted baseline config (_contained_config): the file its receipted name reaches and the bytes
    read through that very lookup, which every consumer validates and hashes. None without a receipt (no string, or a
    blank one). The receipt is looked up exactly as the producer recorded it (the copied file's own name, which may
    begin or end with a space), never stripped: before repair-24 ` nn_config.json` was looked up as `nn_config.json`."""
    name = experiment.metadata.get(ar_types.BASELINE_CONFIG_METADATA_KEY)
    if not isinstance(name, str) or not name.strip():
        return None
    return _contained_config(
        memory.configs_dir(experiment), name, missing=f"agentic_research_baseline_config_missing:{name}"
    )


def verified_baseline(
    experiment: ExperimentRecord, *, required: bool | None = None
) -> tuple[ConfigReceipt, dict[str, object]] | None:
    """The program's receipted baseline config (pinned_baseline) and its parsed payload, validated as resume and the
    saved APIs validate it before any consumer (the baseline round, fixed context, seed prevalidation, resume) uses
    either. `required` (a program by default: program_workflow, which refuses damaged identity) demands the
    receipt: a missing or blank one is `agentic_research_baseline_identity_missing`, never the legacy first seed. A
    recorded baseline SHA, required when the receipt is, must equal the canonical config_sha256 of the bytes the
    receipt reached, else `agentic_research_baseline_identity_mismatch`; canonically equal JSON (key order, spacing)
    is the same config. A genuine unmarked experiment (no program context) is None: its consumers keep the legacy
    first seed."""
    required = program_workflow(experiment) if required is None else required
    pinned = pinned_baseline(experiment)
    if pinned is None:
        if required:
            raise ar_types.AgenticResearchValidationError("agentic_research_baseline_identity_missing")
        return None
    payload = parse_training_config_bytes(pinned.data)
    expected = experiment.metadata.get(ar_types.BASELINE_SHA_METADATA_KEY)
    if (required or expected is not None) and (not isinstance(expected, str) or config_sha256(payload) != expected):
        raise ar_types.AgenticResearchValidationError("agentic_research_baseline_identity_mismatch")
    return pinned, payload


def pinned_baseline_path(experiment: ExperimentRecord) -> Path | None:
    """The file the program's receipted baseline config name reaches (pinned_baseline), or None without a receipt."""
    pinned = pinned_baseline(experiment)
    return None if pinned is None else pinned.path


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


def _contained_config(config_dir: Path, name: str, *, missing: str) -> ConfigReceipt:
    """One experiment config name, read as read_config_receipt reads it: contained (no traversal out of the configs
    directory, one `.json` file directly under it), reached by the kernel's own lookup of the name as spelled, and
    read through that lookup. Codes: a name holding a NUL (no file can) `agentic_research_config_name_invalid`; one
    leaving the directory `agentic_research_config_outside_experiment:<name>`; any other shape, or a lookup the
    environment refused (an unsearchable configs directory: EACCES) `agentic_research_config_name_invalid:<name>`;
    a name the lookup finds no file for (`missing/..`, `file/..` or a loop before a genuine basename, a missing or
    looping file) the caller's `missing` code. Since repair-22 the lexical resolution alone never selects a file:
    before, `missing/../baseline.json` named baseline.json, and an unsearchable directory raised PermissionError."""
    try:
        return read_config_receipt(config_dir, name)
    except ConfigReceiptError as exc:
        if exc.kind == "unnamed":
            raise ar_types.AgenticResearchValidationError("agentic_research_config_name_invalid") from exc
        if exc.kind == "outside":
            raise ar_types.AgenticResearchValidationError(f"agentic_research_config_outside_experiment:{name}") from exc
        if exc.kind == "missing":
            raise ar_types.AgenticResearchValidationError(missing) from exc
        raise ar_types.AgenticResearchValidationError(f"agentic_research_config_name_invalid:{name}") from exc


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


def intended_run_id(config: Path | dict[str, object]) -> str:
    """Resolve the deterministic run id the normal research training call will own: from the config image training
    consumes (validated as the pipeline validates it, TrainingPipelineState.config_image), or a file read once."""
    return run_id_from_hash(intended_run_hash(config))


def intended_run_hash(config: Path | dict[str, object]) -> str:
    """The full producer run hash (run_store.compute_run_hash, as the training pipeline computes it) of a config image
    or a file read once; intended_run_id is its prefix."""
    if isinstance(config, dict):
        try:
            payload = validate_training_config_payload(config)
        except ValueError as exc:
            raise ar_types.AgenticResearchValidationError("agentic_research_config_identity_invalid") from exc
    else:
        payload = load_training_config_json(config)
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
    return run_hash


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
    """Resolve the finite catalog and one common, content-addressed ranking population.

    Every input file is acquired ONCE into an immutable request-owned image (unity_sources) before its first read: the
    feature catalog, the label files, the configured benchmark (held to the configured name that selected it) and its
    metadata, and every Unity sidecar. Feature choices, labels and population, benchmark coverage, every digest and
    the role inventory are all derived from those images, and before the freeze is returned every acquired name must
    still name its file with unchanged status and content (`agentic_research_scoring_source_changed:<path>`), so a
    freeze never pairs one file's digest with rows decoded from other bytes.

    The selection is fixed at entry as well: the call first takes a detached snapshot of `payload` (a small config, so
    a caller that edits its mapping, such as the configured benchmark spelling, during or after the call, even from
    inside the root selection below, changes neither what is selected nor what is emitted or already returned), and
    only then selects the dataset root through the
    workspace profile ONCE, here, before any configuration is validated, to the physical directory every dataset,
    model-baseline, coverage and benchmark read then uses AS SELECTED (`root_selected`: a physical
    `.numereng/datasets` beside a profile-configured `db/datasets` is never selected again into the other store, and
    a root link moved after entry, even during validation, leaves the whole call on the root it named at entry). A
    root that cannot be selected is refused where it always was, after the configuration checks.

    The model baseline is one more acquired source: its configured name is selected once under that root
    (select_model_baseline), the file is pinned into the same request and held to that name (under the configured
    directory spelling: an explicit `baselines_dir` alias retargeted after selection is a change, not a freeze of its
    former target), and the rows joined and the digest recorded both come from that image, so a file serving as
    teacher and benchmark is ONE image with one digest, and a replacement after the join is refused by the final check
    instead of recording two digests. The directory recorded is the one selected, marked so
    (MODEL_BASELINE_DIR_SELECTED_KEY) that a saved replay reads under it as is."""
    payload = deepcopy(payload)  # the one detached snapshot, taken before the root is selected (never the caller's)
    try:
        root: Path | None = resolve_runtime_path(data_root or DEFAULT_DATASETS_DIR)
        unselectable: Exception | None = None
    except (ValueError, OSError, RuntimeError) as exc:  # raised after the configuration checks, as before
        root, unselectable = None, exc
    with _producer_scope() as scope:
        return _resolve_research_catalog(
            scope,
            payload,
            root=root,
            unselectable=unselectable,
            default_root=data_root is None,
            evaluation_target=evaluation_target,
            frozen_primary_metric=frozen_primary_metric,
        )


def _resolve_research_catalog(
    scope: SourceScope,
    payload: dict[str, object],
    *,
    root: Path | None,
    unselectable: Exception | None,
    default_root: bool,
    evaluation_target: str | None,
    frozen_primary_metric: str | None,
) -> dict[str, object]:
    # `payload` is resolve_research_catalog's detached entry snapshot: selection and emission both read it.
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
    training = payload.get("training")
    if not isinstance(training, dict):
        raise ar_types.AgenticResearchValidationError("agentic_research_training_config_missing")
    try:
        engine_plan = resolve_training_engine(training_config=training, data_config=data)
    except Exception as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_split_policy_invalid:{exc}") from exc
    if engine_plan.mode not in {"purged_walk_forward", "purged_walk_forward_52w"}:
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_profile_unsupported:{engine_plan.mode}:requires_purged_walk_forward"
        )
    dataset_scope = "train_plus_validation"
    # The physical dataset root selected ONCE at entry: no later step selects the caller's spelling, or the
    # selected directory, again.
    if root is None:
        assert unselectable is not None
        raise unselectable
    version_root = resolve_data_version_root(
        data_root=root, data_version=data_version, dataset_variant=dataset_variant, root_selected=True
    )
    features_name = resolve_variant_dataset_filename(dataset_variant=dataset_variant, filename="features.json")
    features_path = version_root / features_name
    if not features_path.is_file():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_feature_catalog_missing:{features_path}")
    features_pin = _pin(scope, features_path, "agentic_research_feature_catalog_invalid")
    try:
        features_payload = json.loads(PinnedReader(features_pin).read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_feature_catalog_invalid:{features_path}"
        ) from exc
    feature_sets = features_payload.get("feature_sets")
    if not isinstance(feature_sets, dict) or not feature_sets:
        raise ar_types.AgenticResearchValidationError("agentic_research_feature_sets_empty")
    parquet_paths = _evaluation_parquet_paths(version_root, dataset_variant)
    if not parquet_paths:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_catalog_missing:{version_root}")
    for path in parquet_paths:  # schemas, labels and dataset digests all decode these images
        _pin(scope, path, "agentic_research_target_catalog_unreadable")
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
    min_era = str(data["min_era"]).strip() if data.get("min_era") is not None else None
    max_era = str(data["max_era"]).strip() if data.get("max_era") is not None else None
    if min_era or max_era:
        min_key = _era_sort_key(min_era) if min_era else None
        max_key = _era_sort_key(max_era) if max_era else None
        if min_key is not None and max_key is not None:
            if type(min_key) is not type(max_key) or min_key > max_key:  # type: ignore[operator]
                raise ar_types.AgenticResearchValidationError("agentic_research_era_bounds_invalid")

        def _within_era_bounds(value: object) -> bool:
            isoformat = getattr(value, "isoformat", None)
            key = _era_sort_key(str(isoformat())[:10] if callable(isoformat) else value)
            if min_key is not None:
                if type(key) is not type(min_key) or key < min_key:  # type: ignore[operator]
                    return False
            if max_key is not None:
                if type(key) is not type(max_key) or key > max_key:  # type: ignore[operator]
                    return False
            return True

        source_frame = source_frame.loc[source_frame[era_col].map(_within_era_bounds)]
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
        **({"min_era": min_era} if min_era else {}),
        **({"max_era": max_era} if max_era else {}),
    }
    admitted_targets = [str(item["target"]) for item in admitted]
    # Unity predicts every row of a date. Each training target filters only its
    # fitting labels; evaluation maturity is determined solely by Jupiter60.
    common = source_frame if unity else source_frame.dropna(subset=admitted_targets)
    try:  # the one fold rule every saved replay reconstructs from the recorded split policy (walk_forward_splits)
        common_eras = sorted({str(value) for value in common[era_col].tolist()}, key=_era_sort_key)
        if not common_eras:
            raise ar_types.AgenticResearchValidationError("agentic_research_evaluation_coverage_missing")
        splits = walk_forward_splits(common_eras, common_split_policy)
    except ar_types.AgenticResearchValidationError:
        raise
    except Exception as exc:  # an unorderable label is CV's typed refusal (cv.era_order_error), wrapped here
        raise ar_types.AgenticResearchValidationError(f"agentic_research_common_split_unavailable:{exc}") from exc
    try:  # the catalog's own (entry-selected) dataset root, for the selection and the attachment alike
        baseline = select_model_baseline(payload, data_root=root)
    except TrainingError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_model_baseline_invalid:{exc}") from exc
    model_baseline: dict[str, object] | None = None
    model_baseline_source = None
    model_eras: set[str] | None = None
    if baseline is not None:
        baselines_dir = baseline.baselines_dir
        if default_root:  # the CWD default store's directory, recorded resolved as it always has been
            baselines_dir = baselines_dir.resolve()
        baseline_spec = baseline.spec
        model_baseline_source = {
            "model": {"x_groups": ["baseline"], "baseline": baseline_spec},
            "output": {"baselines_dir": str(baselines_dir)},
        }
        # Acquired like every other source, held to its configured name (composed under the configured directory, an
        # explicit `baselines_dir` alias kept: a retarget of that alias is a change of the teacher, never a stale
        # freeze of the file it used to name); the join below decodes this image.
        _pin(scope, baseline.path, "agentic_research_model_baseline_invalid:training_model_baseline_unreadable")
        _hold_name(scope, baseline.path, baseline.spelling, name=baseline.name)
        attachment = attach_baseline_predictions_frame(
            common,
            baseline_spec=baseline_spec,
            era_col=era_col,
            id_col=str(data.get("id_col") or "id"),
            baselines_dir=baselines_dir,
        )
        if attachment.baseline_predictions_path != str(baseline.path):  # the join read another file than acquired
            raise ar_types.AgenticResearchValidationError(
                f"agentic_research_scoring_source_changed:{baseline.spelling}"
            )
        # Freeze the identity of the bytes whose rows built this population: the acquired image's digest.
        model_baseline = attachment.identity()
        if unity:
            before = common.groupby(era_col).size()
            after = attachment.frame.groupby(era_col).size()
            if not after.eq(before.reindex(after.index)).all():
                raise ar_types.AgenticResearchValidationError("agentic_research_unity_partial_baseline_date")
        common = attachment.frame
        model_eras = set(common[era_col].astype(str))
    eligible, excluded_model_validation_eras = eligible_evaluation_eras(splits, model_eras)
    evaluation_eras = sorted(eligible, key=_era_sort_key)
    if not evaluation_eras:
        raise ar_types.AgenticResearchValidationError("agentic_research_common_split_empty")
    common = common[common[era_col].astype(str).isin(evaluation_eras)]
    if unity:
        common = mature_unity_dates(common, target=payout, era_col=era_col)
    id_col = str(data.get("id_col") or "id")
    common_keys = holdout.prediction_row_keys(common, era_col=era_col, id_col=id_col)
    if len(common_keys) != len(set(common_keys)):
        raise ar_types.AgenticResearchValidationError("agentic_research_evaluation_population_duplicate_rows")
    del common_keys
    source, benchmark = _pinned_benchmark(scope, data=data, data_root=root, root_selected=True)
    unity_sources: _UnitySources | None = None
    # Derive CV windows from label availability first; benchmark coverage only narrows scoring rows.
    try:
        if unity:
            # The layout and source identities this freeze validates are the ones it reads and records (_UnitySources).
            unity_sources = _UnitySources.validated(scope, version_root, data=data, labels=parquet_paths, source=source)
            common, benchmark_coverage = filter_unity_benchmark_dates(
                common, paths=unity_sources.benchmarks, column=source.pred_col
            )
        else:
            # The coverage rows decode the very image whose digest `benchmark` records.
            held = scope.lookup(source.predictions_path)
            with frozen_benchmark_reads(source, {held.resolved: held.image_identity()[0]}, images=scope.images):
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
        assert unity_sources is not None
        identity["scoring_contract"] = scoring_contract(data_version)
        identity["population_policy"] = "complete_dates_then_jupiter60_maturity"
        # Every sidecar is recorded at the identity validated before coverage, with the digest of its acquired image.
        identity["scoring_source_fingerprints"] = {
            unity_sources.key(path): _file_sha256(path) for path in unity_sources.sidecars
        }
        identity["scoring_source_inventory"] = _scoring_source_inventory(
            unity_sources,
            benchmark_col=source.pred_col,
            meta_col=str(data.get("meta_model_col") or "numerai_meta_model"),
            digests=identity["scoring_source_fingerprints"],
        )
        unity_sources.require_unchanged()  # after the last read: nothing that changed since validation is recorded
        identity[INVENTORY_BINDING_KEY] = True  # the evaluation fingerprint binds the role inventory itself
    if model_baseline is not None:
        identity["model_baseline"] = model_baseline
        identity["model_baseline_source"] = model_baseline_source
        # The recorded directory is the one this call selected: a saved replay reads under it as is, never selecting
        # it again through a workspace profile (run_service MODEL_BASELINE_DIR_SELECTED_KEY).
        identity[MODEL_BASELINE_DIR_SELECTED_KEY] = True
        identity["excluded_model_validation_eras"] = excluded_model_validation_eras
    refresh_evaluation_partition(identity)
    scope.require_unchanged()  # every acquired name still names its file, with the content every read decoded
    return {
        "feature_sets": named_feature_sets,
        "targets": admitted,
        "exclusions": exclusions,
        "seed_path": seed_path,
        "evaluation": identity,
    }


_UNITY_SPLITS = ("train", "validation")


class _UnitySources:
    """One Unity freeze's scoring sources, validated ONCE before benchmark coverage is read and then recorded exactly
    as validated: the official split layout (official_split_identities: labels, neutralizers and benchmarks), the
    benchmark files coverage reads (`benchmarks`), the sidecars the freeze records (`sidecars`: both neutralizers,
    those benchmarks and the configured meta-model) and the file every source name resolves to (`names`).

    validated() refuses a coalesced layout before anything is read or recorded: when both official splits of a role
    resolve to one file that this freeze uses (the label files, either neutralizer, or a benchmark it reads), that
    file has no single split, so no recorded split could carry its train and validation obligations (one would win by
    visiting order and the other be dropped on replay), and an official benchmark column would read its dates twice
    (`agentic_research_scoring_source_split_ambiguous:<role>:<resolved path>`). One official name linked to a file
    elsewhere, a configured file outside the official names and restricted requests are unaffected.

    Every sidecar is acquired into the producer's request when validated (before coverage reads a benchmark), so
    coverage decodes and emission hashes the same images, and every validated name must agree with the file its pin
    holds. Emission records each sidecar at its validated identity (key) with the split the validated layout gives it,
    and require_unchanged(), after the last digest is taken, refuses a freeze whose layout or any source name changed
    since validation (a link joining or leaving a split, a retargeted source:
    `agentic_research_scoring_source_changed:<name or role>`), so a freeze never records a split, file or digest other
    than the ones its coverage was validated against."""

    def __init__(self, version_root: Path, layout: dict[str, dict[str, str]], names: dict[str, str | None]) -> None:
        self.version_root = version_root
        self.layout = layout
        self.names = names
        self.neutralizers: tuple[Path, ...] = ()
        self.benchmarks: tuple[Path, ...] = ()
        self.meta: Path | None = None

    @staticmethod
    def resolve_names(paths: list[Path]) -> dict[str, str | None]:
        names: dict[str, str | None] = {}
        for path in paths:
            try:
                names[str(path)] = str(path.resolve())
            except (OSError, RuntimeError):  # names no file: refused where it is read or recorded
                names[str(path)] = None
        return names

    @classmethod
    def validated(
        cls,
        scope: SourceScope,
        version_root: Path,
        *,
        data: dict[str, object],
        labels: list[Path],
        source: BenchmarkSource,
    ) -> _UnitySources:
        neutralizers = tuple(version_root / f"{split}_neutralizer.parquet" for split in _UNITY_SPLITS)
        benchmarks = unity_benchmark_paths(version_root, source.predictions_path, source.pred_col)
        configured_meta = data.get("meta_model_data_path")
        meta = Path(str(configured_meta)).expanduser().absolute() if configured_meta else None
        official = [
            version_root / f"{split}{suffix}.parquet"
            for suffix in ("", "_neutralizer", "_benchmark_models")
            for split in _UNITY_SPLITS
        ]
        named = [*official, *labels, *neutralizers, *benchmarks, *([meta] if meta else []), source.predictions_path]
        layout = official_split_identities(version_root)
        sources = cls(version_root, layout, cls.resolve_names(named))
        sources.neutralizers, sources.benchmarks, sources.meta = neutralizers, benchmarks, meta
        for path in sources.sidecars:  # acquired before coverage reads any of them
            _pin(scope, path, "agentic_research_evaluation_unreadable")
        for path in named:  # every validated name of an acquired file is the file its pin holds
            pinned = scope.sources.get(str(path))
            if pinned is not None and sources.names[str(path)] != pinned.resolved:
                raise ar_types.AgenticResearchValidationError(f"agentic_research_scoring_source_changed:{path}")
        used = {"labels": labels, "neutralizer": list(neutralizers), "benchmark": list(benchmarks)}
        for role, paths in used.items():
            for path in paths:
                identity = sources.names[str(path)]
                if identity is not None and layout[role].get(identity) == SPLIT_AMBIGUOUS:
                    raise ar_types.AgenticResearchValidationError(
                        f"agentic_research_scoring_source_split_ambiguous:{role}:{identity}"
                    )
        return sources

    @property
    def sidecars(self) -> list[Path]:
        return [*self.neutralizers, *self.benchmarks, *([self.meta] if self.meta is not None else [])]

    def key(self, path: Path) -> str:
        """The file `path` resolved to when validated (the identity recorded and hashed for it)."""
        identity = self.names[str(path)]
        if identity is None:
            raise ar_types.AgenticResearchValidationError(f"agentic_research_evaluation_unreadable:{path}")
        return identity

    def split(self, role: str, path: Path) -> str | None:
        """The validated layout's split of a sidecar; only a single official split or none is ever recorded."""
        split = self.layout[role].get(self.key(path))
        if split not in (None, *_UNITY_SPLITS):
            raise ar_types.AgenticResearchValidationError(
                f"agentic_research_scoring_source_split_ambiguous:{role}:{self.key(path)}"
            )
        return split

    def require_unchanged(self) -> None:
        now = self.resolve_names([Path(name) for name in self.names])
        for name, identity in self.names.items():
            if now[name] != identity:
                raise ar_types.AgenticResearchValidationError(f"agentic_research_scoring_source_changed:{name}")
        layout = official_split_identities(self.version_root)
        for role, splits in self.layout.items():
            if layout[role] != splits:
                raise ar_types.AgenticResearchValidationError(f"agentic_research_scoring_source_changed:{role}")


def _scoring_source_inventory(
    sources: _UnitySources, *, benchmark_col: str, meta_col: str, digests: dict[str, str]
) -> list[dict[str, object]]:
    """Every Unity sidecar as the scorer will read it: role, split (official split files), resolved path, digest and
    the column it supplies. One path may serve several roles (a benchmark parquet that is also the meta-model), each
    recorded, so a replay can require every frozen role and column instead of inferring one role per path. Paths and
    splits are the ones validated before coverage (_UnitySources: the scorer's and the saved parser's rule,
    official_split_identities, with coalesced layouts refused), so every recorded split is the file's one split."""
    entries: list[dict[str, object]] = []

    def add(role: str, split: str | None, path: Path, column: str | None) -> None:
        key = sources.key(path)
        entries.append({"role": role, "split": split, "path": key, "sha256": digests[key], "column": column})

    for split, path in zip(_UNITY_SPLITS, sources.neutralizers, strict=True):
        add("neutralizer", split, path, None)
    for path in sources.benchmarks:
        add("benchmark", sources.split("benchmark", path), path, benchmark_col)
    if sources.meta is not None:
        add("meta_model", None, sources.meta, meta_col)
    return entries


def assert_model_baseline_identity(
    experiment: ExperimentRecord, payload: dict[str, object], *, data_root: Path | None = None
) -> None:
    """Reject changed auxiliary model inputs before training or reusing scored artifacts. `data_root` is the
    datasets root of the store that trains the run (store_datasets_root), so the hash is of the baseline the fit
    consumes; without it a default baseline directory is the process CWD store's. Damaged program identity is refused
    (program_workflow), never skipped as legacy."""
    if not program_workflow(experiment):
        return
    try:
        actual = resolve_model_baseline_identity(payload, data_root=data_root)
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
    evaluation["fingerprint"] = evaluation_fingerprint(evaluation)  # the one formula saved scoring also checks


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
    """The catalog's column inventory of one pinned image: every physical field name that the full pandas decode also
    names (the logical columns training and scoring read, restricted to physical spellings). A field the metadata
    decodes under another name is not a column of that spelling, and a name decoded only from another field (a
    remapped label) is absent, as it always was (`agentic_research_payout_target_missing`). Swapped physical names
    stay in the inventory: each is a logical column, read from the field the decode names it from
    (_common_label_frame). Metadata pandas cannot decode makes the catalog unreadable."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ar_types.AgenticResearchValidationError("agentic_research_parquet_backend_missing") from exc
    try:
        schema = pq.ParquetFile(parquet_source(path)).schema_arrow
        empty = schema.empty_table().to_pandas()
    except TrainingDataError:
        raise
    except Exception as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_target_catalog_unreadable:{path}") from exc
    decoded = {str(name) for name in [*empty.columns, *empty.index.names] if name is not None}
    return [str(name) for name in schema.names if str(name) in decoded]


def _common_label_frame(paths: list[Path], *, era_col: str, id_col: str, targets: list[str]) -> Any:
    """The era, id and target labels of every catalog image, concatenated in order with a fresh index, read exactly as
    every saved replay reads them (pinned_label_frame): the same logical columns, decoded with the same missing values,
    from the same pinned images. A name the inventory lacks is `agentic_research_evaluation_columns_missing`."""
    columns = list(dict.fromkeys([era_col, id_col, *targets]))
    for path in paths:
        names = set(_parquet_column_names(path))
        missing = [name for name in columns if name not in names]
        if missing:
            raise ar_types.AgenticResearchValidationError(
                f"agentic_research_evaluation_columns_missing:{path.name}:{','.join(missing)}"
            )
    try:
        return pinned_label_frame(paths, columns, era_col=era_col, id_col=id_col)
    except TrainingDataError as exc:
        if _source_changed(exc) is not None:
            raise
        raise ar_types.AgenticResearchValidationError(f"agentic_research_evaluation_unreadable:{exc}") from exc


# --------------------------------------------------------------------------- #
# Producer sources
# --------------------------------------------------------------------------- #


_CHANGED = "unity_source_changed:"


def _source_changed(exc: TrainingDataError) -> ar_types.AgenticResearchValidationError | None:
    message = str(exc)
    if not message.startswith(_CHANGED):
        return None
    path = message[len(_CHANGED) :]
    return ar_types.AgenticResearchValidationError(f"agentic_research_scoring_source_changed:{path}")


@contextmanager
def _producer_scope() -> Iterator[SourceScope]:
    """One request (unity_sources.request_scope) for every file a freeze reads; a source that changed while it was
    held is `agentic_research_scoring_source_changed:<path>`."""
    try:
        with request_scope() as scope:
            yield scope
    except TrainingDataError as exc:
        changed = _source_changed(exc)
        if changed is None:
            raise
        raise changed from exc


def _pin(scope: SourceScope, path: Path, error: str) -> PinnedSource:
    """Acquire `path` into the request before its first read (`<error>:<path>` when it cannot be opened, the change
    when it changed while being acquired)."""
    try:
        return scope.pin(path)
    except (OSError, RuntimeError) as exc:
        raise ar_types.AgenticResearchValidationError(f"{error}:{path}") from exc
    except TrainingDataError as exc:
        changed = _source_changed(exc)
        if changed is None:
            raise
        raise changed from exc


def _file_sha256(path: Path) -> str:
    """The digest of exactly the bytes every read of `path` in this producer request decoded: its held image, never a
    re-hash of whatever the path names now. A path the request never acquired fails closed (`unity_source_unpinned`);
    outside a producer request there is no image to report, so asking is a programming error."""
    held = pinned_source(Path(path))
    if held is None:
        raise RuntimeError("agentic_research_digest_outside_producer_scope")
    return held.image_identity()[0]


def _hold_name(scope: SourceScope, selected: Path, spelling: Path | None, *, name: str | None = None) -> None:
    """Hold the configured name that selected `selected` (BenchmarkSource.*_spelling) to that file for the request:
    it must name the acquired file now, and the final sweep checks it again, so a name retargeted after selection is
    a change of the source (`agentic_research_scoring_source_changed:<name>`), never a stale freeze.

    `name` is that configured name exactly as the kernel must look it up, when pathlib's `spelling` lost part of it (a
    model baseline's terminal `/` or `/.`: BaselineSelection.name). Its own lookup must reach the acquired file too.
    A terminal `/` requires a directory, so no regular file is ever reached that way: such a name is refused, by the
    lookup's error (ENOENT, ENOTDIR, ELOOP: the changed source; any other: unreadable) or as another file."""
    if spelling is None:
        return
    try:
        held = pin_alias(scope, selected, spelling)
        if name is not None and name != os.fspath(spelling):
            reached = os.stat(name)
            if (reached.st_dev, reached.st_ino) != (held.stat.st_dev, held.stat.st_ino):
                raise ar_types.AgenticResearchValidationError(f"agentic_research_scoring_source_changed:{name}")
    except TrainingDataError as exc:
        changed = _source_changed(exc)
        if changed is None:
            raise
        raise changed from exc
    except RuntimeError as exc:  # a link loop: the name no longer reaches a file
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_scoring_source_changed:{name or spelling}"
        ) from exc
    except OSError as exc:
        if exc.errno in IDENTITY_ERRNOS:
            raise ar_types.AgenticResearchValidationError(
                f"agentic_research_scoring_source_changed:{name or spelling}"
            ) from exc
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_evaluation_unreadable:{name or spelling}"
        ) from exc


def _pinned_benchmark(
    scope: SourceScope, *, data: dict[str, object], data_root: Path, root_selected: bool = False
) -> tuple[BenchmarkSource, dict[str, object]]:
    """The configured benchmark, resolved ONCE (under the root its caller selected: `root_selected`) and acquired
    (with its metadata) together with the configured names that selected them; its recorded digests are of the
    acquired images."""
    try:
        source = resolve_benchmark_source(data_config=data, data_root=data_root, root_selected=root_selected)
    except Exception as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_benchmark_invalid:{exc}") from exc
    if not source.predictions_path.is_file():
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_benchmark_predictions_missing:{source.predictions_path}"
        )
    _pin(scope, source.predictions_path, "agentic_research_evaluation_unreadable")
    _hold_name(scope, source.predictions_path, source.predictions_spelling)
    metadata_sha256 = None
    if source.metadata_path and source.metadata_path.is_file():
        _pin(scope, source.metadata_path, "agentic_research_evaluation_unreadable")
        _hold_name(scope, source.metadata_path, source.metadata_spelling)
        metadata_sha256 = _file_sha256(source.metadata_path)
    return source, {
        "mode": source.mode,
        "name": source.name,
        "pred_col": source.pred_col,
        "predictions_sha256": _file_sha256(source.predictions_path),
        "metadata_sha256": metadata_sha256,
    }


def _benchmark_identity(*, data: dict[str, object], data_root: Path) -> dict[str, object]:
    """The configured benchmark's recorded identity, from a request of its own (the resume check)."""
    with _producer_scope() as scope:
        identity = _pinned_benchmark(scope, data=data, data_root=data_root)[1]
        scope.require_unchanged()
    return identity


def _era_sort_key(value: str) -> tuple[int, str]:
    """The producer's era order: the label's digits by value, then its text. A digit int() refuses (a superscript)
    is CV's typed `training_cv_era_label_invalid` (cv.era_order_error), never a raw ValueError."""
    digits = "".join(ch for ch in value if ch.isdigit())
    try:
        return (int(digits) if digits else 0, value)
    except ValueError as exc:
        raise era_order_error("label_invalid", value) from exc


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
    # The frozen embargo is installed exactly as admitted: an integer (never a bool). A present value of any other type
    # is refused, not skipped: before repair-28 a float 16.0 installed nothing and training resolved its default 8.
    if "required_embargo_eras" in identity:
        embargo = identity["required_embargo_eras"]
        if not isinstance(embargo, int) or isinstance(embargo, bool):
            raise ar_types.AgenticResearchValidationError("agentic_research_evaluation_identity_invalid:embargo")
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
