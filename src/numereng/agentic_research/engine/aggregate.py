"""Seed-normalized recipe aggregation.

The harness keeps the per-seed clerical bookkeeping the model used to hand-track: it groups
runs that share one training recipe (ignoring seed and pure execution/naming knobs) and computes
each recipe's seed-trio statistics. This is deterministic bookkeeping, not strategy — the model
still owns belief and judgment; it just consults these aggregates instead of maintaining them.

A completed row's recipe is the one it trained (entry_recipe), resolved once per row (resolve_rows) and grouped
from that resolution (group_rows), so closeout's strict validation and its grouping consume one answer: the
`recipe_key` the round driver recorded from the validated image it dispatched, cross-checked against the run's own
verified resolved config whenever the run carries one (repair-29); else (a row written before repair-28) that
verified config; else, only for a genuinely legacy run (run_evidence), its config file as it reads now. Each row
carries that answer's provenance (`run`, `recorded`, `file`: repair-30) and the seed it trained (the run's verified
seed whenever one survives, repair-31), its metric must be carried by its run's surviving scoring events (row_score:
the current event's agreeing copies and the events a rescore superseded, repair-32), a program's baseline dispatch is
recognized by every key that names it, its exclusive action included (repair-31, 32), and every completed row
claiming one run must make the same claim before latest-by-seed grouping (run_claim_conflicts).

USAGE:
    groups = aggregate_recipes(journal_entries, configs=load_config_cache(config_dir), runs_dir=root / "runs")
    rows = resolve_rows(journal_entries, configs=configs, runs_dir=root / "runs")  # [ResolvedRow], lenient
    groups = group_rows(rows)
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from math import sqrt
from pathlib import Path
from typing import cast

from numereng.agentic_research.engine import types as ar_types
from numereng.config.training import load_training_config_json
from numereng.config.training.loader import validate_training_config_payload
from numereng.config.workspace import path_present
from numereng.features.scoring import score_events
from numereng.features.scoring.run_service import _assert_run_config_receipt
from numereng.features.training.errors import TrainingError
from numereng.features.training.repo import resolve_run_manifest_path
from numereng.features.training.run_store import compute_config_hash, strip_training_identity_noise

# Paths normalized out of a config before hashing so seed-trio runs of one recipe collapse to one
# key. The training-identity strips (the whole `output` block and the legacy `data.loading`) come
# from `strip_training_identity_noise`; on top of them we drop the seed (under either well-known
# param name, plus the experiment's own `seed_path` when the caller passes one) and the two
# pure-execution resource knobs.
_RECIPE_DROP_DOTTED = (
    ("model", "params", "random_state"),
    ("model", "params", "seed"),
    ("training", "resources", "parallel_folds"),
    ("training", "resources", "max_threads_per_worker"),
)
_RECIPE_KEY = re.compile(r"[0-9a-f]{64}")
# Fields only the run-manifest producer (run_store.build_run_manifest) writes. Since the initial release it has
# written them beside the config receipt, so a manifest carrying any of them without a receipt lost its receipt.
_PRODUCER_MANIFEST_FIELDS = ("schema_version", "run_hash", "run_type")
# A completed row's record of the scoring event its metric was read from (the round driver): the objective and the
# event digest (repair-32), and since repair-33 the predictions image that event's producer scored the objective from
# (`predictions`: {sha256, size_bytes}, or null when no producer record attributed one).
_SCORE_EVENT_KEYS = frozenset({"objective", "sha256"})
_SCORE_EVENT_KEYS_IMAGED = _SCORE_EVENT_KEYS | {"predictions"}


def score_binding(binding: object, objective: str) -> dict[str, object] | None:
    """A row's (or durable outcome's) `score_event` when well formed for `objective`: exactly the objective and a
    digest, or (repair-33) also `predictions`, an image identity or null; None when malformed."""
    if (
        not isinstance(binding, dict)
        or set(binding) not in (_SCORE_EVENT_KEYS, _SCORE_EVENT_KEYS_IMAGED)
        or binding.get("objective") != objective
        or not is_recipe_key(binding.get("sha256"))
    ):
        return None
    predictions = binding.get("predictions")
    return binding if predictions is None or score_events.is_pin(predictions) else None


def row_predictions(entry: dict[str, object]) -> dict[str, object] | None:
    """The predictions image a completed row selected (its `score_event` `predictions`, repair-33), None when the row
    binds none (written before repair-33, or no producer record attributed its event). A first holdout opening scores
    only a bound image (closeout)."""
    binding = entry.get("score_event")
    predictions = binding.get("predictions") if isinstance(binding, dict) else None
    return predictions if score_events.is_pin(predictions) else None


def is_producer_manifest(manifest: dict[str, object]) -> bool:
    """Whether a run manifest is the producer's (any _PRODUCER_MANIFEST_FIELDS key present, whatever its value): the
    evidence, independent of the digest itself, that selects the producer's identity contract (a full run_hash whose
    first 12 characters are its own run ID). A handmade legacy manifest carries none of them."""
    return any(field in manifest for field in _PRODUCER_MANIFEST_FIELDS)


def is_recipe_key(value: object) -> bool:
    """Whether `value` is a recipe digest (recipe_key's lowercase SHA-256 hexdigest)."""
    return isinstance(value, str) and _RECIPE_KEY.fullmatch(value) is not None


class RecipeEvidenceError(ValueError):
    """A completed row whose recipe evidence is present but unusable or contradictory: a present `recipe_key` that is
    not a recipe digest (null included), a row written by the repair-28 driver (it carries `journal_id`) without its
    key (whatever its run carries), a recorded key or seed its run's verified config contradicts, a program baseline
    dispatch (its round) carrying another action or label, or keyed to another recipe than the baseline round's where
    nothing but the program can say what it trained (a modern row, or a recorded key with no run evidence left), a
    damaged run (run_evidence), or a metric other than its run's surviving scored objective (`metric`). In-run readers
    skip the row; closeout refuses it (`journal_entry_invalid:<line>:recipe`, or `:metric`)."""


# Where a row's recipe came from (ResolvedRow.provenance): its run's verified resolved config (`run`), the digest the
# round driver recorded with no run evidence left (`recorded`), or a legacy row's config file as it reads now
# (`file`): only the first two are independent of the file a prompt shows.
PROVENANCE_RUN, PROVENANCE_RECORDED, PROVENANCE_FILE = "run", "recorded", "file"


@dataclass(frozen=True)
class ResolvedRow:
    """One completed journal row with the recipe it trained, where that answer came from, and the seed it trained: its
    run's verified seed whenever the run carries one (a legacy row that recorded none included), else the row's own
    integer seed, else None (genuinely unknown)."""

    entry: dict[str, object]
    recipe_key: str
    provenance: str
    seed: int | None = None
    unproven: bool = False  # a legacy metric no surviving scoring event of its run carries (row_score)


@dataclass(frozen=True)
class BaselineDispatch:
    """A program's baseline-round dispatch (boundary.program_baseline_dispatch): the deterministic round config's
    recipe and the round that dispatch is, round 1 (the driver makes the first round the baseline), with its label and
    the action the driver gives it. Every key the driver gives this dispatch alone identifies it: its round number, its
    label and its action (`baseline`: the driver gives it to the first round only); the row's round, label and action
    must then all agree with it. The config filename is not an identity: what the dispatch trained is bound by its
    recipe."""

    recipe_key: str
    round: int
    round_label: str
    action: str = "baseline"

    def named_by(self, entry: dict[str, object]) -> tuple[bool, bool]:
        """(the row is this dispatch, every identity key it carries agrees) for one completed row: its round (the
        integer the driver wrote, compared type-sensitively: true or 1.0 is not round 1), its label or its action names
        the dispatch; then its round, its label when present and its action must all be the dispatch's. Before
        repair-32 the action did not name it, so a deleted baseline run's row moved to round 99 / r099 while keeping
        action `baseline` stood as a nine-epoch baseline in the prompt and at closeout."""
        round_value = entry.get("round")
        is_round = type(round_value) is int and round_value == self.round
        label = entry.get("round_label")
        named = is_round or label == self.round_label or entry.get("action") == self.action
        agrees = (
            is_round
            and entry.get("action") == self.action
            and ("round_label" not in entry or label == self.round_label)
        )
        return named, agrees


@dataclass(frozen=True)
class RunEvidence:
    """A run's own verified evidence (run_evidence): the recipe and seed of its receipted resolved config, that
    validated image, and its manifest."""

    recipe_key: str
    seed: int | None
    image: dict[str, object]
    manifest: dict[str, object]


@dataclass(frozen=True)
class RecipeGroup:
    recipe_key: str
    representative_config: str
    seeds: tuple[int | None, ...]
    per_seed: tuple[dict[str, object], ...]
    trio_mean: float
    trio_fnc_mean: float | None
    count: int
    bmc_std: float | None
    run_ids: tuple[str, ...]


def recipe_key(config: dict[str, object], *, seed_path: str | None = None) -> str:
    """Hash a config with seed + execution/naming knobs stripped (one key per training recipe).

    ``seed_path`` is the experiment's dotted seed location (manifest ``agentic_research_seed_path``);
    it is stripped alongside the well-known names so a model family with its own seed param name
    still collapses its trio to one recipe.
    """
    stripped = strip_training_identity_noise(deepcopy(config))
    drops: tuple[tuple[str, ...], ...] = _RECIPE_DROP_DOTTED
    if seed_path:
        drops = (*drops, tuple(seed_path.split(".")))
    for parts in drops:
        cursor: object = stripped
        for part in parts[:-1]:
            cursor = cursor.get(part) if isinstance(cursor, dict) else None
        if isinstance(cursor, dict):
            cursor.pop(parts[-1], None)
    return compute_config_hash(stripped)


def load_config_cache(config_dir: Path) -> dict[str, dict[str, object]]:
    """Load every config file once into a {filename: config} cache (loaders are shared callers)."""
    cache: dict[str, dict[str, object]] = {}
    if not config_dir.is_dir():
        return cache
    for path in sorted(config_dir.glob("*.json")):
        try:
            cache[path.name] = load_training_config_json(path)
        except Exception:
            continue
    return cache


def config_seed(payload: dict[str, object], *, seed_path: str | None = None) -> int | None:
    """The seed a config image trains under: the experiment's seed path first, then the known names (LGBM
    `random_state`, NN `seed`). Recipe keys strip exactly these, so a key and this seed together name a trained run."""
    for dotted in (seed_path, ar_types.DEFAULT_SEED_PATH, "model.params.seed"):
        seed = ar_types.get_dotted(payload, dotted) if dotted else None
        if isinstance(seed, int) and not isinstance(seed, bool):
            return seed
    return None


def entry_recipe(
    entry: dict[str, object],
    *,
    configs: dict[str, dict[str, object]],
    seed_path: str | None = None,
    runs_dir: Path | None = None,
    baseline: BaselineDispatch | None = None,
    objective: str | None = None,
) -> ResolvedRow | None:
    """The recipe a completed row trained, its provenance and its seed, never re-derived from a mutable filename when
    evidence exists.

    1. A present `recipe_key` (the round driver's key of the validated image it dispatched, repair-28) must be a
       lowercase SHA-256 digest; null or anything else present is RecipeEvidenceError, never read as absence. A row
       the repair-28 driver wrote (it carries `journal_id`) without one is RecipeEvidenceError whatever its run holds.
    2. The run's own evidence (run_evidence) is consulted for every row. When it yields a key, a recorded key must
       equal it, and the run's verified seed must be the row's (a modern row's seed always; a legacy row's when it
       records one): a conflict is RecipeEvidenceError. The verified seed is the row's seed (ResolvedRow.seed) even
       where a legacy row recorded none. Damaged run evidence is RecipeEvidenceError either way. Provenance `run`.
    3. A recorded key with no run evidence is the row's recipe (`recorded`).
    4. Only a legacy row with neither keeps the association it always had: its config file as it reads now (`file`, a
       comparison of the file with itself). None when that file is absent or invalid.
    `objective` is the experiment's scored objective (context.primary_metric): the row's metric must be a value its
    run's surviving scoring evidence carries (row_score: the bound event of a modern row, any surviving event of a
    legacy row, else `unproven`); no surviving evidence leaves the claim alone.
    `baseline` is the program's baseline dispatch (boundary.program_baseline_dispatch): a row whose round or label is
    that dispatch's must carry its round, label and action, and must have trained its recipe wherever only the program
    can say what that dispatch trained: a modern row always, and any row whose recipe is a recorded key with no run
    evidence left. A legacy row's verified run recipe is what it trained; a file-only one is the documented residual.

    Before repair-29 a recorded digest returned before the run was read; before repair-30 a run's verified seed was
    discarded (one run journaled at 42 and 99 counted as two seeds), a modern row without its key passed beside a
    receipt, and a deleted baseline run left its edited file and digest as the baseline's recipe. Before repair-31 the
    baseline check needed both a `journal_id` and the `baseline` action, so removing the id or relabelling round 1 as
    `train` let a deleted baseline run's nine-epoch digest stand as trained; a row's metric (0.91) stood against its
    run's scored 0.11; and a legacy row whose seed was removed grouped its verified seed-42 run as a second, unknown
    seed."""
    present = "recipe_key" in entry
    recorded = entry.get("recipe_key")
    modern = "journal_id" in entry
    if (present and not is_recipe_key(recorded)) or (modern and not present):
        raise RecipeEvidenceError("recipe_key")
    run_id = entry.get("run_id")
    run_dir = runs_dir / run_id if runs_dir is not None and isinstance(run_id, str) and run_id.strip() else None
    evidence = run_evidence(run_dir, seed_path=seed_path) if run_dir is not None else None
    raw_seed = entry.get("seed")
    seed = raw_seed if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
    if evidence is not None:
        if present and evidence.recipe_key != recorded:
            raise RecipeEvidenceError("recipe_conflict")
        if (raw_seed is not None or modern) and ar_types.json_identity(raw_seed) != ar_types.json_identity(
            evidence.seed
        ):
            raise RecipeEvidenceError("seed_conflict")
        resolved = ResolvedRow(entry, evidence.recipe_key, PROVENANCE_RUN, evidence.seed)
    elif present:
        resolved = ResolvedRow(entry, str(recorded), PROVENANCE_RECORDED, seed)
    else:
        name = entry.get("config")
        config = configs.get(name) if isinstance(name, str) else None
        if config is None:
            return None
        resolved = ResolvedRow(entry, recipe_key(config, seed_path=seed_path), PROVENANCE_FILE, seed)
    if run_dir is not None and objective is not None and not row_score(entry, run_dir, objective):
        resolved = ResolvedRow(entry, resolved.recipe_key, resolved.provenance, resolved.seed, unproven=True)
    if baseline is not None:
        named, fully = baseline.named_by(entry)
        program_only = modern or resolved.provenance == PROVENANCE_RECORDED
        if named and (not fully or (program_only and resolved.recipe_key != baseline.recipe_key)):
            raise RecipeEvidenceError("baseline_recipe")
    return resolved


def row_score(entry: dict[str, object], run_dir: Path, objective: str) -> bool:
    """Whether a completed row's metric is its run's scored `objective` (score_events: the run's current scoring event,
    every surviving copy of it agreeing or an interrupted producer write the log explains, and every logged event).
    False is unproven, which in-run readers skip and closeout accepts only against a reconciled sealed single-run
    result (evidence._admit_unproven):
    - a legacy row (no `score_event`) whose metric no surviving event carries;
    - a row recording its event whose digest resolves to no surviving event (an unresolved digest is no proof, its
      verified claim declined: before repair-33 a modern row whose copies were all removed was accepted, so an edited
      0.91 sealed beside its run's surviving champion 1.189);
    - a row recording the image its event scored (`predictions`, repair-33) when no producer record of that event
      survives to attribute it.
    True when proven, or (legacy rows only) when no scoring evidence of the run survives at all (the claim stands
    alone: the documented total-erasure residual). RecipeEvidenceError, each a refusal:
    - `run_metrics` (a malformed copy or log line), `run_metrics_inconsistent` (surviving copies disagree beyond an
      interrupted write), `run_metric_invalid` (an event's objective is present but not a finite number);
    - a row recording its event that is malformed or names another objective (`score_event`), whose event survives
      with another value or none at the objective (`metric`), or whose recorded image no surviving producer record of
      that event attributes (`score_event`)."""
    try:
        current, logged = score_events.run_events(run_dir)
    except score_events.ScoreEventError as exc:
        raise RecipeEvidenceError(str(exc)) from exc
    events = [event for event in (current, *logged) if event is not None]
    claimed = ar_types.optional_float(entry.get("metric"))
    if "score_event" in entry:
        binding = score_binding(entry["score_event"], objective)
        if binding is None:
            raise RecipeEvidenceError("score_event")
        named = next((event for event in events if event.sha256 == binding["sha256"]), None)
        if named is None:
            return False
        if _event_value(named, objective) != claimed:
            raise RecipeEvidenceError("metric")
        if binding.get("predictions") is None:
            return True
        try:
            attributed = score_events.attributions(run_dir, named.sha256, objective)
        except score_events.ScoreEventError as exc:
            raise RecipeEvidenceError(str(exc)) from exc
        if not attributed:
            return False
        if not any(ar_types.json_identity(pin) == ar_types.json_identity(binding["predictions"]) for pin in attributed):
            raise RecipeEvidenceError("score_event")
        return True
    if not events:
        return True
    values = [_event_value(event, objective) for event in events]
    return any(value == claimed for value in values)


def _event_value(event: score_events.ScoreEvent, objective: str) -> float | None:
    """The event's finite value at `objective`; None when it records none there; RecipeEvidenceError
    (`run_metric_invalid`) for a present value that is not a finite number."""
    try:
        value = score_events.objective_value(event.metrics, objective)
    except score_events.ScoreEventError as exc:
        raise RecipeEvidenceError(str(exc)) from exc
    return None if value is score_events.ABSENT else float(cast(float, value))


def entry_recipe_key(
    entry: dict[str, object],
    *,
    configs: dict[str, dict[str, object]],
    seed_path: str | None = None,
    runs_dir: Path | None = None,
) -> str | None:
    """The recipe key of entry_recipe (None when it resolves none)."""
    resolved = entry_recipe(entry, configs=configs, seed_path=seed_path, runs_dir=runs_dir)
    return None if resolved is None else resolved.recipe_key


def run_identity(run_dir: Path, *, seed_path: str | None = None) -> tuple[str, int | None] | None:
    """The (recipe, seed) of run_evidence, or None for genuine legacy evidence."""
    evidence = run_evidence(run_dir, seed_path=seed_path)
    return None if evidence is None else (evidence.recipe_key, evidence.seed)


def run_evidence(run_dir: Path, *, seed_path: str | None = None) -> RunEvidence | None:
    """The recipe and seed a run trained, from its own evidence: `resolved.json` verified against run.json's config
    receipt by the saved APIs' rule (run_service._assert_run_config_receipt), validated by the training contract,
    keyed (recipe_key) and its seed read (config_seed), both from that one verified image.

    A manifest that names a `run_id` must name this run (the directory it was read from): the producer writes its own
    ID, so a copied or renamed manifest is another run's evidence (repair-30), whether or not it carries a receipt.
    None only for genuine legacy evidence: no run.json entry and no resolved.json (lstat, so a dangling link is an
    entry), or a handmade run.json object with no receipt, none of the producer's fields and no resolved.json beside
    it. Everything else unusable is RecipeEvidenceError, never a fallback to the config file: a run.json entry that
    is not a readable regular file (a dangling link, a directory), a deleted run.json beside resolved.json, a missing
    receipt beside resolved.json or on a producer-shaped manifest, an unreadable or non-object file, a malformed or
    mismatched receipt, an invalid config, or an ancestor whose absence cannot be proved (path_present)."""
    manifest_path = resolve_run_manifest_path(run_dir)
    resolved_path = run_dir / "resolved.json"
    try:
        manifest_present = path_present(manifest_path)
        resolved_present = path_present(resolved_path)
    except OSError as exc:
        raise RecipeEvidenceError("run_manifest") from exc
    if not manifest_present:
        if resolved_present:
            raise RecipeEvidenceError("run_manifest")
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RecipeEvidenceError("run_manifest") from exc
    if not isinstance(manifest, dict):
        raise RecipeEvidenceError("run_manifest")
    if "run_id" in manifest and manifest["run_id"] != run_dir.name:
        raise RecipeEvidenceError("run_manifest_identity")
    receipt = manifest.get("config", {})
    if isinstance(receipt, dict) and "path" not in receipt and "hash" not in receipt:
        if resolved_present or is_producer_manifest(manifest):
            raise RecipeEvidenceError("run_config_receipt")
        return None
    try:
        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RecipeEvidenceError("run_config") from exc
    if not isinstance(resolved, dict):
        raise RecipeEvidenceError("run_config")
    try:
        _assert_run_config_receipt(manifest, resolved)
        image = validate_training_config_payload(resolved)
    except (TrainingError, ValueError) as exc:  # a malformed or mismatched receipt; a config the contract refuses
        raise RecipeEvidenceError("run_config") from exc
    return RunEvidence(recipe_key(image, seed_path=seed_path), config_seed(image, seed_path=seed_path), image, manifest)


def progress_bound(state: dict[str, object]) -> int | None:
    """The last round the state's own progress can have journaled a completed training row in: its next round minus
    one, or that next round while a reservation or accepted finish of it is still pending (its rows may be appended
    before the state advances). None where the state records no progress (the rule closeout's terminal finish
    reconciliation uses: neither a last round label nor a resolved finish, e.g. a state written outside the research
    driver, whose loaded `next_round_number` is only memory.apply_state_defaults' 1) or no integer next round, so no
    bound applies."""
    next_round = state.get("next_round_number")
    recorded = state.get("last_round_label") is not None or state.get("finish_resolved") is True
    if not recorded or type(next_round) is not int:
        return None
    pending = [state.get("pending_round"), state.get("pending_finish")]
    current = ar_types.json_identity(next_round)
    open_now = any(
        isinstance(record, dict) and ar_types.json_identity(record.get("round_number")) == current for record in pending
    )
    return next_round if open_now else next_round - 1


def within_progress(entry: dict[str, object], last_round: int | None) -> bool:
    """Whether a completed row's round is one the state's progress (progress_bound) can have journaled: an integer in
    1..last_round, or anything when no bound applies. Every reader that trusts rows (the prompt, finish eligibility,
    closeout) applies it before a row is grouped; before repair-33 only closeout did, so a baseline row relabelled
    train/99/r099 was advertised to the model as trained."""
    round_value = entry.get("round")
    return last_round is None or (type(round_value) is int and 1 <= round_value <= last_round)


def resolve_rows(
    entries: list[dict[str, object]],
    *,
    configs: dict[str, dict[str, object]],
    seed_path: str | None = None,
    runs_dir: Path | None = None,
    baseline: BaselineDispatch | None = None,
    objective: str | None = None,
    last_round: int | None = None,
) -> list[ResolvedRow]:
    """Each groupable completed row with the recipe it trained (entry_recipe), resolved once. Lenient, as every in-run
    reader is: a row without a readable config file, a metric or usable recipe evidence is skipped, and so is every
    row of a run its rows claim differently (run_claim_conflicts). Closeout resolves strictly, refusing them, and
    groups its own resolution with group_rows. A row outside the state's progress (`last_round`, within_progress) is
    skipped too."""
    rows: list[ResolvedRow] = []
    for entry in entries:
        if not _groupable(entry, configs) or not within_progress(entry, last_round):
            continue
        try:
            resolved = entry_recipe(
                entry,
                configs=configs,
                seed_path=seed_path,
                runs_dir=runs_dir,
                baseline=baseline,
                objective=objective,
            )
        except RecipeEvidenceError:
            continue
        if resolved is not None and not resolved.unproven:
            rows.append(resolved)
    conflicted = {rows[index].entry.get("run_id") for index in run_claim_conflicts(rows)}
    return [row for row in rows if row.entry.get("run_id") not in conflicted]


# The facts one completed row claims about its run beside its recipe and seed: one run scored once.
_RUN_CLAIM_FIELDS = ("metric", "fnc", "benchmark_corr")


def run_claim_conflicts(rows: list[ResolvedRow]) -> list[int]:
    """Indexes of the rows that contradict another row claiming the same run: another recipe, seed (the resolved,
    verified seed: ResolvedRow.seed) or score (type-sensitive), or another `journal_id` than any earlier row of that
    run recorded (one dispatch journals once). Every row is compared with all earlier claims of its run, not just the
    first: identical legacy claims (no id) are one claim. Latest-by-seed grouping happens only after this, so a run
    re-claimed at seed 99 is never a second seed and a re-claimed metric never replaces the first (before repair-30:
    0.11 and 0.89 counted as two seeds, mean 0.50, or 0.89 replaced 0.11; before repair-31 a leading legacy row hid two
    later rows of that run under different ids). Distinct runs at one seed stay the genuine latest-by-seed case."""
    first: dict[str, ResolvedRow] = {}
    ids: dict[str, set[str]] = {}
    conflicts: list[int] = []
    for index, row in enumerate(rows):
        run_id = row.entry.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            continue
        earlier = first.setdefault(run_id, row)
        recorded = ids.setdefault(run_id, set())
        identity = ar_types.json_identity(row.entry["journal_id"]) if "journal_id" in row.entry else None
        if earlier is not row and (
            earlier.recipe_key != row.recipe_key
            or earlier.seed != row.seed
            or (identity is not None and recorded and identity not in recorded)
            or any(
                ar_types.json_identity(earlier.entry.get(key)) != ar_types.json_identity(row.entry.get(key))
                for key in _RUN_CLAIM_FIELDS
            )
        ):
            conflicts.append(index)
        if identity is not None:
            recorded.add(identity)
    return conflicts


def group_rows(rows: list[ResolvedRow]) -> list[RecipeGroup]:
    """Group resolved rows; one per-seed row per distinct seed (ResolvedRow.seed: the run's verified seed wherever
    one survives, so a legacy row whose seed was removed still groups with its verified seed), the latest completed
    row winning. A genuinely unknown seed is its own group slot. Each per-seed row carries its provenance and the
    predictions image it was selected on (row_predictions; None when unbound)."""
    grouped: dict[str, dict[object, dict[str, object]]] = {}
    for row in rows:
        entry = row.entry
        seed = row.seed
        # Latest completed entry for a (recipe, seed) wins; entries arrive in chronological order.
        grouped.setdefault(row.recipe_key, {})[seed if seed is not None else "_none"] = {
            "seed": seed,
            "bmc": ar_types.optional_float(entry.get("metric")),
            "fnc": ar_types.optional_float(entry.get("fnc")),
            "config": entry.get("config"),
            "run_id": entry.get("run_id"),
            "provenance": row.provenance,
            "predictions": row_predictions(entry),
        }
    groups = [_build_group(key, list(by_seed.values())) for key, by_seed in grouped.items()]
    groups.sort(key=lambda group: group.trio_mean, reverse=True)
    return groups


def aggregate_recipes(
    entries: list[dict[str, object]],
    *,
    configs: dict[str, dict[str, object]],
    seed_path: str | None = None,
    runs_dir: Path | None = None,
    baseline: BaselineDispatch | None = None,
    objective: str | None = None,
    last_round: int | None = None,
) -> list[RecipeGroup]:
    """Group completed journal entries by the recipe each trained: group_rows over the lenient resolve_rows."""
    return group_rows(
        resolve_rows(
            entries,
            configs=configs,
            seed_path=seed_path,
            runs_dir=runs_dir,
            baseline=baseline,
            objective=objective,
            last_round=last_round,
        )
    )


def is_groupable(entry: dict[str, object]) -> bool:
    """Whether a journal line is a completed training row (finish lines and other statuses are not grouped)."""
    return entry.get("status") == "completed" and entry.get("action") != "finish"


def _groupable(entry: dict[str, object], configs: dict[str, dict[str, object]]) -> bool:
    name = entry.get("config")
    return (
        is_groupable(entry)
        and isinstance(name, str)
        and name in configs
        and ar_types.optional_float(entry.get("metric")) is not None
    )


def observed_seed_noise(groups: list[RecipeGroup]) -> float | None:
    """Pooled within-recipe SD of per-seed BMC across recipes with >=2 seeds (None until available)."""
    pairs: list[tuple[float, float]] = []
    contributing = 0
    for group in groups:
        if group.count < 2:
            continue
        contributing += 1
        for row in group.per_seed:
            bmc = ar_types.optional_float(row.get("bmc"))
            if bmc is not None:
                pairs.append((bmc, group.trio_mean))
    dof = len(pairs) - contributing
    if dof <= 0:
        return None
    deviations = [bmc - mean for bmc, mean in pairs]
    return ar_types.finite_root_mean_square(
        pairs, dof, plain=lambda: sqrt(sum(value * value for value in deviations) / dof)
    )


def group_for_config(
    groups: list[RecipeGroup],
    config_name: str,
    configs: dict[str, dict[str, object]],
    *,
    seed_path: str | None = None,
) -> RecipeGroup | None:
    """Return the recipe group a given config belongs to, if it has been scored."""
    config = configs.get(config_name)
    if config is None:
        return None
    key = recipe_key(config, seed_path=seed_path)
    return next((group for group in groups if group.recipe_key == key), None)


def _build_group(key: str, rows: list[dict[str, object]]) -> RecipeGroup:
    bmcs = [float(row["bmc"]) for row in rows]
    fncs = [float(row["fnc"]) for row in rows if isinstance(row.get("fnc"), (int, float))]
    best = max(rows, key=lambda row: float(row["bmc"]))
    trio_mean = ar_types.finite_mean(bmcs)
    return RecipeGroup(
        recipe_key=key,
        representative_config=str(best["config"]),
        seeds=tuple(row["seed"] for row in rows),  # type: ignore[misc]
        per_seed=tuple(rows),
        trio_mean=trio_mean,
        trio_fnc_mean=ar_types.finite_mean(fncs) if fncs else None,
        count=len(rows),
        bmc_std=_sample_std(bmcs),
        run_ids=tuple(str(row["run_id"]) for row in rows if row.get("run_id")),
    )


def _sample_std(values: list[float]) -> float | None:
    """The sample standard deviation of finite values, always finite (ar_types.finite_root_mean_square: the
    unchanged ordinary expression whenever finite, so every published value is bit-identical, else exact; a genuinely
    unrepresentable spread is `aggregate_unrepresentable`). Before repair-33 two equal values of 1e308 had a
    standard deviation of Infinity and +-1e200 raised a raw OverflowError."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    exact_mean = sum((Fraction(value) for value in values), Fraction(0)) / len(values)
    pairs = [(value, exact_mean) for value in values]
    return ar_types.finite_root_mean_square(
        pairs, len(values) - 1, plain=lambda: sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
    )
