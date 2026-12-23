"""Reserved-run recovery: what a durable seed outcome may claim about the run it reserved and the score it read.

One rule set, shared by resume (loop._execute_round) and incomplete closeout (evidence._reconcile_journal), so a
recovered outcome is consumed only when the independent records of its dispatch still agree with it:
- the reserved run's identity (dispatched_identity: the surviving top-level reservation, the run's own manifest and
  verified config, a producer manifest's whole identity, the recorded recipe and seed);
- the run's scoring event (run_score_event: every surviving copy of its current score agreeing; event_metric: the
  objective a finite number by the one number rule) and, for a completed outcome, its recorded metric carried by
  that event or, for an outcome recorded before repair-32, by any surviving event of the run (outcome_score);
- its reservation (reservation_conflict: the raw stored decision, the surviving top-level run reservation and
  every dispatched slot agree with one execution of that decision) and its producer shape (outcome_shape).

USAGE:
    recipe, seed = dispatched_identity(root, saved, payload, seed=seed, seed_path=path, surviving=run_id)
    verify_completed_outcome(root, stored, seed_key="default", seed_path=path, objective=metric, experiment_id=exp)
    event = run_score_event(root, run_id); value = event_metric(event, objective, run_id=run_id)
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from numereng.agentic_research.engine import aggregate, boundary
from numereng.agentic_research.engine import types as ar_types
from numereng.agentic_research.engine.types import AgenticResearchValidationError
from numereng.features.scoring import score_events

# --------------------------------------------------------------------------- #
# The run's scoring event
# --------------------------------------------------------------------------- #


def run_score_event(root: Path, run_id: str) -> score_events.ScoreEvent | None:
    """The run's current scoring event (score_events.current_event), None when no copy survives; a malformed or
    disagreeing copy is `agentic_research_primary_score_invalid:<run>`."""
    try:
        return score_events.current_event(root / "runs" / run_id)
    except score_events.ScoreEventError as exc:
        raise AgenticResearchValidationError(f"agentic_research_primary_score_invalid:{run_id}") from exc


def event_value(event: score_events.ScoreEvent | None, objective: str, *, run_id: str) -> float | None:
    """The event's finite value at `objective`, None when there is no event or no value there; a present value that
    is not a finite number (a Boolean, null, string or non-finite value) is `primary_score_invalid:<run>`."""
    if event is None:
        return None
    try:
        value = score_events.objective_value(event.metrics, objective)
    except score_events.ScoreEventError as exc:
        raise AgenticResearchValidationError(f"agentic_research_primary_score_invalid:{run_id}") from exc
    return None if value is score_events.ABSENT else float(value)  # type: ignore[arg-type]


def event_metric(event: score_events.ScoreEvent | None, objective: str, *, run_id: str) -> float:
    """event_value, required: no event or no value is `primary_score_missing:<run>`."""
    value = event_value(event, objective, run_id=run_id)
    if value is None:
        raise AgenticResearchValidationError(f"agentic_research_primary_score_missing:{run_id}")
    return value


def event_binding(root: Path, run_id: str, event: score_events.ScoreEvent, objective: str) -> dict[str, object]:
    """The record a completed row keeps of the event its metric was read from (`score_event`): the objective, the
    event digest and (repair-33) the predictions image that event's producer scored the objective from
    (score_events.current_attribution, the latest producer record of the event; null when none attributes one, which
    a first holdout opening refuses as unverifiable). Read before the champion advances, so the selection is bound to
    the image its search score came from; a malformed log is `primary_score_invalid:<run>`. Before repair-33 only the
    metrics digest was bound, so replacing just the holdout eras' predictions (search metrics unchanged) opened the
    replacement."""
    try:
        pin = score_events.current_attribution(root / "runs" / run_id, event, objective)
    except score_events.ScoreEventError as exc:
        raise AgenticResearchValidationError(f"agentic_research_primary_score_invalid:{run_id}") from exc
    return {"objective": objective, "sha256": event.sha256, "predictions": pin}


def outcome_score(root: Path, stored: dict[str, object], *, objective: str) -> None:
    """A completed outcome's metric is a score of its run: with its recorded event (`score_event`, repair-32) the row
    rule (aggregate.row_score: that very event, current or logged, at exactly this objective with exactly this value
    and, when it records one, an image a surviving producer record of that event attributes); without one, the value
    of some surviving event of the run. Else `agentic_research_pending_run_score_changed:<run>` (a malformed or
    invalid score record, or an unresolved one, included). Before repair-32 a stored completed baseline outcome edited
    from 0.11 to 0.91 before its append was journaled as 0.91 and its reservation cleared."""
    run_id = str(stored.get("run_id"))
    changed = AgenticResearchValidationError(f"agentic_research_pending_run_score_changed:{run_id}")
    claimed = ar_types.optional_float(stored.get("metric"))
    if claimed is None:
        raise changed
    run_dir = root / "runs" / run_id
    if "score_event" in stored:
        try:
            proven = aggregate.row_score(stored, run_dir, objective)
        except aggregate.RecipeEvidenceError as exc:
            raise changed from exc
        if not proven:
            raise changed
        return
    try:
        current, logged = score_events.run_events(run_dir)
        values = [score_events.objective_value(event.metrics, objective) for event in (current, *logged) if event]
    except score_events.ScoreEventError as exc:
        raise changed from exc
    if claimed not in values:
        raise changed


def _bound_event(root: Path, stored: dict[str, object], objective: str) -> score_events.ScoreEvent | None:
    """The event a completed outcome's `score_event` names (outcome_score proved it survives), else None."""
    binding = aggregate.score_binding(stored.get("score_event"), objective)
    if binding is None:
        return None
    current, logged = score_events.run_events(root / "runs" / str(stored.get("run_id")))
    return next((event for event in (current, *logged) if event and event.sha256 == binding["sha256"]), None)


# --------------------------------------------------------------------------- #
# The reserved run's identity
# --------------------------------------------------------------------------- #


def dispatched_identity(
    root: Path,
    saved: dict[str, object] | None,
    payload: dict[str, object] | Callable[[], dict[str, object]],
    *,
    seed: int | None,
    seed_path: str | None,
    surviving: str | None = None,
) -> tuple[str, int | None]:
    """The recipe and seed this seed's completed row will carry (aggregate.entry_recipe_key), recovered together.

    A fresh dispatch is `payload`, the validated image this round dispatches (or a loader of it): its recipe key and
    the requested trio seed, else the image's own seed. A run already reserved is what completes, never this reread
    of a mutable file:
    - the identity recorded with its reservation (recipe and seed of the image it dispatched, persisted `prepared`
      before the run ID was reserved); present but malformed (a non-digest key, a missing seed) is
      `agentic_research_pending_run_config_invalid:<run>`;
    - its run's verified resolved config (aggregate.run_identity) whenever the run carries one: the recorded identity,
      and a trio slot's requested seed, must be exactly that run's recipe and seed before any metric is read, else
      `agentic_research_pending_run_identity_changed:<run>`; damaged run evidence is `pending_run_config_invalid`;
    - a reservation written before repair-28 (no recorded identity) takes the run's identity, else this image's.
    The reserved run is reconciled with the independent records of the same dispatch before any metric is read:
    `surviving` (the persisted top-level `_pending_run_id`, when no other seed claims it) must be the reserved run;
    the run's manifest must name its own directory (aggregate.run_evidence); and a producer manifest
    (aggregate.is_producer_manifest: any producer field present, selected independently of the digest) must carry the
    producer's whole identity before any metric is read: a full lowercase SHA-256 `run_hash` whose first 12
    characters are the reserved run, its own `run_id` equal to it, and the hash of exactly the run's verified config
    (boundary.intended_run_hash). Else `pending_run_identity_changed:<run>`. A handmade legacy manifest (no producer
    field) keeps the directory and receipt checks.
    Before repair-29 the seed was reread from the file and the recorded key and run were each accepted unchecked;
    before repair-30 a same-recipe, same-seed substitute run was accepted although the top-level reservation still
    named the original run; before repair-31 the digest was checked only when it already had the right length and
    prefix (moved here from the loop by repair-32 so a restored completed outcome is held to the same rule)."""

    def image() -> dict[str, object]:
        return payload() if callable(payload) else payload

    reserved = ar_types.optional_str(saved.get("run_id")) if saved is not None else None
    if reserved is None or saved is None:
        return aggregate.recipe_key(image(), seed_path=seed_path), (
            seed if seed is not None else aggregate.config_seed(image(), seed_path=seed_path)
        )
    changed = AgenticResearchValidationError(f"agentic_research_pending_run_identity_changed:{reserved}")
    if surviving is not None and surviving != reserved:
        raise changed
    invalid = AgenticResearchValidationError(f"agentic_research_pending_run_config_invalid:{reserved}")
    recorded: tuple[str, int | None] | None = None
    if "recipe_key" in saved:
        key, recorded_seed = saved.get("recipe_key"), saved.get("seed")
        if not aggregate.is_recipe_key(key) or "seed" not in saved:
            raise invalid
        if recorded_seed is not None and (not isinstance(recorded_seed, int) or isinstance(recorded_seed, bool)):
            raise invalid
        recorded = (str(key), recorded_seed)
    try:
        evidence = aggregate.run_evidence(root / "runs" / reserved, seed_path=seed_path)
    except aggregate.RecipeEvidenceError as exc:
        if str(exc) == "run_manifest_identity":
            raise changed from exc
        raise invalid from exc
    verified = (evidence.recipe_key, evidence.seed) if evidence is not None else None
    if evidence is not None and aggregate.is_producer_manifest(evidence.manifest):
        run_hash = evidence.manifest.get("run_hash")
        if (
            not isinstance(run_hash, str)
            or not aggregate.is_recipe_key(run_hash)  # the producer's lowercase SHA-256 hexdigest
            or run_hash[:12] != reserved
            or evidence.manifest.get("run_id") != reserved
            or boundary.intended_run_hash(evidence.image) != run_hash
        ):
            raise changed
    if seed is not None and ar_types.json_identity((recorded or verified or (None, seed))[1]) != ar_types.json_identity(
        seed
    ):
        raise changed
    if verified is not None:
        if recorded is not None and ar_types.json_identity(recorded) != ar_types.json_identity(verified):
            raise changed
        return verified
    if recorded is not None:
        return recorded
    return aggregate.recipe_key(image(), seed_path=seed_path), (
        seed if seed is not None else aggregate.config_seed(image(), seed_path=seed_path)
    )


# --------------------------------------------------------------------------- #
# Restored outcomes and reservation slots
# --------------------------------------------------------------------------- #


def verify_completed_outcome(
    root: Path,
    stored: dict[str, object],
    *,
    seed_key: str,
    seed_path: str | None,
    objective: str,
    experiment_id: str,
    surviving: str | None = None,
    champion: object = None,
    diagnostics: Callable[[str, dict[str, object]], tuple[float | None, float | None]] | None = None,
) -> None:
    """A durable completed seed outcome is consumed (journaled, or reconciled by closeout) only when its dispatch's
    independent records still agree with it:
    - its producer shape (outcome_shape: a 32-hex journal_id, a UTC stamp, a finite non-negative duration);
    - it names a run, which is FINISHED and owned by this experiment (assert_run_resumable), with the reserved run's
      whole identity (dispatched_identity, the rule a prepared reservation is resumed by: the slot's seed for a trio
      slot, the surviving top-level reservation, the run's manifest and verified config, a producer manifest's
      digest); each claim the outcome records (its recipe key, its seed) is compared with that identity on its own
      (`pending_run_identity_changed:<run>`), and an outcome carrying a modern marker (`journal_id` or `score_event`:
      every such producer records both) without its recipe key or seed is `pending_run_config_invalid:<run>`; a
      legacy outcome recording no identity whose run carries no verified config (a hand-named or pre-repair-28
      reservation) has no identity to compare and keeps the remaining checks;
    - its metric is a score of that run (outcome_score);
    - its diagnostics agree with what independently establishes them: the state's champion naming this run requires
      the outcome to be that champion with that metric, and the bound event (`diagnostics(run, metrics)`: the FNC and
      benchmark correlation the driver derives from it) fixes the benchmark correlation and, where the event carries
      one, the FNC (an FNC only a report row witnessed is kept). Else `pending_run_score_changed:<run>`.
    Before repair-32 a restored completed outcome was journaled as stored; before repair-33 removing only its recipe
    key let a seed of 999 stand against the run's verified 42, and a champion was journaled as a non-champion with an
    invented FNC 0.987 and benchmark correlation 0.876."""
    run_id = ar_types.optional_str(stored.get("run_id"))
    if run_id is None:
        raise AgenticResearchValidationError("agentic_research_pending_run_identity_changed:none")
    outcome_shape(stored, label=run_id)
    assert_run_resumable(root, run_id, experiment_id=experiment_id)
    if ("journal_id" in stored or "score_event" in stored) and not {"recipe_key", "seed"} <= set(stored):
        raise AgenticResearchValidationError(f"agentic_research_pending_run_config_invalid:{run_id}")
    try:
        slot_seed = None if seed_key == "default" else int(seed_key)  # the slot key is str(seed) (reservation_conflict)
    except ValueError as exc:
        raise AgenticResearchValidationError("agentic_research_pending_round_invalid") from exc
    try:
        recipe, seed = dispatched_identity(
            root, stored, _unestablished, seed=slot_seed, seed_path=seed_path, surviving=surviving
        )
    except _Unestablished:
        pass  # a legacy outcome (no recorded identity) whose run carries no verified config: nothing to compare
    else:
        changed = AgenticResearchValidationError(f"agentic_research_pending_run_identity_changed:{run_id}")
        if "recipe_key" in stored and ar_types.json_identity(stored.get("recipe_key")) != ar_types.json_identity(
            recipe
        ):
            raise changed
        if "seed" in stored and ar_types.json_identity(stored.get("seed")) != ar_types.json_identity(seed):
            raise changed
    outcome_score(root, stored, objective=objective)
    score_changed = AgenticResearchValidationError(f"agentic_research_pending_run_score_changed:{run_id}")
    if isinstance(champion, dict) and champion.get("run_id") == run_id:
        if stored.get("is_champion") is not True or ar_types.json_identity(
            ar_types.optional_float(champion.get("metric"))
        ) != ar_types.json_identity(ar_types.optional_float(stored.get("metric"))):
            raise score_changed
    try:
        event = _bound_event(root, stored, objective) if diagnostics is not None else None
    except score_events.ScoreEventError as exc:
        raise score_changed from exc
    if event is not None and diagnostics is not None:
        fnc, corr = diagnostics(run_id, event.metrics)
        if ar_types.json_identity(ar_types.optional_float(stored.get("benchmark_corr"))) != ar_types.json_identity(
            corr
        ):
            raise score_changed
        if fnc is not None and ar_types.json_identity(ar_types.optional_float(stored.get("fnc"))) != (
            ar_types.json_identity(fnc)
        ):
            raise score_changed


def outcome_shape(stored: dict[str, object], *, label: str) -> None:
    """A durable seed outcome has its producer's shape before it is normalized into a journal line: a present
    `journal_id` is 32 lowercase hex (the driver's uuid4().hex), a present `at` a round-tripping UTC ISO stamp, and a
    present duration (`wall_seconds`) a finite non-negative number or null; else
    `agentic_research_pending_outcome_invalid:<label>`. A genuine outcome from before repair-28 (no id) passes.
    Before repair-33 an id `bogus`, a time `yesterday?` and a duration of -777 were journaled."""
    invalid = AgenticResearchValidationError(f"agentic_research_pending_outcome_invalid:{label}")
    if "journal_id" in stored and not (
        isinstance(stored["journal_id"], str) and UUID_HEX.fullmatch(stored["journal_id"])
    ):
        raise invalid
    if "at" in stored and not utc_stamp(stored["at"]):
        raise invalid
    seconds = stored.get("wall_seconds")
    if seconds is not None and (ar_types.optional_float(seconds) is None or float(seconds) < 0):  # type: ignore[arg-type]
        raise invalid


UUID_HEX = re.compile(r"[0-9a-f]{32}")


def utc_stamp(value: object) -> bool:
    """A UTC ISO-8601 stamp as ar_types.utc_now_iso writes it: it parses, carries a zero UTC offset and round-trips."""
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.utcoffset() == timedelta(0) and parsed.isoformat() == value


def surviving_run_id(state: dict[str, object], seed_key: str) -> str | None:
    """The persisted top-level `_pending_run_id` when it can only be `seed_key`'s reservation: None when absent or
    when another seed's outcome in the reservation names that run (a later seed's launch overwrote it)."""
    surviving = ar_types.optional_str(state.get("_pending_run_id"))
    pending = state.get("pending_round")
    outcomes = pending.get("outcomes") if isinstance(pending, dict) else None
    if surviving is None or not isinstance(outcomes, dict):
        return surviving
    for key, stored in outcomes.items():
        if key != seed_key and isinstance(stored, dict) and stored.get("run_id") == surviving:
            return None
    return surviving


def reservation_conflict(pending: object, state: dict[str, object]) -> str | None:
    """Why a reservation's persisted dispatch facts cannot be the work of its stored decision, else None; resume and
    closeout check it before anything branches, executes, retries, appends or clears (`pending_round_invalid`).
    - the stored decision is raw as _proposal_payload writes it: `train` or `finish`, its seeds a list of distinct
      integers (never a string or Boolean; `proposal`);
    - the persisted top-level run reservation (`_pending_run_id`, saved with every launch) is claimed by a slot
      (`unclaimed_run`): a dispatched run is never discarded as never dispatched;
    - a slot that dispatched (any slot but a rejection that never named a run, which a retried decision leaves
      behind) exists only under a `train` decision (`action`), and the dispatched slots are exactly the first slots of
      the decision's execution order (`default` for no seeds, else str(seed) in list order; `slots`): seeds execute
      in order, so only an order a surviving prefix constrains is recoverable.
    Before repair-32 a slot outside an edited decision was skipped; before repair-33 a killed trio's decision edited
    to a finish cleared its completed seed, dropping the slot cleared a still-reserved run, a seed retyped as a string
    was silently omitted, a duplicate conflicted after two rows were appended, and a reorder journaled seed 1 last."""
    if not isinstance(pending, dict):
        return None
    outcomes = pending.get("outcomes")
    outcomes = outcomes if isinstance(outcomes, dict) else {}
    proposal = pending.get("proposal")
    if proposal is not None:
        seeds = proposal.get("seeds") if isinstance(proposal, dict) else None
        if (
            not isinstance(proposal, dict)
            or proposal.get("action") not in {"train", "finish"}
            or not isinstance(seeds, list)
            or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            return "proposal"
    surviving = ar_types.optional_str(state.get("_pending_run_id"))
    if surviving is not None and not any(
        isinstance(stored, dict) and stored.get("run_id") == surviving for stored in outcomes.values()
    ):
        return "unclaimed_run"
    dispatched = [
        str(key)
        for key, stored in outcomes.items()
        if not (isinstance(stored, dict) and stored.get("rejected") is True and stored.get("run_id") is None)
    ]
    if not dispatched:
        return None
    if not isinstance(proposal, dict) or proposal.get("action") != "train":
        return "action"
    order = [str(seed) for seed in proposal["seeds"]] or ["default"]
    if set(dispatched) != set(order[: len(dispatched)]):
        return "slots"
    return None


def assert_run_resumable(root: Path, run_id: str, *, experiment_id: str) -> None:
    """The reserved run is FINISHED (`unfinished_model_unsafe_to_resume:<run>`) and owned by this experiment
    (`pending_run_wrong_experiment:<run>:<owner>`); moved here from the loop by repair-32."""
    from numereng.features.training.repo import resolve_run_manifest_path

    manifest_path = resolve_run_manifest_path(root / "runs" / run_id)
    if not manifest_path.is_file():
        raise AgenticResearchValidationError(f"agentic_research_unfinished_model_unsafe_to_resume:{run_id}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AgenticResearchValidationError(f"agentic_research_unfinished_model_unsafe_to_resume:{run_id}") from exc
    if not isinstance(payload, dict) or payload.get("status") != "FINISHED":
        raise AgenticResearchValidationError(f"agentic_research_unfinished_model_unsafe_to_resume:{run_id}")
    if payload.get("experiment_id") != experiment_id:
        raise AgenticResearchValidationError(
            f"agentic_research_pending_run_wrong_experiment:{run_id}:{payload.get('experiment_id')}"
        )


class _Unestablished(Exception):
    """A completed outcome's identity has no source: no recorded identity and no verified run config."""


def _unestablished() -> dict[str, object]:
    raise _Unestablished


__all__ = [
    "assert_run_resumable",
    "dispatched_identity",
    "event_metric",
    "event_value",
    "outcome_score",
    "run_score_event",
    "event_binding",
    "outcome_shape",
    "reservation_conflict",
    "surviving_run_id",
    "verify_completed_outcome",
]
