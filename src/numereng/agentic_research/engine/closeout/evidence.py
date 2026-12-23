"""Phase 0: strict, deterministic evidence build (no LLM).

The in-run readers (``memory.journal_all``, ``aggregate.load_config_cache``,
``aggregate.aggregate_recipes``) are lenient: they silently drop malformed journal lines, skip
invalid configs, and ignore completed entries without a config/metric. Closeout cannot distill
corrupted evidence, so this module re-parses the journal strictly and computes the deterministic
run-record summaries the memo depends on. The output survives context truncation, so the real
distillation signal (sweep ranges, failure archaeology) is never lost to a size guard.

USAGE:
    from numereng.agentic_research.engine.closeout import evidence
    summary = evidence.build_evidence(experiment=rec, state=state_dict, store_root=Path(".numereng"))
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from numereng.agentic_research.engine import aggregate, boundary, context, memory, recovery
from numereng.agentic_research.engine import types as ar_types
from numereng.agentic_research.engine.closeout import types as ct
from numereng.config.datasets import is_unity
from numereng.config.training import load_training_config_json
from numereng.features import holdout
from numereng.features.experiments import (
    ExperimentRecord,
    ExperimentValidationError,
    confirm_experiment_admission,
    record_holdout_opening,
    seal_experiment_holdout,
)
from numereng.features.scoring import score_events
from numereng.features.scoring.run_service import score_run_eras, verify_consumed_sources, verify_run_eras_inputs
from numereng.features.training.errors import TrainingError
from numereng.features.training.repo import resolve_run_manifest_path
from numereng.features.training.run_lock import acquire_run_lock, build_local_attempt_id, release_run_lock


# --------------------------------------------------------------------------- #
# Strict journal + config parsing
# --------------------------------------------------------------------------- #
def _parse_journal_strict(journal_path: Path) -> list[tuple[int, dict[str, object]]]:
    """Return (lineno, entry) for each non-blank line; a malformed line fails closeout hard."""
    try:
        return list(memory.iter_journal_lines(journal_path, strict=True))
    except ar_types.JournalLineError as exc:
        raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_malformed:{exc.lineno}") from exc


def _validate_completed_configs(
    parsed: list[tuple[int, dict[str, object]]],
    *,
    config_dir: Path,
    seed_path: str | None = None,
    runs_dir: Path | None = None,
    baseline: aggregate.BaselineDispatch | None = None,
    objective: str | None = None,
    last_round: int | None = None,
    champion: object = None,
) -> tuple[dict[str, dict[str, object]], list[aggregate.ResolvedRow], list[tuple[int, aggregate.ResolvedRow]]]:
    """Every completed entry must name an existing, contract-valid config, a numeric metric and usable recipe evidence
    (aggregate.entry_recipe: its run's verified config and seed, a recorded digest, or the config file, with the
    provenance each came from; a modern row needs its digest; a row naming the program's `baseline` dispatch by any
    key carries all of them and, modern, its recipe), and its metric must be carried by its run's surviving scoring
    events (aggregate.row_score; `:metric`, or a malformed, inconsistent or invalid score record). `last_round` is the
    state's independent progress (_last_round): a completed row of a later round than the state ever dispatched is
    `:round`. Repeated claims about one run (aggregate.run_claim_conflicts: another recipe, seed or score, or another
    journal id than any earlier line of that run) refuse at the later line. The state's champion, where it names a run
    and a finite metric (the driver's own record of that row's score, written as it advanced), must be the metric of
    every row of that run (`:metric`; before repair-33 an edited 0.91 beside a surviving champion +1.189 for the
    same run sealed once its score copies were removed). Returns the config cache, each row
    resolved here (the one resolution closeout groups, aggregate.group_rows) and the legacy rows whose metric no
    surviving event carries, with their lines (unproven: admitted only by _admit_unproven). Before repair-30 a run's
    verified seed was discarded and a second line for the same run counted it twice or replaced its score."""
    cache: dict[str, dict[str, object]] = {}
    rows: list[aggregate.ResolvedRow] = []
    linenos: list[int] = []
    unproven: list[tuple[int, aggregate.ResolvedRow]] = []
    claim = _champion_claim(champion)
    for lineno, entry in parsed:
        if not aggregate.is_groupable(entry):
            continue
        name = entry.get("config")
        if not isinstance(name, str) or not name:
            raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:config")
        if name not in cache:
            path = config_dir / name
            if not path.is_file():
                raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:config")
            try:
                cache[name] = load_training_config_json(path)
            except Exception as exc:  # noqa: BLE001 - any loader failure is an invalid config
                raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:config") from exc
        metric = entry.get("metric")
        if not ar_types.is_finite_number(metric):
            raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:metric")
        try:
            row = aggregate.entry_recipe(
                entry, configs=cache, seed_path=seed_path, runs_dir=runs_dir, baseline=baseline, objective=objective
            )
        except aggregate.RecipeEvidenceError as exc:
            token = "metric" if str(exc) in _SCORE_REFUSALS else "recipe"
            raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:{token}") from exc
        if row is None:  # unreachable: a validated config always keys
            raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:recipe")
        round_value = entry.get("round")
        if last_round is not None and (type(round_value) is not int or not 1 <= round_value <= last_round):
            raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:round")
        if claim is not None and entry.get("run_id") == claim[0] and float(cast(float, metric)) != claim[1]:
            raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{lineno}:metric")
        rows.append(row)
        linenos.append(lineno)
        if row.unproven:
            unproven.append((lineno, row))
    conflicts = aggregate.run_claim_conflicts(rows)
    if conflicts:
        raise ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{linenos[conflicts[0]]}:run")
    return cache, rows, unproven


def _champion_claim(champion: object) -> tuple[str, float] | None:
    """(run, metric) of a state champion as the driver writes it (loop._advance_champion), None where it names none."""
    if not isinstance(champion, dict):
        return None
    run_id, metric = champion.get("run_id"), ar_types.optional_float(champion.get("metric"))
    return (run_id, metric) if isinstance(run_id, str) and run_id and metric is not None else None


# aggregate.row_score refusals: every one is the row's score evidence (`:metric`), the specific reason chained.
_SCORE_REFUSALS = frozenset({"metric", "score_event", "run_metrics", "run_metrics_inconsistent", "run_metric_invalid"})


def _last_round(state: dict[str, object]) -> int | None:
    """The state's independent progress bound (aggregate.progress_bound, shared with the prompt and finish
    eligibility since repair-33)."""
    return aggregate.progress_bound(state)


def _admit_unproven(
    experiment: ExperimentRecord,
    unproven: list[tuple[int, aggregate.ResolvedRow]],
    *,
    group: aggregate.RecipeGroup | None,
    admission: str,
) -> None:
    """Legacy rows whose metric no surviving scoring event of their run carries (a run rescored before repair-32
    kept no superseded event) stand only on the contemporaneous evidence that survives for them: the experiment's
    sealed holdout result, reconciled with its seal, receipt and opening exactly as closeout replays it (_sealed_record,
    nothing written), released for a believed-best recipe of exactly one run, that row's run, whose recorded
    search mean is that row's metric. Anything else (no sealed release, another or a multi-run group, whose mean cannot
    prove each component) is `journal_entry_invalid:<line>:metric` at the first such line."""
    if not unproven:
        return
    refused = ct.CloseoutError(f"{ct.ERROR_PREFIX}journal_entry_invalid:{unproven[0][0]}:metric")
    spec = admitted_policy(experiment).spec
    if group is None or spec is None or not spec.sealed or group.count != 1 or len(group.run_ids) != 1:
        raise refused
    if any(row.entry.get("run_id") != group.run_ids[0] for _, row in unproven):
        raise refused
    identity = (spec, group, list(group.run_ids), context.primary_metric(experiment))
    try:
        _sealed_record(experiment.metadata, identity=identity, admission=admission, files=_HoldoutFiles.of(experiment))
    except ct.CloseoutError as exc:
        raise refused from exc


# --------------------------------------------------------------------------- #
# Terminal record reconciliation
# --------------------------------------------------------------------------- #
def _reconcile_journal(
    parsed: list[tuple[int, dict[str, object]]],
    state: dict[str, object],
    *,
    verify: Callable[[str, dict[str, object]], None] | None = None,
) -> None:
    """The journal agrees with the durable pending outcomes: no journal_id on two lines, and every pending outcome
    resume would reconcile (one with an id, marked journaled, or restorable as resume restores it: completed or a
    terminal recovery, legacy reservations without ids included) is reconciled by resume's own rule
    (memory.recorded_journal_line against memory.pending_line, the line resume rebuilds): every line claiming its
    attempt by any surviving identity is a candidate, and at most one may exist, equal to the rebuilt line as a whole;
    the outcome must first agree with its stored proposal (memory.outcome_matches_proposal, as resume requires).
    Marked journaled requires exactly one, else ERR_JOURNAL_CONFLICT. Before repair-29 closeout published an appended
    line edited after its durable outcome (0.11 -> 0.89, another run); before repair-30 an incomplete closeout compared
    a subset and published an edited round, completion time or legacy seed that resume refused; before repair-31 it
    published an edited learning, change list or LLM source and a legacy completion whose run or round was changed.
    Resume's reservation rules apply here too, before any outcome is read (repair-32, repair-33): the raw stored
    decision, the surviving run reservation and every dispatched slot agree with one execution of that decision
    (recovery.reservation_conflict, `:pending_invalid`), a restorable outcome has its producer's shape
    (recovery.outcome_shape) and a completed outcome must still agree with its run's identity, score, champion and
    diagnostics (`verify`, recovery.verify_completed_outcome); either refusal is ERR_JOURNAL_CONFLICT `<reason>`."""
    seen: set[str] = set()
    for _, entry in parsed:
        if "journal_id" in entry:
            identity = ar_types.json_identity(entry["journal_id"])
            if identity in seen:
                raise ct.CloseoutError(f"{ct.ERR_JOURNAL_CONFLICT}:duplicate_id")
            seen.add(identity)
    pending = state.get("pending_round")
    if pending is None:
        return
    outcomes = pending.get("outcomes") if isinstance(pending, dict) else None
    if not isinstance(pending, dict) or not isinstance(outcomes, (dict, type(None))):
        raise ct.CloseoutError(f"{ct.ERR_JOURNAL_CONFLICT}:pending_invalid")
    lines = [entry for _, entry in parsed]
    if recovery.reservation_conflict(pending, state) is not None:
        raise ct.CloseoutError(f"{ct.ERR_JOURNAL_CONFLICT}:pending_invalid")
    for seed_key, stored in (outcomes or {}).items():
        if not isinstance(stored, dict) or not isinstance(stored.get("status", ""), str):
            raise ct.CloseoutError(f"{ct.ERR_JOURNAL_CONFLICT}:pending_invalid")
        try:
            if stored.get("status") == "completed" or stored.get("terminal_recovery") or "journal_id" in stored:
                recovery.outcome_shape(stored, label=str(stored.get("run_id") or seed_key))
            if verify is not None and stored.get("status") == "completed":
                verify(str(seed_key), stored)
        except ar_types.AgenticResearchValidationError as exc:
            raise ct.CloseoutError(f"{ct.ERR_JOURNAL_CONFLICT}:{exc}") from exc
        journaled = stored.get("journaled") is True
        restorable = stored.get("status") == "completed" or bool(stored.get("terminal_recovery"))
        if stored.get("journal_id") is None and not journaled and not restorable:
            continue  # not appendable yet: resume dispatches or retries it, never appends this reservation
        if not memory.outcome_matches_proposal(stored, pending.get("proposal")):
            raise ct.CloseoutError(ct.ERR_JOURNAL_CONFLICT)
        try:
            recorded = memory.recorded_journal_line(lines, memory.pending_line(pending, stored))
        except ar_types.AgenticResearchValidationError as exc:
            raise ct.CloseoutError(ct.ERR_JOURNAL_CONFLICT) from exc
        if journaled and not recorded:
            raise ct.CloseoutError(ct.ERR_JOURNAL_CONFLICT)


def _reconcile_finish(
    parsed: list[tuple[int, dict[str, object]]],
    state: dict[str, object],
    recommendation: object,
    *,
    program_workflow: bool,
) -> None:
    """The accepted finish's terminal records agree, else ERR_FINISH_CONFLICT:
    - no finish still pending (the research loop completes a `pending_finish` on restart);
    - every completed finish line sits in its own round: an integer round holding no other line and, where the line
      records its label, labelled as that round (memory.round_label); at most one completed finish per round (a retry
      or a later authorized budget extension finishes in its own round);
    - a program's recommendation is absent (null) or exactly one shape a finish writes (_recommendation_shape): an
      available candidate (with its accepted recipe digest, or without one before repair-28), no candidate, or a
      failed finish-only resolution with its reason; `unavailable` is a boolean (`:recommendation`);
    - a terminal state (finish_resolved, or stopped as agent_finished) has its recommendation and its terminal finish:
      the journal's last finish line, completed for an accepted shape and failed with the same reason for a failed
      one (`:missing`); when the state records its progress (finish_resolved or a last round label), that line is
      its last round: `last_round_label` is its label and `next_round_number` the next (`:round`);
    - a program's accepted recommendation equals its last completed finish line on the config name and on the recipe
      digest, an absent digest included (both absent is a finish recorded before repair-28, `unrecorded`; a digest on
      one side only is damage, never history), and a recorded digest requires that line.
    Before repair-29 closeout read the state alone, so a second round-3 finish or a state key replaced or deleted
    after the finish published another recipe; before repair-30 a finish moved from round 3 to round 1, a deleted sole
    finish line beside a modern recommendation, or a toggled `unavailable` published; before repair-31 a finish moved
    to an unused round 99 with its label, a string `unavailable`, or a deleted sole no-candidate finish beside its
    terminal state published."""
    if state.get("pending_finish") is not None:
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:pending")
    finishes = [entry for _, entry in parsed if entry.get("action") == "finish" and entry.get("status") == "completed"]
    rounds = [ar_types.json_identity(entry.get("round")) for entry in finishes]
    if len(set(rounds)) != len(rounds):
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:round")
    line_rounds = [ar_types.json_identity(entry.get("round")) for _, entry in parsed]
    for entry in finishes:
        if not _own_round(entry) or line_rounds.count(ar_types.json_identity(entry.get("round"))) != 1:
            raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:round")
    if not program_workflow:
        return
    shape = _recommendation_shape(recommendation)
    terminal = state.get("finish_resolved") is True or state.get("stop_reason") == ar_types.STOP_REASON_AGENT_FINISHED
    if terminal:
        _reconcile_terminal_finish(parsed, state, recommendation, shape)
    if shape == "failed":
        return  # a failed finish-only resolution: its line is failed; an earlier completed finish preceded an extension
    rec = recommendation if isinstance(recommendation, dict) else None
    if not finishes:
        if rec is not None and rec.get("recipe_key") is not None:
            raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:missing")
        return
    last = finishes[-1]
    if (
        rec is None
        or ar_types.config_name(rec.get("config")) != ar_types.config_name(last.get("config"))
        or ar_types.json_identity(rec.get("recipe_key")) != ar_types.json_identity(last.get("recipe_key"))
    ):
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:recommendation")


def _own_round(entry: dict[str, object]) -> bool:
    """Whether a finish line records a positive integer round (the driver numbers rounds from 1) and, where it
    records its label, that round's label."""
    number = entry.get("round")
    return (
        isinstance(number, int)
        and not isinstance(number, bool)
        and number >= 1
        and ("round_label" not in entry or entry["round_label"] == memory.round_label(number))
    )


def _recommendation_shape(recommendation: object) -> str | None:
    """The producer shape of a program's recommendation, else ERR_FINISH_CONFLICT `:recommendation`: None (absent or
    null: no resolution, a budget extension); `candidate` (exactly config, `unavailable` false and the accepted recipe
    digest, _finish_outcomes; or config and `unavailable` false alone, before repair-28); `none` (exactly a null
    config and `unavailable` true); `failed` (exactly those and the finish-only failure's string reason)."""
    if recommendation is None:
        return None
    if not isinstance(recommendation, dict) or not isinstance(recommendation.get("unavailable"), bool):
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:recommendation")
    keys, config = set(recommendation), recommendation.get("config")
    if recommendation["unavailable"] is False:
        if (
            isinstance(config, str)
            and ar_types.config_name(config) is not None
            and (
                keys == {"config", "unavailable"}
                or keys == {"config", "unavailable", "recipe_key"}
                and aggregate.is_recipe_key(recommendation["recipe_key"])
            )
        ):
            return "candidate"
    elif config is None and keys == {"config", "unavailable"}:
        return "none"
    elif config is None and keys == {"config", "unavailable", "reason"} and isinstance(recommendation["reason"], str):
        return "failed"
    raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:recommendation")


def _reconcile_terminal_finish(
    parsed: list[tuple[int, dict[str, object]]],
    state: dict[str, object],
    recommendation: object,
    shape: str | None,
) -> None:
    """A terminal state's resolution against its terminal finish line (_reconcile_finish): the recommendation is
    present, the journal's last finish line has the shape's status (failed, with the recommendation's reason as its
    error, for a failed finish-only resolution; else completed) and, when the state records its progress, sits in the
    state's last round. That line is also the journal's last line (nothing follows a terminal finish: a budget
    extension clears the terminal state first, `:round`) and carries exactly what its producer writes for its status
    (_terminal_line_fields, `:line`). Before repair-32 a terminal line given metric 0.99, a run and a change passed
    (the rounds table read them), as did an r004 line after the terminal r003 and a failed finish still carrying the
    successful candidate's config and recipe; before repair-33 a failed terminal line at round 0 or with no round
    passed beside a state without recorded progress, and a completed one carried an invented score event."""
    if shape is None or not isinstance(recommendation, dict):
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:missing")
    lines = [entry for _, entry in parsed if entry.get("action") == "finish"]
    last = lines[-1] if lines else None
    if (
        last is None
        or last.get("status") != ("failed" if shape == "failed" else "completed")
        or (shape == "failed" and last.get("error") != recommendation["reason"])
    ):
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:missing")
    if parsed[-1][1] is not last:
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:round")
    if not _terminal_line_fields(last):
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:line")
    if type(last.get("round")) is not int or cast(int, last["round"]) < 1:  # a producer's round, progress or not
        raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:round")
    if state.get("finish_resolved") is True or state.get("last_round_label") is not None:
        number = last.get("round")
        if (
            not _own_round(last)
            or not isinstance(number, int)
            or state.get("last_round_label") != memory.round_label(number)
            or ar_types.json_identity(state.get("next_round_number")) != ar_types.json_identity(number + 1)
        ):
            raise ct.CloseoutError(f"{ct.ERR_FINISH_CONFLICT}:round")


def _terminal_line_fields(line: dict[str, object]) -> bool:
    """Whether a terminal finish line carries only what its producer writes (memory.outcome_line of a finish
    outcome): no training result (no run, seed, metric, FNC or benchmark correlation: an absent key or null) and not
    a champion, and no scoring event, which only a training outcome carries (repair-33); completed (_finish_outcomes),
    no changes and no error; failed (a finish-only failure, the loop's terminal failure outcome, whose changes are the
    refused proposal's), no candidate config or recipe."""
    if any(line.get(key) is not None for key in ("run_id", "seed", "metric", "fnc", "benchmark_corr")):
        return False
    if "score_event" in line:  # only a training outcome carries the scoring event its metric was read from
        return False
    champion, changes = line.get("is_champion"), line.get("changes")
    if champion is not None and champion is not False:
        return False
    if line.get("status") == "completed":
        return (changes is None or changes == []) and "error" not in line
    return line.get("config") is None and line.get("recipe_key") is None


# --------------------------------------------------------------------------- #
# Deterministic summaries
# --------------------------------------------------------------------------- #
def _failure_taxonomy(parsed: list[tuple[int, dict[str, object]]]) -> dict[str, int]:
    taxonomy: dict[str, int] = {}
    for _, entry in parsed:
        if entry.get("status") != "failed":
            continue
        error = entry.get("error")
        token = str(error).split(":", 1)[0] if isinstance(error, str) and error else "unknown"
        taxonomy[token] = taxonomy.get(token, 0) + 1
    return taxonomy


def _coverage(parsed: list[tuple[int, dict[str, object]]]) -> dict[str, object]:
    values_by_path: dict[str, list[object]] = {}
    for _, entry in parsed:
        for change in ar_types.as_list(entry.get("changes")):
            if not isinstance(change, dict):
                continue
            path = change.get("path")
            if not isinstance(path, str):
                continue
            values_by_path.setdefault(path, []).append(change.get("value"))
    coverage: dict[str, object] = {}
    for path, values in sorted(values_by_path.items()):
        numeric = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        distinct: list[object] = []
        for value in values:
            if value not in distinct:
                distinct.append(value)
        entry: dict[str, object] = {"count": len(values), "distinct": distinct[: ar_types.COVERAGE_VALUE_LIMIT]}
        if numeric:
            entry["numeric_range"] = [min(numeric), max(numeric)]
        coverage[path] = entry
    return coverage


def _parentage(parsed: list[tuple[int, dict[str, object]]]) -> dict[str, object]:
    children: dict[str, int] = {}
    for _, entry in parsed:
        parent = entry.get("parent_config")
        if isinstance(parent, str) and parent:
            children[parent] = children.get(parent, 0) + 1
    branch_points = sum(1 for count in children.values() if count > 1)
    return {
        "distinct_parents": len(children),
        "max_children": max(children.values()) if children else 0,
        "branch_points": branch_points,
    }


def _rounds_table(parsed: list[tuple[int, dict[str, object]]]) -> list[dict[str, object]]:
    table: list[dict[str, object]] = []
    for _, entry in parsed:
        changes_digest = "; ".join(
            f"{c.get('path')}={c.get('value')}" for c in ar_types.as_list(entry.get("changes")) if isinstance(c, dict)
        )
        table.append(
            {
                "round": entry.get("round"),
                "config": entry.get("config"),
                "parent": entry.get("parent_config"),
                "seed": entry.get("seed"),
                "changes": changes_digest,
                "metric": ar_types.optional_float(entry.get("metric")),
                "fnc": ar_types.optional_float(entry.get("fnc")),
                "benchmark_corr": ar_types.optional_float(entry.get("benchmark_corr")),
                "status": entry.get("status"),
                "wall_seconds": ar_types.optional_float(entry.get("wall_seconds")),
            }
        )
    return table


# --------------------------------------------------------------------------- #
# Believed-best resolution + leaderboard projection
# --------------------------------------------------------------------------- #
def _believed_best_config(state: dict[str, object]) -> str | None:
    raw = state.get("believed_best")
    if isinstance(raw, dict):
        config = raw.get("config")
        return config if isinstance(config, str) and config else None
    if isinstance(raw, str) and raw:
        return raw
    return None


def _leaderboard_row(group: aggregate.RecipeGroup, *, unity: bool = False) -> dict[str, object]:
    return {
        "recipe_key": group.recipe_key,
        "representative_config": group.representative_config,
        "trio_mean": group.trio_mean,
        "trio_fnc_mean": group.trio_fnc_mean,
        "count": group.count,
        "metric_std" if unity else "bmc_std": group.bmc_std,
        "seeds": list(group.seeds),
        "run_ids": list(group.run_ids),
    }


# --------------------------------------------------------------------------- #
# Frozen holdout: one-time closeout opening
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _HoldoutFiles:
    """Closeout's holdout records on disk: the internal opening, the public result and the released summary."""

    opening: Path
    result: Path
    summary: Path

    @classmethod
    def of(cls, experiment: ExperimentRecord) -> _HoldoutFiles:
        directory = memory.agentic_dir(experiment) / ct.CLOSEOUT_DIRNAME
        return cls(
            directory / ct.CLOSEOUT_HOLDOUT_OPENING_FILENAME,
            directory / ct.CLOSEOUT_HOLDOUT_FILENAME,
            directory / ct.CLOSEOUT_EVIDENCE_FILENAME,
        )


_RECEIPT_KEYS = frozenset({"opening_sha256", "admission_sha256", "inputs"})
_PIN_KEYS = frozenset({"sha256", "size_bytes"})
_SEAL_KEYS_V29 = frozenset({"opening_sha256", "admission_sha256"})
_SEAL_KEYS = _SEAL_KEYS_V29 | {"receipt_sha256"}


def _open_holdout(
    *,
    experiment: ExperimentRecord,
    believed_best: aggregate.RecipeGroup,
    store_root: Path,
    admission: str | None = None,
) -> dict[str, object] | None:
    """Score the believed-best candidate on the frozen holdout exactly once, receipt it, seal it, then publish it.

    `experiment` is the record closeout verified and `admission` its scientific admission
    (boundary.admission_identity, computed from `experiment` when not given): every stage below uses that record's
    holdout and evaluation, never a second read, and is bound to that admission.

    Independent records, reconciled before any path is chosen (_refuse_released, _sealed_record): the manifest's
    sealed flag, seal record (holdout.SEAL_RECORD_KEY) and opening receipt (holdout.OPENING_RECEIPT_KEY), the
    internal opening (holdout_opening.json), the public result (holdout_result.json) and the released summary
    (evidence_summary.json `holdout`).
    - The holdout/evaluation representation is validated by saved scoring's rule (holdout.policy_from_metadata)
      before any shortcut, so a present malformed holdout (`false`, null) refuses rather than reading as absent.
    - Absent or unfrozen: nothing to open. Any seal record, receipt, opening, result or released summary refuses;
      the admission (an absent holdout included) is confirmed under the manifest lock.
    - First opening: the fingerprint is verified, each run is pinned to the image it was selected on
      (_selected_images: its row's producer-recorded image; none is ERR_SELECTION_UNVERIFIABLE) and scored once by
      saved scoring with the admitted policy and that pin (score_run_eras `admitted`, `inputs`). The
      receipt (the opening's digest, its admission and the pinned inputs; no values) is committed in one conditional
      manifest update (record_holdout_opening), then the opening is saved (`released: false`). The seal is one
      conditional manifest update (admission, spec and receipt unchanged, plus the seal record binding the opening,
      the sealed admission and the receipt). The public result is released only under a locked admission
      confirmation (confirm_admission `release`).
    - Interrupted before the seal: only a receipted opening is recovered. The receipt must be this admission's, every
      input the original scoring consumed must still pass the saved scorer's own non-scoring verification under the
      receipt's admission and pins (_verify_receipted_inputs: owner, policy, dataset, unity sources, teacher, model
      baseline, predictions role and benchmark, then each pinned predictions digest and size), and the opening must
      hash to its digest (and be self-consistent); nothing is re-scored. A receipt whose opening was never saved
      re-scores under its pins (the scorer verifying everything) and must rebuild exactly its digest. An opening
      without a receipt refuses (`opening_unreceipted`).
    - Sealed: the result is rebuilt from the sealed opening (seal record, receipt, digest, admission and
      self-consistency checked) and must equal any published result and released summary; nothing is re-scored. A
      missing public result is released under the locked confirmation. A seal from before repair-29 has no record:
      with no receipt or opening beside it, its published result must have exactly the public schema every producer
      wrote (_PUBLIC_KEYS), be self-consistent and agree with any released summary.
    - Every confirmation (confirm_admission) also compares, under the manifest lock, the transaction records this
      closeout reconciled (seal record and receipt, or their absence) and the experiment's active location; a
      release is written only while all still hold. A completed historical release is replayed, never re-verified
      against current inputs: its seal is the proof.

    Before repair-29 the result was published before the seal; before repair-30 an unsealed opening supplied its own
    values (an edited 123.0 or replaced predictions published), a damaged modern seal fell through to the legacy or
    unopened path, and a missing result was regenerated before the admission was confirmed. If every independent
    record (seal record, receipt, opening, summary) is removed, the provenance is genuinely unknowable and only the
    public result's self-consistency remains, as for a pre-repair-29 seal.

    Scope: process-crash recovery (renames, no fsync, so no power-loss claim).
    """
    admission = boundary.admission_identity(experiment.metadata) if admission is None else admission
    files = _HoldoutFiles.of(experiment)
    policy = admitted_policy(experiment)
    spec = policy.spec
    if spec is None or not spec.is_frozen:
        if spec is not None and spec.sealed:
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:sealed_spec_invalid")
        _refuse_released(experiment, files, token="opened_without_frozen_holdout")
        confirm_admission(experiment, store_root=store_root, admission=admission, records={})
        return None

    run_ids = [run_id for run_id in believed_best.run_ids if run_id]
    objective = context.primary_metric(experiment)
    identity = (spec, believed_best, run_ids, objective)
    if spec.sealed:
        record, publish = _sealed_record(experiment.metadata, identity=identity, admission=admission, files=files)
        confirm_admission(
            experiment,
            store_root=store_root,
            admission=admission,
            records=_records(experiment.metadata),
            release=record if publish else None,
        )
        return record

    if not run_ids:
        raise ct.CloseoutError(ct.ERR_BELIEVED_BEST_UNRESOLVED)
    if holdout.SEAL_RECORD_KEY in experiment.metadata:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:seal_record_without_seal")
    if _present(files.result):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:unsealed_result")
    if _summary_holdout(_released_summary(files.summary)) is not None:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:unsealed_summary")
    _verify_holdout_fingerprint(experiment, spec=spec, run_ids=run_ids, runs_dir=store_root / "runs")
    with ExitStack() as transaction:
        _lock_runs(transaction, run_ids, store_root=store_root)
        snapshot = transaction.enter_context(ExitStack())  # closed inside the seal decision (admitted, below)
        opening, receipt = _unsealed_opening(
            experiment, identity=identity, policy=policy, store_root=store_root, admission=admission, files=files,
            snapshot=snapshot,
        )  # fmt: skip
        sealed_admission = boundary.admission_identity(
            {**experiment.metadata, holdout.METADATA_KEY: holdout.seal(spec).to_metadata()}
        )
        seal_record = {
            "opening_sha256": _sha256(ar_types.json_identity(opening)),
            "admission_sha256": _sha256(sealed_admission),
            "receipt_sha256": _sha256(ar_types.json_identity(receipt)),
        }

        def admitted(metadata: dict[str, object]) -> bool:
            if ar_types.json_identity(metadata.get(holdout.OPENING_RECEIPT_KEY)) != ar_types.json_identity(receipt):
                raise holdout.HoldoutChangedError("holdout_opening_conflict")
            try:  # the snapshot ends here, under the manifest lock: the acquisitions are verified, then released
                snapshot.close()
            except TrainingError as exc:
                raise holdout.HoldoutChangedError("holdout_input_changed") from exc
            return boundary.admission_identity(metadata) == admission

        try:
            seal_experiment_holdout(
                store_root=store_root,
                experiment_id=experiment.experiment_id,
                expected=spec,
                admitted=admitted,
                seal_record=seal_record,
            )
        except holdout.HoldoutChangedError as exc:
            if str(exc).startswith("holdout_admission_changed"):
                raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED) from exc
            if str(exc).startswith("holdout_input_changed"):
                raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_TAMPERED}:input_changed") from exc
            raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED) from exc
        except holdout.HoldoutError as exc:
            raise ct.CloseoutError(ct.ERR_HOLDOUT_REUSE) from exc
    record = _public_result(opening)
    confirm_admission(
        experiment,
        store_root=store_root,
        admission=sealed_admission,
        records={holdout.SEAL_RECORD_KEY: seal_record, holdout.OPENING_RECEIPT_KEY: receipt},
        release=record,
    )
    return record


def _unsealed_opening(
    experiment: ExperimentRecord,
    *,
    identity: tuple[holdout.HoldoutSpec, aggregate.RecipeGroup, list[str], str],
    policy: holdout.ExperimentPolicy,
    store_root: Path,
    admission: str,
    files: _HoldoutFiles,
    snapshot: ExitStack,
) -> tuple[dict[str, object], dict[str, object]]:
    """The opening an unsealed holdout seals, with its receipt (see _open_holdout).

    First opening: each run is pinned to the predictions image it was selected on (_selected_images: the image its
    row's scoring producer recorded), scored once under the pin (the scorer refuses any other image it consumes,
    `input_changed`); the receipt names those pins and, since repair-33, the identity of every source that scoring
    consumed (`sources`, run_service.score_run_eras); the scorer's own acquisition is then entered into
    `snapshot` exactly as for a recovery (_verify_receipted_inputs), the receipt committed and the opening saved.
    Receipted: a run whose row binds its selected image must have been pinned to exactly it (an older receipt beside
    unbound rows is itself the contemporaneous record of the image opened); every receipted run passes the scorer's
    non-scoring verification and its predictions acquisition is
    held in `snapshot` (_verify_receipted_inputs); then the opening is recovered by the rule of the admission:
    - frozen evaluation (the admission names every consumed identity, each verified above): a saved opening hashing
      to the receipt is recovered without scoring;
    - no frozen evaluation (a historical experiment: nothing but the scorer identifies its labels, benchmark or
      dataset): the opening is rebuilt exactly, re-scored under the pins and required to hash to the receipt (and to
      equal a saved opening) with exactly the receipted consumed sources, so a value is never recovered for inputs
      that now score differently (before repair-32 inverted labels recovered +1.1892648284502445 where the scorer
      returned its negative) or for other inputs that merely reproduce the scalar (before repair-33 a label reversal
      moved to another held-out era reproduced 0.3964216094834148 and recovered). A receipt from before repair-33
      names no sources, and its admission binds no input but the pins, so it is `receipt_unverifiable`;
    - a receipt whose opening was never saved is rebuilt the same way (its sources compared when it names them; the
      frozen admission binds the rest), then saved.
    An opening without a receipt is `opening_unreceipted`."""
    spec = identity[0]
    if holdout.OPENING_RECEIPT_KEY not in experiment.metadata:
        if _present(files.opening):
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_unreceipted")
        pins = _selected_images(identity[1], identity[2])
        opening, sources = _score_opening(
            experiment, identity=identity, policy=policy, store_root=store_root, admission=admission, pins=pins
        )
        receipt = {
            "opening_sha256": _sha256(ar_types.json_identity(opening)),
            "admission_sha256": _sha256(admission),
            "inputs": pins,
            "sources": sources,
        }
        _verify_receipted_inputs(experiment, receipt, policy=policy, spec=spec, store_root=store_root, hold=snapshot)
        snapshot.callback(verify_consumed_sources, sources)  # re-verified inside the seal decision
        _commit_receipt(experiment, spec=spec, store_root=store_root, admission=admission, receipt=receipt)
        ar_types.write_json(files.opening, opening)
        return opening, receipt
    receipt = _receipt(experiment.metadata[holdout.OPENING_RECEIPT_KEY], run_ids=identity[2], admission=admission)
    inputs = cast(dict[str, object], receipt["inputs"])
    for row in identity[1].per_seed:  # a selected image bound on its row is the one the receipt pinned
        pin = row.get("predictions")
        if score_events.is_pin(pin) and ar_types.json_identity(inputs.get(str(row.get("run_id")))) != (
            ar_types.json_identity({"sha256": cast(dict, pin)["sha256"], "size_bytes": cast(dict, pin)["size_bytes"]})
        ):
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_mismatch")
    if policy.evaluation is None and "sources" not in receipt:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:receipt_unverifiable")
    _verify_receipted_inputs(experiment, receipt, policy=policy, spec=spec, store_root=store_root, hold=snapshot)
    saved = _read_record(files.opening, token="opening_invalid") if _present(files.opening) else None
    if saved is not None and _sha256(ar_types.json_identity(saved)) != receipt["opening_sha256"]:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_mismatch")
    if saved is not None and policy.evaluation is not None:
        _check_opening(saved, identity=identity, admission=admission)
        if "sources" in receipt:
            snapshot.callback(verify_consumed_sources, receipt["sources"])
        return saved, receipt
    rebuilt, sources = _score_opening(
        experiment,
        identity=identity,
        policy=policy,
        store_root=store_root,
        admission=admission,
        pins=cast(dict[str, dict[str, object]], receipt["inputs"]),
    )
    if _sha256(ar_types.json_identity(rebuilt)) != receipt["opening_sha256"]:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_mismatch")
    if "sources" in receipt and ar_types.json_identity(sources) != ar_types.json_identity(receipt["sources"]):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_mismatch")
    if "sources" in receipt:
        snapshot.callback(verify_consumed_sources, receipt["sources"])
    if saved is None:
        ar_types.write_json(files.opening, rebuilt)
    return rebuilt, receipt


def _selected_images(group: aggregate.RecipeGroup, run_ids: list[str]) -> dict[str, dict[str, object]]:
    """The predictions image every contributing run was selected on: its row's bound image (aggregate.row_predictions,
    the image the producer of the row's scoring event recorded for the objective, journaled by the driver before the
    champion advanced), as a public pin (exact SHA-256 and byte count). A run without one is
    ERR_SELECTION_UNVERIFIABLE `<run>`: the selection is never re-derived from the run's current files, whose equal
    search metrics do not identify the image (before repair-33 a holdout-only replacement rescored to the same search
    digest sealed -1.1892648284502445 beside its search +1.1892648284502445)."""
    bound = {row.get("run_id"): row.get("predictions") for row in group.per_seed}
    pins: dict[str, dict[str, object]] = {}
    for run_id in run_ids:
        pin = bound.get(run_id)
        if not isinstance(pin, dict) or not score_events.is_pin(pin):
            raise ct.CloseoutError(f"{ct.ERR_SELECTION_UNVERIFIABLE}:{run_id}")
        pins[run_id] = {"sha256": pin["sha256"], "size_bytes": pin["size_bytes"]}
    return pins


def _lock_runs(stack: ExitStack, run_ids: list[str], *, store_root: Path) -> None:
    """Hold each selected run's lock (training.run_lock: the lock training and score_run write a run under) for the
    unsealed transaction, so no cooperating writer changes a run's predictions or scores between its pin and the seal
    decision. A run being written is ERR_RUN_ACTIVE `<run>`; a run directory that does not exist is left to the
    scorer's own refusal (never created here). Raw writers are not coordinated (the snapshot's own verification at the
    seal decision is what refuses them)."""
    for run_id in run_ids:
        run_dir = store_root / "runs" / run_id
        if not run_dir.is_dir():
            continue
        try:
            lock = acquire_run_lock(run_dir=run_dir, run_id=run_id, attempt_id=build_local_attempt_id(run_id))
        except TrainingError as exc:
            raise ct.CloseoutError(f"{ct.ERR_RUN_ACTIVE}:{run_id}") from exc
        stack.callback(release_run_lock, lock)


def _score_opening(
    experiment: ExperimentRecord,
    *,
    identity: tuple[holdout.HoldoutSpec, aggregate.RecipeGroup, list[str], str],
    policy: holdout.ExperimentPolicy,
    store_root: Path,
    admission: str,
    pins: dict[str, dict[str, object]],
) -> tuple[dict[str, object], dict[str, object]]:
    """Score each run once on the holdout with the admitted policy, the scorer bound to each run's pinned predictions
    (score_run_eras `inputs`: a different image decoded is `input_changed`), and build the unreleased opening, with
    each run's consumed source identities (run_service.score_run_eras `sources`)."""
    spec, believed_best, run_ids, objective = identity
    era_filter = holdout.restriction_filter(spec)
    per_run: dict[str, object] = {}
    sources: dict[str, object] = {}
    for run_id in run_ids:
        try:
            consumed: dict[str, object] = {}
            payload = score_run_eras(
                run_id=run_id,
                era_filter=era_filter,
                store_root=store_root,
                stage=ar_types.SCORING_STAGE,
                admitted=(experiment.experiment_id, policy),
                inputs=pins[run_id],
                sources=consumed,
            )
        except TrainingError as exc:
            if str(exc).startswith("training_score_experiment_policy_changed"):
                raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED) from exc
            if str(exc).startswith("training_score_input_changed"):
                raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_TAMPERED}:input_changed") from exc
            raise
        sources[run_id] = consumed
        value = ar_types.get_dotted(payload, objective)
        per_run[run_id] = value if ar_types.is_finite_number(value) else None
    opening = {
        **_result_fields(spec, believed_best=believed_best, run_ids=run_ids, objective=objective, per_run=per_run),
        "admission_sha256": _sha256(admission),
        "released": False,
    }
    return opening, sources


def _commit_receipt(
    experiment: ExperimentRecord,
    *,
    spec: holdout.HoldoutSpec,
    store_root: Path,
    admission: str,
    receipt: dict[str, object],
) -> None:
    """Commit the opening's receipt before the opening is written (record_holdout_opening: spec unchanged and
    unsealed, admission unchanged, no other receipt or seal record)."""
    try:
        record_holdout_opening(
            store_root=store_root,
            experiment_id=experiment.experiment_id,
            expected=spec,
            admitted=lambda metadata: boundary.admission_identity(metadata) == admission,
            receipt=receipt,
        )
    except holdout.HoldoutChangedError as exc:
        if str(exc).startswith("holdout_admission_changed"):
            raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED) from exc
        raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED) from exc


def _receipt(value: object, *, run_ids: list[str], admission: str) -> dict[str, object]:
    """A stored opening receipt: exactly its digest, admission and one pinned input per selected run, and since
    repair-33 one consumed-source record per selected run (`sources`), else ERR_HOLDOUT_REUSE `receipt_invalid`;
    another admission's is ERR_ADMISSION_CHANGED."""
    inputs = value.get("inputs") if isinstance(value, dict) else None
    sources = value.get("sources", {key: {} for key in run_ids}) if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or set(value) not in (_RECEIPT_KEYS, _RECEIPT_KEYS | {"sources"})
        or not isinstance(sources, dict)
        or set(sources) != set(run_ids)
        or not all(isinstance(entry, dict) for entry in sources.values())
        or not all(_is_digest(value.get(key)) for key in ("opening_sha256", "admission_sha256"))
        or not isinstance(inputs, dict)
        or set(inputs) != set(run_ids)
        or not all(
            isinstance(pin, dict)
            and set(pin) == _PIN_KEYS
            and _is_digest(pin["sha256"])
            and type(pin["size_bytes"]) is int
            and pin["size_bytes"] >= 0
            for pin in inputs.values()
        )
    ):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:receipt_invalid")
    if value["admission_sha256"] != _sha256(admission):
        raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED)
    return value


def _verify_receipted_inputs(
    experiment: ExperimentRecord,
    receipt: dict[str, object],
    *,
    policy: holdout.ExperimentPolicy,
    spec: holdout.HoldoutSpec,
    store_root: Path,
    hold: ExitStack | None = None,
) -> None:
    """Before a recovered opening is sealed, every input its scoring consumed is still the one that scoring verified:
    the saved scorer's own non-scoring verification (run_service.verify_run_eras_inputs) for each receipted run, under
    the admitted policy the receipt's admission names (owner, policy identity, dataset, unity sources, teacher, model
    baseline, predictions role and benchmark) and the receipt's typed pin (digest and size of the selected image).
    A changed policy is ERR_ADMISSION_CHANGED; any other refusal is ERR_HOLDOUT_TAMPERED `input_changed` (the scorer's
    reason chained), so a value is never released for inputs the scorer would now refuse. The verification shares
    scoring's own acquisition (alias, adapter and record guard included) and, with `hold`, keeps it open in the
    caller's stack until the seal decision closes it. A completed historical release is not re-verified
    (_sealed_record)."""
    inputs = cast(dict[str, dict[str, object]], receipt["inputs"])
    for run_id, pin in inputs.items():
        try:
            verify_run_eras_inputs(
                run_id=run_id,
                era_filter=holdout.restriction_filter(spec),
                store_root=store_root,
                stage=ar_types.SCORING_STAGE,
                admitted=(experiment.experiment_id, policy),
                inputs=pin,
                hold=hold,
            )
        except TrainingError as exc:
            if str(exc).startswith("training_score_experiment_policy_changed"):
                raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED) from exc
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_TAMPERED}:input_changed") from exc


def _check_opening(
    opening: dict[str, object],
    *,
    identity: tuple[holdout.HoldoutSpec, aggregate.RecipeGroup, list[str], str],
    admission: str,
) -> None:
    """A saved opening is unreleased, bound to `admission` and self-consistent (_check_result)."""
    if opening.get("released") is not False or opening.get("admission_sha256") != _sha256(admission):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_mismatch")
    spec, believed_best, run_ids, objective = identity
    _check_result(opening, spec=spec, believed_best=believed_best, run_ids=run_ids, objective=objective)


def admitted_policy(experiment: ExperimentRecord) -> holdout.ExperimentPolicy:
    """The verified record's holdout and evaluation policy by saved scoring's rule (holdout.policy_from_metadata),
    validated whether or not a holdout is present: a malformed present holdout or evaluation (an explicit null
    included) is ERR_HOLDOUT_TAMPERED, never an absent policy."""
    try:
        return holdout.policy_from_metadata(experiment.metadata, manifest_path=experiment.manifest_path)
    except holdout.HoldoutError as exc:
        raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED) from exc


def confirm_admission(
    experiment: ExperimentRecord,
    *,
    store_root: Path,
    admission: str,
    records: dict[str, object],
    release: dict[str, object] | None = None,
) -> None:
    """Confirm under the experiment's manifest lock (confirm_experiment_admission) that the experiment is still active
    at the location closeout read it from (else ERR_EXPERIMENT_ARCHIVED), that its holdout transaction records are
    still exactly `records` (_records: the seal record and receipt closeout reconciled or committed, or their absence;
    else ERR_HOLDOUT_TAMPERED) and that its admission is still `admission` (else ERR_ADMISSION_CHANGED): the
    linearization point of every closeout path that does not seal. `release` is a public holdout result written under
    that same lock once all three held, so no result is ever released for an admission, seal or receipt that changed
    or into a directory the experiment left (before repair-30 a missing result was regenerated first; before repair-31
    a seal or receipt nulled by a metadata merge at this seam still released a result the dashboard read as sealed,
    and an archive at this seam recreated the former live directory)."""
    files = _HoldoutFiles.of(experiment)
    expected = ar_types.json_identity(records)

    def admitted(metadata: dict[str, object]) -> bool:
        if ar_types.json_identity(_records(metadata)) != expected:
            raise holdout.HoldoutChangedError("holdout_opening_conflict")
        return boundary.admission_identity(metadata) == admission

    try:
        confirm_experiment_admission(
            store_root=store_root,
            experiment_id=experiment.experiment_id,
            admitted=admitted,
            then=None if release is None else lambda: ar_types.write_json(files.result, release),
            location=experiment.manifest_path,
        )
    except holdout.HoldoutChangedError as exc:
        if str(exc).startswith("holdout_admission_changed"):
            raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED) from exc
        raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED) from exc
    except ExperimentValidationError as exc:
        if str(exc).startswith("experiment_location_changed"):
            raise ct.CloseoutError(ct.ERR_EXPERIMENT_ARCHIVED) from exc
        raise


def _records(metadata: dict[str, object]) -> dict[str, object]:
    """The holdout transaction records present in `metadata` (seal record, opening receipt), absent keys omitted, so
    a nulled record (present, null) differs from an absent one."""
    return {key: metadata[key] for key in (holdout.SEAL_RECORD_KEY, holdout.OPENING_RECEIPT_KEY) if key in metadata}


def _sealed_record(
    metadata: dict[str, object],
    *,
    identity: tuple[holdout.HoldoutSpec, aggregate.RecipeGroup | _Claimed, list[str], str],
    admission: str,
    files: _HoldoutFiles,
) -> tuple[dict[str, object], bool]:
    """The sealed holdout's result, rebuilt without re-scoring and reconciled with every surviving record (see
    _open_holdout) of the experiment `metadata`, and whether the public file still needs releasing. Nothing is
    written here."""
    spec, believed_best, run_ids, objective = identity
    summary = _released_summary(files.summary)
    if holdout.SEAL_RECORD_KEY not in metadata:  # sealed before repair-29: the public record alone
        if holdout.OPENING_RECEIPT_KEY in metadata or _present(files.opening):
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:seal_record_missing")
        if not _present(files.result):
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_missing")
        record = _read_record(files.result, token="record_invalid")
        if set(record) != _PUBLIC_KEYS or record.get("enabled") is not True or record.get("sealed") is not True:
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_invalid")
        _check_result(record, spec=spec, believed_best=believed_best, run_ids=run_ids, objective=objective)
        _agree_released(summary, record)
        return record, False
    seal = metadata[holdout.SEAL_RECORD_KEY]
    if (
        not isinstance(seal, dict)
        or set(seal) not in (_SEAL_KEYS_V29, _SEAL_KEYS)
        or not all(_is_digest(value) for value in seal.values())
    ):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:seal_record_invalid")
    if seal["admission_sha256"] != _sha256(admission):
        raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED)
    if "receipt_sha256" in seal:
        receipt = metadata.get(holdout.OPENING_RECEIPT_KEY)
        if (
            not isinstance(receipt, dict)
            or _sha256(ar_types.json_identity(receipt)) != seal["receipt_sha256"]
            or receipt.get("opening_sha256") != seal["opening_sha256"]
        ):
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:receipt_mismatch")
    elif holdout.OPENING_RECEIPT_KEY in metadata:  # a repair-29 seal never had a receipt beside it
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:seal_record_invalid")
    if not _present(files.opening):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_missing")
    opening = _read_record(files.opening, token="opening_invalid")
    if seal["opening_sha256"] != _sha256(ar_types.json_identity(opening)) or opening.get("released") is not False:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opening_mismatch")
    _check_result(opening, spec=spec, believed_best=believed_best, run_ids=run_ids, objective=objective)
    record = _public_result(opening)
    _agree_released(summary, record)
    if _present(files.result):
        if ar_types.json_identity(_read_record(files.result, token="record_invalid")) != ar_types.json_identity(record):
            raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_inconsistent")
        return record, False
    return record, True


@dataclass(frozen=True)
class _Claimed:
    """A published result's own candidate claims (its recipe and search mean), for a reader without the leaderboard
    (released_holdout): the fields _check_result reads from a recipe group."""

    recipe_key: object
    trio_mean: object


def released_holdout(metadata: dict[str, object], closeout_dir: Path) -> dict[str, object]:
    """The published holdout result (`closeout_dir`/holdout_result.json) of an experiment whose manifest metadata is
    `metadata`, returned only while it is reconciled with the experiment's current holdout records exactly as
    closeout's sealed replay reconciles it (_sealed_record: the sealed spec, the seal record against the current
    admission, the opening receipt and the internal opening for a modern seal; the exact public schema for a seal from
    before repair-29), on its own claimed candidate (recipe, runs, search mean: a reader has no leaderboard) under the
    objective the manifest itself names (context.metadata_primary_metric, never the result's own field). The record
    returned is the one that reconciliation produced (the rebuilt result of a modern seal, the reconciled public file
    of an older one), never an earlier read. Anything else is a CloseoutError naming the disagreement, so a public
    reader never reports a result as sealed after a later metadata change invalidated its seal (before repair-32 the
    dashboard trusted the file's own `sealed` field while closeout refused `receipt_mismatch`; before repair-33 it
    displayed its own earlier read, and an objective changed from BMC to CORR left the old BMC value sealed). A
    read-only check: nothing is written or scored."""
    try:
        spec = holdout.spec_from_metadata(metadata.get(holdout.METADATA_KEY))
    except holdout.HoldoutError as exc:
        raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED) from exc
    if spec is None or not spec.sealed:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:not_sealed")
    files = _HoldoutFiles(
        closeout_dir / ct.CLOSEOUT_HOLDOUT_OPENING_FILENAME,
        closeout_dir / ct.CLOSEOUT_HOLDOUT_FILENAME,
        closeout_dir / ct.CLOSEOUT_EVIDENCE_FILENAME,
    )
    claim = _read_record(files.result, token="record_invalid")
    run_ids = claim.get("run_ids")
    if not isinstance(run_ids, list) or not all(isinstance(run, str) for run in run_ids):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_invalid")
    claimed = _Claimed(claim.get("recipe_key"), claim.get("search_trio_mean"))
    record, _ = _sealed_record(
        metadata,
        identity=(spec, claimed, list(run_ids), context.metadata_primary_metric(metadata)),
        admission=boundary.admission_identity(metadata),
        files=files,
    )
    return record


def _refuse_released(experiment: ExperimentRecord, files: _HoldoutFiles, *, token: str) -> None:
    """Nothing was ever opened: no seal record, receipt, opening, public result or released summary survives, else
    ERR_HOLDOUT_TAMPERED `token`."""
    metadata = experiment.metadata
    if (
        holdout.SEAL_RECORD_KEY in metadata
        or holdout.OPENING_RECEIPT_KEY in metadata
        or _present(files.opening)
        or _present(files.result)
        or _summary_holdout(_released_summary(files.summary)) is not None
    ):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_TAMPERED}:{token}")


def _released_summary(path: Path) -> dict[str, object] | None:
    """The evidence summary a previous closeout wrote (None when none survives). An unreadable summary is
    ERR_HOLDOUT_REUSE `summary_invalid`."""
    if not _present(path):
        return None
    return _read_record(path, token="summary_invalid")


def _summary_holdout(summary: dict[str, object] | None) -> object:
    """The holdout a previous closeout released in its summary (None when no summary survives or it released none)."""
    return None if summary is None else summary.get("holdout")


def _agree_released(summary: dict[str, object] | None, record: dict[str, object]) -> None:
    """Every record a previous closeout's summary attributes to the released candidate agrees with the rebuilt
    result, else ERR_HOLDOUT_REUSE `record_inconsistent`:
    - its released holdout, when it holds one, is exactly the result (never overwritten by another);
    - its believed best (the candidate that summary opened) names the result's recipe, search mean and runs;
    - its leaderboard row of that recipe carries the same search mean and runs;
    - its champion, when it is the result's only run, carries the same search mean (one run's mean is its own score;
      a multi-run mean proves no single component).
    Each is checked where the summary records it (an older summary may lack a field, never contradict one). Before
    repair-33 only the nested holdout mirror was read: removing it replayed an edited 0.91 and overwrote a surviving
    believed best naming the same run, recipe and +1.189 search mean."""
    if summary is None:
        return
    inconsistent = ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_inconsistent")
    released = summary.get("holdout")
    if released is not None and ar_types.json_identity(released) != ar_types.json_identity(record):
        raise inconsistent
    claims = {"recipe_key": record.get("recipe_key"), "trio_mean": record.get("search_trio_mean")}
    claims["run_ids"] = record.get("run_ids")
    believed = summary.get("believed_best")
    if isinstance(believed, dict) and not _summary_agrees(
        believed, claims, keys=("recipe_key", "trio_mean", "run_ids")
    ):
        raise inconsistent
    rows = summary.get("leaderboard")
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and row.get("recipe_key") == claims["recipe_key"]:
            if not _summary_agrees(row, claims, keys=("trio_mean", "run_ids")):
                raise inconsistent
    champion = summary.get("champion")
    run_ids = record.get("run_ids")
    if (
        isinstance(champion, dict)
        and isinstance(run_ids, list)
        and len(run_ids) == 1
        and champion.get("run_id") == run_ids[0]
        and "metric" in champion
        and ar_types.json_identity(champion["metric"]) != ar_types.json_identity(claims["trio_mean"])
    ):
        raise inconsistent


def _summary_agrees(recorded: dict[str, object], claims: dict[str, object], *, keys: tuple[str, ...]) -> bool:
    """Whether each of `keys` a summary record carries equals the released claim (an absent key is no claim)."""
    return all(
        key not in recorded or ar_types.json_identity(recorded[key]) == ar_types.json_identity(claims[key])
        for key in keys
    )


_RESULT_KEYS = (
    "enabled",
    "mode",
    "holdout_n_eras",
    "era_gap",
    "holdout_eras",
    "fingerprint",
    "recipe_key",
    "run_ids",
    "primary_metric",
    "per_run_primary",
    "holdout_primary_mean",
    "search_trio_mean",
)
# The public result's exact schema: _RESULT_KEYS and `sealed`, what every producer since the first (eaffaa62) wrote.
# An internal opening marker (`released`, `admission_sha256`) or any other key is not a public result (before
# repair-31 a legacy-path record declaring itself `released: false` republished its own 123).
_PUBLIC_KEYS = frozenset({*_RESULT_KEYS, "sealed"})


def _result_fields(
    spec: holdout.HoldoutSpec,
    *,
    believed_best: aggregate.RecipeGroup | _Claimed,
    run_ids: list[str],
    objective: str,
    per_run: dict[str, object],
) -> dict[str, object]:
    """The result's fields (_RESULT_KEYS) for `spec`, the candidate and its per-run holdout values."""
    return {
        "enabled": True,
        "mode": spec.mode,
        "holdout_n_eras": spec.holdout_n_eras,
        "era_gap": spec.era_gap,
        "holdout_eras": list(spec.holdout_eras or ()),
        "fingerprint": spec.fingerprint,
        "recipe_key": believed_best.recipe_key,
        "run_ids": list(run_ids),
        "primary_metric": objective,
        "per_run_primary": per_run,
        "holdout_primary_mean": _holdout_mean(per_run, run_ids),
        "search_trio_mean": believed_best.trio_mean,
    }


def _public_result(opening: dict[str, object]) -> dict[str, object]:
    """The released result of a sealed opening: its result fields, `sealed: true`."""
    return {**{key: opening[key] for key in _RESULT_KEYS}, "sealed": True}


def _check_result(
    record: dict[str, object],
    *,
    spec: holdout.HoldoutSpec,
    believed_best: aggregate.RecipeGroup | _Claimed,
    run_ids: list[str],
    objective: str,
) -> None:
    """A saved opening or result must be the candidate's (recipe, exactly the selected runs in their order), on the
    spec's whole partition (mode, size, gap, eras, fingerprint) and objective, with one value per run (the mapping's
    keys are those runs, in any order: JSON objects are saved with sorted keys) and the mean those values derive in
    the runs' order: compared type-sensitively, else ERR_HOLDOUT_REUSE `record_identity_mismatch` (identity) or
    `record_inconsistent` (partition, objective, values, mean); nothing is re-scored. Before repair-30 the mapping's
    key order had to equal the run order, so an untouched two-run record scored `review, aaa` failed every replay."""
    recorded_runs = record.get("run_ids")
    if (
        not isinstance(recorded_runs, list)
        or not run_ids
        or recorded_runs != run_ids
        or record.get("recipe_key") != believed_best.recipe_key
        or record.get("fingerprint") != spec.fingerprint
    ):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_identity_mismatch")
    per_run = record.get("per_run_primary")
    if (
        not isinstance(per_run, dict)
        or len(per_run) != len(run_ids)
        or set(per_run) != set(run_ids)
        or not all(value is None or ar_types.is_finite_number(value) for value in per_run.values())
    ):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_inconsistent")
    expected = _result_fields(spec, believed_best=believed_best, run_ids=run_ids, objective=objective, per_run=per_run)
    if any(ar_types.json_identity(record.get(key)) != ar_types.json_identity(expected[key]) for key in _RESULT_KEYS):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:record_inconsistent")


def _holdout_mean(per_run: dict[str, object], run_ids: list[str]) -> float | None:
    """The mean of the numeric per-run values, in run order (None when no run scored a value), always finite
    (ar_types.finite_mean: the ordinary order and result, and the exact mean where the running sum would overflow), so
    a saved non-finite mean never equals it (before repair-32 two finite 1e308 values replayed a saved Infinity and
    refused the true mean 1e308)."""
    values = [per_run[run_id] for run_id in run_ids if ar_types.is_finite_number(per_run.get(run_id))]
    return ar_types.finite_mean(cast(list[float], values)) if values else None


def _verify_holdout_fingerprint(
    experiment: ExperimentRecord, *, spec: holdout.HoldoutSpec, run_ids: list[str], runs_dir: Path
) -> None:
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    era_order_raw = evaluation.get("population_eras")
    if isinstance(era_order_raw, list) and all(isinstance(era, str) for era in era_order_raw):
        era_order = tuple(era_order_raw)
    elif boundary.is_program_workflow(experiment):
        raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED)
    else:
        era_order = _run_era_order(runs_dir, run_ids[0])
    try:
        holdout.verify_fingerprint(spec, era_order=era_order)
    except holdout.HoldoutError as exc:
        raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED) from exc


def _read_record(path: Path, *, token: str) -> dict[str, object]:
    """One closeout holdout record: a regular file holding a JSON object with no repeated key (holdout.decode_manifest,
    the manifests' strict rule), else ERR_HOLDOUT_REUSE `token`."""
    try:
        if not path.is_file() or path.is_symlink():
            raise ValueError(token)
        record = holdout.decode_manifest(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:{token}") from exc
    if not isinstance(record, dict):
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:{token}")
    return record


def _confirm_no_opening(experiment: ExperimentRecord, *, store_root: Path, admission: str) -> None:
    """A no-candidate closeout opens nothing: its (validated) holdout must be unopened and unsealed, with no seal
    record, receipt, opening, result or released summary surviving, and its admission is confirmed under the
    manifest lock."""
    spec = admitted_policy(experiment).spec
    if spec is not None and spec.sealed:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opened_without_candidate")
    try:
        _refuse_released(experiment, _HoldoutFiles.of(experiment), token="opened_without_candidate")
    except ct.CloseoutError as exc:
        raise ct.CloseoutError(f"{ct.ERR_HOLDOUT_REUSE}:opened_without_candidate") from exc
    confirm_admission(experiment, store_root=store_root, admission=admission, records={})


def _present(path: Path) -> bool:
    """Whether anything (a file, a directory, a dangling link) occupies `path`."""
    return os.path.lexists(path)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and not set(value) - set("0123456789abcdef")


def _run_era_order(runs_dir: Path, run_id: str) -> tuple[str, ...]:
    """Read prediction eras only for historical experiments without frozen population identity."""
    run_dir = runs_dir / run_id
    run_manifest = json.loads(resolve_run_manifest_path(run_dir).read_text(encoding="utf-8"))
    artifacts = run_manifest.get("artifacts") if isinstance(run_manifest, dict) else None
    predictions_rel = artifacts.get("predictions") if isinstance(artifacts, dict) else None
    if isinstance(predictions_rel, str) and predictions_rel.strip():
        predictions_path = (run_dir / predictions_rel).resolve()
    else:
        parquet_files = sorted((run_dir / "artifacts" / "predictions").glob("*.parquet"))
        if len(parquet_files) != 1:
            raise ct.CloseoutError(ct.ERR_HOLDOUT_TAMPERED)
        predictions_path = parquet_files[0].resolve()
    return holdout.read_prediction_era_order(predictions_path)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build_evidence(
    *,
    experiment: ExperimentRecord,
    state: dict[str, object],
    store_root: Path,
    program_workflow: bool | None = None,
    admission: str | None = None,
) -> dict[str, object]:
    """Strict, deterministic evidence build. Raises ``CloseoutError`` on any evidence corruption. ``program_workflow``
    is closeout's strict classification (boundary.program_workflow, computed here when not given); ``admission`` is
    the scientific admission closeout verified (boundary.admission_identity of `experiment`, computed here when not
    given), bound through the holdout opening, seal or confirmation (_open_holdout). With no candidate the admission
    is confirmed under the manifest lock, and a holdout already opened or sealed refuses rather than vanishing."""
    admission = boundary.admission_identity(experiment.metadata) if admission is None else admission
    # The verified record's policy first: a malformed holdout or evaluation (an explicit null included) is
    # ERR_HOLDOUT_TAMPERED before any consumer (the program baseline's recipe, the opening) reads either.
    admitted_policy(experiment)
    journal_path = memory.journal_path(experiment)
    config_dir = memory.configs_dir(experiment)
    parsed = _parse_journal_strict(journal_path)
    seed_path = boundary.seed_change_path(experiment)
    runs_dir = store_root / "runs"
    configs, resolved, unproven = _validate_completed_configs(
        parsed,
        config_dir=config_dir,
        seed_path=seed_path,
        runs_dir=runs_dir,
        baseline=boundary.program_baseline_dispatch(experiment),
        objective=context.primary_metric(experiment),
        last_round=_last_round(state),
        champion=state.get("champion"),
    )

    entries = [entry for _, entry in parsed]
    leaderboard = aggregate.group_rows(resolved)
    raw_recommendation = state.get("recommendation")
    recommendation = raw_recommendation if isinstance(raw_recommendation, dict) else None
    if program_workflow is None:
        program_workflow = boundary.program_workflow(experiment)
    _reconcile_journal(
        parsed,
        state,
        verify=lambda seed_key, stored: recovery.verify_completed_outcome(
            store_root,
            stored,
            seed_key=seed_key,
            seed_path=seed_path,
            objective=context.primary_metric(experiment),
            experiment_id=experiment.experiment_id,
            surviving=recovery.surviving_run_id(state, seed_key),
            champion=state.get("champion"),
            diagnostics=lambda run_id, metrics: context.event_diagnostics(
                root=store_root, experiment=experiment, run_id=run_id, metrics=metrics
            ),
        ),
    )
    _reconcile_finish(parsed, state, raw_recommendation, program_workflow=program_workflow)
    no_candidate = bool(
        program_workflow
        and (recommendation is None or recommendation.get("unavailable") is True or not recommendation.get("config"))
    )
    if not leaderboard and not no_candidate:
        raise ct.CloseoutError(ct.ERR_LEADERBOARD_EMPTY)
    if no_candidate:
        _confirm_no_opening(experiment, store_root=store_root, admission=admission)

    # The recommendation's exact filename, as the finish validator accepted it (config_name: only a blank name is
    # none). Stripping looked up ` config_001.json` as its sibling `config_001.json` (repair-26). A program's
    # recommendation resolves by the finish validator's own rule (boundary.candidate_recipe_group: its exact file's
    # recipe among the completed groups), so an exact alias the finish accepted is never unresolved here (repair-27).
    # The recipe the finish accepted, when recorded (repair-28), selects the group and the name must still key to
    # it; a recommendation finished before that records none and resolves by its name, labelled `unrecorded`.
    believed_best_config = (
        ar_types.config_name(recommendation.get("config"))
        if program_workflow and recommendation is not None
        else _believed_best_config(state)
    )
    accepted_key = recommendation.get("recipe_key") if program_workflow and recommendation is not None else None
    if accepted_key is not None and (not isinstance(accepted_key, str) or not aggregate.is_recipe_key(accepted_key)):
        raise ct.CloseoutError(ct.ERR_RECOMMENDATION_CHANGED)
    believed_best_group = None
    if believed_best_config is not None and program_workflow and recommendation is not None:
        try:
            believed_best_group = boundary.candidate_recipe_group(
                experiment, believed_best_config, leaderboard, accepted_key=accepted_key
            )
        except ar_types.AgenticResearchValidationError as exc:
            if str(exc).startswith("agentic_research_finish_candidate_changed:"):
                raise ct.CloseoutError(ct.ERR_RECOMMENDATION_CHANGED) from exc
            believed_best_group = None
    elif believed_best_config is not None:
        believed_best_group = aggregate.group_for_config(
            leaderboard, believed_best_config, configs, seed_path=seed_path
        )
    if not no_candidate and (believed_best_config is None or believed_best_group is None):
        raise ct.CloseoutError(ct.ERR_BELIEVED_BEST_UNRESOLVED)
    _admit_unproven(experiment, unproven, group=None if no_candidate else believed_best_group, admission=admission)

    champion = state.get("champion") if isinstance(state.get("champion"), dict) else None
    completed = sum(1 for e in entries if e.get("status") == "completed")
    failed = sum(1 for e in entries if e.get("status") == "failed")
    skipped = sum(1 for e in entries if e.get("status") == "skipped")
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    unity = isinstance(evaluation, dict) and is_unity(str(evaluation.get("data_version", "")))

    return {
        "experiment_id": experiment.experiment_id,
        "believed_best": None
        if no_candidate or believed_best_group is None
        else {
            "config": believed_best_config,
            "recipe_key": believed_best_group.recipe_key,
            "trio_mean": believed_best_group.trio_mean,
            "trio_fnc_mean": believed_best_group.trio_fnc_mean,
            "count": believed_best_group.count,
            "run_ids": list(believed_best_group.run_ids),
            "recipe_identity": "recorded" if accepted_key is not None else "unrecorded",
        },
        "recommendation": recommendation,
        "champion": champion,
        "primary_metric": context.primary_metric(experiment),
        "leaderboard": [_leaderboard_row(group, unity=unity) for group in leaderboard],
        "observed_seed_noise": aggregate.observed_seed_noise(leaderboard),
        "failure_taxonomy": _failure_taxonomy(parsed),
        "coverage": _coverage(parsed),
        "parentage": _parentage(parsed),
        "duplicate_skips": skipped,
        "rounds_table": _rounds_table(parsed),
        "holdout": None
        if no_candidate or believed_best_group is None
        else _open_holdout(
            experiment=experiment, believed_best=believed_best_group, store_root=store_root, admission=admission
        ),
        "totals": {
            "journal_entries": len(entries),
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
        },
    }
