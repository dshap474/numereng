"""Session lifecycle and round driver: one execution path per round, one in-round retry.

Baseline, single-seed, seed trio, boundary rejection, duplicate, and terminal LLM failure all take
the same three steps - `_decide`, `_execute_round` (one outcome per seed), `_finalize_round`.

USAGE:
    from numereng.agentic_research.engine.loop import get_research_status, run_research

    run_research(store_root=".numereng", experiment_id="2026-09-01_my-exp", max_rounds=50)
    status = get_research_status(store_root=".numereng", experiment_id="2026-09-01_my-exp")
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from numereng.agentic_research.engine import aggregate, boundary, context, llm, memory, recovery
from numereng.agentic_research.engine import types as ar_types

# Imported under their underscore aliases on purpose: these two are the monkeypatch seam the loop
# tests reach for (`loop._safe_report`, `loop._call_research_llm`).
from numereng.agentic_research.engine.context import safe_report as _safe_report
from numereng.agentic_research.engine.llm import call_research_llm as _call_research_llm
from numereng.agentic_research.engine.types import (
    AgenticResearchDuplicateCandidate,
    AgenticResearchValidationError,
)
from numereng.config.training import load_training_config_json
from numereng.config.training.loader import parse_training_config_bytes
from numereng.features import holdout
from numereng.features.experiments import (
    ExperimentRecord,
    ExperimentReport,
    ExperimentTrainResult,
    freeze_experiment_holdout,
    get_experiment,
    merge_experiment_metadata,
    train_experiment,
)
from numereng.features.scoring.batch_service import score_run_batch
from numereng.features.scoring.run_service import _frozen_teacher_source, store_datasets_root
from numereng.features.store import index_run, resolve_store_root
from numereng.features.telemetry import bind_launch_metadata
from numereng.features.training.errors import TrainingError

__all__ = ["get_research_status", "run_research"]

# Per-round scratch keys, dropped from the session state once the round is recorded. Only
# `_pending_run_id` and `_pending_llm` are still written: both carry a fact across a `raise`, which
# a return value cannot. The rest stay listed so a state file resumed from an older version of this
# module is still cleaned.
_PENDING_KEYS = (
    "_pending_parent",
    "_pending_config",
    "_pending_config_path",
    "_pending_run_id",
    "_pending_changes",
    "_pending_llm",
)
# The finish record _finish_outcomes persists before its append (repair-29 onward, unchanged since).
_PENDING_FINISH_KEYS = frozenset(
    {"round_number", "recommendation", "stop_reason", "proposal", "outcome", "retry_token"}
)
_TERMINAL_FINISH_REASONS = {
    ar_types.STOP_REASON_AGENT_FINISHED,
    ar_types.STOP_REASON_BUDGET_EXHAUSTED,
}


# --------------------------------------------------------------------------- #
# Session state and preflight
# --------------------------------------------------------------------------- #


def _save(experiment: ExperimentRecord, state: dict[str, object]) -> None:
    memory.heartbeat(state)
    memory.save_state(experiment, state)


def _is_terminal_stop(state: dict[str, object]) -> bool:
    return ar_types.status_value(state.get("status")) != "running"


def _budget_fields(experiment: ExperimentRecord, state: dict[str, object]) -> tuple[int | None, int | None, int | None]:
    budget = ar_types.as_int(experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY), default=0)
    budget_rounds = budget if budget > 0 else None
    consumed = ar_types.as_int(state.get("consumed_rounds"), default=0)
    remaining = max(0, budget - consumed) if budget_rounds is not None else None
    return budget_rounds, consumed if budget_rounds is not None else None, remaining


def _recommendation(state: dict[str, object]) -> dict[str, object] | None:
    value = state.get("recommendation")
    return dict(value) if isinstance(value, dict) else None


def _clear_pending(state: dict[str, object]) -> None:
    """Drop the per-round scratch keys once the round has been recorded."""
    for key in _PENDING_KEYS:
        state.pop(key, None)


def _apply_failure(state: dict[str, object], message: str | None) -> None:
    """Record a failed round: bump the consecutive-failure counter and bail at the threshold."""
    failures = ar_types.as_int(state.get("failed_rounds_counter"), default=0) + 1
    state.update({"last_checkpoint": "round_failed", "failed_rounds_counter": failures, "last_error": message})
    if failures >= ar_types.CONSECUTIVE_FAILURE_BAIL_THRESHOLD:
        state["status"] = "stopped"
        state["stop_reason"] = f"consecutive_failures:{failures}"
        state["last_checkpoint"] = "consecutive_failures_bail"


def _champion(state: dict[str, object]) -> dict[str, object] | None:
    """The state's mechanically advanced champion `{config, run_id, metric, round}`, if any."""
    champion = state.get("champion")
    return dict(champion) if isinstance(champion, dict) else None


def _run_result(
    *,
    experiment: ExperimentRecord,
    state: dict[str, object],
    rounds: list[ar_types.ResearchRoundResult],
    interrupted: bool,
) -> ar_types.ResearchRunResult:
    return ar_types.ResearchRunResult(
        experiment_id=experiment.experiment_id,
        status=ar_types.status_value(state.get("status")),
        next_round_number=ar_types.as_int(state.get("next_round_number"), default=1),
        total_rounds_completed=ar_types.as_int(state.get("total_rounds_completed"), default=0),
        last_checkpoint=str(state.get("last_checkpoint") or "initialized"),
        stop_reason=ar_types.optional_str(state.get("stop_reason")),
        champion=_champion(state),
        rounds=tuple(rounds),
        interrupted=interrupted,
        budget_rounds=_budget_fields(experiment, state)[0],
        consumed_rounds=_budget_fields(experiment, state)[1],
        remaining_rounds=_budget_fields(experiment, state)[2],
        recommendation=_recommendation(state),
    )


def _prevalidate_seed_configs(experiment: ExperimentRecord) -> None:
    """Validate authored seed configs against the training contract before entering the loop.

    A key that parses loosely but the dispatcher rejects otherwise fails every round and bails the
    session after five failures; loading through the contract here names it up front.
    """
    config_dir = memory.configs_dir(experiment)
    verified = boundary.verified_baseline(experiment)  # None only for a genuine unmarked experiment (program_workflow)
    pinned = verified[0] if verified is not None else None
    configs: list[tuple[str, Callable[[], object]]] = (
        [(pinned.path.name, partial(parse_training_config_bytes, pinned.data))]  # the bytes its receipt reached
        if pinned is not None
        else [
            (path.name, partial(load_training_config_json, path))
            for path in boundary.seed_config_paths(config_dir) or sorted(config_dir.glob("*.json"))[:1]
        ]
    )
    for name, load in configs:
        try:
            load()
        except Exception as exc:
            raise AgenticResearchValidationError(f"agentic_research_seed_config_invalid:{name}:{exc}") from exc


# --------------------------------------------------------------------------- #
# The three round steps: decide, execute, finalize
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Proposal:
    """One round's accepted proposal: what to run, what to write, and which model said so."""

    decision: ar_types.ResearchDecision
    memo: str
    llm_source: str | None = None


def _decide(
    root: Path,
    experiment: ExperimentRecord,
    state: dict[str, object],
    report: ExperimentReport | None,
    round_label: str,
    baseline: bool,
    *,
    program_text: str | None = None,
) -> _Proposal:
    """One proposal: the synthetic baseline decision, or one rendered, called, parsed LLM round.

    The baseline round asks nobody - it copies the authored seed and returns a decision whose parent
    is that copy - so it records like any LLM round, whose transport and parse failures dump the
    prompt (and any raw response) beside the round artifacts. The prompt renders `program_text`, the program
    document the round verified against its receipt (boundary.verified_program_text; verified here when not
    given), never a second read: before repair-27 a PROGRAM.md replaced after admission entered the prompt.
    """
    if baseline:
        name = boundary.baseline_config(experiment, round_label).name
        learning = f"Baseline round (copy of seed `{name}`) before asking the LLM for mutations."
        decision = ar_types.ResearchDecision("train", learning, name, ())
        return _Proposal(decision, f"# {round_label} Research State\n\n{learning}\n")
    artifact_dir = memory.rounds_dir(experiment)
    built = context.build_context(root=root, experiment=experiment, report=report, state=state)
    text = boundary.verified_program_text(experiment) if program_text is None else program_text
    prompt = llm.render_program_prompt(built, program_text=text)
    schema = llm.PROGRAM_RESPONSE_SCHEMA
    raw_response: str | None = None
    try:
        raw_response, model_source = _call_research_llm(
            prompt=prompt, artifact_dir=artifact_dir, round_label=round_label, schema=schema
        )
        # Attribution has to survive a parse failure, which leaves by `raise` and not by return.
        state["_pending_llm"] = model_source
        response = llm.parse_llm_response(raw_response)
    except Exception as exc:
        memory.write_failure_debug(
            artifact_dir=artifact_dir, round_label=round_label, prompt=prompt, error=str(exc), raw_response=raw_response
        )
        raise
    return _Proposal(response.decision, response.round_markdown, model_source)


def _execute_round(
    root: Path,
    experiment: ExperimentRecord,
    state: dict[str, object],
    round_number: int,
    round_label: str,
    action: ar_types.ResearchAction,
    proposal: _Proposal,
) -> list[dict[str, object]]:
    """Materialize, train, score, and champion-check one config per requested seed.

    One decision is still one round: `decision.seeds or (None,)` is a single unseeded run or a seed
    trio, each seed carries its own outcome (config, run, journal line), a per-seed failure never
    aborts the rest, and the champion advances per completed run. An outcome is flagged `rejected`
    when the boundary refused it outright - unanimous, that flag earns the round its one retry.
    """
    decision = proposal.decision
    changes = _changes_payload(decision)
    seed_path = boundary.seed_change_path(experiment)
    baseline_path = memory.configs_dir(experiment) / str(decision.parent_config) if action == "baseline" else None
    outcomes: list[dict[str, object]] = []
    for seed in decision.seeds or (None,):
        seed_key = "default" if seed is None else str(seed)
        saved_outcome = _pending_seed_outcome(state, seed_key)
        if saved_outcome is not None and (
            saved_outcome.get("status") == "completed" or bool(saved_outcome.get("terminal_recovery"))
        ):
            restored = dict(saved_outcome)
            restored["_journaled"] = bool(saved_outcome.get("journaled"))
            config_name = ar_types.config_name(restored.get("config"))
            if config_name is not None:
                restored["config_path"] = memory.configs_dir(experiment) / config_name
            outcomes.append(restored)
            continue
        started_at = time.monotonic()
        # The top-level reservation persisted with every save after launch: this seed's run unless another seed of the
        # reservation claims it. Captured before it is overwritten, so a substituted nested run ID is compared with it.
        surviving = _surviving_run_id(state, seed_key)
        state["_pending_run_id"] = (
            ar_types.optional_str(saved_outcome.get("run_id")) if saved_outcome is not None else None
        )
        config_path: Path | None = None
        outcome: dict[str, object] = {
            "seed": seed,
            "changes": list(changes),
            "learning": decision.reason,
            "_pending_seed_key": seed_key,
        }
        if saved_outcome is not None:
            for key in ("run_id", "config"):
                if saved_outcome.get(key) is not None:
                    outcome[key] = saved_outcome[key]
        try:
            config_path = baseline_path or boundary.materialize_config(
                experiment=experiment, round_label=round_label, decision=decision, seed=seed
            )
            outcome.update({"config": config_path.name, "config_path": config_path})
            # The one image of this seed's config: its seed, the baseline check, the reserved run ID and the fit
            # all consume it, and the file is never read again for any of them (_train_and_score).
            payload = load_training_config_json(config_path)
            outcome["recipe_key"], outcome["seed"] = recovery.dispatched_identity(
                root, saved_outcome, payload, seed=seed, seed_path=seed_path, surviving=surviving
            )
            _persist_pending_seed_outcome(experiment, state, seed_key, outcome, status="prepared")
            run_id, metric, fnc, corr, score_event = _train_and_score(
                root,
                experiment,
                state,
                round_label,
                config_path,
                seed_key=seed_key,
                baseline=action == "baseline",
                payload=payload,
            )
            outcome.update(
                {
                    "status": "completed",
                    "run_id": run_id,
                    "metric": ar_types.optional_float(metric),
                    "fnc": ar_types.optional_float(fnc),
                    "benchmark_corr": ar_types.optional_float(corr),
                    "score_event": score_event,
                    "is_champion": _advance_champion(state, round_number, config_path, run_id, metric),
                }
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            failed_run_id = ar_types.optional_str(state.get("_pending_run_id"))
            terminal_recovery = False
            if failed_run_id is not None:
                try:
                    _assert_pending_run_resumable(root, failed_run_id, experiment_id=experiment.experiment_id)
                except AgenticResearchValidationError:
                    terminal_recovery = True
            outcome.update(
                {
                    "status": "skipped" if isinstance(exc, AgenticResearchDuplicateCandidate) else "failed",
                    "rejected": config_path is None and isinstance(exc, AgenticResearchValidationError),
                    "run_id": ar_types.optional_str(state.get("_pending_run_id")),
                    "learning": f"Round skipped: {exc}",
                    "error": str(exc),
                    "terminal_recovery": terminal_recovery,
                }
            )
        outcome.update({"llm": proposal.llm_source, "at": ar_types.utc_now_iso()})
        outcome["wall_seconds"] = max(0.0, time.monotonic() - started_at)
        _persist_pending_seed_outcome(experiment, state, seed_key, outcome)
        outcomes.append(outcome)
    return outcomes


_surviving_run_id = recovery.surviving_run_id


def _train_and_score(
    root: Path,
    experiment: ExperimentRecord,
    state: dict[str, object],
    round_label: str,
    config_path: Path,
    *,
    seed_key: str,
    baseline: bool = False,
    payload: dict[str, object] | None = None,
) -> tuple[str, float, float | None, float | None, dict[str, object]]:
    """Train one config, materialize deferred scoring, and read back its score from the run's own scoring event
    (recovery.run_score_event: every surviving copy of the run's current score agreeing; the objective a finite
    number by the one number rule, else `agentic_research_primary_score_invalid:<run>`, absent after scoring
    `primary_score_missing`), returned with that event's record for the row (`score_event`: objective, digest and the
    predictions image its producer scored, recovery.event_binding, read before the champion advances). An
    experiment report row for the run that states another primary value is `primary_score_conflict:<run>`, refused
    before the champion advances (before repair-32 the report row was preferred: a report value of 0.91 beside a
    scored 0.11 was journaled and championed, and a Boolean `true` was journaled as 1.0). `payload` is
    the one image of `config_path` (loaded here when not given): a baseline round dispatches a fit only for its
    deterministic config (boundary.assert_baseline_round_config), checked on this image before a run ID is reserved,
    and the reserved ID (boundary.intended_run_id), the training state (train_experiment `config`) and both teacher
    checks consume the same image; the path only names the run's config. Before repair-27 the ID helper and training
    reread the path after the check, so a config changed in between trained nine epochs under a two-epoch check. A
    run already reserved stays the unfinished-run guard's."""
    data_root = store_datasets_root(root)  # the baseline the training store's fit consumes
    payload = load_training_config_json(config_path) if payload is None else payload
    boundary.assert_model_baseline_identity(experiment, payload, data_root=data_root)
    pending = state.get("pending_round")
    saved = _pending_seed_outcome(state, seed_key)
    pending_run_id = ar_types.optional_str(saved.get("run_id")) if saved is not None else None
    if pending_run_id:
        _assert_pending_run_resumable(root, pending_run_id, experiment_id=experiment.experiment_id)
        run_dir = root / "runs" / pending_run_id
        trained = ExperimentTrainResult(
            experiment_id=experiment.experiment_id,
            run_id=pending_run_id,
            predictions_path=run_dir / "artifacts" / "predictions" / "predictions.parquet",
            results_path=run_dir / "results.json",
        )
    else:
        if baseline:
            boundary.assert_baseline_round_config(experiment, payload, config_path.name)
        intended_run_id = boundary.intended_run_id(payload)
        state["_pending_run_id"] = intended_run_id
        saved = _pending_seed_outcome(state, seed_key) or {}
        saved.update({"run_id": intended_run_id, "config": config_path.name, "status": "launching"})
        _persist_pending_seed_outcome(experiment, state, seed_key, saved)
        with bind_launch_metadata(source="feature.agentic_research.train", operation_type="run", job_type="run"):
            try:
                trained = train_experiment(
                    store_root=root, experiment_id=experiment.experiment_id, config_path=config_path, config=payload
                )
            except TrainingError as exc:
                trained = boundary.reuse_finished_run_on_hash_collision(
                    root=root, experiment=experiment, exc=exc, index_run=index_run
                )
                if trained is None:
                    if not (root / "runs" / intended_run_id).exists():
                        state["_pending_run_id"] = None
                        saved = _pending_seed_outcome(state, seed_key) or {}
                        saved.pop("run_id", None)
                        saved["status"] = "launch_failed"
                        _persist_pending_seed_outcome(experiment, state, seed_key, saved)
                    raise
    state["_pending_run_id"] = trained.run_id
    if isinstance(pending, dict):
        saved = _pending_seed_outcome(state, seed_key) or {}
        saved.update({"run_id": trained.run_id, "config": config_path.name, "status": "trained"})
        _persist_pending_seed_outcome(experiment, state, seed_key, saved)
    boundary.record_round_config_in_run_plan(experiment=experiment, round_label=round_label, config_path=config_path)
    # Pin the frozen holdout from the first trained run's eras BEFORE any scoring, so the
    # holdout block is excluded from every metric the LLM loop sees. No-op when no holdout
    # was requested and idempotent once frozen.
    freeze_experiment_holdout(store_root=root, experiment_id=experiment.experiment_id, run_id=trained.run_id)
    boundary.assert_model_baseline_identity(experiment, payload, data_root=data_root)
    objective = context.primary_metric(experiment)
    event = recovery.run_score_event(root, trained.run_id)
    if recovery.event_value(event, objective, run_id=trained.run_id) is None:
        with bind_launch_metadata(source="feature.agentic_research.score_round", operation_type="run", job_type="run"):
            score_run_batch(run_ids=(trained.run_id,), store_root=root, stage=ar_types.SCORING_STAGE)
        event = recovery.run_score_event(root, trained.run_id)
    metric_value = recovery.event_metric(event, objective, run_id=trained.run_id)
    report = _safe_report(root=root, experiment_id=experiment.experiment_id)
    row = context.row_for_run(report, trained.run_id)
    if row is not None and row.metric_value is not None and ar_types.optional_float(row.metric_value) != metric_value:
        raise AgenticResearchValidationError(f"agentic_research_primary_score_conflict:{trained.run_id}")
    assert event is not None  # event_metric refused a missing event
    binding = recovery.event_binding(root, trained.run_id, event, objective)  # the selected image, before champion
    event_fnc, benchmark_corr = context.event_diagnostics(
        root=root, experiment=experiment, run_id=trained.run_id, metrics=event.metrics
    )
    fnc_value = row.fnc_mean if row is not None else None
    return (
        trained.run_id,
        metric_value,
        event_fnc if fnc_value is None else fnc_value,
        benchmark_corr,
        binding,
    )


def _advance_champion(
    state: dict[str, object], round_number: int, config_path: Path, run_id: str, metric: object
) -> bool:
    typed = ar_types.optional_float(metric)
    champion = state.get("champion")
    current = ar_types.optional_float(champion.get("metric")) if isinstance(champion, dict) else None
    if typed is None or current is not None and typed <= current:
        return False
    state["champion"] = {"config": config_path.name, "run_id": run_id, "metric": typed, "round": round_number}
    return True


_assert_pending_run_resumable = recovery.assert_run_resumable


def _config_seed(config: Path | dict[str, object], *, seed_path: str | None = None) -> int | None:
    """Read the seed a config trains under (its image, or the file read once): the experiment's seed path first,
    then the known names.

    Model families name it differently (LGBM `random_state`, NN models `seed`), so the manifest's
    `agentic_research_seed_path` wins.
    """
    payload = config if isinstance(config, dict) else load_training_config_json(config)
    return aggregate.config_seed(payload, seed_path=seed_path)


def _finalize_round(
    experiment: ExperimentRecord,
    state: dict[str, object],
    round_number: int,
    round_label: str,
    action: ar_types.ResearchAction,
    decision: ar_types.ResearchDecision,
    outcomes: list[dict[str, object]],
    memo: str | None,
    retry_token: str | None,
) -> ar_types.ResearchRoundResult:
    """The one journal write site, memo write, and state update: one decision is one round.

    The round completes when any seed did, is skipped when a duplicate was the best that happened,
    and fails otherwise; the primary outcome (best completed seed, else the last) is what the memo,
    the state, and the result speak for.
    """
    entries = [_entry_from_outcome(o, round_number, round_label, action, decision) for o in outcomes]
    _journal_outcomes(experiment, state, outcomes, entries)
    completed = [index for index, outcome in enumerate(outcomes) if outcome["status"] == "completed"]
    skipped = any(outcome["status"] == "skipped" for outcome in outcomes)
    round_status = "completed" if completed else "skipped" if skipped else "failed"
    index = max(completed, key=lambda i: _metric_sort_key(outcomes[i])) if completed else len(outcomes) - 1
    primary, primary_entry = outcomes[index], entries[index]

    extra_lines = [f"- retry: {retry_token}"] if retry_token else []
    if decision.seeds:
        extra_lines.append("- per-seed results:")
        extra_lines.extend(
            f"  - seed {o.get('seed')}: status={o['status']} run_id={o.get('run_id') or 'none'} "
            f"metric={o['metric'] if o.get('metric') is not None else 'none'}"
            for o in outcomes
        )
    memory.write_round_markdown(experiment, primary_entry, memo=memo, extra_lines=extra_lines or None)
    if memo and memo.strip() and "## Machine Result" not in memo.split("\n", 1)[0]:
        state["last_valid_memo_round"] = round_label
    recovery_pending = action != "finish" and any(
        outcome.get("status") == "failed"
        and ar_types.optional_str(outcome.get("run_id")) is not None
        and not outcome.get("terminal_recovery")
        for outcome in outcomes
    )
    if not recovery_pending:
        _clear_pending(state)
        state.pop("pending_round", None)
        state.pop("pending_finish", None)

    run_id = ar_types.optional_str(primary.get("run_id"))
    if not recovery_pending and action != "finish":
        state.update({"status": "running", "next_round_number": round_number + 1, "last_round_label": round_label})
    elif not recovery_pending:
        state.update({"next_round_number": round_number + 1, "last_round_label": round_label})
    state["updated_at"] = ar_types.utc_now_iso()
    if run_id is not None:
        state["last_run_id"] = run_id
    if recovery_pending:
        _apply_failure(state, ar_types.optional_str(primary_entry.get("error")))
        if state.get("last_checkpoint") != "consecutive_failures_bail":
            state["status"] = "interrupted"
            state["stop_reason"] = ar_types.STOP_REASON_INTERRUPTED
            state["last_checkpoint"] = "recovery_pending"
    elif round_status == "failed":
        if not state.get("finish_resolved"):
            _apply_failure(state, ar_types.optional_str(primary_entry.get("error")))
        else:
            state["last_error"] = ar_types.optional_str(primary_entry.get("error"))
    else:
        if action != "finish":
            state["total_rounds_completed"] = ar_types.as_int(state.get("total_rounds_completed"), default=0) + 1
        state.update({"last_checkpoint": "round_completed", "last_error": None, "failed_rounds_counter": 0})
    _save(experiment, state)
    config_path = primary.get("config_path")
    return ar_types.ResearchRoundResult(
        round_number,
        round_label,
        action,
        round_status,
        config_path if isinstance(config_path, Path) else None,
        run_id,
        ar_types.optional_float(primary.get("metric")),
        str(primary_entry.get("learning") or ""),
        memory.rounds_dir(experiment),
    )


def _journal_outcomes(
    experiment: ExperimentRecord,
    state: dict[str, object],
    outcomes: list[dict[str, object]],
    entries: list[dict[str, object]],
) -> None:
    """Append each outcome's journal line exactly once, idempotent against its durable identity.

    Every outcome carries a `journal_id` before its line is appended: a seed outcome's is persisted in its pending
    reservation first, a finish's in its pending finish (_finish_outcomes). An outcome restored with an id, or from a
    reservation written before repair-28 (no id), is reconciled with the journal (memory.recorded_journal_line): every
    line claiming its attempt by any surviving identity is a candidate; exactly one, equal to its line as a whole,
    marks it journaled without a second append, none appends it, and several or one that differs in any field is
    `agentic_research_journal_conflict:<id>` before anything is marked. An outcome already marked journaled must
    still find its one agreeing line. A new attempt of a seed (a recovered failure, a
    retry) is a new outcome with a new id, so genuine retries and distinct seeds stay distinct lines. Before repair-28
    an interruption after the append replayed the completed baseline as a second identical line; before repair-29 an id
    match alone marked the outcome, so a line edited to 0.89 or to another run was published. Restoration reads the
    journal strictly (memory.journal_strict: a torn, unterminated, undecodable, duplicate-key or malformed line refuses,
    never skipped, before the pending state is cleared) and a line of the same completed dispatch under another id,
    run or legacy tuple is a conflict (memory.recorded_journal_line), never a second completion (repair-30, 31). The
    interruption this recovers is a process stop: neither the append nor state.json is fsynced
    (memory.append_journal), so a torn final line refuses rather than being repaired."""
    lines: list[dict[str, object]] | None = None
    for outcome, entry in zip(outcomes, entries, strict=True):
        seed_key = ar_types.optional_str(outcome.get("_pending_seed_key"))
        journal_id = ar_types.optional_str(outcome.get("journal_id"))
        recorded = False
        if journal_id is not None or "_journaled" in outcome:  # restored from its reservation: possibly appended
            pending = state.get("pending_round")
            proposal = pending.get("proposal") if isinstance(pending, dict) else None
            if seed_key is not None and not memory.outcome_matches_proposal(outcome, proposal):
                label = journal_id if journal_id is not None else f"r{entry.get('round')}:{entry.get('seed')}"
                raise AgenticResearchValidationError(f"agentic_research_journal_conflict:{label}")
            lines = memory.journal_strict(experiment) if lines is None else lines
            if journal_id is not None:
                entry["journal_id"] = journal_id
            recorded = memory.recorded_journal_line(lines, entry)
            if outcome.get("_journaled") and not recorded:
                label = journal_id if journal_id is not None else f"r{entry.get('round')}:{entry.get('seed')}"
                raise AgenticResearchValidationError(f"agentic_research_journal_conflict:{label}")
        if not recorded:
            if journal_id is None:
                journal_id = uuid.uuid4().hex
                outcome["journal_id"] = journal_id
                if seed_key is not None:
                    stored = _pending_seed_outcome(state, seed_key) or {}
                    stored["journal_id"] = journal_id
                    _persist_pending_seed_outcome(experiment, state, seed_key, stored)
            entry["journal_id"] = journal_id
            memory.append_journal(experiment, entry)
            if lines is not None:
                lines.append(dict(entry))
        if seed_key is not None and not outcome.get("_journaled"):
            stored = _pending_seed_outcome(state, seed_key) or {}
            stored["journaled"] = True
            _persist_pending_seed_outcome(experiment, state, seed_key, stored)


def _entry_from_outcome(
    outcome: dict[str, object],
    round_number: int,
    round_label: str,
    action: ar_types.ResearchAction,
    decision: ar_types.ResearchDecision,
) -> dict[str, object]:
    """The round's journal line for one outcome (memory.outcome_line, the builder closeout rebuilds pending lines
    with)."""
    return memory.outcome_line(
        outcome, round_number=round_number, round_label=round_label, action=action, parent_config=decision.parent_config
    )


def _changes_payload(decision: ar_types.ResearchDecision) -> list[dict[str, object]]:
    return [{"path": change.path, "value": change.value} for change in decision.changes]


def _metric_sort_key(outcome: dict[str, object]) -> float:
    metric = ar_types.optional_float(outcome.get("metric"))
    return metric if metric is not None else float("-inf")


def _reserve_round(
    experiment: ExperimentRecord,
    state: dict[str, object],
    round_number: int,
    round_label: str,
    *,
    action: ar_types.ResearchAction,
) -> None:
    pending = state.get("pending_round")
    if isinstance(pending, dict) and ar_types.as_int(pending.get("round_number"), default=0) == round_number:
        return
    if _budget_fields(experiment, state)[2] == 0:
        raise AgenticResearchValidationError("agentic_research_round_budget_exhausted")
    state["consumed_rounds"] = ar_types.as_int(state.get("consumed_rounds"), default=0) + 1
    state["pending_round"] = {
        "round_number": round_number,
        "round_label": round_label,
        "action": action,
        "reserved_at": ar_types.utc_now_iso(),
        "proposal": None,
        "outcomes": {},
    }
    _save(experiment, state)


def _store_pending_proposal(experiment: ExperimentRecord, state: dict[str, object], proposal: _Proposal) -> None:
    pending = state.get("pending_round")
    if not isinstance(pending, dict):
        return
    pending["proposal"] = _proposal_payload(proposal)
    state["pending_round"] = pending
    _save(experiment, state)


def _reservation_schema(pending: object) -> bool:
    """Whether a present `pending_round` has the container shape _reserve_round writes: a mapping whose `outcomes`,
    when present and not null, maps seed keys to mappings (_pending_seed_outcome reads anything else as no outcome)."""
    if not isinstance(pending, dict):
        return False
    outcomes = pending.get("outcomes")
    return outcomes is None or (
        isinstance(outcomes, dict) and all(isinstance(value, dict) for value in outcomes.values())
    )


def _pending_seed_outcome(state: dict[str, object], seed_key: str) -> dict[str, object] | None:
    pending = state.get("pending_round")
    outcomes = pending.get("outcomes") if isinstance(pending, dict) else None
    value = outcomes.get(seed_key) if isinstance(outcomes, dict) else None
    return dict(value) if isinstance(value, dict) else None


def _persist_pending_seed_outcome(
    experiment: ExperimentRecord,
    state: dict[str, object],
    seed_key: str,
    outcome: dict[str, object],
    *,
    status: str | None = None,
) -> None:
    pending = state.get("pending_round")
    if not isinstance(pending, dict):
        return
    outcomes = dict(pending.get("outcomes")) if isinstance(pending.get("outcomes"), dict) else {}
    stored = {key: str(value) if isinstance(value, Path) else value for key, value in outcome.items()}
    if status is not None:
        stored["status"] = status
    outcomes[seed_key] = stored
    pending["outcomes"] = outcomes
    state["pending_round"] = pending
    _save(experiment, state)


def _proposal_payload(proposal: _Proposal) -> dict[str, object]:
    decision = proposal.decision
    return {
        "action": decision.action,
        "reason": decision.reason,
        "memo": proposal.memo,
        "parent_config": decision.parent_config,
        "changes": _changes_payload(decision),
        "seeds": list(decision.seeds),
        "candidate_config": decision.candidate_config,
        "llm_source": proposal.llm_source,
    }


def _pending_proposal(state: dict[str, object]) -> _Proposal | None:
    pending = state.get("pending_round")
    if not isinstance(pending, dict):
        return None
    return _proposal_from_payload(pending.get("proposal"))


def _proposal_from_payload(payload: object) -> _Proposal | None:
    """A persisted proposal (_proposal_payload) restored, or None when it is not one."""
    if not isinstance(payload, dict):
        return None
    action = payload.get("action")
    if action not in {"train", "finish"}:
        return None
    changes = tuple(
        ar_types.ResearchChange(str(item.get("path")), item.get("value"))
        for item in ar_types.as_list(payload.get("changes"))
        if isinstance(item, dict) and item.get("path")
    )
    reason = str(payload.get("reason") or "")
    decision = ar_types.ResearchDecision(
        action=action,  # type: ignore[arg-type]
        parent_config=ar_types.config_name(payload.get("parent_config")),  # stored names restored whole
        changes=changes,
        seeds=tuple(int(seed) for seed in ar_types.as_list(payload.get("seeds")) if isinstance(seed, int)),
        reason=reason,
        memo=str(payload.get("memo") or ""),
        candidate_config=ar_types.config_name(payload.get("candidate_config")),
    )
    return _Proposal(
        decision,
        str(payload.get("memo") or ""),
        ar_types.optional_str(payload.get("llm_source")),
    )


def _finish_outcomes(
    root: Path,
    experiment: ExperimentRecord,
    state: dict[str, object],
    decision: ar_types.ResearchDecision,
    proposal: _Proposal,
    *,
    finish_only: bool,
    round_number: int,
    retry_token: str | None = None,
) -> list[dict[str, object]]:
    """Resolve a finish. An accepted candidate's recommendation records the recipe it was accepted as (`recipe_key`,
    also on the finish's journal line); closeout selects that recipe's group and requires the name to still key to it
    (boundary.candidate_recipe_group `accepted_key`) and the state to agree with the round's finish line.

    The accepted finish (its round, recommendation, stop reason, proposal and the outcome with its `journal_id`) is
    persisted as `pending_finish` BEFORE its line is appended, and its terminal state is applied only in memory, saved
    with the round (_finalize_round). A restart finds the pending finish and completes exactly it (_pending_finish):
    the journal must then hold none or exactly one agreeing line for its id, never a second decision. Before repair-29
    the line was appended before state was saved, so after an interruption the alias was re-validated and a second
    finish of round 3 accepted the trio instead of the baseline."""
    candidate = decision.candidate_config
    accepted: str | None = None
    if candidate is not None:
        accepted = _assert_finish_candidate(experiment, candidate, root=root, state=state)
        recommendation: dict[str, object] = {"config": candidate, "unavailable": False, "recipe_key": accepted}
    else:
        recommendation = {"config": None, "unavailable": True}
    outcome: dict[str, object] = {
        "status": "completed",
        "config": candidate,
        "recipe_key": accepted,
        "changes": [],
        "learning": decision.reason,
        "llm": proposal.llm_source,
        "at": ar_types.utc_now_iso(),
        "journal_id": uuid.uuid4().hex,
    }
    finish: dict[str, object] = {
        "round_number": round_number,
        "recommendation": recommendation,
        "stop_reason": ar_types.STOP_REASON_BUDGET_EXHAUSTED if finish_only else ar_types.STOP_REASON_AGENT_FINISHED,
        "proposal": _proposal_payload(proposal),
        "outcome": outcome,
        "retry_token": retry_token,
    }
    state["pending_finish"] = finish
    _save(experiment, state)
    _apply_finish(state, finish)
    return [dict(outcome)]


def _apply_finish(state: dict[str, object], finish: dict[str, object]) -> None:
    """The terminal state of an accepted finish (in memory; _finalize_round saves it with the round)."""
    state["recommendation"] = dict(finish["recommendation"])  # type: ignore[call-overload]
    state["finish_resolved"] = True
    state["status"] = "stopped"
    state["stop_reason"] = finish["stop_reason"]
    state["last_checkpoint"] = "agent_finished"


def _pending_finish(
    state: dict[str, object],
    round_number: int,
    *,
    experiment: ExperimentRecord | None = None,
    root: Path | None = None,
) -> tuple[_Proposal, dict[str, object]] | None:
    """The accepted finish persisted before its append (_finish_outcomes), restored for this round: its proposal and
    outcome (with its journal_id). None without one (an absent or null key: no finish is pending, as in every state
    written before repair-29). Present but not this round's, or not exactly the records _finish_outcomes writes, is
    `agentic_research_pending_finish_invalid`:
    - the recommendation's shape: the proposal's candidate, available, with its accepted digest; or no candidate,
      unavailable;
    - the finish record has exactly its keys (round, recommendation, stop reason, proposal, outcome, retry token);
    - the outcome is exactly the one _finish_outcomes writes, rebuilt here: status `completed`, the proposal's
      candidate as its config, the recommendation's recipe, no changes, the proposal's learning and LLM source and
      its own persisted nonblank stamp and journal id, with no other field (no run, seed or score);
    - the decision mode: finish-only (`budget_exhausted`) exactly when no round is reserved, else `agent_finished`
      with the reservation's stored proposal being the finish's.
    Before repair-30 a pending finish whose recommendation and outcome were changed to the trio, its `unavailable`
    toggled or its stop reason changed recovered as written although the saved proposal still named the baseline;
    before repair-31 an outcome given a metric, a run or changes was persisted and published, and one whose status was
    changed to failed was consumed as a stop while its completed line was never written.
    The producer's formats and the candidate's independent evidence are reconciled too (repair-32): the journal id is
    a uuid4 hex (32 lowercase hexadecimal characters), the stamp a UTC ISO-8601 time in the producer's own spelling
    (ar_types.utc_now_iso, round-tripped), and an available candidate's recipe is recomputed from the journal and its
    config (_assert_finish_candidate, with `experiment`) and must equal the recorded one. Before repair-32 a blank id
    was replaced, `yesterday???` was published as the completion time and a recipe key changed on both records was
    consumed. A different well-formed id or time, changed before the append, has no independent witness and is
    unknowable."""
    finish = state.get("pending_finish")
    if finish is None:
        return None
    invalid = AgenticResearchValidationError("agentic_research_pending_finish_invalid")
    if not isinstance(finish, dict) or ar_types.json_identity(finish.get("round_number")) != ar_types.json_identity(
        round_number
    ):
        raise invalid
    outcome, recommendation = finish.get("outcome"), finish.get("recommendation")
    proposal = _proposal_from_payload(finish.get("proposal"))
    if (
        set(finish) != _PENDING_FINISH_KEYS
        or not isinstance(outcome, dict)
        or not isinstance(recommendation, dict)
        or proposal is None
        or proposal.decision.action != "finish"
        or not _UUID_HEX.fullmatch(str(outcome.get("journal_id")))
        or not isinstance(outcome.get("journal_id"), str)
        or not _utc_stamp(outcome.get("at"))
        or finish.get("stop_reason") not in _TERMINAL_FINISH_REASONS
        or not isinstance(finish.get("retry_token"), (str, type(None)))
        or any(
            ar_types.json_identity(recommendation.get(key)) != ar_types.json_identity(outcome.get(key))
            for key in ("config", "recipe_key")
        )
    ):
        raise invalid
    stored = finish.get("proposal")
    saved: dict[str, object] = stored if isinstance(stored, dict) else {}  # the payload, compared raw
    candidate = saved.get("candidate_config")
    if candidate is not None:
        shaped = set(recommendation) == {"config", "unavailable", "recipe_key"} and aggregate.is_recipe_key(
            recommendation.get("recipe_key")
        )
        expected_shape = {"config": candidate, "unavailable": False, "recipe_key": recommendation.get("recipe_key")}
    else:
        shaped = set(recommendation) == {"config", "unavailable"}
        expected_shape = {"config": None, "unavailable": True}
    pending_round = state.get("pending_round")
    finish_only = pending_round is None
    # The whole outcome _finish_outcomes writes, rebuilt from the proposal, the recommendation and its own persisted
    # stamp and id: a completed finish with no training fields (run, seed, scores) and no changes.
    expected_outcome = {
        "status": "completed",
        "config": candidate,
        "recipe_key": recommendation.get("recipe_key") if candidate is not None else None,
        "changes": [],
        "learning": saved.get("reason"),
        "llm": saved.get("llm_source"),
        "at": outcome["at"],
        "journal_id": outcome["journal_id"],
    }
    if (
        not shaped
        or ar_types.json_identity(recommendation) != ar_types.json_identity(expected_shape)
        or ar_types.json_identity(outcome) != ar_types.json_identity(expected_outcome)
        or finish.get("stop_reason")
        != (ar_types.STOP_REASON_BUDGET_EXHAUSTED if finish_only else ar_types.STOP_REASON_AGENT_FINISHED)
        or (
            not finish_only
            and (
                not isinstance(pending_round, dict)
                or ar_types.json_identity(pending_round.get("proposal"))
                != ar_types.json_identity(finish.get("proposal"))
            )
        )
    ):
        raise invalid
    if candidate is not None and experiment is not None:
        try:
            accepted = _assert_finish_candidate(experiment, str(candidate), root=root, state=state)
        except AgenticResearchValidationError as exc:
            raise invalid from exc
        if accepted != recommendation.get("recipe_key"):
            raise invalid
    return proposal, dict(outcome)


_UUID_HEX = recovery.UUID_HEX  # the producer formats, shared with restored seed outcomes (recovery.outcome_shape)
_utc_stamp = recovery.utc_stamp


def _assert_finish_candidate(
    experiment: ExperimentRecord,
    candidate: str,
    *,
    root: Path | None = None,
    state: dict[str, object] | None = None,
) -> str:
    """The finish candidate must name an eligible completed recipe group by its own exact file
    (boundary.candidate_recipe_group, the rule closeout resolves the recommendation by): unknown when its name reaches
    no valid config, ineligible when no eligible group holds its recipe. Groups key each completed row by the recipe
    it trained (aggregate.entry_recipe_key; `root`, the store, locates a pre-repair-28 row's run evidence), so an
    edited completed config names its new, untrained recipe. Rows beyond the state's progress (`state`,
    aggregate.progress_bound) are not eligible (repair-33). Returns the accepted recipe key."""
    configs = aggregate.load_config_cache(memory.configs_dir(experiment))
    groups = aggregate.aggregate_recipes(
        memory.journal_all(experiment),
        configs=configs,
        seed_path=boundary.seed_change_path(experiment),
        runs_dir=root / "runs" if root is not None else None,
        baseline=boundary.program_baseline_dispatch(experiment),
        objective=context.primary_metric(experiment),
        last_round=aggregate.progress_bound(state) if state is not None else None,
    )
    group = boundary.candidate_recipe_group(experiment, candidate, groups)
    if group is None:
        raise AgenticResearchValidationError(f"agentic_research_finish_candidate_ineligible:{candidate}")
    return group.recipe_key


# --------------------------------------------------------------------------- #
# Round driver
# --------------------------------------------------------------------------- #


def _admission(experiment: ExperimentRecord) -> str:
    """The type-sensitive identity of the admitted keys present in the experiment's metadata
    (boundary.admission_identity over boundary.ADMITTED_KEYS): compared, whole, with every round's reload and the
    startup reread; an immutable string, never an alias of a record a later read or write could change. Before
    repair-28 a deep dict snapshot compared with `!=`, so a frozen embargo rewritten from 16 to 16.0 passed and
    training resolved its default 8."""
    return boundary.admission_identity(experiment.metadata)


def _first_round(experiment: ExperimentRecord, round_number: int) -> bool:
    """Whether `round_number` is the experiment's first, baseline round: the journal holds no entry of another round
    (a recovering baseline's own entries are its round's)."""
    return all(
        ar_types.as_int(entry.get("round"), default=-1) == round_number for entry in memory.journal_all(experiment)
    )


def _reconcile_reservation(root: Path, experiment: ExperimentRecord, state: dict[str, object]) -> None:
    """Every persisted dispatch fact of the reservation is reconciled with its stored decision before anything
    executes, retries or clears it (state untouched on refusal, so the evidence survives for inspection):
    - the raw stored decision, the top-level run reservation and every dispatched slot agree with one execution of
      that decision (recovery.reservation_conflict: its action and seed types, a claimed run reservation, the
      dispatched slots exactly a prefix of its seed order), else `agentic_research_pending_round_invalid`;
    - every restorable outcome has its producer's shape (recovery.outcome_shape: `pending_outcome_invalid`);
    - a completed outcome is consumed only when its run's identity, its slot's seed, its score and its diagnostics
      still agree with it (recovery.verify_completed_outcome: `pending_run_identity_changed`,
      `pending_run_config_invalid`, `pending_run_score_changed`, ...).
    Before repair-32 the restore iterated only the current proposal's seeds, so a completed seed 1 dropped from an
    edited proposal was never journaled and its reservation cleared; before repair-33 a decision edited to a finish,
    a dropped slot beside its surviving run reservation, a string or duplicate seed and a reorder each escaped."""
    pending = state.get("pending_round")
    if not isinstance(pending, dict):
        return
    if recovery.reservation_conflict(pending, state) is not None:
        raise AgenticResearchValidationError("agentic_research_pending_round_invalid")
    outcomes = pending.get("outcomes")
    for seed_key, stored in (outcomes if isinstance(outcomes, dict) else {}).items():
        if not isinstance(stored, dict):
            continue
        if stored.get("status") == "completed" or stored.get("terminal_recovery") or "journal_id" in stored:
            recovery.outcome_shape(stored, label=str(stored.get("run_id") or seed_key))
        if stored.get("status") == "completed":
            recovery.verify_completed_outcome(
                root,
                stored,
                seed_key=str(seed_key),
                seed_path=boundary.seed_change_path(experiment),
                objective=context.primary_metric(experiment),
                experiment_id=experiment.experiment_id,
                surviving=recovery.surviving_run_id(state, str(seed_key)),
                champion=state.get("champion"),
                diagnostics=lambda run_id, metrics: context.event_diagnostics(
                    root=root, experiment=experiment, run_id=run_id, metrics=metrics
                ),
            )


def _run_one_round(
    *, root: Path, experiment_id: str, state: dict[str, object], established: dict[str, object]
) -> ar_types.ResearchRoundResult:
    """Decide, execute, finalize - with one retry when the boundary refused every seed.

    `established` is the admission startup verified (_admission: a deep snapshot of the program context, the frozen
    evaluation, holdout, seed path and evaluation target); the experiment reloaded here must still carry exactly it,
    else `agentic_research_program_identity_changed` before any round is reserved, a seed chosen or a fit
    dispatched, and the round then uses that checked record. Before repair-26 a marker and receipt removed after
    startup made this round a legacy round that trained an edited seed; before repair-27 only five context keys were
    compared, so a frozen embargo edited from 16 to 1 dispatched 1. The program document is verified against its
    receipt here and that text is what the round's prompt renders (boundary.verified_program_text).

    The first round is the baseline round, decided from the journal (no entry of another round), never from the
    mutable reservation label alone: a reservation whose label is not exactly this round's (`baseline` for the first
    round, `train` after it: a relabelled first reservation, a later one labelled `baseline`, a missing or arbitrary
    action) or whose round is not this round is `agentic_research_pending_round_invalid` before the ordinary-parent
    branch (before repair-27 a relabelled first reservation trained its edited copy; before repair-28 a later
    reservation without its action became finish-only and an arbitrary action dispatched). Finish-only is entered
    only without a reservation: an absent or null `pending_round` (the default). A present container outside the
    reservation schema (_reservation_schema: a list, a scalar, non-mapping outcomes) is `pending_round_invalid` before
    any branch (before repair-29 a reservation replaced by `[]` spent the last training slot as finish-only). The
    existing journal must be wholly well framed (memory.journal_strict: `journal_malformed:<lineno>`, the earliest
    malformed line, a torn one included, as recovery reports it) and the reservation reconciled with its
    decision (_reconcile_reservation) before anything is reserved, restored, executed or appended; each refusal leaves
    the state as found.

    A rejection, a duplicate, or an unparseable response burns a round on an error the model can fix
    in seconds, so the token goes back as `last_error`, the context is rebuilt, and the model is
    asked once more. It is never repaired here, a second failure is recorded and counted exactly as a
    single failure was, and a partial seed failure is not a refused round and never retries. Anything
    escaping decide or execute becomes one failed outcome through the same finalize.
    """
    experiment = get_experiment(store_root=root, experiment_id=experiment_id)
    if _admission(experiment) != established:
        raise AgenticResearchValidationError("agentic_research_program_identity_changed")
    program_text = boundary.verified_program_text(experiment)
    round_number = ar_types.as_int(state.get("next_round_number"), default=1)
    round_label = memory.round_label(round_number)
    pending = state.get("pending_round")
    if pending is not None and not _reservation_schema(pending):
        raise AgenticResearchValidationError("agentic_research_pending_round_invalid")
    pending_action = pending.get("action") if isinstance(pending, dict) else None
    baseline = _first_round(experiment, round_number)
    if isinstance(pending, dict) and (
        ar_types.as_int(pending.get("round_number"), default=0) != round_number
        or pending_action != ("baseline" if baseline else "train")
    ):
        raise AgenticResearchValidationError("agentic_research_pending_round_invalid")
    memory.journal_strict(experiment)  # the framed journal, whole, before this attempt advances (repair-32)
    _reconcile_reservation(root, experiment, state)
    memory.rounds_dir(experiment).mkdir(parents=True, exist_ok=True)
    restored_finish = _pending_finish(state, round_number, experiment=experiment, root=root)
    if restored_finish is not None:  # an accepted finish persisted before its append: complete exactly it
        finish_proposal, finish_outcome = restored_finish
        finish = state["pending_finish"]
        assert isinstance(finish, dict)
        _apply_finish(state, finish)
        return _finalize_round(
            experiment,
            state,
            round_number,
            round_label,
            "finish",
            finish_proposal.decision,
            [finish_outcome],
            finish_proposal.memo,
            ar_types.optional_str(finish.get("retry_token")),
        )
    report = _safe_report(root=root, experiment_id=experiment_id)
    # Finish-only exists only without a reservation: a reserved training slot is always resumed as reserved.
    finish_only = pending is None and _budget_fields(experiment, state)[2] == 0
    # Fixed before the try so a terminal failure is journaled under the round's real action.
    action: ar_types.ResearchAction = "baseline" if baseline else "run"
    proposal: _Proposal | None = None
    memo: str | None = None
    retry_token: str | None = None
    decision: ar_types.ResearchDecision
    try:
        if not finish_only:
            _reserve_round(
                experiment,
                state,
                round_number,
                round_label,
                action="baseline" if baseline else "train",
            )
        pending_proposal = _pending_proposal(state)
        for attempt in (1, 2):
            try:
                if pending_proposal is not None:
                    proposal = pending_proposal
                else:
                    proposal = _decide(
                        root, experiment, state, report, round_label, baseline, program_text=program_text
                    )
            except AgenticResearchValidationError as exc:
                # A response the parser refuses is the same kind of error as a refused proposal, so
                # it spends the round's one retry instead of the whole round.
                if baseline or attempt == 2:
                    raise
                retry_token = f"llm_response_invalid:{exc}"
                state["last_error"] = retry_token
                continue
            decision, memo = proposal.decision, proposal.memo
            if not finish_only:
                _store_pending_proposal(experiment, state, proposal)
            if decision.action == "finish":
                if finish_only or not baseline:
                    try:
                        action = "finish"
                        outcomes = _finish_outcomes(
                            root,
                            experiment,
                            state,
                            decision,
                            proposal,
                            finish_only=finish_only,
                            round_number=round_number,
                            retry_token=retry_token,
                        )
                        break
                    except AgenticResearchValidationError as exc:
                        if attempt == 2:
                            raise
                        retry_token = f"finish_response_invalid:{exc}"
                        state["last_error"] = retry_token
                        pending_proposal = None
                        continue
            action = "baseline" if baseline else "train"
            if finish_only and decision.action != "finish":
                if attempt == 2:
                    raise AgenticResearchValidationError("agentic_research_finish_only_required")
                retry_token = "agentic_research_finish_only_required"
                state["last_error"] = retry_token
                continue
            outcomes = _execute_round(root, experiment, state, round_number, round_label, action, proposal)
            if baseline or attempt == 2 or not all(outcome.get("rejected") for outcome in outcomes):
                break
            retry_token = ar_types.optional_str(outcomes[0].get("error"))
            state["last_error"] = retry_token
            pending_proposal = None
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        parent = proposal.decision.parent_config if proposal is not None else None
        changes = _changes_payload(proposal.decision) if proposal is not None else []
        failed_action = proposal.decision.action if proposal is not None else "run"
        if failed_action not in {"train", "finish"}:
            failed_action = "train"
        if finish_only:
            action = "finish"
            failed_action = "finish"
            state["recommendation"] = {"config": None, "unavailable": True, "reason": message}
            state["finish_resolved"] = True
            state["status"] = "stopped"
            state["stop_reason"] = ar_types.STOP_REASON_BUDGET_EXHAUSTED
        decision = ar_types.ResearchDecision(failed_action, message, parent, ())  # type: ignore[arg-type]
        memo = None
        outcomes = [
            {
                "status": "skipped" if isinstance(exc, AgenticResearchDuplicateCandidate) else "failed",
                "run_id": ar_types.optional_str(state.get("_pending_run_id")),
                "changes": changes,
                "learning": f"Round skipped: {message}",
                "error": message,
                "llm": ar_types.optional_str(state.get("_pending_llm")),
            }
        ]
    return _finalize_round(
        experiment,
        state,
        round_number,
        round_label,
        action,
        decision,
        outcomes,
        memo,
        retry_token,
    )


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #


def get_research_status(*, store_root: str | Path = ".numereng", experiment_id: str) -> ar_types.ResearchStatusResult:
    root = resolve_store_root(store_root)
    experiment = get_experiment(store_root=root, experiment_id=experiment_id)
    state = memory.load_state(memory.state_path(experiment)) or memory.initial_state(experiment)
    return ar_types.ResearchStatusResult(
        experiment_id=experiment.experiment_id,
        status=ar_types.status_value(state.get("status")),
        next_round_number=ar_types.as_int(state.get("next_round_number"), default=1),
        total_rounds_completed=ar_types.as_int(state.get("total_rounds_completed"), default=0),
        last_checkpoint=str(state.get("last_checkpoint") or "initialized"),
        last_round_label=ar_types.optional_str(state.get("last_round_label")),
        last_run_id=ar_types.optional_str(state.get("last_run_id")),
        stop_reason=ar_types.optional_str(state.get("stop_reason")),
        champion=_champion(state),
        agentic_research_dir=memory.agentic_dir(experiment),
        budget_rounds=_budget_fields(experiment, state)[0],
        consumed_rounds=_budget_fields(experiment, state)[1],
        remaining_rounds=_budget_fields(experiment, state)[2],
        recommendation=_recommendation(state),
    )


def run_research(
    *,
    store_root: str | Path = ".numereng",
    experiment_id: str,
    max_rounds: int | None = None,
    config: str | Path | None = None,
    budget_rounds: int | None = None,
) -> ar_types.ResearchRunResult:
    """Run research while owning the experiment's exclusive mutation lock."""
    if max_rounds is not None and max_rounds < 1:
        raise AgenticResearchValidationError("agentic_research_max_rounds_invalid")
    root = resolve_store_root(store_root)
    experiment = get_experiment(store_root=root, experiment_id=experiment_id)
    if experiment.status == "archived":
        raise AgenticResearchValidationError("agentic_research_experiment_archived")
    with memory.exclusive_research(experiment):
        return _run_research_locked(
            store_root=root,
            experiment_id=experiment_id,
            max_rounds=max_rounds,
            config=config,
            budget_rounds=budget_rounds,
        )


def _run_research_locked(
    *,
    store_root: str | Path = ".numereng",
    experiment_id: str,
    max_rounds: int | None = None,
    config: str | Path | None = None,
    budget_rounds: int | None = None,
) -> ar_types.ResearchRunResult:
    if max_rounds is not None and max_rounds < 1:
        raise AgenticResearchValidationError("agentic_research_max_rounds_invalid")
    root = resolve_store_root(store_root)
    experiment = get_experiment(store_root=root, experiment_id=experiment_id)
    if experiment.status == "archived":
        raise AgenticResearchValidationError("agentic_research_experiment_archived")
    holdout_spec = _holdout_spec(experiment.metadata)
    if holdout_spec is not None and holdout_spec.sealed:
        if not boundary.is_program_workflow(experiment):
            raise AgenticResearchValidationError("agentic_research_legacy_evidence_requires_new_experiment")
        raise AgenticResearchValidationError("agentic_research_holdout_sealed")
    previous_state = memory.load_state(memory.state_path(experiment))
    if previous_state and previous_state.get("stop_reason") == ar_types.STOP_REASON_AGENT_FINISHED:
        raise AgenticResearchValidationError("agentic_research_already_finished")
    prior_budget = ar_types.as_int(experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY), default=0)
    experiment = _prepare_program_startup(root=root, experiment=experiment, config=config, budget_rounds=budget_rounds)
    program = boundary.is_program_workflow(experiment)
    boundary.assert_scoring_paths_frozen(experiment)
    boundary.program_allowed_paths(experiment)  # fail a misconfigured allowlist at round 0, not mid-round
    _prevalidate_seed_configs(experiment)
    if not program:
        raise AgenticResearchValidationError("agentic_research_legacy_continuation_requires_program_config_identity")
    # The admission startup verified (_prepare_program_startup), snapshotted; every round must still carry it.
    established = _admission(experiment)
    boundary.verified_program_text(experiment)
    memory.agentic_dir(experiment).mkdir(parents=True, exist_ok=True)
    llm.assert_proposal_only_transport()
    state = memory.load_state(memory.state_path(experiment)) or memory.initial_state(experiment)
    rounds: list[ar_types.ResearchRoundResult] = []
    if state.get("pending_finish") is not None:
        # An accepted finish persisted before its append is completed first, as accepted (_pending_finish), so the
        # stop and budget logic below see its terminal round and a budget extension continues after it.
        rounds.append(
            _run_one_round(root=root, experiment_id=experiment.experiment_id, state=state, established=established)
        )
        experiment = get_experiment(store_root=root, experiment_id=experiment_id)
        state = memory.load_state(memory.state_path(experiment)) or memory.initial_state(experiment)
    stop_reason = ar_types.optional_str(state.get("stop_reason"))
    if stop_reason == ar_types.STOP_REASON_AGENT_FINISHED:
        if rounds:
            return _run_result(experiment=experiment, state=state, rounds=rounds, interrupted=False)
        raise AgenticResearchValidationError("agentic_research_already_finished")
    if stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED:
        remaining = _budget_fields(experiment, state)[2]
        if remaining == 0 and bool(state.get("finish_resolved")):
            return _run_result(experiment=experiment, state=state, rounds=rounds, interrupted=False)
        if remaining == 0:
            state.update({"status": "running", "last_checkpoint": "finish_only_pending"})
            _save(experiment, state)
        elif budget_rounds is not None and budget_rounds > prior_budget:
            state.update(
                {
                    "status": "running",
                    "stop_reason": None,
                    "finish_resolved": False,
                    "recommendation": None,
                    "last_checkpoint": "budget_extended",
                }
            )
            _save(experiment, state)
        else:
            raise AgenticResearchValidationError("agentic_research_budget_extension_requires_larger_budget")
    if stop_reason not in _TERMINAL_FINISH_REASONS:
        state.update({"status": "running", "stop_reason": None})
        _save(experiment, state)

    invocation_limit = _invocation_limit(experiment, state, max_rounds=max_rounds)
    try:
        for _ in range(invocation_limit):
            if _is_terminal_stop(state):
                break
            rounds.append(
                _run_one_round(root=root, experiment_id=experiment.experiment_id, state=state, established=established)
            )
            experiment = get_experiment(store_root=root, experiment_id=experiment_id)
            state = memory.load_state(memory.state_path(experiment)) or memory.initial_state(experiment)
    except KeyboardInterrupt:
        state.update(
            {
                "status": "interrupted",
                "stop_reason": ar_types.STOP_REASON_INTERRUPTED,
                "last_checkpoint": "interrupted",
            }
        )
        state["updated_at"] = ar_types.utc_now_iso()
        _save(experiment, state)
        return _run_result(experiment=experiment, state=state, rounds=rounds, interrupted=True)
    except Exception:
        state.update(
            {
                "status": "failed",
                "stop_reason": ar_types.STOP_REASON_FAILED,
                "last_checkpoint": "failed",
                "updated_at": ar_types.utc_now_iso(),
            }
        )
        _save(experiment, state)
        raise

    if state.get("status") == "running":
        remaining = _budget_fields(experiment, state)[2]
        stop = ar_types.STOP_REASON_BUDGET_EXHAUSTED if remaining == 0 else "max_rounds_reached"
        state.update({"status": "stopped", "stop_reason": stop, "last_checkpoint": "stopped"})
        state["updated_at"] = ar_types.utc_now_iso()
        _save(experiment, state)
    return _run_result(experiment=experiment, state=state, rounds=rounds, interrupted=False)


def _holdout_spec(metadata: dict[str, object]) -> holdout.HoldoutSpec | None:
    """The experiment's holdout spec (holdout.metadata_spec), None only when the key is absent. A present value
    outside the spec schema (a scalar such as false, an explicit null, a malformed mapping) is
    `agentic_research_holdout_invalid` before any launch, resume or dispatch decision (before repair-29 a false
    holdout launched as absent; before repair-30 a null one did)."""
    try:
        return holdout.metadata_spec(metadata)
    except holdout.HoldoutError as exc:
        raise AgenticResearchValidationError("agentic_research_holdout_invalid") from exc


def _invocation_limit(
    experiment: ExperimentRecord,
    state: dict[str, object],
    *,
    max_rounds: int | None,
) -> int:
    remaining = _budget_fields(experiment, state)[2]
    if remaining is None:
        raise AgenticResearchValidationError("agentic_research_budget_rounds_missing")
    work = remaining + int(isinstance(state.get("pending_round"), dict)) + (0 if state.get("finish_resolved") else 1)
    if max_rounds is None:
        return max(1, work)
    return max(1, min(max_rounds, work))


def _prepare_program_startup(
    *,
    root: Path,
    experiment: ExperimentRecord,
    config: str | Path | None,
    budget_rounds: int | None,
) -> ExperimentRecord:
    program_file = memory.program_path(experiment)
    existing_workflow = boundary.is_program_workflow(experiment)
    launching = config is not None or budget_rounds is not None or (program_file.is_file() and not existing_workflow)
    if not launching and not existing_workflow:
        raise AgenticResearchValidationError("agentic_research_legacy_continuation_requires_program_config_identity")
    if existing_workflow:
        _compare_resume_identity(experiment, config=config, data_root=store_datasets_root(root))
        # The admission is the record the comparison verified (this object, snapshotted), never a fresh read: a seed
        # and its receipt replaced after the comparison would otherwise be admitted (before repair-27, nine epochs).
        admitted = _admission(experiment)
        if budget_rounds is not None:
            current = ar_types.as_int(experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY), default=0)
            if budget_rounds > current:
                experiment = merge_experiment_metadata(
                    store_root=root,
                    experiment_id=experiment.experiment_id,
                    updates={ar_types.BUDGET_ROUNDS_METADATA_KEY: budget_rounds},
                )
        resumed = get_experiment(store_root=root, experiment_id=experiment.experiment_id)
        if _admission(resumed) != admitted:
            raise AgenticResearchValidationError("agentic_research_program_identity_changed")
        return resumed
    if not program_file.is_file():
        raise AgenticResearchValidationError(f"agentic_research_program_missing:{experiment.experiment_id}")
    program_text = memory.read_program_text(experiment)
    if config is None:
        raise AgenticResearchValidationError("agentic_research_config_required")
    if budget_rounds is None or budget_rounds < 1:
        raise AgenticResearchValidationError("agentic_research_budget_rounds_invalid")
    prior_holdout = _holdout_spec(experiment.metadata)
    # The launch generates the evaluation; the input manifest must not carry the key at all (key presence, never a
    # value test). A present mapping is legacy evidence; any other present value, an explicit null included, is
    # outside the policy schema (holdout.policy_from_metadata refuses it too) and refuses before anything replaces it.
    # Before repair-31 a present null read as absent and was overwritten by the generated evaluation, and the baseline
    # dispatched, while resume refused the same null.
    prior_evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    if ar_types.EVALUATION_METADATA_KEY in experiment.metadata and not isinstance(prior_evaluation, dict):
        raise AgenticResearchValidationError("agentic_research_evaluation_invalid")
    if (
        experiment.runs
        or memory.state_path(experiment).is_file()
        or memory.journal_all(experiment)
        or prior_evaluation is not None
        or prior_holdout is not None
        and (prior_holdout.is_frozen or prior_holdout.sealed)
    ):
        raise AgenticResearchValidationError("agentic_research_legacy_evidence_requires_new_experiment")
    source = Path(config)
    copied = boundary.copy_baseline_config(experiment=experiment, source=source)
    payload = load_training_config_json(copied)
    catalog = _resolve_catalog(experiment, payload, data_root=store_datasets_root(root))
    seed_path = catalog["seed_path"]
    evaluation = catalog["evaluation"]
    if not isinstance(evaluation, dict):
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_missing")
    holdout_metadata = experiment.metadata.get(holdout.METADATA_KEY)
    holdout_spec = _holdout_spec(experiment.metadata)
    if holdout_spec is not None:
        population_eras = tuple(str(era) for era in ar_types.as_list(evaluation.get("population_eras")))
        frozen = holdout.build_spec(
            era_order=population_eras,
            holdout_n_eras=holdout_spec.holdout_n_eras,
            era_gap=holdout_spec.era_gap,
        )
        boundary.refresh_evaluation_partition(evaluation, frozen)
        holdout_metadata = frozen.to_metadata()
    else:
        boundary.refresh_evaluation_partition(evaluation)
    updates: dict[str, object] = {
        ar_types.WORKFLOW_VERSION_METADATA_KEY: ar_types.PROGRAM_WORKFLOW_VERSION,
        ar_types.BASELINE_CONFIG_METADATA_KEY: copied.name,
        ar_types.BASELINE_SOURCE_METADATA_KEY: source.name,
        ar_types.BASELINE_SHA_METADATA_KEY: boundary.config_sha256(payload),
        ar_types.PROGRAM_SHA_METADATA_KEY: hashlib.sha256(program_text.encode("utf-8")).hexdigest(),
        ar_types.BUDGET_ROUNDS_METADATA_KEY: budget_rounds,
        ar_types.SEED_PATH_METADATA_KEY: seed_path,
        ar_types.EVALUATION_METADATA_KEY: evaluation,
    }
    if holdout_metadata is not None:
        updates[holdout.METADATA_KEY] = holdout_metadata
    # The admission this launch intends: the verified input's admitted keys (including their absence) with the
    # authored updates over them. The merge rereads the manifest and keeps keys absent from `updates`, so the record
    # it returns must carry exactly this before anything is dispatched; budget and bookkeeping stay outside it.
    # Before repair-28 a holdout or evaluation target written just before the merge's read was admitted beside an
    # evaluation computed without it, and the baseline dispatched.
    intended = ar_types.json_identity(
        {**boundary.admitted_values(experiment.metadata), **boundary.admitted_values(updates)}
    )
    merged = merge_experiment_metadata(store_root=root, experiment_id=experiment.experiment_id, updates=updates)
    if _admission(merged) != intended:
        raise AgenticResearchValidationError("agentic_research_program_identity_changed")
    return merged


def _resolve_catalog(
    experiment: ExperimentRecord, payload: dict[str, object], *, data_root: Path | None = None
) -> dict[str, object]:
    """Use an explicitly authored target while preserving historical default evaluations. `data_root` is the owning
    store's datasets root (store_datasets_root), so the catalog's datasets, benchmark and baseline identity, and the
    baseline source it serializes for replay, are that store's rather than the process CWD's (the None default)."""
    target = experiment.metadata.get(ar_types.EVALUATION_TARGET_METADATA_KEY)
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise AgenticResearchValidationError("agentic_research_evaluation_target_invalid")
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    frozen_metric = evaluation.get("primary_metric") if isinstance(evaluation, dict) else None
    return boundary.resolve_research_catalog(
        payload,
        data_root=data_root,
        evaluation_target=target,
        frozen_primary_metric=frozen_metric if isinstance(frozen_metric, str) else None,
    )


def _compare_resume_identity(
    experiment: ExperimentRecord, *, config: str | Path | None, data_root: Path | None = None
) -> None:
    """Refuse a resume whose program, config or frozen evaluation inputs changed, re-deriving the catalog from the
    owning store's datasets root (the process CWD's default store when None). Every identity key is compared
    type-sensitively (ar_types.json_identity), the required embargo against both the catalog and the frozen split.

    The admitted seed path (`agentic_research_seed_path`, written by startup from the same catalog) must be exactly
    the producer's path for the verified baseline (boundary.assert_admitted_seed_path, the regenerated catalog's path
    and standalone closeout's rule), else `agentic_research_seed_path_changed`, before admission snapshots it: seed
    injection writes through it and recipe keys strip it, so every later historical normalization uses this verified
    path. An absent key passes only when that path is the default; a present key must be its exact string.
    Before repair-29 only the evaluation was compared, so a seed path edited to `model.params.epochs` made seeds 5, 6
    and 7 dispatch five, six and seven epochs at seed 42, published as three seeds of one recipe."""
    boundary.verified_program_text(experiment)
    # The receipted name's own lookup and the bytes it reached, validated against the recorded SHA (required here).
    verified = boundary.verified_baseline(experiment, required=True)
    assert verified is not None
    pinned_payload = verified[1]
    actual_sha = boundary.config_sha256(pinned_payload)
    if config is not None:
        supplied = load_training_config_json(Path(config))
        if boundary.config_sha256(supplied) != actual_sha:
            raise AgenticResearchValidationError("agentic_research_baseline_mismatch")
    current_evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    data = pinned_payload.get("data")
    if (
        not isinstance(current_evaluation, dict)
        or not isinstance(current_evaluation.get("benchmark"), dict)
        or not isinstance(data, dict)
    ):
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_missing")
    # The stored teacher record is validated exactly as saved scoring validates it (run_service._frozen_teacher_source)
    # BEFORE it is compared with the regenerated evaluation, whose ordinary equality cannot judge it: JSON 1 and 1.0
    # equal true, and `.get()` reads a present null as an absent key. A marker that is present must be exactly true
    # beside a teacher, a source and an absolute recorded directory; a teacherless record holds no source and no
    # marker. A genuine unmarked (pre-marker) record stays valid and keeps its unmarked comparison below.
    try:
        _frozen_teacher_source(current_evaluation)
    except TrainingError as exc:
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_mismatch") from exc
    # Compare frozen bytes before catalog parsing can fail on a replaced/corrupted benchmark.
    try:
        actual_benchmark = boundary._benchmark_identity(data=data, data_root=data_root or boundary.DEFAULT_DATASETS_DIR)
    except (AgenticResearchValidationError, OSError, TrainingError) as exc:
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_mismatch") from exc
    if actual_benchmark != current_evaluation["benchmark"]:
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_mismatch")
    catalog = _resolve_catalog(experiment, pinned_payload, data_root=data_root)
    boundary.assert_admitted_seed_path(experiment, pinned_payload)  # the catalog's path, standalone closeout's rule
    resolved_evaluation = catalog.get("evaluation")
    if not isinstance(current_evaluation, dict) or not isinstance(resolved_evaluation, dict):
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_missing")
    spec = _holdout_spec(experiment.metadata)
    if spec is not None:
        holdout.verify_fingerprint(
            spec, era_order=tuple(str(era) for era in ar_types.as_list(resolved_evaluation.get("population_eras")))
        )
    # Resuming must retain the objective selected when the experiment was created, and the fingerprint formula it was
    # frozen with: a freeze that predates the inventory binding keeps its own fingerprint, while one that binds it
    # (or had the flag removed without refreezing) is compared under the formula its record names.
    resolved_evaluation["primary_metric"] = current_evaluation.get("primary_metric")
    resolved_evaluation.pop(boundary.INVENTORY_BINDING_KEY, None)
    if boundary.INVENTORY_BINDING_KEY in current_evaluation:
        resolved_evaluation[boundary.INVENTORY_BINDING_KEY] = current_evaluation[boundary.INVENTORY_BINDING_KEY]
    boundary.refresh_evaluation_partition(resolved_evaluation, spec)
    identity_keys = {
        "population_fingerprint",
        "dataset_fingerprints",
        "scoring_contract",
        "scoring_source_fingerprints",
        "population_policy",
        "model_baseline",
        "model_baseline_source",
        "excluded_model_validation_eras",
        "benchmark",
        "data_version",
        "dataset_variant",
        "dataset_scope",
        "split_policy",
        "scoring_targets",
        "payout_target",
        "primary_metric",
        "admitted_targets",
        "target_horizons",
        "feature_sets",
        "feature_catalog_sha256",
    }
    # Older records predate partition fingerprints and the Unity role inventory; preserve them without rewriting
    # history.
    if "scoring_source_inventory" in current_evaluation:
        identity_keys.add("scoring_source_inventory")
    # A recorded teacher-directory marker (validated above: present means exactly true) is compared as saved scoring
    # reads it; a freeze written before the marker existed keeps its unmarked record.
    if boundary.MODEL_BASELINE_DIR_SELECTED_KEY in current_evaluation:
        identity_keys.add(boundary.MODEL_BASELINE_DIR_SELECTED_KEY)
    if "holdout_fingerprint" in current_evaluation:
        identity_keys.update({"search_eras", "evaluation_eras", "last_n_eras", "holdout_fingerprint", "fingerprint"})
    # The embargo training installs (boundary._apply_program_evaluation) is the regenerated catalog's and the frozen
    # split's, as an integer: every program record carries it. Compared type-sensitively like every identity key
    # (ar_types.json_identity: 16 and 16.0 differ). Before repair-28 it was not compared, so an on-disk 16 -> 1
    # resumed with the split still at 16 and training resolved 8.
    identity_keys.add("required_embargo_eras")
    split = current_evaluation.get("split_policy")
    embargo = current_evaluation.get("required_embargo_eras")
    if (
        not isinstance(embargo, int)
        or isinstance(embargo, bool)
        or not isinstance(split, dict)
        or ar_types.json_identity(split.get("embargo_eras")) != ar_types.json_identity(embargo)
        or any(
            ar_types.json_identity(current_evaluation.get(key)) != ar_types.json_identity(resolved_evaluation.get(key))
            for key in identity_keys
        )
    ):
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_mismatch")
