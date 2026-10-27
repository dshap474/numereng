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
import json
import time
from dataclasses import dataclass
from pathlib import Path

from numereng.agentic_research.engine import aggregate, boundary, context, llm, memory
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
    pinned = boundary.pinned_baseline_path(experiment) if boundary.is_program_workflow(experiment) else None
    configs = (
        [pinned]
        if pinned is not None
        else boundary.seed_config_paths(config_dir) or sorted(config_dir.glob("*.json"))[:1]
    )
    for path in configs:
        try:
            load_training_config_json(path)
        except Exception as exc:
            raise AgenticResearchValidationError(f"agentic_research_seed_config_invalid:{path.name}:{exc}") from exc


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
) -> _Proposal:
    """One proposal: the synthetic baseline decision, or one rendered, called, parsed LLM round.

    The baseline round asks nobody - it copies the authored seed and returns a decision whose parent
    is that copy - so it records like any LLM round, whose transport and parse failures dump the
    prompt (and any raw response) beside the round artifacts.
    """
    if baseline:
        name = boundary.baseline_config(experiment, round_label).name
        learning = f"Baseline round (copy of seed `{name}`) before asking the LLM for mutations."
        decision = ar_types.ResearchDecision("train", learning, name, ())
        return _Proposal(decision, f"# {round_label} Research State\n\n{learning}\n")
    artifact_dir = memory.rounds_dir(experiment)
    built = context.build_context(root=root, experiment=experiment, report=report, state=state)
    prompt = llm.render_program_prompt(built, program_text=memory.read_program_text(experiment))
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
            config_name = ar_types.optional_str(restored.get("config"))
            if config_name is not None:
                restored["config_path"] = memory.configs_dir(experiment) / config_name
            outcomes.append(restored)
            continue
        started_at = time.monotonic()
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
            if seed is None:
                outcome["seed"] = _config_seed(config_path, seed_path=seed_path)
            _persist_pending_seed_outcome(experiment, state, seed_key, outcome, status="prepared")
            run_id, metric, fnc, corr = _train_and_score(
                root, experiment, state, round_label, config_path, seed_key=seed_key
            )
            outcome.update(
                {
                    "status": "completed",
                    "run_id": run_id,
                    "metric": ar_types.optional_float(metric),
                    "fnc": ar_types.optional_float(fnc),
                    "benchmark_corr": ar_types.optional_float(corr),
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


def _train_and_score(
    root: Path,
    experiment: ExperimentRecord,
    state: dict[str, object],
    round_label: str,
    config_path: Path,
    *,
    seed_key: str,
) -> tuple[str, float | None, float | None, float | None]:
    """Train one config, materialize deferred scoring, and read back its metrics from the report/disk."""
    boundary.assert_model_baseline_identity(experiment, load_training_config_json(config_path))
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
        intended_run_id = boundary.intended_run_id(config_path)
        state["_pending_run_id"] = intended_run_id
        saved = _pending_seed_outcome(state, seed_key) or {}
        saved.update({"run_id": intended_run_id, "config": config_path.name, "status": "launching"})
        _persist_pending_seed_outcome(experiment, state, seed_key, saved)
        with bind_launch_metadata(source="feature.agentic_research.train", operation_type="run", job_type="run"):
            try:
                trained = train_experiment(
                    store_root=root, experiment_id=experiment.experiment_id, config_path=config_path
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
    boundary.assert_model_baseline_identity(experiment, load_training_config_json(config_path))
    if context.run_primary_metric_from_disk(root=root, run_id=trained.run_id, experiment=experiment) is None:
        with bind_launch_metadata(source="feature.agentic_research.score_round", operation_type="run", job_type="run"):
            score_run_batch(run_ids=(trained.run_id,), store_root=root, stage=ar_types.SCORING_STAGE)
    report = _safe_report(root=root, experiment_id=experiment.experiment_id)
    row = context.row_for_run(report, trained.run_id)
    metrics = context.load_run_metrics(root=root, run_id=trained.run_id)
    metric_value = row.metric_value if row is not None else None
    if metric_value is None:
        metric_value = context.metric_from_metrics(metrics, context.primary_metric(experiment))
    metric_value = ar_types.optional_float(metric_value)
    if metric_value is None:
        raise AgenticResearchValidationError(f"agentic_research_primary_score_missing:{trained.run_id}")
    fnc_value = row.fnc_mean if row is not None else None
    if fnc_value is None:
        fnc_value = context.common_target_metric(
            root=root, run_id=trained.run_id, experiment=experiment, metric="fnc", metrics=metrics
        )
    return (
        trained.run_id,
        metric_value,
        fnc_value,
        context.metric_from_metrics(
            metrics, context.primary_metric(experiment).removesuffix(".mean") + ".avg_corr_with_benchmark"
        ),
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


def _assert_pending_run_resumable(root: Path, run_id: str, *, experiment_id: str) -> None:
    run_dir = root / "runs" / run_id
    from numereng.features.training.repo import resolve_run_manifest_path

    manifest_path = resolve_run_manifest_path(run_dir)
    if not manifest_path.is_file():
        raise AgenticResearchValidationError(f"agentic_research_unfinished_model_unsafe_to_resume:{run_id}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AgenticResearchValidationError(f"agentic_research_unfinished_model_unsafe_to_resume:{run_id}") from exc
    if not isinstance(payload, dict) or payload.get("status") != "FINISHED":
        raise AgenticResearchValidationError(f"agentic_research_unfinished_model_unsafe_to_resume:{run_id}")
    if payload.get("experiment_id") != experiment_id:
        raise AgenticResearchValidationError(
            f"agentic_research_pending_run_wrong_experiment:{run_id}:{payload.get('experiment_id')}"
        )


def _config_seed(config_path: Path, *, seed_path: str | None = None) -> int | None:
    """Read the seed a config trains under: the experiment's seed path first, then the known names.

    Model families name it differently (LGBM `random_state`, NN models `seed`), so the manifest's
    `agentic_research_seed_path` wins.
    """
    payload = load_training_config_json(config_path)
    for dotted in (seed_path, ar_types.DEFAULT_SEED_PATH, "model.params.seed"):
        seed = ar_types.get_dotted(payload, dotted) if dotted else None
        if isinstance(seed, int) and not isinstance(seed, bool):
            return seed
    return None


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
    for outcome, entry in zip(outcomes, entries, strict=True):
        if not outcome.get("_journaled"):
            memory.append_journal(experiment, entry)
            seed_key = ar_types.optional_str(outcome.get("_pending_seed_key"))
            if seed_key is not None:
                stored = _pending_seed_outcome(state, seed_key) or {}
                stored["journaled"] = True
                _persist_pending_seed_outcome(experiment, state, seed_key, stored)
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


def _entry_from_outcome(
    outcome: dict[str, object],
    round_number: int,
    round_label: str,
    action: ar_types.ResearchAction,
    decision: ar_types.ResearchDecision,
) -> dict[str, object]:
    """The one journal-line builder: every seed, rejection, and terminal failure is shaped here."""
    stamp = ar_types.optional_str(outcome.get("at")) or ar_types.utc_now_iso()
    wall_seconds = ar_types.optional_float(outcome.get("wall_seconds"))
    entry: dict[str, object] = {
        "round": round_number,
        "round_label": round_label,
        "action": action,
        "status": outcome["status"],
        "config": ar_types.optional_str(outcome.get("config")),
        "parent_config": decision.parent_config,
        "run_id": ar_types.optional_str(outcome.get("run_id")),
        "seed": outcome.get("seed"),
        "metric": ar_types.optional_float(outcome.get("metric")),
        "fnc": ar_types.optional_float(outcome.get("fnc")),
        "benchmark_corr": ar_types.optional_float(outcome.get("benchmark_corr")),
        "is_champion": bool(outcome.get("is_champion")),
        "learning": str(outcome.get("learning") or ""),
        "next_hypothesis": None,
        "changes": ar_types.as_list(outcome.get("changes")),
        "wall_seconds": round(wall_seconds, 1) if wall_seconds is not None else None,
        "llm": ar_types.optional_str(outcome.get("llm")),
        "created_at": stamp,
        "completed_at": stamp,
    }
    error = ar_types.optional_str(outcome.get("error"))
    if error is not None:
        entry["error"] = error
    return entry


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
    payload = pending.get("proposal")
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
        parent_config=ar_types.optional_str(payload.get("parent_config")),
        changes=changes,
        seeds=tuple(int(seed) for seed in ar_types.as_list(payload.get("seeds")) if isinstance(seed, int)),
        reason=reason,
        memo=str(payload.get("memo") or ""),
        candidate_config=ar_types.optional_str(payload.get("candidate_config")),
    )
    return _Proposal(
        decision,
        str(payload.get("memo") or ""),
        ar_types.optional_str(payload.get("llm_source")),
    )


def _finish_outcomes(
    experiment: ExperimentRecord,
    state: dict[str, object],
    decision: ar_types.ResearchDecision,
    proposal: _Proposal,
    *,
    finish_only: bool,
) -> list[dict[str, object]]:
    candidate = decision.candidate_config
    if candidate is not None:
        _assert_finish_candidate(experiment, candidate)
        state["recommendation"] = {"config": candidate, "unavailable": False}
    else:
        state["recommendation"] = {"config": None, "unavailable": True}
    state["finish_resolved"] = True
    state["status"] = "stopped"
    state["stop_reason"] = ar_types.STOP_REASON_BUDGET_EXHAUSTED if finish_only else ar_types.STOP_REASON_AGENT_FINISHED
    state["last_checkpoint"] = "agent_finished"
    return [
        {
            "status": "completed",
            "config": candidate,
            "changes": [],
            "learning": decision.reason,
            "llm": proposal.llm_source,
            "at": ar_types.utc_now_iso(),
        }
    ]


def _assert_finish_candidate(experiment: ExperimentRecord, candidate: str) -> None:
    configs = aggregate.load_config_cache(memory.configs_dir(experiment))
    if candidate not in configs:
        raise AgenticResearchValidationError(f"agentic_research_finish_candidate_unknown:{candidate}")
    groups = aggregate.aggregate_recipes(
        memory.journal_all(experiment), configs=configs, seed_path=boundary.seed_change_path(experiment)
    )
    group = aggregate.group_for_config(groups, candidate, configs, seed_path=boundary.seed_change_path(experiment))
    if group is None or group.count < 1 or group.trio_mean is None:
        raise AgenticResearchValidationError(f"agentic_research_finish_candidate_ineligible:{candidate}")


# --------------------------------------------------------------------------- #
# Round driver
# --------------------------------------------------------------------------- #


def _run_one_round(*, root: Path, experiment_id: str, state: dict[str, object]) -> ar_types.ResearchRoundResult:
    """Decide, execute, finalize - with one retry when the boundary refused every seed.

    A rejection, a duplicate, or an unparseable response burns a round on an error the model can fix
    in seconds, so the token goes back as `last_error`, the context is rebuilt, and the model is
    asked once more. It is never repaired here, a second failure is recorded and counted exactly as a
    single failure was, and a partial seed failure is not a refused round and never retries. Anything
    escaping decide or execute becomes one failed outcome through the same finalize.
    """
    experiment = get_experiment(store_root=root, experiment_id=experiment_id)
    round_number = ar_types.as_int(state.get("next_round_number"), default=1)
    round_label = memory.round_label(round_number)
    memory.rounds_dir(experiment).mkdir(parents=True, exist_ok=True)
    report = _safe_report(root=root, experiment_id=experiment_id)
    pending = state.get("pending_round")
    pending_action = pending.get("action") if isinstance(pending, dict) else None
    baseline = pending_action == "baseline" or (
        pending_action is None and ar_types.as_int(state.get("consumed_rounds"), default=0) == 0
    )
    finish_only = pending_action is None and _budget_fields(experiment, state)[2] == 0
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
                    proposal = _decide(root, experiment, state, report, round_label, baseline)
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
                        outcomes = _finish_outcomes(experiment, state, decision, proposal, finish_only=finish_only)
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
    holdout_spec = holdout.spec_from_metadata(experiment.metadata.get(holdout.METADATA_KEY))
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
    memory.read_program_text(experiment)
    memory.agentic_dir(experiment).mkdir(parents=True, exist_ok=True)
    llm.assert_proposal_only_transport()
    state = memory.load_state(memory.state_path(experiment)) or memory.initial_state(experiment)
    stop_reason = ar_types.optional_str(state.get("stop_reason"))
    if stop_reason == ar_types.STOP_REASON_AGENT_FINISHED:
        raise AgenticResearchValidationError("agentic_research_already_finished")
    if stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED:
        remaining = _budget_fields(experiment, state)[2]
        if remaining == 0 and bool(state.get("finish_resolved")):
            return _run_result(experiment=experiment, state=state, rounds=[], interrupted=False)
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
    rounds: list[ar_types.ResearchRoundResult] = []
    try:
        for _ in range(invocation_limit):
            if _is_terminal_stop(state):
                break
            rounds.append(_run_one_round(root=root, experiment_id=experiment.experiment_id, state=state))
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
        _compare_resume_identity(experiment, config=config)
        if budget_rounds is not None:
            current = ar_types.as_int(experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY), default=0)
            if budget_rounds > current:
                experiment = merge_experiment_metadata(
                    store_root=root,
                    experiment_id=experiment.experiment_id,
                    updates={ar_types.BUDGET_ROUNDS_METADATA_KEY: budget_rounds},
                )
        return get_experiment(store_root=root, experiment_id=experiment.experiment_id)
    if not program_file.is_file():
        raise AgenticResearchValidationError(f"agentic_research_program_missing:{experiment.experiment_id}")
    program_text = memory.read_program_text(experiment)
    if config is None:
        raise AgenticResearchValidationError("agentic_research_config_required")
    if budget_rounds is None or budget_rounds < 1:
        raise AgenticResearchValidationError("agentic_research_budget_rounds_invalid")
    prior_holdout = holdout.spec_from_metadata(experiment.metadata.get(holdout.METADATA_KEY))
    if (
        experiment.runs
        or memory.state_path(experiment).is_file()
        or memory.journal_all(experiment)
        or experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY) is not None
        or prior_holdout is not None
        and (prior_holdout.is_frozen or prior_holdout.sealed)
    ):
        raise AgenticResearchValidationError("agentic_research_legacy_evidence_requires_new_experiment")
    source = Path(config)
    copied = boundary.copy_baseline_config(experiment=experiment, source=source)
    payload = load_training_config_json(copied)
    catalog = _resolve_catalog(experiment, payload)
    seed_path = catalog["seed_path"]
    evaluation = catalog["evaluation"]
    if not isinstance(evaluation, dict):
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_missing")
    holdout_metadata = experiment.metadata.get(holdout.METADATA_KEY)
    holdout_spec = holdout.spec_from_metadata(holdout_metadata)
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
    return merge_experiment_metadata(store_root=root, experiment_id=experiment.experiment_id, updates=updates)


def _resolve_catalog(experiment: ExperimentRecord, payload: dict[str, object]) -> dict[str, object]:
    """Use an explicitly authored target while preserving historical default evaluations."""
    target = experiment.metadata.get(ar_types.EVALUATION_TARGET_METADATA_KEY)
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise AgenticResearchValidationError("agentic_research_evaluation_target_invalid")
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    frozen_metric = evaluation.get("primary_metric") if isinstance(evaluation, dict) else None
    return boundary.resolve_research_catalog(
        payload,
        evaluation_target=target,
        frozen_primary_metric=frozen_metric if isinstance(frozen_metric, str) else None,
    )


def _compare_resume_identity(experiment: ExperimentRecord, *, config: str | Path | None) -> None:
    program_sha = hashlib.sha256(memory.read_program_text(experiment).encode("utf-8")).hexdigest()
    expected_program_sha = experiment.metadata.get(ar_types.PROGRAM_SHA_METADATA_KEY)
    if program_sha != expected_program_sha:
        raise AgenticResearchValidationError("agentic_research_program_mismatch")
    pinned = boundary.pinned_baseline_path(experiment)
    if pinned is None:
        raise AgenticResearchValidationError("agentic_research_baseline_identity_missing")
    pinned_payload = load_training_config_json(pinned)
    expected_sha = experiment.metadata.get(ar_types.BASELINE_SHA_METADATA_KEY)
    actual_sha = boundary.config_sha256(pinned_payload)
    if not isinstance(expected_sha, str) or actual_sha != expected_sha:
        raise AgenticResearchValidationError("agentic_research_baseline_identity_mismatch")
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
    # Compare frozen bytes before catalog parsing can fail on a replaced/corrupted benchmark.
    try:
        actual_benchmark = boundary._benchmark_identity(data=data, data_root=boundary.DEFAULT_DATASETS_DIR)
    except (AgenticResearchValidationError, OSError, TrainingError) as exc:
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_mismatch") from exc
    if actual_benchmark != current_evaluation["benchmark"]:
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_mismatch")
    catalog = _resolve_catalog(experiment, pinned_payload)
    resolved_evaluation = catalog.get("evaluation")
    if not isinstance(current_evaluation, dict) or not isinstance(resolved_evaluation, dict):
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_missing")
    spec = holdout.spec_from_metadata(experiment.metadata.get(holdout.METADATA_KEY))
    if spec is not None:
        holdout.verify_fingerprint(
            spec, era_order=tuple(str(era) for era in ar_types.as_list(resolved_evaluation.get("population_eras")))
        )
    # Resuming must retain the objective selected when the experiment was created.
    resolved_evaluation["primary_metric"] = current_evaluation.get("primary_metric")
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
    # Older records predate partition fingerprints; preserve them without rewriting history.
    if "holdout_fingerprint" in current_evaluation:
        identity_keys.update({"search_eras", "evaluation_eras", "last_n_eras", "holdout_fingerprint", "fingerprint"})
    if any(current_evaluation.get(key) != resolved_evaluation.get(key) for key in identity_keys):
        raise AgenticResearchValidationError("agentic_research_evaluation_identity_mismatch")
