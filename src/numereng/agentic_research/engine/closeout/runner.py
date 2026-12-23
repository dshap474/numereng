"""Closeout runner: gate, evidence, one finalize memo.

Closeout turns a completed agentic experiment into the two artifacts a human reads: the
deterministic evidence bundle (including the one-time sealed-holdout opening) and one LLM-written
decision memo. Nothing else happens here — research-memory writes belong to the
``experiment-finalize`` skill. Re-running overwrites both artifacts. Every failure raises
``AgenticResearchError`` (-> ``PackageError`` -> CLI exit 1), with the raw LLM response left on disk beside
the evidence for inspection.

A program experiment is classified strictly (boundary.program_workflow: context keys without the marker are damaged
identity, never legacy) and its program document and baseline config are verified against their receipts before the
gate and before any evidence is written (verified_program); the memo context renders exactly that verified content.

USAGE:
    from numereng.agentic_research.engine.closeout import runner
    result = runner.run_closeout(store_root=".numereng", experiment_id="x")
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from numereng.agentic_research.engine import boundary, llm, memory
from numereng.agentic_research.engine import types as ar_types
from numereng.agentic_research.engine.closeout import evidence as evidence_mod
from numereng.agentic_research.engine.closeout import types as ct
from numereng.features.experiments import ExperimentRecord, get_experiment
from numereng.features.store import resolve_store_root

FINALIZE_PROMPT_PATH = Path(__file__).parents[2] / "prompts" / "closeout-finalize.md"
FINALIZE_LABEL = "finalize"
_WORKING_SET_CAP = 40_000
_MEMO_CAP = ar_types.MAX_CONTEXT_CHARS  # 12_000, mirrors the in-run per-memo cap


# --------------------------------------------------------------------------- #
# Verified program content
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VerifiedProgram:
    """A program experiment's receipted content as closeout consumes it: the program text whose SHA-256 is the
    admitted receipt, and the data block of the baseline config bytes its receipt reached and its SHA verified."""

    text: str
    baseline_data: object


def verified_program(experiment: ExperimentRecord) -> VerifiedProgram | None:
    """None for a genuine unmarked (legacy) experiment; else the verified program content (VerifiedProgram). Damaged
    identity (context keys without the marker) is `agentic_research_program_identity_invalid`, a replaced program
    `agentic_research_program_mismatch`, a replaced or unreceipted baseline its typed baseline identity code, a seed
    path that is not the verified baseline's `agentic_research_seed_path_changed`: all before the gate and any
    evidence write. Before repair-27 closeout classified by the marker alone and read both
    documents unverified, so a replaced program and seed reached the memo under the old receipts."""
    if not boundary.program_workflow(experiment):
        return None
    verified = boundary.verified_baseline(experiment, required=True)
    assert verified is not None
    # The seed path every recipe key strips, verified from the verified baseline by resume's rule before any
    # grouping (before repair-30 standalone closeout used it unverified, folding a nine-epoch alias into the baseline).
    boundary.assert_admitted_seed_path(experiment, verified[1])
    text = boundary.verified_program_text(experiment)
    baseline = json.loads(verified[0].data.decode("utf-8"))  # the verified bytes, as the memo has always shown them
    return VerifiedProgram(text, baseline.get("data") if isinstance(baseline, dict) else None)


# --------------------------------------------------------------------------- #
# Gate
# --------------------------------------------------------------------------- #
def _journal_nonempty(experiment: ExperimentRecord) -> bool:
    """Whether the journal holds any nonblank line, read as bytes (the strict reader, memory.iter_journal_lines, then
    reports damage by line: before repair-31 this gate decoded the whole file and a cut UTF-8 sequence escaped as a
    raw codec error)."""
    path = memory.journal_path(experiment)
    if not path.is_file():
        return False
    with contextlib.suppress(OSError):
        return any(line.strip() for line in path.read_bytes().split(b"\n"))
    return False


def _gate(
    experiment: ExperimentRecord,
    state: dict[str, object] | None,
    *,
    allow_incomplete: bool,
    program: bool | None = None,
) -> None:
    """Refuse what closeout cannot distill; ``allow_incomplete`` waives only the budget gate. ``program`` is the
    strict classification (verified_program); the marker decides only when it is not given."""
    if experiment.status == "archived":
        raise ct.CloseoutError(ct.ERR_EXPERIMENT_ARCHIVED)
    if state is None or not memory.state_path(experiment).is_file():
        raise ct.CloseoutError(ct.ERR_NOT_AGENTIC)
    if not _journal_nonempty(experiment):
        raise ct.CloseoutError(ct.ERR_NO_ROUNDS)
    if state.get("status") == "running":
        raise ct.CloseoutError(ct.ERR_RUN_ACTIVE)
    if allow_incomplete:
        return
    if program is None:
        program = ar_types.is_program_marker(experiment.metadata.get(ar_types.WORKFLOW_VERSION_METADATA_KEY))
    if program:
        stop_reason = ar_types.optional_str(state.get("stop_reason"))
        budget = ar_types.as_int(experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY), default=0)
        consumed = ar_types.as_int(state.get("consumed_rounds"), default=0)
        if stop_reason == ar_types.STOP_REASON_AGENT_FINISHED:
            return
        if budget > 0 and consumed >= budget and stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED:
            return
        raise ct.CloseoutError(f"{ct.ERROR_PREFIX}budget_not_reached:{consumed}/{budget}")
    budget = experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY)
    if isinstance(budget, int) and not isinstance(budget, bool):
        done = ar_types.as_int(state.get("total_rounds_completed"), default=0)
        if done < budget:
            raise ct.CloseoutError(f"{ct.ERROR_PREFIX}budget_not_reached:{done}/{budget}")


# --------------------------------------------------------------------------- #
# Bounded finalize context
# --------------------------------------------------------------------------- #
def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def _fill_bounded[T](running: int, items: list[T], cost_of: Callable[[T], int]) -> tuple[list[T], int]:
    """Greedily keep items in order while the running size stays within the context cap.

    Returns ``(kept, dropped)``. The 890 KB prompt that killed a 500-round run is the standing
    lesson: no term of a closeout context may grow with round count.
    """
    kept: list[T] = []
    dropped = 0
    for index, item in enumerate(items):
        cost = cost_of(item)
        if running + cost <= ct.MAX_CLOSEOUT_CONTEXT_CHARS:
            kept.append(item)
            running += cost
        else:
            dropped = len(items) - index
            break
    return kept, dropped


def _state_summary(state: dict[str, object], *, program_workflow: bool = False) -> dict[str, object]:
    keys = (
        "status",
        "stop_reason",
        "next_round_number",
        "total_rounds_completed",
        "failed_rounds_counter",
        "champion",
        "believed_best",
        "believed_best_changed_round",
        "last_error",
        "recommendation",
        "consumed_rounds",
        "finish_resolved",
    )
    legacy = {"believed_best", "believed_best_changed_round"} if program_workflow else set()
    return {key: state.get(key) for key in keys if key in state and key not in legacy}


def _round_memos_newest_first(experiment: ExperimentRecord) -> list[dict[str, str]]:
    directory = memory.rounds_dir(experiment)
    if not directory.is_dir():
        return []
    candidates = [path for path in directory.glob("r*.md") if memory.parse_round_label(path.stem) is not None]
    candidates.sort(key=lambda path: memory.parse_round_label(path.stem) or 0, reverse=True)
    memos: list[dict[str, str]] = []
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        memos.append({"round_label": path.stem, "memo": _truncate(text, _MEMO_CAP)})
    return memos


def build_finalize_context(
    *,
    experiment: ExperimentRecord,
    state: dict[str, object],
    evidence: dict[str, object],
    program: VerifiedProgram | None = None,
) -> dict[str, object]:
    """Finalize context: evidence (never truncated) > state > working set > round memos. A program's contract renders
    `program`, the content closeout verified before its evidence (verified here when not given), never a reread."""
    working_set = ar_types.read_text(memory.experiment_markdown_path(experiment), limit=_WORKING_SET_CAP)
    if program is None:
        program = verified_program(experiment)
    program_workflow = program is not None
    base: dict[str, object] = {
        "phase": FINALIZE_LABEL,
        "experiment_id": experiment.experiment_id,
        "evidence_summary": evidence,
        "state": _state_summary(state, program_workflow=program_workflow),
        "experiment_working_set": working_set,
        "round_memos": [],
    }
    if program is not None:
        base["program_contract"] = {
            "program": _truncate(program.text, _MEMO_CAP),
            "baseline_data": program.baseline_data,
            "budget_rounds": experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY),
        }
    kept, dropped = _fill_bounded(
        len(json.dumps(base, default=str)),
        _round_memos_newest_first(experiment),
        lambda memo: len(json.dumps(memo, default=str)) + 2,
    )
    base["round_memos"] = kept
    if dropped:
        base["round_memos_truncation"] = f"...[truncated: {dropped} items dropped]"
    return base


# --------------------------------------------------------------------------- #
# Finalize memo
# --------------------------------------------------------------------------- #
def _write_memo(context: dict[str, object], directory: Path) -> Path:
    """Ask the LLM for the memo, persist the raw response, validate it, then write the memo."""
    raw, _source = llm.call_research_llm(
        prompt=llm.render_context_prompt(context, prompt_path=FINALIZE_PROMPT_PATH),
        artifact_dir=ct.debug_dir(directory),
        round_label=FINALIZE_LABEL,
        schema=None,
        timeout_seconds=ct.CLOSEOUT_TIMEOUT_SECONDS,
    )
    ar_types.write_text(directory / ct.CLOSEOUT_RESPONSE_FILENAME, raw)
    memo = raw.strip()
    if ct.MEMO_REQUIRED_HEADING not in memo:
        raise ct.CloseoutError(f"{ct.ERROR_PREFIX}memo_section_missing:{ct.MEMO_REQUIRED_HEADING}")
    if len(memo) < ct.MEMO_MIN_CHARS:
        raise ct.CloseoutError(f"{ct.ERROR_PREFIX}memo_too_short:{len(memo)}/{ct.MEMO_MIN_CHARS}")
    path = directory / ct.CLOSEOUT_MEMO_FILENAME
    ar_types.write_text(path, memo if memo.endswith("\n") else memo + "\n")
    return path


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def run_closeout(
    *,
    store_root: str | Path = ".numereng",
    experiment_id: str,
    allow_incomplete: bool = False,
) -> ct.CloseoutResult:
    """Own the experiment throughout closeout, including evidence and LLM writes."""
    root = resolve_store_root(store_root)
    experiment = get_experiment(store_root=root, experiment_id=experiment_id)
    if experiment.status == "archived":
        raise ct.CloseoutError(ct.ERR_EXPERIMENT_ARCHIVED)
    with contextlib.ExitStack() as owned:
        try:
            owned.enter_context(memory.exclusive_research(experiment))
        except ar_types.AgenticResearchValidationError as exc:
            if str(exc) == "agentic_research_experiment_archived":  # archived after the read, before the lock
                raise ct.CloseoutError(ct.ERR_EXPERIMENT_ARCHIVED) from exc
            raise
        return _run_closeout(
            store_root=root,
            experiment_id=experiment_id,
            allow_incomplete=allow_incomplete,
            receipts=_receipt_identity(experiment),
            admission=boundary.admission_identity(experiment.metadata),
        )


def _receipt_identity(experiment: ExperimentRecord) -> str:
    """The type-sensitive identity of the experiment's program receipts (boundary.program_context, raw)."""
    return json.dumps(boundary.program_context(experiment), sort_keys=True, separators=(",", ":"), default=str)


def _run_closeout(
    *,
    store_root: str | Path,
    experiment_id: str,
    allow_incomplete: bool,
    receipts: str | None = None,
    admission: str | None = None,
) -> ct.CloseoutResult:
    """Gate, build the evidence bundle, write one decision memo. Re-running overwrites both.

    `receipts` is the program receipt identity (_receipt_identity) and `admission` the whole scientific admission
    (boundary.admission_identity: evaluation, holdout, program context, seed path, an absent key included) of the
    record read before the lock was taken. The locked record closeout verifies must carry the same receipts, else
    `program_identity_changed`, and the same admission, else `admission_changed`, both before the gate and any write.
    That locked admission is then bound through every later stage (evidence.build_evidence `admission`: saved
    scoring with the admitted policy, the conditional seal or the locked confirmation). Before repair-28 a program and
    its receipt replaced between the two reads reached the memo writer as verified; before repair-29 a holdout removed
    between them published a null holdout. A change made before both reads leaves no independent durable identity to
    detect it by."""
    root = resolve_store_root(store_root)
    experiment = get_experiment(store_root=root, experiment_id=experiment_id)
    if receipts is not None and _receipt_identity(experiment) != receipts:
        raise ct.CloseoutError(ct.ERR_PROGRAM_CHANGED)
    locked_admission = boundary.admission_identity(experiment.metadata)
    if admission is not None and locked_admission != admission:
        raise ct.CloseoutError(ct.ERR_ADMISSION_CHANGED)

    run_state = memory.load_state(memory.state_path(experiment))
    program = verified_program(experiment)  # strict classification and verified content, before gate and writes
    _gate(experiment, run_state, allow_incomplete=allow_incomplete, program=program is not None)
    run_state = run_state or {}
    llm.assert_proposal_only_transport()

    directory = ct.closeout_dir(memory.agentic_dir(experiment))
    directory.mkdir(parents=True, exist_ok=True)
    evidence = evidence_mod.build_evidence(
        experiment=experiment,
        state=run_state,
        store_root=root,
        program_workflow=program is not None,
        admission=locked_admission,
    )
    evidence_path = directory / ct.CLOSEOUT_EVIDENCE_FILENAME
    ar_types.write_json(evidence_path, evidence)

    context = build_finalize_context(experiment=experiment, state=run_state, evidence=evidence, program=program)
    memo_path = _write_memo(context, directory)

    holdout = evidence.get("holdout")
    return ct.CloseoutResult(
        experiment_id=experiment.experiment_id,
        evidence_path=evidence_path,
        memo_path=memo_path,
        holdout_summary=holdout if isinstance(holdout, dict) else None,
    )
