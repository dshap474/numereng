"""Durable memory and exclusive experiment ownership for the research loop.

USAGE: with exclusive_research(experiment): save_state(experiment, state)
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from filelock import Timeout

from numereng.agentic_research.engine import types as ar_types
from numereng.features.experiments import ExperimentRecord, manifest_store

# Round memos are named ``r`` + at least three digits (``r001.md``); debug sidecars such as
# ``r001.debug.prompt.md`` are deliberately excluded by the full-stem match.
_ROUND_LABEL_RE = re.compile(r"r\d{3,}")

_STATE_DEFAULTS: dict[str, object] = {
    "schema_version": ar_types.STATE_SCHEMA_VERSION,
    "status": "initialized",
    "next_round_number": 1,
    "total_rounds_completed": 0,
    "failed_rounds_counter": 0,
    "last_checkpoint": "initialized",
    "last_round_label": None,
    "last_run_id": None,
    "stop_reason": None,
    "champion": None,
    "believed_best": None,
    "believed_best_changed_round": None,
    "recommendation": None,
    "finish_resolved": False,
    "consumed_rounds": 0,
    "last_valid_memo_round": None,
    "pending_round": None,
    "last_error": None,
    "last_heartbeat": None,
}


# --------------------------------------------------------------------------- #
# Experiment ownership
# --------------------------------------------------------------------------- #


@contextmanager
def exclusive_research(experiment: ExperimentRecord) -> Iterator[None]:
    """Exclude concurrent research/closeout writers and an archive or unarchive move of the experiment directory (all
    take manifest_store.research_lock, a stable path outside the moving directories); the OS releases ownership on
    death. The lock is taken first, then the record read before it is reconciled with its location: its manifest must
    still be where it was read and not archived (`agentic_research_experiment_archived`), and only then is the
    research directory created. Before repair-32 the directory was created, under the record's stale live path, to
    hold the lock: an archive completed between closeout's read and its lock recreated the former live directory and
    public unarchive refused `experiment_unarchive_destination_exists`."""
    lock = manifest_store.research_lock(
        manifest_store.experiments_root_of(experiment.manifest_path), experiment.experiment_id
    )
    try:
        lock.acquire()
    except Timeout as exc:
        raise ar_types.AgenticResearchValidationError(
            f"agentic_research_already_active:{experiment.experiment_id}"
        ) from exc
    try:
        if _archived_at(experiment.manifest_path):
            raise ar_types.AgenticResearchValidationError("agentic_research_experiment_archived")
        agentic_dir(experiment).mkdir(parents=True, exist_ok=True)
        yield
    finally:
        lock.release()


def _archived_at(manifest_path: Path) -> bool:
    """Whether the experiment left (or was archived at) the location its record was read from: no manifest there,
    or one whose status is archived. An unreadable manifest is not this check's to judge (the caller's reads are)."""
    if not manifest_path.is_file():
        return True
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("status") == "archived"


# --------------------------------------------------------------------------- #
# State and journal
# --------------------------------------------------------------------------- #


def apply_state_defaults(state: dict[str, object]) -> dict[str, object]:
    for key, value in _STATE_DEFAULTS.items():
        state.setdefault(key, deepcopy(value))
    # `best_overall` was a report-derived duplicate of `champion`; older state files still carry it.
    state.pop("best_overall", None)
    state["schema_version"] = ar_types.STATE_SCHEMA_VERSION
    return state


def initial_state(experiment: ExperimentRecord) -> dict[str, object]:
    now = ar_types.utc_now_iso()
    return apply_state_defaults(
        {
            "experiment_id": experiment.experiment_id,
            "created_at": now,
            "updated_at": now,
        }
    )


def load_state(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_state_invalid:{path}") from exc
    if not isinstance(payload, dict):
        raise ar_types.AgenticResearchValidationError(f"agentic_research_state_invalid:{path}")
    return apply_state_defaults(payload)


def save_state(experiment: ExperimentRecord, state: dict[str, object]) -> None:
    ar_types.write_json(state_path(experiment), state)


def heartbeat(state: dict[str, object]) -> None:
    state["last_heartbeat"] = ar_types.utc_now_iso()


def append_journal(experiment: ExperimentRecord, entry: dict[str, object]) -> None:
    """Append one journal line (open, write, close). Durable against a process interruption once this returns; no
    fsync, so neither the line nor its ordering with state.json (written by rename, also without fsync) is claimed
    to survive power loss or an OS crash.

    The whole existing journal is validated first, through the handle the line is appended by, under the writer's
    ownership (exclusive_research): every physical line framed and parsed strictly (frame_journal), the earliest
    malformed line refusing as `agentic_research_journal_malformed:<lineno>`, and a journal whose only damage is an
    unterminated final line as `agentic_research_journal_torn`; nothing is written. A torn final line (a write cut
    mid-object) is ambiguous evidence, preserved for the operator rather than extended: before repair-30 the next
    append was concatenated onto it; before repair-32 only the final byte was checked, so a fresh round appended
    behind a malformed first record and cleared its reservation."""
    path = journal_path(experiment)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab+") as handle:
        handle.seek(0)
        assert_journal_framed(handle.read())
        handle.seek(0, os.SEEK_END)
        handle.write((json.dumps(entry, sort_keys=True, default=str) + "\n").encode("utf-8"))


def assert_journal_framed(raw: bytes) -> None:
    """The append precondition (append_journal; the loop's round start reads journal_strict): `raw`, the journal,
    is wholly well framed, else `agentic_research_journal_malformed:<lineno>` for its earliest malformed line or
    `agentic_research_journal_torn` when only its final line is unterminated."""
    try:
        frame_journal(raw, strict=True)
    except ar_types.JournalLineError as exc:
        if exc.lineno == raw.count(b"\n") + 1 and not raw.endswith(b"\n"):
            raise ar_types.AgenticResearchValidationError("agentic_research_journal_torn") from exc
        raise ar_types.AgenticResearchValidationError(f"agentic_research_journal_malformed:{exc.lineno}") from exc


def outcome_line(
    outcome: dict[str, object],
    *,
    round_number: object,
    round_label: object,
    action: object,
    parent_config: object,
) -> dict[str, object]:
    """The one journal-line builder: every seed, rejection, terminal failure and finish line is shaped here, from
    its durable outcome, its round, label and action and its decision's parent (the research loop's lines and the
    line resume or closeout rebuilds for a pending outcome, pending_line)."""
    stamp = ar_types.optional_str(outcome.get("at")) or ar_types.utc_now_iso()
    wall_seconds = ar_types.optional_float(outcome.get("wall_seconds"))
    entry: dict[str, object] = {
        "round": round_number,
        "round_label": round_label,
        "action": action,
        "status": outcome["status"],
        "config": ar_types.config_name(outcome.get("config")),
        "parent_config": parent_config,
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
    for key in ("recipe_key", "journal_id"):  # the trained (or finish-accepted) recipe; the line's durable identity
        value = ar_types.optional_str(outcome.get(key))
        if value is not None:
            entry[key] = value
    if "score_event" in outcome:  # the scoring event the metric was read from (repair-32), carried as recorded
        entry["score_event"] = deepcopy(outcome["score_event"])
    return entry


def pending_line(pending: dict[str, object], stored: dict[str, object]) -> dict[str, object]:
    """The line a pending reservation's durable seed outcome writes (outcome_line), as resume rebuilds it: the
    reservation's round, label and action and its stored proposal's parent (none when no proposal is stored)."""
    proposal = pending.get("proposal")
    parent = (
        ar_types.config_name(proposal.get("parent_config"))
        if isinstance(proposal, dict) and proposal.get("action") in {"train", "finish"}
        else None
    )
    return outcome_line(
        {"status": stored.get("status"), **stored},
        round_number=pending.get("round_number"),
        round_label=pending.get("round_label"),
        action=pending.get("action"),
        parent_config=parent,
    )


def outcome_matches_proposal(stored: dict[str, object], proposal: object) -> bool:
    """Whether a durable seed outcome agrees with its reservation's stored proposal (the loop's _proposal_payload,
    persisted before dispatch) on what the outcome copies from it: its LLM source and change list and, completed, its
    learning (the proposal's reason; a failure records its own). Both are durable records of one decision, so a
    disagreement is damage, refused by resume and closeout alike before any line is matched (before repair-31 a
    stored proposal edited after dispatch recovered unnoticed). A reservation with no stored proposal mapping has
    nothing to compare; every producer of a durable outcome (e22e1981 onward) stores these proposal fields."""
    if not isinstance(proposal, dict):
        return True
    pairs = [("llm", "llm_source"), ("changes", "changes")]
    if stored.get("status") == "completed":
        pairs.append(("learning", "reason"))
    return all(
        ar_types.json_identity(stored.get(field)) == ar_types.json_identity(proposal.get(source))
        for field, source in pairs
    )


# A line written before repair-28 has no journal_id; its attempt is recognized by its dispatch (round, seed, run) and
# its producer's completion stamp, never by its status: a status edited after the append is the same attempt (a
# conflict when compared whole), while a genuine same-run retry carries its own stamp (repair-32).
_LEGACY_LINE_MATCH = ("round", "seed", "run_id", "completed_at")


def recorded_journal_line(lines: list[dict[str, object]], line: dict[str, object]) -> bool:
    """Whether the journal (`lines`) already holds `line`, the line a durable outcome writes (outcome_line).

    Every line claiming the same attempt is a candidate (_claims_attempt): its journal_id; any line, with or without
    an id, agreeing on its round, seed, run and completion time; and, for a
    completed line, any completed line of the same dispatch under another identity (its round and seed, or its run).
    No candidate is False (not appended yet). True only for exactly one candidate equal to `line` as a whole
    (ar_types.json_identity, type-sensitive: 0.11 and "0.11", 1 and true differ), so every field the producer derives
    from the durable outcome agrees: round, label, action, status, config, parent, run, seed, scores, champion flag,
    learning, changes, LLM source, duration, stamps and the conditional error, recipe and id (every producer of a
    durable outcome, e22e1981 onward, writes each unconditional field; a conditional one is absent on both sides or
    equal). Anything else is `agentic_research_journal_conflict:<id>`. Before repair-29 an id match alone was
    accepted (an appended metric edited 0.11 -> 0.89); before repair-31 an id match ignored a competing completion of
    the same dispatch under another id, a legacy completion whose run was renamed was not recognized (a second
    completion was appended), and an edited learning, change list or LLM source was accepted; before repair-32 the
    legacy tuple included the status, so an old completed line whose status was edited to failed was no candidate and
    resume appended a second completion of the same run, seed and time."""
    candidates = [entry for entry in lines if _claims_attempt(entry, line)]
    if not candidates:
        return False
    if len(candidates) == 1 and ar_types.json_identity(candidates[0]) == ar_types.json_identity(line):
        return True
    journal_id = line.get("journal_id")
    label = journal_id if journal_id is not None else f"r{line.get('round')}:{line.get('seed')}"
    raise ar_types.AgenticResearchValidationError(f"agentic_research_journal_conflict:{label}")


def _same(entry: dict[str, object], line: dict[str, object], key: str) -> bool:
    return ar_types.json_identity(entry.get(key)) == ar_types.json_identity(line.get(key))


def _claims_attempt(entry: dict[str, object], line: dict[str, object]) -> bool:
    """Whether journal line `entry` claims the attempt `line` records, by any surviving identity independently:
    - its journal_id; or any line agreeing on the attempt tuple (round, seed, run and completion time, whatever its
      status or id: a retry is a distinct attempt by its own stamp, so a failed-then-scored retry of the same run is
      never a candidate; before repair-33 a line carrying another id was exempt, so a failed competitor with the
      authentic tuple and 0.11 under a different id survived a successful restart beside the authentic line);
    - for a completed line, any completed line of the same round and seed (one decision is one round and each seed
      completes once in it; a finish completes once in its round, whatever seed it records) or of the same run (a
      run completes once).
    So a candidate whose id, run, round, stamp or status alone was changed is still found and compared, never a
    second completion; a genuine retry (another stamp) and another seed of the round (another seed and run) are not
    candidates. A legacy line whose id, stamp and status were all changed has no surviving identity left and is
    unknowable."""
    if line.get("journal_id") is not None and _same(entry, line, "journal_id"):
        return True
    if all(_same(entry, line, key) for key in _LEGACY_LINE_MATCH):
        return True
    if line.get("status") != "completed" or entry.get("status") != "completed":
        return False
    if _same(entry, line, "round") and (
        "finish" in (entry.get("action"), line.get("action")) or _same(entry, line, "seed")
    ):
        return True
    return line.get("run_id") is not None and _same(entry, line, "run_id")


def journal_strict(experiment: ExperimentRecord) -> list[dict[str, object]]:
    """Every journal line, read strictly: a malformed line (a torn write included) is
    `agentic_research_journal_malformed:<lineno>`. Recovery reconciles durable outcomes against this, never against
    the lenient reader that skips what it cannot parse."""
    try:
        return [entry for _, entry in iter_journal_lines(journal_path(experiment), strict=True)]
    except ar_types.JournalLineError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_journal_malformed:{exc.lineno}") from exc


def journal_tail(experiment: ExperimentRecord, *, limit: int) -> list[dict[str, object]]:
    return _journal_entries(journal_path(experiment))[-limit:]


def journal_all(experiment: ExperimentRecord) -> list[dict[str, object]]:
    return _journal_entries(journal_path(experiment))


def journal_has_recorded_run(experiment: ExperimentRecord, config_name: str) -> bool:
    return any(
        entry.get("config") == config_name and entry.get("run_id") and entry.get("status") != "failed"
        for entry in _journal_entries(journal_path(experiment))
    )


def iter_journal_lines(path: Path, *, strict: bool) -> Iterator[tuple[int, dict[str, object]]]:
    """Yield ``(lineno, entry)`` for each non-blank journal line, framed as append_journal writes it: UTF-8 JSON
    objects, each terminated by one newline (bytes split on ``\\n`` only).

    ``strict=False`` is the in-run reader: blank, undecodable, unparseable, duplicate-key and non-dict lines are
    skipped. ``strict=True`` raises ``JournalLineError(lineno)`` on the first such line, and on a final line without
    its newline (a write cut short, or a terminated line whose newline was removed: append_journal refuses to extend
    it, so reconciliation must not accept it either). Before repair-31 the strict reader decoded the whole file (a cut
    multibyte sequence raised a raw codec error), split on every Unicode line break, accepted a duplicated key last-wins
    and accepted an unterminated final object that the next append then refused as torn. Closeout and recovery
    translate the error into their own tokens; the split is deliberate: the loop survives a torn line, the
    distillers and reconciliation do not."""
    if not path.is_file():
        return
    entries = frame_journal(path.read_bytes(), strict=strict)
    yield from entries


def frame_journal(raw: bytes, *, strict: bool) -> list[tuple[int, dict[str, object]]]:
    """The framed journal's ``(lineno, entry)`` pairs (iter_journal_lines' rules), parsed whole before any is
    returned. Strict, the earliest malformed physical line is the one reported: an unterminated final line counts
    only when every earlier line is well formed (before repair-32 a torn tail was reported, and appends refused as
    torn, while an earlier malformed record went unnamed)."""
    raw_lines = raw.split(b"\n")
    tail = raw_lines.pop()  # empty when the journal ends with its newline
    entries: list[tuple[int, dict[str, object]]] = []
    for lineno, line in enumerate([*raw_lines, tail] if tail else raw_lines, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_keys)
        except ValueError as exc:  # UnicodeDecodeError, JSONDecodeError and a duplicate key are all ValueError
            if strict:
                raise ar_types.JournalLineError(lineno) from exc
            continue
        if not isinstance(payload, dict):
            if strict:
                raise ar_types.JournalLineError(lineno)
            continue
        entries.append((lineno, payload))
    if strict and tail:
        raise ar_types.JournalLineError(len(raw_lines) + 1)
    return entries


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """json object_pairs_hook: a duplicated key is malformed, never last-wins."""
    payload = dict(pairs)
    if len(payload) != len(pairs):
        raise ValueError("journal_duplicate_key")
    return payload


def _journal_entries(path: Path) -> list[dict[str, object]]:
    return [entry for _, entry in iter_journal_lines(path, strict=False)]


def write_round_markdown(
    experiment: ExperimentRecord,
    entry: dict[str, object],
    *,
    memo: str | None,
    extra_lines: list[str] | None = None,
) -> None:
    round_label = str(entry.get("round_label"))
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    primary_metric = evaluation.get("primary_metric") if isinstance(evaluation, dict) else None
    metric_field = (
        primary_metric.replace(".", "_") if isinstance(primary_metric, str) else ar_types.PRIMARY_METRIC_FIELD
    )
    lines = [memo.rstrip() if memo and memo.strip() else f"# {round_label} Research State"]
    lines.extend(
        (
            "",
            "---",
            "## Machine Result",
            f"- round: {entry.get('round')}",
            f"- action: {entry.get('action')}",
            f"- status: {entry.get('status')}",
            f"- parent: {_value(entry.get('parent_config'))}",
            f"- config: {_value(entry.get('config'))}",
            f"- run_id: {_value(entry.get('run_id'))}",
            f"- seed: {_value(entry.get('seed'))}",
            f"- {metric_field}: {_value(entry.get('metric'))}",
            f"- champion: {'yes' if entry.get('is_champion') else 'no'}",
            f"- wall: {_value(entry.get('wall_seconds'))}",
        )
    )
    if entry.get("error"):
        lines.append(f"- error: {entry.get('error')}")
    lines.extend(extra_lines or ())
    ar_types.write_text(rounds_dir(experiment) / f"{round_label}.md", "\n".join(lines).rstrip() + "\n")


def write_experiment_markdown(experiment: ExperimentRecord, content: str | None) -> None:
    if not content:
        return
    ar_types.write_text(experiment_markdown_path(experiment), content)


def write_failure_debug(
    *, artifact_dir: Path, round_label: str, prompt: str, error: str, raw_response: str | None = None
) -> None:
    prefix = artifact_dir / f"{round_label}.debug"
    ar_types.write_text(Path(f"{prefix}.prompt.md"), prompt)
    ar_types.write_text(Path(f"{prefix}.error.txt"), error.strip() + "\n")
    if raw_response is not None:
        ar_types.write_text(Path(f"{prefix}.llm_response.txt"), raw_response)


def agentic_dir(experiment: ExperimentRecord) -> Path:
    return experiment.manifest_path.parent / ar_types.AGENTIC_DIRNAME


def rounds_dir(experiment: ExperimentRecord) -> Path:
    return agentic_dir(experiment) / "rounds"


def configs_dir(experiment: ExperimentRecord) -> Path:
    return experiment.manifest_path.parent / "configs"


def round_label(round_number: int) -> str:
    return f"r{round_number:03d}"


def parse_round_label(stem: str) -> int | None:
    """Parse a round-memo stem (``r`` + at least three digits) to its round number, else ``None``."""
    return int(stem[1:]) if _ROUND_LABEL_RE.fullmatch(stem) else None


def state_path(experiment: ExperimentRecord) -> Path:
    return agentic_dir(experiment) / ar_types.STATE_FILENAME


def journal_path(experiment: ExperimentRecord) -> Path:
    return agentic_dir(experiment) / ar_types.JOURNAL_FILENAME


def scout_digest_path(experiment: ExperimentRecord) -> Path:
    """Out-of-band research digest a human-side scout may drop next to the run state."""
    return agentic_dir(experiment) / ar_types.SCOUT_DIGEST_FILENAME


def experiment_markdown_path(experiment: ExperimentRecord) -> Path:
    return experiment.manifest_path.parent / "EXPERIMENT.md"


def program_path(experiment: ExperimentRecord) -> Path:
    """Experiment-local user program; the sole required authoring document for the new workflow."""
    return agentic_dir(experiment) / ar_types.PROGRAM_FILENAME


def read_program_text(experiment: ExperimentRecord) -> str:
    path = program_path(experiment)
    if not path.is_file():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_program_missing:{experiment.experiment_id}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ar_types.AgenticResearchValidationError(f"agentic_research_program_unreadable:{path}") from exc
    if not text.strip():
        raise ar_types.AgenticResearchValidationError(f"agentic_research_program_empty:{experiment.experiment_id}")
    return text


def latest_valid_working_memo(experiment: ExperimentRecord, state: dict[str, object]) -> str | None:
    """Latest agent memo that was accepted; failed rounds without a memo do not replace it."""
    labeled = ar_types.optional_str(state.get("last_valid_memo_round"))
    if labeled is not None:
        path = rounds_dir(experiment) / f"{labeled}.md"
        text = _agent_memo_body(ar_types.read_text(path, limit=ar_types.MAX_CONTEXT_CHARS) or "")
        if text:
            return text
    directory = rounds_dir(experiment)
    candidates = sorted(
        (path for path in directory.glob("r*.md") if parse_round_label(path.stem) is not None),
        key=lambda path: parse_round_label(path.stem) or 0,
        reverse=True,
    )
    for path in candidates:
        text = _agent_memo_body(ar_types.read_text(path, limit=ar_types.MAX_CONTEXT_CHARS) or "")
        if text:
            return text
    return None


def _agent_memo_body(text: str) -> str | None:
    if not text.strip():
        return None
    head, _, _tail = text.partition("\n---\n## Machine Result")
    if head == text:
        head, _, _tail = text.partition("\n## Machine Result")
    body = head.strip()
    if not body:
        return None
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if len(lines) == 1 and lines[0].startswith("#"):
        return None
    if all(line.startswith("#") or line in {"Research state", "Research State"} for line in lines):
        return None
    return body


def latest_round_markdown(experiment: ExperimentRecord) -> str | None:
    directory = rounds_dir(experiment)
    if not directory.is_dir():
        return None
    candidates = [path for path in directory.glob("r*.md") if parse_round_label(path.stem) is not None]
    if not candidates:
        return None
    latest = max(candidates, key=lambda path: parse_round_label(path.stem) or 0)
    return ar_types.read_text(latest, limit=ar_types.MAX_CONTEXT_CHARS)


def _value(value: object) -> str:
    return "none" if value is None else str(value)
