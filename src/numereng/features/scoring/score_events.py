"""A run's scoring events: the copies of its current score, the producer records that attribute each score to the
predictions image it scored, and the scores a later rescore superseded.

A scoring event is one metrics payload, written by its producer (training's pipeline, or score_run) to three copies:
`metrics.json`, `results.json` `metrics` and `run.json` `metrics_summary`. The copies of one event are identical, so
the current event is established only when every surviving copy is the same payload (current_event); a disagreement
(a partial rescore write, an edited or nulled copy) is `run_metrics_inconsistent`, never resolved by trusting one file.
Its identity is the SHA-256 of the payload's type-sensitive JSON (event_digest).

The run's event log (`scoring_history.jsonl`, append-only, oldest first) holds two kinds of line:
- a producer record (repair-33), appended by the producer under the run lock after it has validated every surviving
  copy and the log, and before it rewrites any copy (prepare_event, record_event): the payload, the predictions image
  the scorer consumed (`predictions`: exactly {sha256, size_bytes}, the scorer's own provenance normalized by
  prediction_pin; null when the scorer reported none), the image each carried-forward top-level key was originally
  scored from (`carried`: a stage that keeps older metrics, e.g. an FNC-only rescore, attributes them to their own
  producer, not to the latest image), and the digests the copies held when the write began (`replaces`), the write
  intent an interrupted rewrite is reconciled against;
- a superseded event (repair-32): a payload a rescore replaced that no producer record carries (scored before
  repair-33), kept so a claim recorded from it stays checkable.
Equal metrics are one event (one digest) but may be several records with different images: the record, not the
digest, attributes an image (attributions), so a selection bound to one image is never satisfied by another image
whose search metrics happen to be equal.

One finite-number rule (objective_value): an objective present in an event must be a finite JSON number, never a
Boolean (`true` is not 1.0), null, a string or a non-finite value; a present container that is not an object on the
objective's path is invalid too (`run_metric_invalid`); a genuinely missing key is explicit absence (ABSENT).

Scope: the log is append-only under cooperating writers (training and score_run hold the run lock); it is not
fsynced and a raw writer can still edit any file. A disagreement between copies that the last record's write intent
does not explain authenticates neither side and is refused before anything is written.

USAGE:
    event = current_event(run_dir)            # ScoreEvent | None (no copy survives); ScoreEventError on conflict
    value = objective_value(event.metrics, "bmc_last_200_eras.mean")  # float | ABSENT; ScoreEventError if invalid
    current, logged = run_events(run_dir)     # current (None mid-transition) and every logged event, oldest first
    pins = attributions(run_dir, event.sha256, "bmc_last_200_eras.mean")  # images the producers scored it from
    state = prepare_event(run_dir)            # producer: validate before any artifact is written
    record_event(state, metrics=payload, predictions=pin, carried={"bmc"})  # then rewrite the copies
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

# --------------------------------------------------------------------------- #
# Events, records and identities
# --------------------------------------------------------------------------- #

HISTORY_FILENAME = "scoring_history.jsonl"
_SUPERSEDED_KEYS = frozenset({"metrics", "sha256", "superseded_at"})
_RECORD_KEYS = frozenset({"metrics", "sha256", "predictions", "carried", "replaces", "recorded_at"})
_PIN_KEYS = frozenset({"sha256", "size_bytes"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COPIES = (("metrics.json", None), ("results.json", "metrics"), ("run.json", "metrics_summary"))
ABSENT = object()  # objective_value: the event records no value at the objective


class ScoreEventError(ValueError):
    """A run's scoring evidence is present but unusable: a malformed copy or log line (`run_metrics`), copies of the
    current event that disagree beyond an explained interrupted write (`run_metrics_inconsistent`) or an objective
    that is not a finite number (`run_metric_invalid`)."""


@dataclass(frozen=True)
class ScoreEvent:
    """One scoring event: its metrics payload and that payload's identity (event_digest)."""

    metrics: dict[str, object]
    sha256: str


@dataclass(frozen=True)
class ScoreRecord:
    """A producer's record of one scoring operation: the event it wrote, the predictions image it scored (None when
    the scorer reported none), the producer image of each carried-forward top-level key (None: unattributed) and the
    digests the copies held when its write began."""

    event: ScoreEvent
    predictions: dict[str, object] | None
    carried: dict[str, dict[str, object] | None]
    replaces: tuple[str, ...]

    def pin_for(self, objective: str) -> dict[str, object] | None:
        """The image the value at `objective` was scored from: a carried top-level key's own producer image, else
        this record's."""
        top = objective.split(".", 1)[0]
        return self.carried[top] if top in self.carried else self.predictions


def event_digest(metrics: dict[str, object]) -> str:
    """The identity of one metrics payload: SHA-256 of its type-sensitive JSON (sorted keys)."""
    encoded = json.dumps(metrics, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def objective_value(metrics: dict[str, object], objective: str) -> float | object:
    """The event's value at the dotted `objective`: a finite float, ABSENT when a key on the path is genuinely
    missing from an object, else ScoreEventError(`run_metric_invalid`) for a present Boolean, null, string,
    non-finite or unrepresentable value, or a present non-object (null, list, Boolean, number) where the path
    continues. Before repair-33 a null, list or Boolean parent read as absence, so deferred scoring overwrote it."""
    cursor: object = metrics
    for part in objective.split("."):
        if not isinstance(cursor, dict):
            raise ScoreEventError("run_metric_invalid")
        if part not in cursor:
            return ABSENT
        cursor = cursor[part]
    if isinstance(cursor, bool) or not isinstance(cursor, (int, float)):
        raise ScoreEventError("run_metric_invalid")
    try:
        value = float(cursor)
    except OverflowError as exc:
        raise ScoreEventError("run_metric_invalid") from exc
    if not math.isfinite(value):
        raise ScoreEventError("run_metric_invalid")
    return value


def is_pin(value: object) -> bool:
    """Whether `value` is exactly a predictions image identity: {sha256: 64 lowercase hex, size_bytes: non-negative
    int (never a Boolean)}."""
    return (
        isinstance(value, dict)
        and set(value) == _PIN_KEYS
        and isinstance(value["sha256"], str)
        and _SHA256.fullmatch(value["sha256"]) is not None
        and type(value["size_bytes"]) is int
        and value["size_bytes"] >= 0
    )


def prediction_pin(source: object) -> dict[str, object] | None:
    """A scorer's provenance fingerprint of a source as an image identity {sha256, size_bytes}, None when it is not
    one. Classic writes the byte count as `size_bytes`, the Unity adapter's pinned sources as `bytes` (their external
    formats are kept); either spelling is read, both present must agree, and each must be a non-negative int (never a
    Boolean); the digest is exactly 64 lowercase hex. Before repair-33 only `size_bytes` was read, so a genuine Unity
    image never matched its own pin."""
    if not isinstance(source, dict):
        return None
    digest = source.get("sha256")
    sizes = [source[key] for key in ("size_bytes", "bytes") if key in source]
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None or not sizes:
        return None
    if any(type(size) is not int or size < 0 for size in sizes) or len(set(sizes)) != 1:
        return None
    return {"sha256": digest, "size_bytes": sizes[0]}


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #


def surviving_copies(run_dir: Path) -> list[dict[str, object]]:
    """The surviving copies of the run's current scoring event, in producer write order: metrics.json, results.json
    `metrics`, run.json `metrics_summary`. An absent file, or an absent or null key, is no copy; an unreadable file or
    a present non-object copy is ScoreEventError(`run_metrics`)."""
    copies: list[dict[str, object]] = []
    for name, key in _COPIES:
        path = run_dir / name
        if not os.path.lexists(path):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ScoreEventError("run_metrics") from exc
        if key is not None:
            if not isinstance(payload, dict):
                raise ScoreEventError("run_metrics")
            payload = payload.get(key)
            if payload is None:
                continue
        if not isinstance(payload, dict):
            raise ScoreEventError("run_metrics")
        copies.append(payload)
    return copies


def current_event(run_dir: Path) -> ScoreEvent | None:
    """The run's current scoring event: None when no copy survives, the shared payload when every surviving copy is
    the same payload, else ScoreEventError(`run_metrics_inconsistent`)."""
    copies = surviving_copies(run_dir)
    if not copies:
        return None
    digests = {event_digest(copy) for copy in copies}
    if len(digests) != 1:
        raise ScoreEventError("run_metrics_inconsistent")
    return ScoreEvent(copies[0], digests.pop())


def history(run_dir: Path) -> list[ScoreEvent | ScoreRecord]:
    """The run's event log, oldest first, read strictly: every line newline-terminated JSON with exactly the keys of
    a superseded event or a producer record, a payload hashing to its digest and (records) typed images and write
    intent, else ScoreEventError(`run_metrics`)."""
    path = run_dir / HISTORY_FILENAME
    if not os.path.lexists(path):
        return []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ScoreEventError("run_metrics") from exc
    if raw and not raw.endswith(b"\n"):
        raise ScoreEventError("run_metrics")
    return [_history_line(line) for line in (raw.split(b"\n")[:-1] if raw else [])]


def _history_line(line: bytes) -> ScoreEvent | ScoreRecord:
    try:
        record = json.loads(line.decode("utf-8"), object_pairs_hook=_unique_keys)
    except (UnicodeError, ValueError) as exc:
        raise ScoreEventError("run_metrics") from exc
    keys = set(record) if isinstance(record, dict) else set()
    if keys not in (_SUPERSEDED_KEYS, _RECORD_KEYS) or not isinstance(record["metrics"], dict):
        raise ScoreEventError("run_metrics")
    if record["sha256"] != event_digest(record["metrics"]):
        raise ScoreEventError("run_metrics")
    event = ScoreEvent(record["metrics"], record["sha256"])
    if keys == _SUPERSEDED_KEYS:
        if not isinstance(record["superseded_at"], str):
            raise ScoreEventError("run_metrics")
        return event
    predictions, carried, replaces = record["predictions"], record["carried"], record["replaces"]
    if (
        not (predictions is None or is_pin(predictions))
        or not isinstance(carried, dict)
        or not all(isinstance(key, str) and (pin is None or is_pin(pin)) for key, pin in carried.items())
        or not isinstance(replaces, list)
        or not all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in replaces)
        or replaces != sorted(set(replaces))
        or not isinstance(record["recorded_at"], str)
    ):
        raise ScoreEventError("run_metrics")
    return ScoreRecord(event, predictions, carried, tuple(replaces))


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    payload = dict(pairs)
    if len(payload) != len(pairs):
        raise ValueError("score_history_duplicate_key")
    return payload


def _event_of(entry: ScoreEvent | ScoreRecord) -> ScoreEvent:
    return entry.event if isinstance(entry, ScoreRecord) else entry


def superseded_events(run_dir: Path) -> list[ScoreEvent]:
    """Every logged event (producer records and superseded events), oldest first (history, strict)."""
    return [_event_of(entry) for entry in history(run_dir)]


def records(run_dir: Path) -> list[ScoreRecord]:
    """The producer records of the run's log, oldest first (history, strict)."""
    return [entry for entry in history(run_dir) if isinstance(entry, ScoreRecord)]


def _explained(digests: Iterable[str], logged: list[ScoreEvent | ScoreRecord]) -> bool:
    """Whether disagreeing copies are an interrupted producer write: every copy holds the last record's event or one
    the record's write intent says the copies held when it began."""
    last = next((entry for entry in reversed(logged) if isinstance(entry, ScoreRecord)), None)
    return last is not None and set(digests) <= {last.event.sha256, *last.replaces}


def run_events(run_dir: Path) -> tuple[ScoreEvent | None, list[ScoreEvent]]:
    """(current event, every logged event oldest first). Copies that disagree only as an interrupted producer write
    leave the current event unestablished (None) while every side of the transition is a logged event; any other
    disagreement is `run_metrics_inconsistent`."""
    logged = history(run_dir)
    copies = surviving_copies(run_dir)
    digests = [event_digest(copy) for copy in copies]
    events = [_event_of(entry) for entry in logged]
    if len(set(digests)) > 1:
        if not _explained(digests, logged):
            raise ScoreEventError("run_metrics_inconsistent")
        return None, events
    return (ScoreEvent(copies[0], digests[0]) if copies else None), events


def attributions(run_dir: Path, sha256: str, objective: str) -> list[dict[str, object] | None]:
    """The image each producer record of event `sha256` attributes the value at `objective` to, oldest first (None:
    unattributed). Empty when no record carries the event (scored before repair-33, or the log is gone)."""
    return [record.pin_for(objective) for record in records(run_dir) if record.event.sha256 == sha256]


def current_attribution(run_dir: Path, event: ScoreEvent, objective: str) -> dict[str, object] | None:
    """The image the producer that last wrote the current `event` scored `objective` from: the latest record of that
    event (its copies are that record's write), None when no record carries it."""
    found = attributions(run_dir, event.sha256, objective)
    return found[-1] if found else None


# --------------------------------------------------------------------------- #
# Producer: validate, then record the write intent, then rewrite the copies
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EventState:
    """What a producer found before writing (prepare_event): the distinct copy digests in write order, the payload a
    stage builds on (`base`: the current event, or the first surviving copy of an explained interrupted write) and
    the strict log."""

    run_dir: Path
    digests: tuple[str, ...]
    base: dict[str, object] | None
    logged: tuple[ScoreEvent | ScoreRecord, ...]


def prepare_event(run_dir: Path) -> EventState:
    """A producer's validation before it writes any scoring artifact: the log read strictly and every surviving copy
    read strictly (`run_metrics`), and copies that disagree only as the last record's interrupted write, else
    `run_metrics_inconsistent`. Nothing is written. Before repair-33 a copy or log that could not be read was treated
    as absent and every distinct copy was archived as an event after the artifacts were already being rewritten: a
    contradicted 0.91 in one copy became history, and an unreadable copy lost the genuine payload two copies kept."""
    logged = history(run_dir)
    copies = surviving_copies(run_dir)
    digests = list(dict.fromkeys(event_digest(copy) for copy in copies))
    if len(digests) > 1 and not _explained(digests, logged):
        raise ScoreEventError("run_metrics_inconsistent")
    return EventState(run_dir, tuple(digests), copies[0] if copies else None, tuple(logged))


def record_event(
    state: EventState,
    *,
    metrics: dict[str, object],
    predictions: dict[str, object] | None,
    carried: Iterable[str] = (),
) -> ScoreRecord:
    """Append the producer's write intent for `metrics` before any copy is rewritten: the current event first as a
    superseded event when no log line carries it (scored before repair-33), then this record. `predictions` is the
    image the scorer consumed (prediction_pin); each `carried` top-level key keeps the image its own producer
    recorded for it in the base event's latest record (None when no record attributes it)."""
    previous = None
    if state.base is not None:
        base_digest = event_digest(state.base)
        previous = next(
            (
                entry
                for entry in reversed(state.logged)
                if isinstance(entry, ScoreRecord) and entry.event.sha256 == base_digest
            ),
            None,
        )
    carried_pins = {key: (previous.pin_for(key) if previous is not None else None) for key in sorted(set(carried))}
    stamp = datetime.now(UTC).isoformat()
    logged = {_event_of(entry).sha256 for entry in state.logged}
    lines: list[dict[str, object]] = []
    if len(state.digests) == 1 and state.digests[0] not in logged and state.base is not None:
        lines.append({"metrics": state.base, "sha256": state.digests[0], "superseded_at": stamp})
    digest = event_digest(metrics)
    if predictions is not None and not is_pin(predictions):
        raise ScoreEventError("run_metrics")
    record = {
        "metrics": metrics,
        "sha256": digest,
        "predictions": predictions,
        "carried": carried_pins,
        "replaces": sorted(set(state.digests)),
        "recorded_at": stamp,
    }
    lines.append(record)
    path = state.run_dir / HISTORY_FILENAME
    with path.open("ab+") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() > 0:  # the log prepare_event read strictly; a torn tail since then is never extended
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                raise ScoreEventError("run_metrics")
            handle.seek(0, os.SEEK_END)
        handle.write(b"".join((json.dumps(line, sort_keys=True, default=str) + "\n").encode("utf-8") for line in lines))
    return ScoreRecord(ScoreEvent(metrics, digest), predictions, carried_pins, tuple(record["replaces"]))


__all__ = [
    "ABSENT",
    "HISTORY_FILENAME",
    "EventState",
    "ScoreEvent",
    "ScoreEventError",
    "ScoreRecord",
    "attributions",
    "current_attribution",
    "current_event",
    "event_digest",
    "history",
    "is_pin",
    "objective_value",
    "prediction_pin",
    "prepare_event",
    "record_event",
    "records",
    "run_events",
    "superseded_events",
    "surviving_copies",
]
