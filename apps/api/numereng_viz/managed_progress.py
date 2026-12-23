"""Read job-local progress, or estimate it from a legacy queue receipt and bounded log tail."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from numereng_viz.store_adapter import _read_json_dict

_MARKER = re.compile(r"^\[progress\]\s*([+-]?\d+(?:\.\d+)?)\s*%\s*\|\s*(.+)$", re.I)
_QUEUE = re.compile(r"^\[queue\]\s+(START|END)\s+(.+)", re.I)
_FOLD = re.compile(r"\bF(?:old\s*)?(\d{1,3})(?:\s*/\s*(\d{1,3}))?(?![a-z0-9])", re.I)
_COUNT = re.compile(r"(?<![\w./-])(\d{1,9})\s*/\s*(\d{1,9})(?![\w./-])(?:\s+(dates|steps|batches|epochs))?", re.I)
_FNC = re.compile(r"\[fnc/exp\].*?\bcomputed\b.*?\bcols\s*x\s*(\d{1,6}) dates", re.I)
_DATED_STEP = re.compile(r"^([a-z][a-z ]{1,32}) (\d{4}-\d{2}-\d{2})(?:\s|$)", re.I)
_ACTION = re.compile(r"\b(fit|training|scoring|controls|calibrating|predicting|projected|scored)\b", re.I)
_VERSION = re.compile(r"^v(\d)(\d{2,}[a-z]?)\b", re.I)


@dataclass(frozen=True)
class Progress:
    percent: float
    label: str
    stage: str
    fold: int | None
    mode: str


def _progress(percent: float, label: str, mode: str) -> Progress:
    label = " ".join(label.split())[:120]
    folds = _FOLD.findall(label)
    parts = [part.strip() for part in label.split("·")]
    stage = next((part for part in reversed(parts) if part and not _COUNT.fullmatch(part)), "training")
    fold = int(folds[-1][0]) if folds else None
    return Progress(round(max(0.0, min(99.0, percent)), 3), label, stage, fold, mode)


def explicit_progress(sidecar: dict[str, Any], lines: list[str]) -> Progress | None:
    value, label = sidecar.get("progress_percent"), sidecar.get("progress_label")
    if type(value) in (float, int) and isinstance(label, str) and label.strip():
        if isinstance(value, int) or math.isfinite(value):
            return _progress(value, label, "exact")
    for line in reversed(lines):
        if (match := _MARKER.fullmatch(line)) and math.isfinite(percent := float(match[1])):
            return _progress(percent, match[2], "exact")
    return None


def queue_receipt(store_root: Path, job_dir: Path) -> dict[str, Any]:
    # Match the immutable job identity, never a command substring or the newest receipt.
    campaign = store_root / "cache/campaign"
    for path in (job_dir / "queue.json", job_dir / "queue_receipt.json", *campaign.glob("*receipt.json")):
        receipt = _read_json_dict(path)
        if receipt.get("job_id") == job_dir.name and isinstance(receipt.get("tracks"), dict):
            return receipt
    return {}


def _phase_name(raw: str) -> str:
    name = raw.replace("_", " ")
    return _VERSION.sub(r"V\1-\2", name).replace(" tier0", " · Tier 0")


def _work(lines: list[str]) -> tuple[float, str]:
    """Prefer a real denominator. Legacy weekly inner loops use five 52-date folds."""
    fold_label = action = ""
    index = total = 1
    fraction = 0.0
    detail = ""
    fnc_dates = 0
    for line in lines:
        if match := _FNC.search(line):
            dates = int(match[1])
            first = fnc_dates // 52 + 1
            fnc_dates += dates
            if dates and dates % 52 == 0 and fnc_dates <= 260:
                last = fnc_dates // 52
                span = f"F{first}–F{last}" if first != last else f"F{first}"
                fraction, detail = fnc_dates / 260, f"{span} FNC/Exp"
            else:
                detail = f"FNC/Exp · {dates} dates"
            continue
        fold = _FOLD.search(line)
        if fold:
            if not 0 < int(fold[1]) <= int(fold[2] or 5):
                continue
            index, total = int(fold[1]), int(fold[2] or 5)
            fold_label = f"Fold {index}/{total}"
            fraction = (index - 1) / total
            action = ""
            line = line[: fold.start()] + line[fold.end() :]
        count = _COUNT.search(line)
        if not fold and not count:
            continue
        if phase := _ACTION.search(line):
            action = phase[1].capitalize()
        counter = ""
        if count and 0 <= (done := int(count[1])) <= (size := int(count[2])) and size:
            fraction = (index - 1 + done / size) / total
            counter = f"{done}/{size}" + (f" {count[3]}" if count[3] else "")
        if fold or counter:
            detail = " · ".join(filter(None, (fold_label, action, counter)))
    return fraction, detail


def estimate_progress(lines: list[str], receipt: dict[str, Any]) -> Progress | None:
    """Estimate equal shares per track, restricting counters to the current queue phase."""
    tracks = list(receipt.get("tracks", {}).values())
    if not all(isinstance(t, dict) for t in tracks):
        tracks = []
    completed = sum(t.get("status") in ("complete", "failed", "skipped") for t in tracks)
    active = next((t for t in tracks if t.get("status") == "running"), {})
    phases = active.get("phases")
    if not isinstance(phases, list) or not all(isinstance(p, dict) for p in phases):
        phases = []
    current = next((p for p in phases if p.get("status") == "running"), phases[-1] if phases else {})
    phase = str(current.get("label") or "")
    # Some queues predeclare every phase. Append-only receipts have no phase denominator.
    phase_total = active.get("phase_count") or (len(phases) if any(p.get("status") == "queued" for p in phases) else 0)
    phase_index = phases.index(current) if phases else 0
    prefix = ""
    offset, total = 0, 1
    if tracks:
        offset, total = completed, len(tracks)
        prefix = f"Track {min(completed + 1, total)}/{total}"
    ended = False
    for i in range(len(lines) - 1, -1, -1):
        if not (boundary := _QUEUE.match(lines[i])):
            continue
        name = boundary[2]
        count = _COUNT.search(name)
        if count:
            name = (name[: count.start()] + name[count.end() :]).strip(" []·|")
        token = name.split()[0] if name else ""
        if not tracks:
            phase_index = sum(line.lower().startswith("[queue] end ") for line in lines[:i])
        lines = lines[i + 1 :] if not phase or token == phase else []
        if phase and phase != token:
            break
        phase = token
        ended = boundary[1].lower() == "end"
        if count and 1 <= int(count[1]) <= int(count[2]):
            phase_index, phase_total = int(count[1]) - 1, int(count[2])
        if ended:
            lines = []
            phase += " finished"
        break
    fraction, detail = _work(lines)
    if not detail and (prefix or phase):
        # Dated checkpoints convey the current activity even without a denominator.
        for line in reversed(lines):
            if checkpoint := _DATED_STEP.match(line):
                detail = f"{checkpoint[1].capitalize()} · {checkpoint[2]}"
                break
    if not (prefix or phase or detail):
        return None
    position = ""
    if type(phase_total) is int and phase_total > phase_index:
        fraction = (phase_index + (1 if ended else fraction)) / phase_total
        position = f"Phase {phase_index + 1}/{phase_total}"
    elif phase_index and not tracks:
        position = f"Phase {phase_index + 1}"
    label = " · ".join(filter(None, (prefix, position, _phase_name(phase), detail)))
    return _progress(100 * (offset + fraction) / total, label, "estimated")
