"""Map saved submission snapshots to allocation research. USAGE: replay_submissions(details, request)."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from numereng.features.allocation import Observation, ReplayConfig, load_allocator, replay

# --------------------------------------------------------------------------- #
# Read-only request and conservative source mapping
# --------------------------------------------------------------------------- #


class AllocationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    models: list[str] = Field(min_length=2, max_length=100)
    allocator: str = Field(default="equal_weight", pattern=r"^[a-z][a-z0-9_]*$", max_length=100)
    metric: Literal["bmc", "mmc20", "corr20", "mmc60", "corr60"] = "bmc"
    regime: Literal["legacy20", "ender60"] = "legacy20"
    upload: Literal["current", "all"] = "current"
    lookback: int = Field(default=20, ge=1, le=1000)
    period: Literal["all", "26", "52", "100"] = "all"
    initial_capital: float = Field(default=100, gt=0, le=1e9)
    round_budget: float = Field(default=1, gt=0, le=1e9)
    parameters: dict[str, Any] = Field(default_factory=dict)
    comparison_allocator: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]*$", max_length=100)
    comparison_parameters: dict[str, Any] = Field(default_factory=dict)


def _time(value: Any, *, resolution: bool = False) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if len(value) == 10:
            return parsed.replace(tzinfo=UTC) + timedelta(days=int(resolution))
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else None
    except ValueError:
        return None


def replay_submissions(details: list[dict[str, Any]], request: AllocationRequest) -> dict[str, Any]:
    horizon = "20" if request.regime == "legacy20" else "60"
    if request.metric != "bmc" and not request.metric.endswith(horizon):
        raise ValueError("Score horizon must match the selected regime")
    if len(set(request.models)) != len(request.models):
        raise ValueError("Duplicate model selection")
    if len(json.dumps([request.parameters, request.comparison_parameters], allow_nan=False)) > 16_384:
        raise ValueError("Strategy parameters are too large")
    if request.comparison_allocator == request.allocator:
        raise ValueError("Choose a different comparison allocator")
    if request.comparison_allocator is None and request.comparison_parameters:
        raise ValueError("Comparison parameters require a comparison allocator")
    snapshots = [_time(d["summary"].get("pulled_at") or d["summary"].get("latest_refresh_at")) for d in details]
    if not snapshots or any(t is None for t in snapshots):
        raise ValueError("Every model needs a dated saved snapshot")
    as_of = min(t for t in snapshots if t is not None)
    observations = []
    undated = 0
    provenance = []
    for detail in details:
        name, summary = detail["model_name"], detail["summary"]
        uploads = detail.get("metadata", {}).get("uploads", [])
        starts = [t for u in uploads if isinstance(u, dict) if (t := _time(u.get("live_started_at"))) is not None]
        start = max(starts) if starts else _time(summary.get("live_started_at") or summary.get("uploaded_at"))
        provenance.append(
            {
                "model": name,
                "upload_id": summary.get("upload_id"),
                "upload_start": start.isoformat() if start else None,
                "pulled_at": summary.get("pulled_at") or summary.get("latest_refresh_at"),
            }
        )
        for row in detail["rounds"]:
            number = row.get("round_number") or row.get("round")
            if not isinstance(number, (int, float)) or not math.isfinite(number) or number != int(number):
                continue
            number = int(number)
            if (number < 1343) != (request.regime == "legacy20"):
                continue
            opened = _time(row.get("open_time") or row.get("open_date"))
            available = _time(row.get("resolve_date"), resolution=True)
            if opened is None or available is None or available <= opened:
                undated += 1
                continue
            if request.upload == "current" and (start is None or opened < start):
                continue
            value = row.get(request.metric)
            resolved = str(row.get("state") or row.get("status") or "").lower() == "resolved"
            score = float(value) if resolved and isinstance(value, (int, float)) and math.isfinite(value) else None
            observations.append(Observation(name, number, opened, available, score))
    last = max((o.round for o in observations if o.score is not None and o.available_at <= as_of), default=0)
    first = 0 if request.period == "all" else max(0, last - int(request.period) + 1)
    config = ReplayConfig(request.lookback, first, request.initial_capital, request.round_budget)

    def run(name: str, parameters: dict[str, Any]) -> dict[str, Any]:
        allocator, source_hash = load_allocator(name)
        result = replay(
            observations, allocator, as_of=as_of, config=config, parameters=parameters, metric=request.metric
        )
        result.update({"allocator": name, "allocator_sha256": source_hash, "parameters": parameters})
        return result

    result = run(request.allocator, request.parameters)
    if request.comparison_allocator:
        comparison = run(request.comparison_allocator, request.comparison_parameters)
        if [p["round"] for p in comparison["points"]] != [p["round"] for p in result["points"]]:
            raise ValueError("Comparison evaluation rounds do not match")
        result["comparison"] = comparison
    source_rows = [
        (o.model, o.round, o.opened_at.isoformat(), o.available_at.isoformat(), o.score)
        for o in sorted(observations, key=lambda o: (o.model, o.round))
    ]
    result.update(
        {
            "undated": undated,
            "input_sha256": hashlib.sha256(json.dumps(source_rows).encode()).hexdigest(),
            "request": request.model_dump(),
            "sources": provenance,
        }
    )
    return result
