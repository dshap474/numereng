"""Shared weekly allocation replay. USAGE: replay(observations, allocator, as_of=timestamp)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from numbers import Real
from types import MappingProxyType
from typing import Any

from numereng.features.allocation.contracts import AllocationContext, Allocator, Observation, Position, ReplayConfig
from numereng.features.allocation.equal import allocate as equal_weight

# --------------------------------------------------------------------------- #
# Validation and principal accounting
# --------------------------------------------------------------------------- #


def _aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _weights(raw: Mapping[str, float], eligible: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError("Allocator must return a mapping of eligible model names to weights")
    result = {}
    for name, weight in raw.items():
        if name not in eligible or isinstance(weight, bool) or not isinstance(weight, Real):
            raise ValueError("Allocator returned an unknown model or nonnumeric weight")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Allocator weights must be finite and nonnegative")
        result[name] = float(weight)
    if sum(result.values()) > 1 + 1e-12:
        raise ValueError("Allocator weights must sum to at most one; the remainder stays in cash")
    return result


class _Book:
    def __init__(self, capital: float) -> None:
        self.capital = capital
        self.positions: list[Position] = []

    def release(self, time: datetime) -> None:
        self.positions = [p for p in self.positions if p.releases_at > time]

    @property
    def idle(self) -> float:
        return max(0.0, self.capital - sum(p.amount for p in self.positions))

    def fund(self, weights: dict[str, float], round_number: int, release: datetime, budget: float) -> float:
        total = sum(weights.values())
        funded = min(budget, self.idle / total) if total else budget
        self.positions.extend(
            Position(name, round_number, funded * weight, release) for name, weight in weights.items() if weight > 0
        )
        return funded / budget

    def snapshot(self) -> dict[str, float | int]:
        return {"idle": self.idle, "locked": sum(p.amount for p in self.positions), "positions": len(self.positions)}


# --------------------------------------------------------------------------- #
# Replay entry point (no submission or staking side effects)
# --------------------------------------------------------------------------- #


def replay(
    observations: Sequence[Observation],
    allocator: Allocator = equal_weight,
    *,
    as_of: datetime,
    config: ReplayConfig = ReplayConfig(),
    parameters: Mapping[str, Any] | None = None,
    metric: str | None = None,
) -> dict[str, Any]:
    """Monday UTC decisions, shared outcome coverage and cash-aware weighted score sums.

    Each opened round reserves principal until resolution; it earns no simulated
    payout. Evaluation begins at from_round with fresh capital and no positions.
    """
    if not _aware(as_of):
        raise ValueError("as_of must have a timezone")
    if not isinstance(config.lookback, int) or not 1 <= config.lookback <= 1000 or config.from_round < 0:
        raise ValueError("Invalid lookback or starting round")
    if any(not math.isfinite(x) or x <= 0 for x in (config.initial_capital, config.round_budget)):
        raise ValueError("Capital and round budget must be finite and positive")
    by_model: dict[str, dict[int, Observation]] = {}
    schedule: dict[int, tuple[datetime, datetime]] = {}
    for item in observations:
        if not _aware(item.opened_at) or not _aware(item.available_at) or item.available_at <= item.opened_at:
            raise ValueError("Observations need timezone-aware opening and later availability")
        if item.score is not None and not math.isfinite(item.score):
            raise ValueError("Scores must be finite or None")
        if item.opened_at > as_of:
            continue
        model = by_model.setdefault(item.model, {})
        if item.round in model:
            raise ValueError("Duplicate model/round observation")
        model[item.round] = item
        timing = (item.opened_at, item.available_at)
        if item.round in schedule and schedule[item.round] != timing:
            raise ValueError(f"Conflicting timing for round {item.round}")
        schedule[item.round] = timing
    weeks: dict[datetime, list[int]] = {}
    for number, (opened, _) in sorted(schedule.items(), key=lambda entry: entry[1][0]):
        if number >= config.from_round:
            day = opened.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
            monday = day - timedelta(days=day.weekday())
            weeks.setdefault(monday, []).append(number)
    strategy_book, equal_book = _Book(config.initial_capital), _Book(config.initial_capital)
    previous: dict[str, float] | None = None
    points: list[dict[str, Any]] = []
    allocations: list[dict[str, Any]] = []
    strategy_total = equal_total = 0.0
    skipped = 0
    for decision, target_rounds in sorted(weeks.items()):
        strategy_book.release(decision)
        equal_book.release(decision)
        history = {}
        for name, rows in sorted(by_model.items()):
            known = sorted(
                (
                    row
                    for row in rows.values()
                    if row.score is not None and row.available_at < decision and row.opened_at < decision
                ),
                key=lambda row: row.round,
            )
            if len(known) >= config.lookback:
                history[name] = tuple(known[-config.lookback :])
        if len(history) < 2:
            skipped += len(target_rounds)
            continue
        context = AllocationContext(
            decision,
            MappingProxyType(history),
            MappingProxyType(previous or {}),
            strategy_book.idle,
            tuple(strategy_book.positions),
            MappingProxyType(deepcopy(dict(parameters or {}))),
            metric,
        )
        try:
            weights = _weights(allocator(context), history)
        except Exception as exc:
            raise ValueError(f"Allocator failed for {decision.date()}: {exc}") from exc
        equal = equal_weight(replace(context, parameters=MappingProxyType({})))
        names = set(weights) | set(previous or {})
        turnover = (
            None
            if previous is None
            else (
                sum(abs(weights.get(n, 0) - previous.get(n, 0)) for n in names)
                + abs(sum(weights.values()) - sum(previous.values()))
            )
            / 2
        )
        allocation: dict[str, Any] = {
            "week": decision.date().isoformat(),
            "turnover": turnover,
            "evaluated": 0,
            "skipped": 0,
            "weights": [
                {
                    "name": n,
                    "signal": sum(row.score or 0 for row in rows) / len(rows),
                    "equal": equal[n],
                    "strategy": weights.get(n, 0),
                }
                for n, rows in history.items()
            ],
        }
        for number in target_rounds:
            opened, available = schedule[number]
            strategy_book.release(opened)
            equal_book.release(opened)
            strategy_scale = strategy_book.fund(weights, number, available, config.round_budget)
            equal_scale = equal_book.fund(dict(equal), number, available, config.round_budget)
            outcomes = [by_model[n].get(number) for n in history]
            if any(row is None or row.score is None or row.available_at > as_of for row in outcomes):
                skipped += 1
                allocation["skipped"] += 1
                continue
            scores = {row.model: row.score for row in outcomes if row is not None and row.score is not None}
            a = sum(scores[n] * equal[n] for n in history) * equal_scale
            b = sum(scores[n] * weights.get(n, 0) for n in history) * strategy_scale
            equal_total += a
            strategy_total += b
            allocation["evaluated"] += 1
            points.append(
                {
                    "round": number,
                    "week": allocation["week"],
                    "equal": a,
                    "strategy": b,
                    "equalTotal": equal_total,
                    "strategyTotal": strategy_total,
                }
            )
        allocation["capital"] = {"equal": equal_book.snapshot(), "strategy": strategy_book.snapshot()}
        allocations.append(allocation)
        previous = weights
    strategy_book.release(as_of)
    equal_book.release(as_of)
    return {
        "points": points,
        "weeks": allocations,
        "skipped": skipped,
        "equalTotal": equal_total,
        "strategyTotal": strategy_total,
        "as_of": as_of.isoformat(),
        "config": asdict(config),
        "metric": metric,
        "capital": {"equal": equal_book.snapshot(), "strategy": strategy_book.snapshot()},
    }
