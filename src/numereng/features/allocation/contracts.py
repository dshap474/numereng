"""Immutable inputs for allocation research. USAGE: allocate(AllocationContext(...))."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

# --------------------------------------------------------------------------- #
# Observations, decisions and strategy contract
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Observation:
    """One model/round outcome; score is None until finalized for this horizon."""

    model: str
    round: int
    opened_at: datetime
    available_at: datetime
    score: float | None


@dataclass(frozen=True)
class Position:
    """Paper principal committed to one round until its scheduled resolution."""

    model: str
    round: int
    amount: float
    releases_at: datetime


@dataclass(frozen=True)
class AllocationContext:
    """Only history available before the decision; no future outcomes."""

    decision_at: datetime
    history: Mapping[str, tuple[Observation, ...]]
    previous_weights: Mapping[str, float]
    idle_capital: float
    positions: tuple[Position, ...]
    parameters: Mapping[str, Any]
    metric: str | None = None


Allocator = Callable[[AllocationContext], Mapping[str, float]]


@dataclass(frozen=True)
class ReplayConfig:
    """Capital is paper principal; score sums are not payout or return estimates."""

    lookback: int = 20
    from_round: int = 0
    initial_capital: float = 100.0
    round_budget: float = 1.0
