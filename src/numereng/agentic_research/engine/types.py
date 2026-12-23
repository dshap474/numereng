"""Shared research types, constants and small utilities.

USAGE:
    from numereng.agentic_research.engine.types import AgenticResearchValidationError
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Literal, cast

ResearchStatus = Literal["initialized", "running", "interrupted", "stopped", "failed"]
ResearchAction = Literal["baseline", "run", "train", "finish"]
ResearchDecisionAction = Literal["train", "finish"]
StopReason = Literal["agent_finished", "budget_exhausted", "interrupted", "failed"]

AGENT_PROMPT_PATH = Path(__file__).parents[1] / "prompts" / "agent.md"
PROGRAM_FILENAME = "PROGRAM.md"
ALLOWED_PATHS_METADATA_KEY = "agentic_research_allowed_change_paths"

CONTEXT_PLACEHOLDER = "{{CONTEXT_JSON}}"
VALUE_CAPS_METADATA_KEY, BUDGET_ROUNDS_METADATA_KEY = "agentic_research_value_caps", "agentic_research_budget_rounds"
# Dotted config path the trio-seed injection writes to; overridable per experiment because model
# families name their seed param differently (LGBM `random_state`, custom NN models `seed`).
SEED_PATH_METADATA_KEY, DEFAULT_SEED_PATH = "agentic_research_seed_path", "model.params.random_state"
WORKFLOW_VERSION_METADATA_KEY = "agentic_research_workflow_version"
PROGRAM_WORKFLOW_VERSION = 3
BASELINE_CONFIG_METADATA_KEY = "agentic_research_baseline_config"
BASELINE_SOURCE_METADATA_KEY = "agentic_research_baseline_source"
BASELINE_SHA_METADATA_KEY = "agentic_research_baseline_sha256"
PROGRAM_SHA_METADATA_KEY = "agentic_research_program_sha256"
EVALUATION_METADATA_KEY = "agentic_research_evaluation"
EVALUATION_TARGET_METADATA_KEY = "agentic_research_evaluation_target"
MAX_SEEDS_PER_ROUND = 3

AGENTIC_DIRNAME, STATE_FILENAME, JOURNAL_FILENAME = "agentic_research", "state.json", "journal.jsonl"
SCOUT_DIGEST_FILENAME = "SCOUT.md"
STATE_SCHEMA_VERSION = 2
STOP_REASON_AGENT_FINISHED = "agent_finished"
STOP_REASON_BUDGET_EXHAUSTED = "budget_exhausted"
STOP_REASON_INTERRUPTED = "interrupted"
STOP_REASON_FAILED = "failed"

PRIMARY_METRIC, PRIMARY_METRIC_FIELD = "bmc_last_200_eras.mean", "bmc_last_200_eras_mean"
SCORING_STAGE = "post_training_full"
# finite_root_mean_square: a spread of finite values whose exact value lies beyond float range (repair-33).
AGGREGATE_UNREPRESENTABLE = "agentic_research_aggregate_unrepresentable"
RUN_PLAN_FIELDS = ("plan_index", "round", "seed", "target", "horizon", "config_path", "score_stage_default")

REPORT_LIMIT, RECENT_JOURNAL_LIMIT, CONFIG_CONTEXT_RECENT = 25, 12, 40
RECIPE_LEADERBOARD_LIMIT, COVERAGE_VALUE_LIMIT = 15, 12
MAX_CONTEXT_CHARS, CONSECUTIVE_FAILURE_BAIL_THRESHOLD = 12_000, 5
MAX_TOTAL_CONTEXT_CHARS = 96_000
CODEX_TIMEOUT_SECONDS = 600.0


class AgenticResearchError(Exception):
    pass


class AgenticResearchValidationError(AgenticResearchError):
    pass


class AgenticResearchDuplicateCandidate(AgenticResearchValidationError):
    pass


class JournalLineError(AgenticResearchError):
    """One malformed journal line, raised only by the strict journal reader.

    Each strict caller catches this and re-raises its own domain error token, so the line number
    travels without the readers having to share an error vocabulary.
    """

    def __init__(self, lineno: int) -> None:
        super().__init__(f"agentic_research_journal_line_invalid:{lineno}")
        self.lineno = lineno


@dataclass(frozen=True)
class ResearchRoundResult:
    round_number: int
    round_label: str
    action: ResearchAction
    status: str
    config_path: Path | None
    run_id: str | None
    metric_value: float | None
    learning: str
    artifact_dir: Path


@dataclass(frozen=True)
class ResearchStatusResult:
    experiment_id: str
    status: ResearchStatus
    next_round_number: int
    total_rounds_completed: int
    last_checkpoint: str
    last_round_label: str | None
    last_run_id: str | None
    stop_reason: str | None
    champion: dict[str, object] | None
    agentic_research_dir: Path
    budget_rounds: int | None = None
    consumed_rounds: int | None = None
    remaining_rounds: int | None = None
    recommendation: dict[str, object] | None = None


@dataclass(frozen=True)
class ResearchRunResult:
    experiment_id: str
    status: ResearchStatus
    next_round_number: int
    total_rounds_completed: int
    last_checkpoint: str
    stop_reason: str | None
    champion: dict[str, object] | None
    rounds: tuple[ResearchRoundResult, ...]
    interrupted: bool = False
    budget_rounds: int | None = None
    consumed_rounds: int | None = None
    remaining_rounds: int | None = None
    recommendation: dict[str, object] | None = None


@dataclass(frozen=True)
class ResearchChange:
    path: str
    value: object
    reason: str = ""


@dataclass(frozen=True)
class ResearchDecision:
    action: ResearchDecisionAction
    reason: str
    parent_config: str | None
    changes: tuple[ResearchChange, ...]
    seeds: tuple[int, ...] = ()
    memo: str = ""
    candidate_config: str | None = None


@dataclass(frozen=True)
class ResearchLLMResponse:
    decision: ResearchDecision
    round_markdown: str


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def as_int(value: object, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    return default


def as_list(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def optional_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def config_name(value: object) -> str | None:
    """A config filename exactly as given, or None when it is not a non-blank string. Unlike optional_str nothing is
    stripped: `" nn_config.json"` is a different file from `nn_config.json`, so a name is validated for blankness and
    otherwise kept whole through parsing, storage, recovery and materialization."""
    if isinstance(value, str) and value.strip():
        return value
    return None


def required_str(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AgenticResearchValidationError(f"agentic_research_field_missing:{key}")
    return value.strip()


def optional_float(value: object) -> float | None:
    """A finite JSON number as a float, else None: Booleans, non-finite floats and integers beyond float range (JSON
    10**400, which float() cannot represent: before repair-31 the OverflowError escaped) are no number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            typed = float(value)
        except OverflowError:
            return None
        return typed if math.isfinite(typed) else None
    return None


def json_identity(value: object) -> str:
    """Type-sensitive JSON identity (sorted keys): integer 16 and float 16.0, or true and 1, are different values
    here, as they are to every consumer that checks a type (boundary._apply_program_evaluation installs only an
    integer embargo); Python equality calls them equal."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def is_program_marker(value: object) -> bool:
    """Whether a workflow-version value is the producer's marker: exactly the integer PROGRAM_WORKFLOW_VERSION (startup
    writes that int). JSON 3.0 or true equal 3 in Python but are not the marker (before repair-29 3.0 classified a
    record as a program)."""
    return type(value) is int and value == PROGRAM_WORKFLOW_VERSION


def is_finite_number(value: object) -> bool:
    return optional_float(value) is not None


def finite_mean(values: Sequence[float]) -> float:
    """The mean of finite numbers (is_finite_number), always finite: `sum / len` in the given order whenever that is
    finite (every ordinary mean, bit for bit as before), else the correctly rounded mean of the exact sum (Fraction),
    which a mean of finite values never overflows. Before repair-32 two values of 1e308 averaged to Infinity."""
    try:
        mean = sum(values) / len(values)
    except OverflowError:  # an integer sum beyond float range
        mean = math.inf
    if math.isfinite(mean):
        return mean
    return float(sum((Fraction(value) for value in values), Fraction(0)) / len(values))


def finite_root_mean_square(
    pairs: Sequence[tuple[float, float | Fraction]], dof: int, *, plain: Callable[[], float]
) -> float:
    """sqrt(sum((a - b)**2 for a, b in pairs) / dof) of finite numbers, always finite: `plain()` (the caller's
    ordinary expression, its order unchanged) whenever it is finite, else the exact value: the Fraction sum of
    squared deviations over `dof`, its integer square root taken after scaling by a power of four, so any
    representable result is returned (two equal values of 1e308 have deviation 0; +-1e200 have 1.414e200, whose
    squares alone overflow). A result beyond float range is `agentic_research_aggregate_unrepresentable`. Before
    repair-33 the plain expression was published as Infinity or raised a raw OverflowError."""
    try:
        value = plain()
    except OverflowError:
        value = math.inf
    if math.isfinite(value):
        return value
    exact = sum(((Fraction(a) - Fraction(b)) ** 2 for a, b in pairs), Fraction(0)) / dof
    if exact == 0:
        return 0.0
    # sqrt(exact) = isqrt(exact * 4**k) / 2**k with ~66 significant bits in the integer root, rounded once to float.
    k = 66 - (exact.numerator.bit_length() - exact.denominator.bit_length()) // 2
    scaled = exact * Fraction(4) ** k if k >= 0 else exact / Fraction(4) ** -k
    try:
        result = math.ldexp(float(math.isqrt(scaled.numerator // scaled.denominator)), -k)
    except OverflowError as exc:
        raise AgenticResearchValidationError(AGGREGATE_UNREPRESENTABLE) from exc
    if not math.isfinite(result):
        raise AgenticResearchValidationError(AGGREGATE_UNREPRESENTABLE)
    return result


def status_value(value: object) -> ResearchStatus:
    if value in {"initialized", "running", "interrupted", "stopped", "failed"}:
        return cast(ResearchStatus, value)
    return "initialized"


def read_text(path: Path, *, limit: int) -> str | None:
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_text(path: Path, text: str) -> None:
    """Atomic text write (tmp + ``os.replace``), mirroring ``write_json``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def get_dotted(payload: object, dotted_key: str) -> object | None:
    """Walk a dotted key through nested dicts; ``None`` on any miss (no list indexing)."""
    cursor = payload
    for part in dotted_key.split("."):
        if not isinstance(cursor, dict):
            return None
        cursor = cursor.get(part)
    return cursor
