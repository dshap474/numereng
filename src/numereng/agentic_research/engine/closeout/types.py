"""Constants, error tokens, and the result model for closeout.

Closeout is one job: build the deterministic evidence bundle, then have the LLM write one decision
memo. This module holds the small shared vocabulary the rest of the subpackage builds on — artifact
filenames, the context and memo size limits, and the stable error tokens (all carrying the
``agentic_research_closeout_`` prefix). Research-memory writes are not Python's job; the
``experiment-finalize`` skill owns them and states its own contract.

USAGE:
    from numereng.agentic_research.engine.closeout import types as ct
    raise ct.CloseoutError(ct.ERR_RUN_ACTIVE)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from numereng.agentic_research.engine import types as ar_types

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
CLOSEOUT_DIRNAME = "closeout"
CLOSEOUT_EVIDENCE_FILENAME = "evidence_summary.json"
CLOSEOUT_MEMO_FILENAME = "EXPERIMENT.closeout.md"
CLOSEOUT_RESPONSE_FILENAME = "finalize_response.md"
# Filename for the one-time sealed holdout scoring record written at closeout.
CLOSEOUT_HOLDOUT_FILENAME = "holdout_result.json"
# Internal recovery record of a completed holdout opening (repair-29): written before the conditional seal, bound
# to the admitted inputs, recipe and runs, `released: false`. Never a published result: holdout_result.json is
# written only after the seal that records this file's digest succeeds.
CLOSEOUT_HOLDOUT_OPENING_FILENAME = "holdout_opening.json"

CLOSEOUT_TIMEOUT_SECONDS = 1800.0
MAX_CLOSEOUT_CONTEXT_CHARS = 240_000
MEMO_REQUIRED_HEADING = "## Verdict"
MEMO_MIN_CHARS = 1_500

# --------------------------------------------------------------------------- #
# Error tokens
# --------------------------------------------------------------------------- #
ERROR_PREFIX = "agentic_research_closeout_"

ERR_NOT_AGENTIC = f"{ERROR_PREFIX}not_agentic"
ERR_NO_ROUNDS = f"{ERROR_PREFIX}no_rounds"
ERR_RUN_ACTIVE = f"{ERROR_PREFIX}run_active"
ERR_EXPERIMENT_ARCHIVED = f"{ERROR_PREFIX}experiment_archived"
ERR_BELIEVED_BEST_UNRESOLVED = f"{ERROR_PREFIX}believed_best_unresolved"
ERR_LEADERBOARD_EMPTY = f"{ERROR_PREFIX}leaderboard_empty"
ERR_HOLDOUT_TAMPERED = f"{ERROR_PREFIX}holdout_frozen_input_tampered"
ERR_HOLDOUT_REUSE = f"{ERROR_PREFIX}holdout_reuse_blocked"
# The finish recorded the recipe it accepted; the recommended name now keys to another recipe (repair-28).
ERR_RECOMMENDATION_CHANGED = f"{ERROR_PREFIX}recommendation_identity_changed"
# The program receipts read before closeout took the experiment's lock differ from those it verified (repair-28).
ERR_PROGRAM_CHANGED = f"{ERROR_PREFIX}program_identity_changed"
# The scientific admission closeout read (boundary.admission_identity: evaluation, holdout, program context, seed
# path; an absent holdout included) changed across its lock, saved scoring, seal or confirmation (repair-29).
ERR_ADMISSION_CHANGED = f"{ERROR_PREFIX}admission_changed"
# The accepted finish's terminal records (state, pending finish, journal finish lines) disagree or are incomplete.
ERR_FINISH_CONFLICT = f"{ERROR_PREFIX}finish_record_conflict"
# A pending outcome's journal row is missing, duplicated or disagrees with the durable pending payload.
ERR_JOURNAL_CONFLICT = f"{ERROR_PREFIX}journal_conflict"
# A first holdout opening whose selected prediction image is not independently attributable: a contributing row binds
# no image its scoring producer recorded (written before repair-33, or no producer record attributed its event).
# Never pinned from the run's current files (repair-33); `:<run>` names the first such run.
ERR_SELECTION_UNVERIFIABLE = f"{ERROR_PREFIX}holdout_selection_unverifiable"


# --------------------------------------------------------------------------- #
# Shared path helpers
# --------------------------------------------------------------------------- #
def closeout_dir(agentic_research_dir: Path) -> Path:
    """The closeout artifact directory of one experiment's agentic-research dir."""
    return agentic_research_dir / CLOSEOUT_DIRNAME


def debug_dir(directory: Path) -> Path:
    """LLM debug artifact directory inside a closeout dir."""
    return directory / "debug"


def memo_path(agentic_research_dir: Path) -> Path:
    """The decision memo closeout writes for one experiment."""
    return closeout_dir(agentic_research_dir) / CLOSEOUT_MEMO_FILENAME


# --------------------------------------------------------------------------- #
# Exceptions and result model
# --------------------------------------------------------------------------- #
class CloseoutError(ar_types.AgenticResearchError):
    """Any closeout failure: gate refusal, corrupt evidence, or an unusable memo."""


@dataclass(frozen=True)
class CloseoutResult:
    experiment_id: str
    evidence_path: Path
    memo_path: Path
    holdout_summary: dict[str, object] | None
