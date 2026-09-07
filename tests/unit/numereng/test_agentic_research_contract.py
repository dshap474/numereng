"""Public contract tests for program-based agentic research.

USAGE:
    .venv/bin/python -m pytest tests/unit/numereng/test_agentic_research_contract.py -q
"""

from __future__ import annotations

import inspect
from dataclasses import fields
from pathlib import Path

import pytest

from numereng.agentic_research import (
    AgenticResearchValidationError,
    ResearchRoundResult,
    ResearchRunResult,
    ResearchStatusResult,
    get_research_status,
    run_research,
)
from numereng.features.experiments import create_experiment

EXPERIMENT_ID = "2026-06-10_contract-exp"


# --------------------------------------------------------------------------- #
# Public surface
# --------------------------------------------------------------------------- #


def test_public_api_signatures_and_result_fields() -> None:
    run_params = inspect.signature(run_research).parameters
    assert list(run_params) == ["store_root", "experiment_id", "max_rounds", "config", "budget_rounds"]
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in run_params.values())
    assert run_params["max_rounds"].default is None

    status_params = inspect.signature(get_research_status).parameters
    assert list(status_params) == ["store_root", "experiment_id"]
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in status_params.values())

    assert {item.name for item in fields(ResearchRunResult)} >= {
        "status",
        "stop_reason",
        "budget_rounds",
        "consumed_rounds",
        "remaining_rounds",
        "recommendation",
    }
    assert {item.name for item in fields(ResearchRoundResult)} >= {"round_number", "status", "run_id"}
    assert {item.name for item in fields(ResearchStatusResult)} >= {
        "status",
        "budget_rounds",
        "consumed_rounds",
        "remaining_rounds",
        "recommendation",
    }


def test_status_synthesizes_blank_state_without_writing(tmp_path: Path) -> None:
    store_root = tmp_path / ".numereng"
    experiment = create_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID, name="Contract")

    status = get_research_status(store_root=store_root, experiment_id=EXPERIMENT_ID)

    assert status.status == "initialized"
    assert status.next_round_number == 1
    assert status.total_rounds_completed == 0
    assert status.budget_rounds is None
    assert not (experiment.manifest_path.parent / "agentic_research" / "state.json").exists()


# --------------------------------------------------------------------------- #
# Retired workflow
# --------------------------------------------------------------------------- #


def test_legacy_experiment_requires_explicit_compatible_identity(tmp_path: Path) -> None:
    store_root = tmp_path / ".numereng"
    create_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID, name="Legacy")

    with pytest.raises(
        AgenticResearchValidationError,
        match="agentic_research_legacy_continuation_requires_program_config_identity",
    ):
        run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
