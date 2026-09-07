"""Tests for the literal experiment-local research program and prompt composition.

USAGE:
    .venv/bin/python -m pytest tests/unit/numereng/test_agentic_research_strategy_resolution.py -q
"""

from __future__ import annotations

from pathlib import Path

import pytest

from numereng.agentic_research.engine import llm, memory
from numereng.agentic_research.engine import types as ar_types
from numereng.features.experiments import create_experiment, get_experiment

EXPERIMENT_ID = "2026-07-05_program-resolution"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _experiment(tmp_path: Path):
    store_root = tmp_path / ".numereng"
    create_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID, name="Resolution")
    return get_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID)


# --------------------------------------------------------------------------- #
# Literal program
# --------------------------------------------------------------------------- #


def test_program_is_required_and_read_literally(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    with pytest.raises(ar_types.AgenticResearchValidationError, match="agentic_research_program_missing"):
        memory.read_program_text(experiment)

    program = "Explore {{TARGET}} exactly as written; do not substitute it."
    path = memory.agentic_dir(experiment) / ar_types.PROGRAM_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(program, encoding="utf-8")

    assert memory.read_program_text(experiment) == program


def test_empty_program_is_rejected(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    path = memory.agentic_dir(experiment) / ar_types.PROGRAM_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\t", encoding="utf-8")

    with pytest.raises(ar_types.AgenticResearchValidationError, match="agentic_research_program_empty"):
        memory.read_program_text(experiment)


# --------------------------------------------------------------------------- #
# Composition
# --------------------------------------------------------------------------- #


def test_render_program_prompt_includes_each_input_once() -> None:
    program = "Explore all available targets and feature sets using this NN."
    prompt = llm.render_program_prompt(
        {"champion": "r007"},
        program_text=program,
        agent_text="operating instructions\n{{CONTEXT_JSON}}\n",
    )

    assert prompt.count(program) == 1
    assert prompt.count("operating instructions") == 1
    assert prompt.count('"champion": "r007"') == 1
    assert ar_types.CONTEXT_PLACEHOLDER not in prompt
