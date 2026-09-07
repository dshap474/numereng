"""Security and recovery boundary tests for program-based research.

USAGE:
    .venv/bin/python -m pytest tests/unit/numereng/test_agentic_research_hardening.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from numereng.agentic_research.engine import boundary
from numereng.agentic_research.engine import types as ar_types
from numereng.features.experiments import create_experiment, get_experiment
from numereng.features.training.errors import TrainingError

EXPERIMENT_ID = "2026-06-10_hardening-exp"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _experiment(tmp_path: Path):
    store_root = tmp_path / ".numereng"
    create_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID, name="Hardening")
    return store_root, get_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID)


# --------------------------------------------------------------------------- #
# Recovery ownership
# --------------------------------------------------------------------------- #


def test_finished_run_reuse_rejects_cross_experiment_ownership(tmp_path: Path) -> None:
    store_root, experiment = _experiment(tmp_path)
    run_id = "collision-run"
    run_dir = store_root / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"status": "FINISHED", "experiment_id": "another-experiment"}),
        encoding="utf-8",
    )

    with pytest.raises(
        ar_types.AgenticResearchValidationError,
        match="agentic_research_stale_run_reuse_blocked",
    ):
        boundary.reuse_finished_run_on_hash_collision(
            root=store_root,
            experiment=experiment,
            exc=TrainingError(f"training_run_dir_not_fresh:{run_id}:config"),
            index_run=lambda **_: None,
        )


def test_unfinished_collision_is_not_reused(tmp_path: Path) -> None:
    store_root, experiment = _experiment(tmp_path)
    run_id = "unfinished-run"
    run_dir = store_root / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"status": "RUNNING", "experiment_id": EXPERIMENT_ID}),
        encoding="utf-8",
    )

    reused = boundary.reuse_finished_run_on_hash_collision(
        root=store_root,
        experiment=experiment,
        exc=TrainingError(f"training_run_dir_not_fresh:{run_id}:config"),
        index_run=lambda **_: None,
    )

    assert reused is None
    assert run_dir.is_dir()
