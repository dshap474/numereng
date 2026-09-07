"""Independent boundary, memory, and bounded-context invariants.

USAGE:
    .venv/bin/python -m pytest tests/unit/numereng/test_agentic_research_rebuild.py -q
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from numereng.agentic_research.engine import boundary, context, memory
from numereng.agentic_research.engine import loop as research_loop
from numereng.agentic_research.engine.types import (
    BUDGET_ROUNDS_METADATA_KEY,
    SEED_PATH_METADATA_KEY,
    AgenticResearchDuplicateCandidate,
    AgenticResearchValidationError,
    ResearchChange,
    ResearchDecision,
)
from numereng.features.experiments import create_experiment, get_experiment

EXPERIMENT_ID = "2026-06-10_rebuild-exp"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _write_config(path: Path, *, random_state: int | None = None) -> None:
    params: dict[str, object] = {"learning_rate": 0.01}
    if random_state is not None:
        params["random_state"] = random_state
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "data": {"data_version": "v5.2", "dataset_variant": "non_downsampled"},
                "model": {"type": "LGBMRegressor", "params": params},
                "training": {},
            }
        ),
        encoding="utf-8",
    )


def _setup(tmp_path: Path):
    store_root = tmp_path / ".numereng"
    record = create_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID, name="Rebuild")
    _write_config(record.manifest_path.parent / "configs" / "seed.json")
    return store_root, get_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID)


def _decision(*, path: str = "model.params.learning_rate", value: object = 0.02) -> ResearchDecision:
    return ResearchDecision(
        action="train",
        parent_config="seed.json",
        changes=(ResearchChange(path=path, value=value, reason=""),),
        reason="probe",
        memo="memo",
    )


# --------------------------------------------------------------------------- #
# Boundary
# --------------------------------------------------------------------------- #


def test_boundary_rejects_disallowed_path_without_mutating_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, experiment = _setup(tmp_path)
    monkeypatch.setattr(boundary, "program_allowed_paths", lambda _experiment: ("model.params.*",))
    decision = _decision(path="data.feature_set", value="medium")
    before = decision.changes

    with pytest.raises(AgenticResearchValidationError, match="agentic_research_change_path_not_allowed"):
        boundary.materialize_config(experiment=experiment, round_label="r001", decision=decision)

    assert decision.changes == before


def test_boundary_rejects_cap_and_deduplicates_recorded_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, experiment = _setup(tmp_path)
    monkeypatch.setattr(boundary, "program_value_caps", lambda _experiment: {"model.params.learning_rate": (0, 0.1)})
    with pytest.raises(AgenticResearchValidationError, match="agentic_research_change_value_out_of_cap"):
        boundary.materialize_config(experiment=experiment, round_label="r001", decision=_decision(value=0.9))

    path = boundary.materialize_config(experiment=experiment, round_label="r001", decision=_decision())
    memory.append_journal(experiment, {"config": path.name, "run_id": "run-1"})
    with pytest.raises(AgenticResearchDuplicateCandidate, match="agentic_research_candidate_duplicate"):
        boundary.materialize_config(experiment=experiment, round_label="r002", decision=_decision())


def test_parent_config_is_contained_to_experiment_configs(tmp_path: Path) -> None:
    _, experiment = _setup(tmp_path)
    decision = replace(_decision(), parent_config="../seed.json")

    with pytest.raises(AgenticResearchValidationError, match="agentic_research_config_outside_experiment"):
        boundary.materialize_config(experiment=experiment, round_label="r001", decision=decision)


def test_seed_injection_uses_explicit_experiment_path(tmp_path: Path) -> None:
    _, experiment = _setup(tmp_path)
    experiment.metadata[SEED_PATH_METADATA_KEY] = "model.params.seed"

    path = boundary.materialize_config(experiment=experiment, round_label="r001", decision=_decision(), seed=17)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["model"]["params"]["seed"] == 17
    assert "random_state" not in payload["model"]["params"]


# --------------------------------------------------------------------------- #
# Durable memory and bounded context
# --------------------------------------------------------------------------- #


def test_journal_is_append_only_and_corrupt_state_fails_loudly(tmp_path: Path) -> None:
    _, experiment = _setup(tmp_path)
    memory.append_journal(experiment, {"round": 1, "status": "completed"})
    first = memory.journal_path(experiment).read_bytes().splitlines()[0]
    memory.append_journal(experiment, {"round": 2, "status": "failed"})
    assert memory.journal_path(experiment).read_bytes().splitlines()[0] == first

    state_path = memory.state_path(experiment)
    state_path.write_text('{"status": "run', encoding="utf-8")
    with pytest.raises(AgenticResearchValidationError, match="agentic_research_state_invalid"):
        memory.load_state(state_path)


def test_context_bounds_journal_and_latest_memo(tmp_path: Path) -> None:
    store_root, experiment = _setup(tmp_path)
    rounds = memory.rounds_dir(experiment)
    rounds.mkdir(parents=True, exist_ok=True)
    for index in range(1, 80):
        memory.append_journal(
            experiment,
            {"round": index, "round_label": f"r{index:03d}", "status": "failed", "error": "x" * 2_000},
        )
    (rounds / "r079.md").write_text("# memo\n\n" + "y" * 50_000, encoding="utf-8")

    built = context.build_context(
        root=store_root,
        experiment=experiment,
        report=None,
        state=memory.initial_state(experiment),
    )

    assert len(built["recent_journal"]) <= 12
    assert len(built["last_round_memo"]) <= 12_064
    assert "working_memo" not in built


def test_context_exposes_round_budget_additively(tmp_path: Path) -> None:
    store_root, experiment = _setup(tmp_path)
    state = memory.initial_state(experiment)
    assert (
        context.build_context(root=store_root, experiment=experiment, report=None, state=state)["budget"][
            "budget_rounds"
        ]
        is None
    )
    experiment.metadata[BUDGET_ROUNDS_METADATA_KEY] = 12
    assert (
        context.build_context(root=store_root, experiment=experiment, report=None, state=state)["budget"][
            "budget_rounds"
        ]
        == 12
    )


def test_config_seed_prefers_explicit_path_then_known_fields(tmp_path: Path) -> None:
    path = tmp_path / "seed.json"
    path.write_text(
        json.dumps(
            {
                "data": {"data_version": "v5.2", "dataset_variant": "non_downsampled"},
                "model": {
                    "type": "LGBMRegressor",
                    "params": {"rng": 7, "random_state": 42, "seed": 99},
                },
                "training": {},
            }
        ),
        encoding="utf-8",
    )

    assert research_loop._config_seed(path, seed_path="model.params.rng") == 7
    assert research_loop._config_seed(path, seed_path="model.params.absent") == 42
