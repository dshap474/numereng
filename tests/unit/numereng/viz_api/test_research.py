"""Verify read-only research history, recovery evidence, and source isolation.

USAGE: uv run pytest tests/unit/numereng/viz_api/test_research.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from numereng_viz import research
from numereng_viz.routes import create_router
from numereng_viz.services import VizService
from numereng_viz.store_adapter import VizStoreAdapter, VizStoreConfig

# --------------------------------------------------------------------------- #
# Artifact fixtures
# --------------------------------------------------------------------------- #


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def experiment(tmp_path: Path) -> Path:
    root = tmp_path / "experiments" / "research-test"
    write_json(
        root / "experiment.json",
        {
            "experiment_id": root.name,
            "metadata": {
                "agentic_research_budget_rounds": 3,
                "agentic_research_evaluation": {
                    "primary_metric": "bmc_last_200_eras.mean",
                    "payout_target": "target_ender_20",
                },
            },
        },
    )
    (root / "agentic_research").mkdir()
    (root / "agentic_research/PROGRAM.md").write_text("# Test program\nCompare targets.")
    return root


def client_for(root: Path) -> tuple[TestClient, VizService]:
    workspace = root.parents[1]
    adapter = VizStoreAdapter(VizStoreConfig(store_root=workspace / ".numereng", repo_root=workspace))
    service = VizService(adapter)
    app = FastAPI()
    app.include_router(create_router(service))
    return TestClient(app), service


def save_history(root: Path) -> None:
    write_json(
        root / "agentic_research/state.json",
        {
            "experiment_id": "research-test",
            "status": "stopped",
            "consumed_rounds": 3,
            "total_rounds_completed": 3,
            "finish_resolved": True,
            "stop_reason": "budget_exhausted",
            "champion": {"config": "candidate.json", "metric": 0.03},
            "recommendation": {"config": "candidate.json"},
        },
    )
    entries = [
        {"round": 1, "action": "baseline", "status": "completed", "seed": 1, "metric": 0.01},
        {"round": 2, "action": "train", "status": "failed", "run_id": "same-run", "error": "scoring failed"},
        {"round": 2, "action": "train", "status": "completed", "run_id": "same-run", "seed": 1, "metric": 0.02},
        {"round": 3, "action": "train", "status": "completed", "run_id": "seed-one", "seed": 1, "metric": 0.03},
        {"round": 3, "action": "train", "status": "completed", "run_id": "seed-two", "seed": 2, "metric": 0.025},
        {"round": 4, "action": "finish", "status": "completed", "config": "candidate.json"},
    ]
    (root / "agentic_research/journal.jsonl").write_text("\n".join(map(json.dumps, entries)) + "\n")
    (root / "agentic_research/rounds").mkdir()
    (root / "agentic_research/rounds/r002.md").write_text("# Accepted memo\nWhy we changed the target.")
    (root / "agentic_research/rounds/r002.debug.prompt.md").write_text("Debug prompt, not a round memo")
    write_json(root / "configs/candidate.json", {"model": {"type": "Example"}})
    write_json(
        root / "agentic_research/closeout/holdout_result.json",
        {
            "enabled": True,
            "sealed": True,
            "holdout_primary_mean": -0.01,
            "holdout_n_eras": 20,
        },
    )


# --------------------------------------------------------------------------- #
# Dashboard behavior and error handling
# --------------------------------------------------------------------------- #


def test_history_preserves_failures_seeds_finish_and_artifact_bytes(experiment: Path) -> None:
    save_history(experiment)
    before = {p.relative_to(experiment): p.read_bytes() for p in experiment.rglob("*") if p.is_file()}
    client, _ = client_for(experiment)
    response = client.get("/api/experiments/research-test/research")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    assert [entry["sequence"] for entry in result["entries"]] == [1, 2, 3, 4, 5, 6]
    assert [entry["status"] for entry in result["entries"]][1:3] == ["failed", "completed"]
    assert [entry["seed"] for entry in result["entries"]][3:5] == [1, 2]
    assert result["entries"][-1]["action"] == "finish"
    assert result["state"]["consumed_rounds"] == 3
    assert result["holdout"]["holdout_primary_mean"] == -0.01
    assert result["warnings"] == []
    assert "agentic_research/rounds/r002.debug.prompt.md" not in result["documents"]
    document = client.get(
        "/api/experiments/research-test/research/document", params={"document": "agentic_research/rounds/r002.md"}
    )
    assert document.json()["content"].startswith("# Accepted memo")
    assert {p.relative_to(experiment): p.read_bytes() for p in experiment.rglob("*") if p.is_file()} == before
    assert client.post("/api/experiments/research-test/research").status_code == 405


def test_program_only_does_not_invent_controller_status_or_counts(experiment: Path) -> None:
    result = research.read_research(experiment)
    assert result["available"] is True
    assert result["state"] is None
    assert result["entries"] == []
    assert result["holdout"] is None


def test_invalid_state_and_torn_journal_are_visible_without_losing_valid_history(experiment: Path) -> None:
    save_history(experiment)
    (experiment / "agentic_research/state.json").write_text("{}")
    with (experiment / "agentic_research/journal.jsonl").open("a") as stream:
        stream.write('{"round":5')
    result = research.read_research(experiment)
    assert result["state"] is None
    assert len(result["entries"]) == 6
    assert len(result["warnings"]) == 2
    assert "line 7" in result["warnings"][1]


@pytest.mark.parametrize("metric", [float("nan"), float("inf")])
def test_nonfinite_metric_is_not_published_as_a_score(experiment: Path, metric: float) -> None:
    (experiment / "agentic_research/journal.jsonl").write_text(
        json.dumps(
            {
                "round": 1,
                "action": "baseline",
                "status": "completed",
                "metric": metric,
            }
        )
    )
    result = research.read_research(experiment)
    assert result["entries"] == []
    assert result["warnings"]


def test_unsealed_holdout_has_no_display_score(experiment: Path) -> None:
    write_json(
        experiment / "agentic_research/closeout/holdout_result.json",
        {
            "enabled": True,
            "sealed": False,
            "holdout_primary_mean": 0.9,
        },
    )
    assert research.read_research(experiment)["holdout"]["holdout_primary_mean"] is None


# --------------------------------------------------------------------------- #
# Source confinement and remote dispatch
# --------------------------------------------------------------------------- #


def test_snapshot_is_explicit_and_never_mixed_with_current_state(experiment: Path) -> None:
    saved = experiment / "analysis/saved-results/experiment"
    write_json(
        saved / "experiment.json", {"experiment_id": "research-test", "metadata": {"agentic_research_budget_rounds": 8}}
    )
    save_history(saved)
    current = research.read_research(experiment)
    assert current["state"] is None
    assert len(current["sources"]) == 2
    result = research.read_research(experiment, source="analysis/saved-results/experiment")
    assert len(result["entries"]) == 6
    assert result["budget_rounds"] == 8
    assert result["source"] != "current"
    assert "agentic_research/PROGRAM.md" not in result["documents"]


def test_wrong_experiment_snapshot_and_symlink_document_are_excluded(experiment: Path, tmp_path: Path) -> None:
    saved = experiment / "analysis/wrong/experiment"
    write_json(saved / "experiment.json", {"experiment_id": "another-experiment"})
    save_history(saved)
    secret = tmp_path / "secret.json"
    secret.write_text('"not an experiment artifact"')
    (experiment / "configs").mkdir()
    (experiment / "configs/leak.json").symlink_to(secret)
    assert len(research.read_research(experiment)["sources"]) == 1
    with pytest.raises(ValueError):
        research.read_research_document(experiment, "configs/leak.json")
    with pytest.raises(ValueError):
        research.read_research_document(experiment, "../../secret.json")
    with pytest.raises(ValueError):
        research.read_research(experiment, source="../another-experiment")


def test_remote_research_dispatch_keeps_source_and_snapshot_context(experiment: Path, monkeypatch) -> None:
    client, service = client_for(experiment)
    calls = []

    def remote_call(method, **kwargs):
        calls.append((method, kwargs))
        return {"available": False}

    monkeypatch.setattr(service.remote_details, "call", remote_call)
    response = client.get(
        "/api/experiments/research-test/research", params={"source_kind": "ssh", "source_id": "pc", "source": "current"}
    )
    assert response.status_code == 200
    assert calls[0][0] == "get_experiment_research"
    assert calls[0][1]["source_id"] == "pc"
    assert calls[0][1]["kwargs"] == {"source": "current"}
