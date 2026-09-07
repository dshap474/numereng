"""Kill/restart acceptance tests for durable program research state through the CLI.

USAGE: uv run pytest tests/unit/numereng/test_agentic_research_process_acceptance.py -q
Real subprocesses, CLI/API, config validation, state, journal, and recovery; controlled
LLM/training/scoring only. These do not validate numerical training or scoring.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from numereng.agentic_research.engine import context
from numereng.features.experiments import archive_experiment, get_experiment
from tests.unit.numereng.test_agentic_research_program_workflow import _entries, _setup, _state

# --------------------------------------------------------------------------- #
# Subprocess execution
# --------------------------------------------------------------------------- #


def _process(
    workspace: Path, *flags: str, checkpoint: str = "none", decision: str = "null"
) -> subprocess.CompletedProcess[str]:
    helper = Path(__file__).parent / "fixtures" / "research_process_harness.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
    env["TZ"] = "UTC"
    return subprocess.run(
        [sys.executable, str(helper), str(workspace), checkpoint, decision, *flags],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _calls(workspace: Path, event: str) -> list[dict[str, object]]:
    path = workspace / "calls.jsonl"
    return [item for line in path.read_text().splitlines() if (item := json.loads(line))["event"] == event]


def _ok(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 0, result.stdout + result.stderr


# --------------------------------------------------------------------------- #
# Durable restart scenarios
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("operation", ["run", "closeout"])
def test_archived_experiment_is_unchanged_even_by_lock_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    root, experiment, _ = _setup(tmp_path, monkeypatch)
    archived = archive_experiment(store_root=root, experiment_id=experiment.name)
    directory = archived.manifest_path.parent
    before = {path: path.read_bytes() if path.is_file() else None for path in directory.rglob("*")}
    result = _process(tmp_path, decision="closeout" if operation == "closeout" else "null")
    assert result.returncode != 0
    assert "experiment_archived" in result.stderr
    after = {path: path.read_bytes() if path.is_file() else None for path in directory.rglob("*")}
    assert after == before


@pytest.mark.parametrize("active_operation", ["run", "closeout"])
@pytest.mark.parametrize("contender", ["run", "closeout"])
def test_active_operation_rejects_competing_writer_before_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    active_operation: str,
    contender: str,
) -> None:
    _, experiment, source = _setup(tmp_path, monkeypatch)
    _ok(_process(tmp_path, "--config", str(source), "--budget-rounds", "2", "--max-rounds", "1"))
    helper = Path(__file__).parent / "fixtures" / "research_process_harness.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3] / "src")
    is_closeout = active_operation == "closeout"
    checkpoint = "pause_closeout" if is_closeout else "pause_reservation"
    flags = ["--allow-incomplete"] if is_closeout else ["--max-rounds", "1"]
    with subprocess.Popen(
        [sys.executable, str(helper), str(tmp_path), checkpoint, "closeout" if is_closeout else "null", *flags],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as active:
        try:
            assert active.stdout is not None
            # A bounded pipe reader also works on Windows, where select cannot watch pipes.
            ready: queue.Queue[str] = queue.Queue()
            reader = threading.Thread(target=lambda: ready.put(active.stdout.readline()), daemon=True)
            reader.start()
            assert ready.get(timeout=15).strip() == ("closeout_ready" if is_closeout else "reservation_ready")
            before = {
                path: path.read_bytes()
                for path in experiment.rglob("*")
                if path.is_file() and path.name != ".research.lock"
            }
            calls_before = (tmp_path / "calls.jsonl").read_bytes()
            assert active.poll() is None
            second = (
                _process(tmp_path, "--allow-incomplete", decision="closeout")
                if contender == "closeout"
                else _process(tmp_path, "--budget-rounds", "4", "--max-rounds", "1")
            )
            assert active.poll() is None
            assert second.returncode != 0, second.stdout + second.stderr
            assert "agentic_research_already_active" in second.stderr
            after = {
                path: path.read_bytes()
                for path in experiment.rglob("*")
                if path.is_file() and path.name != ".research.lock"
            }
            assert after == before
            assert (tmp_path / "calls.jsonl").read_bytes() == calls_before
            assert not list((experiment / "agentic_research" / "closeout").glob("*.json"))
        finally:
            active.kill()
            active.communicate(timeout=5)
            reader.join(timeout=5)
    # Process death releases either owner's lock without deleting a stale PID sentinel.
    _ok(_process(tmp_path, "--max-rounds", "1"))


@pytest.mark.skipif(os.name == "nt", reason="SIGKILL restart checkpoints require POSIX")
@pytest.mark.parametrize("checkpoint", ["reservation", "trained"])
def test_killed_baseline_resumes_same_reserved_slot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: str,
) -> None:
    root, experiment, source = _setup(tmp_path, monkeypatch)
    killed = _process(tmp_path, "--config", str(source), "--budget-rounds", "2", checkpoint=checkpoint)
    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    before = _state(experiment)
    assert before["consumed_rounds"] == 1
    assert before.get("champion") is None
    assert not (experiment / "agentic_research" / "journal.jsonl").exists()
    evidence = context.build_context(
        root=root,
        experiment=get_experiment(store_root=root, experiment_id=experiment.name),
        report=None,
        state=before,
    )
    assert evidence["recipe_leaderboard"] == []
    saved = before["pending_round"]
    if checkpoint == "trained":
        run_id = saved["outcomes"]["default"]["run_id"]
        assert (root / "runs" / run_id / "run.json").is_file()
        assert not (root / "runs" / run_id / "metrics.json").exists()
    _ok(_process(tmp_path, "--max-rounds", "1"))
    after = _state(experiment)
    assert after["consumed_rounds"] == 1
    assert after.get("pending_round") is None
    trains = _calls(tmp_path, "train")
    assert len(trains) == 1
    assert after["champion"]["run_id"] == trains[0]["run_id"]
    assert [entry["run_id"] for entry in _entries(experiment) if entry.get("status") == "completed"] == [
        trains[0]["run_id"]
    ]
    if checkpoint == "trained":
        assert trains[0]["run_id"] == run_id


@pytest.mark.skipif(os.name == "nt", reason="SIGKILL restart checkpoints require POSIX")
def test_killed_seed_trio_reuses_completed_seed_and_original_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, experiment, source = _setup(tmp_path, monkeypatch)
    _ok(_process(tmp_path, "--config", str(source), "--budget-rounds", "2", "--max-rounds", "1"))
    killed = _process(tmp_path, "--max-rounds", "1", checkpoint="first_seed", decision="train")
    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    before = _state(experiment)
    assert before["consumed_rounds"] == 2
    seed_one = before["pending_round"]["outcomes"]["1"]
    assert seed_one["status"] == "completed"
    _ok(_process(tmp_path, "--max-rounds", "1"))
    after = _state(experiment)
    assert after["consumed_rounds"] == 2
    assert after.get("pending_round") is None
    trains = _calls(tmp_path, "train")
    assert len(trains) == len({item["run_id"] for item in trains}) == 4
    completed = [
        entry for entry in _entries(experiment) if entry.get("action") == "train" and entry.get("status") == "completed"
    ]
    assert sorted(entry["seed"] for entry in completed) == [1, 2, 3]
    assert next(entry for entry in completed if entry["seed"] == 1)["run_id"] == seed_one["run_id"]
    assert len(_calls(tmp_path, "llm")) == 1
    _ok(_process(tmp_path))
    assert _state(experiment)["consumed_rounds"] == 2
    assert len(_calls(tmp_path, "train")) == 4


@pytest.mark.parametrize("decision", ["null", "candidate"])
def test_finish_is_terminal_across_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str) -> None:
    _, experiment, source = _setup(tmp_path, monkeypatch)
    _ok(_process(tmp_path, "--config", str(source), "--budget-rounds", "8", "--max-rounds", "1"))
    _ok(_process(tmp_path, "--max-rounds", "1", decision=decision))
    state_bytes = (experiment / "agentic_research" / "state.json").read_bytes()
    manifest_bytes = (experiment / "experiment.json").read_bytes()
    calls_bytes = (tmp_path / "calls.jsonl").read_bytes()
    state = _state(experiment)
    assert state["recommendation"] == {
        "config": None if decision == "null" else "config_001.json",
        "unavailable": decision == "null",
    }
    resumed = _process(tmp_path, "--budget-rounds", "12")
    assert resumed.returncode != 0
    assert "already_finished" in resumed.stderr
    assert (experiment / "agentic_research" / "state.json").read_bytes() == state_bytes
    assert (experiment / "experiment.json").read_bytes() == manifest_bytes
    assert (tmp_path / "calls.jsonl").read_bytes() == calls_bytes
