"""Run the real research CLI with deterministic training, scoring, and LLM boundaries.

USAGE: python research_process_harness.py WORKSPACE CHECKPOINT DECISION [CLI flags]
Only tests invoke this helper. CHECKPOINT causes SIGKILL after a real durable save,
or pause_reservation announces readiness on stdout and waits for a line on stdin.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
from pathlib import Path

from numereng.agentic_research.engine import boundary, llm, loop, memory
from numereng.agentic_research.engine.closeout import runner as closeout_runner
from numereng.cli.main import main
from numereng.features.experiments import ExperimentScoreRoundResult, ExperimentTrainResult

# --------------------------------------------------------------------------- #
# Controlled external boundaries and crash injection
# --------------------------------------------------------------------------- #


def run() -> int:
    workspace = Path(sys.argv[1])
    checkpoint, decision = sys.argv[2:4]
    root = workspace / ".numereng"
    experiment_id = "2026-09-06_program-workflow"
    state_path = root / "experiments" / experiment_id / "agentic_research" / "state.json"
    boundary.DEFAULT_DATASETS_DIR = root / "datasets"

    def deny_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("process acceptance tests must not access the network")

    socket.create_connection = deny_network
    socket.socket.connect = deny_network

    def audit(event: str, **payload: object) -> None:
        with (workspace / "calls.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, **payload}) + "\n")

    def train(**kwargs: object) -> ExperimentTrainResult:
        config = Path(str(kwargs["config_path"]))
        run_id = boundary.intended_run_id(config)
        run_dir = root / "runs" / run_id
        # Creating twice is itself a test failure, even if journal deduplication hides it.
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "run.json").write_text(
            json.dumps({"status": "FINISHED", "experiment_id": experiment_id}), encoding="utf-8"
        )
        (run_dir / "config.json").write_bytes(config.read_bytes())
        audit("train", run_id=run_id, config=config.name)
        return ExperimentTrainResult(
            experiment_id=experiment_id,
            run_id=run_id,
            predictions_path=run_dir / "predictions.parquet",
            results_path=run_dir / "results.json",
        )

    def score(**kwargs: object) -> ExperimentScoreRoundResult:
        pending = json.loads(state_path.read_text())["pending_round"]
        run_ids = []
        for outcome in pending["outcomes"].values():
            if outcome.get("status") != "trained":
                continue
            run_id = outcome["run_id"]
            (root / "runs" / run_id / "metrics.json").write_text(
                json.dumps({"bmc_last_200_eras": {"mean": 0.12}}), encoding="utf-8"
            )
            audit("score", run_id=run_id)
            run_ids.append(run_id)
        return ExperimentScoreRoundResult(
            experiment_id=experiment_id,
            round=str(kwargs["round"]),
            stage="post_training_full",
            run_ids=tuple(run_ids),
        )

    def propose(**kwargs: object) -> tuple[str, str]:
        audit("llm", decision=decision)
        if decision == "train":
            response = {
                "action": "train",
                "reason": "repeat a candidate",
                "memo": "Compare seeds.",
                "parent_config": "nn_config.json",
                "changes": [{"path": "data.feature_set", "value": "medium"}],
                "seeds": [1, 2, 3],
            }
        else:
            response = {
                "action": "finish",
                "reason": "enough evidence",
                "memo": "Stop.",
                "candidate_config": "config_001.json" if decision == "candidate" else None,
            }
        return json.dumps(response), "process-fixture"

    real_save = memory.save_state
    real_evidence = closeout_runner.evidence_mod.build_evidence

    def build_evidence(**kwargs: object) -> dict[str, object]:
        if checkpoint == "pause_closeout":
            print("closeout_ready", flush=True)
            if sys.stdin.readline() != "continue\n":
                raise AssertionError("closeout checkpoint was not released")
        return real_evidence(**kwargs)

    def closeout_llm(**kwargs: object) -> tuple[str, str]:
        raise AssertionError("process acceptance must not launch the closeout LLM")

    def save(experiment: object, state: dict[str, object]) -> None:
        real_save(experiment, state)
        pending = state.get("pending_round")
        if not isinstance(pending, dict):
            return
        outcomes = pending.get("outcomes", {})
        if checkpoint == "pause_reservation" and pending.get("proposal") is None:
            print("reservation_ready", flush=True)
            if sys.stdin.readline() != "continue\n":
                raise AssertionError("reservation checkpoint was not released")
        hit = (
            checkpoint == "reservation"
            and pending.get("proposal") is None
            or checkpoint == "first_seed"
            and outcomes.get("1", {}).get("status") == "completed"
            or checkpoint == "trained"
            and any(item.get("status") == "trained" for item in outcomes.values())
        )
        if hit:
            audit("checkpoint", checkpoint=checkpoint)
            os.kill(os.getpid(), signal.SIGKILL)

    loop.train_experiment = train
    loop.score_experiment_round = score
    loop._call_research_llm = propose
    llm.assert_proposal_only_transport = lambda: None
    closeout_runner.evidence_mod.build_evidence = build_evidence
    llm.call_research_llm = closeout_llm
    memory.save_state = save
    return main(
        [
            "research",
            "closeout" if decision == "closeout" else "run",
            "--experiment-id",
            experiment_id,
            "--workspace",
            str(workspace),
            *sys.argv[4:],
        ]
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


if __name__ == "__main__":
    raise SystemExit(run())
