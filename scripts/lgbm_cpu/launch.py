"""Detach one guarded Windows CPU run safely from an SSH connection.

USAGE: python scripts/lgbm_cpu/launch.py --config <config> --work <new-attempt>
       --native .numereng/cache/lgbm-native/<build> [--preflight]
The returned PID is a launch receipt; inspect status.json to verify progress.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from numereng.config.workspace import resolve_runtime_root

# --------------------------------------------------------------------------- #
# Explicit paths and detached child process
# --------------------------------------------------------------------------- #


def launch(args):
    assert os.name == "nt", "Windows host required"
    root = Path(__file__).resolve().parents[2]
    config = args.config.resolve()
    work = args.work.resolve()
    experiment = config.parent.parent
    assert config.parent.name == "configs" and experiment.parent == resolve_runtime_root(root) / "experiments"
    assert work.is_relative_to(experiment / "analysis")
    assert not (experiment / "STOP").exists(), "Experiment STOP file is present"
    environment = os.environ.copy()
    if args.native:
        environment["NUMERENG_LGBM_NATIVE"] = str(args.native.resolve())
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("train.py")),
        "--config",
        str(config),
        "--work",
        str(work),
    ]
    if args.preflight:
        command.append("--preflight")
    assert (args.score_era_start is None) == (args.score_era_end is None)
    if args.score_era_start is not None:
        command += ["--score-era-start", str(args.score_era_start), "--score-era-end", str(args.score_era_end)]
    work.mkdir(parents=True, exist_ok=False)
    with (work / "worker.log").open("x") as log:
        proc = subprocess.Popen(
            command,
            cwd=root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            close_fds=True,
            creationflags=subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_BREAKAWAY_FROM_JOB,
        )
    receipt = {"pid": proc.pid, "command": command, "native": environment.get("NUMERENG_LGBM_NATIVE")}
    (work / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--score-era-start", type=int)
    parser.add_argument("--score-era-end", type=int)
    launch(parser.parse_args())
