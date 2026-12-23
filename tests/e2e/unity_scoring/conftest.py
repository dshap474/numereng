"""Synthetic Unity workspaces (tmp store, never the live store) for entry-point tests.

USAGE: uv run pytest tests/e2e/unity_scoring -q
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from numereng.features import holdout

from ...invariants.unity_scoring._synth import JUPITER60, UnityData, UnitySpec, generate_blocks, write_unity_dataset

# --------------------------------------------------------------------------- #
# Workspace model
# --------------------------------------------------------------------------- #

RUN_ID = "unity-e2e-run"
EXPERIMENT_ID = "unity-e2e-exp"
RUN_MANIFEST: dict[str, object] = {  # run.json before scoring (no experiment)
    "run_id": RUN_ID,
    "status": "FINISHED",
    "data": {"version": "v6.0", "feature_set": "all", "target_col": JUPITER60},
    "artifacts": {
        "predictions": "artifacts/predictions/predictions.parquet",
        "resolved_config": "resolved.json",
        "results": "results.json",
    },
    "training": {"engine": {"profile": "purged_walk_forward"}},
    "config": {"hash": "cfg-e2e"},
}


@dataclass
class Workspace:
    root: Path
    store: Path
    data: UnityData
    run_dir: Path
    predictions_path: Path


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def build_workspace(
    root: Path,
    spec: UnitySpec,
    *,
    blocks: list | None = None,
    experiment_holdout: holdout.HoldoutSpec | None = None,
) -> Workspace:
    """Write datasets into <root>/.numereng/datasets and one scorable persisted run."""
    store = root / ".numereng"
    data = write_unity_dataset(store, spec, blocks=blocks if blocks is not None else generate_blocks(spec))
    run_dir = store / "runs" / RUN_ID
    predictions_path = run_dir / "artifacts" / "predictions" / "predictions.parquet"
    predictions_path.parent.mkdir(parents=True)
    shutil.move(data.predictions_path, predictions_path)
    data_config = {
        "data_version": "v6.0",
        "dataset_variant": "non_downsampled",
        "feature_set": "all",
        "target_col": JUPITER60,
        "era_col": "date",
        "id_col": "numerai_ticker",
        "benchmark_source": {
            "source": "path",
            "pred_col": "lgbm_jupiter_60",
            "predictions_path": "v6.0/validation_benchmark_models.parquet",
        },
    }
    manifest = copy.deepcopy(RUN_MANIFEST)
    if experiment_holdout is not None:
        manifest["experiment_id"] = EXPERIMENT_ID
        _write_json(
            store / "experiments" / EXPERIMENT_ID / "experiment.json",
            {"experiment_id": EXPERIMENT_ID, "metadata": {holdout.METADATA_KEY: experiment_holdout.to_metadata()}},
        )
    _write_json(run_dir / "run.json", manifest)
    _write_json(run_dir / "resolved.json", {"data": data_config, "output": {"predictions_name": "predictions"}})
    _write_json(run_dir / "results.json", {"metrics": {}, "output": {}, "training": {}})
    return Workspace(root, store, data, run_dir, predictions_path)


@pytest.fixture
def make_workspace(tmp_path: Path) -> Callable[..., Workspace]:
    counter = iter(range(100))

    def build(spec: UnitySpec, **kwargs: object) -> Workspace:
        return build_workspace(tmp_path / f"ws{next(counter)}", spec, **kwargs)  # type: ignore[arg-type]

    return build


# --------------------------------------------------------------------------- #
# CLI subprocess helper
# --------------------------------------------------------------------------- #


def run_cli(args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run the real `numereng` CLI in a fresh interpreter from `cwd`."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-m", "numereng.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
