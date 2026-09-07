"""Historical journal and working-memo compatibility tests.

USAGE:
    .venv/bin/python -m pytest tests/unit/numereng/test_agentic_research_round_path.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

from numereng.agentic_research.engine import memory
from numereng.features.experiments import create_experiment, get_experiment

EXPERIMENT_ID = "2026-06-10_round-path"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _experiment(tmp_path: Path):
    store_root = tmp_path / ".numereng"
    create_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID, name="Round path")
    return get_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID)


# --------------------------------------------------------------------------- #
# Historical reads
# --------------------------------------------------------------------------- #


def test_historical_run_and_current_train_journal_lines_remain_readable(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    journal_path = memory.journal_path(experiment)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        {"round": 1, "round_label": "r001", "action": "run", "status": "completed", "run_id": "old"},
        {"round": 2, "round_label": "r002", "action": "train", "status": "failed", "run_id": None},
    ]
    journal_path.write_text("".join(f"{json.dumps(entry)}\n" for entry in entries), encoding="utf-8")

    assert memory.journal_all(experiment) == entries


def test_stub_only_failed_memo_does_not_replace_latest_valid_memo(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    rounds_dir = memory.rounds_dir(experiment)
    rounds_dir.mkdir(parents=True, exist_ok=True)
    (rounds_dir / "r001.md").write_text("# r001 Research State\n\nUseful interpretation.", encoding="utf-8")
    (rounds_dir / "r002.md").write_text(
        "# r002 Research State\n\n## Machine Result\n- status: failed", encoding="utf-8"
    )

    assert memory.latest_valid_working_memo(experiment, {}) == "# r001 Research State\n\nUseful interpretation."
