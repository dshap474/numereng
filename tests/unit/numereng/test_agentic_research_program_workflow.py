"""Program-based agentic research: paragraph + config + budget, train/finish, reservation.

USAGE:
    pytest tests/unit/numereng/test_agentic_research_program_workflow.py -q
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pytest

from numereng.agentic_research.engine import boundary, llm
from numereng.agentic_research.engine import loop as research_module
from numereng.agentic_research.engine import types as ar_types
from numereng.features.experiments import (
    ExperimentReport,
    ExperimentReportRow,
    ExperimentScoreRoundResult,
    ExperimentTrainResult,
    create_experiment,
    merge_experiment_metadata,
)
from numereng.features.scoring import metrics as scoring_metrics
from numereng.features.scoring import run_service as scoring_run_service
from numereng.features.scoring.models import default_scoring_policy
from numereng.features.training.errors import TrainingError
from numereng.features.training.strategies.core.config import default_embargo_for_horizon

EXPERIMENT_ID = "2026-09-06_program-workflow"
PROGRAM = (
    "Explore all available targets and feature sets using this NN. Start broadly, "
    "investigate promising results, and converge on the strongest configurations. "
    "Repeat promising candidates enough to distinguish improvements from seed noise."
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _nn_style_config(
    *,
    feature_set: str = "small",
    target: str = "target_cyrusd_20",
    seed: int = 42,
    module_path: Path | None = None,
) -> dict[str, object]:
    model = (
        {"type": "fixture_nn", "module_path": str(module_path), "params": {"epochs": 2, "seed": seed}}
        if module_path is not None
        else {"type": "LGBMRegressor", "params": {"learning_rate": 0.01, "random_state": seed}}
    )
    return {
        "data": {
            "data_version": "v5.2",
            "dataset_variant": "non_downsampled",
            "feature_set": feature_set,
            "target_col": target,
        },
        "model": model,
        "training": {},
    }


def _write_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_root = tmp_path / ".numereng" / "datasets"
    version_root = data_root / "v5.2"
    version_root.mkdir(parents=True)
    _write_json(
        version_root / "features.json",
        {
            "feature_sets": {
                "small": ["feature_f1"],
                "medium": ["feature_f1"],
                "fncv3_features": ["feature_f1"],
            }
        },
    )
    import pyarrow as pa
    import pyarrow.parquet as pq

    eras = [f"{index:04d}" for index in range(1, 331) for _ in range(4)]
    n = len(eras)
    targets = [float(index % 4) / 3.0 for index in range(n)]
    table = pa.table(
        {
            "era": eras,
            "id": [f"id{index}" for index in range(n)],
            "target": targets,
            "target_ender_20": targets,
            "target_ender_60": [1.0 - value for value in targets],
            "target_cyrusd_20": targets,
            "target_cyrusd_60": targets[:-20] + [None] * 20,
            "feature_f1": [float(index % 7) for index in range(n)],
            "feature_f2": [float(index % 5) for index in range(n)],
        }
    )
    pq.write_table(table.slice(0, 800), version_root / "train.parquet")
    pq.write_table(table.slice(800), version_root / "validation.parquet")
    benchmark_dir = data_root / "baselines" / "active_benchmark"
    benchmark_dir.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": [f"id{index}" for index in range(n)],
                "era": eras,
                "prediction": [float((index + 1) % 4) / 3.0 for index in range(n)],
            }
        ),
        benchmark_dir / "predictions.parquet",
    )
    _write_json(benchmark_dir / "benchmark.json", {"name": "fixture"})
    pq.write_table(
        pa.table(
            {
                "id": [f"id{index}" for index in range(n)],
                "era": eras,
                "numerai_meta_model": [float((index + 2) % 4) / 3.0 for index in range(n)],
            }
        ),
        version_root / "meta_model.parquet",
    )
    monkeypatch.setattr(boundary, "DEFAULT_DATASETS_DIR", data_root)
    return data_root


def _setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    holdout_n_eras: int | None = None,
    holdout_era_gap: int = 0,
) -> tuple[Path, Path, Path]:
    _write_catalog(tmp_path, monkeypatch)
    store_root = tmp_path / ".numereng"
    experiment = create_experiment(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        name="Program",
        holdout_n_eras=holdout_n_eras,
        holdout_era_gap=holdout_era_gap,
    )
    experiment_dir = experiment.manifest_path.parent
    program_path = experiment_dir / "agentic_research" / "PROGRAM.md"
    program_path.parent.mkdir(parents=True)
    program_path.write_text(PROGRAM + "\n", encoding="utf-8")
    module = tmp_path / "fixture_nn.py"
    module.write_text(
        """from numereng.features.training.errors import TrainingModelError
_DEFAULT_PARAMS = {"epochs": 2, "seed": 42}
def _validated_params(params):
    unknown = set(params) - set(_DEFAULT_PARAMS)
    if unknown or int(params.get("epochs", 2)) < 1:
        raise ValueError("fixture_nn_params_invalid")
    return {**_DEFAULT_PARAMS, **params}
class FixtureNN:
    read_only_inputs = True
    def fit(self, X, y): return self
    def predict(self, X): return [0.0] * len(X)
MODEL_REGISTRY = {"fixture_nn": FixtureNN}
""",
        encoding="utf-8",
    )
    source = tmp_path / "nn_config.json"
    _write_json(source, _nn_style_config(module_path=module))
    return store_root, experiment_dir, source


@dataclass
class _Seams:
    store_root: Path
    rows: list[ExperimentReportRow] = field(default_factory=list)
    train_queue: list[object] = field(default_factory=list)
    llm_queue: list[object] = field(default_factory=list)
    llm_prompts: list[str] = field(default_factory=list)
    trained_configs: list[str] = field(default_factory=list)

    def add_row(self, run_id: str, metric: float) -> None:
        self.rows.append(
            ExperimentReportRow(
                run_id=run_id,
                status="FINISHED",
                created_at="2026-09-06T00:00:00+00:00",
                metric_value=metric,
                corr_mean=0.01,
                mmc_mean=0.02,
                cwmm_mean=0.03,
                bmc_mean=0.04,
                bmc_last_200_eras_mean=metric,
                is_champion=False,
            )
        )


def _install_seams(monkeypatch: pytest.MonkeyPatch, store_root: Path) -> _Seams:
    seams = _Seams(store_root=store_root)

    def fake_report(**_: object) -> ExperimentReport | None:
        if not seams.rows:
            return None
        return ExperimentReport(
            experiment_id=EXPERIMENT_ID,
            metric="bmc_last_200_eras.mean",
            total_runs=len(seams.rows),
            champion_run_id=None,
            rows=tuple(seams.rows),
        )

    def fake_train(**kwargs: object) -> ExperimentTrainResult:
        item = seams.train_queue.pop(0)
        config_path = kwargs.get("config_path")
        if isinstance(config_path, Path):
            seams.trained_configs.append(config_path.name)
        if isinstance(item, Exception):
            raise item
        run_id, metric = item  # type: ignore[misc]
        seams.add_row(str(run_id), float(metric))
        run_dir = store_root / "runs" / str(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(
            json.dumps({"status": "FINISHED", "experiment_id": EXPERIMENT_ID}), encoding="utf-8"
        )
        (run_dir / "metrics.json").write_text(
            json.dumps({"bmc_last_200_eras": {"mean": float(metric)}}), encoding="utf-8"
        )
        return ExperimentTrainResult(
            experiment_id=EXPERIMENT_ID,
            run_id=str(run_id),
            predictions_path=run_dir / "predictions.parquet",
            results_path=run_dir / "results.json",
        )

    def fake_score(**kwargs: object) -> ExperimentScoreRoundResult:
        return ExperimentScoreRoundResult(
            experiment_id=EXPERIMENT_ID,
            round=str(kwargs.get("round")),
            stage="post_training_full",
            run_ids=("scored-run",),
        )

    def fake_llm(**kwargs: object) -> tuple[str, str]:
        seams.llm_prompts.append(str(kwargs.get("prompt") or ""))
        item = seams.llm_queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return str(item), "test"

    monkeypatch.setattr(research_module, "_safe_report", fake_report)
    monkeypatch.setattr(research_module, "train_experiment", fake_train)
    monkeypatch.setattr(research_module, "score_experiment_round", fake_score)
    monkeypatch.setattr(research_module, "_call_research_llm", fake_llm)
    monkeypatch.setattr(research_module, "index_run", lambda **_: None)
    monkeypatch.setattr(research_module, "freeze_experiment_holdout", lambda **_: None)
    monkeypatch.setattr(llm, "assert_proposal_only_transport", lambda: None)
    return seams


def _train_response(*, parent: str = "nn_config.json", path: str = "data.feature_set", value: object = "medium") -> str:
    return json.dumps(
        {
            "action": "train",
            "reason": "try medium features",
            "memo": "Medium features looked promising.",
            "parent_config": parent,
            "changes": [{"path": path, "value": value}],
            "seeds": [1, 2, 3],
        }
    )


def _finish_response(*, candidate: str | None) -> str:
    return json.dumps(
        {
            "action": "finish",
            "reason": "enough evidence" if candidate else "no candidate merits recommendation",
            "memo": "Stop here.",
            "candidate_config": candidate,
        }
    )


def _state(experiment_dir: Path) -> dict[str, object]:
    return json.loads((experiment_dir / "agentic_research" / "state.json").read_text(encoding="utf-8"))


def _entries(experiment_dir: Path) -> list[dict[str, object]]:
    text = (experiment_dir / "agentic_research" / "journal.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# Startup and prompt
# --------------------------------------------------------------------------- #


def test_startup_accepts_paragraph_existing_config_and_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]

    result = research_module.run_research(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        config=source,
        budget_rounds=4,
        max_rounds=1,
    )

    manifest = json.loads((experiment_dir / "experiment.json").read_text(encoding="utf-8"))
    metadata = manifest["metadata"]
    assert metadata[ar_types.WORKFLOW_VERSION_METADATA_KEY] == ar_types.PROGRAM_WORKFLOW_VERSION
    assert metadata[ar_types.BASELINE_CONFIG_METADATA_KEY] == "nn_config.json"
    assert metadata[ar_types.BUDGET_ROUNDS_METADATA_KEY] == 4
    assert metadata[ar_types.SEED_PATH_METADATA_KEY] == "model.params.seed"
    evaluation = metadata[ar_types.EVALUATION_METADATA_KEY]
    assert "small" in evaluation["feature_sets"] and "medium" in evaluation["feature_sets"]
    assert "target_cyrusd_20" in evaluation["admitted_targets"]
    assert "target_cyrusd_60" in evaluation["admitted_targets"]
    assert evaluation["required_embargo_eras"] == default_embargo_for_horizon("60d")
    assert evaluation["payout_target"] == "target_ender_20"
    catalog_20 = boundary.resolve_research_catalog(
        _nn_style_config(target="target_cyrusd_20"), data_root=store_root / "datasets"
    )
    catalog_60 = boundary.resolve_research_catalog(
        _nn_style_config(target="target_cyrusd_60"), data_root=store_root / "datasets"
    )
    assert catalog_20["evaluation"]["evaluation_eras"] == catalog_60["evaluation"]["evaluation_eras"]
    assert catalog_20["evaluation"]["fingerprint"] == catalog_60["evaluation"]["fingerprint"]
    assert catalog_20["evaluation"]["required_embargo_eras"] == catalog_60["evaluation"]["required_embargo_eras"]
    assert (experiment_dir / "configs" / "nn_config.json").is_file()
    assert source.read_text(encoding="utf-8")  # source untouched
    assert result.consumed_rounds == 1
    assert result.remaining_rounds == 3
    assert _entries(experiment_dir)[0]["action"] == "baseline"


def test_baseline_copy_does_not_overwrite_unrelated_same_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    unrelated = experiment_dir / "configs" / source.name
    unrelated.parent.mkdir(parents=True, exist_ok=True)
    unrelated.write_text('{"unrelated": true}\n', encoding="utf-8")
    original = unrelated.read_bytes()
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]

    research_module.run_research(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        config=source,
        budget_rounds=1,
        max_rounds=1,
    )

    manifest = json.loads((experiment_dir / "experiment.json").read_text(encoding="utf-8"))
    pinned_name = manifest["metadata"][ar_types.BASELINE_CONFIG_METADATA_KEY]
    assert unrelated.read_bytes() == original
    assert pinned_name.startswith("baseline_")
    assert boundary.config_sha256(
        boundary.load_training_config_json(experiment_dir / "configs" / pinned_name)
    ) == boundary.config_sha256(boundary.load_training_config_json(source))


def test_prompt_contains_literal_program_once_and_stays_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11), ("run-2", 0.12), ("run-3", 0.13), ("run-4", 0.14)]
    seams.llm_queue = [_train_response(), _finish_response(candidate="config_002_s1.json")]

    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=5, max_rounds=1
    )
    research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)

    assert len(seams.llm_prompts) == 1
    prompt = seams.llm_prompts[0]
    assert prompt.count(PROGRAM) == 1
    assert prompt.count("# User program") == 1
    assert "train" in prompt and "finish" in prompt
    assert len(prompt) < ar_types.MAX_TOTAL_CONTEXT_CHARS


def test_unsupported_target_and_frozen_evaluator_fail_before_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    seams.llm_queue = [
        _train_response(path="data.target_col", value="not_a_target"),
        _train_response(path="data.scoring_targets", value=["target_cyrusd_20"]),
    ]

    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=5, max_rounds=1
    )
    result = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert result.rounds[0].status == "failed"
    assert seams.trained_configs == ["config_001.json"]


def test_agent_selected_module_and_output_paths_are_rejected_before_validation_or_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    import_marker = tmp_path / "agent-module-imported"
    agent_module = tmp_path / "agent.py"
    agent_module.write_text(
        f"from pathlib import Path\nPath({str(import_marker)!r}).write_text('imported')\n",
        encoding="utf-8",
    )
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    seams.llm_queue = [
        _train_response(path="model.module_path", value=str(agent_module)),
        _train_response(path="output.predictions_name", value="agent-output"),
    ]
    research_module.run_research(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        config=source,
        budget_rounds=2,
        max_rounds=1,
    )
    result = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)

    assert result.rounds[0].status == "failed"
    assert seams.trained_configs == ["config_001.json"]
    assert not import_marker.exists()


def test_wrapper_value_error_rejects_invalid_parameter_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    seams.llm_queue = [
        _train_response(path="model.params.epochs", value=0),
        _train_response(path="model.params.epochs", value=0),
    ]

    research_module.run_research(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        config=source,
        budget_rounds=2,
        max_rounds=1,
    )
    result = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)

    assert result.rounds[0].status == "failed"
    assert "fixture_nn_params_invalid" in result.rounds[0].learning
    assert seams.trained_configs == ["config_001.json"]


def test_finish_null_recommendation_and_early_finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    seams.llm_queue = [_finish_response(candidate=None)]

    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=8, max_rounds=1
    )
    result = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert result.stop_reason == ar_types.STOP_REASON_AGENT_FINISHED
    assert result.recommendation == {"config": None, "unavailable": True}
    assert result.champion is not None
    assert result.recommendation != result.champion
    assert len(seams.trained_configs) == 1
    with pytest.raises(ar_types.AgenticResearchValidationError, match="already_finished"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)

    from numereng.agentic_research.engine.closeout import evidence as closeout_evidence
    from numereng.features.experiments import get_experiment

    experiment = get_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID)
    summary = closeout_evidence.build_evidence(
        experiment=experiment, state=_state(experiment_dir), store_root=store_root
    )
    assert summary["holdout"] is None
    assert summary["recommendation"]["unavailable"] is True


def test_multi_seed_round_consumes_one_slot_and_cannot_exceed_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11), ("s1", 0.12), ("s2", 0.13), ("s3", 0.11)]
    seams.llm_queue = [_train_response(), _finish_response(candidate=None)]

    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    result = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert result.consumed_rounds == 2
    assert result.remaining_rounds == 0
    entries = _entries(experiment_dir)
    train_entries = [entry for entry in entries if entry["action"] == "train"]
    assert len(train_entries) == 3
    resume = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)
    assert resume.consumed_rounds == 2
    assert resume.stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED


def test_invalid_decision_consumes_slot_then_exhausted_resume_gets_one_finish_only_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    seams.llm_queue = ["not-json", "still-not-json", _finish_response(candidate=None)]

    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    failed = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert failed.consumed_rounds == 2
    assert failed.remaining_rounds == 0
    assert failed.stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED

    finished = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)
    assert len(seams.llm_prompts) == 3
    assert finished.consumed_rounds == 2
    assert finished.stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED
    assert finished.recommendation == {"config": None, "unavailable": True}
    assert _state(experiment_dir)["finish_resolved"] is True


def test_explicit_budget_extension_restarts_exhausted_search_but_agent_finish_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11), ("run-s1", 0.12), ("run-s2", 0.12), ("run-s3", 0.12)]
    seams.llm_queue = [_finish_response(candidate=None), _train_response(path="data.feature_set", value="medium")]

    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=1, max_rounds=1
    )
    exhausted = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)
    assert exhausted.stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED

    extended = research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, budget_rounds=2, max_rounds=1
    )
    assert extended.consumed_rounds == 2
    assert len(seams.trained_configs) == 4


def test_seed_only_train_and_parent_traversal_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seed_only = json.loads(_train_response())
    seed_only["changes"] = []
    parsed = llm.parse_llm_response(json.dumps(seed_only))
    assert parsed.decision.seeds == (1, 2, 3)
    assert parsed.decision.changes == ()

    store_root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    seams.llm_queue = [
        _train_response(parent="../../outside.json"),
        _train_response(parent="/tmp/outside.json"),
    ]
    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    rejected = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert rejected.rounds[0].status == "failed"
    assert seams.trained_configs == ["config_001.json"]


def test_resume_rejects_program_baseline_and_dataset_identity_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=3, max_rounds=1
    )

    program_path = experiment_dir / "agentic_research" / "PROGRAM.md"
    program_path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ar_types.AgenticResearchValidationError, match="program_mismatch"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    program_path.write_text(PROGRAM + "\n", encoding="utf-8")

    pinned = experiment_dir / "configs" / source.name
    pinned_bytes = pinned.read_bytes()
    payload = json.loads(pinned.read_text(encoding="utf-8"))
    payload["model"]["params"]["epochs"] = 3
    _write_json(pinned, payload)
    with pytest.raises(ar_types.AgenticResearchValidationError, match="baseline_identity_mismatch"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    pinned.write_bytes(pinned_bytes)

    validation = store_root / "datasets" / "v5.2" / "validation.parquet"
    changed_validation = pd.read_parquet(validation)
    changed_validation.loc[0, "target"] = 0.123456
    changed_validation.to_parquet(validation)
    with pytest.raises(ar_types.AgenticResearchValidationError, match="evaluation_identity_mismatch"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)


def test_resume_rejects_changed_benchmark_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    research_module.run_research(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        config=source,
        budget_rounds=3,
        max_rounds=1,
    )
    benchmark = store_root / "datasets" / "baselines" / "active_benchmark" / "predictions.parquet"
    benchmark.write_bytes(benchmark.read_bytes() + b"changed")

    with pytest.raises(ar_types.AgenticResearchValidationError, match="evaluation_identity_mismatch"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)


def test_unscored_run_is_not_completed_ranked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]

    original_train = research_module.train_experiment

    def train_unscored(**kwargs: object) -> ExperimentTrainResult:
        trained = original_train(**kwargs)
        (store_root / "runs" / trained.run_id / "metrics.json").write_text("{}", encoding="utf-8")
        seams.rows = [row for row in seams.rows if row.run_id != trained.run_id]
        return trained

    monkeypatch.setattr(research_module, "train_experiment", train_unscored)
    score_calls = 0

    def score_then_recover(**kwargs: object) -> ExperimentScoreRoundResult:
        nonlocal score_calls
        score_calls += 1
        if score_calls == 2:
            run_dir = store_root / "runs" / "run-base"
            (run_dir / "metrics.json").write_text(json.dumps({"bmc_last_200_eras": {"mean": 0.11}}), encoding="utf-8")
            seams.add_row("run-base", 0.11)
        return ExperimentScoreRoundResult(
            experiment_id=EXPERIMENT_ID,
            round=str(kwargs.get("round")),
            stage="post_training_full",
            run_ids=("run-base",),
        )

    monkeypatch.setattr(research_module, "score_experiment_round", score_then_recover)
    result = research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=3, max_rounds=1
    )
    assert result.rounds[0].status == "failed"
    assert _state(experiment_dir)["champion"] is None
    assert _entries(experiment_dir)[0]["status"] == "failed"
    recovered = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert recovered.rounds[0].status == "completed", recovered.rounds[0].learning
    assert recovered.champion is not None
    assert seams.trained_configs == ["config_001.json"]


def test_interrupted_unfinished_run_keeps_slot_and_is_not_relaunched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    _install_seams(monkeypatch, store_root)
    train_calls = 0

    def interrupt_after_manifest(**kwargs: object) -> ExperimentTrainResult:
        nonlocal train_calls
        train_calls += 1
        config_path = kwargs["config_path"]
        assert isinstance(config_path, Path)
        run_id = boundary.intended_run_id(config_path)
        run_dir = store_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(
            json.dumps({"status": "RUNNING", "experiment_id": EXPERIMENT_ID}),
            encoding="utf-8",
        )
        raise KeyboardInterrupt

    monkeypatch.setattr(research_module, "train_experiment", interrupt_after_manifest)
    interrupted = research_module.run_research(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        config=source,
        budget_rounds=2,
        max_rounds=1,
    )
    assert interrupted.interrupted is True
    assert interrupted.consumed_rounds == 1

    monkeypatch.setattr(
        research_module,
        "train_experiment",
        lambda **_kwargs: pytest.fail("unfinished run was relaunched"),
    )
    recovered = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)

    assert recovered.rounds[0].status == "failed"
    assert "unfinished_model_unsafe_to_resume" in recovered.rounds[0].learning
    assert recovered.consumed_rounds == 1
    assert train_calls == 1
    assert _state(experiment_dir)["status"] == "stopped"
    assert _state(experiment_dir)["next_round_number"] == 2
    assert _state(experiment_dir).get("pending_round") is None


def test_multi_seed_resume_preserves_completed_seed_outcomes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.10)]
    seams.llm_queue = [_train_response()]
    research_module.run_research(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        config=source,
        budget_rounds=3,
        max_rounds=1,
    )

    seed_train_calls: list[int] = []

    def train_seed(**kwargs: object) -> ExperimentTrainResult:
        config_path = kwargs["config_path"]
        assert isinstance(config_path, Path)
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        seed = int(payload["model"]["params"]["seed"])
        seed_train_calls.append(seed)
        run_id = boundary.intended_run_id(config_path)
        run_dir = store_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        status = "RUNNING" if seed == 2 else "FINISHED"
        (run_dir / "run.json").write_text(
            json.dumps({"status": status, "experiment_id": EXPERIMENT_ID}),
            encoding="utf-8",
        )
        if seed == 2:
            raise KeyboardInterrupt
        metric = 0.10 + seed / 100
        (run_dir / "metrics.json").write_text(
            json.dumps({"bmc_last_200_eras": {"mean": metric}}),
            encoding="utf-8",
        )
        seams.add_row(run_id, metric)
        return ExperimentTrainResult(
            experiment_id=EXPERIMENT_ID,
            run_id=run_id,
            predictions_path=run_dir / "predictions.parquet",
            results_path=run_dir / "results.json",
        )

    monkeypatch.setattr(research_module, "train_experiment", train_seed)
    interrupted = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert interrupted.interrupted is True
    assert seed_train_calls == [1, 2]

    resumed = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert resumed.rounds[0].status == "completed"
    assert seed_train_calls == [1, 2, 3]
    assert resumed.consumed_rounds == 2

    seams.llm_queue = [_finish_response(candidate=None)]
    resumed_again = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    assert resumed_again.rounds[0].status == "completed"
    assert resumed_again.stop_reason == ar_types.STOP_REASON_AGENT_FINISHED
    assert seed_train_calls == [1, 2, 3]
    assert _state(experiment_dir)["consumed_rounds"] == 3
    completed_seeds = [
        entry for entry in _entries(experiment_dir) if entry["action"] == "train" and entry["status"] == "completed"
    ]
    assert sorted(entry["seed"] for entry in completed_seeds) == [1, 3]


def test_horizon_derived_and_embargo_is_at_least_required(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11), ("run-60", 0.10)]
    seams.llm_queue = [_train_response(path="data.target_col", value="target_cyrusd_60")]

    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=5, max_rounds=1
    )
    research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, max_rounds=1)
    generated = next(path for path in (experiment_dir / "configs").glob("config_002*.json"))
    payload = json.loads(generated.read_text(encoding="utf-8"))
    assert payload["data"]["target_horizon"] == "60d"
    assert payload["data"]["embargo_eras"] == default_embargo_for_horizon("60d")
    assert payload["data"]["scoring_targets"] == ["target_ender_20"]


def test_parse_train_and_finish_without_legacy_fields() -> None:
    train = llm.parse_llm_response(_train_response())
    assert train.decision.action == "train"
    assert train.decision.changes[0].reason == ""
    assert train.round_markdown == "Medium features looked promising."
    finish = llm.parse_llm_response(_finish_response(candidate=None))
    assert finish.decision.action == "finish"
    assert finish.decision.candidate_config is None


def test_nn_wrapper_seed_path_is_seed_not_guessed_random_state() -> None:
    module = Path("src/numereng/features/models/custom_models/residual_mlp.py")
    if not module.is_file():
        pytest.skip("residual_mlp wrapper is not present")
    payload = {
        "model": {
            "type": "residual_mlp",
            "module_path": str(module),
            "params": {"seed": 42, "epochs": 1, "benchmark_col": "bench"},
        }
    }
    try:
        assert boundary.resolve_seed_path_from_config(payload) == "model.params.seed"
    except ar_types.AgenticResearchValidationError as exc:
        if "custom_module_load_failed" in str(exc) or "not_supported" in str(exc):
            pytest.skip(str(exc))
        raise


def test_catalog_rejects_missing_local_dataset(tmp_path: Path) -> None:
    payload = _nn_style_config()
    with pytest.raises(ar_types.AgenticResearchValidationError, match="feature_catalog_missing"):
        boundary.resolve_research_catalog(payload, data_root=tmp_path / "missing")


@pytest.mark.parametrize("profile", ["simple", "full_history_refit"])
def test_catalog_rejects_non_comparable_training_profiles_before_dataset_access(tmp_path: Path, profile: str) -> None:
    payload = _nn_style_config()
    payload["training"] = {"engine": {"profile": profile}}

    with pytest.raises(ar_types.AgenticResearchValidationError, match=f"profile_unsupported:{profile}"):
        boundary.resolve_research_catalog(payload, data_root=tmp_path / "missing")


@pytest.mark.parametrize("evaluation_target", ["target_ender_20", "target_ender_60"])
def test_common_population_filters_partial_horizon_labels_and_scores_real_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evaluation_target: str
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    merge_experiment_metadata(
        store_root=store_root,
        experiment_id=EXPERIMENT_ID,
        updates={ar_types.EVALUATION_TARGET_METADATA_KEY: evaluation_target},
    )
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    metadata = json.loads((experiment_dir / "experiment.json").read_text(encoding="utf-8"))["metadata"]
    evaluation = metadata[ar_types.EVALUATION_METADATA_KEY]
    monkeypatch.setattr(scoring_run_service, "DEFAULT_DATASETS_DIR", store_root / "datasets")
    era_filter = scoring_run_service._common_evaluation_filter(evaluation)

    version_root = store_root / "datasets" / "v5.2"
    source_frame = pd.concat(
        [pd.read_parquet(version_root / name) for name in ("train.parquet", "validation.parquet")],
        ignore_index=True,
    )
    expected = source_frame.dropna(subset=evaluation["admitted_targets"])
    expected = expected[expected["era"].astype(str).isin(era_filter.eras)].copy()
    assert len(expected) == len(era_filter.row_keys or ())
    assert not expected["era"].isin(["0326", "0327", "0328", "0329", "0330"]).any()

    predictions = expected[["id", "era", "target_cyrusd_20"]].copy()
    predictions["prediction"] = expected.groupby("era")["feature_f1"].rank(pct=True)
    predictions_path = tmp_path / "common_predictions.parquet"
    predictions.to_parquet(predictions_path, index=False)

    class _Client:
        def download_dataset(self, filename: str, *, dest_path: str | None = None, round_num: int | None = None) -> str:
            del round_num
            return dest_path or filename

    summaries, provenance, _frames = scoring_metrics.score_prediction_file_with_details(
        predictions_path,
        ["prediction"],
        "target_cyrusd_20",
        [evaluation_target],
        "v5.2",
        True,
        client=_Client(),  # type: ignore[arg-type]
        feature_set="small",
        feature_source_paths=(version_root / "train.parquet", version_root / "validation.parquet"),
        dataset_scope="train_plus_validation",
        benchmark_model="prediction",
        benchmark_name="active_benchmark",
        benchmark_data_path=store_root / "datasets" / "baselines" / "active_benchmark" / "predictions.parquet",
        meta_model_data_path=version_root / "meta_model.parquet",
        include_feature_neutral_metrics=False,
        scoring_policy=default_scoring_policy(),
        era_filter=era_filter,
        data_root=store_root / "datasets",
    )
    suffix = "_ender60" if evaluation_target == "target_ender_60" else ""
    assert evaluation["payout_target"] == evaluation_target
    assert evaluation["primary_metric"] == f"bmc_last_200_eras{suffix}.mean"
    assert evaluation["scoring_targets"] == [evaluation_target]
    assert summaries[f"bmc_last_200_eras{suffix}"].loc["prediction", "mean"] == pytest.approx(
        summaries[f"bmc{suffix}"].loc["prediction", "mean"]
    )
    if suffix:
        assert summaries["bmc_last_200_eras_ender60"].loc["prediction", "mean"] == pytest.approx(
            -summaries["bmc_last_200_eras"].loc["prediction", "mean"]
        )
    assert provenance["joins"]["predictions_rows"] == len(expected)


def test_holdout_is_frozen_from_common_population_before_first_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch, holdout_n_eras=4, holdout_era_gap=2)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("run-base", 0.11)]
    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    metadata = json.loads((experiment_dir / "experiment.json").read_text(encoding="utf-8"))["metadata"]
    evaluation = metadata[ar_types.EVALUATION_METADATA_KEY]
    frozen = metadata["agentic_research_holdout"]
    assert frozen["fingerprint"]
    assert frozen["sealed"] is False
    assert set(frozen["holdout_eras"]).isdisjoint(evaluation["search_eras"])
    assert set(frozen["gap_eras"]).isdisjoint(evaluation["search_eras"])
    assert evaluation["evaluation_eras"] == evaluation["search_eras"][-200:]

    monkeypatch.setattr(scoring_run_service, "DEFAULT_DATASETS_DIR", store_root / "datasets")
    holdout_filter = scoring_run_service._common_evaluation_filter(
        evaluation, eras_override=frozenset(frozen["holdout_eras"])
    )
    assert len(holdout_filter.row_keys or ()) == 16


# --------------------------------------------------------------------------- #
# Final review regressions
# --------------------------------------------------------------------------- #


def test_failed_baseline_materialization_cannot_exceed_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.llm_queue = [_finish_response(candidate=None)]

    def fail_baseline(*_args: object, **_kwargs: object) -> Path:
        raise ar_types.AgenticResearchValidationError("fixture_config_materialization_failed")

    monkeypatch.setattr(boundary, "baseline_config", fail_baseline)
    result = research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=1
    )
    assert result.consumed_rounds == 1
    assert [item.action for item in result.rounds] == ["baseline", "finish"]
    assert result.stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED
    assert result.recommendation == {"config": None, "unavailable": True}
    assert _state(experiment_dir)["finish_resolved"] is True
    again = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)
    assert again.consumed_rounds == 1 and not again.rounds
    assert len(seams.llm_prompts) == 1


def test_last_slot_voluntary_finish_rejects_extension_without_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("baseline", 0.11)]
    seams.llm_queue = [_finish_response(candidate=None)]
    result = research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2
    )
    assert result.stop_reason == ar_types.STOP_REASON_AGENT_FINISHED
    manifest = experiment_dir / "experiment.json"
    before = manifest.read_bytes()
    with pytest.raises(ar_types.AgenticResearchValidationError, match="already_finished"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, budget_rounds=3)
    assert manifest.read_bytes() == before
    assert len(seams.trained_configs) == 1


def test_terminal_training_failure_advances_once_and_retains_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.llm_queue = [_finish_response(candidate=None)]
    calls: list[str] = []

    def fail_after_manifest(**kwargs: object) -> ExperimentTrainResult:
        config_path = kwargs["config_path"]
        assert isinstance(config_path, Path)
        run_id = boundary.intended_run_id(config_path)
        calls.append(run_id)
        _write_json(store_root / "runs" / run_id / "run.json", {"status": "FAILED", "experiment_id": EXPERIMENT_ID})
        raise TrainingError("fixture_fit_failed")

    monkeypatch.setattr(research_module, "train_experiment", fail_after_manifest)
    failed = research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    assert failed.rounds[0].status == "failed" and failed.next_round_number == 2
    assert _state(experiment_dir).get("pending_round") is None
    finished = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)
    assert finished.stop_reason == ar_types.STOP_REASON_AGENT_FINISHED
    assert len(calls) == 1
    assert (store_root / "runs" / calls[0] / "run.json").is_file()


def test_failed_finish_keeps_exhaustion_terminal_at_failure_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from numereng.agentic_research.engine.closeout import runner

    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("baseline", 0.11)]
    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=1, max_rounds=1
    )
    state_path = experiment_dir / "agentic_research" / "state.json"
    state = _state(experiment_dir)
    state["failed_rounds_counter"] = 4
    _write_json(state_path, state)
    seams.llm_queue = [RuntimeError("fixture_transport_unavailable")]
    result = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)
    assert result.stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED
    record = research_module.get_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID)
    runner._gate(record, _state(experiment_dir), allow_incomplete=False)
    again = research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)
    assert not again.rounds and len(seams.llm_prompts) == 1


@pytest.mark.parametrize("historical", ["runs", "sealed_holdout"])
def test_legacy_execution_evidence_cannot_be_adopted_or_unsealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, historical: str
) -> None:
    from numereng.features import holdout

    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    _install_seams(monkeypatch, store_root)
    manifest_path = experiment_dir / "experiment.json"
    manifest = json.loads(manifest_path.read_text())
    if historical == "runs":
        manifest["runs"] = ["historical-run"]
    else:
        spec = holdout.seal(holdout.build_spec(era_order=("1", "2", "3"), holdout_n_eras=1, era_gap=0))
        manifest["metadata"][holdout.METADATA_KEY] = spec.to_metadata()
    _write_json(manifest_path, manifest)
    before = manifest_path.read_bytes()
    with pytest.raises(ar_types.AgenticResearchValidationError, match="legacy_evidence_requires_new_experiment"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2)
    assert manifest_path.read_bytes() == before


def test_feature_catalog_checks_columns_and_pins_membership(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store_root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("baseline", 0.11)]
    features_path = store_root / "datasets" / "v5.2" / "features.json"
    features = json.loads(features_path.read_text())
    features["feature_sets"]["missing"] = ["feature_not_present"]
    _write_json(features_path, features)
    catalog = boundary.resolve_research_catalog(boundary.load_training_config_json(source))
    assert "missing" not in catalog["feature_sets"]
    assert catalog["evaluation"]["feature_exclusions"][0]["reason"] == "columns_missing"
    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    features["feature_sets"]["small"] = ["feature_f2"]
    _write_json(features_path, features)
    with pytest.raises(ar_types.AgenticResearchValidationError, match="evaluation_identity_mismatch"):
        research_module.run_research(store_root=store_root, experiment_id=EXPERIMENT_ID)


@pytest.mark.parametrize("tamper", ["missing", "overlap"])
def test_search_population_cannot_fall_back_to_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    store_root, experiment_dir, source = _setup(tmp_path, monkeypatch, holdout_n_eras=4, holdout_era_gap=2)
    seams = _install_seams(monkeypatch, store_root)
    seams.train_queue = [("baseline", 0.11)]
    research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=2, max_rounds=1
    )
    manifest_path = experiment_dir / "experiment.json"
    manifest = json.loads(manifest_path.read_text())
    evaluation = manifest["metadata"][ar_types.EVALUATION_METADATA_KEY]
    if tamper == "missing":
        evaluation.pop("search_eras")
    else:
        evaluation["search_eras"] = evaluation["population_eras"]
    _write_json(manifest_path, manifest)
    with pytest.raises(TrainingError, match="holdout_overlap"):
        scoring_run_service._resolve_loop_visible_era_filter(
            store_root=store_root, run_manifest={"experiment_id": EXPERIMENT_ID}
        )


# --------------------------------------------------------------------------- #
# Explicit evaluation target: selection, diagnostic identity, and resume
# --------------------------------------------------------------------------- #


def test_explicit_target_drives_report_and_reuse_without_native_fallback(tmp_path: Path) -> None:
    from numereng.agentic_research.engine import context
    from numereng.features.experiments.service import link_run_to_experiment

    root = tmp_path / ".numereng"
    experiment = create_experiment(store_root=root, experiment_id=EXPERIMENT_ID)
    experiment = merge_experiment_metadata(
        store_root=root,
        experiment_id=EXPERIMENT_ID,
        updates={
            ar_types.EVALUATION_METADATA_KEY: {
                "payout_target": "target_ender_60",
                "primary_metric": "bmc_last_200_eras_ender60.mean",
            }
        },
    )
    for run_id, native, ender20, ender60 in (
        ("a", "target_ender_60", 0.9, -0.1),
        ("b", "target_cyrusd_20", 0.1, 0.2),
    ):
        _write_json(root / "runs" / run_id / "run.json", {"data": {"target_col": native}, "status": "FINISHED"})
        _write_json(
            root / "runs" / run_id / "metrics.json",
            {
                "bmc_last_200_eras": {"mean": ender20},
                "bmc_last_200_eras_ender60": {"mean": ender60},
                "bmc_ender60": {"mean": ender60},
                "fnc": {"mean": 0.8},
                "fnc_ender60": {"mean": -0.2},
            },
        )
        link_run_to_experiment(root=root, manifest_path=experiment.manifest_path, run_id=run_id)
    report = context.safe_report(root=root, experiment_id=EXPERIMENT_ID)
    assert report is not None
    assert [row.run_id for row in report.rows] == ["b", "a"]
    assert [row.bmc_last_200_eras_mean for row in report.rows] == [0.2, -0.1]
    assert [row.fnc_mean for row in report.rows] == [-0.2, 0.8]
    assert all(row.cwmm_mean is None for row in report.rows)
    _write_json(root / "runs" / "b" / "metrics.json", {"bmc_last_200_eras": {"mean": 0.9}, "fnc": {"mean": 0.8}})
    assert context.run_primary_metric_from_disk(root=root, run_id="b", experiment=experiment) is None
    assert (
        context.common_target_metric(
            root=root, run_id="b", experiment=experiment, metric="fnc", metrics={"fnc": {"mean": 0.8}}
        )
        is None
    )


def test_explicit_evaluation_target_is_pinned_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, experiment_dir, source = _setup(tmp_path, monkeypatch)
    experiment = merge_experiment_metadata(
        store_root=root,
        experiment_id=EXPERIMENT_ID,
        updates={ar_types.EVALUATION_TARGET_METADATA_KEY: "target_ender_60"},
    )
    experiment = research_module._prepare_program_startup(
        root=root, experiment=experiment, config=source, budget_rounds=2
    )
    research_module._compare_resume_identity(experiment, config=source)
    original = experiment.metadata[ar_types.EVALUATION_METADATA_KEY]
    alternate = boundary.resolve_research_catalog(boundary.load_training_config_json(source))["evaluation"]
    assert original["fingerprint"] != alternate["fingerprint"]
    experiment = merge_experiment_metadata(
        store_root=root,
        experiment_id=EXPERIMENT_ID,
        updates={ar_types.EVALUATION_TARGET_METADATA_KEY: "target_ender_20"},
    )
    with pytest.raises(ar_types.AgenticResearchValidationError, match="evaluation_identity_mismatch"):
        research_module._compare_resume_identity(experiment, config=source)


def test_catalog_excludes_untrainable_teacher_folds_and_rebuilds_exact_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _experiment_dir, source = _setup(tmp_path, monkeypatch)
    version = root / "datasets/v5.2"
    labels = pd.concat([pd.read_parquet(version / name) for name in ("train.parquet", "validation.parquet")])
    teacher = labels.loc[(labels["era"] >= "0160") & (labels.index % 4 != 0), ["id", "era"]].copy()
    teacher["prediction"] = [index % 7 / 7 for index in range(len(teacher))]
    teacher_path = tmp_path / "teacher.parquet"
    teacher.to_parquet(teacher_path, index=False)
    payload = boundary.load_training_config_json(source)
    payload["model"]["x_groups"] = ["features", "baseline"]
    payload["model"]["baseline"] = {"name": "teacher", "pred_col": "prediction", "predictions_path": str(teacher_path)}
    catalog = boundary.resolve_research_catalog(payload, evaluation_target="target_ender_60")
    evaluation = catalog["evaluation"]
    assert evaluation["population_eras"][0] == "0313"
    assert evaluation["excluded_model_validation_eras"] == [f"{i:04d}" for i in range(157, 313)]
    expected = labels.dropna(subset=evaluation["admitted_targets"])
    expected = expected.loc[expected["id"].isin(teacher["id"]) & expected["era"].isin(evaluation["population_eras"])]
    assert evaluation["population_rows"] == len(expected)
    monkeypatch.setattr(scoring_run_service, "DEFAULT_DATASETS_DIR", root / "datasets")
    era_filter = scoring_run_service._common_evaluation_filter(evaluation)
    assert era_filter.row_keys == frozenset(f"{era}\0{row_id}" for era, row_id in zip(expected["era"], expected["id"]))
    assert era_filter.population_fingerprint == evaluation["population_fingerprint"]
    teacher["prediction"] += 0.01
    teacher.to_parquet(teacher_path, index=False)
    with pytest.raises(TrainingError, match="model_baseline_identity_mismatch"):
        scoring_run_service._common_evaluation_filter(evaluation)
