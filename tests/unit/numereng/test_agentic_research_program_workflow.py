"""Program-based agentic research: paragraph + config + budget, train/finish, reservation.

USAGE:
    pytest tests/unit/numereng/test_agentic_research_program_workflow.py -q
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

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
)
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
    *, feature_set: str = "small", target: str = "target_cyrusd_20", seed: int = 42
) -> dict[str, object]:
    return {
        "data": {
            "data_version": "v5.2",
            "dataset_variant": "non_downsampled",
            "feature_set": feature_set,
            "target_col": target,
        },
        "model": {"type": "LGBMRegressor", "params": {"learning_rate": 0.01, "random_state": seed}},
        "training": {},
    }


def _write_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data_root = tmp_path / ".numereng" / "datasets"
    version_root = data_root / "v5.2"
    version_root.mkdir(parents=True)
    _write_json(version_root / "features.json", {"feature_sets": {"small": ["f1"], "medium": ["f1", "f2"]}})
    import pyarrow as pa
    import pyarrow.parquet as pq

    eras = [f"{index:04d}" for index in range(1, 13)]
    n = len(eras)
    table = pa.table(
        {
            "era": eras,
            "id": [f"id{index}" for index in range(n)],
            "target": [0.5] * n,
            "target_ender_20": [0.5] * n,
            "target_cyrusd_20": [0.5] * n,
            "target_cyrusd_60": [0.5] * n,
            "feature_f1": [0.0] * n,
        }
    )
    pq.write_table(table, version_root / "validation.parquet")
    monkeypatch.setattr(boundary, "DEFAULT_DATASETS_DIR", data_root)
    return data_root


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    _write_catalog(tmp_path, monkeypatch)
    store_root = tmp_path / ".numereng"
    experiment = create_experiment(store_root=store_root, experiment_id=EXPERIMENT_ID, name="Program")
    experiment_dir = experiment.manifest_path.parent
    program_path = experiment_dir / "agentic_research" / "PROGRAM.md"
    program_path.parent.mkdir(parents=True)
    program_path.write_text(PROGRAM + "\n", encoding="utf-8")
    source = tmp_path / "nn_config.json"
    _write_json(source, _nn_style_config())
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
    assert metadata[ar_types.SEED_PATH_METADATA_KEY] == "model.params.random_state"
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
    assert resume.stop_reason in {ar_types.STOP_REASON_BUDGET_EXHAUSTED, ar_types.STOP_REASON_AGENT_FINISHED}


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
    result = research_module.run_research(
        store_root=store_root, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=3, max_rounds=1
    )
    assert result.rounds[0].status == "failed"
    assert _state(experiment_dir)["champion"] is None
    assert _entries(experiment_dir)[0]["status"] == "failed"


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
