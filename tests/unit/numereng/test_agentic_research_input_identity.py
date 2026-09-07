"""Acceptance checks for fixed model inputs and honest research partitions.

USAGE:
    uv run pytest tests/unit/numereng/test_agentic_research_input_identity.py -q
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from numereng.agentic_research.engine import boundary, context, loop
from numereng.agentic_research.engine import types as ar_types
from numereng.config.training import load_training_config_json
from numereng.features import holdout
from numereng.features.experiments import ExperimentTrainResult, get_experiment
from numereng.features.scoring import run_service
from numereng.features.training.errors import TrainingError
from numereng.features.training.service import resolve_model_baseline_identity
from tests.unit.numereng.test_agentic_research_program_workflow import EXPERIMENT_ID, _setup

# --------------------------------------------------------------------------- #
# Real config, baseline parquet, and evaluator startup (no model execution)
# --------------------------------------------------------------------------- #


def _initialize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store, experiment_dir, source = _setup(tmp_path, monkeypatch, holdout_n_eras=4, holdout_era_gap=2)
    baseline_dir = tmp_path / "model-inputs"
    baseline_dir.mkdir()
    baseline = baseline_dir / "predictions.parquet"
    pd.DataFrame({"id": ["id0"], "era": ["0001"], "prediction": [0.25]}).to_parquet(baseline, index=False)
    payload = json.loads(source.read_text())
    payload["output"] = {"baselines_dir": str(baseline_dir)}
    payload["model"].update(
        {
            "x_groups": ["features", "baseline"],
            "baseline": {"name": "fixed_model", "predictions_path": "predictions.parquet", "pred_col": "prediction"},
            "target_transform": {
                "type": "subtract_benchmark_zscore",
                "benchmark_col": "prediction_fixed_model",
                "scale": 0.5,
            },
        }
    )
    source.write_text(json.dumps(payload))
    experiment = loop._prepare_program_startup(
        root=store,
        experiment=get_experiment(store_root=store, experiment_id=EXPERIMENT_ID),
        config=source,
        budget_rounds=3,
    )
    return store, experiment_dir, source, baseline, experiment


def _change_baseline(path: Path) -> None:
    frame = pd.read_parquet(path)
    frame["prediction"] = 0.75
    frame.to_parquet(path, index=False)


# --------------------------------------------------------------------------- #
# Fixed input identity at initialization, resume, execution, and scoring
# --------------------------------------------------------------------------- #


def test_model_baseline_hash_uses_training_relative_path_and_detects_resume_change(tmp_path, monkeypatch):
    _, _, source, baseline, experiment = _initialize(tmp_path, monkeypatch)
    identity = experiment.metadata[ar_types.EVALUATION_METADATA_KEY]["model_baseline"]
    assert identity == {
        "name": "fixed_model",
        "pred_col": "prediction",
        "predictions_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
    }
    loop._compare_resume_identity(experiment, config=source)
    _change_baseline(baseline)
    with pytest.raises(ar_types.AgenticResearchValidationError, match="evaluation_identity_mismatch"):
        loop._compare_resume_identity(experiment, config=source)


@pytest.mark.parametrize("pending", [False, True])
def test_same_invocation_changed_baseline_blocks_training_or_pending_run_reuse(tmp_path, monkeypatch, pending):
    store, _, source, baseline, experiment = _initialize(tmp_path, monkeypatch)
    _change_baseline(baseline)
    monkeypatch.setattr(loop, "train_experiment", lambda **_: pytest.fail("changed input reached training"))
    monkeypatch.setattr(loop, "_assert_pending_run_resumable", lambda *_, **__: pytest.fail("changed input reused"))
    monkeypatch.setattr(loop, "_pending_seed_outcome", lambda *_: {"run_id": "saved-run"} if pending else None)
    with pytest.raises(ar_types.AgenticResearchValidationError, match="model_baseline_identity_mismatch"):
        loop._train_and_score(store, experiment, {}, "r002", source, seed_key="42")


def test_baseline_changed_during_training_is_rejected_before_score(tmp_path, monkeypatch):
    store, _, source, baseline, experiment = _initialize(tmp_path, monkeypatch)

    def train(**_):
        _change_baseline(baseline)
        return ExperimentTrainResult(
            experiment_id=EXPERIMENT_ID,
            run_id="new-run",
            predictions_path=store / "runs" / "new-run" / "predictions.parquet",
            results_path=store / "runs" / "new-run" / "results.json",
        )

    monkeypatch.setattr(loop, "train_experiment", train)
    monkeypatch.setattr(loop, "freeze_experiment_holdout", lambda **_: None)
    monkeypatch.setattr(loop, "score_experiment_round", lambda **_: pytest.fail("changed input reached scoring"))
    with pytest.raises(ar_types.AgenticResearchValidationError, match="model_baseline_identity_mismatch"):
        loop._train_and_score(store, experiment, {}, "r002", source, seed_key="42")


@pytest.mark.parametrize("heldout", [False, True])
def test_persisted_scoring_and_closeout_reject_changed_model_baseline(tmp_path, monkeypatch, heldout):
    store, _, source, baseline, experiment = _initialize(tmp_path, monkeypatch)
    run_dir = store / "runs" / "saved-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"experiment_id": EXPERIMENT_ID, "status": "FINISHED"}))
    (run_dir / "resolved.json").write_text(source.read_text())
    monkeypatch.setattr(run_service, "DEFAULT_DATASETS_DIR", store / "datasets")
    monkeypatch.setattr(run_service, "run_scoring", lambda **_: pytest.fail("changed input reached scoring"))
    _change_baseline(baseline)
    with pytest.raises(TrainingError, match="model_baseline_identity_mismatch"):
        if heldout:
            spec = holdout.spec_from_metadata(experiment.metadata[holdout.METADATA_KEY])
            run_service.score_run_eras(
                run_id="saved-run", store_root=store, era_filter=holdout.restriction_filter(spec)
            )
        else:
            run_service.score_run(run_id="saved-run", store_root=store)


def test_pinned_baseline_cannot_be_removed_and_missing_file_is_explicit(tmp_path, monkeypatch):
    store, _, source, baseline, experiment = _initialize(tmp_path, monkeypatch)
    resolved = load_training_config_json(source)
    resolved["model"]["x_groups"] = ["features"]
    with pytest.raises(TrainingError, match="model_baseline_identity_mismatch"):
        run_service._assert_frozen_model_baseline_identity(
            store_root=store, run_manifest={"experiment_id": EXPERIMENT_ID}, resolved=resolved
        )
    baseline.unlink()
    with pytest.raises(ar_types.AgenticResearchValidationError, match="model_baseline_invalid:.*unreadable"):
        boundary.assert_model_baseline_identity(experiment, load_training_config_json(source))


def test_no_baseline_models_need_no_auxiliary_identity():
    assert resolve_model_baseline_identity({"model": {"type": "fixture_nn", "x_groups": ["features"]}}) is None


# --------------------------------------------------------------------------- #
# Proposal model semantics and actual ranking/holdout metadata
# --------------------------------------------------------------------------- #


def test_proposal_contains_fixed_model_semantics_once_without_mutation_authority(tmp_path, monkeypatch):
    store, _, source, _, experiment = _initialize(tmp_path, monkeypatch)
    payload = load_training_config_json(source)
    assembled = context.build_context(root=store, experiment=experiment, report=None, state={})
    fixed = assembled["fixed_model"]
    assert fixed["type"] == "fixture_nn"
    assert fixed["module_path"] == payload["model"]["module_path"]
    assert fixed["x_groups"] == ["features", "baseline"]
    assert fixed["baseline"] == payload["model"]["baseline"]
    assert fixed["target_transform"] == payload["model"]["target_transform"]
    assert "params" not in fixed
    assert all("target_transform" not in item["config"].get("model", {}) for item in assembled["configs"])
    assert "model.target_transform" not in assembled["allowed_change_paths"]
    assert "model.baseline" not in assembled["allowed_change_paths"]
    assert len(json.dumps(assembled)) < ar_types.MAX_TOTAL_CONTEXT_CHARS


def test_holdout_partition_reports_actual_window_and_rejects_resume_partition_change(tmp_path, monkeypatch):
    _, experiment_dir, source, _, experiment = _initialize(tmp_path, monkeypatch)
    evaluation = experiment.metadata[ar_types.EVALUATION_METADATA_KEY]
    assert evaluation["population_eras"] == [f"{era:04d}" for era in range(157, 326)]
    assert evaluation["search_eras"] == [f"{era:04d}" for era in range(157, 320)]
    assert evaluation["evaluation_eras"] == evaluation["search_eras"]
    assert evaluation["last_n_eras"] == 163
    assert evaluation["holdout_fingerprint"] == experiment.metadata[holdout.METADATA_KEY]["fingerprint"]
    before_partition = deepcopy(evaluation)
    boundary.refresh_evaluation_partition(before_partition)
    assert before_partition["last_n_eras"] == 169
    assert before_partition["fingerprint"] != evaluation["fingerprint"]
    loop._compare_resume_identity(experiment, config=source)
    manifest = experiment_dir / "experiment.json"
    metadata = json.loads(manifest.read_text())
    metadata["metadata"][ar_types.EVALUATION_METADATA_KEY]["search_eras"].append("0325")
    manifest.write_text(json.dumps(metadata))
    tampered = get_experiment(store_root=experiment_dir.parents[1], experiment_id=EXPERIMENT_ID)
    with pytest.raises(ar_types.AgenticResearchValidationError, match="evaluation_identity_mismatch"):
        loop._compare_resume_identity(tampered, config=source)
