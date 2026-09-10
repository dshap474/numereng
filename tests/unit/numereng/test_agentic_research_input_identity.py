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
    frame = pd.concat(
        [
            pd.read_parquet(store / "datasets/v5.2" / name, columns=["id", "era"])
            for name in ("train.parquet", "validation.parquet")
        ],
        ignore_index=True,
    )
    frame["prediction"] = 0.25
    frame.to_parquet(baseline, index=False)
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


# --------------------------------------------------------------------------- #
# Sealed holdout lifecycle
# --------------------------------------------------------------------------- #


def _sealed_case(tmp_path, monkeypatch):
    from numereng.agentic_research.engine import aggregate, memory
    from numereng.agentic_research.engine.closeout import evidence
    from tests.unit.numereng.test_agentic_research_program_workflow import _finish_response, _install_seams

    store, _, source = _setup(tmp_path, monkeypatch, holdout_n_eras=4, holdout_era_gap=2)
    seams = _install_seams(monkeypatch, store)
    seams.train_queue = [("baseline", 0.11)]
    loop.run_research(store_root=store, experiment_id=EXPERIMENT_ID, config=source, budget_rounds=1, max_rounds=1)
    first_candidate = seams.trained_configs[0]
    seams.llm_queue = [_finish_response(candidate=first_candidate)]
    finished = loop.run_research(store_root=store, experiment_id=EXPERIMENT_ID)
    assert finished.stop_reason == ar_types.STOP_REASON_BUDGET_EXHAUSTED
    assert finished.recommendation["config"] == first_candidate

    monkeypatch.setattr(evidence, "score_run_eras", lambda **_: {"bmc_last_200_eras": {"mean": 0.10}})
    experiment = get_experiment(store_root=store, experiment_id=EXPERIMENT_ID)
    state = memory.load_state(memory.state_path(experiment))
    first = evidence.build_evidence(experiment=experiment, state=state, store_root=store)
    assert first["holdout"]["sealed"] is True
    experiment = get_experiment(store_root=store, experiment_id=EXPERIMENT_ID)
    groups = aggregate.aggregate_recipes(
        memory.journal_all(experiment),
        configs=aggregate.load_config_cache(memory.configs_dir(experiment)),
        seed_path=boundary.seed_change_path(experiment),
    )
    return store, experiment, state, first, groups[0], seams


@pytest.mark.parametrize("budget", [None, 2])
def test_sealed_holdout_blocks_continuation_without_mutation_and_preserves_closeout(tmp_path, monkeypatch, budget):
    from numereng.agentic_research.engine.closeout import evidence

    store, experiment, state, first, _, seams = _sealed_case(tmp_path, monkeypatch)
    experiment_dir = experiment.manifest_path.parent
    before = {
        str(path.relative_to(experiment_dir)): path.read_bytes() for path in experiment_dir.rglob("*") if path.is_file()
    }
    monkeypatch.setattr(loop, "train_experiment", lambda **_: pytest.fail("sealed experiment reached training"))
    with pytest.raises(ar_types.AgenticResearchValidationError, match="agentic_research_holdout_sealed"):
        loop.run_research(store_root=store, experiment_id=EXPERIMENT_ID, budget_rounds=budget)
    after = {
        str(path.relative_to(experiment_dir)): path.read_bytes() for path in experiment_dir.rglob("*") if path.is_file()
    }
    assert after == before
    assert len(seams.trained_configs) == 1
    status = loop.get_research_status(store_root=store, experiment_id=EXPERIMENT_ID)
    assert status.recommendation == state["recommendation"]
    monkeypatch.setattr(evidence, "score_run_eras", lambda **_: pytest.fail("sealed evidence was rescored"))
    assert evidence.build_evidence(experiment=experiment, state=state, store_root=store)["holdout"] == first["holdout"]


@pytest.mark.parametrize("mismatch", ["candidate_recipe", "candidate_runs", "fingerprint", "missing", "corrupt"])
def test_sealed_record_refuses_wrong_candidate_or_missing_corrupt_evidence(tmp_path, monkeypatch, mismatch):
    from dataclasses import replace

    from numereng.agentic_research.engine import memory
    from numereng.agentic_research.engine.closeout import evidence
    from numereng.agentic_research.engine.closeout import types as ct

    store, experiment, _, _, group, _ = _sealed_case(tmp_path, monkeypatch)
    path = memory.agentic_dir(experiment) / ct.CLOSEOUT_DIRNAME / ct.CLOSEOUT_HOLDOUT_FILENAME
    if mismatch == "candidate_recipe":
        group = replace(group, recipe_key="another-recipe")
    elif mismatch == "candidate_runs":
        group = replace(group, run_ids=("another-run",))
    elif mismatch == "fingerprint":
        record = json.loads(path.read_text())
        record["fingerprint"] = "another-population"
        path.write_text(json.dumps(record))
    elif mismatch == "missing":
        path.unlink()
    else:
        path.write_text("{broken")
    before = path.read_bytes() if path.exists() else None
    monkeypatch.setattr(evidence, "score_run_eras", lambda **_: pytest.fail("sealed evidence was rescored"))
    with pytest.raises(ct.CloseoutError, match="holdout_reuse_blocked:record_"):
        evidence._open_holdout(experiment=experiment, believed_best=group, store_root=store)
    assert (path.read_bytes() if path.exists() else None) == before
