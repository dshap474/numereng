from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

from numereng.features.remote_ops import service as remote_service
from numereng.features.remote_ops import sync as remote_sync
from numereng.features.remote_ops.sync import SyncExecutionResult
from numereng.platform.remotes.contracts import SshRemoteTargetProfile


def _target() -> SshRemoteTargetProfile:
    return SshRemoteTargetProfile(
        id="pc",
        label="Windows PC",
        ssh_config_host="pc",
        shell="powershell",
        repo_root=r"C:\Users\<you>\remote-access\numereng",
        store_root=r"C:\Users\<you>\remote-access\numereng\.numereng",
    )


def _init_git_repo(repo_root: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_root, check=True, capture_output=True)


def _seed_staging_runs(staging_root: Path, run_manifests: dict[str, dict[str, object]]) -> Path:
    runs_root = staging_root / "runs"
    for run_id, manifest in run_manifests.items():
        run_dir = runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        (run_dir / "resolved.json").write_text(json.dumps({"seed": 7}), encoding="utf-8")
        (run_dir / "results.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({"bmc": {"mean": 0.08}}), encoding="utf-8")
    return runs_root


def _seed_existing_finished_run(
    store_root: Path,
    run_id: str = "run-a",
    *,
    experiment_id: str | None = None,
    predictions: bool = True,
    scoring: bool = False,
    seed: int = 1,
) -> Path:
    run_dir = store_root / "runs" / run_id
    run_dir.mkdir(parents=True)
    manifest: dict[str, object] = {"run_id": run_id, "status": "FINISHED"}
    if experiment_id is not None:
        manifest["experiment_id"] = experiment_id
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run_dir / "resolved.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps({"bmc": {"mean": 0.1}}), encoding="utf-8")
    if predictions:
        predictions_dir = run_dir / "artifacts" / "predictions"
        predictions_dir.mkdir(parents=True)
        (predictions_dir / "pred_target_ender_20_small_mod_s7.parquet").write_bytes(b"\x00")
    if scoring:
        scoring_dir = run_dir / "artifacts" / "scoring"
        scoring_dir.mkdir(parents=True)
        (scoring_dir / "run_metric_series.parquet").write_bytes(b"\x00")
    return run_dir


def _run_authoring_merge(store_root: Path, experiment_id: str, payload: dict[str, object]) -> None:
    encoded = base64.urlsafe_b64encode(json.dumps(payload, sort_keys=True).encode("utf-8")).decode("ascii")
    subprocess.run(
        [
            sys.executable,
            "-c",
            remote_service._experiment_authoring_merge_python_script(),
            experiment_id,
            str(store_root),
            encoded,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_sync_remote_repo_uses_git_visible_working_tree_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _init_git_repo(repo_root)
    (repo_root / ".gitignore").write_text(
        ".numereng/\nsrc/numereng/platform/remotes/profiles/*.yaml\n",
        encoding="utf-8",
    )
    (repo_root / "src" / "numereng" / "platform" / "remotes" / "profiles").mkdir(parents=True)
    (repo_root / "src" / "app.py").parent.mkdir(parents=True, exist_ok=True)
    (repo_root / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")
    (repo_root / "notes.txt").write_text("tracked later\n", encoding="utf-8")
    (repo_root / ".numereng" / "runs").mkdir(parents=True)
    (repo_root / ".numereng" / "runs" / "skip.txt").write_text("skip\n", encoding="utf-8")
    (repo_root / "src" / "numereng" / "platform" / "remotes" / "profiles" / "pc.yaml").write_text(
        "id: pc\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", ".gitignore", "src/app.py"], cwd=repo_root, check=True, capture_output=True)

    captured: dict[str, object] = {}

    def fake_sync_entries_to_remote(**kwargs: object) -> SyncExecutionResult:
        entries = kwargs["entries"]
        assert isinstance(entries, list)
        captured["entries"] = entries
        local_marker_path = kwargs["local_marker_path"]
        return SyncExecutionResult(
            target_id="pc",
            scope="repo",
            synced_at="2026-03-27T00:00:00+00:00",
            manifest_hash="hash",
            local_commit_sha=None,
            dirty=True,
            synced_files=len(entries),
            deleted_files=0,
            remote_root=_target().repo_root,
            local_marker_path=local_marker_path,
            remote_marker_path=r"C:\Users\<you>\remote-access\numereng\.numereng\remote_ops\sync\pc\repo.json",
            remote_paths=tuple(entry.remote_relpath for entry in entries),
        )

    monkeypatch.setattr(remote_service, "_repository_root", lambda: repo_root)
    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(remote_service, "sync_entries_to_remote", fake_sync_entries_to_remote)

    result = remote_service.sync_remote_repo(target_id="pc", store_root=tmp_path / ".numereng")

    entries = captured["entries"]
    assert isinstance(entries, list)
    assert {entry.remote_relpath for entry in entries} == {"notes.txt", "src/app.py", ".gitignore"}
    assert result.synced_files == 3


def test_sync_remote_experiment_only_syncs_authoring_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    experiment_root = store_root / "experiments" / "exp-1"
    (experiment_root / "configs").mkdir(parents=True)
    (experiment_root / "run_scripts").mkdir(parents=True)
    (experiment_root / "results").mkdir(parents=True)
    (experiment_root / "agentic_research" / "rounds").mkdir(parents=True)
    (experiment_root / "experiment.json").write_text("{}\n", encoding="utf-8")
    (experiment_root / "EXPERIMENT.md").write_text("# exp\n", encoding="utf-8")
    (experiment_root / "run_plan.csv").write_text("run_id\n", encoding="utf-8")
    (experiment_root / "configs" / "base.json").write_text("{}\n", encoding="utf-8")
    (experiment_root / "run_scripts" / "launch.ps1").write_text("Write-Host hi\n", encoding="utf-8")
    (experiment_root / "results" / "metrics.json").write_text("{}\n", encoding="utf-8")
    # The program file authored into the experiment folder must ride along; the run-state files
    # (rounds/ memos, state.json) must NOT — pushing them would clobber the remote's live state.
    (experiment_root / "agentic_research" / "scale_full_v1.md").write_text("# program\n", encoding="utf-8")
    (experiment_root / "agentic_research" / "state.json").write_text("{}\n", encoding="utf-8")
    (experiment_root / "agentic_research" / "rounds" / "r001.md").write_text("# r001\n", encoding="utf-8")

    captured: dict[str, object] = {}
    authoring_sync_calls: list[str] = []
    sync_order: list[str] = []

    def fake_sync_entries_to_remote(**kwargs: object) -> SyncExecutionResult:
        sync_order.append("files")
        entries = kwargs["entries"]
        assert isinstance(entries, list)
        captured["paths"] = [entry.remote_relpath for entry in entries]
        local_marker_path = kwargs["local_marker_path"]
        return SyncExecutionResult(
            target_id="pc",
            scope="experiment:exp-1",
            synced_at="2026-03-27T00:00:00+00:00",
            manifest_hash="hash",
            local_commit_sha="abc",
            dirty=False,
            synced_files=len(entries),
            deleted_files=0,
            remote_root=_target().store_root,
            local_marker_path=local_marker_path,
            remote_marker_path=r"C:\Users\<you>\remote-access\numereng\.numereng\remote_ops\sync\pc\experiment__exp-1.json",
            remote_paths=tuple(entry.remote_relpath for entry in entries),
        )

    def fake_sync_authoring_manifest(**kwargs: object) -> None:
        authoring_sync_calls.append(str(kwargs["experiment_id"]))
        sync_order.append("manifest")

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(remote_service, "_ensure_remote_experiment_created", lambda **kwargs: None)
    monkeypatch.setattr(
        remote_service,
        "_sync_remote_experiment_authoring_manifest",
        fake_sync_authoring_manifest,
    )
    monkeypatch.setattr(remote_service, "sync_entries_to_remote", fake_sync_entries_to_remote)
    monkeypatch.setattr(remote_service, "_repository_root", lambda: tmp_path / "repo")
    monkeypatch.setattr(remote_service, "_git_head_sha", lambda repo_root: "abc")
    monkeypatch.setattr(remote_service, "_git_is_dirty", lambda repo_root: False)

    result = remote_service.sync_remote_experiment(target_id="pc", experiment_id="exp-1", store_root=store_root)

    assert captured["paths"] == [
        ".numereng/experiments/exp-1/EXPERIMENT.md",
        ".numereng/experiments/exp-1/run_plan.csv",
        ".numereng/experiments/exp-1/configs/base.json",
        ".numereng/experiments/exp-1/run_scripts/launch.ps1",
        ".numereng/experiments/exp-1/agentic_research/scale_full_v1.md",
    ]
    assert authoring_sync_calls == ["exp-1"]
    assert sync_order == ["manifest", "files"]
    assert result.remote_experiment_dir.endswith(r".numereng\experiments\exp-1")


def test_sync_remote_program_workflow_skips_generated_experiment_md(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    experiment_root = store_root / "experiments" / "exp-1"
    (experiment_root / "configs").mkdir(parents=True)
    (experiment_root / "run_scripts").mkdir(parents=True)
    (experiment_root / "agentic_research" / "rounds").mkdir(parents=True)
    (experiment_root / "experiment.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "agentic_research_workflow_version": 3,
                    "agentic_research_baseline_config": "nn_config.json",
                }
            }
        ),
        encoding="utf-8",
    )
    (experiment_root / "EXPERIMENT.md").write_text("# generated\n", encoding="utf-8")
    (experiment_root / "run_plan.csv").write_text("run_id\n", encoding="utf-8")
    (experiment_root / "configs" / "nn_config.json").write_text("{}\n", encoding="utf-8")
    (experiment_root / "agentic_research" / "PROGRAM.md").write_text("Explore targets.\n", encoding="utf-8")
    (experiment_root / "agentic_research" / "state.json").write_text("{}\n", encoding="utf-8")
    (experiment_root / "agentic_research" / "journal.jsonl").write_text("{}\n", encoding="utf-8")
    (experiment_root / "agentic_research" / "rounds" / "r001.md").write_text("# r001\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_sync_entries_to_remote(**kwargs: object) -> SyncExecutionResult:
        entries = kwargs["entries"]
        captured["paths"] = [entry.remote_relpath for entry in entries]
        captured["local_marker"] = kwargs["local_marker_path"]
        captured["remote_marker"] = kwargs["remote_marker_path"]
        return SyncExecutionResult(
            target_id="pc",
            scope="experiment:exp-1",
            synced_at="2026-03-27T00:00:00+00:00",
            manifest_hash="hash",
            local_commit_sha="abc",
            dirty=False,
            synced_files=len(entries),
            deleted_files=0,
            remote_root=_target().store_root,
            local_marker_path=kwargs["local_marker_path"],
            remote_marker_path=r"C:\Users\<you>\remote-access\numereng\.numereng\remote_ops\sync\pc\experiment__exp-1.json",
            remote_paths=tuple(entry.remote_relpath for entry in entries),
        )

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(remote_service, "_ensure_remote_experiment_created", lambda **kwargs: None)
    monkeypatch.setattr(remote_service, "_sync_remote_experiment_authoring_manifest", lambda **kwargs: None)
    monkeypatch.setattr(remote_service, "sync_entries_to_remote", fake_sync_entries_to_remote)
    monkeypatch.setattr(remote_service, "_repository_root", lambda: tmp_path / "repo")
    monkeypatch.setattr(remote_service, "_git_head_sha", lambda repo_root: "abc")
    monkeypatch.setattr(remote_service, "_git_is_dirty", lambda repo_root: False)

    remote_service.sync_remote_experiment(target_id="pc", experiment_id="exp-1", store_root=store_root)
    paths = captured["paths"]
    assert isinstance(paths, list)
    assert ".numereng/experiments/exp-1/EXPERIMENT.md" not in paths
    assert ".numereng/experiments/exp-1/agentic_research/PROGRAM.md" in paths
    assert ".numereng/experiments/exp-1/configs/nn_config.json" in paths
    assert ".numereng/experiments/exp-1/agentic_research/state.json" not in paths
    assert ".numereng/experiments/exp-1/agentic_research/journal.jsonl" not in paths
    assert ".numereng/experiments/exp-1/agentic_research/rounds/r001.md" not in paths
    assert captured["local_marker"].name.startswith("program_")
    assert str(captured["remote_marker"]).endswith(".program")

    # Apply the actual bundle with an old broad-scope marker present: its files must survive.
    destination = tmp_path / "remote-root"
    old_config = destination / ".numereng/experiments/exp-1/configs/old.json"
    old_config.parent.mkdir(parents=True)
    old_config.write_text("historical config")
    old_marker = tmp_path / "markers" / "experiment__exp-1.json"
    old_marker.parent.mkdir()
    old_marker.write_text(json.dumps({"files": [str(old_config.relative_to(destination))]}))
    current_marker = old_marker.with_name(captured["local_marker"].name)
    archive, _manifest = remote_sync._build_archive(
        entries=remote_service._experiment_sync_entries(store_root, experiment_id="exp-1"),
        scope="experiment:exp-1",
        synced_at="fixture",
        local_commit_sha=None,
        dirty=False,
    )
    applied = subprocess.run(
        [
            sys.executable,
            "-c",
            remote_sync._remote_unpack_script(),
            str(destination),
            str(current_marker),
            remote_sync._SYNC_MANIFEST_NAME,
        ],
        input=archive,
        capture_output=True,
        check=True,
    )
    assert json.loads(applied.stdout)["deleted_files"] == 0
    assert old_config.read_text() == "historical config"


@pytest.mark.parametrize(
    "key,previous,incoming",
    [
        ("agentic_research_holdout", {"sealed": True, "holdout_eras": ["1"]}, {"sealed": False}),
        ("agentic_research_evaluation", {"fingerprint": "remote"}, {"fingerprint": "local"}),
    ],
)
def test_remote_merge_preserves_legacy_frozen_identity_without_workflow_marker(
    tmp_path: Path, key: str, previous: dict[str, object], incoming: dict[str, object]
) -> None:
    store_root = tmp_path / ".numereng"
    experiment_id = "legacy-frozen"
    manifest_path = store_root / "experiments" / experiment_id / "experiment.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps({"experiment_id": experiment_id, "name": "Legacy", "metadata": {key: previous}})
    )
    before = manifest_path.read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        _run_authoring_merge(store_root, experiment_id, {"name": "Changed", "metadata": {key: incoming}})
    assert manifest_path.read_bytes() == before


def test_sync_remote_experiment_checks_metadata_before_file_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    experiment_root = store_root / "experiments" / "exp-1"
    experiment_root.mkdir(parents=True)
    (experiment_root / "experiment.json").write_text("{}\n", encoding="utf-8")
    authoring_sync_calls: list[str] = []

    def fail_file_sync(**kwargs: object) -> SyncExecutionResult:
        raise RuntimeError("file_sync_failed")

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(remote_service, "_ensure_remote_experiment_created", lambda **kwargs: None)
    monkeypatch.setattr(remote_service, "sync_entries_to_remote", fail_file_sync)
    monkeypatch.setattr(
        remote_service,
        "_sync_remote_experiment_authoring_manifest",
        lambda **kwargs: authoring_sync_calls.append(str(kwargs["experiment_id"])),
    )
    monkeypatch.setattr(remote_service, "_repository_root", lambda: tmp_path / "repo")
    monkeypatch.setattr(remote_service, "_git_head_sha", lambda repo_root: "abc")
    monkeypatch.setattr(remote_service, "_git_is_dirty", lambda repo_root: False)

    with pytest.raises(RuntimeError, match="file_sync_failed"):
        remote_service.sync_remote_experiment(target_id="pc", experiment_id="exp-1", store_root=store_root)

    assert authoring_sync_calls == ["exp-1"]


def test_new_remote_experiment_receives_agentic_authoring_metadata(tmp_path: Path) -> None:
    store_root = tmp_path / ".numereng"
    experiment_id = "2026-07-14_agentic-remote-sync"
    experiment_dir = store_root / "experiments" / experiment_id
    experiment_dir.mkdir(parents=True)
    manifest_path = experiment_dir / "experiment.json"
    manifest_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "name": experiment_id,
                "hypothesis": None,
                "tags": [],
                "status": "draft",
                "runs": [],
                "champion_run_id": None,
                "created_at": "remote-created",
                "updated_at": "remote-created",
                "metadata": {},
            }
        ),
        encoding="utf-8",
    )
    authoring_metadata = {
        "agentic_research_program": "focused.md",
        "agentic_research_budget_rounds": 20,
        "agentic_research_allowed_change_paths": ["model.params.learning_rate"],
        "agentic_research_value_caps": {"model.params.learning_rate": [0.01, 0.05]},
    }

    _run_authoring_merge(
        store_root,
        experiment_id,
        {
            "name": "Focused remote research",
            "hypothesis": "Test one bounded axis.",
            "tags": ["agentic", "remote"],
            "metadata": {**authoring_metadata, "remote_pull": {"must_not_sync": True}},
        },
    )

    merged = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert merged["name"] == "Focused remote research"
    assert merged["hypothesis"] == "Test one bounded axis."
    assert merged["tags"] == ["agentic", "remote"]
    assert merged["metadata"] == authoring_metadata


def test_remote_authoring_merge_preserves_execution_state_and_is_idempotent(tmp_path: Path) -> None:
    store_root = tmp_path / ".numereng"
    experiment_id = "2026-07-14_existing-remote"
    experiment_dir = store_root / "experiments" / experiment_id
    agentic_dir = experiment_dir / "agentic_research"
    agentic_dir.mkdir(parents=True)
    manifest_path = experiment_dir / "experiment.json"
    remote_manifest = {
        "experiment_id": experiment_id,
        "name": "Old name",
        "hypothesis": "Old hypothesis",
        "tags": ["old"],
        "status": "active",
        "runs": ["run-a", "run-b"],
        "champion_run_id": "run-b",
        "created_at": "remote-created",
        "updated_at": "remote-updated",
        "metadata": {
            "agentic_research_program": "old.md",
            "remote_pull": {"last_target_id": "pc"},
        },
    }
    manifest_path.write_text(json.dumps(remote_manifest), encoding="utf-8")
    state_path = agentic_dir / "state.json"
    state_bytes = b'{"status":"running","next_round_number":7}\n'
    state_path.write_bytes(state_bytes)
    payload = {
        "name": "New name",
        "hypothesis": "New hypothesis",
        "tags": ["new"],
        "metadata": {
            "agentic_research_program": "new.md",
            "agentic_research_budget_rounds": 30,
        },
    }

    _run_authoring_merge(store_root, experiment_id, payload)
    first_bytes = manifest_path.read_bytes()
    _run_authoring_merge(store_root, experiment_id, payload)

    merged = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_path.read_bytes() == first_bytes
    assert merged["status"] == "active"
    assert merged["runs"] == ["run-a", "run-b"]
    assert merged["champion_run_id"] == "run-b"
    assert merged["created_at"] == "remote-created"
    assert merged["updated_at"] != "remote-updated"
    assert merged["metadata"]["remote_pull"] == {"last_target_id": "pc"}
    assert merged["metadata"]["agentic_research_program"] == "new.md"
    assert merged["metadata"]["agentic_research_budget_rounds"] == 30
    assert state_path.read_bytes() == state_bytes


def test_program_authoring_merge_extends_budget_but_rejects_execution_identity_change(tmp_path: Path) -> None:
    store_root = tmp_path / ".numereng"
    experiment_id = "2026-09-06_program-remote"
    experiment_dir = store_root / "experiments" / experiment_id
    experiment_dir.mkdir(parents=True)
    manifest_path = experiment_dir / "experiment.json"
    research_metadata = {
        "agentic_research_workflow_version": 3,
        "agentic_research_program_sha256": "program-sha",
        "agentic_research_baseline_config": "baseline.json",
        "agentic_research_baseline_sha256": "baseline-sha",
        "agentic_research_seed_path": "model.params.seed",
        "agentic_research_budget_rounds": 10,
        "agentic_research_evaluation": {"fingerprint": "evaluation-sha"},
        "agentic_research_holdout": {"fingerprint": "holdout-sha", "sealed": True},
    }
    manifest = {
        "experiment_id": experiment_id,
        "name": "Program",
        "hypothesis": None,
        "tags": [],
        "status": "active",
        "runs": [],
        "champion_run_id": None,
        "created_at": "remote-created",
        "updated_at": "remote-updated",
        "metadata": research_metadata,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    extended = {**research_metadata, "agentic_research_budget_rounds": 12}

    _run_authoring_merge(store_root, experiment_id, {"name": "Program", "metadata": extended})
    after_extension = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert after_extension["metadata"]["agentic_research_budget_rounds"] == 12

    incompatible = {**extended, "agentic_research_evaluation": {"fingerprint": "changed"}}
    before_conflict = manifest_path.read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        _run_authoring_merge(store_root, experiment_id, {"name": "Changed name", "metadata": incompatible})

    assert manifest_path.read_bytes() == before_conflict


def test_remote_run_train_syncs_repo_and_experiment_for_experiment_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    config_path = store_root / "experiments" / "exp-1" / "configs" / "base.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("{}\n", encoding="utf-8")
    sync_calls: list[str] = []

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(remote_service, "_should_sync_repo", lambda target_id, store_root: True)
    monkeypatch.setattr(
        remote_service,
        "sync_remote_repo",
        lambda **kwargs: sync_calls.append("repo") or None,
    )
    monkeypatch.setattr(
        remote_service,
        "sync_remote_experiment",
        lambda **kwargs: sync_calls.append("experiment") or None,
    )
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {"pid": 4321, "launched_at": "2026-03-27T00:00:00+00:00"},
    )

    result = remote_service.remote_run_train(target_id="pc", config_path=config_path, store_root=store_root)

    assert sync_calls == ["repo", "experiment"]
    assert result.repo_synced is True
    assert result.experiment_synced is True
    assert result.remote_config_path.endswith(r"experiments\exp-1\configs\base.json")
    assert result.remote_pid == 4321


def test_remote_run_train_pushes_ad_hoc_config_when_outside_experiment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "adhoc.json"
    config_path.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "push_remote_config",
        lambda **kwargs: remote_service.RemoteConfigPushResult(
            target_id="pc",
            local_config_path=config_path,
            remote_config_path=r"C:\Users\<you>\remote-access\numereng\.numereng\tmp\remote-configs\adhoc.json",
            synced_at="2026-03-27T00:00:00+00:00",
        ),
    )
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {"pid": 1234, "launched_at": "2026-03-27T00:00:00+00:00"},
    )

    result = remote_service.remote_run_train(
        target_id="pc",
        config_path=config_path,
        sync_repo="never",
        store_root=tmp_path / ".numereng",
    )

    assert result.repo_synced is False
    assert result.experiment_synced is False
    assert result.remote_config_path.endswith(r"adhoc.json")


def test_remote_run_train_preserves_windows_runner_executable_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "adhoc.json"
    config_path.write_text("{}\n", encoding="utf-8")
    target = _target().model_copy(
        update={"runner_cmd": r"C:\Users\<you>\remote-access\numereng\.venv\Scripts\numereng.exe"}
    )
    captured: dict[str, object] = {}

    def fake_run_remote_python(*args: object, **kwargs: object) -> dict[str, object]:
        _ = args
        raw_args = kwargs["args"]
        assert isinstance(raw_args, list)
        captured["command"] = json.loads(base64.b64decode(raw_args[0]).decode("utf-8"))
        return {"ok": True, "pid": 4321, "launched_at": "2026-03-28T00:00:00+00:00"}

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: target)
    monkeypatch.setattr(
        remote_service,
        "push_remote_config",
        lambda **kwargs: remote_service.RemoteConfigPushResult(
            target_id="pc",
            local_config_path=config_path,
            remote_config_path=r"C:\Users\<you>\remote-access\numereng\.numereng\tmp\remote-configs\adhoc.json",
            synced_at="2026-03-27T00:00:00+00:00",
        ),
    )
    monkeypatch.setattr(remote_service, "_run_remote_python", fake_run_remote_python)

    remote_service.remote_run_train(
        target_id="pc",
        config_path=config_path,
        sync_repo="never",
        store_root=tmp_path / ".numereng",
    )

    command = captured["command"]
    assert isinstance(command, list)
    assert command[0] == r"C:\Users\<you>\remote-access\numereng\.venv\Scripts\numereng.exe"
    assert command[1:4] == ["run", "train", "--config"]


def test_remote_run_train_raises_when_launcher_reports_startup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "adhoc.json"
    config_path.write_text("{}\n", encoding="utf-8")

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "push_remote_config",
        lambda **kwargs: remote_service.RemoteConfigPushResult(
            target_id="pc",
            local_config_path=config_path,
            remote_config_path=r"C:\Users\<you>\remote-access\numereng\.numereng\tmp\remote-configs\adhoc.json",
            synced_at="2026-03-27T00:00:00+00:00",
        ),
    )
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "ok": False,
            "error": "remote_train_launch_child_exited_early",
            "exit_code": 1,
        },
    )

    with pytest.raises(remote_service.RemoteExecutionError, match="remote_train_launch_child_exited_early:exit_code=1"):
        remote_service.remote_run_train(
            target_id="pc",
            config_path=config_path,
            sync_repo="never",
            store_root=tmp_path / ".numereng",
        )


def test_launch_python_script_breaks_away_from_windows_job_object() -> None:
    script = remote_service._launch_python_script()

    assert "CREATE_BREAKAWAY_FROM_JOB" in script


def test_bootstrap_viz_remotes_persists_ready_and_degraded_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = _target()
    bad = good.model_copy(update={"id": "offline", "label": "Offline PC"})

    def fake_sync_remote_repo(*, target_id: str, store_root: str | Path = ".numereng") -> object:
        _ = store_root
        if target_id == "offline":
            raise remote_service.RemoteExecutionError("remote_sync_command_failed:ssh failed")
        return object()

    def fake_doctor_remote_target(*, target_id: str) -> remote_service.RemoteDoctorResult:
        target = good if target_id == "pc" else bad
        if target_id == "pc":
            return remote_service.RemoteDoctorResult(
                target=remote_service.RemoteTargetRecord(
                    id=target.id,
                    label=target.label,
                    kind=target.kind,
                    shell=target.shell,
                    repo_root=target.repo_root,
                    store_root=target.store_root,
                    runner_cmd=target.runner_cmd,
                    python_cmd=target.python_cmd,
                    tags=tuple(target.tags),
                ),
                ok=True,
                checked_at="2026-03-28T12:00:00+00:00",
                remote_python_executable="python",
                remote_cwd=target.repo_root,
                snapshot_ok=True,
                snapshot_source_kind="local",
                snapshot_source_id="local",
                issues=(),
            )
        return remote_service.RemoteDoctorResult(
            target=remote_service.RemoteTargetRecord(
                id=target.id,
                label=target.label,
                kind=target.kind,
                shell=target.shell,
                repo_root=target.repo_root,
                store_root=target.store_root,
                runner_cmd=target.runner_cmd,
                python_cmd=target.python_cmd,
                tags=tuple(target.tags),
            ),
            ok=False,
            checked_at="2026-03-28T12:00:00+00:00",
            remote_python_executable=None,
            remote_cwd=None,
            snapshot_ok=False,
            snapshot_source_kind=None,
            snapshot_source_id=None,
            issues=("monitor_snapshot_failed",),
        )

    monkeypatch.setattr(remote_service, "load_remote_targets", lambda: [good, bad])
    monkeypatch.setattr(remote_service, "_should_sync_repo", lambda target_id, store_root: True)
    monkeypatch.setattr(remote_service, "sync_remote_repo", fake_sync_remote_repo)
    monkeypatch.setattr(remote_service, "doctor_remote_target", fake_doctor_remote_target)

    result = remote_service.bootstrap_viz_remotes(store_root=tmp_path / ".numereng")
    reloaded = remote_service.load_viz_bootstrap_state(store_root=tmp_path / ".numereng")

    assert result.ready_count == 1
    assert result.degraded_count == 1
    assert result.state_path.is_file()
    assert reloaded is not None
    assert reloaded.ready_count == 1
    assert reloaded.degraded_count == 1
    assert [item.target.id for item in reloaded.targets] == ["pc", "offline"]
    degraded = next(item for item in reloaded.targets if item.target.id == "offline")
    assert degraded.bootstrap_status == "degraded"
    assert degraded.last_bootstrap_error == "remote_sync_command_failed:ssh failed"


def test_pull_remote_experiment_materializes_finished_runs_and_reconciles_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    local_experiment_dir = store_root / "experiments" / "exp-1"
    local_experiment_dir.mkdir(parents=True)
    (local_experiment_dir / "EXPERIMENT.md").write_text("# local doc\n", encoding="utf-8")

    remote_manifest = {
        "experiment_id": "exp-1",
        "name": "Remote Experiment",
        "status": "active",
        "created_at": "2026-03-31T00:00:00+00:00",
        "updated_at": "2026-03-31T01:00:00+00:00",
        "hypothesis": "Remote hypothesis",
        "tags": ["gpu", "xgboost"],
        "runs": ["run-a"],
        "metadata": {"champion_run_id": "run-a"},
    }
    run_manifest = {
        "run_id": "run-a",
        "status": "FINISHED",
        "experiment_id": "exp-1",
        "execution": {"backend": "remote_pc"},
        "data": {"target_col": "target_ender_20", "feature_set": "medium"},
        "model": {"type": "XGBRegressor"},
    }

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "skipped_non_finished_run_ids": [],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-1\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-1",
        },
    )
    monkeypatch.setattr(
        remote_service,
        "_copy_remote_runs_to_staging",
        lambda **kwargs: _seed_staging_runs(kwargs["staging_root"], {"run-a": run_manifest}),
    )

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-1", mode="full", store_root=store_root
    )

    assert result.target_id == "pc"
    assert result.pull_mode == "full"
    assert result.already_materialized_run_ids == ()
    assert result.materialized_run_count == 1
    assert result.materialized_run_ids == ("run-a",)
    assert result.partially_materialized_run_ids == ()
    assert result.failures == ()
    assert result.local_experiment_manifest_path.is_file()
    manifest = json.loads(result.local_experiment_manifest_path.read_text(encoding="utf-8"))
    assert manifest["name"] == "Remote Experiment"
    assert manifest["runs"] == ["run-a"]
    assert manifest["metadata"]["remote_pull"]["last_target_id"] == "pc"
    assert manifest["metadata"]["remote_pull"]["materialized_finished_run_ids"] == ["run-a"]
    assert (store_root / "runs" / "run-a" / "run.json").is_file()
    assert result.local_runs_root == store_root / "runs"


def test_pull_remote_experiment_returns_blockers_without_materializing_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    remote_manifest = {
        "experiment_id": "exp-2",
        "name": "Remote Experiment",
        "status": "complete",
        "created_at": "2026-03-31T00:00:00+00:00",
        "updated_at": "2026-03-31T01:00:00+00:00",
        "runs": ["run-a", "run-b"],
        "metadata": {},
    }
    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "skipped_non_finished_run_ids": [],
            "failures": [{"run_id": "run-b", "missing_files": ["run_dir"], "reason": "run_dir_missing"}],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-2\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-2",
        },
    )

    first = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-2", mode="full", store_root=store_root
    )

    assert len(first.failures) == 1
    assert first.failures[0].run_id == "run-b"
    assert first.failures[0].reason == "run_dir_missing"
    assert first.materialized_run_count == 0
    assert not (store_root / "runs" / "run-a").exists()


def test_pull_remote_experiment_rerun_is_idempotent_for_existing_finished_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    existing_run_dir = _seed_existing_finished_run(store_root)
    remote_manifest = {
        "experiment_id": "exp-3",
        "name": "Remote Experiment",
        "status": "active",
        "runs": ["run-a", "run-b"],
        "metadata": {},
    }

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "run_identities": {"run-a": remote_service._run_identity(existing_run_dir)},
            "skipped_non_finished_run_ids": ["run-b"],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-3\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-3",
        },
    )
    monkeypatch.setattr(
        remote_service,
        "_copy_remote_runs_to_staging",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("copy should not run for idempotent re-pull")),
    )

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-3", mode="full", store_root=store_root
    )

    assert result.materialized_run_count == 0
    assert result.already_materialized_run_ids == ("run-a",)
    assert result.skipped_non_finished_run_ids == ("run-b",)
    assert result.failures == ()


@pytest.mark.parametrize(
    ("identity_case", "expected_reason", "expected_missing_files"),
    [
        ("conflict", "local_run_identity_conflict", ("metrics.json",)),
        ("missing", "remote_run_identity_missing", ("run_identity",)),
    ],
)
def test_pull_remote_experiment_blocks_existing_run_identity_problem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    identity_case: str,
    expected_reason: str,
    expected_missing_files: tuple[str, ...],
) -> None:
    store_root = tmp_path / ".numereng"
    existing_run_dir = _seed_existing_finished_run(store_root, experiment_id="local-exp")
    run_identities: dict[str, dict[str, str]] = {}
    copy_error = "identity-missing run should not be copied"
    if identity_case == "conflict":
        remote_identity = dict(remote_service._run_identity(existing_run_dir))
        remote_identity["metrics.json"] = "remote-metrics-hash"
        run_identities = {"run-a": remote_identity}
        copy_error = "conflicted run should not be copied"
    remote_manifest = {
        "experiment_id": "remote-exp",
        "name": "Remote Experiment",
        "status": "active",
        "runs": ["run-a"],
        "metadata": {},
    }

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "run_identities": run_identities,
            "skipped_non_finished_run_ids": [],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\remote-exp\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\remote-exp",
        },
    )
    monkeypatch.setattr(
        remote_service,
        "_copy_remote_runs_to_staging",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError(copy_error)),
    )

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="remote-exp", mode="full", store_root=store_root
    )

    assert result.materialized_run_count == 0
    assert result.already_materialized_run_ids == ()
    assert len(result.failures) == 1
    assert result.failures[0].run_id == "run-a"
    assert result.failures[0].reason == expected_reason
    assert result.failures[0].missing_files == expected_missing_files
    assert not result.local_experiment_manifest_path.exists()


def test_pull_remote_experiment_fails_on_incomplete_existing_run_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    existing_run_dir = store_root / "runs" / "run-a"
    existing_run_dir.mkdir(parents=True)
    (existing_run_dir / "run.json").write_text(json.dumps({"run_id": "run-a", "status": "FINISHED"}), encoding="utf-8")
    remote_manifest = {
        "experiment_id": "exp-4",
        "name": "Remote Experiment",
        "status": "active",
        "runs": ["run-a"],
        "metadata": {},
    }

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "skipped_non_finished_run_ids": [],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-4\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-4",
        },
    )

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-4", mode="full", store_root=store_root
    )

    assert result.materialized_run_count == 0
    assert len(result.failures) == 1
    assert result.failures[0].run_id == "run-a"
    assert result.failures[0].reason == "local_run_incomplete"
    assert set(result.failures[0].missing_files) == {"resolved.json", "results.json", "metrics.json"}


def test_pull_remote_experiment_only_copies_missing_finished_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    existing_run_dir = _seed_existing_finished_run(store_root)
    remote_identity = remote_service._run_identity(existing_run_dir)
    remote_manifest = {
        "experiment_id": "exp-5",
        "name": "Remote Experiment",
        "status": "active",
        "runs": ["run-a", "run-b"],
        "metadata": {},
    }
    copied_run_ids: list[str] = []

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a", "run-b"],
            "run_identities": {"run-a": remote_identity},
            "skipped_non_finished_run_ids": [],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-5\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-5",
        },
    )

    def _fake_copy(**kwargs: object) -> Path:
        copied_run_ids.extend(kwargs["run_ids"])
        return _seed_staging_runs(
            kwargs["staging_root"],
            {
                "run-b": {
                    "run_id": "run-b",
                    "status": "FINISHED",
                    "experiment_id": "exp-5",
                    "execution": {"backend": "remote_pc"},
                }
            },
        )

    monkeypatch.setattr(remote_service, "_copy_remote_runs_to_staging", _fake_copy)

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-5", mode="full", store_root=store_root
    )

    assert copied_run_ids == ["run-b"]
    assert result.already_materialized_run_ids == ("run-a",)
    assert result.materialized_run_ids == ("run-b",)
    assert result.materialized_run_count == 1
    manifest = json.loads(result.local_experiment_manifest_path.read_text(encoding="utf-8"))
    assert manifest["runs"] == ["run-a", "run-b"]
    assert manifest["metadata"]["remote_pull"]["materialized_finished_run_ids"] == ["run-a", "run-b"]


def _seed_staging_runs_scoring(staging_root: Path, run_manifests: dict[str, dict[str, object]]) -> Path:
    """Seed staging with scoring-mode layout: root files + artifacts/scoring/ subtree."""
    runs_root = staging_root / "runs"
    for run_id, manifest in run_manifests.items():
        run_dir = runs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        (run_dir / "resolved.json").write_text(json.dumps({"seed": 7}), encoding="utf-8")
        (run_dir / "results.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({"bmc": {"mean": 0.08}}), encoding="utf-8")
        scoring_dir = run_dir / "artifacts" / "scoring"
        scoring_dir.mkdir(parents=True, exist_ok=True)
        (scoring_dir / "run_metric_series.parquet").write_bytes(b"\x00")
        (scoring_dir / "manifest.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    return runs_root


def test_pull_remote_experiment_scoring_mode_copies_only_scoring_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    remote_manifest = {
        "experiment_id": "exp-scoring",
        "name": "Remote Experiment",
        "status": "active",
        "runs": ["run-a"],
        "metadata": {},
    }
    run_manifest = {
        "run_id": "run-a",
        "status": "FINISHED",
        "experiment_id": "exp-scoring",
        "execution": {"backend": "remote_pc"},
    }
    captured_modes: list[str] = []

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "skipped_non_finished_run_ids": [],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-scoring\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-scoring",
        },
    )

    def _fake_copy(**kwargs: object) -> Path:
        captured_modes.append(str(kwargs["mode"]))
        return _seed_staging_runs_scoring(kwargs["staging_root"], {"run-a": run_manifest})  # type: ignore[arg-type]

    monkeypatch.setattr(remote_service, "_copy_remote_runs_to_staging", _fake_copy)

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-scoring", mode="scoring", store_root=store_root
    )

    assert captured_modes == ["scoring"]
    assert result.pull_mode == "scoring"
    assert result.materialized_run_ids == ("run-a",)
    assert result.partially_materialized_run_ids == ()
    local_run_dir = store_root / "runs" / "run-a"
    assert (local_run_dir / "run.json").is_file()
    assert (local_run_dir / "artifacts" / "scoring" / "run_metric_series.parquet").is_file()
    assert not (local_run_dir / "artifacts" / "predictions").exists()


def test_pull_remote_experiment_upgrade_from_scoring_to_full_overwrites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    existing_run_dir = _seed_existing_finished_run(store_root, predictions=False, scoring=True, seed=7)
    remote_identity = remote_service._run_identity(existing_run_dir)

    remote_manifest = {
        "experiment_id": "exp-upgrade",
        "name": "Remote Experiment",
        "status": "active",
        "runs": ["run-a"],
        "metadata": {},
    }
    run_manifest = {
        "run_id": "run-a",
        "status": "FINISHED",
        "experiment_id": "exp-upgrade",
        "execution": {"backend": "remote_pc"},
    }

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "run_identities": {"run-a": remote_identity},
            "skipped_non_finished_run_ids": [],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-upgrade\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-upgrade",
        },
    )

    def _fake_copy(**kwargs: object) -> Path:
        # Simulate a full-mode copy: root files + scoring + predictions parquet.
        staging_root = kwargs["staging_root"]
        assert isinstance(staging_root, Path)
        runs_root = _seed_staging_runs(staging_root, {"run-a": run_manifest})
        predictions_dir = runs_root / "run-a" / "artifacts" / "predictions"
        predictions_dir.mkdir(parents=True)
        (predictions_dir / "pred_target_ender_20_small_mod_s7.parquet").write_bytes(b"\x00")
        return runs_root

    monkeypatch.setattr(remote_service, "_copy_remote_runs_to_staging", _fake_copy)

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-upgrade", mode="full", store_root=store_root
    )

    assert result.pull_mode == "full"
    assert result.partially_materialized_run_ids == ("run-a",)
    assert result.materialized_run_ids == ("run-a",)
    local_run_dir = store_root / "runs" / "run-a"
    assert (local_run_dir / "artifacts" / "predictions" / "pred_target_ender_20_small_mod_s7.parquet").is_file()


def test_pull_remote_experiment_scoring_mode_skips_when_local_is_full(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_root = tmp_path / ".numereng"
    existing_run_dir = _seed_existing_finished_run(store_root)
    remote_identity = remote_service._run_identity(existing_run_dir)
    remote_manifest = {
        "experiment_id": "exp-skip-scoring",
        "name": "Remote Experiment",
        "status": "active",
        "runs": ["run-a"],
        "metadata": {},
    }

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(
        remote_service,
        "_run_remote_python",
        lambda *args, **kwargs: {
            "experiment": remote_manifest,
            "eligible_finished_run_ids": ["run-a"],
            "run_identities": {"run-a": remote_identity},
            "skipped_non_finished_run_ids": [],
            "failures": [],
            "remote_manifest_path": r"C:\remote\.numereng\experiments\exp-skip-scoring\experiment.json",
            "remote_experiment_dir": r"C:\remote\.numereng\experiments\exp-skip-scoring",
        },
    )
    monkeypatch.setattr(
        remote_service,
        "_copy_remote_runs_to_staging",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("copy should not run when local is already full")),
    )

    result = remote_service.pull_remote_experiment(
        target_id="pc", experiment_id="exp-skip-scoring", mode="scoring", store_root=store_root
    )

    assert result.pull_mode == "scoring"
    assert result.already_materialized_run_ids == ("run-a",)
    assert result.materialized_run_ids == ()
    assert result.partially_materialized_run_ids == ()


def _build_record_archive(archive_path: Path, files: dict[str, bytes]) -> str:
    import hashlib
    import zipfile

    from numereng.features.remote_ops.sync import _SYNC_MANIFEST_NAME

    records = [
        {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} for path, data in files.items()
    ]
    manifest = {"version": 1, "scope": "experiment:exp-1", "files": records}
    manifest["manifest_hash"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, data in files.items():
            archive.writestr(path, data)
        archive.writestr(_SYNC_MANIFEST_NAME, json.dumps(manifest, sort_keys=True))
    return str(manifest["manifest_hash"])


def test_fetch_remote_experiment_extracts_record_into_local_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    store_root = tmp_path / ".numereng"
    files = {
        "agentic_research/state.json": b'{"next_round_number": 521}',
        "agentic_research/rounds/r001.md": b"# r001",
        "configs/config_001.json": b"{}",
        "EXPERIMENT.md": b"# exp",
        "run_plan.csv": b"plan_index,round\n1,r001\n",
    }
    prebuilt = tmp_path / "remote_record.zip"
    manifest_hash = _build_record_archive(prebuilt, files)
    payload = json.dumps(
        {"archive_path": "C:/remote/store/tmp/remote_ops/fetch/exp-1.zip", "manifest_hash": manifest_hash}
    ).encode("utf-8")

    def fake_run(command: list[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 0, stdout=payload, stderr=b"")

    def fake_scp(*, target: object, remote_paths: tuple[str, ...], destination_dir: Path, allow_missing: bool) -> None:
        dest = Path(destination_dir) / Path(remote_paths[0].replace("\\", "/")).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prebuilt, dest)

    monkeypatch.setattr(remote_service, "_get_target", lambda target_id: _target())
    monkeypatch.setattr(remote_service.subprocess, "run", fake_run)
    monkeypatch.setattr(remote_service, "_scp_remote_files", fake_scp)

    result = remote_service.fetch_remote_experiment(target_id="pc", experiment_id="exp-1", store_root=store_root)

    exp_dir = store_root / "experiments" / "exp-1"
    assert (exp_dir / "agentic_research" / "state.json").read_bytes() == files["agentic_research/state.json"]
    assert (exp_dir / "agentic_research" / "rounds" / "r001.md").exists()
    assert (exp_dir / "run_plan.csv").exists()
    # Run artifacts are never part of the record fetch.
    assert not (exp_dir / "runs").exists()
    assert result.experiment_id == "exp-1"
    assert result.fetched_files == len(files)
    assert result.deleted_files == 0
    assert result.manifest_hash == manifest_hash
    assert Path(result.local_marker_path).is_file()
