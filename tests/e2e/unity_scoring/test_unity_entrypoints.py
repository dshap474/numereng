"""Unity scoring through real CLI/API entry points on synthetic tmp workspaces.

Covers `numereng run score-benchmark` and `numereng run score` (subprocess and API),
persisted artifact reload against the independent oracle, the 205-date trailing objective
through metrics/results/run manifests and the tmp store metric index, frozen-holdout
exclusion, and API error mapping. `assert_persisted_scores` is the one complete persisted-run
judge (response, per-era and cumulative series, fold and summary frames, every summary copy,
manifests, provenance) shared by the normal runs, the frozen-holdout run and the D5 pins; every
frame's (metric, series type, date) or fold keys are checked for exact coverage and uniqueness
against the oracle before any value. `assert_benchmark_receipts` judges the complete
`score-benchmark` receipt set (astra-review-14): the exact receipt inventory, `validation.json`,
stdout, `metrics.json`, `coverage.json`, provenance, manifest and frames, typed, with NCORR from the
independent oracle and every date's benchmark self-contribution within the CLI's 1e-10 bound of its
exact value 0 before the series, maximum and summaries are reconciled with it. Every scoring call,
success or error, freezes and re-verifies the workspace profile (or its absence), the run's
predictions, resolved config and dataset inventory. The third D5 pin (astra-review-13) gives a
`store.root=db` workspace a distinct, populated stale `<workspace>/.numereng/datasets` on the same row
keys. Known entry-point defects are exact-signature pins (see
tests/invariants/unity_scoring/_defects.py). test_entrypoint_discrimination.py keeps the receipt,
holdout, D1 and error-mapping judges discriminating. Never touches the live store.

USAGE: uv run pytest tests/e2e/unity_scoring -q
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numereng import api
from numereng.features import holdout
from numereng.platform.errors import PackageError

from ...invariants.unity_scoring._control_oracle import (
    CONTRACT,
    SCORE_PROVENANCE_KEYS,
    STAGE_FILE_ORDER,
    STATS,
    assert_fixture_provenance,
    assert_scoring_dir,
    assert_typed_equal,
    executed_stages,
    fixture_folds,
    persisted_manifest,
    source_record,
)
from ...invariants.unity_scoring._defects import D5_MISSING_DATASETS, is_d1_assertion, observed
from ...invariants.unity_scoring._oracle import expected_unity, file_sha256
from ...invariants.unity_scoring._synth import (
    BENCHMARK_COL,
    DateBlock,
    UnityData,
    UnitySpec,
    generate_blocks,
    write_unity_dataset,
)
from ...invariants.unity_scoring.test_window_workflow import WINDOW_SPEC, window_blocks
from .conftest import EXPERIMENT_ID, RUN_ID, RUN_MANIFEST, Workspace, build_workspace, run_cli

pytestmark = pytest.mark.e2e

SPEC = UnitySpec(seed=101, n_dates=6, rows=340, cv_folds=2, validation_from=4)
TOL = {"rtol": 1e-9, "atol": 1e-12}
DATASET_FILES = (
    "train.parquet",
    "validation.parquet",
    "train_neutralizer.parquet",
    "validation_neutralizer.parquet",
    "train_benchmark_models.parquet",
    "validation_benchmark_models.parquet",
)
PROFILE = Path("src/numereng/config/workspace.json")  # the workspace profile that locates the run store
BMC = "neutral_benchmark_contribution"
SELF_CONTRIBUTION_BOUND = 1e-10  # score-benchmark's own validation bound; the exact self-contribution is 0
BENCHMARK_SOURCES = ("validation_benchmark_models.parquet", "validation.parquet", "validation_neutralizer.parquet")
BENCHMARK_RECEIPTS = (
    "artifacts/scoring/manifest.json",
    "artifacts/scoring/post_training_core_summary.parquet",
    "artifacts/scoring/run_metric_series.parquet",
    "coverage.json",
    "metrics.json",
    "score_provenance.json",
    "validation.json",
)


def _dataset_sources(run_dir: Path) -> list[tuple[str, str]]:
    files = json.loads((run_dir / "score_provenance.json").read_text())["sources"]["files"]
    return [(entry["path"], entry["sha256"]) for entry in files[1:]]


def _store_files(store: Path) -> list[tuple[str, str]]:
    paths = [store / "datasets/v6.0" / name for name in DATASET_FILES]
    return [(str(path.resolve()), file_sha256(path)) for path in paths]


def _indexed_metrics(store: Path) -> dict[str, tuple[object, object]]:
    connection = sqlite3.connect(f"file:{store / 'numereng.db'}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT name, value, value_json FROM metrics WHERE run_id = ?", (RUN_ID,)).fetchall()
    finally:
        connection.close()
    indexed = {name: (value, value_json) for name, value, value_json in rows}
    assert len(indexed) == len(rows), "duplicate metric index rows"
    return indexed


def _assert_summary_payload(actual: object, summaries: dict[str, dict[str, object]]) -> None:
    """Persisted summaries: exact keys and stats, typed n_dates/None cells, oracle values."""
    assert type(actual) is dict and sorted(actual) == sorted(summaries), sorted(actual)  # type: ignore[arg-type]
    for key, stats in summaries.items():
        cells = actual[key]
        assert type(cells) is dict and sorted(cells) == sorted(STATS), (key, cells)
        for stat, value in stats.items():
            if value is None:
                assert cells[stat] is None, (key, stat)
            elif stat == "n_dates":
                assert type(cells[stat]) is int and cells[stat] == value, (key, stat)
            else:
                assert type(cells[stat]) is float, (key, stat)
                np.testing.assert_allclose(cells[stat], value, **TOL, err_msg=f"{key}.{stat}")


def _metric_snapshot(store: Path):
    database = store / "numereng.db"
    if not database.exists():
        return ()
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        return tuple(connection.execute("SELECT * FROM metrics WHERE run_id = ? ORDER BY name", (RUN_ID,)))
    finally:
        connection.close()


def _run_files(run_dir: Path):
    return {str(path.relative_to(run_dir)): file_sha256(path) for path in run_dir.rglob("*") if path.is_file()}


def _input_record(path: Path) -> tuple[str, str, int, int]:
    stat = path.stat()
    return str(path.resolve()), file_sha256(path), stat.st_size, stat.st_mtime_ns


def _dataset_inventory(store: Path) -> dict[str, tuple[str, str, int, int]]:
    """Every entry under the store's datasets directory, so changed, added and removed files all count."""
    return _tree_inventory(store / "datasets")


def _tree_inventory(root: Path) -> dict[str, tuple[str, str, int, int]]:
    """Every non-directory entry under `root` (changed, added and removed files all count)."""
    assert root.is_dir(), root
    return {str(path.relative_to(root)): _input_record(path) for path in sorted(root.rglob("*")) if not path.is_dir()}


def _profile(root: Path) -> tuple[str, str, int, int] | None:
    """The workspace profile (resolved path, sha256, bytes, mtime), or None when absent (the default store)."""
    path = root / PROFILE
    return _input_record(path) if os.path.lexists(path) else None


def _scoring_inputs(ws: Workspace) -> dict[str, object]:
    """A run's scoring inputs, frozen before a `run score` call and verified after it on every branch:
    the workspace profile that locates its store (or its absence), its predictions and resolved config
    (resolved path, sha256, bytes, mtime), the fixture experiment manifest that defines its frozen holdout,
    and its store's complete dataset inventory."""
    experiment = ws.store / "experiments" / EXPERIMENT_ID / "experiment.json"
    return {
        "profile": _profile(ws.root),
        "experiment_manifest": _input_record(experiment) if os.path.lexists(experiment) else None,
        "predictions": _input_record(ws.predictions_path),
        "resolved_config": _input_record(ws.run_dir / "resolved.json"),
        "datasets": _dataset_inventory(ws.store),
    }


def assert_persisted_run(
    completed, ws: Workspace, truth: UnityData, version_root: Path, *, datasets: Sequence[Path] | None = None
) -> None:
    """A completed `run score` CLI call: exit 0, then `assert_persisted_scores` on its stdout response."""
    assert completed.returncode == 0, completed.stderr
    assert_persisted_scores(json.loads(completed.stdout), ws, truth, version_root, datasets=datasets)


def assert_persisted_scores(
    response: object,
    ws: Workspace,
    truth: UnityData,
    version_root: Path,
    *,
    datasets: Sequence[Path] | None = None,
    excluded: Iterable[str] = (),
    era_filter: Mapping[str, object] | None = None,
    experiment_id: str | None = None,
) -> None:
    """The complete `run score` payload for ws's run, scored from `truth` with `version_root`'s files.

    Checks the response (CLI stdout or the API response's fields); the exact scoring-directory inventory, then
    exact (metric, series type, date) and fold key coverage and uniqueness of every frame, then per-era and
    cumulative series, fold and core-summary values and the manifest against the independent oracle; every
    summary copy (metrics.json, results.json, run.json, the store metric index's JSON) typed and identical; and
    the full input/scientific provenance with ws's own predictions. `datasets` names the exact dataset sources
    in fingerprint order when they are not `version_root`'s six files (the D5 stale-store mixture); the
    benchmark file is always `version_root`'s validation benchmark. `excluded` dates (a frozen holdout and gap)
    are removed from the oracle, so every expected key, fold and summary comes from the visible dates only, and
    `era_filter` and `experiment_id` are then the run's recorded filter and experiment. D4's persisted
    refreshed-stage list may be its pinned baseline or the corrected value; nothing else may deviate.
    """
    expected = expected_unity(truth, excluded_dates=excluded)
    assert not expected.undefined, expected.undefined
    folds = fixture_folds(truth)
    executed = executed_stages(folds)
    run_dir = ws.run_dir.resolve()
    assert_typed_equal(
        response,
        {
            "run_id": RUN_ID,
            "predictions_path": str(ws.predictions_path.resolve()),
            "results_path": str(run_dir / "results.json"),
            "metrics_path": str(run_dir / "metrics.json"),
            "score_provenance_path": str(run_dir / "score_provenance.json"),
            "requested_stage": "all",
            "refreshed_stages": executed,
        },
    )
    run = {"run_id": RUN_ID, "config_hash": RUN_MANIFEST["config"]["hash"], "seed": None}  # type: ignore[index]
    refreshed = assert_scoring_dir(run_dir / "artifacts/scoring", truth, expected, folds=folds, run=run, tol=TOL)
    assert refreshed in ([*executed, "post_training_full"], executed), refreshed
    summaries = expected.summaries()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    _assert_summary_payload(metrics, summaries)
    manifest = persisted_manifest(expected, folds=folds)
    scoring = {
        "status": "succeeded",
        "requested_stage": "all",
        "refreshed_stages": executed,
        "emitted_stage_files": [key for key in STAGE_FILE_ORDER if key in manifest["refreshed_stage_files"]],
        "omissions": manifest["stages"]["omissions"],
    }
    benchmark = version_root / "validation_benchmark_models.parquet"
    results = {
        "benchmark": {
            "mode": "path",
            "name": "validation_benchmark_models",
            "file": str(benchmark.resolve()),
            "pred_col": BENCHMARK_COL,
            "metadata_file": None,
        },
        "metrics": metrics,
        "output": {
            "output_dir": str(run_dir),
            "predictions_file": "artifacts/predictions/predictions.parquet",
            "score_provenance_file": "score_provenance.json",
        },
        "training": {"scoring": scoring},
    }
    assert_typed_equal(json.loads((run_dir / "results.json").read_text()), results)
    run_manifest = copy.deepcopy(RUN_MANIFEST)
    run_manifest["artifacts"] = {
        **run_manifest["artifacts"],  # type: ignore[dict-item]
        "metrics": "metrics.json",
        "score_provenance": "score_provenance.json",
        "scoring_manifest": "artifacts/scoring/manifest.json",
    }
    run_manifest["metrics_summary"] = metrics
    run_manifest["training"] = {**run_manifest["training"], "scoring": scoring}  # type: ignore[dict-item]
    if experiment_id is not None:
        run_manifest["experiment_id"] = experiment_id
    assert_typed_equal(json.loads((run_dir / "run.json").read_text()), run_manifest)
    indexed = _indexed_metrics(ws.store)
    assert set(indexed) == set(summaries) | {f"{key}.{stat}" for key in summaries for stat in STATS}
    for key in summaries:
        assert indexed[key][0] is None, key
        assert_typed_equal(json.loads(indexed[key][1]), metrics[key], f"index.{key}")  # type: ignore[arg-type]
        for stat in STATS:  # SQLite numeric columns have no bool type; their affinity is not judged
            assert indexed[f"{key}.{stat}"] == (metrics[key][stat], None), (key, stat)
    provenance = json.loads((run_dir / "score_provenance.json").read_text())
    dataset_sources = list(datasets) if datasets is not None else [version_root / name for name in DATASET_FILES]
    sources = [ws.predictions_path, *dataset_sources]
    assert_fixture_provenance(truth, provenance, expected, sources=sources)
    assert_typed_equal(provenance["execution"], {"requested_stage": "all", "refreshed_canonical_stages": executed})
    assert_typed_equal(provenance["stages"], manifest["stages"])
    assert_typed_equal(
        provenance["artifacts"],
        {
            "scoring_manifest": "artifacts/scoring/manifest.json",
            "charts": sorted(manifest["chart_files"]),
            "stage_files": sorted(manifest["stage_files"]),
            "requested_stage": "all",
            "refreshed_canonical_stages": refreshed,
        },
    )
    assert_typed_equal(provenance["evaluation_kind"], "out_of_sample")
    keys = SCORE_PROVENANCE_KEYS | {"execution", "stages", "artifacts", "evaluation_kind"}
    if era_filter is not None:
        keys |= {"era_filter"}
        assert_typed_equal(provenance["era_filter"], dict(era_filter), "$.era_filter")
    assert set(provenance) == keys, sorted(set(provenance) ^ keys)


# --------------------------------------------------------------------------- #
# numereng run score-benchmark
# --------------------------------------------------------------------------- #


def benchmark_truth(data: UnityData) -> UnityData:
    """Independent truth for `run score-benchmark` on the validation split: the stored float32 benchmark is the
    prediction on every validation-split date, scored against that date's labels and neutralizers (no folds)."""
    truth = copy.deepcopy(data)
    truth.spec = replace(data.spec, pred_name=BENCHMARK_COL)
    for index, block in enumerate(truth.blocks):
        validation = index >= data.spec.validation_from and block.benchmark is not None
        block.prediction = block.benchmark.astype(np.float64) if validation else None  # type: ignore[union-attr]
        block.cv_fold = None
    return truth


def _benchmark_sources(ws: Workspace) -> dict[str, dict[str, object]]:
    """Source records of the files score-benchmark reads, taken before the call (expected provenance)."""
    return {str(path): source_record(path) for path in (ws.data.version_root / name for name in BENCHMARK_SOURCES)}


def assert_benchmark_receipts(
    completed, ws: Workspace, out_name: str, *, records: Mapping[str, Mapping[str, object]], dates: tuple = ()
) -> None:
    """The complete `run score-benchmark --output-dir <out_name>` receipt set, judged without trusting any copy.

    Exact receipt inventory first. Then NCORR from the independent oracle (benchmark_truth) and, for BMC, the
    exact date keys (unique) and every date's persisted self-contribution within SELF_CONTRIBUTION_BOUND of its
    exact value 0. Those bounded values anchor everything else: the cumulative rows, the core-summary frame,
    metrics.json, validation.json, stdout and the reported maximum must reconcile with them, with every
    summary statistic, n_dates and None typed. validation.json (reloaded) is typed-equal to the full expected
    receipt including the oracle's source population, stdout to the same receipt without it, coverage.json to
    the oracle coverage, and provenance, execution, stages, manifest and the era filter (bounded runs) to the
    oracle and `records` (source records frozen before the call).
    """
    assert completed.returncode == 0, completed.stderr
    out = (ws.root / out_name).resolve()
    found = sorted(str(path.relative_to(out)) for path in out.rglob("*") if not path.is_dir())
    assert found == sorted(BENCHMARK_RECEIPTS), found
    assert all(not (out / name).is_symlink() for name in BENCHMARK_RECEIPTS)
    truth = benchmark_truth(ws.data)
    oracle = expected_unity(truth, restrict_dates=dates or None)
    covered = sorted(dates) if dates else [block.date for block in ws.data.blocks[ws.data.spec.validation_from :]]
    assert not oracle.undefined and sorted(oracle.values) == ["ncorr", BMC], oracle.undefined
    assert sorted(oracle.values["ncorr"]) == sorted(oracle.values[BMC]) == covered
    assert all(value == 0.0 for value in oracle.values[BMC].values())  # the exact self-contribution
    series = pd.read_parquet(out / "artifacts/scoring/run_metric_series.parquet")
    rows = series.loc[(series["metric_key"] == BMC) & (series["series_type"] == "per_era")]
    eras = rows["era"].tolist()
    assert sorted(eras) == covered and len(set(eras)) == len(eras), eras  # exact BMC date keys before values
    persisted = dict(zip(eras, rows["value"].tolist(), strict=True))
    for date, value in persisted.items():
        assert type(value) is float and abs(value - oracle.values[BMC][date]) < SELF_CONTRIBUTION_BOUND, (date, value)
    anchored = replace(oracle, values={"ncorr": oracle.values["ncorr"], BMC: persisted})
    identity = {"data_version": "v6.0", "split": "validation", "dates": list(dates), "benchmark": BENCHMARK_COL}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    run = {"run_id": "benchmark-v6.0-validation", "config_hash": digest, "seed": None}
    scoring = out / "artifacts/scoring"
    stage = "post_training_core"
    refreshed = assert_scoring_dir(scoring, truth, anchored, run=run, tol=TOL, requested_stage=stage)
    executed = executed_stages(None)
    assert_typed_equal(refreshed, executed, "$.manifest.refreshed_canonical_stages")
    metrics = json.loads((out / "metrics.json").read_text())
    _assert_summary_payload(metrics, anchored.summaries())
    joins = {
        "predictions_rows": oracle.prediction_rows,
        "scored_rows": oracle.scored_rows,
        "excluded_immature_rows": oracle.excluded_rows,
        "dates": oracle.coverage,
    }
    receipt = {
        **identity,
        "status": "validated",
        "kind": "supplied_benchmark_scoring_only",
        "trained_models": 0,
        "scoring_contract": CONTRACT,
        "metrics": metrics,
        "self_contribution_max_abs": max(abs(value) for value in persisted.values()),
        "nmmc": None,
        "nmmc_reason": "matched_meta_model_unavailable",
        "scoring_manifest": str(scoring / "manifest.json"),
    }
    assert_typed_equal(json.loads((out / "validation.json").read_text()), {**receipt, "source_population": joins})
    assert_typed_equal(json.loads(completed.stdout), receipt, "$stdout")
    assert_typed_equal(json.loads((out / "coverage.json").read_text()), oracle.coverage, "$coverage")
    provenance = json.loads((out / "score_provenance.json").read_text())
    sources = [ws.data.version_root / name for name in BENCHMARK_SOURCES]
    assert_fixture_provenance(truth, provenance, anchored, sources=sources, inventory=records)
    assert_typed_equal(provenance["execution"], {"requested_stage": stage, "refreshed_canonical_stages": executed})
    assert_typed_equal(provenance["stages"], persisted_manifest(anchored, folds=None)["stages"])
    keys = SCORE_PROVENANCE_KEYS | {"execution", "stages"}
    if dates:
        keys |= {"era_filter"}
        era_filter = {"mode": "restrict", "eras": sorted(dates), "population_fingerprint": None}
        assert_typed_equal(provenance["era_filter"], era_filter, "$.era_filter")
    assert set(provenance) == keys, sorted(set(provenance) ^ keys)


def test_cli_score_benchmark_persists_validated_oracle_exact_receipts(make_workspace) -> None:
    ws = make_workspace(SPEC)
    inputs, records = _scoring_inputs(ws), _benchmark_sources(ws)
    args = ["run", "score-benchmark", "--workspace", str(ws.root), "--output-dir", "bench"]
    try:
        completed = run_cli(args, cwd=ws.root)
    finally:
        assert _scoring_inputs(ws) == inputs, "score-benchmark changed its inputs"
    assert_benchmark_receipts(completed, ws, "bench", records=records)
    # Receipts are never overwritten: the refused rerun leaves every receipt and input exactly as it was.
    receipts = _tree_inventory(ws.root / "bench")
    try:
        again = run_cli(args, cwd=ws.root)
    finally:
        assert _scoring_inputs(ws) == inputs and _tree_inventory(ws.root / "bench") == receipts
    assert again.returncode == 1 and "File exists" in again.stderr and again.stdout == ""


def test_cli_score_benchmark_bounded_dates_and_missing_date_contract(make_workspace) -> None:
    ws = make_workspace(SPEC)
    date = ws.data.blocks[SPEC.validation_from + 1].date
    args = ["run", "score-benchmark", "--workspace", str(ws.root)]
    inputs, records = _scoring_inputs(ws), _benchmark_sources(ws)
    try:
        ok = run_cli([*args, "--output-dir", "one", "--dates", date], cwd=ws.root)
    finally:
        assert _scoring_inputs(ws) == inputs, "score-benchmark changed its inputs"
    assert_benchmark_receipts(ok, ws, "one", records=records, dates=(date,))
    try:
        bad = run_cli([*args, "--output-dir", "two", "--dates", f"{date},2031-01-03"], cwd=ws.root)
    finally:
        assert _scoring_inputs(ws) == inputs, "score-benchmark changed its inputs"
    assert bad.returncode == 1 and bad.stdout == ""
    assert bad.stderr.strip().splitlines()[-1] == "unity_requested_dates_missing:2031-01-03"
    two = ws.root / "two"  # a rejected request writes no receipt (its fresh directory may remain, empty)
    assert not two.exists() or not [path for path in two.rglob("*") if not path.is_dir()]


def test_api_score_benchmark_maps_missing_data_to_package_error(tmp_path: Path) -> None:
    with pytest.raises(PackageError) as caught:
        api.score_benchmark(api.BenchmarkScoreRequest(workspace_root=str(tmp_path), output_dir="out"))
    assert str(caught.value) == "unity_local_targets_and_neutralizers_required"


# --------------------------------------------------------------------------- #
# numereng run score (persisted run)
# --------------------------------------------------------------------------- #


def test_cli_run_score_persists_and_reloads_every_artifact(make_workspace) -> None:
    ws = make_workspace(SPEC)
    inputs = _scoring_inputs(ws)
    completed = run_cli(["run", "score", "--run-id", RUN_ID, "--workspace", str(ws.root)], cwd=ws.root)
    assert _scoring_inputs(ws) == inputs
    assert_persisted_run(completed, ws, ws.data, ws.data.version_root)
    assert pd.read_parquet(ws.run_dir / "artifacts/scoring/post_fold_per_era.parquet")["era"].tolist() == (
        ws.data.scored_dates
    )


def test_cli_run_score_trailing_objective_reaches_manifests_and_metric_index(make_workspace) -> None:
    """205 dates: full vs last-200 summaries differ and every copy, including the store index, is exact."""
    ws = make_workspace(WINDOW_SPEC, blocks=window_blocks())
    inputs = _scoring_inputs(ws)
    completed = run_cli(["run", "score", "--run-id", RUN_ID, "--workspace", str(ws.root)], cwd=ws.root)
    assert _scoring_inputs(ws) == inputs
    assert_persisted_run(completed, ws, ws.data, ws.data.version_root)
    summaries = expected_unity(ws.data).summaries()
    objective = "neutral_benchmark_contribution_last_200_dates"
    assert (summaries["neutral_benchmark_contribution"]["n_dates"], summaries[objective]["n_dates"]) == (205, 200)
    for stat in ("mean", "std", "sharpe", "max_drawdown"):
        whole, tail = summaries["neutral_benchmark_contribution"][stat], summaries[objective][stat]
        assert abs(whole - tail) > 0.05 * abs(whole), stat  # type: ignore[operator]
    manifest = json.loads((ws.run_dir / "artifacts/scoring/manifest.json").read_text())
    assert manifest["research_objective"] == f"{objective}.mean"
    np.testing.assert_allclose(_indexed_metrics(ws.store)[f"{objective}.mean"][0], summaries[objective]["mean"], **TOL)


def test_run_score_excludes_frozen_holdout_and_gap_dates(make_workspace, monkeypatch) -> None:
    blocks = generate_blocks(SPEC)
    dates = tuple(block.date for block in blocks if block.prediction is not None)
    frozen = holdout.build_spec(era_order=dates, holdout_n_eras=2, era_gap=1, frozen_at="2026-11-30T00:00:00Z")
    hidden = set(frozen.holdout_eras or ()) | set(frozen.gap_eras or ())
    for block in blocks:
        if block.date in set(frozen.holdout_eras or ()):
            block.prediction = np.full_like(block.prediction, np.nan)  # never read by loop scoring
    ws = make_workspace(SPEC, blocks=blocks, experiment_holdout=frozen)
    monkeypatch.chdir(ws.root)  # D5: datasets resolve from CWD/.numereng/datasets
    inputs = _scoring_inputs(ws)
    try:
        result = api.score_run(api.ScoreRunRequest(run_id=RUN_ID, workspace_root=str(ws.root)))
    finally:
        assert _scoring_inputs(ws) == inputs, "run score changed its scoring inputs"
    visible = [date for date in dates if date not in hidden]
    assert visible and sorted(expected_unity(ws.data, excluded_dates=hidden).values["ncorr"]) == visible
    # Every expected (metric, series type, date), fold and summary comes from the holdout oracle on the visible
    # dates: exact coverage and uniqueness of every persisted frame first, then values, copies and provenance.
    record = {"mode": "exclude", "eras": sorted(hidden), "population_fingerprint": None}
    response = result.model_dump()
    assert_persisted_scores(
        response, ws, ws.data, ws.data.version_root, excluded=hidden, era_filter=record, experiment_id=EXPERIMENT_ID
    )
    for path in (ws.run_dir / "artifacts/scoring").glob("*.parquet"):  # no hidden date in any persisted frame
        frame = pd.read_parquet(path)
        if "era" in frame:
            assert set(frame["era"]).isdisjoint(hidden), path.name


def test_api_score_run_maps_unity_data_errors(make_workspace, monkeypatch) -> None:
    ws = make_workspace(SPEC)
    monkeypatch.chdir(ws.root)
    frame = pd.read_parquet(ws.predictions_path)
    frame.loc[frame.index[0], "prediction"] = np.inf
    frame.to_parquet(ws.predictions_path, index=False)
    inputs = _scoring_inputs(ws)  # after the intentional write; the rejection must leave every input as it is
    with pytest.raises(PackageError) as caught:
        try:
            api.score_run(api.ScoreRunRequest(run_id=RUN_ID, workspace_root=str(ws.root)))
        finally:
            assert _scoring_inputs(ws) == inputs, "run score changed its scoring inputs"
    first_date = frame["date"].iloc[0]
    assert str(caught.value) == f"training_score_data_load_failed:unity_predictions_nonfinite:{first_date}"


# --------------------------------------------------------------------------- #
# Known entry-point defects (strict pins)
# --------------------------------------------------------------------------- #


def test_constant_prediction_date_maps_to_a_data_load_error(make_workspace, monkeypatch) -> None:
    blocks = generate_blocks(SPEC)
    constant = blocks[SPEC.lead_dates + 2]
    constant.prediction = np.full_like(constant.prediction, 0.25)
    ws = make_workspace(SPEC, blocks=blocks)
    monkeypatch.chdir(ws.root)
    inputs = _scoring_inputs(ws)
    with pytest.raises(PackageError) as caught:
        try:
            api.score_run(api.ScoreRunRequest(run_id=RUN_ID, workspace_root=str(ws.root)))
        finally:  # the defect and a repaired error alike leave every scoring input exactly as it was
            assert _scoring_inputs(ws) == inputs, "run score changed its scoring inputs"
    message = str(caught.value)
    cause = caught.value.__cause__ or caught.value.__context__
    if message == "training_score_unexpected_error:AssertionError" and cause is not None:
        chain = [cause]
        while chain[-1].__cause__ or chain[-1].__context__:
            chain.append(chain[-1].__cause__ or chain[-1].__context__)  # type: ignore[arg-type]
        if any(is_d1_assertion(exc) for exc in chain):
            observed("D1", f"API message {message!r} for constant date {constant.date}")
    assert message.startswith("training_score_data_load_failed:unity_") and constant.date in message, message


@pytest.mark.parametrize("layout", ["other_cwd", "profile_store_db"])
def test_run_score_finds_datasets_through_the_workspace_store(make_workspace, tmp_path: Path, layout: str) -> None:
    ws = make_workspace(SPEC)
    cwd, store = ws.root, ws.store
    if layout == "other_cwd":
        cwd = tmp_path / "elsewhere"
        cwd.mkdir()
    else:
        store = ws.root / "db"
        ws.store.rename(store)
        run_dir = store / "runs" / RUN_ID
        ws = Workspace(ws.root, store, ws.data, run_dir, run_dir / "artifacts/predictions/predictions.parquet")
        profile = ws.root / PROFILE
        profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps({"store": {"root": "db"}}))
    inputs = _scoring_inputs(ws)
    indexed_before = _metric_snapshot(store)
    run_files_before = _run_files(ws.run_dir)
    records = {name: (ws.run_dir / name).read_bytes() for name in ("run.json", "results.json", "resolved.json")}
    try:
        completed = run_cli(["run", "score", "--run-id", RUN_ID, "--workspace", str(ws.root)], cwd=cwd)
    finally:
        # Success and error alike: the profile (or its absence) that locates the run, the run's predictions,
        # resolved config and complete dataset inventory.
        assert _scoring_inputs(ws) == inputs, "run score changed its own scoring inputs"
    if completed.returncode == 1 and completed.stderr.strip() == D5_MISSING_DATASETS:
        # The exact failure persisted nothing: run records unchanged, no scores, provenance or artifacts.
        assert completed.stdout == ""
        assert _metric_snapshot(store) == indexed_before
        # Logging/runtime bookkeeping is allowed even on failure; scientific inputs/outputs are not.
        operational = {"run.log", "runtime.json", ".train.lock.guard"}
        assert {
            key: value for key, value in _run_files(ws.run_dir).items() if key not in operational
        } == run_files_before
        assert {name: (ws.run_dir / name).read_bytes() for name in records} == records
        written = ("metrics.json", "score_provenance.json", "artifacts/scoring")
        assert not [name for name in written if (ws.run_dir / name).exists()]
        observed("D5", f"{layout}: {completed.stderr.strip()}")
    # Desired: scored from the --workspace store's own datasets, complete and oracle-exact.
    assert_persisted_run(completed, ws, ws.data, store / "datasets/v6.0")


def _foreign_blocks(blocks: list[DateBlock], seed: int = SPEC.seed + 1) -> list[DateBlock]:
    """An independent draw (another seed) on the same dates, row keys and folds: every value differs."""
    foreign = generate_blocks(replace(SPEC, seed=seed))
    for theirs, ours in zip(foreign, blocks, strict=True):
        assert (theirs.date, len(theirs.tickers), theirs.cv_fold) == (ours.date, len(ours.tickers), ours.cv_fold)
        theirs.tickers = ours.tickers.copy()
    return foreign


def _scored_against(predictions: UnityData, datasets: UnityData) -> UnityData:
    """Truth for `predictions`' values and folds scored with `datasets`' labels, neutralizers and benchmark."""
    truth = copy.deepcopy(datasets)
    for block, source in zip(truth.blocks, predictions.blocks, strict=True):
        assert block.date == source.date and np.array_equal(block.tickers, source.tickers)
        block.prediction = None if source.prediction is None else source.prediction.copy()
        block.cv_fold = source.cv_fold
    return truth


def test_run_score_never_reads_another_workspaces_datasets(tmp_path: Path) -> None:
    a = build_workspace(tmp_path / "a", SPEC)
    b = build_workspace(tmp_path / "b", SPEC, blocks=_foreign_blocks(a.data.blocks))
    # Same dates and row keys; B's predictions and every one of B's dataset files differ from A's.
    assert [blk.date for blk in a.data.blocks] == [blk.date for blk in b.data.blocks]
    assert all(np.array_equal(x.tickers, y.tickers) for x, y in zip(a.data.blocks, b.data.blocks, strict=True))
    assert file_sha256(a.predictions_path) != file_sha256(b.predictions_path)
    assert all(x[1] != y[1] for x, y in zip(_store_files(a.store), _store_files(b.store), strict=True))
    # Both expected branches score A's predictions, never B's: with A's datasets when repaired, with B's in
    # the defect. The four prediction/dataset pairings differ on every date and metric by > 1e-5 (TOL is 1e-9).
    repaired, defect = a.data, _scored_against(a.data, b.data)
    pairings = [expected_unity(truth).values for truth in (repaired, defect, _scored_against(b.data, a.data), b.data)]
    for x, y in combinations(pairings, 2):
        assert x.keys() == y.keys() == {"ncorr", "neutral_benchmark_contribution"}
        assert all(x[key].keys() == y[key].keys() for key in x)
        assert all(abs(x[key][d] - y[key][d]) > 1e-5 for key in x for d in x[key]), (x, y)
    frozen = (_scoring_inputs(a), _dataset_inventory(b.store), _profile(b.root))
    foreign_files, foreign_index = _run_files(b.run_dir), _metric_snapshot(b.store)
    try:
        completed = run_cli(["run", "score", "--run-id", RUN_ID, "--workspace", str(a.root)], cwd=b.root)
    finally:
        # Either branch: A's profile, predictions, resolved config and complete dataset inventory, B's profile
        # and complete dataset inventory, and every foreign run file and indexed metric stay exactly as frozen.
        assert (_scoring_inputs(a), _dataset_inventory(b.store), _profile(b.root)) == frozen
        assert _run_files(b.run_dir) == foreign_files and _metric_snapshot(b.store) == foreign_index
    if completed.returncode == 0 and _dataset_sources(a.run_dir) == _store_files(b.store):
        # Defect branch: A's run, predictions and store, complete and exact against B's datasets and files.
        assert_persisted_run(completed, a, defect, b.data.version_root)
        observed("D5", "workspace A scored from B's datasets (complete B-oracle payload and B fingerprints in A's run)")
    assert_persisted_run(completed, a, repaired, a.data.version_root)


STALE_SEED = SPEC.seed + 2  # the stale default store: an independent draw on the configured row keys


def _stale_default_mixture(configured: UnityData, stale: UnityData) -> UnityData:
    """The baseline's observed source mixture, as independent truth: the configured run's predictions and folds,
    the stale default store's labels and neutralizers, and only the configured store's validation benchmark
    file (no benchmark on train-split dates)."""
    truth = _scored_against(configured, stale)
    for index, (block, source) in enumerate(zip(truth.blocks, configured.blocks, strict=True)):
        validation = index >= configured.spec.validation_from and source.benchmark is not None
        block.benchmark = source.benchmark.copy() if validation else None  # type: ignore[union-attr]
    return truth


def test_run_score_prefers_the_configured_store_over_a_stale_default_store(tmp_path: Path) -> None:
    built = build_workspace(tmp_path / "ws", SPEC)
    root, store = built.root, built.root / "db"
    built.store.rename(store)
    profile = root / PROFILE
    profile.parent.mkdir(parents=True)
    profile.write_text(json.dumps({"store": {"root": "db"}}))
    run_dir = store / "runs" / RUN_ID
    version_root = store / "datasets/v6.0"
    configured = replace(
        built.data,
        root=store,
        data_root=store / "datasets",
        version_root=version_root,
        predictions_path=run_dir / "artifacts/predictions/predictions.parquet",
    )
    ws = Workspace(root, store, configured, run_dir, configured.predictions_path)
    # The stale default store: datasets only, an independent draw on the configured dates, row keys and folds.
    default = root / ".numereng"
    stale = write_unity_dataset(default, SPEC, blocks=_foreign_blocks(configured.blocks, STALE_SEED))
    stale.predictions_path.unlink()
    assert sorted(_tree_inventory(default)) == sorted(f"datasets/v6.0/{name}" for name in DATASET_FILES)
    assert all(np.array_equal(x.tickers, y.tickers) for x, y in zip(configured.blocks, stale.blocks, strict=True))
    assert all(x[1] != y[1] for x, y in zip(_store_files(store), _store_files(default), strict=True))
    # Independent expectations, all with the configured run's predictions: the configured store (repair), the
    # baseline's mixture (defect) and the stale store alone (a resolver preferring it). Every metric of the
    # configured result differs from both by > 1e-5 (TOL is 1e-9); the mixture differs from the stale-only
    # result in BMC, which the mixture has on validation dates only.
    mixed = _stale_default_mixture(configured, stale)
    wanted, observed_mix, stale_only = (
        expected_unity(truth).values for truth in (configured, mixed, _scored_against(configured, stale))
    )
    bmc, validation = (
        "neutral_benchmark_contribution",
        [block.date for block in configured.blocks[SPEC.validation_from :]],
    )
    assert wanted.keys() == observed_mix.keys() == stale_only.keys() == {"ncorr", bmc}
    assert sorted(observed_mix[bmc]) == validation and sorted(wanted[bmc]) == configured.scored_dates
    for other in (observed_mix, stale_only):
        assert all(abs(other[key][d] - wanted[key][d]) > 1e-5 for key in other for d in other[key]), other
    assert all(abs(observed_mix[bmc][d] - stale_only[bmc][d]) > 1e-5 for d in validation)
    mixture = [stale.version_root / name for name in DATASET_FILES[:4]] + [
        version_root / "validation_benchmark_models.parquet"
    ]
    frozen = (_scoring_inputs(ws), _tree_inventory(default))
    try:
        completed = run_cli(["run", "score", "--run-id", RUN_ID, "--workspace", str(root)], cwd=root)
    finally:
        # Every branch: the profile, the run's predictions and resolved config, the configured store's complete
        # dataset inventory and the complete stale default store (no index, run or file added) stay as frozen.
        assert (_scoring_inputs(ws), _tree_inventory(default)) == frozen, "run score changed its scoring inputs"
    if completed.returncode == 0 and _dataset_sources(run_dir) == [(str(p.resolve()), file_sha256(p)) for p in mixture]:
        # Defect branch: the complete persisted run, exact against the mixture's independent oracle and files.
        assert_persisted_run(completed, ws, mixed, version_root, datasets=mixture)
        observed(
            "D5",
            "profile store db scored from the stale default store's labels and neutralizers with the configured "
            "validation benchmark (complete mixture-oracle payload and mixture fingerprints)",
        )
    # Desired: the configured store's complete scientific result and source paths.
    assert_persisted_run(completed, ws, configured, version_root)
