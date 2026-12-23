"""Unity provenance, canonical artifact frames and persisted/reloaded artifact contracts.

USAGE: uv run pytest tests/invariants/unity_scoring/test_provenance_artifacts.py -q
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numereng.features.holdout import EraFilter
from numereng.features.scoring.artifacts import persist_scoring_artifacts
from numereng.features.scoring.models import BenchmarkSource
from numereng.features.scoring.service import run_scoring
from numereng.features.scoring.unity_artifacts import build_unity_artifacts, run_unity_scoring
from numereng.features.training.errors import TrainingDataError, TrainingError

from ._oracle import expected_unity, file_sha256
from ._synth import BENCHMARK_COL, JUPITER60, META_COL, UnitySpec, read_frame, rewrite_frame, write_unity_dataset
from .conftest import LOOSE, NUMERAI_TOOLS_VERSION, assert_matches_oracle, score, series_dict, unity_request

# --------------------------------------------------------------------------- #
# Expected contract constants
# --------------------------------------------------------------------------- #

SPEC = UnitySpec(seed=71, n_dates=5, rows=340, meta=True, cv_folds=2, benchmark_missing=(1,), meta_missing=(3,))
PROVENANCE_KEYS = {
    "scoring_contract",
    "data_version",
    "numerai_tools_version",
    "columns",
    "sources",
    "joins",
    "population_sha256",
    "population_policy",
    "metric_semantics",
    "research_objective",
    "summary_windows",
}
SEMANTICS = {
    "ncorr": "official neutral_correlation against Jupiter60",
    "neutral_benchmark_contribution": "official neutral_contribution against benchmark; proxy, not NMMC",
}
NMMC_PRESENT = "official neutral_contribution against explicitly supplied meta-model"
NMMC_ABSENT = "unavailable: no matched meta-model observations"
BASE_COLUMNS = ["run_id", "config_hash", "seed", "target_col", "payout_target_col", "prediction_col"]
STATS = ["mean", "std", "sharpe", "max_drawdown", "n_dates"]


def _split_files(data, *names: str) -> list[Path]:
    return [data.version_root / f"{split}{suffix}.parquet" for suffix in names for split in ("train", "validation")]


# --------------------------------------------------------------------------- #
# Score provenance
# --------------------------------------------------------------------------- #


def test_provenance_is_complete_exact_and_json_strict(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    _, provenance, _ = score(data)
    assert set(provenance) == PROVENANCE_KEYS
    assert provenance["scoring_contract"] == "classic-unity-v1"
    assert provenance["data_version"] == "v6.0"
    assert provenance["numerai_tools_version"] == NUMERAI_TOOLS_VERSION
    assert provenance["columns"] == {
        "identity": ["date", "numerai_ticker"],
        "era": "date",
        "id": "numerai_ticker",
        "targets": [JUPITER60],
        "payout_target": JUPITER60,
        "prediction": ["prediction"],
        "benchmark": BENCHMARK_COL,
        "neutralizers": [f"neutralizer_column_{index}" for index in range(300)],
    }
    assert provenance["population_policy"] == "complete_dated_universe_then_selected_target_maturity"
    assert provenance["metric_semantics"] == {**SEMANTICS, "nmmc": NMMC_PRESENT}
    assert provenance["research_objective"] == "neutral_benchmark_contribution_last_200_dates.mean"
    assert provenance["summary_windows"] == {
        "full": "all eligible scored dates in this evaluation partition",
        "last_200_dates": "latest 200 eligible dates; unavailable with fewer than 200",
    }
    coverage = provenance["joins"]["dates"]
    assert [row["benchmark_available"] for row in coverage] == [True, False, True, True, True]
    assert [row["meta_model_available"] for row in coverage] == [True, True, True, False, True]
    json.dumps(provenance, allow_nan=False)
    without_meta = score(replace(data, meta_path=None))[1]
    assert without_meta["metric_semantics"] == {**SEMANTICS, "nmmc": NMMC_ABSENT}


def test_source_fingerprints_identify_every_exact_input_once(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    _, provenance, _ = score(data)
    expected = [
        data.predictions_path,
        *_split_files(data, ""),
        *_split_files(data, "_neutralizer"),
        *_split_files(data, "_benchmark_models"),
        data.meta_path,
    ]
    files = provenance["sources"]["files"]
    assert [entry["path"] for entry in files] == [str(path.resolve()) for path in expected]
    for entry, path in zip(files, expected, strict=True):
        stat = path.stat()
        assert entry == {
            "path": str(path.resolve()),
            "sha256": file_sha256(path),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    assert provenance["sources"]["predictions"] == files[0]


def test_meta_model_equal_to_benchmark_file_is_fingerprinted_once_and_scores_identically(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, UnitySpec(seed=72, n_dates=4, rows=330))
    bench = data.version_root / "validation_benchmark_models.parquet"
    _, provenance, series = score(data, meta_model_path=bench, meta_model_col=BENCHMARK_COL)
    paths = [entry["path"] for entry in provenance["sources"]["files"]]
    assert len(paths) == len(set(paths)) and paths.count(str(bench.resolve())) == 1
    values = series_dict(series)
    validation_dates = [row["date"] for row in provenance["joins"]["dates"] if row["meta_model_available"]]
    assert validation_dates == data.scored_dates[2:]
    for date in validation_dates:
        assert values["nmmc"][date] == values["neutral_benchmark_contribution"][date]


def test_target_paths_select_matching_neutralizer_and_benchmark_splits(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    frame = read_frame(data.predictions_path)
    rewrite_frame(data.predictions_path, frame.loc[frame["date"].isin(data.scored_dates[2:])])
    validation = data.version_root / "validation.parquet"
    _, provenance, _ = score(replace(data, meta_path=None), target_paths=(validation,))
    assert [entry["path"] for entry in provenance["sources"]["files"]] == [
        str(path.resolve())
        for path in (
            data.predictions_path,
            validation,
            data.version_root / "validation_neutralizer.parquet",
            data.version_root / "validation_benchmark_models.parquet",
        )
    ]


def test_custom_benchmark_file_is_used_alone(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, UnitySpec(seed=73, n_dates=4, rows=330))
    custom = tmp_path / "custom_bench.parquet"
    shutil.copy(data.version_root / "validation_benchmark_models.parquet", custom)
    rewrite_frame(custom, read_frame(custom).rename(columns={BENCHMARK_COL: "my_bench"}))
    _, provenance, series = score(data, benchmark_path=custom, benchmark_col="my_bench")
    bench_paths = [e["path"] for e in provenance["sources"]["files"] if "bench" in Path(e["path"]).name]
    assert bench_paths == [str(custom.resolve())]
    assert [row["benchmark_available"] for row in provenance["joins"]["dates"]] == [False, False, True, True]
    assert sorted(series_dict(series)["neutral_benchmark_contribution"]) == data.scored_dates[2:]
    official = score(data, benchmark_path=data.version_root / "validation_benchmark_models.parquet")[1]
    assert all(row["benchmark_available"] for row in official["joins"]["dates"])


def test_wholly_absent_optional_references_score_ncorr_only(tmp_path: Path) -> None:
    """No benchmark files and no meta path is a successful NCORR-only score, unlike an explicit missing path."""
    data = write_unity_dataset(tmp_path, UnitySpec(seed=75, n_dates=4, rows=330, benchmark=False, cv_folds=2))
    assert not list(data.version_root.glob("*_benchmark_models.parquet")) and data.meta_path is None
    summaries, provenance, series = score(data)
    expected = expected_unity(data, benchmark=False)
    assert sorted(series) == ["ncorr"] and sorted(summaries) == ["ncorr", "ncorr_last_200_dates"]
    assert_matches_oracle(series, expected, LOOSE)
    assert provenance["joins"]["dates"] == expected.coverage
    assert not any(row["benchmark_available"] or row["meta_model_available"] for row in expected.coverage)
    expected_files = [data.predictions_path, *_split_files(data, ""), *_split_files(data, "_neutralizer")]
    assert [entry["path"] for entry in provenance["sources"]["files"]] == [str(p.resolve()) for p in expected_files]
    assert [entry["sha256"] for entry in provenance["sources"]["files"]] == [file_sha256(p) for p in expected_files]
    assert provenance["metric_semantics"] == {**SEMANTICS, "nmmc": NMMC_ABSENT}
    assert provenance["columns"]["benchmark"] == BENCHMARK_COL
    bundle = build_unity_artifacts(unity_request(data, meta_model_data_path=None), summaries, series)
    assert bundle.manifest["metric_keys"] == ["ncorr"]
    assert bundle.manifest["stages"]["omissions"]["nmmc"] == "matched_meta_model_unavailable"
    folds = bundle.stage_frames["post_fold_per_era"]
    assert folds["era"].tolist() == data.scored_dates and "ncorr" in folds.columns
    assert not {"neutral_benchmark_contribution", "nmmc"} & set(folds.columns)
    assert list(bundle.stage_frames["post_fold_snapshots"].filter(like="_fold_mean").columns) == ["ncorr_fold_mean"]


# --------------------------------------------------------------------------- #
# Canonical artifact frames
# --------------------------------------------------------------------------- #


def test_artifact_frames_are_exact_projections_of_unity_scores(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    request = unity_request(data)
    summaries, _, series = score(data)
    bundle = build_unity_artifacts(request, summaries, series)
    stages = bundle.stage_frames
    values = series_dict(series)
    metric = stages["run_metric_series"]
    assert list(metric.columns) == [*BASE_COLUMNS, "era", "metric_key", "series_type", "value", "scoring_contract"]
    assert metric["scoring_contract"].eq("classic-unity-v1").all()
    assert metric[BASE_COLUMNS].drop_duplicates().values.tolist() == [
        ["unity-run", "cfg-hash", None, JUPITER60, JUPITER60, "prediction"]
    ]
    assert sorted(metric["metric_key"].unique()) == sorted(values)
    for key, by_date in values.items():
        rows = metric.loc[metric["metric_key"] == key]
        per_era = rows.loc[rows["series_type"] == "per_era"]
        cumulative = rows.loc[rows["series_type"] == "cumulative"]
        assert dict(zip(per_era["era"], per_era["value"], strict=True)) == by_date
        dates = sorted(by_date)
        assert cumulative["era"].tolist() == dates
        np.testing.assert_array_equal(cumulative["value"].to_numpy(), np.cumsum([by_date[d] for d in dates]))
    core = stages["post_training_core_summary"]
    assert len(core) == 1
    expected_columns = [*BASE_COLUMNS, "scoring_contract"]
    for key, frame in summaries.items():
        expected_columns += [f"{key}_{stat}" for stat in STATS]
        for stat in STATS:
            assert core.iloc[0][f"{key}_{stat}"] == frame.iloc[0][stat] or (
                core.iloc[0][f"{key}_{stat}"] is None and frame.iloc[0][stat] is None
            ), (key, stat)
    assert list(core.columns) == expected_columns


def test_fold_frames_inner_join_ncorr_and_keep_missing_references_as_nan(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    summaries, _, series = score(data)
    stages = build_unity_artifacts(unity_request(data), summaries, series).stage_frames
    per_era = stages["post_fold_per_era"]
    values = series_dict(series)
    folds = {block.date: block.cv_fold for block in data.blocks if block.prediction is not None}
    assert per_era["era"].tolist() == data.scored_dates
    assert per_era["cv_fold"].tolist() == [folds[d] for d in data.scored_dates]
    for key in ("ncorr", "neutral_benchmark_contribution", "nmmc"):
        expected = [values[key].get(date, np.nan) for date in data.scored_dates]
        np.testing.assert_array_equal(per_era[key].to_numpy(), np.array(expected))
    assert np.isnan(per_era["neutral_benchmark_contribution"].iloc[1]) and np.isnan(per_era["nmmc"].iloc[3])
    snapshots = stages["post_fold_snapshots"]
    for fold, group in per_era.groupby("cv_fold"):
        row = snapshots.loc[snapshots["cv_fold"] == fold].iloc[0]
        for key in ("ncorr", "neutral_benchmark_contribution", "nmmc"):
            assert row[f"{key}_fold_mean"] == pytest.approx(float(np.nanmean(group[key])), rel=1e-15, abs=0)
    no_meta = score(replace(data, meta_path=None))
    stages = build_unity_artifacts(unity_request(data, meta_model_data_path=None), no_meta[0], no_meta[2]).stage_frames
    assert "nmmc" not in stages["post_fold_per_era"] and "nmmc_fold_mean" not in stages["post_fold_snapshots"]


def test_manifest_records_metrics_objective_and_omissions(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    expected = {
        "schema_version": "3",
        "summary_windows_version": 1,
        "contribution_folds_version": 1,
        "scoring_contract": "classic-unity-v1",
        "data_version": "v6.0",
        "metric_keys": ["ncorr", "neutral_benchmark_contribution", "nmmc"],
        "research_objective": "neutral_benchmark_contribution_last_200_dates.mean",
        "cumulative_derivation": "cumsum_over_sorted_era",
        "target_families": {"native_target": JUPITER60, "payout_target": JUPITER60},
        "post_fold_available": True,
        "post_training_full_available": False,
        "stages": {
            "emitted": ["post_fold_per_era", "post_fold_snapshots", "post_training_core_summary", "run_metric_series"],
            "omissions": {"post_training_full": "legacy_feature_neutral_diagnostics_not_applicable_to_unity"},
        },
    }
    summaries, _, series = score(data)
    assert build_unity_artifacts(unity_request(data), summaries, series).manifest == expected
    rewrite_frame(data.predictions_path, read_frame(data.predictions_path).drop(columns=["cv_fold"]))
    summaries, _, series = score(replace(data, meta_path=None))
    manifest = build_unity_artifacts(unity_request(data, meta_model_data_path=None), summaries, series).manifest
    assert manifest["metric_keys"] == ["ncorr", "neutral_benchmark_contribution"]
    assert manifest["post_fold_available"] is False
    assert manifest["stages"] == {
        "emitted": ["post_training_core_summary", "run_metric_series"],
        "omissions": {
            "post_training_full": "legacy_feature_neutral_diagnostics_not_applicable_to_unity",
            "nmmc": "matched_meta_model_unavailable",
        },
    }


def test_date_spanning_two_folds_is_rejected(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    frame = read_frame(data.predictions_path)
    first = frame.index[frame["date"] == data.scored_dates[0]][0]
    frame.loc[first, "cv_fold"] = 1
    rewrite_frame(data.predictions_path, frame)
    with pytest.raises(TrainingDataError) as caught:
        run_unity_scoring(request=unity_request(data))
    assert str(caught.value) == "unity_date_spans_multiple_folds"


# --------------------------------------------------------------------------- #
# Persisted artifacts and run-level provenance
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("stage", ["all", "post_training_core", "run_metric_series", "post_fold"])
def test_persisted_artifacts_reload_exactly(tmp_path: Path, stage: str) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    result = run_unity_scoring(request=unity_request(data, stage=stage))
    out = tmp_path / "out"
    persisted = persist_scoring_artifacts(
        result.artifacts, scoring_dir=out / "artifacts/scoring", output_dir=out, selected_stage=stage
    )
    files = {
        "all": ["post_fold_per_era", "post_fold_snapshots", "post_training_core_summary", "run_metric_series"],
        "post_training_core": ["post_training_core_summary", "run_metric_series"],
        "run_metric_series": ["run_metric_series"],
        "post_fold": ["post_fold_per_era", "post_fold_snapshots"],
    }[stage]
    written = {**persisted.chart_paths, **persisted.stage_paths}
    assert sorted(written) == files
    for key, path in written.items():
        reloaded = pd.read_parquet(path)
        pd.testing.assert_frame_equal(reloaded, result.artifacts.stage_frames[key].reset_index(drop=True))
    manifest = json.loads(persisted.manifest_path.read_text())
    assert {key: manifest[key] for key in result.artifacts.manifest} == result.artifacts.manifest
    assert manifest["requested_stage"] == stage
    assert sorted({**manifest["chart_files"], **manifest["stage_files"]}) == files
    assert list(result.refreshed_stages) == result.score_provenance["execution"]["refreshed_canonical_stages"]
    assert result.score_provenance["execution"]["requested_stage"] == stage


def test_run_level_provenance_records_execution_stages_and_filters(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    eras = frozenset(data.scored_dates[:3])
    # D7b: a supplied population fingerprint must be the scored rows' own (independent key encoding).
    frame = read_frame(data.predictions_path)
    visible = frame.loc[~frame["date"].isin(eras)]
    verified = hashlib.sha256(
        "\n".join(sorted(f"{d}\0{t}" for d, t in zip(visible["date"], visible["numerai_ticker"], strict=True))).encode()
    ).hexdigest()
    with pytest.raises(TrainingError) as caught:
        run_unity_scoring(
            request=unity_request(data, era_filter=EraFilter("exclude", eras, population_fingerprint="fp-1"))
        )
    assert str(caught.value) == "scoring_population_fingerprint_mismatch:supplied=fp-1"
    request = unity_request(data, era_filter=EraFilter("exclude", eras, population_fingerprint=verified))
    result = run_unity_scoring(request=request)
    provenance = result.score_provenance
    assert set(provenance) == PROVENANCE_KEYS | {"execution", "stages", "era_filter"}
    assert provenance["execution"] == {
        "requested_stage": "all",
        "refreshed_canonical_stages": ["run_metric_series", "post_fold", "post_training_core"],
    }
    assert provenance["stages"] == result.artifacts.manifest["stages"]
    assert provenance["era_filter"] == {"mode": "exclude", "eras": sorted(eras), "population_fingerprint": verified}
    assert result.policy.scoring_contract == "classic-unity-v1"
    assert (result.policy.fnc_feature_set, result.policy.fnc_target_policy) == ("not_applicable", "not_applicable")
    assert "era_filter" not in run_unity_scoring(request=unity_request(data)).score_provenance
    json.dumps(provenance, allow_nan=False)


def test_neutralization_sidecar_must_match_the_scored_prediction_bytes(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, SPEC)
    sidecar = data.predictions_path.with_suffix(".neutralization.json")
    payload = {"predictions": {"sha256": file_sha256(data.predictions_path)}, "method": "synthetic"}
    sidecar.write_text(json.dumps(payload))
    result = run_unity_scoring(request=unity_request(data))
    assert result.score_provenance["prediction_neutralization"] == payload
    sidecar.write_text(json.dumps({"predictions": {"sha256": "0" * 64}}))
    with pytest.raises(TrainingDataError) as caught:
        run_unity_scoring(request=unity_request(data))
    assert str(caught.value) == "prediction_neutralization_output_fingerprint_mismatch"


def test_unity_request_boundaries_are_explicit(tmp_path: Path) -> None:
    data = write_unity_dataset(tmp_path, UnitySpec(seed=74, n_dates=3, rows=320))
    for overrides in ({"era_col": "era"}, {"id_col": "id"}):
        with pytest.raises(TrainingDataError) as caught:
            run_unity_scoring(request=unity_request(data, **overrides))
        assert str(caught.value) == "unity_requires_date_and_numerai_ticker"
    with pytest.raises(TrainingError) as caught:
        run_scoring(request=unity_request(data, stage="fnc"), client=None)  # type: ignore[arg-type]
    assert type(caught.value) is TrainingError and str(caught.value) == "unity_uses_ncorr_not_classic_fnc"
    result = run_scoring(request=unity_request(data, stage="post_training_core"), client=None)  # type: ignore[arg-type]
    assert result.refreshed_stages == ("run_metric_series", "post_training_core")
    source = BenchmarkSource("path", BENCHMARK_COL, tmp_path / "absent.parquet", BENCHMARK_COL)
    with pytest.raises(FileNotFoundError):
        run_unity_scoring(request=unity_request(data, benchmark_source=source))
    assert META_COL == unity_request(data).meta_model_col
