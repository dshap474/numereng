"""Independent fixture truth and public adapter/persisted projections for strict defect controls.

Every expectation here comes from the independent oracle (`_oracle.expected_unity`), in-memory
fixture truth and live input bytes; no scorer output and no production artifact builder is used
as truth. Projections cover the complete public `run_unity_scoring` payload (per-era and
cumulative metric series, core summary, cv-fold frames, manifest, policy, execution, stage and
era-filter provenance) and a freshly persisted `selected_stage="all"` scoring directory (exact
file inventory, reloaded parquet frames, manifest.json). D4's refreshed-stage list is returned
to the caller for classification, never judged here. Called before a scorer-produced result
becomes a reference (D4, D6, D7b) and by the e2e persisted-run and benchmark-receipt judges. Every stage
frame's row keys (metric, series type, date or fold) are checked for exact coverage and uniqueness against
the oracle before any value is compared. Structured scientific provenance, manifests and policies are
compared with `assert_typed_equal`, so bool/int/float swaps fail. Judges that freeze their inputs
(`input_inventory`) pass the frozen records, so expected source hashes are never re-read after a scorer call.

USAGE:
    expected = expected_unity(data)
    assert_adapter_result(result, data, expected, era_filter=None, folds=fixture_folds(data))
    refreshed = assert_scoring_dir(out / "scoring", data, expected)  # requested_stage="all" by default
    frozen = input_inventory(tmp_path)  # right after each intentional fixture write
    assert_fixture_provenance(data, provenance, expected, inventory=frozen)
"""

from __future__ import annotations

import copy
import dataclasses
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from numereng.features.scoring.models import ResolvedScoringPolicy

from ._oracle import Expected, file_sha256
from ._synth import BENCHMARK_COL, JUPITER60, NEUTRALIZER_COLS, UnityData, read_frame
from .conftest import LOOSE, NUMERAI_TOOLS_VERSION, assert_summaries_match

# --------------------------------------------------------------------------- #
# Contract constants
# --------------------------------------------------------------------------- #

CONTRACT = "classic-unity-v1"
UNITY_RUN = {"run_id": "unity-run", "config_hash": "cfg-hash", "seed": None}  # conftest.unity_request
STATS = ("mean", "std", "sharpe", "max_drawdown", "n_dates")
FOLD_METRICS = ("ncorr", "neutral_benchmark_contribution", "nmmc")
STAGE_FILE_ORDER = ("run_metric_series", "post_fold_per_era", "post_fold_snapshots", "post_training_core_summary")
# Row keys per stage frame: exact coverage and uniqueness are judged before any value (the summary has one row).
FRAME_KEYS = {
    "run_metric_series": ("metric_key", "series_type", "era"),
    "post_fold_per_era": ("era",),
    "post_fold_snapshots": ("cv_fold",),
    "post_training_core_summary": (),
}
FULL_OMISSION = {"post_training_full": "legacy_feature_neutral_diagnostics_not_applicable_to_unity"}
NMMC_OMISSION = {"nmmc": "matched_meta_model_unavailable"}
SCORE_PROVENANCE_KEYS = frozenset(
    {
        "sources",
        "population_sha256",
        "joins",
        "scoring_contract",
        "data_version",
        "numerai_tools_version",
        "columns",
        "population_policy",
        "metric_semantics",
        "research_objective",
        "summary_windows",
    }
)


# --------------------------------------------------------------------------- #
# Typed structural equality
# --------------------------------------------------------------------------- #


def assert_typed_equal(actual: object, wanted: object, where: str = "$") -> None:
    """Equality that also requires identical builtin types at every node (so 1, 1.0 and True differ).

    Dataclass instances (for example ResolvedScoringPolicy) are compared field by field, because their
    generated `==` compares field tuples and would accept the same swaps.
    """
    assert type(actual) is type(wanted), (where, type(actual).__name__, type(wanted).__name__)
    if dataclasses.is_dataclass(wanted) and not isinstance(wanted, type):
        for item in dataclasses.fields(wanted):
            assert_typed_equal(getattr(actual, item.name), getattr(wanted, item.name), f"{where}.{item.name}")
    elif isinstance(wanted, dict):
        assert set(actual) == set(wanted), (where, sorted(map(str, set(actual) ^ set(wanted))))  # type: ignore[arg-type]
        for key, value in wanted.items():
            assert_typed_equal(actual[key], value, f"{where}.{key}")  # type: ignore[index]
    elif isinstance(wanted, (list, tuple)):
        assert len(actual) == len(wanted), (where, len(actual), len(wanted))  # type: ignore[arg-type]
        for index, (left, right) in enumerate(zip(actual, wanted, strict=True)):  # type: ignore[call-overload]
            assert_typed_equal(left, right, f"{where}[{index}]")
    else:
        assert actual == wanted, (where, actual, wanted)


def object_cell_types(frame: pd.DataFrame) -> dict[str, list[type]]:
    """Cell types of every object-dtype column, where pandas equality compares values with `==`."""
    return {
        str(name): [type(value) for value in frame[name].tolist()] for name in frame if frame[name].dtype.kind == "O"
    }


def assert_frame_typed_equal(actual: object, wanted: pd.DataFrame, **kwargs: object) -> None:
    """`assert_frame_equal` plus identical cell types in object columns (so 0.0, 0 and False, or None and NaN,
    differ). For comparing two scorer results; oracle frames use their own tolerance checks."""
    assert type(actual) is type(wanted), type(actual)
    pd.testing.assert_frame_equal(actual, wanted, **kwargs)  # type: ignore[arg-type]
    assert object_cell_types(actual) == object_cell_types(wanted)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Fixture inputs and scientific provenance
# --------------------------------------------------------------------------- #


def source_record(path: Path) -> dict[str, object]:
    """One provenance source record: resolved path, sha256, bytes and mtime_ns."""
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def input_inventory(root: Path) -> dict[str, dict[str, object]]:
    """Every non-directory entry under `root` (by path) with its source record: changed, added and removed
    files all differ. Taken immediately after each intentional fixture write and re-taken after every scorer
    call; a dangling link fails the stat."""
    return {str(path): source_record(path) for path in sorted(root.rglob("*")) if not path.is_dir()}


def fixture_sources(data: UnityData) -> list[Path]:
    """Input files in Unity's fingerprint order: predictions, targets, neutralizers, benchmarks, meta."""
    paths = [data.predictions_path]
    for suffix in ("", "_neutralizer", "_benchmark_models"):
        paths.extend(
            path
            for split in ("train", "validation")
            if (path := data.version_root / f"{split}{suffix}.parquet").is_file()
        )
    if data.meta_path is not None:
        paths.append(data.meta_path)
    return list(dict.fromkeys(paths))


def fixture_folds(data: UnityData) -> dict[str, int] | None:
    """Fixture cv_fold per scored date, or None when the predictions carry no folds."""
    folds = {block.date: block.cv_fold for block in data.blocks if block.prediction is not None}
    if all(fold is None for fold in folds.values()):
        return None
    assert all(isinstance(fold, int) for fold in folds.values()), folds
    return folds  # type: ignore[return-value]


def assert_fixture_provenance(
    data: UnityData,
    provenance: Mapping[str, object],
    expected: Expected,
    sources: Sequence[Path] | None = None,
    *,
    inventory: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Check input bytes, population and scientific provenance independently of the scorer.

    `sources` overrides the fixture's own file list (e2e runs move predictions into a run
    directory). `inventory` supplies source records frozen before the scorer ran (`input_inventory`);
    without it they are read from disk now. Every field is typed-equal (int, bool and float differ).
    D2 omission removes metric cells, not input observations: coverage and counts continue to
    describe the evaluated population, including undefined dates.
    """
    paths = sources if sources is not None else fixture_sources(data)
    files = [dict(inventory[str(path)]) if inventory is not None else source_record(path) for path in paths]
    assert_typed_equal(provenance["sources"], {"predictions": files[0], "files": files}, "$.sources")
    assert_typed_equal(provenance["population_sha256"], expected.population_sha256, "$.population_sha256")
    joins = {
        "predictions_rows": expected.prediction_rows,
        "scored_rows": expected.scored_rows,
        "excluded_immature_rows": expected.excluded_rows,
        "dates": expected.coverage,
    }
    assert_typed_equal(provenance["joins"], joins, "$.joins")
    assert_typed_equal(provenance["scoring_contract"], CONTRACT)
    assert_typed_equal(provenance["data_version"], "v6.0")
    assert_typed_equal(provenance["numerai_tools_version"], NUMERAI_TOOLS_VERSION)
    columns = {
        "identity": ["date", "numerai_ticker"],
        "era": "date",
        "id": "numerai_ticker",
        "targets": list(data.spec.targets),
        "payout_target": JUPITER60,
        "prediction": [data.spec.pred_name],
        "benchmark": BENCHMARK_COL,
        "neutralizers": list(NEUTRALIZER_COLS),
    }
    assert_typed_equal(provenance["columns"], columns, "$.columns")
    policy = "complete_dated_universe_then_selected_target_maturity"
    assert_typed_equal(provenance["population_policy"], policy, "$.population_policy")
    semantics = {
        "ncorr": "official neutral_correlation against Jupiter60",
        "neutral_benchmark_contribution": "official neutral_contribution against benchmark; proxy, not NMMC",
        "nmmc": (
            "official neutral_contribution against explicitly supplied meta-model"
            if any(row["meta_model_available"] for row in expected.coverage)
            else "unavailable: no matched meta-model observations"
        ),
    }
    assert_typed_equal(provenance["metric_semantics"], semantics, "$.metric_semantics")
    objective = "neutral_benchmark_contribution_last_200_dates.mean"
    assert_typed_equal(provenance["research_objective"], objective, "$.research_objective")
    windows = {
        "full": "all eligible scored dates in this evaluation partition",
        "last_200_dates": "latest 200 eligible dates; unavailable with fewer than 200",
    }
    assert_typed_equal(provenance["summary_windows"], windows, "$.summary_windows")


# --------------------------------------------------------------------------- #
# Adapter projections (stage "all", Jupiter60 only)
# --------------------------------------------------------------------------- #


def executed_stages(folds: Mapping[str, int] | None) -> list[str]:
    return ["run_metric_series", *(["post_fold"] if folds is not None else []), "post_training_core"]


def adapter_frames(
    data: UnityData, expected: Expected, *, run: Mapping[str, object] = UNITY_RUN, folds: Mapping[str, int] | None
) -> dict[str, pd.DataFrame]:
    """Stage frames built from oracle values: series per era then cumulative (sorted dates), summaries, folds."""
    identity = {
        **run,
        "target_col": JUPITER60,
        "payout_target_col": JUPITER60,
        "prediction_col": data.spec.pred_name,
    }
    stamp = {"scoring_contract": CONTRACT}
    core = {**identity, **stamp}
    for key, stats in expected.summaries().items():
        core.update({f"{key}_{stat}": stats[stat] for stat in STATS})
    rows = []
    for key in sorted(expected.values):
        dates = sorted(expected.values[key])
        per_era = [expected.values[key][date] for date in dates]
        for kind, values in (("per_era", per_era), ("cumulative", np.cumsum(per_era).tolist())):
            rows.extend(
                {**identity, "era": date, "metric_key": key, "series_type": kind, "value": float(value), **stamp}
                for date, value in zip(dates, values, strict=True)
            )
    frames = {"run_metric_series": pd.DataFrame(rows), "post_training_core_summary": pd.DataFrame([core])}
    if folds is None:
        return frames
    metrics = [key for key in FOLD_METRICS if key in expected.values]
    dates = sorted(expected.values["ncorr"])
    per_date = [
        {
            "era": date,
            "cv_fold": folds[date],
            **{key: expected.values[key].get(date, np.nan) for key in metrics},
            **identity,
            **stamp,
        }
        for date in dates
    ]
    snapshots = []
    for fold in sorted({folds[date] for date in dates}):
        members = [date for date in dates if folds[date] == fold]
        means = {}
        for key in metrics:
            values = [expected.values[key][date] for date in members if date in expected.values[key]]
            means[f"{key}_fold_mean"] = float(np.mean(values)) if values else np.nan
        snapshots.append({"cv_fold": fold, **means, **identity, **stamp})
    frames["post_fold_per_era"] = pd.DataFrame(per_date)
    frames["post_fold_snapshots"] = pd.DataFrame(snapshots)
    return frames


def adapter_manifest(expected: Expected, frames: Iterable[str], *, folds: Mapping[str, int] | None) -> dict:
    omissions = {**FULL_OMISSION, **({} if "nmmc" in expected.values else NMMC_OMISSION)}
    return {
        "schema_version": "3",
        "summary_windows_version": 1,
        "contribution_folds_version": 1,
        "scoring_contract": CONTRACT,
        "data_version": "v6.0",
        "metric_keys": sorted(expected.values),
        "research_objective": "neutral_benchmark_contribution_last_200_dates.mean",
        "cumulative_derivation": "cumsum_over_sorted_era",
        "target_families": {"native_target": JUPITER60, "payout_target": JUPITER60},
        "post_fold_available": folds is not None,
        "post_training_full_available": False,
        "stages": {"emitted": sorted(frames), "omissions": omissions},
    }


def assert_frame_keys(name: str, actual: object, wanted: pd.DataFrame) -> None:
    """Exact row-key coverage and uniqueness of one stage frame, before any value is compared: a missing,
    duplicated or unexpected (metric, series type, date) or fold fails here, not only through a shape check."""
    assert isinstance(actual, pd.DataFrame), (name, type(actual))
    columns = list(FRAME_KEYS[name])
    assert set(columns) <= set(actual.columns), (name, list(actual.columns))
    found = [tuple(row) for row in actual[columns].itertuples(index=False)] if columns else [()] * len(actual)
    target = [tuple(row) for row in wanted[columns].itertuples(index=False)] if columns else [()] * len(wanted)
    assert len(set(target)) == len(target), (name, "oracle keys must be unique")
    duplicated = sorted((key for key, count in Counter(found).items() if count > 1), key=str)
    assert not duplicated, (name, "duplicate row keys", duplicated)
    missing, unexpected = set(target) - set(found), set(found) - set(target)
    assert not missing and not unexpected, (name, sorted(missing, key=str), sorted(unexpected, key=str))
    assert len(found) == len(target), (name, len(found), len(target))


def assert_frames_match(actual: object, wanted: Mapping[str, pd.DataFrame], tol: Mapping[str, float]) -> None:
    """Exact frame keys and row keys first; then dtypes, index, columns and values (summary column order is not
    judged)."""
    assert type(actual) is dict and set(actual) == set(wanted), sorted(actual)  # type: ignore[arg-type]
    for key, frame in wanted.items():
        assert_frame_keys(key, actual[key], frame)  # type: ignore[index]
    for key, frame in wanted.items():
        pd.testing.assert_frame_equal(actual[key], frame, check_like=key == "post_training_core_summary", **tol)


# --------------------------------------------------------------------------- #
# Adapter result (complete public payload)
# --------------------------------------------------------------------------- #


def assert_adapter_result(
    result,
    data: UnityData,
    expected: Expected,
    *,
    era_filter: Mapping[str, object] | None,
    folds: Mapping[str, int] | None = None,
    inventory: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Check the complete public `run_unity_scoring` payload without using another call as truth.

    `inventory`: source records frozen before the call (see `assert_fixture_provenance`)."""
    assert not expected.undefined, expected.undefined
    assert_summaries_match(result.summaries, expected.summaries(), data.spec.pred_name)
    frames = adapter_frames(data, expected, folds=folds)
    assert_frames_match(result.artifacts.stage_frames, frames, LOOSE)
    assert_typed_equal(result.artifacts.series_frames, {})
    manifest = adapter_manifest(expected, frames, folds=folds)
    assert_typed_equal(result.artifacts.manifest, manifest)
    assert type(result.policy) is ResolvedScoringPolicy, type(result.policy)
    assert_typed_equal(
        vars(result.policy),
        {
            "fnc_feature_set": "not_applicable",
            "fnc_target_policy": "not_applicable",
            "benchmark_min_overlap_ratio": 1.0,
            "scoring_contract": CONTRACT,
        },
    )
    executed = executed_stages(folds)
    assert_typed_equal(result.requested_stage, "all")
    assert_typed_equal(result.refreshed_stages, tuple(executed))
    provenance = result.score_provenance
    assert_fixture_provenance(data, provenance, expected, inventory=inventory)
    assert_typed_equal(provenance["execution"], {"requested_stage": "all", "refreshed_canonical_stages": executed})
    assert_typed_equal(provenance["stages"], manifest["stages"])
    keys = set(SCORE_PROVENANCE_KEYS) | {"execution", "stages"}
    if era_filter is not None:
        keys.add("era_filter")
        assert_typed_equal(provenance["era_filter"], dict(era_filter))
    assert set(provenance) == keys, sorted(set(provenance) ^ keys)


def assert_restricted_control(
    result,
    data: UnityData,
    expected: Expected,
    dates: tuple[str, ...],
    fingerprint: str,
    *,
    inventory: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Restricted adapter control over one or more complete dates (D7b): every metric covers exactly `dates`."""
    assert type(dates) is tuple and dates and len(set(dates)) == len(dates), dates
    assert all(set(values) == set(dates) for values in expected.values.values())
    era_filter = {"mode": "restrict", "eras": sorted(dates), "population_fingerprint": fingerprint}
    assert_adapter_result(result, data, expected, era_filter=era_filter, inventory=inventory)


# --------------------------------------------------------------------------- #
# Persisted scoring directory (fresh selected_stage="all")
# --------------------------------------------------------------------------- #


def persisted_manifest(expected: Expected, *, folds: Mapping[str, int] | None, requested_stage: str = "all") -> dict:
    """manifest.json without `refreshed_canonical_stages` (D4, classified by the caller). `requested_stage` is
    "post_training_core" for `run score-benchmark`, which emits the same frames."""
    frames = [key for key in STAGE_FILE_ORDER if folds is not None or not key.startswith("post_fold")]
    charts = {key: f"{key}.parquet" for key in frames if key == "run_metric_series"}
    stages = {key: f"{key}.parquet" for key in frames if key != "run_metric_series"}
    return {
        **adapter_manifest(expected, frames, folds=folds),
        "chart_files": charts,
        "stage_files": stages,
        "current_canonical_stages": executed_stages(folds),
        "requested_stage": requested_stage,
        "refreshed_stage_files": {**charts, **stages},
    }


def assert_scoring_dir(
    scoring: Path,
    data: UnityData,
    expected: Expected,
    *,
    folds: Mapping[str, int] | None = None,
    run: Mapping[str, object] = UNITY_RUN,
    tol: Mapping[str, float] = LOOSE,
    requested_stage: str = "all",
) -> list[str]:
    """Exact inventory, reloaded frames (exact row-key coverage and uniqueness first, then values) and
    manifest.json; returns the unjudged refreshed-stage list."""
    frames = adapter_frames(data, expected, run=run, folds=folds)
    names = {key: f"{key}.parquet" for key in frames}
    entries = sorted(scoring.iterdir())
    assert [entry.name for entry in entries] == sorted(["manifest.json", *names.values()]), entries
    assert all(entry.is_file() and not entry.is_symlink() for entry in entries), entries
    reloaded = {key: pd.read_parquet(scoring / names[key]) for key in frames}
    for key, frame in frames.items():
        assert_frame_keys(key, reloaded[key], frame)
    for key, frame in frames.items():
        pd.testing.assert_frame_equal(reloaded[key], frame, check_like=key == "post_training_core_summary", **tol)
    manifest = json.loads((scoring / "manifest.json").read_text(encoding="utf-8"))
    assert type(manifest) is dict and "refreshed_canonical_stages" in manifest, manifest
    refreshed = manifest.pop("refreshed_canonical_stages")
    assert_typed_equal(manifest, persisted_manifest(expected, folds=folds, requested_stage=requested_stage))
    assert type(refreshed) is list and all(type(stage) is str for stage in refreshed), refreshed
    return refreshed


# --------------------------------------------------------------------------- #
# Same-stat replacement truth
# --------------------------------------------------------------------------- #


def replacement_truth(data: UnityData, replacement, row_sources: dict[tuple[str, str], str]) -> UnityData:
    """Apply the recorded identity permutation to in-memory truth, then verify the written fixture."""
    updated = copy.deepcopy(data)
    written = read_frame(replacement).set_index(["date", "numerai_ticker"])
    assert set(written.index) == set(row_sources)
    for block in updated.blocks:
        if not any((block.date, str(ticker)) in row_sources for ticker in block.tickers):
            continue
        positions = {str(ticker): index for index, ticker in enumerate(block.tickers)}
        indices = [positions[row_sources[(block.date, str(ticker))]] for ticker in block.tickers]
        block.neutralizers = block.neutralizers[indices].copy()
        actual = written.loc[[(block.date, str(ticker)) for ticker in block.tickers], list(NEUTRALIZER_COLS)]
        np.testing.assert_array_equal(actual.to_numpy(), block.neutralizers)
    return updated
