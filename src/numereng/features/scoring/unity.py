"""Official Classic Unity scoring over complete dates, without model fitting.

USAGE: score_unity_predictions(predictions_path=path, pred_cols=["prediction"], data_root=root)
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import neutral_contribution, neutral_correlation

from numereng.config.datasets import UNITY_PRIMARY_METRIC, is_unity, scoring_contract
from numereng.features.holdout import EraFilter
from numereng.features.scoring.dated import KEYS, DatedReader, dated_index, iter_dates
from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Inputs and provenance
# --------------------------------------------------------------------------- #

UNITY_TARGET = "target_jupiter_60"
UNITY_BENCHMARK = "lgbm_jupiter_60"


def fingerprint(path: Path) -> dict[str, object]:
    """Identify the exact bytes scored, including official neutralizer inputs."""
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise TrainingDataError(f"unity_source_changed:{path}")
    return {"path": str(path.resolve()), "sha256": digest, "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def _sources(root: Path, suffix: str) -> tuple[Path, ...]:
    paths = tuple(root / f"{split}{suffix}.parquet" for split in ("train", "validation"))
    return tuple(path for path in paths if path.is_file())


def unity_benchmark_paths(root: Path, path: Path | None, column: str) -> tuple[Path, ...]:
    """Use both official splits when a config names either supplied benchmark."""
    official = _sources(root, "_benchmark_models")
    if path is None or (column == UNITY_BENCHMARK and path.resolve() in {p.resolve() for p in official}):
        return official
    return (path,)


def _align(frame: pd.DataFrame | None, keys: pd.Index, *, name: str, exact: bool = False) -> pd.DataFrame:
    if frame is None:
        raise TrainingDataError(f"unity_{name}_date_missing")
    indexed = dated_index(frame)
    if not keys.isin(indexed.index).all() or (exact and len(keys) != len(indexed)):
        raise TrainingDataError(f"unity_{name}_dated_universe_mismatch")
    return indexed.loc[keys]


# --------------------------------------------------------------------------- #
# Official per-date scoring
# --------------------------------------------------------------------------- #


def score_unity_predictions(
    *,
    predictions_path: Path,
    pred_cols: Sequence[str],
    data_root: Path,
    data_version: str = "v6.0",
    scoring_targets: Sequence[str] = (UNITY_TARGET,),
    target_paths: Sequence[Path] | None = None,
    benchmark_path: Path | None = None,
    benchmark_col: str = UNITY_BENCHMARK,
    meta_model_path: Path | None = None,
    meta_model_col: str = "numerai_meta_model",
    era_filter: EraFilter | None = None,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, object], dict[str, pd.DataFrame]]:
    """Score full dated universes with official functions; never substitute BMC for NMMC."""

    if not is_unity(data_version):
        raise TrainingDataError("unity_data_version_required")
    if len(pred_cols) != 1:
        raise TrainingDataError("unity_scoring_requires_one_prediction_column")
    root = data_root / data_version
    targets = tuple(dict.fromkeys([UNITY_TARGET, *(UNITY_TARGET if x == "target" else x for x in scoring_targets)]))
    sources = tuple(target_paths) if target_paths else _sources(root, "")
    neutralizer_paths = _sources(root, "_neutralizer")
    splits = {path.stem for path in sources}
    if splits and splits.issubset({"train", "validation"}):
        neutralizer_paths = tuple(
            path for path in neutralizer_paths if path.stem.removesuffix("_neutralizer") in splits
        )
    if not sources or not neutralizer_paths:
        raise TrainingDataError("unity_local_targets_and_neutralizers_required")
    neutralizer_cols = [name for name in pq.read_schema(neutralizer_paths[0]).names if name.startswith("neutralizer_")]
    if len(neutralizer_cols) != 300:
        raise TrainingDataError(f"unity_neutralizer_columns_expected_300:{len(neutralizer_cols)}")
    for path in neutralizer_paths:
        if [n for n in pq.read_schema(path).names if n.startswith("neutralizer_")] != neutralizer_cols:
            raise TrainingDataError("unity_neutralizer_schema_mismatch")
    benchmark_paths = unity_benchmark_paths(root, benchmark_path, benchmark_col)
    if (
        splits
        and splits.issubset({"train", "validation"})
        and all(path in _sources(root, "_benchmark_models") for path in benchmark_paths)
    ):
        benchmark_paths = tuple(
            path for path in benchmark_paths if path.stem.removesuffix("_benchmark_models") in splits
        )
    paths = list(
        dict.fromkeys(
            [
                predictions_path,
                *sources,
                *neutralizer_paths,
                *benchmark_paths,
                *((meta_model_path,) if meta_model_path is not None else ()),
            ]
        )
    )
    fingerprints = {str(path.resolve()): fingerprint(path) for path in paths}
    target_reader = DatedReader(sources, targets)
    neutralizer_reader = DatedReader(neutralizer_paths, neutralizer_cols)
    benchmark_reader = DatedReader(benchmark_paths, (benchmark_col,)) if benchmark_paths else None
    meta_reader = DatedReader((meta_model_path,), (meta_model_col,)) if meta_model_path else None
    records: dict[str, dict[str, dict[str, float]]] = {}
    coverage: list[dict[str, object]] = []
    population = hashlib.sha256()
    prediction_rows = scored_rows = excluded_rows = 0
    for date, predictions in iter_dates((predictions_path,), pred_cols):
        prediction_rows += len(predictions)
        if era_filter is not None:
            filtered = era_filter.apply(predictions, era_col="date")
            if filtered.empty:
                continue
            if len(filtered) != len(predictions):
                raise TrainingDataError("unity_scoring_requires_complete_dates")
        indexed = dated_index(predictions).sort_index()
        labels = _align(target_reader.get(date), indexed.index, name="target", exact=True)
        neutralizers = _align(neutralizer_reader.get(date), indexed.index, name="neutralizer", exact=True)
        if not np.isfinite(indexed[list(pred_cols)].to_numpy(dtype=float)).all():
            raise TrainingDataError(f"unity_predictions_nonfinite:{date}")
        if not np.isfinite(neutralizers[neutralizer_cols].to_numpy(dtype=float)).all():
            raise TrainingDataError(f"unity_neutralizers_nonfinite:{date}")
        benchmark_frame = benchmark_reader.get(date) if benchmark_reader else None
        benchmark = (
            _align(benchmark_frame, indexed.index, name="benchmark", exact=True)
            if benchmark_frame is not None
            else None
        )
        meta_frame = meta_reader.get(date) if meta_reader else None
        meta = _align(meta_frame, indexed.index, name="meta_model", exact=True) if meta_frame is not None else None
        if benchmark is not None and not np.isfinite(benchmark[benchmark_col].to_numpy(dtype=float)).all():
            raise TrainingDataError(f"unity_benchmark_nonfinite:{date}")
        if meta is not None and not np.isfinite(meta[meta_model_col].to_numpy(dtype=float)).all():
            raise TrainingDataError(f"unity_meta_model_nonfinite:{date}")
        target_counts: dict[str, int] = {}
        counts: dict[str, object] = {"date": date, "prediction_rows": len(indexed), "targets": target_counts}
        for target in targets:
            eligible = np.isfinite(labels[target].to_numpy(dtype=float))
            count = int(eligible.sum())
            target_counts[target] = count
            if target == UNITY_TARGET:
                scored_rows += count
                excluded_rows += len(indexed) - count
                for key in indexed.index[eligible]:
                    population.update(("\0".join(key) + "\n").encode())
            if count == 0:
                continue
            if count < 2:
                raise TrainingDataError(f"unity_insufficient_mature_rows:{date}:{target}")
            p = indexed.loc[eligible, list(pred_cols)]
            n = neutralizers.loc[eligible, neutralizer_cols]
            y = labels.loc[eligible, target]
            suffix = "" if target == UNITY_TARGET else "_" + target.removeprefix("target_").replace("_", "")
            scores = {"ncorr" + suffix: neutral_correlation(p, n, y, max_filtered_index_ratio=0.0)}
            if benchmark is not None:
                scores["neutral_benchmark_contribution" + suffix] = neutral_contribution(
                    p, benchmark.loc[eligible, benchmark_col], n, y
                )
            if meta is not None:
                scores["nmmc" + suffix] = neutral_contribution(p, meta.loc[eligible, meta_model_col], n, y)
            for key, values in scores.items():
                if not np.isfinite(values.to_numpy(dtype=float)).all():
                    raise TrainingDataError(f"unity_metric_nonfinite:{date}:{key}")
                records.setdefault(key, {})[date] = {str(k): float(v) for k, v in values.items()}
        counts["benchmark_available"] = benchmark is not None
        counts["meta_model_available"] = meta is not None
        coverage.append(counts)
        if progress:
            progress(
                {
                    "date": date,
                    "dates_processed": len(coverage),
                    "scored_rows": scored_rows,
                    "excluded_immature_rows": excluded_rows,
                }
            )
    if not scored_rows:
        raise TrainingDataError("unity_no_mature_scoring_rows")
    if era_filter is not None and era_filter.mode == "restrict":
        missing_dates = era_filter.eras - {str(item["date"]) for item in coverage}
        if missing_dates:
            raise TrainingDataError(f"unity_requested_dates_missing:{','.join(sorted(missing_dates))}")
    frames = {
        key: pd.DataFrame.from_dict(values, orient="index").rename_axis("era").sort_index()
        for key, values in records.items()
    }
    summaries = summarize_unity_scores(frames)
    for path in paths:
        info = fingerprints[str(path.resolve())]
        if (path.stat().st_size, path.stat().st_mtime_ns) != (info["bytes"], info["mtime_ns"]):
            raise TrainingDataError(f"unity_source_changed:{path}")
    provenance: dict[str, object] = {
        "scoring_contract": scoring_contract(data_version),
        "data_version": data_version,
        "numerai_tools_version": version("numerai-tools"),
        "columns": {
            "identity": KEYS,
            "era": "date",
            "id": "numerai_ticker",
            "targets": list(targets),
            "payout_target": UNITY_TARGET,
            "prediction": list(pred_cols),
            "benchmark": benchmark_col,
            "neutralizers": neutralizer_cols,
        },
        "sources": {"predictions": fingerprints[str(predictions_path.resolve())], "files": list(fingerprints.values())},
        "joins": {
            "predictions_rows": prediction_rows,
            "scored_rows": scored_rows,
            "excluded_immature_rows": excluded_rows,
            "dates": coverage,
        },
        "population_sha256": population.hexdigest(),
        "population_policy": "complete_dated_universe_then_selected_target_maturity",
        "metric_semantics": {
            "ncorr": "official neutral_correlation against Jupiter60",
            "neutral_benchmark_contribution": "official neutral_contribution against benchmark; proxy, not NMMC",
            "nmmc": "official neutral_contribution against explicitly supplied meta-model"
            if "nmmc" in frames
            else "unavailable: no matched meta-model observations",
        },
        "research_objective": UNITY_PRIMARY_METRIC,
        "summary_windows": {
            "full": "all eligible scored dates in this evaluation partition",
            "last_200_dates": "latest 200 eligible dates; unavailable with fewer than 200",
        },
    }
    series = {key: frame.rename(columns={pred_cols[0]: "value"}).reset_index() for key, frame in frames.items()}
    return summaries, provenance, series


# --------------------------------------------------------------------------- #
# Summaries shared by new scoring and persisted-series upgrades
# --------------------------------------------------------------------------- #


def summarize_unity_scores(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Summarize per-date scores; incomplete 200-date windows have no score."""
    from numereng.features.scoring.metrics import summarize_scores

    summaries = {}
    for key, frame in frames.items():
        if frame.index.has_duplicates:
            raise TrainingDataError("unity_summary_duplicate_dates")
        ordered = frame.sort_index()
        for suffix, window in (("", ordered), ("_last_200_dates", ordered.tail(200))):
            summary = summarize_scores(window).astype(object)
            counts = window.count()
            if suffix:
                summary.loc[counts < 200, :] = None
            summary["n_dates"] = counts
            # Undefined Sharpe (including zero self-contribution) stays unavailable.
            summaries[key + suffix] = summary.where(pd.notna(summary), None)
    return summaries
