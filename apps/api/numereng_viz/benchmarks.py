"""Select comparable chart leaders or read legacy pins without changing runs.

USAGE: read_benchmarks(adapter, experiment_id) reads experiments/benchmarks.json.
Set {"schema_version": 2, "mode": "automatic"} to select the best eligible NBMC200 runs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from numereng_viz.store_adapter import VizStoreAdapter


# --------------------------------------------------------------------------- #
# Comparison identity: the same scored population and scoring inputs
# --------------------------------------------------------------------------- #


def _comparison_fields(provenance: dict[str, Any]) -> dict[str, Any] | None:
    columns = provenance.get("columns", {})
    sources = provenance.get("sources", {})
    if not isinstance(columns, dict) or not isinstance(sources, dict):
        return None
    population = provenance.get("population_sha256")
    prediction = sources.get("predictions", {})
    files = sources.get("files", [])
    if (
        provenance.get("scoring_contract") != "classic-unity-v1"
        or not isinstance(population, str)
        or not re.fullmatch(r"[a-f0-9]{64}", population)
        or not isinstance(prediction, dict)
        or not prediction.get("path")
        or not isinstance(files, list)
    ):
        return None
    references = [item for item in files if isinstance(item, dict) and item.get("path") != prediction["path"]]
    hashes = [item.get("sha256") for item in references]
    if not hashes or any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value) for value in hashes):
        return None
    identity = {
        "population": population,
        "contract": provenance["scoring_contract"],
        "data_version": provenance.get("data_version"),
        "scorer_version": provenance.get("numerai_tools_version"),
        "columns": {
            key: columns.get(key) for key in ("identity", "benchmark", "neutralizers", "payout_target", "targets")
        },
        "reference_hashes": sorted(hashes),
    }
    if not all(identity[key] for key in ("data_version", "scorer_version")) or not all(identity["columns"].values()):
        return None
    return identity


def comparison_identity(provenance: dict[str, Any]) -> str | None:
    """Fail closed when saved provenance cannot establish a matched comparison."""
    identity = _comparison_fields(provenance)
    if not identity or provenance.get("evaluation_kind") != "out_of_sample":
        return None
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


type FoldEvidence = tuple[dict[str, Any], dict[str, dict[str, Any]]]


def _coverage(provenance: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if provenance.get("population_policy") != "complete_dated_universe_then_selected_target_maturity":
        return {}
    rows = provenance.get("joins", {}).get("dates", [])
    if not isinstance(rows, list):
        return {}
    dates = {row["date"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("date"), str)}
    if len(dates) != len(rows) or any(not row.get("benchmark_available") for row in dates.values()):
        return {}
    return dates


def _fold_evidence(adapter: VizStoreAdapter, experiment_id: str, group: str) -> FoldEvidence | None:
    root = adapter._resolve_experiment_dir(experiment_id)
    evidence = None
    for row in adapter._fold_comparisons(root):
        if row["comparison_group"] != group:
            continue
        path = adapter._resolve_within_root(root, str(Path(row["source_file"]).with_name("score_provenance.json")))
        if not path.is_file():
            return None
        provenance = json.loads(path.read_text())
        fields, dates = _comparison_fields(provenance), _coverage(provenance)
        if not fields or not dates or provenance.get("evaluation_kind") not in (None, "out_of_sample"):
            return None
        if evidence is not None and evidence != (fields, dates):
            return None
        evidence = (fields, dates)
    return evidence


def _fold_metrics(
    adapter: VizStoreAdapter, run_id: str, provenance: dict[str, Any], evidence: FoldEvidence
) -> dict[str, float] | None:
    fields, dates = evidence
    reference = _comparison_fields(provenance)
    coverage = _coverage(provenance)
    # The native scorer requires exact dated ticker alignment to the hashed labels and
    # neutralizers. Identical inputs and maturity coverage therefore select the same stocks.
    if not reference or {**reference, "population": fields["population"]} != fields:
        return None
    if any(coverage.get(date) != row for date, row in dates.items()):
        return None
    path = adapter._resolve_run_dir(run_id) / "artifacts/scoring/run_metric_series.parquet"
    columns = ("run_id", "scoring_contract", "payout_target_col", "series_type", "metric_key", "era", "value")
    data = adapter._read_table_frame(path, columns=columns)
    if data is None:
        return None
    metrics = {}
    for metric in ("ncorr", "neutral_benchmark_contribution"):
        series = data.loc[
            (data.run_id == run_id)
            & (data.scoring_contract == fields["contract"])
            & (data.payout_target_col == fields["columns"]["payout_target"])
            & (data.series_type == "per_era")
            & (data.metric_key == metric)
            & data.era.isin(dates),
            ["era", "value"],
        ]
        if len(series) != len(dates) or not series.era.is_unique or not all(map(math.isfinite, series.value)):
            return None
        metrics[f"{metric}_mean"] = float(series.value.mean())
    return metrics


# --------------------------------------------------------------------------- #
# Automatic historical leaders
# --------------------------------------------------------------------------- #


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _complete_fit(run_dir: Path, metrics: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Require complete native walk-forward coverage and reject capped-row scouts."""
    resolved, results = (_read_object(run_dir / name) for name in ("resolved.json", "results.json"))
    data, cv = results.get("data", {}), results.get("cv", {})
    model, training = resolved.get("model", {}), resolved.get("training", {})
    if not all(isinstance(value, dict) for value in (data, cv, model, training)):
        return None
    params, engine = model.get("params", {}), training.get("engine", {})
    if not isinstance(params, dict) or not isinstance(engine, dict):
        return None
    folds = cv.get("folds", [])
    count = cv.get("n_splits", 0)
    if (
        engine.get("profile") not in {"purged_walk_forward", "purged_walk_forward_52w"}
        or data.get("dataset_variant") != "non_downsampled"
        or cv.get("mode") != "official_walkforward"
        or type(count) is not int
        or count < 1
        or cv.get("folds_used") != count
        or not isinstance(folds, list)
        or len(folds) != count
        or params.get("max_rows_per_date", 0) != 0
    ):
        return None
    try:
        dates = data["oof_eras"]
        initial_train_eras = cv.get("initial_train_eras", cv["chunk_size"])
        if (
            type(initial_train_eras) is not int
            or initial_train_eras < 1
            or dates < 200
            or sum(fold["val_eras"] for fold in folds) != dates
            or sum(fold["val_rows"] for fold in folds) != data["oof_rows"]
            or folds[0]["val_interval"]["start_index"] != initial_train_eras
            or data["full_eras"] - initial_train_eras != dates
            or any(fold["train_rows"] <= 0 for fold in folds)
            or any(metrics[key]["n_dates"] != dates for key in ("ncorr", "neutral_benchmark_contribution"))
            or any(
                metrics[key + "_last_200_dates"]["n_dates"] != 200
                for key in ("ncorr", "neutral_benchmark_contribution")
            )
        ):
            return None
        keys = ("train_intervals", "val_interval", "purge_intervals", "train_rows", "val_rows")
        return [{key: fold[key] for key in keys} for fold in folds]
    except (KeyError, TypeError):
        return None


def _infer_run_cadence(run_dir: Path, manifest: dict[str, Any]) -> str | None:
    """Infer authoritative walk-forward cadence (`156w`, `52w`, or diagnostic `104w`)."""
    resolved = _read_object(run_dir / "resolved.json")
    profile = resolved.get("training", {}).get("engine", {}).get("profile")
    if profile in {"purged_walk_forward", "purged_walk_forward_52w", "purged_walk_forward_104w"}:
        return str(profile)
    partition = (
        resolved.get("training", {}).get("evaluation_partition")
        or manifest.get("training", {}).get("evaluation_partition")
        or manifest.get("execution", {}).get("metadata", {}).get("evaluation_partition")
    )
    if isinstance(partition, str):
        lower = partition.strip().lower()
        if re.search(r"(?:^|[_-])52w(?:$|[_-])", lower):
            return "purged_walk_forward_52w"
        if re.search(r"(?:^|[_-])104w(?:$|[_-])", lower):
            return "purged_walk_forward_104w"
        if re.search(r"(?:^|[_-])156w(?:$|[_-])", lower):
            return "purged_walk_forward"
    return None


def _infer_run_partition_bucket(run_dir: Path, manifest: dict[str, Any]) -> str:
    """Bucket a run's evaluation partition so dev/lockbox/legacy benchmarks never mix."""
    resolved = _read_object(run_dir / "resolved.json")
    partition = (
        resolved.get("training", {}).get("evaluation_partition")
        or manifest.get("training", {}).get("evaluation_partition")
        or manifest.get("execution", {}).get("metadata", {}).get("evaluation_partition")
    )
    if isinstance(partition, str):
        lower = partition.strip().lower()
        if lower == "dev" or lower.startswith("dev_"):
            return "dev"
        if lower == "lockbox" or lower.startswith("lockbox_"):
            return "lockbox"
    data = resolved.get("data")
    if isinstance(data, dict) and isinstance(data.get("max_era"), str) and data["max_era"].strip():
        return "dev"
    return "legacy"


def _automatic_benchmarks(adapter: VizStoreAdapter, experiment_id: str, comparison_group: str | None) -> dict[str, Any]:
    empty: dict[str, Any] = {"items": [], "pinned_at": None, "reason": None, "selection_mode": "automatic"}
    fold = _fold_evidence(adapter, experiment_id, comparison_group) if comparison_group is not None else None
    if comparison_group is not None and fold is None:
        return {**empty, "reason": "Matching held-out fold evidence is unavailable."}
    current = [run for run in adapter.list_experiment_runs(experiment_id) if _has_coordinates(run)]
    identities, fit_signatures, current_cadences, current_buckets = set(), [], set(), set()
    for run in current:
        root = adapter._resolve_run_dir(run["run_id"])
        manifest = _read_object(root / "run.json")
        provenance = adapter._score_provenance(root, manifest)
        identities.add(comparison_identity(provenance))
        signature = _complete_fit(root, _read_object(root / "metrics.json"))
        if signature:
            fit_signatures.append(signature)
        cadence = _infer_run_cadence(root, manifest)
        if cadence is not None:
            current_cadences.add(cadence)
        current_buckets.add(_infer_run_partition_bucket(root, manifest))
    if len(current_cadences) > 1:
        return {
            **empty,
            "reason": "Experiment mixes incompatible walk-forward cadences; no comparable leaders selected.",
        }
    if len(current_buckets) > 1:
        return {
            **empty,
            "reason": "Experiment mixes incompatible evaluation partitions; no comparable leaders selected.",
        }
    if not fold and (not identities or None in identities or len(identities) != 1):
        return {**empty, "reason": "Benchmarks require matching completed out-of-sample scores."}

    required_cadence = next(iter(current_cadences)) if len(current_cadences) == 1 else None
    required_bucket = next(iter(current_buckets)) if len(current_buckets) == 1 else "legacy"

    candidates = []
    for path in (adapter.store_root / "runs").glob("*/metrics.json"):
        metrics = _read_object(path)
        summaries = [
            metrics.get(key)
            for key in (
                "neutral_benchmark_contribution_last_200_dates",
                "neutral_benchmark_contribution",
                "ncorr_last_200_dates",
                "ncorr",
            )
        ]
        if not all(isinstance(summary, dict) for summary in summaries):
            continue
        values = [summary.get("mean") for summary in summaries if isinstance(summary, dict)]
        if not all(type(value) in (int, float) and math.isfinite(value) for value in values):
            continue
        root = path.parent
        manifest = _read_object(root / "run.json")
        signature = _complete_fit(root, metrics)
        if manifest.get("run_id") != root.name or manifest.get("status") != "FINISHED" or not signature:
            continue
        if fit_signatures and any(signature != other for other in fit_signatures):
            continue
        if _infer_run_partition_bucket(root, manifest) != required_bucket:
            continue
        candidate_cadence = _infer_run_cadence(root, manifest)
        if required_cadence is not None and candidate_cadence != required_cadence:
            continue
        provenance = adapter._score_provenance(root, manifest)
        identity = comparison_identity(provenance)
        if identity is None or (not fold and identity not in identities):
            continue
        if fold:
            fields, dates = fold
            reference = _comparison_fields(provenance)
            coverage = _coverage(provenance)
            if not reference or {**reference, "population": fields["population"]} != fields:
                continue
            if any(coverage.get(date) != row for date, row in dates.items()):
                continue
        candidates.append((root, manifest, metrics, provenance, values, signature, candidate_cadence))

    # Fold-only experiments can have no native runs. Use the largest complete
    # matching OOF population FIRST; never rank histories with different observations.
    if fold and candidates:
        largest = max(item[2]["ncorr"]["n_dates"] for item in candidates)
        candidates = [item for item in candidates if item[2]["ncorr"]["n_dates"] == largest]
        if len({comparison_identity(item[3]) for item in candidates}) != 1:
            return {
                **empty,
                "reason": "Multiple reference populations match this fold; no comparable leaders selected.",
            }
    # Never mix incompatible fold cadences or arbitrary filesystem signatures when no native fit pinned one.
    if not fit_signatures and candidates:
        distinct_cadences = {item[6] for item in candidates}
        if len(distinct_cadences) != 1:
            return {
                **empty,
                "reason": "Multiple walk-forward cadences match this population; specify cadence/partition to compare.",
            }
        distinct_sigs = {json.dumps(item[5], sort_keys=True) for item in candidates}
        if len(distinct_sigs) != 1:
            return {
                **empty,
                "reason": "Multiple fold schedules match this population; no comparable leaders selected.",
            }
    candidates.sort(key=lambda item: (-item[4][0], -item[4][1], item[0].name))
    items = []
    for root, manifest, metrics, provenance, _, _, _ in candidates:
        run = adapter._format_run(
            {**manifest, "run_id": root.name, "manifest_json": json.dumps(manifest)},
            champion_run_id=None,
            metrics=metrics,
        )
        if fold:
            matched = _fold_metrics(adapter, root.name, provenance, fold)
            if matched is None:
                continue
            run["metrics"] = matched
        config_name = Path(str(manifest.get("config", {}).get("path") or root.name).replace("\\", "/")).stem
        parts = re.sub(r"^r\d+_", "", config_name).split("_")
        params = _read_object(root / "resolved.json").get("model", {}).get("params", {})
        parts = [
            f"LR {params['lr']}"
            if re.fullmatch(r"lr[\d.]+", part) and "lr" in params
            else re.sub(r"^epochs(\d+)$", r"\1 epochs", part)
            for part in parts
        ]
        label = manifest.get("run_name") or " · ".join([parts[0].capitalize(), *parts[1:]])
        candidate_experiment = run.get("experiment_id")
        experiment = (adapter.get_experiment(candidate_experiment) if candidate_experiment else None) or {}
        items.append(
            {
                "run": run,
                "label": label,
                "color": ("#e4b374", "#8bb9ff", "#c6abf0")[len(items)],
                "experiment_name": experiment.get("name"),
            }
        )
        if len(items) == 3:
            break
    return {
        **empty,
        "items": items,
        "eligible_runs": len(candidates),
        "reason": None if items else "No complete full-population runs have matching scores and training folds.",
    }


def _has_coordinates(run: dict[str, Any]) -> bool:
    metrics = run.get("metrics", {})
    return all(
        isinstance(metrics.get(key), (float, int)) and math.isfinite(metrics[key])
        for key in ("ncorr_mean", "neutral_benchmark_contribution_mean")
    )


# --------------------------------------------------------------------------- #
# Read-only policy and legacy pinned references
# --------------------------------------------------------------------------- #


def read_benchmarks(
    adapter: VizStoreAdapter, experiment_id: str, comparison_group: str | None = None
) -> dict[str, Any]:
    path = adapter.store_root / "experiments" / "benchmarks.json"
    empty: dict[str, Any] = {"items": [], "pinned_at": None, "reason": None}
    if not path.is_file():
        return {**empty, "reason": "No historical references are pinned in this store."}
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Invalid benchmark configuration")
    if config.get("mode") == "automatic":
        return _automatic_benchmarks(adapter, experiment_id, comparison_group)
    entries = config.get("references", [])
    expected = config.get("comparison_identity")
    if not isinstance(entries, list) or not 1 <= len(entries) <= 3 or not isinstance(expected, str):
        raise ValueError("Pin one to three references with a comparison identity")
    empty["pinned_at"] = config.get("pinned_at")

    def identity(run_id: str) -> str | None:
        run_dir = adapter._resolve_run_dir(run_id)
        manifest = adapter.get_run_manifest(run_id) or {}
        return comparison_identity(adapter._score_provenance(run_dir, manifest))

    fold = _fold_evidence(adapter, experiment_id, comparison_group) if comparison_group is not None else None
    if comparison_group is not None and fold is None:
        return {**empty, "reason": "Matching held-out fold evidence is unavailable."}
    current = [] if fold else [run for run in adapter.list_experiment_runs(experiment_id) if _has_coordinates(run)]
    if not fold and not current:
        return {**empty, "reason": "References need completed Unity scores to compare against."}
    if any(identity(run["run_id"]) != expected for run in current):
        return {**empty, "reason": "Pinned references use a different evaluation population or scoring setup."}
    current_run_ids = {run["run_id"] for run in current}
    all_experiment_runs = [run for run in adapter.list_experiment_runs(experiment_id) if _has_coordinates(run)]
    inferred_cadences = {
        cadence
        for run in all_experiment_runs
        if (
            cadence := _infer_run_cadence(
                adapter._resolve_run_dir(run["run_id"]),
                adapter.get_run_manifest(run["run_id"]) or {},
            )
        )
        is not None
    }
    if len(inferred_cadences) > 1:
        return {**empty, "reason": "Experiment mixes incompatible walk-forward cadences; pinned comparison refused."}
    required_pinned_profile = next(iter(inferred_cadences)) if len(inferred_cadences) == 1 else None
    pinned_profiles_seen: set[str] = set()

    items = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid benchmark reference")
        run_id, label, color = (entry.get(key) for key in ("run_id", "label", "color"))
        if (
            not isinstance(run_id, str)
            or not re.fullmatch(r"[\w.-]+", run_id)
            or run_id in seen
            or not isinstance(label, str)
            or not label.strip()
            or not isinstance(color, str)
            or not re.fullmatch(r"#[a-fA-F0-9]{6}", color)
        ):
            raise ValueError("Invalid or duplicate benchmark reference")
        seen.add(run_id)
        manifest = adapter.get_run_manifest(run_id)
        if run_id in current_run_ids or (manifest and manifest.get("experiment_id") == experiment_id):
            continue
        provenance = adapter._score_provenance(adapter._resolve_run_dir(run_id), manifest or {})
        if not manifest or manifest.get("status") != "FINISHED" or comparison_identity(provenance) != expected:
            return {**empty, "reason": "A pinned reference is unavailable or its scoring setup changed."}
        run = adapter._format_run(
            {**manifest, "manifest_json": json.dumps(manifest)},
            champion_run_id=None,
            metrics=adapter.get_run_metrics(run_id) or {},
        )
        if (
            run["evaluation_profile"] not in {"purged_walk_forward", "purged_walk_forward_52w"}
            or (required_pinned_profile is not None and run["evaluation_profile"] != required_pinned_profile)
            or not _has_coordinates(run)
        ):
            return {**empty, "reason": "A pinned reference is missing complete out-of-fold scores."}
        pinned_profiles_seen.add(str(run["evaluation_profile"]))
        if len(pinned_profiles_seen) > 1:
            return {**empty, "reason": "Pinned references mix incompatible walk-forward cadences."}
        if fold:
            metrics = _fold_metrics(adapter, run_id, provenance, fold)
            if metrics is None:
                return {**empty, "reason": "Pinned scores do not cover this fold with matching inputs and dates."}
            run["metrics"] = metrics
        experiment = adapter.get_experiment(run["experiment_id"]) or {}
        items.append({"run": run, "label": label, "color": color, "experiment_name": experiment.get("name")})
    if not items:
        return {**empty, "reason": "All pinned references belong to this experiment."}
    return {**empty, "items": items}
