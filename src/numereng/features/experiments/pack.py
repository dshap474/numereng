"""Render `EXPERIMENT.pack.md`: the experiment narrative plus one scored row per run or ensemble.

USAGE: numereng experiment pack --id <id> [--prepend <file.md> ...]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from numereng.features.experiments.contracts import ExperimentPackResult
from numereng.features.experiments.service import (
    ExperimentError,
    ExperimentValidationError,
    _as_str,
    _coerce_float,
    _ensure_safe_id,
    _load_manifest,
    _normalize_run_ids,
    _resolved_experiment_dir,
    _run_evaluation_kind,
    _utc_now_iso,
)
from numereng.features.store import resolve_store_root

PACK_FILENAME = "EXPERIMENT.pack.md"
# Same columns as RUNOPS_ALL_SCORING_METRICS in apps/web/src/lib/metrics/canonical.ts.
METRIC_COLUMNS: tuple[str, ...] = (
    "neutral_benchmark_contribution_last_200_dates_mean",
    "neutral_benchmark_contribution_mean",
    "neutral_benchmark_contribution_sharpe",
    "neutral_benchmark_contribution_max_drawdown",
    "ncorr_mean",
    "ncorr_sharpe",
    "neutral_benchmark_contribution_n_dates",
    "bmc_last_200_eras_mean",
    "bmc_mean",
    "bmc_std",
    "bmc_sharpe",
    "corr_mean",
    "corr_std",
    "corr_sharpe",
    "fnc_mean",
    "fnc_std",
    "fnc_sharpe",
    "mmc_mean",
    "mmc_std",
    "mmc_sharpe",
    "mmc_coverage_ratio_rows",
    "cwmm_mean",
    "cwmm_std",
    "cwmm_sharpe",
    "max_drawdown",
)

METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "bmc_last_200_eras_mean": (
        "bmc_last_200_eras_mean",
        "bmc_ender20_last_200_eras.mean",
        "bmc_last_200_eras.mean",
    ),
    "bmc_mean": ("bmc_mean", "bmc_ender20.mean", "bmc.mean"),
    "bmc_std": ("bmc_std", "bmc_ender20.std", "bmc.std"),
    "bmc_sharpe": ("bmc_sharpe", "bmc_ender20.sharpe", "bmc.sharpe"),
    "corr_mean": ("corr_native_mean", "corr_mean", "corr.mean", "corr20v2_mean"),
    "corr_std": ("corr_native_std", "corr_std", "corr.std", "corr20v2_std"),
    "corr_sharpe": (
        "corr_native_sharpe",
        "corr_sharpe",
        "corr.sharpe",
        "corr20v2_sharpe",
        "sharpe",
    ),
    "fnc_mean": ("fnc_native_mean", "fnc_mean", "fnc.mean"),
    "fnc_std": ("fnc_native_std", "fnc_std", "fnc.std"),
    "fnc_sharpe": ("fnc_native_sharpe", "fnc_sharpe", "fnc.sharpe"),
    "mmc_mean": ("mmc_mean", "mmc_ender20.mean", "mmc.mean"),
    "mmc_std": ("mmc_std", "mmc_ender20.std", "mmc.std"),
    "mmc_sharpe": ("mmc_sharpe", "mmc_ender20.sharpe", "mmc.sharpe"),
    "cwmm_mean": ("cwmm_mean", "cwmm.mean"),
    "cwmm_std": ("cwmm_std", "cwmm.std"),
    "cwmm_sharpe": ("cwmm_sharpe", "cwmm.sharpe"),
    "max_drawdown": ("corr_native_max_drawdown", "max_drawdown", "corr.max_drawdown"),
}

REQUIRED_RUN_FILES: tuple[str, ...] = (
    "run.json",
    "results.json",
    "resolved.json",
)


@dataclass(frozen=True)
class RunRow:
    run_id: str
    config: str
    model: str
    target: str
    feature_set: str
    status: str
    metrics: dict[str, float | None]


def pack_experiment(
    *,
    store_root: str | Path = ".numereng",
    experiment_id: str,
    prepend_paths: tuple[Path, ...] = (),
) -> ExperimentPackResult:
    """Write the pack, optionally after prompt or context files placed ahead of it."""

    safe_experiment_id = _ensure_safe_id(experiment_id)
    root = resolve_store_root(store_root)
    experiment_dir = _resolved_experiment_dir(root, safe_experiment_id)
    manifest = _load_manifest(experiment_dir / "experiment.json")
    doc_path = experiment_dir / "EXPERIMENT.md"
    notes_body = _read_text(doc_path, "experiment_doc_missing")
    prepended = [_read_text(path, "experiment_pack_prepend_missing") for path in prepend_paths]

    run_ids = _normalize_run_ids(manifest.get("runs"))
    if run_ids:
        rows = [load_run_row(store_root=root, run_id=run_id, metric_columns=METRIC_COLUMNS) for run_id in run_ids]
    else:
        rows = load_ensemble_rows(store_root=root, experiment_dir=experiment_dir, metric_columns=METRIC_COLUMNS)
    rows.sort(key=run_sort_key)

    packed_at = _utc_now_iso()
    body = "\n".join(
        [
            "# Experiment Pack",
            "",
            "## Pack Metadata",
            f"- experiment_id: {markdown_code(safe_experiment_id)}",
            f"- name: {markdown_code(_as_str(manifest.get('name')) or safe_experiment_id)}",
            f"- status: {markdown_code(_as_str(manifest.get('status')) or 'draft')}",
            f"- champion_run_id: {markdown_code(_as_str(manifest.get('champion_run_id')) or 'none')}",
            f"- packed_at: `{packed_at}`",
            f"- source_markdown_path: `{doc_path.name}`",
            f"- output_path: `{PACK_FILENAME}`",
            f"- table_row_type: `{'run' if run_ids else 'ensemble'}`",
            f"- run_table_rows: `{len(rows)}`",
            "",
            "## Experiment Notes",
            "",
            notes_body,
            "",
            "## Run Ops Metrics Table",
            "",
            *(render_run_table(rows, METRIC_COLUMNS) if rows else ["_No runs or ensembles._"]),
            "",
        ]
    )
    output_path = experiment_dir / PACK_FILENAME
    output_path.write_text("\n\n".join((*prepended, body)), encoding="utf-8")
    return ExperimentPackResult(
        experiment_id=safe_experiment_id,
        output_path=output_path,
        experiment_path=experiment_dir,
        source_markdown_path=doc_path,
        run_count=len(run_ids),
        packed_at=packed_at,
    )


def _read_text(path: Path, error_code: str) -> str:
    if not path.is_file():
        raise ExperimentValidationError(f"{error_code}:{path}")
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise ExperimentError(f"experiment_pack_read_failed:{path}") from exc
    if not text:
        raise ExperimentValidationError(f"experiment_pack_source_empty:{path}")
    return text


def load_mapping(path: Path, error_code: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExperimentValidationError(f"{error_code}:{path}") from exc
    if not isinstance(payload, dict):
        raise ExperimentValidationError(f"{error_code}:{path}")
    return payload


def load_run_row(*, store_root: Path, run_id: str, metric_columns: tuple[str, ...]) -> RunRow:
    run_dir = store_root / "runs" / run_id
    if not run_dir.is_dir():
        raise ExperimentValidationError(f"run_dir_missing:{run_id}:{run_dir}")

    for file_name in REQUIRED_RUN_FILES:
        if not (run_dir / file_name).is_file():
            raise ExperimentValidationError(f"run_required_file_missing:{run_id}:{file_name}")

    run_manifest = load_mapping(run_dir / "run.json", "run_manifest_invalid")
    status = str(run_manifest.get("status") or "")
    if status != "FINISHED":
        raise ExperimentValidationError(f"run_not_finished:{run_id}:{status or 'unknown'}")

    # Custom harnesses write metrics.json without score_provenance.json, so each score file is optional.
    metrics_path = run_dir / "metrics.json"
    metrics_payload = load_mapping(metrics_path, "run_metrics_invalid") if metrics_path.is_file() else {}
    normalized: dict[str, float | None] = dict.fromkeys(metric_columns)
    if metrics_payload and metrics_payload.get("status") != "failed":
        provenance_path = run_dir / "score_provenance.json"
        normalized = normalize_metrics(
            metrics_payload,
            score_provenance=(
                load_mapping(provenance_path, "score_provenance_invalid") if provenance_path.is_file() else {}
            ),
            scoring_metrics=load_scoring_summary_metrics(run_dir / "artifacts" / "scoring", run_id=run_id),
            metric_columns=metric_columns,
        )
    return RunRow(
        run_id=run_id,
        config=resolve_config_name(run_manifest),
        model=resolve_model_name(run_manifest),
        target=resolve_target(run_manifest)
        + (" (in-sample)" if _run_evaluation_kind(store_root, run_id) == "in_sample" else ""),
        feature_set=resolve_feature_set(run_manifest),
        status=status,
        metrics=normalized,
    )


def load_ensemble_rows(*, store_root: Path, experiment_dir: Path, metric_columns: tuple[str, ...]) -> list[RunRow]:
    ensemble_dirs = sorted(path for path in (experiment_dir / "ensembles").glob("*") if path.is_dir())
    if not ensemble_dirs:
        return []
    score_map = compute_ensemble_score_map(store_root=store_root, ensemble_dirs=ensemble_dirs)
    return [
        load_ensemble_row(
            store_root=store_root,
            ensemble_dir=ensemble_dir,
            metric_columns=metric_columns,
            score_map=score_map,
        )
        for ensemble_dir in ensemble_dirs
    ]


def load_ensemble_row(
    *,
    store_root: Path,
    ensemble_dir: Path,
    metric_columns: tuple[str, ...],
    score_map: dict[str, dict[str, float]],
) -> RunRow:
    ensemble_id = ensemble_dir.name
    for file_name in ("lineage.json", "metrics.json", "weights.parquet", "era_metrics.parquet", "predictions.parquet"):
        if not (ensemble_dir / file_name).is_file():
            raise ExperimentValidationError(f"ensemble_required_file_missing:{ensemble_id}:{file_name}")
    lineage = load_mapping(ensemble_dir / "lineage.json", "ensemble_lineage_invalid")
    metrics_payload = load_mapping(ensemble_dir / "metrics.json", "ensemble_metrics_invalid")
    target = str(lineage.get("target") or "-")
    run_ids = _normalize_run_ids(lineage.get("run_ids"))
    computed = score_map.get(ensemble_id)
    if computed is None:
        raise ExperimentValidationError(f"ensemble_score_missing:{ensemble_id}")
    flattened = flatten_metrics(metrics_payload)
    metrics = metrics_payload.get("metrics")
    if isinstance(metrics, dict):
        flattened.update(metrics)
    elif isinstance(metrics, list):
        for metric in metrics:
            if isinstance(metric, dict) and isinstance(metric.get("name"), str):
                flattened[metric["name"]] = metric.get("value")
    flattened.update(computed)
    normalized = {
        metric_name: extract_metric(flattened, METRIC_ALIASES.get(metric_name, (metric_name,)))
        for metric_name in metric_columns
    }
    return RunRow(
        run_id=ensemble_id,
        config=ensemble_id,
        model="rank_avg_ensemble",
        target=target,
        feature_set=resolve_ensemble_feature_set(store_root=store_root, run_ids=run_ids),
        status=str(metrics_payload.get("status") or "completed"),
        metrics=normalized,
    )


def compute_ensemble_score_map(*, store_root: Path, ensemble_dirs: list[Path]) -> dict[str, dict[str, float]]:
    try:
        import numpy as np  # type: ignore[import-untyped]
        import pandas as pd  # type: ignore[import-untyped]

        from numereng.features.ensemble.selection import (
            _attach_active_benchmark,
            _era_ranges,
            _score_weight_matrix,
        )
    except Exception as exc:  # pragma: no cover - dependency/runtime guard.
        raise ExperimentValidationError("ensemble_scoring_import_failed") from exc

    by_target: dict[str, list[dict[str, Any]]] = {}
    for ensemble_dir in ensemble_dirs:
        ensemble_id = ensemble_dir.name
        lineage = load_mapping(ensemble_dir / "lineage.json", "ensemble_lineage_invalid")
        target = str(lineage.get("target") or "-")
        run_ids = _normalize_run_ids(lineage.get("run_ids"))
        if not run_ids:
            raise ExperimentValidationError(f"ensemble_lineage_has_no_runs:{ensemble_id}")
        predictions = pd.read_parquet(
            ensemble_dir / "predictions.parquet",
            columns=["era", "id", "prediction"],
        ).rename(columns={"prediction": ensemble_id})
        by_target.setdefault(target, []).append(
            {"ensemble_id": ensemble_id, "predictions": predictions, "run_ids": run_ids}
        )

    score_map: dict[str, dict[str, float]] = {}
    for target, items in by_target.items():
        target_frame = load_target_frame(
            store_root=store_root,
            target=target,
            run_ids=items[0]["run_ids"],
            pandas_module=pd,
        )
        merged = _attach_active_benchmark(store_root=store_root, prediction_frame=target_frame)
        ensemble_ids: list[str] = []
        for item in items:
            ensemble_id = str(item["ensemble_id"])
            merged = merged.merge(item["predictions"], on=["era", "id"], how="inner")
            ensemble_ids.append(ensemble_id)
        if merged.empty:
            raise ExperimentValidationError(f"ensemble_target_join_empty:{target}")
        merged = merged.sort_values(["era", "id"]).reset_index(drop=True)
        summary = _score_weight_matrix(
            prediction_matrix=merged[ensemble_ids].to_numpy(dtype=np.float64, copy=False),
            target_vector=merged[target].to_numpy(dtype=np.float64, copy=False),
            benchmark_vector=merged["active_benchmark"].to_numpy(dtype=np.float64, copy=False),
            era_ranges=_era_ranges(merged["era"].astype(str).tolist()),
            weight_matrix=np.eye(len(ensemble_ids), dtype=np.float64),
        )
        for index, ensemble_id in enumerate(ensemble_ids):
            if _coerce_float(summary["bmc_mean"][index]) is None:
                raise ExperimentValidationError(f"ensemble_scoring_empty:{ensemble_id}")
            score_map[ensemble_id] = {
                "bmc_last_200_eras_mean": float(summary["bmc_last_200_eras_mean"][index]),
                "bmc_mean": float(summary["bmc_mean"][index]),
                "bmc_std": float(summary["bmc_std"][index]),
                "bmc_sharpe": float(summary["bmc_sharpe"][index]),
                "corr_mean": float(summary["corr_mean"][index]),
                "corr_std": float(summary["corr_std"][index]),
                "corr_sharpe": float(summary["corr_sharpe"][index]),
            }
    return score_map


def load_target_frame(*, store_root: Path, target: str, run_ids: list[str], pandas_module: Any) -> Any:
    for run_id in run_ids:
        run_dir = store_root / "runs" / run_id
        manifest = load_mapping(run_dir / "run.json", "run_manifest_invalid")
        artifact_path = manifest.get("artifacts", {}).get("predictions")
        if not isinstance(artifact_path, str) or not artifact_path:
            continue
        predictions_path = run_dir / artifact_path.replace("\\", "/")
        if not predictions_path.is_file():
            continue
        columns = pandas_module.read_parquet(predictions_path).columns
        if target in columns:
            return pandas_module.read_parquet(predictions_path, columns=["era", "id", target])
    raise ExperimentValidationError(f"ensemble_target_column_missing:{target}")


def resolve_ensemble_feature_set(*, store_root: Path, run_ids: list[str]) -> str:
    values: list[str] = []
    for run_id in run_ids:
        run_dir = store_root / "runs" / run_id
        if not (run_dir / "run.json").is_file():
            continue
        value = resolve_feature_set(load_mapping(run_dir / "run.json", "run_manifest_invalid"))
        if value != "-" and value not in values:
            values.append(value)
    return ",".join(values) if values else "-"


def normalize_metrics(
    metrics_payload: dict[str, Any],
    *,
    score_provenance: dict[str, Any],
    scoring_metrics: dict[str, float],
    metric_columns: tuple[str, ...],
) -> dict[str, float | None]:
    flattened = flatten_metrics(metrics_payload)
    flattened.update(scoring_metrics)
    normalized: dict[str, float | None] = {}
    for metric_name in metric_columns:
        if metric_name == "mmc_coverage_ratio_rows":
            normalized[metric_name] = coverage_ratio(score_provenance)
            continue
        normalized[metric_name] = extract_metric(
            flattened, METRIC_ALIASES.get(metric_name, (metric_name, _nested_key(metric_name)))
        )
    return normalized


def _nested_key(metric_name: str) -> str:
    """Map a column such as `ncorr_mean` to its flattened metrics.json key `ncorr.mean`."""

    for stat in ("max_drawdown", "n_dates", "sharpe", "mean", "std"):
        if metric_name.endswith(f"_{stat}"):
            return f"{metric_name.removesuffix(f'_{stat}')}.{stat}"
    return metric_name


def load_scoring_summary_metrics(scoring_dir: Path, *, run_id: str) -> dict[str, float]:
    merged: dict[str, float] = {}
    for file_name in ("post_training_core_summary.parquet", "post_training_full_summary.parquet"):
        path = scoring_dir / file_name
        if not path.is_file():
            continue
        try:
            import pandas as pd  # type: ignore[import-untyped]

            frame = pd.read_parquet(path)
        except Exception as exc:
            raise ExperimentValidationError(f"run_scoring_summary_invalid:{run_id}:{file_name}") from exc
        if frame.empty:
            raise ExperimentValidationError(f"run_scoring_summary_empty:{run_id}:{file_name}")
        row = frame.iloc[0].to_dict()
        for key, value in row.items():
            number = _coerce_float(value)
            if number is not None:
                merged[str(key)] = number
    return merged


def flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key_raw, value in metrics.items():
        key = str(key_raw)
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_metrics(value, full_key))
        else:
            flattened[full_key] = value
    return flattened


def extract_metric(metrics: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = _coerce_float(metrics.get(key))
        if value is not None:
            return value
    return None


def coverage_ratio(score_provenance: dict[str, Any]) -> float | None:
    joins = score_provenance.get("joins")
    if not isinstance(joins, dict):
        return None
    overlap = _coerce_float(joins.get("meta_overlap_rows"))
    predictions = _coerce_float(joins.get("predictions_rows"))
    if overlap is None or predictions is None or predictions == 0:
        return None
    return overlap / predictions


def run_sort_key(row: RunRow) -> tuple[bool, float, str]:
    primary = row.metrics.get("neutral_benchmark_contribution_last_200_dates_mean")
    if primary is None:
        primary = row.metrics.get("bmc_last_200_eras_mean")
    if primary is None:
        return (True, 0.0, row.run_id)
    return (False, -primary, row.run_id)


def render_run_table(rows: list[RunRow], metric_columns: tuple[str, ...]) -> list[str]:
    columns = ("run_id", "config", "model", "target", "feature_set", "status", *metric_columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = [
            row.run_id,
            row.config,
            row.model,
            row.target,
            row.feature_set,
            row.status,
            *(format_metric(row.metrics.get(metric_name)) for metric_name in metric_columns),
        ]
        lines.append("| " + " | ".join(markdown_cell(value) for value in values) + " |")
    return lines


def resolve_config_name(run_manifest: dict[str, Any]) -> str:
    config = run_manifest.get("config")
    if isinstance(config, dict):
        path = config.get("path")
        if isinstance(path, str) and path:
            return Path(path).name
    name = run_manifest.get("run_name")
    return str(name) if name else "-"


def resolve_model_name(run_manifest: dict[str, Any]) -> str:
    model = run_manifest.get("model")
    if isinstance(model, dict):
        for key in ("type", "model_type", "name"):
            value = model.get(key)
            if isinstance(value, str) and value:
                return value
    value = run_manifest.get("model_type")
    return str(value) if value else "-"


def resolve_target(run_manifest: dict[str, Any]) -> str:
    for section_name in ("data", "training", "config"):
        section = run_manifest.get(section_name)
        if isinstance(section, dict):
            for key in ("target_payout", "target_train", "target_col", "target"):
                value = section.get(key)
                if isinstance(value, str) and value:
                    return value
    return "-"


def resolve_feature_set(run_manifest: dict[str, Any]) -> str:
    for section_name in ("features", "data", "training"):
        section = run_manifest.get(section_name)
        if isinstance(section, dict):
            for key in ("feature_set", "feature_scope", "x_groups"):
                value = section.get(key)
                if isinstance(value, str) and value:
                    return value
                if isinstance(value, list) and value:
                    return ",".join(str(item) for item in value)
    return "-"


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6f}"


def markdown_cell(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_inline(value: str) -> str:
    return value.replace("`", "\\`")


def markdown_code(value: str) -> str:
    return f"`{markdown_inline(value)}`"
