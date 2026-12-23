"""Materialize local-vs-live calibration artifacts for submitted models.

Usage: uv run numereng submissions calibration materialize --format json
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from numereng.config.datasets import is_unity
from numereng.config.workspace import resolve_recorded_store_path
from numereng.features.store.layout import WorkspaceLayout, resolve_workspace_layout

# --------------------------------------------------------------------------- #
# Artifact contract
# --------------------------------------------------------------------------- #

CALIBRATION_RELATIVE_DIR = Path("analysis") / "live_calibration"
CALIBRATION_ROWS_FILENAME = "calibration_rows.parquet"
CALIBRATION_OBSERVATIONS_FILENAME = "calibration_observations.parquet"
CALIBRATION_REPORT_FILENAME = "report.json"
CALIBRATION_MANIFEST_FILENAME = "manifest.json"

LOCAL_METRICS: tuple[str, ...] = (
    "local_bmc200_mean",
    "local_bmc_mean",
    "local_corr_mean",
    "local_mmc_mean",
    "local_fnc_mean",
)
LIVE_METRICS: tuple[str, ...] = (
    "live_mmc20",
    "live_corr20",
    "live_mmc60",
    "live_corr60",
    "live_bmc",
    "live_season_score",
)
UNITY_LIVE_SCORED_METRICS: tuple[str, ...] = (
    "live_nmmc",
    "live_nbmc",
    "live_ncorr",
)
UNITY_LIVE_METRICS: tuple[str, ...] = (
    *UNITY_LIVE_SCORED_METRICS,
    "live_cwmm",
)
UNITY_LIVE_PERCENTILE_METRICS: tuple[str, ...] = (
    "live_nmmc_percentile",
    "live_nbmc_percentile",
    "live_ncorr_percentile",
)
CALIBRATION_COLUMNS: tuple[str, ...] = (
    "model_name",
    "model_id",
    "upload_id",
    "upload_index",
    "experiment_id",
    "package_id",
    "recipe",
    "feature_scope",
    "target",
    "target_horizon",
    "family",
    "round_number",
    "state",
    "is_estimate",
    "open_date",
    "close_date",
    "resolve_date",
    "has_live_score",
    "local_bmc200_mean",
    "local_bmc200_sharpe",
    "local_bmc200_max_drawdown",
    "local_bmc_mean",
    "local_corr_mean",
    "local_mmc_mean",
    "local_fnc_mean",
    "local_metric_source",
    "live_bmc",
    "live_bmc_percentile",
    "live_mmc20",
    "live_mmc20_percentile",
    "live_corr20",
    "live_corr20_percentile",
    "live_mmc60",
    "live_mmc60_percentile",
    "live_corr60",
    "live_corr60_percentile",
    "live_season_score",
    "live_season_score_percentile",
    "live_nmmc",
    "live_nmmc_percentile",
    "live_nbmc",
    "live_nbmc_percentile",
    "live_ncorr",
    "live_ncorr_percentile",
    "live_cwmm",
    "live_started_at",
    "live_ended_at",
    "pulled_at",
)
CALIBRATION_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "scope",
    "model_name",
    "model_id",
    "upload_id",
    "upload_index",
    "experiment_id",
    "package_id",
    "recipe",
    "feature_scope",
    "target",
    "target_horizon",
    "family",
    "live_started_at",
    "live_ended_at",
    "first_round_number",
    "latest_round_number",
    "first_close_date",
    "latest_close_date",
    "round_count",
    "scored_round_count",
    "resolved_scored_round_count",
    "has_live_score",
    "confidence",
    "local_bmc200_mean",
    "local_bmc200_sharpe",
    "local_bmc200_max_drawdown",
    "local_bmc_mean",
    "local_corr_mean",
    "local_mmc_mean",
    "local_fnc_mean",
    "local_metric_source",
    "live_bmc",
    "live_bmc_mean",
    "live_mmc20",
    "live_mmc20_mean",
    "live_corr20",
    "live_corr20_mean",
    "live_mmc60",
    "live_mmc60_mean",
    "live_corr60",
    "live_corr60_mean",
    "live_season_score",
    "live_season_score_mean",
    "live_nmmc",
    "live_nmmc_mean",
    "live_nmmc_percentile",
    "live_nmmc_percentile_mean",
    "live_nbmc",
    "live_nbmc_mean",
    "live_nbmc_percentile",
    "live_nbmc_percentile_mean",
    "live_ncorr",
    "live_ncorr_mean",
    "live_ncorr_percentile",
    "live_ncorr_percentile_mean",
    "live_cwmm",
    "live_cwmm_mean",
    "local_rank",
    "live_rank",
    "rank_delta",
)


# --------------------------------------------------------------------------- #
# Materialization and reports
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CalibrationMaterializeResult:
    """Result from materializing calibration artifacts."""

    workspace_root: Path
    artifact_root: Path
    rows_path: Path
    observations_path: Path
    report_path: Path
    manifest_path: Path
    row_count: int
    observation_count: int
    model_count: int
    scored_row_count: int
    scored_observation_count: int
    dry_run: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CalibrationReportResult:
    """Loaded calibration report plus artifact locations."""

    artifact_root: Path
    rows_path: Path
    observations_path: Path
    report_path: Path
    manifest_path: Path
    row_count: int
    observation_count: int
    report: dict[str, Any]
    manifest: dict[str, Any]


def calibration_artifact_root(*, workspace_root: str | Path = ".") -> Path:
    """Return the canonical local calibration artifact directory."""

    layout = resolve_workspace_layout(workspace_root)
    return layout.store_root / CALIBRATION_RELATIVE_DIR


def materialize_live_calibration(
    *,
    workspace_root: str | Path = ".",
    dry_run: bool = False,
) -> CalibrationMaterializeResult:
    """Build local-vs-live rows, upload observations, and report artifacts."""

    layout = resolve_workspace_layout(workspace_root)
    artifact_root = layout.store_root / CALIBRATION_RELATIVE_DIR
    rows_path = artifact_root / CALIBRATION_ROWS_FILENAME
    observations_path = artifact_root / CALIBRATION_OBSERVATIONS_FILENAME
    report_path = artifact_root / CALIBRATION_REPORT_FILENAME
    manifest_path = artifact_root / CALIBRATION_MANIFEST_FILENAME
    generated_at = datetime.now(UTC).isoformat()

    rows, source_files, warnings = _build_calibration_rows(layout)
    observations = build_live_calibration_observations(rows)
    row_frame = pd.DataFrame.from_records(rows, columns=list(CALIBRATION_COLUMNS))
    observation_frame = pd.DataFrame.from_records(observations, columns=list(CALIBRATION_OBSERVATION_COLUMNS))
    report = build_live_calibration_report(rows, observations=observations, generated_at=generated_at)
    manifest = {
        "generated_at": generated_at,
        "workspace_root": str(layout.workspace_root),
        "artifact_root": str(artifact_root),
        "rows_path": str(rows_path),
        "observations_path": str(observations_path),
        "report_path": str(report_path),
        "source_files": sorted(source_files),
        "row_count": len(rows),
        "observation_count": len(observations),
        "model_count": len({row["model_name"] for row in rows}),
        "scored_row_count": sum(1 for row in rows if row.get("has_live_score")),
        "scored_observation_count": sum(1 for row in observations if row.get("has_live_score")),
        "warnings": warnings,
    }

    if not dry_run:
        artifact_root.mkdir(parents=True, exist_ok=True)
        _write_parquet_atomic(row_frame, rows_path)
        _write_parquet_atomic(observation_frame, observations_path)
        _write_json_atomic(report, report_path)
        _write_json_atomic(manifest, manifest_path)

    return CalibrationMaterializeResult(
        workspace_root=layout.workspace_root,
        artifact_root=artifact_root,
        rows_path=rows_path,
        observations_path=observations_path,
        report_path=report_path,
        manifest_path=manifest_path,
        row_count=len(rows),
        observation_count=len(observations),
        model_count=len({row["model_name"] for row in rows}),
        scored_row_count=sum(1 for row in rows if row.get("has_live_score")),
        scored_observation_count=sum(1 for row in observations if row.get("has_live_score")),
        dry_run=dry_run,
        warnings=tuple(warnings),
    )


def load_live_calibration_report(
    *,
    workspace_root: str | Path = ".",
    resolved_only: bool = False,
) -> CalibrationReportResult:
    """Load the latest materialized calibration report."""

    _ = resolved_only
    artifact_root = calibration_artifact_root(workspace_root=workspace_root)
    rows_path = artifact_root / CALIBRATION_ROWS_FILENAME
    observations_path = artifact_root / CALIBRATION_OBSERVATIONS_FILENAME
    report_path = artifact_root / CALIBRATION_REPORT_FILENAME
    manifest_path = artifact_root / CALIBRATION_MANIFEST_FILENAME
    rows = load_live_calibration_rows(workspace_root=workspace_root)
    observations = load_live_calibration_observations(workspace_root=workspace_root)
    manifest = _read_json_dict(manifest_path)
    report = _read_json_dict(report_path)
    if not report:
        report = build_live_calibration_report(
            rows,
            observations=observations,
            generated_at=datetime.now(UTC).isoformat(),
        )
    return CalibrationReportResult(
        artifact_root=artifact_root,
        rows_path=rows_path,
        observations_path=observations_path,
        report_path=report_path,
        manifest_path=manifest_path,
        row_count=len(rows),
        observation_count=len(observations),
        report=report,
        manifest=manifest,
    )


def load_live_calibration_rows(*, workspace_root: str | Path = ".") -> list[dict[str, Any]]:
    """Load the latest materialized model-round calibration rows."""

    rows_path = calibration_artifact_root(workspace_root=workspace_root) / CALIBRATION_ROWS_FILENAME
    return _read_parquet_rows(rows_path)


def load_live_calibration_observations(*, workspace_root: str | Path = ".") -> list[dict[str, Any]]:
    """Load the latest upload-level calibration observations."""

    artifact_root = calibration_artifact_root(workspace_root=workspace_root)
    observations = _read_parquet_rows(artifact_root / CALIBRATION_OBSERVATIONS_FILENAME)
    if observations:
        return observations
    rows = _read_parquet_rows(artifact_root / CALIBRATION_ROWS_FILENAME)
    return build_live_calibration_observations(rows) if rows else []


def build_live_calibration_observations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate attributed round rows into one observation per upload and scope."""

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        model_name = _to_non_empty_str(row.get("model_name"))
        if not model_name:
            continue
        upload_id = _to_non_empty_str(row.get("upload_id")) or "current"
        grouped[(model_name, upload_id)].append(row)

    observations: list[dict[str, Any]] = []
    for (_model_name, _upload_id), upload_rows in sorted(grouped.items()):
        ordered_rows = sorted(upload_rows, key=lambda row: _to_int(row.get("round_number")) or -1)
        for scope in ("all_scored", "resolved_only"):
            scope_rows = [row for row in ordered_rows if row.get("has_live_score")]
            if scope == "resolved_only":
                scope_rows = [row for row in scope_rows if _is_resolved(row)]
            observations.append(_calibration_observation(scope=scope, rows=ordered_rows, scope_rows=scope_rows))

    _assign_observation_ranks(observations)
    return observations


def build_live_calibration_report(
    rows: list[dict[str, Any]],
    *,
    observations: list[dict[str, Any]] | None = None,
    generated_at: str,
) -> dict[str, Any]:
    """Build calibration correlations, ranks, and group summaries from observations."""

    resolved_observations = observations if observations is not None else build_live_calibration_observations(rows)
    return {
        "generated_at": generated_at,
        "row_count": len(rows),
        "observation_count": len(resolved_observations),
        "model_count": len({row.get("model_name") for row in rows if row.get("model_name")}),
        "scored_row_count": sum(1 for row in rows if row.get("has_live_score")),
        "scored_observation_count": sum(1 for row in resolved_observations if row.get("has_live_score")),
        "scopes": {
            "all_scored": _scope_report(resolved_observations, scope="all_scored"),
            "resolved_only": _scope_report(resolved_observations, scope="resolved_only"),
        },
    }


def _build_calibration_rows(layout: WorkspaceLayout) -> tuple[list[dict[str, Any]], set[str], list[str]]:
    rows: list[dict[str, Any]] = []
    source_files: set[str] = set()
    warnings: list[str] = []
    submissions_root = layout.submissions_root
    if not submissions_root.is_dir():
        warnings.append(f"submissions_root_missing:{submissions_root}")
        return rows, source_files, warnings

    for submission_dir in sorted(item for item in submissions_root.iterdir() if item.is_dir()):
        model_name = submission_dir.name
        metadata_path = submission_dir / "submission.json"
        rounds_path = submission_dir / "live_rounds.parquet"
        if not metadata_path.is_file() and not rounds_path.is_file():
            continue
        metadata = _read_json_dict(metadata_path)
        if metadata_path.is_file():
            source_files.add(str(metadata_path))
        if not rounds_path.is_file():
            warnings.append(f"live_rounds_missing:{model_name}")
            continue
        source_files.add(str(rounds_path))

        round_rows = _read_round_rows(rounds_path)
        if not round_rows:
            warnings.append(f"live_rounds_empty:{model_name}")
            continue

        uploads = _submission_uploads(metadata)
        for upload_index, upload in enumerate(uploads):
            upload_metadata = _metadata_for_upload(metadata, upload)
            hosted = _dict_field(upload_metadata, "hosted_pickle")
            source = _dict_field(upload_metadata, "source")
            data_version = str(
                hosted.get("data_version") or source.get("data_version") or upload_metadata.get("data_version") or ""
            )
            if is_unity(data_version):
                warnings.append(f"unity_live_calibration_unavailable:{model_name}:{upload_index}")
                continue
            local_metrics, local_sources = _submission_offline_metrics(layout, upload_metadata)
            source_files.update(local_sources)
            if local_metrics.get("local_bmc200_mean") is None:
                warnings.append(f"local_bmc200_missing:{model_name}:{upload_index}")
            tags = _submission_model_tags(model_name=model_name, metadata=upload_metadata)
            source = _dict_field(upload_metadata, "source")
            live_started_at = _to_non_empty_str(upload.get("live_started_at")) or _submission_live_started_at(
                upload_metadata
            )
            live_ended_at = _to_non_empty_str(upload.get("live_ended_at"))
            upload_id = _upload_id(upload, source=source, upload_index=upload_index)

            for round_row in round_rows:
                if not _round_in_upload_window(round_row, upload, upload_count=len(uploads)):
                    continue
                rows.append(
                    _calibration_row(
                        model_name=model_name,
                        metadata=upload_metadata,
                        source=source,
                        tags=tags,
                        local_metrics=local_metrics,
                        upload_id=upload_id,
                        upload_index=upload_index,
                        live_started_at=live_started_at,
                        live_ended_at=live_ended_at,
                        round_row=round_row,
                    )
                )
    return rows, source_files, warnings


def _calibration_row(
    *,
    model_name: str,
    metadata: dict[str, Any],
    source: dict[str, Any],
    tags: dict[str, Any],
    local_metrics: dict[str, Any],
    upload_id: str,
    upload_index: int,
    live_started_at: str | None,
    live_ended_at: str | None,
    round_row: dict[str, Any],
) -> dict[str, Any]:
    row = {
        "model_name": model_name,
        "model_id": _to_non_empty_str(metadata.get("model_id")) or _to_non_empty_str(metadata.get("numerai_model_id")),
        "upload_id": upload_id,
        "upload_index": upload_index,
        "experiment_id": _to_non_empty_str(source.get("experiment_id")),
        "package_id": _to_non_empty_str(source.get("package_id")),
        "recipe": _to_non_empty_str(source.get("recipe")) or tags.get("recipe"),
        "feature_scope": tags.get("feature_scope"),
        "target": tags.get("target"),
        "target_horizon": tags.get("target_horizon"),
        "family": tags.get("family"),
        "round_number": _to_int(round_row.get("round_number") or round_row.get("round")),
        "state": _to_non_empty_str(round_row.get("state")) or _to_non_empty_str(round_row.get("status")),
        "is_estimate": bool(round_row.get("is_estimate")),
        "open_date": _to_non_empty_str(round_row.get("open_date")),
        "close_date": _to_non_empty_str(round_row.get("close_date")),
        "resolve_date": _to_non_empty_str(round_row.get("resolve_date")),
        "local_bmc200_mean": local_metrics.get("local_bmc200_mean"),
        "local_bmc200_sharpe": local_metrics.get("local_bmc200_sharpe"),
        "local_bmc200_max_drawdown": local_metrics.get("local_bmc200_max_drawdown"),
        "local_bmc_mean": local_metrics.get("local_bmc_mean"),
        "local_corr_mean": local_metrics.get("local_corr_mean"),
        "local_mmc_mean": local_metrics.get("local_mmc_mean"),
        "local_fnc_mean": local_metrics.get("local_fnc_mean"),
        "local_metric_source": local_metrics.get("local_metric_source"),
        "live_bmc": _to_float(round_row.get("bmc")),
        "live_bmc_percentile": _to_float(round_row.get("bmc_percentile")),
        "live_mmc20": _to_float(round_row.get("mmc20")),
        "live_mmc20_percentile": _to_float(round_row.get("mmc20_percentile") or round_row.get("mmc_percentile")),
        "live_corr20": _to_float(round_row.get("corr20")),
        "live_corr20_percentile": _to_float(round_row.get("corr20_percentile") or round_row.get("corr_percentile")),
        "live_mmc60": _to_float(round_row.get("mmc60")),
        "live_mmc60_percentile": _to_float(round_row.get("mmc60_percentile")),
        "live_corr60": _to_float(round_row.get("corr60")),
        "live_corr60_percentile": _to_float(round_row.get("corr60_percentile")),
        "live_season_score": _to_float(round_row.get("season_score")),
        "live_season_score_percentile": _to_float(round_row.get("season_score_percentile")),
        "live_nmmc": _to_float(round_row.get("neutral_mmc")),
        "live_nmmc_percentile": _to_float(round_row.get("neutral_mmc_percentile")),
        "live_nbmc": _to_float(round_row.get("neutral_bmc")),
        "live_nbmc_percentile": _to_float(round_row.get("neutral_bmc_percentile")),
        "live_ncorr": _to_float(round_row.get("neutral_corr")),
        "live_ncorr_percentile": _to_float(round_row.get("neutral_corr_percentile")),
        "live_cwmm": _to_float(round_row.get("cwmm")),
        "live_started_at": live_started_at,
        "live_ended_at": live_ended_at,
        "pulled_at": _to_non_empty_str(round_row.get("pulled_at")),
    }
    row["has_live_score"] = any(row.get(metric) is not None for metric in (*LIVE_METRICS, *UNITY_LIVE_SCORED_METRICS))
    return row


def _calibration_observation(
    *,
    scope: str,
    rows: list[dict[str, Any]],
    scope_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    first = rows[0]
    resolved_scored = [row for row in rows if row.get("has_live_score") and _is_resolved(row)]
    round_numbers = [_to_int(row.get("round_number")) for row in rows]
    round_numbers = [value for value in round_numbers if value is not None]
    close_dates = [_date_prefix(row.get("close_date")) for row in rows]
    close_dates = [value for value in close_dates if value is not None]
    scored_count = len(scope_rows)
    observation: dict[str, Any] = {
        "scope": scope,
        "model_name": first.get("model_name"),
        "model_id": first.get("model_id"),
        "upload_id": first.get("upload_id"),
        "upload_index": first.get("upload_index"),
        "experiment_id": first.get("experiment_id"),
        "package_id": first.get("package_id"),
        "recipe": first.get("recipe"),
        "feature_scope": first.get("feature_scope"),
        "target": first.get("target"),
        "target_horizon": first.get("target_horizon"),
        "family": first.get("family"),
        "live_started_at": first.get("live_started_at"),
        "live_ended_at": first.get("live_ended_at"),
        "first_round_number": min(round_numbers) if round_numbers else None,
        "latest_round_number": max(round_numbers) if round_numbers else None,
        "first_close_date": min(close_dates) if close_dates else None,
        "latest_close_date": max(close_dates) if close_dates else None,
        "round_count": len(rows),
        "scored_round_count": scored_count,
        "resolved_scored_round_count": len(resolved_scored),
        "has_live_score": scored_count > 0,
        "confidence": _confidence(scored_count=scored_count, resolved_scored_count=len(resolved_scored)),
        "local_bmc200_mean": first.get("local_bmc200_mean"),
        "local_bmc200_sharpe": first.get("local_bmc200_sharpe"),
        "local_bmc200_max_drawdown": first.get("local_bmc200_max_drawdown"),
        "local_bmc_mean": first.get("local_bmc_mean"),
        "local_corr_mean": first.get("local_corr_mean"),
        "local_mmc_mean": first.get("local_mmc_mean"),
        "local_fnc_mean": first.get("local_fnc_mean"),
        "local_metric_source": first.get("local_metric_source"),
        "local_rank": None,
        "live_rank": None,
        "rank_delta": None,
    }
    for metric in (*LIVE_METRICS, *UNITY_LIVE_METRICS, *UNITY_LIVE_PERCENTILE_METRICS):
        mean = _mean_numeric(scope_rows, metric)
        observation[metric] = mean
        observation[f"{metric}_mean"] = mean
    return observation


def _scope_report(observations: list[dict[str, Any]], *, scope: str) -> dict[str, Any]:
    scoped = [row for row in observations if row.get("scope") == scope and row.get("has_live_score")]
    return {
        "row_count": sum(_to_int(row.get("scored_round_count")) or 0 for row in scoped),
        "observation_count": len(scoped),
        "model_count": len({row.get("model_name") for row in scoped if row.get("model_name")}),
        "correlations": _correlation_grid(scoped),
        "rank_deltas": _rank_deltas(scoped),
        "groups": {
            "target": _group_summaries(scoped, "target"),
            "feature_scope": _group_summaries(scoped, "feature_scope"),
            "recipe": _group_summaries(scoped, "recipe"),
        },
    }


def _correlation_grid(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grid: dict[str, dict[str, dict[str, Any]]] = {}
    for local_metric in LOCAL_METRICS:
        live_grid: dict[str, dict[str, Any]] = {}
        for live_metric in LIVE_METRICS:
            pairs = _metric_pairs(rows, local_metric, live_metric)
            live_grid[live_metric] = _linear_stats(pairs)
        grid[local_metric] = live_grid
    return grid


def _rank_deltas(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for row in sorted(
        observations,
        key=lambda item: (str(item.get("model_name") or ""), str(item.get("upload_id") or "")),
    ):
        items.append(
            {
                "model_name": row.get("model_name"),
                "upload_id": row.get("upload_id"),
                "target": row.get("target"),
                "feature_scope": row.get("feature_scope"),
                "recipe": row.get("recipe"),
                "row_count": row.get("scored_round_count"),
                "observation_count": 1,
                "local_bmc200_mean": row.get("local_bmc200_mean"),
                "live_mmc20_mean": row.get("live_mmc20"),
                "live_corr20_mean": row.get("live_corr20"),
                "local_rank": row.get("local_rank"),
                "live_rank": row.get("live_rank"),
                "rank_delta": row.get("rank_delta"),
            }
        )
    return items


def _group_summaries(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = _to_non_empty_str(row.get(group_key))
        if value:
            grouped[value].append(row)

    summaries: list[dict[str, Any]] = []
    for value, group_rows in sorted(grouped.items()):
        pairs = _metric_pairs(group_rows, "local_bmc200_mean", "live_mmc20")
        if len(pairs) < 3:
            continue
        summaries.append(
            {
                group_key: value,
                "observation_count": len(group_rows),
                "model_count": len({row.get("model_name") for row in group_rows if row.get("model_name")}),
                "local_bmc200_mean": _mean_numeric(group_rows, "local_bmc200_mean"),
                "live_mmc20_mean": _mean_numeric(group_rows, "live_mmc20"),
                "stats": _linear_stats(pairs),
            }
        )
    return summaries


def _metric_pairs(rows: Iterable[dict[str, Any]], x_key: str, y_key: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for row in rows:
        x_value = _to_float(row.get(x_key))
        y_value = _to_float(row.get(y_key))
        if x_value is not None and y_value is not None:
            pairs.append((x_value, y_value))
    return pairs


def _linear_stats(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    n = len(pairs)
    if n < 3:
        return {"n": n, "pearson_r": None, "spearman_rho": None, "r2": None, "slope": None, "intercept": None}
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((value - mean_x) ** 2 for value in xs)
    syy = sum((value - mean_y) ** 2 for value in ys)
    sxy = sum((x_value - mean_x) * (y_value - mean_y) for x_value, y_value in pairs)
    if sxx == 0 or syy == 0:
        return {"n": n, "pearson_r": None, "spearman_rho": None, "r2": None, "slope": None, "intercept": None}
    pearson = sxy / math.sqrt(sxx * syy)
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    spearman = _pearson_on_ranked(xs, ys)
    return {
        "n": n,
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "r2": pearson * pearson,
        "slope": slope,
        "intercept": intercept,
    }


def _pearson_on_ranked(xs: list[float], ys: list[float]) -> float | None:
    ranks_x = _average_ranks(xs)
    ranks_y = _average_ranks(ys)
    stats = _linear_stats_without_spearman(list(zip(ranks_x, ranks_y, strict=True)))
    return stats.get("pearson_r")


def _linear_stats_without_spearman(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    n = len(pairs)
    if n < 3:
        return {"pearson_r": None}
    mean_x = sum(pair[0] for pair in pairs) / n
    mean_y = sum(pair[1] for pair in pairs) / n
    sxx = sum((pair[0] - mean_x) ** 2 for pair in pairs)
    syy = sum((pair[1] - mean_y) ** 2 for pair in pairs)
    sxy = sum((x_value - mean_x) * (y_value - mean_y) for x_value, y_value in pairs)
    if sxx == 0 or syy == 0:
        return {"pearson_r": None}
    return {"pearson_r": sxy / math.sqrt(sxx * syy)}


def _average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        end = index + 1
        while end < len(indexed) and indexed[end][1] == indexed[index][1]:
            end += 1
        rank = (index + 1 + end) / 2
        for original_index, _ in indexed[index:end]:
            ranks[original_index] = rank
        index = end
    return ranks


def _assign_observation_ranks(observations: list[dict[str, Any]]) -> None:
    by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for observation in observations:
        by_scope[str(observation.get("scope") or "all_scored")].append(observation)
    for scoped in by_scope.values():
        _assign_rank(scoped, value_key="local_bmc200_mean", rank_key="local_rank")
        _assign_rank(scoped, value_key="live_mmc20", rank_key="live_rank")
        for item in scoped:
            local_rank = item.get("local_rank")
            live_rank = item.get("live_rank")
            if isinstance(local_rank, int) and isinstance(live_rank, int):
                item["rank_delta"] = live_rank - local_rank


def _assign_rank(items: list[dict[str, Any]], *, value_key: str, rank_key: str) -> None:
    ranked = [(index, _to_float(item.get(value_key))) for index, item in enumerate(items)]
    ranked = [(index, value) for index, value in ranked if value is not None]
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    for rank, (index, _) in enumerate(ranked, start=1):
        items[index][rank_key] = rank


def _submission_uploads(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    parent_source = _dict_field(metadata, "source")
    parent_hosted = _dict_field(metadata, "hosted_pickle")
    uploads_raw = metadata.get("uploads")
    uploads: list[dict[str, Any]] = []
    if isinstance(uploads_raw, list):
        for item in uploads_raw:
            if isinstance(item, dict):
                uploads.append(dict(item))
    if not uploads:
        uploads.append(
            {
                "source": parent_source,
                "hosted_pickle": parent_hosted,
            }
        )

    normalized: list[dict[str, Any]] = []
    for item in uploads:
        upload = dict(item)
        source = _dict_field(upload, "source", parent_source)
        hosted = _dict_field(upload, "hosted_pickle", parent_hosted)
        upload["source"] = source
        upload["hosted_pickle"] = hosted
        upload["live_started_at"] = _to_non_empty_str(upload.get("live_started_at")) or _to_non_empty_str(
            hosted.get("uploaded_at")
        )
        upload["live_ended_at"] = _to_non_empty_str(upload.get("live_ended_at"))
        normalized.append(upload)
    return sorted(normalized, key=lambda item: _to_non_empty_str(item.get("live_started_at")) or "")


def _metadata_for_upload(metadata: dict[str, Any], upload: dict[str, Any]) -> dict[str, Any]:
    upload_metadata = dict(metadata)
    upload_metadata["source"] = _dict_field(upload, "source")
    upload_metadata["hosted_pickle"] = _dict_field(upload, "hosted_pickle")
    parent_source = _dict_field(metadata, "source")
    same_package = upload_metadata["source"] == parent_source
    parent_upload_id = _dict_field(metadata, "hosted_pickle").get("upload_id")
    upload_id = upload_metadata["hosted_pickle"].get("upload_id")
    for key in ("offline_metrics", "offline_snapshot"):
        if isinstance(upload.get(key), dict):
            upload_metadata[key] = upload[key]
        elif not same_package or upload_id != parent_upload_id:
            upload_metadata.pop(key, None)
    return upload_metadata


def _upload_id(upload: dict[str, Any], *, source: dict[str, Any], upload_index: int) -> str:
    hosted = _dict_field(upload, "hosted_pickle")
    return (
        _to_non_empty_str(upload.get("upload_id"))
        or _to_non_empty_str(hosted.get("upload_id"))
        or _to_non_empty_str(source.get("package_id"))
        or f"upload_{upload_index + 1}"
    )


def _round_in_upload_window(round_row: dict[str, Any], upload: dict[str, Any], *, upload_count: int) -> bool:
    round_date = _round_attribution_date(round_row)
    if round_date is None:
        return upload_count == 1
    start_date = _date_prefix(upload.get("live_started_at"))
    end_date = _date_prefix(upload.get("live_ended_at"))
    if start_date is not None and round_date < start_date:
        return False
    if end_date is not None and round_date >= end_date:
        return False
    return True


def _round_attribution_date(round_row: dict[str, Any]) -> str | None:
    return _date_prefix(round_row.get("close_date")) or _date_prefix(round_row.get("open_date"))


def _submission_offline_metrics(layout: WorkspaceLayout, metadata: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    offline = metadata.get("offline_metrics")
    if not isinstance(offline, dict):
        offline = _dict_field(metadata, "offline_snapshot")

    metrics = {
        "local_bmc200_mean": _first_float(
            offline,
            "bmc_last_200_eras_mean",
            "local_bmc_last_200_mean",
            "bmc_last_200_eras.mean",
        ),
        "local_bmc200_sharpe": _first_float(
            offline,
            "bmc_last_200_eras_sharpe",
            "bmc_last_200_eras.sharpe",
        ),
        "local_bmc200_max_drawdown": _first_float(
            offline,
            "bmc_last_200_eras_max_drawdown",
            "bmc_last_200_eras.max_drawdown",
        ),
        "local_bmc_mean": _first_float(offline, "bmc_mean", "local_bmc_mean", "bmc.mean"),
        "local_corr_mean": _first_float(offline, "corr_mean", "local_corr_mean", "corr.mean"),
        "local_mmc_mean": _first_float(offline, "mmc_mean", "local_mmc_mean", "mmc.mean"),
        "local_fnc_mean": _first_float(offline, "fnc_mean", "local_fnc_mean", "fnc.mean"),
        "local_metric_source": "submission.json",
    }
    snapshot_metrics = metrics
    has_snapshot = any(value is not None for key, value in metrics.items() if key != "local_metric_source")

    summaries, source_files = _submission_package_summaries(layout, metadata)
    if summaries:
        tags = _submission_model_tags(
            model_name=_to_non_empty_str(metadata.get("model_name")) or "",
            metadata=metadata,
        )
        target_suffix = _target_group_suffix(_to_non_empty_str(tags.get("target")))
        metrics = {
            "local_bmc200_mean": _summary_stat(
                summaries,
                "mean",
                *_metric_groups("bmc_last_200_eras", target_suffix),
            ),
            "local_bmc200_sharpe": _summary_stat(
                summaries,
                "sharpe",
                *_metric_groups("bmc_last_200_eras", target_suffix),
            ),
            "local_bmc200_max_drawdown": _summary_stat(
                summaries,
                "max_drawdown",
                *_metric_groups("bmc_last_200_eras", target_suffix),
            ),
            "local_bmc_mean": _summary_stat(summaries, "mean", *_metric_groups("bmc", target_suffix)),
            "local_corr_mean": _summary_stat(summaries, "mean", *_metric_groups("corr", target_suffix)),
            "local_mmc_mean": _summary_stat(summaries, "mean", *_metric_groups("mmc", target_suffix)),
            "local_fnc_mean": _summary_stat(summaries, "mean", *_metric_groups("fnc", target_suffix)),
            "local_metric_source": "package_validation_summary",
        }
        if has_snapshot:
            for key, value in snapshot_metrics.items():
                if value is not None and key != "local_metric_source":
                    metrics[key] = value
            metrics["local_metric_source"] = "submission.json+package_validation_summary"
        return metrics, source_files

    if has_snapshot:
        return snapshot_metrics, source_files
    return {
        "local_bmc200_mean": None,
        "local_bmc200_sharpe": None,
        "local_bmc200_max_drawdown": None,
        "local_bmc_mean": None,
        "local_corr_mean": None,
        "local_mmc_mean": None,
        "local_fnc_mean": None,
        "local_metric_source": None,
    }, source_files


# --------------------------------------------------------------------------- #
# Portable package provenance
# --------------------------------------------------------------------------- #


def _recorded_path(layout: WorkspaceLayout, raw: str | None, *, relative_to: Path) -> Path | None:
    """Resolve recorded Mac/Windows paths against the current workspace first."""
    if not raw:
        return None
    path = resolve_recorded_store_path(raw, store_root=layout.store_root, relative_to=relative_to)
    return path if path.exists() else None


def _submission_package(layout: WorkspaceLayout, metadata: dict[str, Any]) -> tuple[Path | None, dict[str, Any]]:
    source = _dict_field(metadata, "source")
    package_id = _to_non_empty_str(source.get("package_id"))
    experiment_id = _to_non_empty_str(source.get("experiment_id"))
    path = _recorded_path(layout, _to_non_empty_str(source.get("package_path")), relative_to=layout.workspace_root)
    if path is None and experiment_id and package_id:
        candidate = layout.experiments_root / experiment_id / "submission_packages" / package_id
        if candidate.is_dir():
            path = candidate
    if path is None and package_id and experiment_id:
        # Archived or relocated experiments must still match both stored identities.
        matches = []
        for candidate in layout.experiments_root.rglob("package.json"):
            if candidate.parent.name != package_id:
                continue
            package = _read_json_dict(candidate)
            if package.get("package_id") == package_id and package.get("experiment_id") == experiment_id:
                matches.append(candidate.parent)
        if len(matches) == 1:
            path = matches[0]
    if path is None:
        return None, {}
    package = _read_json_dict(path / "package.json")
    artifacts = _dict_field(package, "artifacts")
    hosted = _dict_field(metadata, "hosted_pickle")
    for expected, actual in (
        (package_id, package.get("package_id")),
        (experiment_id, package.get("experiment_id")),
        (metadata.get("model_id"), artifacts.get("last_pickle_model_id")),
        (hosted.get("upload_id"), artifacts.get("last_pickle_upload_id")),
    ):
        if expected and actual and expected != actual:
            return None, {}
    return path, package


def _submission_package_summaries(
    layout: WorkspaceLayout,
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    source_files: set[str] = set()
    package_path, package = _submission_package(layout, metadata)
    if package_path is None:
        return {}, source_files
    package_json_path = package_path / "package.json"
    if package_json_path.is_file():
        source_files.add(str(package_json_path))
    artifacts = _dict_field(package, "artifacts")
    raw = _to_non_empty_str(artifacts.get("last_validation_eval_summaries_path"))
    summaries_path = _recorded_path(layout, raw, relative_to=package_path)
    if summaries_path is None and raw:
        # The package may have moved into an archive while its receipt stayed frozen.
        parts = Path(raw.replace("\\", "/")).parts
        if package_path.name in parts:
            candidate = package_path.joinpath(*parts[parts.index(package_path.name) + 1 :])
            if candidate.is_file():
                summaries_path = candidate
    if summaries_path is None and raw is None:
        for runtime in ("pickle", "local"):
            candidate = package_path / "artifacts" / "eval" / "validation" / runtime / "summaries.json"
            if candidate.is_file():
                summaries_path = candidate
                break
    if summaries_path is None or not summaries_path.is_file():
        return {}, source_files
    manifest_path = summaries_path.parent / "manifest.json"
    manifest = _read_json_dict(manifest_path)
    if manifest_path.is_file():
        source_files.add(str(manifest_path))
    for key in ("package_id", "experiment_id"):
        expected = _dict_field(metadata, "source").get(key)
        if expected and manifest.get(key) and expected != manifest[key]:
            return {}, source_files
    if manifest.get("dataset") not in (None, "validation"):
        return {}, source_files
    source_files.add(str(summaries_path))
    return _read_json_dict(summaries_path), source_files


def _metric_groups(metric: str, target_suffix: str | None) -> tuple[str, ...]:
    groups = []
    if target_suffix:
        groups.append(f"{metric}_{target_suffix}")
    groups.extend((f"{metric}_target", metric))
    return tuple(groups)


def _target_group_suffix(target: str | None) -> str | None:
    if target == "ender20":
        return "target_ender_20"
    if target == "ender60":
        return "target_ender_60"
    if target == "cyrusd20":
        return "target_cyrusd_20"
    if target == "cyrusd60":
        return "target_cyrusd_60"
    return None


def _summary_stat(summaries: dict[str, Any], stat: str, *groups: str) -> float | None:
    for group in groups:
        value = summaries.get(group)
        if isinstance(value, dict):
            number = _to_float(value.get(stat))
            if number is not None:
                return number
        dotted = _to_float(summaries.get(f"{group}.{stat}"))
        if dotted is not None:
            return dotted
    return None


def _submission_live_started_at(metadata: dict[str, Any]) -> str | None:
    hosted = _dict_field(metadata, "hosted_pickle")
    numerai = _dict_field(metadata, "numerai")
    return (
        _to_non_empty_str(hosted.get("uploaded_at"))
        or _to_non_empty_str(numerai.get("hosted_pickle_inserted_at"))
        or _to_non_empty_str(metadata.get("woke_at"))
        or _to_non_empty_str(metadata.get("created_at"))
    )


def _submission_model_tags(*, model_name: str, metadata: dict[str, Any]) -> dict[str, Any]:
    source = _dict_field(metadata, "source")
    recipe = _to_non_empty_str(source.get("recipe"))
    package_id = _to_non_empty_str(source.get("package_id"))
    # Slot names can change; package/deployment identities retain the recipe tags.
    deployment_id = _to_non_empty_str(source.get("deployment_id"))
    names = [value.lower() for value in (deployment_id, package_id, model_name) if value]
    tag_tokens = ("cross_scope", "lgbm_", "ender20", "ender60", "cyrusd20", "cyrusd60")
    name = next((value for value in names if any(token in value for token in tag_tokens)), names[0] if names else "")

    if "cross_scope" in name:
        feature_scope = "blend"
        target = "cross_scope"
        target_horizon = None
        recipe = recipe or "cross_scope"
    else:
        feature_scope = None
        if "lgbm_s_" in name:
            feature_scope = "small"
        elif "lgbm_m_" in name:
            feature_scope = "medium"
        elif "lgbm_deep_" in name:
            feature_scope = "deep"

        target = None
        target_horizon = None
        for candidate in ("ender20", "ender60", "cyrusd20", "cyrusd60"):
            if candidate in name:
                target = candidate
                target_horizon = "60" if candidate.endswith("60") else "20"
                break

    family = "lgbm" if "lgbm" in name else name.split("_", 1)[0]
    return {
        "family": family,
        "feature_scope": feature_scope,
        "target": target,
        "target_horizon": target_horizon,
        "recipe": recipe,
        "package_id": package_id,
    }


def _confidence(*, scored_count: int, resolved_scored_count: int) -> str:
    if scored_count <= 0:
        return "waiting"
    if resolved_scored_count >= 8:
        return "stronger_signal"
    if resolved_scored_count >= 3:
        return "resolved_signal"
    if scored_count >= 5:
        return "usable_estimate"
    return "early"


def _is_resolved(row: dict[str, Any]) -> bool:
    return str(row.get("state") or row.get("status") or "").lower() == "resolved"


def _date_prefix(value: Any) -> str | None:
    if hasattr(value, "isoformat"):
        try:
            return str(value.isoformat())[:10]
        except Exception:
            return None
    if not isinstance(value, str) or not value:
        return None
    return value[:10]


def _read_round_rows(path: Path) -> list[dict[str, Any]]:
    return _read_parquet_rows(path)


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        frame = pd.read_parquet(path)
    except Exception:
        return []
    return [_sanitize_row(row) for row in frame.to_dict(orient="records")]


def _read_json_dict(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp_path.write_text(
            json.dumps(_sanitize_json(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_parquet(temp_path, index=False)
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _sanitize_row(row: Mapping[Any, Any]) -> dict[str, Any]:
    return {str(key): _sanitize_scalar(value) for key, value in row.items()}


def _sanitize_json(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {str(key): _sanitize_json(value) for key, value in payload.items()}
    if isinstance(payload, list | tuple):
        return [_sanitize_json(value) for value in payload]
    return _sanitize_scalar(payload)


def _sanitize_scalar(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            return str(value)
    return value


def _dict_field(payload: dict[str, Any], key: str, default: dict[str, Any] | None = None) -> dict[str, Any]:
    value = payload.get(key)
    if isinstance(value, dict):
        return value
    return {} if default is None else default


def _to_non_empty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _to_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_float(payload: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _to_float(payload.get(key))
        if value is not None:
            return value
    return None


def _mean_numeric(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [_to_float(row.get(key)) for row in rows]
    clean = [value for value in values if value is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


__all__ = [
    "CALIBRATION_MANIFEST_FILENAME",
    "CALIBRATION_OBSERVATIONS_FILENAME",
    "CALIBRATION_RELATIVE_DIR",
    "CALIBRATION_REPORT_FILENAME",
    "CALIBRATION_ROWS_FILENAME",
    "CalibrationMaterializeResult",
    "CalibrationReportResult",
    "build_live_calibration_observations",
    "build_live_calibration_report",
    "calibration_artifact_root",
    "load_live_calibration_observations",
    "load_live_calibration_report",
    "load_live_calibration_rows",
    "materialize_live_calibration",
]
