"""Bounded context assembly."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from numereng.agentic_research.engine import aggregate, boundary, memory
from numereng.agentic_research.engine import types as ar_types
from numereng.agentic_research.engine.boundary import ALLOWED_CHANGE_PATHS
from numereng.config.training import load_training_config_json
from numereng.features.experiments import (
    ExperimentError,
    ExperimentRecord,
    ExperimentReport,
    ExperimentReportRow,
    report_experiment,
)
from numereng.features.scoring.metrics import DEFAULT_PAYOUT_TARGET_COL
from numereng.features.training.repo import resolve_metrics_path


def safe_report(*, root: Path, experiment_id: str) -> ExperimentReport | None:
    try:
        return report_experiment(
            store_root=root, experiment_id=experiment_id, metric=ar_types.PRIMARY_METRIC, limit=ar_types.REPORT_LIMIT
        )
    except ExperimentError:
        return None


def build_context(
    *, root: Path, experiment: ExperimentRecord, report: ExperimentReport | None, state: dict[str, object]
) -> dict[str, object]:
    budget_rounds = ar_types.as_int(experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY), default=0)
    consumed_rounds = ar_types.as_int(state.get("consumed_rounds"), default=0)
    remaining = max(0, budget_rounds - consumed_rounds) if budget_rounds > 0 else None
    configs = aggregate.load_config_cache(memory.configs_dir(experiment))
    journal_entries = memory.journal_all(experiment)
    recipe_groups = aggregate.aggregate_recipes(
        journal_entries, configs=configs, seed_path=boundary.seed_change_path(experiment)
    )
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    payout_target = DEFAULT_PAYOUT_TARGET_COL
    if isinstance(evaluation, dict) and isinstance(evaluation.get("payout_target"), str):
        payout_target = str(evaluation["payout_target"])
    assembled = {
        "objective": {
            "primary_metric": ar_types.PRIMARY_METRIC_FIELD,
            "tie_break": "bmc_mean",
            "sanity_checks": ["corr_mean", "mmc_mean", "cwmm_mean", "fnc_mean"],
            "scoring_stage": ar_types.SCORING_STAGE,
            # The scoring layer owns the payout frame; mirror it rather than keeping a shadow constant.
            "payout_target": payout_target,
        },
        "experiment": {
            "experiment_id": experiment.experiment_id,
            "name": experiment.name,
            "status": experiment.status,
            "hypothesis": experiment.hypothesis,
            "tags": list(experiment.tags),
            "champion_run_id": experiment.champion_run_id,
            "run_count": len(experiment.runs),
        },
        "budget": {
            "next_round_number": ar_types.as_int(state.get("next_round_number"), default=1),
            "total_rounds_completed": ar_types.as_int(state.get("total_rounds_completed"), default=0),
            "failed_rounds_counter": ar_types.as_int(state.get("failed_rounds_counter"), default=0),
            "budget_rounds": budget_rounds if budget_rounds > 0 else None,
            "consumed_rounds": consumed_rounds,
            "remaining_rounds": remaining,
        },
        "catalog": _catalog_context(experiment),
        "evaluation": evaluation if isinstance(evaluation, dict) else None,
        "recommendation": state.get("recommendation"),
        "champion_is_mechanical": True,
        "allowed_change_paths": list(boundary.program_allowed_paths(experiment)),
        "value_caps": {path: list(bounds) for path, bounds in boundary.program_value_caps(experiment).items()},
        "seed_path": boundary.seed_change_path(experiment),
        "champion": state.get("champion"),
        "believed_best": state.get("believed_best"),
        "recipe_leaderboard": _recipe_leaderboard(recipe_groups, configs),
        "rounds_since_new_believed_best": _rounds_since_new_believed_best(journal_entries, state),
        "coverage": _coverage(configs),
        "caps_binding": _caps_binding(experiment, configs, state),
        "observed_seed_noise": aggregate.observed_seed_noise(recipe_groups),
        "report": _report_context(report),
        "recent_journal": journal_entries[-ar_types.RECENT_JOURNAL_LIMIT :],
        "configs": _config_context(experiment, state=state),
        "last_round_memo": memory.latest_valid_working_memo(experiment, state),
        "working_memo": memory.latest_valid_working_memo(experiment, state),
        "experiment_notes": ar_types.read_text(
            memory.experiment_markdown_path(experiment), limit=ar_types.MAX_CONTEXT_CHARS
        ),
        "scout_digest": ar_types.read_text(memory.scout_digest_path(experiment), limit=ar_types.MAX_CONTEXT_CHARS),
        "scout_digest_updated_at": _scout_digest_updated_at(experiment),
        "last_error": ar_types.optional_str(state.get("last_error")),
    }
    return _apply_size_guard(assembled)


def _catalog_context(experiment: ExperimentRecord) -> dict[str, object]:
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    if not isinstance(evaluation, dict):
        return {}
    return {
        "feature_sets": evaluation.get("feature_sets") or [],
        "targets": evaluation.get("admitted_targets") or [],
        "target_horizons": evaluation.get("target_horizons") or {},
        "seed_path": boundary.seed_change_path(experiment),
        "max_seeds": ar_types.MAX_SEEDS_PER_ROUND,
        "frozen_paths": list(boundary.PROGRAM_FROZEN_PATHS),
    }


def _scout_digest_updated_at(experiment: ExperimentRecord) -> str | None:
    """UTC mtime of the scout digest so the model can tell a stale digest from a fresh one."""
    path = memory.scout_digest_path(experiment)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(mtime, tz=UTC).isoformat(timespec="seconds")


def _recipe_leaderboard(
    groups: list[aggregate.RecipeGroup], configs: dict[str, dict[str, object]]
) -> list[dict[str, object]]:
    """Top recipes by seed-trio mean — the harness-owned replacement for the model's seed ledger."""
    leaderboard: list[dict[str, object]] = []
    for group in groups[: ar_types.RECIPE_LEADERBOARD_LIMIT]:
        config = configs.get(group.representative_config)
        leaderboard.append(
            {
                "representative_config": group.representative_config,
                "params": _mutable_config_view(config) if config is not None else {},
                "seeds": list(group.seeds),
                "seed_count": group.count,
                "trio_mean": group.trio_mean,
                "trio_fnc_mean": group.trio_fnc_mean,
                "bmc_std": group.bmc_std,
                "per_seed": [
                    {"seed": row.get("seed"), "bmc": row.get("bmc"), "fnc": row.get("fnc")} for row in group.per_seed
                ],
                "run_ids": list(group.run_ids),
            }
        )
    return leaderboard


def _rounds_since_new_believed_best(entries: list[dict[str, object]], state: dict[str, object]) -> int:
    """Completed rounds since the believed-best last changed (resume-safe; derived, not stored)."""
    changed = state.get("believed_best_changed_round")
    if not isinstance(changed, int) or isinstance(changed, bool):
        return 0
    return sum(
        1
        for entry in entries
        if entry.get("status") == "completed" and ar_types.as_int(entry.get("round"), default=0) > changed
    )


def _coverage(configs: dict[str, dict[str, object]]) -> dict[str, object]:
    """Per allowed-path map of distinct values tried, cardinality-capped to stay bounded."""
    buckets: dict[str, list[object]] = {}
    for config in configs.values():
        for path, value in _flatten_dotted(_mutable_config_view(config)):
            buckets.setdefault(path, []).append(value)
    coverage: dict[str, object] = {}
    for path, values in sorted(buckets.items()):
        distinct = _distinct(values)
        if len(distinct) <= ar_types.COVERAGE_VALUE_LIMIT:
            coverage[path] = _sorted_values(distinct)
        elif all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in distinct):
            coverage[path] = {
                "min": min(distinct),
                "max": max(distinct),
                "count": len(distinct),
                "recent_samples": distinct[-ar_types.COVERAGE_VALUE_LIMIT :],
            }
        else:
            coverage[path] = {"count": len(distinct), "recent_samples": distinct[-ar_types.COVERAGE_VALUE_LIMIT :]}
    return coverage


def _caps_binding(
    experiment: ExperimentRecord, configs: dict[str, dict[str, object]], state: dict[str, object]
) -> list[dict[str, object]]:
    """Allowed paths where the believed-best config sits at a value_caps edge (optimum may lie beyond)."""
    believed = state.get("believed_best")
    config_name = believed.get("config") if isinstance(believed, dict) else None
    if not isinstance(config_name, str) or config_name not in configs:
        return []
    flat = dict(_flatten_dotted(_mutable_config_view(configs[config_name])))
    binding: list[dict[str, object]] = []
    for path, (lo, hi) in boundary.program_value_caps(experiment).items():
        value = flat.get(path)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if value <= lo:
            binding.append({"path": path, "value": value, "edge": "min", "cap": [lo, hi]})
        elif value >= hi:
            binding.append({"path": path, "value": value, "edge": "max", "cap": [lo, hi]})
    return binding


def _apply_size_guard(context: dict[str, object]) -> dict[str, object]:
    """Defensive backstop: trim the bulkiest discretionary term if the whole context blows past budget.

    Every term is bounded by construction; this only fires on a pathological config blowup, and records
    what it dropped so the trim is never silent (the documented run-killer was an 860 KB prompt).
    """
    if _json_len(context) <= ar_types.MAX_TOTAL_CONTEXT_CHARS:
        return context
    configs = context.get("configs")
    if isinstance(configs, list) and configs:
        kept = list(configs)
        while kept and _json_len(context) > ar_types.MAX_TOTAL_CONTEXT_CHARS:
            kept = kept[1:]
            context["configs"] = kept
        context["_trimmed"] = {"configs_kept": len(kept), "reason": "context_exceeded_max_total_chars"}
    return context


def _json_len(payload: object) -> int:
    return len(json.dumps(payload, default=str))


def _flatten_dotted(payload: dict[str, object], prefix: str = "") -> list[tuple[str, object]]:
    items: list[tuple[str, object]] = []
    for key, value in payload.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            items.extend(_flatten_dotted(value, path))
        else:
            items.append((path, value))
    return items


def _distinct(values: list[object]) -> list[object]:
    seen: set[str] = set()
    distinct: list[object] = []
    for value in values:
        marker = json.dumps(value, sort_keys=True, default=str)
        if marker not in seen:
            seen.add(marker)
            distinct.append(value)
    return distinct


def _sorted_values(values: list[object]) -> list[object]:
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        return sorted(values)
    return sorted(values, key=lambda value: json.dumps(value, sort_keys=True, default=str))


def _report_context(report: ExperimentReport | None) -> dict[str, object]:
    if report is None:
        return {"rows": []}
    return {
        "metric": report.metric,
        "total_runs": report.total_runs,
        "champion_run_id": report.champion_run_id,
        "rows": [asdict(row) for row in report.rows],
    }


def has_scored_primary_row(report: ExperimentReport | None) -> bool:
    return any(getattr(row, ar_types.PRIMARY_METRIC_FIELD) is not None for row in (report.rows if report else ()))


def row_for_run(report: ExperimentReport | None, run_id: str) -> ExperimentReportRow | None:
    for row in report.rows if report else ():
        if row.run_id == run_id:
            return row
    return None


BENCHMARK_CORR_METRIC = "bmc_last_200_eras.avg_corr_with_benchmark"


def load_run_metrics(*, root: Path, run_id: str) -> dict[str, object] | None:
    """Read a run's metrics.json once; callers dig it with ``metric_from_metrics``."""
    try:
        payload: object = json.loads(resolve_metrics_path(root / "runs" / run_id).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def metric_from_metrics(metrics: dict[str, object] | None, dotted: str) -> float | None:
    value = ar_types.get_dotted(metrics, dotted)
    return float(value) if isinstance(value, (int, float)) else None


def run_primary_metric_from_disk(*, root: Path, run_id: str) -> float | None:
    return metric_from_metrics(load_run_metrics(root=root, run_id=run_id), ar_types.PRIMARY_METRIC)


def run_fnc_mean_from_disk(*, root: Path, run_id: str) -> float | None:
    """Read fnc.mean from a run's metrics.json (the report row caps below top-N drop fnc)."""
    return metric_from_metrics(load_run_metrics(root=root, run_id=run_id), "fnc.mean")


def run_benchmark_corr_from_disk(*, root: Path, run_id: str) -> float | None:
    """Read the BMC200-window avg corr with the benchmark from a run's metrics.json.

    Rising values mean the model is converging on the meta-model, which BMC punishes;
    report rows do not carry this field, so it is a from-disk read only.
    """
    return metric_from_metrics(load_run_metrics(root=root, run_id=run_id), BENCHMARK_CORR_METRIC)


def _config_context(experiment: ExperimentRecord, *, state: dict[str, object]) -> list[dict[str, object]]:
    config_dir = memory.configs_dir(experiment)
    keep = _relevant_config_paths(sorted(config_dir.glob("*.json")), state=state)
    items: list[dict[str, object]] = []
    for path in sorted(keep, key=lambda path: path.name):
        try:
            items.append({"filename": path.name, "config": _mutable_config_view(load_training_config_json(path))})
        except Exception as exc:
            items.append({"filename": path.name, "error": str(exc)})
    return items


def _relevant_config_paths(paths: list[Path], *, state: dict[str, object]) -> set[Path]:
    keep: set[Path] = set()
    generated: list[Path] = []
    for path in paths:
        if boundary.is_generated_config(path.name):
            generated.append(path)
        else:
            keep.add(path)
    champion = state.get("champion")
    champion_config = champion.get("config") if isinstance(champion, dict) else None
    if isinstance(champion_config, str):
        keep.update(path for path in generated if path.name == champion_config)
    keep.update(sorted(generated, key=_config_suffix_num)[-ar_types.CONFIG_CONTEXT_RECENT :])
    return keep


def _config_suffix_num(path: Path) -> int:
    match = re.search(r"(\d+)", path.stem)
    return int(match.group(1)) if match else 0


def _mutable_config_view(payload: dict[str, object]) -> dict[str, object]:
    view: dict[str, object] = {}
    for path in ALLOWED_CHANGE_PATHS:
        dotted = path[:-2] if path.endswith(".*") else path
        value = ar_types.get_dotted(payload, dotted)
        if value is not None:
            _assign_view(view, dotted.split("."), value)
    return view


def _assign_view(payload: dict[str, object], parts: list[str], value: object) -> None:
    cursor = payload
    for part in parts[:-1]:
        child = cursor.setdefault(part, {})
        if not isinstance(child, dict):
            return
        cursor = child
    cursor[parts[-1]] = value
