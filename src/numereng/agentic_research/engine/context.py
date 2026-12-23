"""Assemble bounded research context under the frozen evaluation target.

USAGE:
    report = safe_report(root=Path(".numereng"), experiment_id="my-experiment")
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

from numereng.agentic_research.engine import aggregate, boundary, memory
from numereng.agentic_research.engine import types as ar_types
from numereng.agentic_research.engine.boundary import ALLOWED_CHANGE_PATHS
from numereng.config.datasets import is_unity
from numereng.config.training import load_training_config_json
from numereng.features.experiments import (
    ExperimentError,
    ExperimentRecord,
    ExperimentReport,
    ExperimentReportRow,
    get_experiment,
    report_experiment,
)
from numereng.features.scoring.metrics import DEFAULT_PAYOUT_TARGET_COL, _target_metric_alias
from numereng.features.training.repo import resolve_metrics_path


def safe_report(*, root: Path, experiment_id: str) -> ExperimentReport | None:
    try:
        experiment = get_experiment(store_root=root, experiment_id=experiment_id)
        report = report_experiment(
            store_root=root, experiment_id=experiment_id, metric=primary_metric(experiment), limit=ar_types.REPORT_LIMIT
        )
        evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
        if primary_metric(experiment) == ar_types.PRIMARY_METRIC or (
            isinstance(evaluation, dict) and is_unity(str(evaluation.get("data_version", "")))
        ):
            return report
        rows = []
        for row in report.rows:
            metrics = load_run_metrics(root=root, run_id=row.run_id)
            values = {
                f"{name}_mean": common_target_metric(
                    root=root, run_id=row.run_id, experiment=experiment, metric=name, metrics=metrics
                )
                for name in ("corr", "fnc", "bmc", "bmc_last_200_eras", "mmc", "cwmm")
            }
            rows.append(replace(row, **values))
        return replace(report, rows=tuple(rows))
    except ExperimentError:
        return None


def build_context(
    *, root: Path, experiment: ExperimentRecord, report: ExperimentReport | None, state: dict[str, object]
) -> dict[str, object]:
    budget_rounds = ar_types.as_int(experiment.metadata.get(ar_types.BUDGET_ROUNDS_METADATA_KEY), default=0)
    consumed_rounds = ar_types.as_int(state.get("consumed_rounds"), default=0)
    remaining = max(0, budget_rounds - consumed_rounds) if budget_rounds > 0 else None
    pending = state.get("pending_round")
    current_round_reserved = isinstance(pending, dict) and pending.get("action") in ("baseline", "train")
    decision_mode = "train_or_finish" if current_round_reserved or remaining is None or remaining > 0 else "finish_only"
    configs = aggregate.load_config_cache(memory.configs_dir(experiment))
    journal_entries = memory.journal_all(experiment)
    recipe_groups = aggregate.aggregate_recipes(
        journal_entries,
        configs=configs,
        seed_path=boundary.seed_change_path(experiment),
        runs_dir=root / "runs",
        baseline=boundary.program_baseline_dispatch(experiment),
        objective=primary_metric(experiment),
        last_round=aggregate.progress_bound(state),
    )
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    payout_target = DEFAULT_PAYOUT_TARGET_COL
    if isinstance(evaluation, dict) and isinstance(evaluation.get("payout_target"), str):
        payout_target = str(evaluation["payout_target"])
    assembled = {
        "objective": {
            "primary_metric": primary_metric(experiment),
            "tie_break": boundary.contribution_metric_path("bmc", payout_target),
            "sanity_checks": ["corr_mean", "mmc_mean", "cwmm_mean", "fnc_mean"],
            "scoring_stage": ar_types.SCORING_STAGE,
            "payout_target": payout_target,
            "report_fields": "BMC/CORR/FNC/MMC fields use the frozen evaluation target; missing metrics stay null.",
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
            "current_round_reserved": current_round_reserved,
            "decision_mode": decision_mode,
        },
        "catalog": _catalog_context(experiment),
        "fixed_model": _fixed_model_context(experiment),
        "evaluation": _evaluation_context(evaluation),
        "recommendation": state.get("recommendation"),
        "champion_is_mechanical": True,
        "allowed_change_paths": list(boundary.program_allowed_paths(experiment)),
        "value_caps": {path: list(bounds) for path, bounds in boundary.program_value_caps(experiment).items()},
        "seed_path": boundary.seed_change_path(experiment),
        "champion": state.get("champion"),
        "recipe_leaderboard": _recipe_leaderboard(
            recipe_groups, configs, seed_path=boundary.seed_change_path(experiment)
        ),
        "coverage": _coverage(configs),
        "observed_seed_noise": aggregate.observed_seed_noise(recipe_groups),
        "report": _report_context(report),
        "recent_journal": journal_entries[-ar_types.RECENT_JOURNAL_LIMIT :],
        "configs": _config_context(experiment, state=state),
        "last_round_memo": memory.latest_valid_working_memo(experiment, state),
        "scout_digest": ar_types.read_text(memory.scout_digest_path(experiment), limit=ar_types.MAX_CONTEXT_CHARS),
        "scout_digest_updated_at": _scout_digest_updated_at(experiment),
        "last_error": ar_types.optional_str(state.get("last_error")),
    }
    if isinstance(evaluation, dict) and is_unity(str(evaluation.get("data_version", ""))):
        assembled["objective"] = {
            "primary_metric": primary_metric(experiment),
            "tie_break": "neutral_benchmark_contribution.mean"
            if primary_metric(experiment) == "neutral_benchmark_contribution_last_200_dates.mean"
            else None,
            "sanity_checks": [
                "ncorr_mean",
                "ncorr_sharpe",
                "neutral_benchmark_contribution_sharpe",
                "neutral_benchmark_contribution_max_drawdown",
                "nmmc_mean",
            ],
            "scoring_stage": ar_types.SCORING_STAGE,
            "payout_target": "target_jupiter_60",
            "report_fields": (
                "Local NBMC is neutral contribution against the public benchmark, not live NBMC or NMMC. "
                "NBMC200 requires 200 eligible dates in the frozen search partition. "
                "Follow the frozen primary metric; review full-period contribution, NCORR and drawdown. "
                "Missing metrics stay null; do not borrow holdout dates."
            ),
        }
        for row in assembled["recipe_leaderboard"]:
            row["metric_std"] = row.pop("bmc_std")
            for seed in row["per_seed"]:
                seed["metric"] = seed.pop("bmc")
    return _apply_size_guard(assembled)


def _fixed_model_context(experiment: ExperimentRecord) -> dict[str, object]:
    """Expose fixed model semantics once, separately from mutable recipe parameters, from the receipted baseline
    only once it is verified against its recorded identity (boundary.verified_baseline)."""
    verified = boundary.verified_baseline(experiment)
    if verified is None:
        return {}
    model = verified[1].get("model")
    if not isinstance(model, dict):
        return {}
    fields = ("type", "module_path", "x_groups", "data_needed", "baseline", "target_transform", "feature_cols")
    return {field: model[field] for field in fields if field in model}


def _catalog_context(experiment: ExperimentRecord) -> dict[str, object]:
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    if not isinstance(evaluation, dict):
        return {}
    return {
        "feature_sets": evaluation.get("feature_sets") or [],
        "targets": evaluation.get("admitted_targets") or [],
        "target_horizons": evaluation.get("target_horizons") or {},
        "target_exclusions": evaluation.get("target_exclusions") or [],
        "feature_exclusions": evaluation.get("feature_exclusions") or [],
        "seed_path": boundary.seed_change_path(experiment),
        "max_seeds": ar_types.MAX_SEEDS_PER_ROUND,
        "frozen_paths": list(boundary.PROGRAM_FROZEN_PATHS),
    }


def _evaluation_context(evaluation: object) -> dict[str, object] | None:
    if not isinstance(evaluation, dict):
        return None
    keys = (
        "primary_metric",
        "scoring_contract",
        "population_policy",
        "payout_target",
        "scoring_targets",
        "required_embargo_eras",
        "last_n_eras",
        "evaluation_eras",
        "dataset_variant",
        "data_version",
        "dataset_scope",
        "split_policy",
        "population_rows",
        "fingerprint",
        "benchmark",
        "benchmark_coverage",
    )
    return {key: evaluation.get(key) for key in keys}


def _scout_digest_updated_at(experiment: ExperimentRecord) -> str | None:
    """UTC mtime of the scout digest so the model can tell a stale digest from a fresh one."""
    path = memory.scout_digest_path(experiment)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(mtime, tz=UTC).isoformat(timespec="seconds")


def _recipe_leaderboard(
    groups: list[aggregate.RecipeGroup], configs: dict[str, dict[str, object]], *, seed_path: str | None = None
) -> list[dict[str, object]]:
    """Top recipes by seed-trio mean — the harness-owned replacement for the model's seed ledger.

    A group's metrics are the journal's; its parameter view is shown only from an image that keys to the group's
    recipe (aggregate.recipe_key) and carries the representative row's seed (aggregate.config_seed). Otherwise the
    file was edited after training: the view is omitted (`params` null) and the filename labelled `historical`
    (`representative_config_status`). A matching view is `trained` only when the representative row's recipe came
    from evidence independent of that file (aggregate provenance `run` or `recorded`); a legacy row keyed from the
    file itself compares the file with itself, so its view is `unverified`. Before repair-29 a two-epoch baseline
    edited to nine epochs was shown as nine epochs beside the two-epoch run's metric; before repair-30 a file-only
    historical row was labelled trained."""
    leaderboard: list[dict[str, object]] = []
    for group in groups[: ar_types.RECIPE_LEADERBOARD_LIMIT]:
        config = configs.get(group.representative_config)
        representative = max(group.per_seed, key=lambda row: float(row["bmc"]))  # type: ignore[arg-type]
        verified = (
            config is not None
            and aggregate.recipe_key(config, seed_path=seed_path) == group.recipe_key
            and aggregate.config_seed(config, seed_path=seed_path) == representative.get("seed")
        )
        status = "historical"
        if verified:
            status = "unverified" if representative.get("provenance") == aggregate.PROVENANCE_FILE else "trained"
        leaderboard.append(
            {
                "representative_config": group.representative_config,
                "representative_config_status": status,
                "params": _mutable_config_view(config) if verified and config is not None else None,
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
    """The finite number at `dotted` (ar_types.optional_float, the one number rule: a Boolean, non-finite or
    unrepresentable value is none; before repair-32 `true` read as 1.0), else None."""
    return ar_types.optional_float(ar_types.get_dotted(metrics, dotted))


def primary_metric(experiment: ExperimentRecord) -> str:
    """Read the frozen objective; retain the default for historical research."""
    return metadata_primary_metric(experiment.metadata)


def metadata_primary_metric(metadata: dict[str, object]) -> str:
    """The frozen objective of an experiment's manifest metadata (primary_metric's rule, for a reader holding only the
    manifest: the dashboard's release check takes the objective from here, never from the result it checks)."""
    evaluation = metadata.get(ar_types.EVALUATION_METADATA_KEY)
    metric = evaluation.get("primary_metric") if isinstance(evaluation, dict) else None
    return metric if isinstance(metric, str) else ar_types.PRIMARY_METRIC


def event_diagnostics(
    *, root: Path, experiment: ExperimentRecord, run_id: str, metrics: dict[str, object]
) -> tuple[float | None, float | None]:
    """(FNC, benchmark correlation) the round driver derives from a run's scoring event: the target-specific FNC
    (common_target_metric) and the objective's `avg_corr_with_benchmark`. Shared by the driver and the recovery of a
    completed outcome (recovery.verify_completed_outcome), so a restored diagnostic is held to the event it came
    from."""
    objective = primary_metric(experiment)
    return (
        common_target_metric(root=root, run_id=run_id, experiment=experiment, metric="fnc", metrics=metrics),
        metric_from_metrics(metrics, objective.removesuffix(".mean") + ".avg_corr_with_benchmark"),
    )


def common_target_metric(
    *, root: Path, run_id: str, experiment: ExperimentRecord, metric: str, metrics: dict[str, object] | None
) -> float | None:
    """Read target-specific diagnostics without falling back to another training target."""
    evaluation = experiment.metadata.get(ar_types.EVALUATION_METADATA_KEY)
    if isinstance(evaluation, dict) and is_unity(str(evaluation.get("data_version", ""))):
        return (
            metric_from_metrics(metrics, f"{metric}.mean")
            if metric
            in {"ncorr", "nmmc", "neutral_benchmark_contribution", "neutral_benchmark_contribution_last_200_dates"}
            else None
        )
    if not isinstance(evaluation, dict) or primary_metric(experiment) == ar_types.PRIMARY_METRIC:
        return metric_from_metrics(metrics, f"{metric}.mean")
    target = str(evaluation["payout_target"])
    if metric in ("bmc", "bmc_last_200_eras", "mmc"):
        path = boundary.contribution_metric_path(metric, target)
    elif metric in ("corr", "fnc"):
        try:
            manifest = json.loads((root / "runs" / run_id / "run.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        native = ar_types.get_dotted(manifest, "data.target_col")
        if not isinstance(native, str):
            return None
        suffix = "" if native == target else f"_{_target_metric_alias(target)}"
        path = f"{metric}{suffix}.mean"
    else:
        # CWMM is not computed for non-payout targets by the scorer.
        return None
    return metric_from_metrics(metrics, path)


def run_primary_metric_from_disk(
    *, root: Path, run_id: str, experiment: ExperimentRecord | None = None
) -> float | None:
    metric = primary_metric(experiment) if experiment is not None else ar_types.PRIMARY_METRIC
    return metric_from_metrics(load_run_metrics(root=root, run_id=run_id), metric)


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
