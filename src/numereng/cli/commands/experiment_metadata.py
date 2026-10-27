"""Experiment metadata creation and version-aware terminal tables.

USAGE: _print_experiment_report_table(response)
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from pydantic import ValidationError

from numereng import api
from numereng.cli.common import _parse_experiment_status_value, _parse_simple_options, _validation_error_message
from numereng.cli.usage import USAGE
from numereng.platform.errors import PackageError

# --------------------------------------------------------------------------- #
# Metadata and report formatting
# --------------------------------------------------------------------------- #


def _parse_experiment_output_format(value: str) -> tuple[str | None, str | None]:
    if value not in {"table", "json"}:
        return None, "invalid value for --format: expected table|json"
    return value, None


def _parse_optional_int(value: str | None, flag: str) -> tuple[int | None, str | None]:
    if value is None:
        return None, None
    try:
        return int(value), None
    except ValueError:
        return None, f"invalid integer for {flag}: {value}"


def _print_experiment_list_table(payload: api.ExperimentListResponse) -> None:
    if not payload.experiments:
        print("No experiments found")
        return

    header = f"{'ID':<32} {'Status':<10} {'Runs':<5} {'Champion':<12} {'Updated'}"
    print(header)
    print("-" * len(header))
    for item in payload.experiments:
        champion = item.champion_run_id or "-"
        print(f"{item.experiment_id:<32} {item.status:<10} {len(item.runs):<5} {champion:<12} {item.updated_at}")


def _print_experiment_details_table(payload: api.ExperimentResponse) -> None:
    print(f"experiment_id: {payload.experiment_id}")
    print(f"name: {payload.name}")
    print(f"status: {payload.status}")
    print(f"hypothesis: {payload.hypothesis or 'n/a'}")
    print(f"tags: {', '.join(payload.tags) if payload.tags else 'none'}")
    print(f"created_at: {payload.created_at}")
    print(f"updated_at: {payload.updated_at}")
    print(f"champion_run_id: {payload.champion_run_id or 'none'}")
    print(f"runs: {len(payload.runs)}")
    for run_id in payload.runs:
        print(f"  - {run_id}")


def _print_experiment_report_table(payload: api.ExperimentReportResponse) -> None:
    if not payload.rows:
        print("No experiment runs found")
        return

    print(
        f"experiment={payload.experiment_id} metric={payload.metric} "
        f"total_runs={payload.total_runs} champion={payload.champion_run_id or 'none'}"
    )
    if any(row.scoring_contract == "classic-unity-v1" for row in payload.rows):
        print(
            f"{'Run ID':<14} {'Metric':>10} {'Local NBMC':>12} {'NBMC200':>10} "
            f"{'NCORR':>10} {'NMMC':>10} {'Champion':>9} {'Evaluation':>13}"
        )
        for row in payload.rows:
            values = [
                row.metric_value,
                row.neutral_benchmark_contribution_mean,
                row.neutral_benchmark_contribution_last_200_dates_mean,
                row.ncorr_mean,
                row.nmmc_mean,
            ]
            rendered = ["n/a" if value is None else f"{value:.6f}" for value in values]
            print(
                f"{row.run_id:<14} "
                + " ".join(f"{value:>12}" for value in rendered)
                + f" {'yes' if row.is_champion else 'no':>9} {row.evaluation_kind:>13}"
            )
        return
    header = (
        f"{'Run ID':<14} {'Metric':>10} {'CORR':>10} {'MMC':>10} {'CWMM':>10} "
        f"{'BMC':>10} {'BMC200':>10} {'Champion':>9} {'Evaluation':>13}"
    )
    print(header)
    print("-" * len(header))
    for row in payload.rows:
        metric_value = "n/a" if row.metric_value is None else f"{row.metric_value:.6f}"
        corr_mean = "n/a" if row.corr_mean is None else f"{row.corr_mean:.6f}"
        mmc_mean = "n/a" if row.mmc_mean is None else f"{row.mmc_mean:.6f}"
        cwmm_mean = "n/a" if row.cwmm_mean is None else f"{row.cwmm_mean:.6f}"
        bmc_mean = "n/a" if row.bmc_mean is None else f"{row.bmc_mean:.6f}"
        bmc_200_mean = "n/a" if row.bmc_last_200_eras_mean is None else f"{row.bmc_last_200_eras_mean:.6f}"
        champion = "yes" if row.is_champion else "no"
        print(
            f"{row.run_id:<14} {metric_value:>10} {corr_mean:>10} {mmc_mean:>10} "
            f"{cwmm_mean:>10} {bmc_mean:>10} {bmc_200_mean:>10} {champion:>9} {row.evaluation_kind:>13}"
        )


def _print_experiment_run_plan_table(payload: api.ExperimentRunPlanResponse) -> None:
    print(f"experiment_id: {payload.experiment_id}")
    print(f"phase: {payload.phase}")
    print(f"window: {payload.window.start_index}..{payload.window.end_index} of {payload.window.total_rows}")
    print(f"score_stage: {payload.requested_score_stage}")
    print(f"last_completed_row_index: {payload.last_completed_row_index or 'none'}")
    print(f"current_index: {payload.current_index or 'none'}")
    print(f"current_round: {payload.current_round or 'none'}")
    print(f"current_config_path: {payload.current_config_path or 'none'}")
    print(f"current_run_id: {payload.current_run_id or 'none'}")
    print(f"supervisor_pid: {payload.supervisor_pid or 'none'}")
    print(f"failure_classifier: {payload.failure_classifier or 'none'}")
    print(f"terminal_error: {payload.terminal_error or 'none'}")
    print(f"state_path: {payload.state_path}")


# --------------------------------------------------------------------------- #
# Metadata creation entry point
# --------------------------------------------------------------------------- #


def _handle_experiment_create(args: Sequence[str]) -> int:
    values, toggles, parse_error = _parse_simple_options(
        args,
        value_flags={
            "--id",
            "--name",
            "--hypothesis",
            "--tags",
            "--workspace",
            "--holdout-n-eras",
            "--holdout-era-gap",
        },
    )
    if parse_error == "__help__":
        print(USAGE)
        return 0
    if parse_error is not None:
        print(parse_error, file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    experiment_id = values.get("--id")
    if experiment_id is None:
        print("missing required argument: --id", file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    tags = [item.strip() for item in values.get("--tags", "").split(",") if item.strip()]
    holdout_n_eras, holdout_error = _parse_optional_int(values.get("--holdout-n-eras"), "--holdout-n-eras")
    if holdout_error is not None:
        print(holdout_error, file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    holdout_era_gap, gap_error = _parse_optional_int(values.get("--holdout-era-gap"), "--holdout-era-gap")
    if gap_error is not None:
        print(gap_error, file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    try:
        create_payload = api.experiment_create(
            api.ExperimentCreateRequest(
                experiment_id=experiment_id,
                name=values.get("--name"),
                hypothesis=values.get("--hypothesis"),
                tags=tags,
                holdout_n_eras=holdout_n_eras,
                holdout_era_gap=holdout_era_gap if holdout_era_gap is not None else 0,
                workspace_root=values.get("--workspace", "."),
            )
        )
    except ValidationError as exc:
        print(_validation_error_message(exc), file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    except PackageError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(create_payload.model_dump_json())
    return 0


def _handle_experiment_list(args: Sequence[str]) -> int:
    values, toggles, parse_error = _parse_simple_options(
        args,
        value_flags={"--status", "--format", "--workspace"},
    )
    if parse_error == "__help__":
        print(USAGE)
        return 0
    if parse_error is not None:
        print(parse_error, file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    output_format = "table"
    if "--format" in values:
        parsed_format, format_err = _parse_experiment_output_format(values["--format"])
        if format_err is not None or parsed_format is None:
            print(format_err or "invalid value for --format", file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        output_format = parsed_format
    status: api.ExperimentStatus | None = None
    if "--status" in values:
        parsed_status, status_err = _parse_experiment_status_value(values["--status"])
        if status_err is not None or parsed_status is None:
            print(status_err or "invalid value for --status", file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        status = parsed_status
    try:
        list_payload = api.experiment_list(
            api.ExperimentListRequest(
                status=status,
                workspace_root=values.get("--workspace", "."),
            )
        )
    except ValidationError as exc:
        print(_validation_error_message(exc), file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    except PackageError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if output_format == "json":
        print(list_payload.model_dump_json())
    else:
        _print_experiment_list_table(list_payload)
    return 0
