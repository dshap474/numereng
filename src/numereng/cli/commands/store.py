"""Store command handlers."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from numereng import api
from numereng.cli.common import _parse_simple_options, _validation_error_message
from numereng.cli.usage import USAGE
from numereng.platform.errors import PackageError


def _parse_output_format(value: str) -> tuple[str | None, str | None]:
    if value not in {"table", "json"}:
        return None, "invalid value for --format: expected table|json"
    return value, None


def handle_store_command(args: Sequence[str]) -> int:
    if not args:
        print(USAGE)
        return 0

    if args[0] in {"-h", "--help"}:
        print(USAGE)
        return 0

    if args[0] == "init":
        values, _, parse_error = _parse_simple_options(
            args[1:],
            value_flags={"--workspace"},
        )
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            init_payload = api.store_init(api.StoreInitRequest(workspace_root=values.get("--workspace", ".")))
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(init_payload.model_dump_json())
        return 0

    if args[0] == "index":
        values, _, parse_error = _parse_simple_options(
            args[1:],
            value_flags={"--run-id", "--workspace"},
        )
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2

        run_id = values.get("--run-id")
        if run_id is None:
            print("missing required argument: --run-id", file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2

        try:
            index_payload = api.store_index_run(
                api.StoreIndexRequest(
                    run_id=run_id,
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
        print(index_payload.model_dump_json())
        return 0

    if args[0] == "index-experiments":
        values, _, parse_error = _parse_simple_options(args[1:], value_flags={"--workspace"})
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            indexed = api.store_index_experiments(
                api.StoreIndexExperimentsRequest(workspace_root=values.get("--workspace", "."))
            )
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(indexed.model_dump_json())
        return 0

    if args[0] == "delete-runs":
        allow_shared = "--allow-shared" in args
        parsed, parse_error = _parse_prune_predictions_options([arg for arg in args[1:] if arg != "--allow-shared"])
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is None and parsed["all"]:
            parse_error = "delete-runs does not support --all"
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            deleted = api.store_delete_runs(
                api.StoreDeleteRunsRequest(
                    workspace_root=str(parsed["workspace"]),
                    run_ids=list(parsed["run_ids"]),
                    experiment_id=parsed["experiment_id"],
                    apply=bool(parsed["apply"]),
                    allow_shared=allow_shared,
                )
            )
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(deleted.model_dump_json(indent=2))
        return 1 if deleted.blocked and not deleted.dry_run else 0

    if args[0] == "rebuild":
        values, _, parse_error = _parse_simple_options(
            args[1:],
            value_flags={"--workspace"},
        )
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            rebuild_payload = api.store_rebuild(api.StoreRebuildRequest(workspace_root=values.get("--workspace", ".")))
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(rebuild_payload.model_dump_json())
        return 0

    if args[0] == "doctor":
        values, toggles, parse_error = _parse_simple_options(
            args[1:],
            value_flags={"--workspace"},
            bool_flags={"--fix-strays"},
        )
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            doctor_payload = api.store_doctor(
                api.StoreDoctorRequest(
                    workspace_root=values.get("--workspace", "."),
                    fix_strays="--fix-strays" in toggles,
                )
            )
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(doctor_payload.model_dump_json())
        return 0

    if args[0] == "backfill-run-execution":
        values, toggles, parse_error = _parse_simple_options(
            args[1:],
            value_flags={"--run-id", "--workspace"},
            bool_flags={"--all"},
        )
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            payload = api.store_backfill_run_execution(
                api.StoreRunExecutionBackfillRequest(
                    workspace_root=values.get("--workspace", "."),
                    run_id=values.get("--run-id"),
                    all="--all" in toggles,
                )
            )
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(payload.model_dump_json())
        return 0

    if args[0] == "repair-run-lifecycles":
        values, toggles, parse_error = _parse_simple_options(
            args[1:],
            value_flags={"--run-id", "--workspace"},
            bool_flags={"--all"},
        )
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            payload = api.store_repair_run_lifecycles(
                api.StoreRunLifecycleRepairRequest(
                    workspace_root=values.get("--workspace", "."),
                    run_id=values.get("--run-id"),
                    active_only="--all" not in toggles,
                )
            )
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(payload.model_dump_json())
        return 0

    if args[0] == "materialize-viz-artifacts":
        values, toggles, parse_error = _parse_simple_options(
            args[1:],
            value_flags={"--workspace", "--kind", "--run-id", "--experiment-id"},
            bool_flags={"--all"},
        )
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        if values.get("--kind") is None:
            print("missing required argument: --kind", file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            payload = api.store_materialize_viz_artifacts(
                api.StoreMaterializeVizArtifactsRequest(
                    workspace_root=values.get("--workspace", "."),
                    kind=values["--kind"],
                    run_id=values.get("--run-id"),
                    experiment_id=values.get("--experiment-id"),
                    all="--all" in toggles,
                )
            )
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(payload.model_dump_json())
        return 0

    if args[0] == "prune-predictions":
        parsed, parse_error = _parse_prune_predictions_options(args[1:])
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            payload = api.store_prune_predictions(
                api.StorePrunePredictionsRequest(
                    workspace_root=str(parsed["workspace"]),
                    run_ids=list(parsed["run_ids"]),
                    experiment_id=parsed["experiment_id"],
                    all=bool(parsed["all"]),
                    apply=bool(parsed["apply"]),
                )
            )
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_prune_predictions(payload, output_format=str(parsed["format"]))
        return 0

    if args[0] == "publish-unity-eval":
        parsed, parse_error = _parse_publish_unity_eval_options(args[1:])
        if parse_error == "__help__":
            print(USAGE)
            return 0
        if parse_error is not None:
            print(parse_error, file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        try:
            payload = api.store_publish_unity_eval(
                api.StorePublishUnityEvalRequest(
                    workspace_root=str(parsed["workspace"]),
                    experiment_id=str(parsed["experiment_id"]),
                    comparison_dir=str(parsed["comparison_dir"]),
                    include_cols=list(parsed["include_cols"]),
                    exclude_prefixes=list(parsed["exclude_prefixes"]),
                    rename_map=dict(parsed["rename_map"]),
                    normalize_seed_suffix=bool(parsed["normalize_seed_suffix"]),
                    model_type=str(parsed["model_type"]),
                    target_col=parsed["target_col"],
                    feature_set=str(parsed["feature_set"]),
                    created_at=parsed["created_at"],
                    min_dates=int(parsed["min_dates"]),
                    evaluation_partition=parsed["evaluation_partition"],
                    dry_run=bool(parsed["dry_run"]),
                )
            )
        except ValidationError as exc:
            print(_validation_error_message(exc), file=sys.stderr)
            print(USAGE, file=sys.stderr)
            return 2
        except PackageError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _print_publish_unity_eval(payload, output_format=str(parsed["format"]))
        return 0

    print(f"unknown arguments: store {' '.join(args)}", file=sys.stderr)
    print(USAGE, file=sys.stderr)
    return 2


def _parse_prune_predictions_options(argv: Sequence[str]) -> tuple[dict[str, Any], str | None]:
    parsed: dict[str, Any] = {
        "workspace": ".",
        "run_ids": [],
        "experiment_id": None,
        "all": False,
        "apply": False,
        "format": "table",
    }
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg in {"-h", "--help"}:
            return parsed, "__help__"
        if arg == "--apply":
            parsed["apply"] = True
            idx += 1
            continue
        if arg == "--all":
            parsed["all"] = True
            idx += 1
            continue
        if arg in {"--run-id", "--experiment-id", "--workspace", "--format"}:
            if idx + 1 >= len(argv):
                return parsed, f"missing value for {arg}"
            value = argv[idx + 1]
            if arg == "--run-id":
                parsed["run_ids"].append(value)
            elif arg == "--experiment-id":
                parsed["experiment_id"] = value
            elif arg == "--workspace":
                parsed["workspace"] = value
            else:
                output_format, format_error = _parse_output_format(value)
                if format_error is not None or output_format is None:
                    return parsed, format_error or "invalid value for --format"
                parsed["format"] = output_format
            idx += 2
            continue
        return parsed, f"unknown arguments: {arg}"

    scope_flags = int(bool(parsed["run_ids"])) + int(parsed["experiment_id"] is not None) + int(bool(parsed["all"]))
    if scope_flags != 1:
        return parsed, "exactly one of --run-id, --experiment-id, or --all is required"
    return parsed, None


def _print_prune_predictions(payload: api.StorePrunePredictionsResponse, *, output_format: str) -> None:
    if output_format == "json":
        print(payload.model_dump_json())
        return

    mode = "dry-run" if payload.dry_run else "apply"
    print(
        f"{mode}: candidates={payload.candidate_count} pruned={payload.pruned_count} "
        f"excluded={payload.excluded_count} reclaimable_bytes={payload.reclaimable_bytes} "
        f"reclaimed_bytes={payload.reclaimed_bytes}"
    )
    if payload.pruned:
        label = "would-prune" if payload.dry_run else "pruned"
        print(f"{label}:")
        print(f"{'run_id':<14} {'bytes':>12} predictions_dir")
        for item in payload.pruned:
            print(f"{item.run_id:<14} {item.bytes:>12} {item.predictions_dir}")
    if payload.excluded:
        print("excluded:")
        print(f"{'run_id':<14} reason")
        for item in payload.excluded:
            print(f"{item.run_id:<14} {item.reason}")


def _parse_publish_unity_eval_options(argv: Sequence[str]) -> tuple[dict[str, Any], str | None]:
    parsed: dict[str, Any] = {
        "workspace": ".",
        "experiment_id": None,
        "comparison_dir": None,
        "include_cols": [],
        "exclude_prefixes": [],
        "rename_map": {},
        "normalize_seed_suffix": True,
        "model_type": "UnityEvaluation",
        "target_col": None,
        "feature_set": "all",
        "created_at": None,
        "min_dates": 500,
        "evaluation_partition": None,
        "dry_run": False,
        "format": "table",
    }
    value_flags = {
        "--experiment-id",
        "--comparison-dir",
        "--include-cols",
        "--exclude-prefixes",
        "--rename",
        "--model-type",
        "--target-col",
        "--feature-set",
        "--created-at",
        "--min-dates",
        "--evaluation-partition",
        "--workspace",
        "--format",
    }
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg in {"-h", "--help"}:
            return parsed, "__help__"
        if arg == "--dry-run":
            parsed["dry_run"] = True
            idx += 1
            continue
        if arg == "--no-normalize-seed-suffix":
            parsed["normalize_seed_suffix"] = False
            idx += 1
            continue
        if arg in value_flags:
            if idx + 1 >= len(argv):
                return parsed, f"missing value for {arg}"
            value = argv[idx + 1]
            if arg == "--experiment-id":
                parsed["experiment_id"] = value
            elif arg == "--comparison-dir":
                parsed["comparison_dir"] = value
            elif arg == "--include-cols":
                parsed["include_cols"].extend(part.strip() for part in value.split(",") if part.strip())
            elif arg == "--exclude-prefixes":
                parsed["exclude_prefixes"].extend(part.strip() for part in value.split(",") if part.strip())
            elif arg == "--rename":
                if "=" not in value:
                    return parsed, "invalid value for --rename: expected src=dst"
                src, dst = value.split("=", 1)
                if not src.strip() or not dst.strip():
                    return parsed, "invalid value for --rename: expected non-empty src=dst"
                parsed["rename_map"][src.strip()] = dst.strip()
            elif arg == "--model-type":
                parsed["model_type"] = value
            elif arg == "--target-col":
                parsed["target_col"] = value
            elif arg == "--feature-set":
                parsed["feature_set"] = value
            elif arg == "--created-at":
                parsed["created_at"] = value
            elif arg == "--min-dates":
                try:
                    parsed["min_dates"] = int(value)
                except ValueError:
                    return parsed, "invalid value for --min-dates: expected integer"
            elif arg == "--evaluation-partition":
                parsed["evaluation_partition"] = value
            elif arg == "--workspace":
                parsed["workspace"] = value
            else:
                output_format, format_error = _parse_output_format(value)
                if format_error is not None or output_format is None:
                    return parsed, format_error or "invalid value for --format"
                parsed["format"] = output_format
            idx += 2
            continue
        return parsed, f"unknown arguments: {arg}"

    if not parsed["experiment_id"]:
        return parsed, "missing required argument: --experiment-id"
    if not parsed["comparison_dir"]:
        return parsed, "missing required argument: --comparison-dir"
    return parsed, None


def _print_publish_unity_eval(payload: api.StorePublishUnityEvalResponse, *, output_format: str) -> None:
    if output_format == "json":
        print(payload.model_dump_json())
        return

    mode = "dry-run" if payload.dry_run else "published"
    print(
        f"{mode}: experiment={payload.experiment_id} created={payload.published_count} "
        f"updated={payload.updated_count} experiment_runs_total={payload.experiment_runs_total}"
    )
    if payload.runs:
        print(f"{'run_id':<14} {'action':<14} {'nbmc200':>9} {'churn200':>9} {'dates':>6} run_name")
        for item in payload.runs:
            nbmc = f"{item.nbmc_last_200_mean:.5f}" if item.nbmc_last_200_mean is not None else "n/a"
            churn = f"{item.neutral_churn_last_200_mean:.4f}" if item.neutral_churn_last_200_mean is not None else "n/a"
            print(f"{item.run_id:<14} {item.action:<14} {nbmc:>9} {churn:>9} {item.n_dates:>6} {item.run_name}")


__all__ = ["handle_store_command"]
