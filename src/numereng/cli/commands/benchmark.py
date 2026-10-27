"""Command-line benchmark scoring without training or external actions.

USAGE: numereng run score-benchmark --output-dir <fresh-directory> [--dates YYYY-MM-DD,...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from numereng.api._run.benchmark import BenchmarkScoreRequest, score_benchmark
from numereng.features.training.errors import TrainingError
from numereng.platform.errors import PackageError

# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #


def handle_benchmark_command(args: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="numereng run score-benchmark",
        description="Validate official Unity scores on supplied benchmark predictions; never trains a model.",
    )
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-version", choices=["v6.0"], default="v6.0")
    parser.add_argument("--split", choices=["train", "validation"], default="validation")
    parser.add_argument(
        "--dates", default="", help="Optional comma-separated complete dates for a bounded smoke validation"
    )
    try:
        parsed = parser.parse_args(args)
        request = BenchmarkScoreRequest(
            workspace_root=parsed.workspace,
            output_dir=parsed.output_dir,
            data_version=parsed.data_version,
            split=parsed.split,
            dates=tuple(x.strip() for x in parsed.dates.split(",") if x.strip()),
        )
        result = score_benchmark(request, progress=lambda event: print(json.dumps(event), file=sys.stderr, flush=True))
    except SystemExit as exc:
        return int(exc.code or 0)
    except (PackageError, TrainingError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0
