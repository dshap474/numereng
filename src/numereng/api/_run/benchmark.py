"""API for validating supplied Unity benchmark predictions without training.

USAGE: score_benchmark(BenchmarkScoreRequest(output_dir="analysis/benchmark"))
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from numereng.features.scoring.benchmark import validate_unity_benchmark
from numereng.features.training.errors import TrainingError
from numereng.platform.errors import PackageError

# --------------------------------------------------------------------------- #
# Request and handler
# --------------------------------------------------------------------------- #


class BenchmarkScoreRequest(BaseModel):
    workspace_root: str = "."
    output_dir: str
    data_version: Literal["v6.0"] = "v6.0"
    split: Literal["train", "validation"] = "validation"
    dates: tuple[str, ...] = ()


def score_benchmark(
    request: BenchmarkScoreRequest, *, progress: Callable[[dict[str, object]], None] | None = None
) -> dict[str, object]:
    try:
        return validate_unity_benchmark(
            workspace=Path(request.workspace_root),
            output_dir=Path(request.output_dir),
            data_version=request.data_version,
            split=request.split,
            dates=request.dates,
            progress=progress,
        )
    except (ValueError, OSError, TrainingError) as exc:
        raise PackageError(str(exc)) from exc
