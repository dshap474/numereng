"""Complete-date research populations for Unity neutral scoring.

USAGE: population, coverage = filter_unity_benchmark_dates(frame, paths=paths, column=column)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from numereng.features.scoring.dated import DatedReader, dated_index
from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Full-date identity
# --------------------------------------------------------------------------- #


def filter_unity_benchmark_dates(
    frame: pd.DataFrame, *, paths: Sequence[Path], column: str
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Exclude uncovered dates, but reject partially covered or nonfinite dates."""
    dated_index(frame)
    reader = DatedReader(paths, (column,))
    kept: list[str] = []
    excluded: list[str] = []
    for date, group in frame.groupby("date", sort=True):
        date = str(date)
        benchmark = reader.get(date)
        if benchmark is None:
            excluded.append(date)
            continue
        left, right = dated_index(group), dated_index(benchmark)
        if len(left) != len(right) or not left.index.isin(right.index).all():
            raise TrainingDataError(f"unity_benchmark_dated_universe_mismatch:{date}")
        if not np.isfinite(right[column].to_numpy(dtype=float)).all():
            raise TrainingDataError(f"unity_benchmark_nonfinite:{date}")
        kept.append(date)
    population = frame.loc[frame["date"].astype(str).isin(kept)]
    return population, {
        "policy": "complete_dates_with_finite_benchmark",
        "label_population_rows": len(frame),
        "eligible_rows": len(population),
        "excluded_rows": len(frame) - len(population),
        "excluded_eras": excluded,
    }
