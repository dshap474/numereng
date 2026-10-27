"""Bounded, ordered Parquet reads and strict dated-ticker alignment.

USAGE: reader = DatedReader((path,), ("prediction",)); frame = reader.get("2026-01-02")
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from numereng.features.training.errors import TrainingDataError

# --------------------------------------------------------------------------- #
# Identity and alignment
# --------------------------------------------------------------------------- #

KEYS = ["date", "numerai_ticker"]


def dated_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Restore identity columns and reject ambiguous rows before any join."""
    if any(key not in frame.columns and key in frame.index.names for key in KEYS):
        frame = frame.reset_index()
    if any(key not in frame.columns for key in KEYS):
        raise TrainingDataError("unity_identity_columns_missing")
    if frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise TrainingDataError("unity_identity_null_or_duplicate")
    return frame.set_index(KEYS)


def attach_dated_columns(
    predictions: pd.DataFrame,
    source: pd.DataFrame,
    columns: Sequence[str],
    *,
    min_overlap_ratio: float = 1.0,
) -> pd.DataFrame:
    """Join requested columns on both keys, preserving prediction row order."""
    left, right = dated_index(predictions), dated_index(source)
    present = left.index.isin(right.index)
    if not present.any() or float(present.mean()) < min_overlap_ratio:
        raise TrainingDataError("unity_dated_join_insufficient_coverage")
    left = left.loc[present].drop(columns=list(columns), errors="ignore")
    block = right.loc[left.index, list(columns)]
    return pd.concat([left, block], axis=1).reset_index()


# --------------------------------------------------------------------------- #
# Date streaming
# --------------------------------------------------------------------------- #


def iter_dates(paths: Sequence[Path], columns: Sequence[str]) -> Iterator[tuple[str, pd.DataFrame]]:
    """Decode at most one Arrow batch plus one date; reject unsorted sources."""
    requested = list(dict.fromkeys([*KEYS, *columns]))
    previous: str | None = None
    pending: pd.DataFrame | None = None
    for path in paths:
        parquet = pq.ParquetFile(path)
        missing = set(requested) - set(parquet.schema_arrow.names)
        if missing:
            raise TrainingDataError(f"unity_columns_missing:{path.name}:{','.join(sorted(missing))}")
        for batch in parquet.iter_batches(batch_size=32768, columns=requested, use_threads=False):
            frame = batch.to_pandas()
            if frame[KEYS].isna().any().any():
                raise TrainingDataError("unity_identity_null")
            if not frame["date"].is_monotonic_increasing:
                raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
            if pending is not None:
                frame = pd.concat([pending, frame], ignore_index=True)
                if not frame["date"].is_monotonic_increasing:
                    raise TrainingDataError(f"unity_dates_not_sorted:{path.name}")
            dates = frame["date"].to_numpy()
            starts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1]
            for start, stop in zip(starts[:-1], starts[1:], strict=True):
                group = frame.iloc[start:stop].copy()
                date = str(group["date"].iloc[0])
                if previous is not None and date <= previous:
                    raise TrainingDataError("unity_dates_overlap_or_unsorted")
                dated_index(group)
                yield date, group
                previous = date
            pending = frame.iloc[starts[-1] :].copy()
    if pending is not None and not pending.empty:
        date = str(pending["date"].iloc[0])
        if previous is not None and date <= previous:
            raise TrainingDataError("unity_dates_overlap_or_unsorted")
        dated_index(pending)
        yield date, pending


class DatedReader:
    """Advance a sorted sidecar stream alongside increasing prediction dates."""

    def __init__(self, paths: Sequence[Path], columns: Sequence[str]) -> None:
        self.iterator = iter_dates(paths, columns)
        self.current: tuple[str, pd.DataFrame] | None = next(self.iterator, None)

    def get(self, date: str) -> pd.DataFrame | None:
        while self.current is not None and self.current[0] < date:
            self.current = next(self.iterator, None)
        return self.current[1] if self.current is not None and self.current[0] == date else None
