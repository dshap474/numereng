"""Exact Unity scoring error contracts (type and full message) for invalid inputs.

Workload: lead sidecar-only date 2024-01-05, scored dates 2024-01-12 (train),
2024-01-19 and 2024-01-26 (validation); benchmark and meta model on every scored date.

USAGE: uv run pytest tests/invariants/unity_scoring/test_error_contracts.py -q
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numereng.features.holdout import EraFilter, HoldoutError
from numereng.features.training.errors import TrainingDataError

from ._synth import BENCHMARK_COL, JUPITER60, META_COL, UnityData, UnitySpec, read_frame, rewrite_frame
from .conftest import score

# --------------------------------------------------------------------------- #
# Fixture and mutation helpers
# --------------------------------------------------------------------------- #

SPEC = UnitySpec(seed=51, n_dates=3, rows=320, meta=True, lead_dates=1, validation_from=2)
D2 = "2024-01-19"


def _edit(path: Path, change: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    rewrite_frame(path, change(read_frame(path)))


def _on_date(column: str, value: object, *, first_only: bool = False) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def change(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        rows = frame.index[frame["date"] == D2]
        frame.loc[rows[:1] if first_only else rows, column] = value
        return frame

    return change


def _drop_first_row_of_d2(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(index=frame.index[frame["date"] == D2][:1])


def _drop_d2(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["date"] != D2]


def _all_but_one_label(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    rows = frame.index[frame["date"] == D2]
    frame.loc[rows[1:], JUPITER60] = np.nan
    return frame


def _v(data: UnityData, name: str) -> Path:
    return data.version_root / name


MUTATIONS: dict[str, tuple[Callable[[UnityData], None], dict[str, object], str]] = {
    "data_version": (lambda d: None, {"data_version": "v5.2"}, "unity_data_version_required"),
    "two_prediction_columns": (
        lambda d: None,
        {"pred_cols": ["prediction", "prediction"]},
        "unity_scoring_requires_one_prediction_column",
    ),
    "no_prediction_column": (lambda d: None, {"pred_cols": []}, "unity_scoring_requires_one_prediction_column"),
    "no_targets": (
        lambda d: [_v(d, f).unlink() for f in ("train.parquet", "validation.parquet")],
        {},
        "unity_local_targets_and_neutralizers_required",
    ),
    "no_neutralizers": (
        lambda d: [_v(d, f).unlink() for f in ("train_neutralizer.parquet", "validation_neutralizer.parquet")],
        {},
        "unity_local_targets_and_neutralizers_required",
    ),
    "neutralizer_count": (
        lambda d: _edit(_v(d, "train_neutralizer.parquet"), lambda f: f.drop(columns=["neutralizer_column_299"])),
        {},
        "unity_neutralizer_columns_expected_300:299",
    ),
    "neutralizer_order": (
        lambda d: _edit(_v(d, "validation_neutralizer.parquet"), lambda f: f[[*f.columns[:4], *f.columns[4:][::-1]]]),
        {},
        "unity_neutralizer_schema_mismatch",
    ),
    "prediction_ticker_column": (
        lambda d: _edit(d.predictions_path, lambda f: f.drop(columns=["numerai_ticker"])),
        {},
        "unity_columns_missing:predictions.parquet:numerai_ticker",
    ),
    "target_column": (
        lambda d: None,
        {"scoring_targets": ("target_nope",)},
        "unity_columns_missing:train.parquet:target_nope",
    ),
    "benchmark_column": (
        lambda d: None,
        {"benchmark_col": "bogus"},
        "unity_columns_missing:train_benchmark_models.parquet:bogus",
    ),
    "meta_column": (lambda d: None, {"meta_model_col": "bogus"}, "unity_columns_missing:meta_model.parquet:bogus"),
    "predictions_unsorted": (
        lambda d: _edit(d.predictions_path, lambda f: f.iloc[::-1]),
        {},
        "unity_dates_not_sorted:predictions.parquet",
    ),
    "target_date_missing": (lambda d: _edit(_v(d, "validation.parquet"), _drop_d2), {}, "unity_target_date_missing"),
    "neutralizer_date_missing": (
        lambda d: _edit(_v(d, "validation_neutralizer.parquet"), _drop_d2),
        {},
        "unity_neutralizer_date_missing",
    ),
    "prediction_row_missing": (
        lambda d: _edit(d.predictions_path, _drop_first_row_of_d2),
        {},
        "unity_target_dated_universe_mismatch",
    ),
    "prediction_extra_ticker": (
        lambda d: _edit(d.predictions_path, _on_date("numerai_ticker", "ZZZZ-NEW", first_only=True)),
        {},
        "unity_target_dated_universe_mismatch",
    ),
    "neutralizer_row_missing": (
        lambda d: _edit(_v(d, "validation_neutralizer.parquet"), _drop_first_row_of_d2),
        {},
        "unity_neutralizer_dated_universe_mismatch",
    ),
    "benchmark_partial_date": (
        lambda d: _edit(_v(d, "validation_benchmark_models.parquet"), _drop_first_row_of_d2),
        {},
        "unity_benchmark_dated_universe_mismatch",
    ),
    "meta_partial_date": (
        lambda d: _edit(d.meta_path, _drop_first_row_of_d2),
        {},
        "unity_meta_model_dated_universe_mismatch",
    ),
    "prediction_nan": (
        lambda d: _edit(d.predictions_path, _on_date("prediction", np.nan, first_only=True)),
        {},
        f"unity_predictions_nonfinite:{D2}",
    ),
    "prediction_inf": (
        lambda d: _edit(d.predictions_path, _on_date("prediction", np.inf, first_only=True)),
        {},
        f"unity_predictions_nonfinite:{D2}",
    ),
    "neutralizer_nan": (
        lambda d: _edit(
            _v(d, "validation_neutralizer.parquet"), _on_date("neutralizer_column_7", np.nan, first_only=True)
        ),
        {},
        f"unity_neutralizers_nonfinite:{D2}",
    ),
    "benchmark_nan": (
        lambda d: _edit(_v(d, "validation_benchmark_models.parquet"), _on_date(BENCHMARK_COL, np.nan, first_only=True)),
        {},
        f"unity_benchmark_nonfinite:{D2}",
    ),
    "meta_nan": (
        lambda d: _edit(d.meta_path, _on_date(META_COL, np.nan, first_only=True)),
        {},
        f"unity_meta_model_nonfinite:{D2}",
    ),
    "one_mature_row": (
        lambda d: _edit(_v(d, "validation.parquet"), _all_but_one_label),
        {},
        f"unity_insufficient_mature_rows:{D2}:{JUPITER60}",
    ),
    "constant_target": (
        lambda d: _edit(_v(d, "validation.parquet"), _on_date(JUPITER60, 0.5)),
        {},
        f"unity_metric_nonfinite:{D2}:ncorr",
    ),
    "constant_benchmark": (
        lambda d: _edit(_v(d, "validation_benchmark_models.parquet"), _on_date(BENCHMARK_COL, 0.5)),
        {},
        f"unity_metric_nonfinite:{D2}:neutral_benchmark_contribution",
    ),
    "constant_meta": (lambda d: _edit(d.meta_path, _on_date(META_COL, 0.5)), {}, f"unity_metric_nonfinite:{D2}:nmmc"),
    "no_mature_rows": (
        lambda d: [
            _edit(_v(d, f), lambda x: x.assign(**{JUPITER60: np.nan})) for f in ("train.parquet", "validation.parquet")
        ],
        {},
        "unity_no_mature_scoring_rows",
    ),
    "restricted_date_missing": (
        lambda d: None,
        {"era_filter": EraFilter("restrict", frozenset({D2, "2030-01-04"}))},
        "unity_requested_dates_missing:2030-01-04",
    ),
    "duplicate_prediction_key": (
        lambda d: _edit(d.predictions_path, lambda f: pd.concat([f, f.iloc[[0]]]).sort_values("date", kind="stable")),
        {},
        "unity_identity_null_or_duplicate",
    ),
    "null_prediction_ticker": (
        lambda d: _edit(d.predictions_path, _on_date("numerai_ticker", None, first_only=True)),
        {},
        "unity_identity_null",
    ),
}


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_invalid_inputs_raise_exact_training_data_errors(make_data, name: str) -> None:
    mutate, kwargs, message = MUTATIONS[name]
    data = make_data(SPEC)
    mutate(data)
    with pytest.raises(TrainingDataError) as caught:
        score(data, **kwargs)
    assert type(caught.value) is TrainingDataError
    assert str(caught.value) == message


def test_partial_date_filter_is_rejected_not_silently_narrowed(make_data) -> None:
    data = make_data(SPEC)
    frame = read_frame(data.predictions_path)
    keys = frozenset(f"{d}\0{t}" for d, t in zip(frame["date"], frame["numerai_ticker"], strict=True) if d == D2)
    partial = EraFilter("restrict", frozenset({D2}), row_keys=frozenset(sorted(keys)[1:]), id_col="numerai_ticker")
    with pytest.raises(TrainingDataError, match="^unity_scoring_requires_complete_dates$"):
        score(data, era_filter=partial)
    with pytest.raises(HoldoutError, match="^holdout_restrict_empty$"):
        score(data, era_filter=EraFilter("restrict", frozenset()))


def test_missing_explicit_reference_files_raise_file_not_found(make_data, tmp_path: Path) -> None:
    data = make_data(SPEC)
    with pytest.raises(FileNotFoundError):
        score(data, benchmark_path=tmp_path / "absent.parquet")
    with pytest.raises(FileNotFoundError):
        score(data, meta_model_path=tmp_path / "absent_meta.parquet")


def test_source_change_during_scoring_is_detected(make_data) -> None:
    data = make_data(SPEC)

    def touch(event: dict[str, object]) -> None:
        if event["dates_processed"] == 1:
            stat = data.predictions_path.stat()
            os.utime(data.predictions_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    with pytest.raises(TrainingDataError) as caught:
        score(data, progress=touch)
    assert str(caught.value) == f"unity_source_changed:{data.predictions_path}"
