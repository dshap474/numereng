"""Shared fixtures for the Unity scoring invariant lane.

USAGE: uv run pytest tests/invariants/unity_scoring -q
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from importlib import metadata
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numereng.features.scoring.models import BenchmarkSource, RunScoringRequest
from numereng.features.scoring.unity import score_unity_predictions

from ._oracle import Expected
from ._synth import BENCHMARK_COL, JUPITER60, META_COL, UnityData, UnitySpec, write_unity_dataset

# --------------------------------------------------------------------------- #
# Library identity (official-oracle provenance)
# --------------------------------------------------------------------------- #

NUMERAI_TOOLS_VERSION = "0.7.2"
# sha256 of numerai_tools/scoring.py in the 0.7.2 wheel, identical in the development and
# training-host venvs at 36bed742 (checked 2026-11-30).
NUMERAI_TOOLS_SCORING_SHA256 = "fc554a310469d6bb14140645f75a23e6fe48d41f70c87be99fc53ca5691feee2"

# Tolerances. Bucket targets with exact float32 means agree to ~1e-15; continuous float32
# targets differ from the float64 oracle by <=2e-9 because numerai_tools centers targets in
# float32. Research decisions resolve differences >= 1e-5, so these bounds are conservative.
TIGHT = {"rtol": 1e-11, "atol": 1e-12}
LOOSE = {"rtol": 1e-6, "atol": 1e-8}


def installed_scoring_sha256() -> str:
    import numerai_tools.scoring as official

    return hashlib.sha256(Path(official.__file__).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Fixtures and call helpers
# --------------------------------------------------------------------------- #


@pytest.fixture
def make_data(tmp_path: Path) -> Callable[..., UnityData]:
    counter = iter(range(1_000))

    def build(spec: UnitySpec | None = None, **overrides: object) -> UnityData:
        base = spec or UnitySpec()
        if overrides:
            base = UnitySpec(**{**base.__dict__, **overrides})
        return write_unity_dataset(tmp_path / f"w{next(counter)}", base)

    return build


def score(data: UnityData, **kwargs: object) -> tuple[dict, dict, dict]:
    params: dict[str, object] = {
        "predictions_path": data.predictions_path,
        "pred_cols": [data.spec.pred_name],
        "data_root": data.data_root,
        "scoring_targets": data.spec.targets,
    }
    if data.meta_path is not None:
        params["meta_model_path"] = data.meta_path
    params.update(kwargs)
    return score_unity_predictions(**params)  # type: ignore[arg-type]


def unity_request(data: UnityData, **overrides: object) -> RunScoringRequest:
    """Request shaped like run_service._build_scoring_request for a real Unity config."""
    benchmark = data.version_root / "validation_benchmark_models.parquet"
    fields: dict[str, object] = {
        "run_id": "unity-run",
        "config_hash": "cfg-hash",
        "seed": None,
        "predictions_path": data.predictions_path,
        "pred_cols": (data.spec.pred_name,),
        "target_col": JUPITER60,
        "scoring_target_cols": tuple(data.spec.targets),
        "data_version": "v6.0",
        "dataset_variant": "non_downsampled",
        "feature_set": "all",
        "feature_source_paths": None,
        "dataset_scope": "train_plus_validation",
        "benchmark_source": BenchmarkSource("path", BENCHMARK_COL, benchmark, BENCHMARK_COL),
        "meta_model_col": META_COL,
        "meta_model_data_path": data.meta_path,
        "era_col": "date",
        "id_col": "numerai_ticker",
        "data_root": data.data_root,
    }
    fields.update(overrides)
    return RunScoringRequest(**fields)  # type: ignore[arg-type]


def series_dict(series: dict[str, pd.DataFrame]) -> dict[str, dict[str, float]]:
    out = {}
    for key, frame in series.items():
        assert list(frame.columns) == ["era", "value"], key
        assert frame["era"].is_monotonic_increasing and frame["era"].is_unique, key
        assert frame["value"].dtype.kind in "fiu", (key, frame["value"].dtype)
        assert np.isfinite(frame["value"].to_numpy()).all(), key
        out[key] = dict(zip(frame["era"].astype(str), frame["value"].astype(float), strict=True))
    return out


def assert_matches_oracle(series: dict[str, pd.DataFrame], expected: Expected, tol: dict[str, float]) -> None:
    got = series_dict(series)
    assert sorted(got) == sorted(expected.values)
    for key, values in expected.values.items():
        assert list(got[key]) == sorted(values), key
        actual = np.array([got[key][date] for date in sorted(values)])
        target = np.array([values[date] for date in sorted(values)])
        np.testing.assert_allclose(actual, target, err_msg=key, **tol)
        assert np.all(np.sign(actual[np.abs(target) > 1e-6]) == np.sign(target[np.abs(target) > 1e-6])), key


def assert_summaries_match(summaries: dict[str, pd.DataFrame], expected: dict[str, dict[str, object]], pred: str):
    """Independent summary judge: exact keys, index and columns; each cell's type is checked on the stored
    value (no coercion) before its value. Undefined cells are exactly None, `n_dates` is a non-Boolean integer
    and every defined continuous statistic is a floating scalar (Python float or a NumPy floating scalar), so
    an integral-valued 0 or 1 stored as an int fails even when control and challenge agree."""
    assert sorted(summaries) == sorted(expected)
    for key, stats in expected.items():
        frame = summaries[key]
        assert list(frame.index) == [pred], key
        assert list(frame.columns) == ["mean", "std", "sharpe", "max_drawdown", "n_dates"], key
        row = frame.loc[pred]
        for stat, value in stats.items():
            actual = row[stat]
            if value is None:
                assert actual is None, (key, stat, actual)
            elif stat == "n_dates":
                assert isinstance(actual, Integral) and not isinstance(actual, (bool, np.bool_)) and actual == value, (
                    key,
                    stat,
                )
            else:
                assert isinstance(value, float), (key, stat, "oracle statistics are floats")
                assert isinstance(actual, (float, np.floating)), (key, stat, type(actual).__name__)
                assert np.isclose(actual, value, rtol=1e-9, atol=1e-12), (key, stat)


def library_identity() -> dict[str, str]:
    return {"version": metadata.version("numerai-tools"), "scoring_sha256": installed_scoring_sha256()}
