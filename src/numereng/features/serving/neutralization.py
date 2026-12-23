"""Dependency-light prediction neutralization for serialized hosted packages.

USAGE: neutralize_hosted(frame, features, columns=("feature_a",), proportion=0.5,
                         rank_output=True)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from numereng.features.serving.live_benchmark import attach_live_benchmark

# --------------------------------------------------------------------------- #


def neutralize_benchmark(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    benchmark: pd.DataFrame | None,
    *,
    id_col: str,
    era_col: str,
    proportion: float,
) -> pd.DataFrame:
    """Align the official benchmark and neutralize raw forecasts before ranking."""
    if not np.isfinite(proportion) or not 0 <= proportion <= 1:
        raise ValueError("prediction_neutralization_proportion_invalid")
    aligned = attach_live_benchmark(
        features[[era_col, id_col]],
        benchmark=benchmark,
        id_col=id_col,
        baseline_col="lgbm_jupiter_60",
        benchmark_model_col="lgbm_jupiter_60",
    )
    return neutralize_hosted(
        frame,
        aligned,
        columns=("lgbm_jupiter_60",),
        proportion=proportion,
        rank_output=False,
    )


# Hosted math, checked against the native Numerai-tools implementation
# --------------------------------------------------------------------------- #


def neutralize_hosted(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    *,
    columns: tuple[str, ...],
    proportion: float,
    rank_output: bool,
) -> pd.DataFrame:
    """Apply native-equivalent OLS per era to row-aligned live inputs.

    Keep only the selected feature matrix and one era's least-squares workspace.
    The intercept and rcond match numerai_tools.scoring.neutralize. Invalid data
    fails rather than being silently imputed. This module travels by value.
    """
    missing = [col for col in columns if col not in features.columns]
    if not columns or missing:
        raise ValueError("serving_neutralizer_columns_missing:" + ",".join(missing))
    if len(frame) != len(features) or frame.empty:
        raise ValueError("serving_neutralizer_row_count_invalid")
    if frame[["era", "id"]].isna().any().any() or frame.duplicated(["era", "id"]).any():
        raise ValueError("serving_neutralizer_keys_invalid")
    matrix = features[list(columns)].to_numpy(dtype=float)
    values = frame["prediction"].to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or not np.isfinite(values).all():
        raise ValueError("serving_neutralization_nonfinite_input")
    output = values.copy()
    eras = frame["era"].astype(str).to_numpy()
    for era in pd.unique(eras):
        idx = np.flatnonzero(eras == era)
        y = values[idx].reshape(-1, 1)
        if len(y) > 1 and pd.Series(y[:, 0]).std() == 0:
            raise ValueError("serving_neutralization_constant_prediction")
        x = np.hstack((matrix[idx], np.ones((len(idx), 1))))
        coefficients = np.linalg.lstsq(x, y, rcond=1e-6)[0]
        residual = (y - proportion * x.dot(coefficients)).ravel()
        if rank_output:
            residual = pd.Series(residual).rank(method="average", pct=True).to_numpy()
        output[idx] = residual
    if not np.isfinite(output).all():
        raise ValueError("serving_neutralization_nonfinite_output")
    result = frame.copy()
    result["prediction"] = output
    return result
