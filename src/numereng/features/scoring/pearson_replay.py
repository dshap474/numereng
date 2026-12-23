"""Verified replay of the documented float32 two-row Pearson calculation for imported per-era correlations.

A per-era correlation a Classic derivative supplies is scored only when it is a correlation of its era. Within the
binary64 rounding bound (metrics.CORRELATION_BOUND) every finite value is one, whatever its storage. A value beyond
that bound is accepted only when this module REPLAYS it exactly: the era's two scored benchmark/target rows are
proven to be the benchmark's whole era, the documented float32 calculation is evaluated on them operation by
operation, and the replay must equal the stored value exactly (as rationals, so FLOAT, DOUBLE and DECIMAL storage of
one value are judged alike) with the sign of the rows' exact correlation. Nothing is clipped, no tolerance decides,
and a value no replay reproduces (a wrong sign, another population, more than two rows, a different calculation) is
refused where the derivative is associated or computed from the rows where that fallback is already permitted.

USAGE:
    replay = two_row_replays(benchmark, scored, benchmark_col="v52_lgbm_ender20", target_col="target_ender_20")
    replay(era)  # Fraction of the replayed float32 correlation, or None when the era cannot be verified
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pandas as pd

from numereng.features.scoring._fastops import center_target_for_corr, transform_predictions_for_corr

# --------------------------------------------------------------------------- #
# The documented float32 two-row calculation
# --------------------------------------------------------------------------- #

_F32 = np.float32
_TINY32 = float(np.finfo(np.float32).tiny)  # the smallest normal binary32 magnitude
_U32 = Fraction(1, 2**24)  # binary32 unit roundoff
# The two-row bound of this calculation (normal finite intermediates, each operation correctly rounded): the dot and
# the two squared norms of two terms, two square roots, one product and one division.
TWO_ROW_FLOAT32_BOUND = (1 + _U32) / ((1 - 4 * _U32) * (1 - _U32) ** 3)


def _normal(value: np.float32) -> bool:
    """A finite, nonzero, normal binary32 value (no overflow, no underflow, no loss to a subnormal)."""
    magnitude = abs(float(value))
    return bool(np.isfinite(value)) and magnitude >= _TINY32


def canonical_centered(benchmark: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The binary64 centered vectors the scorer's own Numerai correlation correlates for one era's rows
    (_fastops.numerai_corr_matrix_vs_target: the benchmark ranked, gaussianized and raised to the signed 1.5 power;
    the target centered and raised to the signed 1.5 power; both centered again by the Pearson step), exactly as the
    computed fallback evaluates them."""
    predictions = transform_predictions_for_corr(np.asarray(benchmark, dtype=np.float64))[:, 0]
    transformed = center_target_for_corr(np.asarray(target, dtype=np.float64))
    x = predictions - float(np.mean(predictions))
    y = transformed - float(np.mean(transformed))
    return x, y


def float32_two_row_pearson(x: np.ndarray, y: np.ndarray) -> Fraction | None:
    """The documented float32 two-row Pearson calculation on two centered binary64 vectors of length two, exactly:

    1. each centered value rounded once to binary32 (round to nearest, ties to even);
    2. dot = fl(fl(x0*y0) + fl(x1*y1)), sxx = fl(fl(x0*x0) + fl(x1*x1)), syy = fl(fl(y0*y0) + fl(y1*y1));
    3. r = fl(dot / fl(fl(sqrt(sxx)) * fl(sqrt(syy)))).

    Every step is one correctly rounded binary32 operation (no fused multiply-add, no wider accumulation), so the
    result is reproducible on every IEEE 754 platform. The calculation's bound (TWO_ROW_FLOAT32_BOUND) assumes finite
    normal arithmetic, so None when any input or intermediate is zero, subnormal or not finite (a two-row target
    [0, 2.2e-15] once gave a subnormal squared norm and the ratio 1.0035536), or when the result exceeds that bound."""
    if x.shape != (2,) or y.shape != (2,):
        return None
    x32, y32 = x.astype(_F32), y.astype(_F32)
    with np.errstate(all="ignore"):
        steps = [*x32, *y32]
        products = [
            x32[0] * y32[0],
            x32[1] * y32[1],
            x32[0] * x32[0],
            x32[1] * x32[1],
            y32[0] * y32[0],
            y32[1] * y32[1],
        ]
        dot = _F32(products[0] + products[1])
        sxx = _F32(products[2] + products[3])
        syy = _F32(products[4] + products[5])
        norm_x, norm_y = _F32(np.sqrt(sxx)), _F32(np.sqrt(syy))
        denominator = _F32(norm_x * norm_y)
        ratio = _F32(dot / denominator)
    if not all(_normal(_F32(step)) for step in (*steps, *products, dot, sxx, syy, norm_x, norm_y, denominator, ratio)):
        return None
    replayed = Fraction(float(ratio))
    return replayed if abs(replayed) <= TWO_ROW_FLOAT32_BOUND else None


def exact_sign(benchmark: np.ndarray, target: np.ndarray) -> int:
    """The sign of the two rows' exact correlation (every transform is monotone): +1 when the benchmark and the
    target order the rows alike, -1 when oppositely, 0 when either is constant (no correlation is defined)."""
    db = float(benchmark[1]) - float(benchmark[0])
    dt = float(target[1]) - float(target[0])
    if db == 0.0 or dt == 0.0:
        return 0
    return 1 if (db > 0.0) == (dt > 0.0) else -1


def replay_two_rows(benchmark: np.ndarray, target: np.ndarray) -> Fraction | None:
    """The replayed float32 correlation of one era's two verified rows, or None when it is not defined (constant
    benchmark or target, nonfinite values), not normal (float32_two_row_pearson), or of the opposite sign to the rows'
    exact correlation (a replay contradicting its endpoint is no correlation of these rows)."""
    benchmark = np.asarray(benchmark, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if benchmark.shape != (2,) or target.shape != (2,):
        return None
    if not (np.isfinite(benchmark).all() and np.isfinite(target).all()):
        return None
    sign = exact_sign(benchmark, target)
    if sign == 0:
        return None
    replayed = float32_two_row_pearson(*canonical_centered(benchmark, target))
    if replayed is None or (replayed > 0) != (sign > 0):
        return None
    return replayed


# --------------------------------------------------------------------------- #
# Verified rows of one era
# --------------------------------------------------------------------------- #


def two_row_replays(
    benchmark: pd.DataFrame,
    scored: pd.DataFrame,
    *,
    benchmark_col: str,
    target_col: str,
    era_col: str = "era",
    id_col: str = "id",
) -> Callable[[object], Fraction | None]:
    """A per-era replay (replay_two_rows) of the derivative of `benchmark_col` against `target_col`, for eras whose
    rows are PROVEN to be the derivative's population: the benchmark frame (every row of the frozen benchmark the
    scorer loaded) has exactly two rows in the era, with two distinct ids and finite benchmark values, and the scored
    rows (`scored`: the population the computed fallback correlates, with the benchmark attached) hold exactly those
    two ids with the same benchmark values and finite targets. Any producer correlating that benchmark with that
    target over the era can only have used these two rows. Otherwise None: a larger or different benchmark era, a
    scored pair that is not the whole benchmark era, a missing or non-finite value. Eras are replayed on demand."""

    def columns(frame: pd.DataFrame, names: list[str]) -> pd.DataFrame | None:
        """`names` of `frame`, the id taken from its index when the frame is keyed by it (a loaded benchmark)."""
        if id_col not in frame.columns and frame.index.name == id_col:
            frame = frame.reset_index()
        return frame[names] if set(names) <= set(frame.columns) else None

    whole_frame = columns(benchmark, [era_col, id_col, benchmark_col])
    scored_frame = columns(scored, [era_col, id_col, benchmark_col, target_col])

    def replay(era: object) -> Fraction | None:
        if whole_frame is None or scored_frame is None:  # no era or id to prove the rows by
            return None
        whole = whole_frame.loc[whole_frame[era_col] == era]
        rows = scored_frame.loc[scored_frame[era_col] == era]
        if len(whole) != 2 or len(rows) != 2:
            return None
        if whole[id_col].nunique() != 2 or rows[id_col].nunique() != 2 or set(whole[id_col]) != set(rows[id_col]):
            return None
        rows = rows.set_index(id_col).loc[list(whole[id_col])]
        values = whole[benchmark_col].to_numpy(dtype=np.float64)
        if not np.array_equal(values, rows[benchmark_col].to_numpy(dtype=np.float64)):
            return None
        return replay_two_rows(values, rows[target_col].to_numpy(dtype=np.float64))

    return replay
