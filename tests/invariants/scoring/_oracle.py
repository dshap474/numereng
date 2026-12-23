"""Independent float64 scalar/SciPy reference oracles for canonical Numerai scoring.

Uses zero `numerai_tools`, zero pandas ranking, and zero `_fastops` imports.
Implements the Numerai scoring specifications directly from first principles:
  - `CORR`: tie-kept midpoint percentile rank -> ndtri -> signed power 1.5 -> Pearson vs
    centered target raised to signed power 1.5.
  - `CWMM`: Pearson between signed-power-1.5 rank-Gaussianized predictions and raw meta-model.
  - `MMC` / `BMC`: tie-kept rank-Gaussianized predictions orthogonalized against rank-Gaussianized
    reference, cross-sectional mean product with centered target (scaled 4x when all targets lie
    in `[0, 1]`).
  - `FNC`: tie-kept rank-Gaussianized predictions neutralized against `[features, 1]` via
    truncated SVD at `rcond=1e-6`, returning `NaN` when the residual lies within the
    floating-point rounding floor of zero, population-std normalized, then `CORR` vs target.
  - `feature_exposure`: RMS and max absolute Spearman rank correlation across non-constant features.
  - `max_feature_correlation`: max absolute Pearson correlation across non-constant features.
  - `summary`: arithmetic mean, population std (`ddof=0`), Sharpe (`mean / std` or `NaN` when
    `std == 0`), and peak-to-trough `max_drawdown` over sorted eras.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
from scipy import special, stats

RCOND = 1e-6
UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0
RESIDUAL_BOUND_SAFETY = 64.0


def rank_midpoint(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    ranks = stats.rankdata(arr, method="average")
    return (ranks - 0.5) / arr.size


def rank_gauss(values: np.ndarray) -> np.ndarray:
    return np.asarray(special.ndtri(rank_midpoint(values)), dtype=np.float64)


def signed_pow15(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.sign(arr) * (np.abs(arr) ** 1.5)


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    ac = a - float(np.mean(a))
    bc = b - float(np.mean(b))
    da = float(ac @ ac)
    db = float(bc @ bc)
    if da == 0.0 or db == 0.0:
        return float("nan")
    return float((ac @ bc) / math.sqrt(da * db))


def oracle_numerai_corr(pred: np.ndarray, target: np.ndarray, *, target_pow15: bool = True) -> float:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if p.size < 2 or not (np.isfinite(p).all() and np.isfinite(y).all()):
        return float("nan")
    gp = signed_pow15(rank_gauss(p))
    yc = y - float(np.mean(y))
    yt = signed_pow15(yc) if target_pow15 else yc
    return pearson(gp, yt)


def oracle_cwmm(pred: np.ndarray, reference: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if p.size < 2 or not (np.isfinite(p).all() and np.isfinite(r).all()):
        return float("nan")
    return pearson(signed_pow15(rank_gauss(p)), r)


def oracle_contribution(pred: np.ndarray, reference: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if p.size == 0 or not (np.isfinite(p).all() and np.isfinite(r).all() and np.isfinite(y).all()):
        return float("nan")
    gp = rank_gauss(p)
    gr = rank_gauss(r)
    denom = float(gr @ gr)
    if denom == 0.0:
        return float("nan")
    orth = gp - gr * (float(gp @ gr) / denom)
    if bool(np.all(y >= 0.0)) and bool(np.all(y <= 1.0)):
        y = y * 4.0
    yc = y - float(np.mean(y))
    return float((yc @ orth) / yc.size)


def svd_neutralize(values: np.ndarray, neutralizers: np.ndarray, *, proportion: float = 1.0) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    n_mat = np.asarray(neutralizers, dtype=np.float64)
    if n_mat.ndim == 1:
        n_mat = n_mat.reshape(-1, 1)
    if n_mat.size == 0:
        return v.copy()
    design = np.column_stack([n_mat, np.ones(n_mat.shape[0], dtype=np.float64)])
    left, singular, _ = np.linalg.svd(design, full_matrices=False)
    basis = left[:, singular >= RCOND * singular[0]]
    return v - proportion * (basis @ (basis.T @ v))


def _exact_rank(columns: list[list[Fraction]]) -> int:
    rows = [list(row) for row in zip(*columns, strict=True)] if columns else []
    rank, width = 0, len(columns)
    for col in range(width):
        pivot = next((r for r in range(rank, len(rows)) if rows[r][col] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        head = rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                factor = rows[r][col] / head[col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], head, strict=True)]
        rank += 1
    return rank


def _exact_zero_in_span(design: np.ndarray, vector: np.ndarray, kept: int) -> bool:
    seen: set[bytes] = set()
    cols: list[list[Fraction]] = []
    for col in design.T:
        key = col.tobytes()
        if key in seen or not np.any(col):
            continue
        seen.add(key)
        cols.append([Fraction(float(v)) for v in col])
    base_rank = _exact_rank(cols)
    if base_rank != kept:
        return False
    vec_col = [Fraction(float(v)) for v in vector]
    return _exact_rank([*cols, vec_col]) == base_rank


def oracle_fnc(pred: np.ndarray, features: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    f = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    if p.size <= f.shape[1] + 1 or not (np.isfinite(p).all() and np.isfinite(f).all() and np.isfinite(y).all()):
        return float("nan")
    gp = rank_gauss(p)
    gp_std = float(np.std(gp, ddof=0))
    gp_norm = float(np.linalg.norm(gp))
    if gp_std == 0.0 or gp_norm == 0.0 or not (math.isfinite(gp_std) and math.isfinite(gp_norm)):
        return float("nan")
    design = np.column_stack([f, np.ones(f.shape[0], dtype=np.float64)])
    left, singular, _ = np.linalg.svd(design, full_matrices=False)
    kept = int((singular >= RCOND * singular[0]).sum())
    if kept == 0 or kept >= p.size:
        return float("nan")
    basis = left[:, :kept]
    resid = gp - basis @ (basis.T @ gp)
    cond = float(singular[0] / singular[kept - 1])
    rel_floor = RESIDUAL_BOUND_SAFETY * UNIT_ROUNDOFF * p.size * (1.0 + cond)
    std = float(np.std(resid, ddof=0))
    resid_norm = float(np.linalg.norm(resid))
    if not (math.isfinite(std) and math.isfinite(resid_norm)) or std == 0.0:
        return float("nan")
    if resid_norm <= rel_floor * gp_norm and _exact_zero_in_span(design, gp, kept):
        return float("nan")
    # Collapse residual ties broken solely by projection rounding noise.
    tie_tol = min(rel_floor * gp_norm, 1e-6 * resid_norm)
    order = np.argsort(resid, kind="mergesort")
    sorted_r = resid[order]
    snapped = resid.copy()
    start = 0
    while start < p.size:
        end = start + 1
        while end < p.size and sorted_r[end] - sorted_r[end - 1] <= tie_tol:
            end += 1
        if end - start > 1:
            snapped[order[start:end]] = float(np.mean(sorted_r[start:end]))
        start = end
    snapped_std = float(np.std(snapped, ddof=0))
    if snapped_std == 0.0 or not math.isfinite(snapped_std):
        return float("nan")
    return oracle_numerai_corr(snapped / snapped_std, y)


def oracle_feature_exposure(pred: np.ndarray, features: np.ndarray) -> tuple[float, float]:
    p = np.asarray(pred, dtype=np.float64)
    f = np.asarray(features, dtype=np.float64)
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    if p.size < 2 or f.shape[1] == 0:
        return float("nan"), float("nan")
    rp = stats.rankdata(p, method="average")
    corrs: list[float] = []
    for col in range(f.shape[1]):
        rf = stats.rankdata(f[:, col], method="average")
        c = pearson(rp, rf)
        if math.isfinite(c):
            corrs.append(abs(c))
    if not corrs:
        return float("nan"), float("nan")
    arr = np.asarray(corrs, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr))), float(np.max(arr))


def oracle_max_feature_corr(pred: np.ndarray, features: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64)
    f = np.asarray(features, dtype=np.float64)
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    if p.size < 2 or f.shape[1] == 0:
        return float("nan")
    corrs = [abs(c) for col in range(f.shape[1]) if math.isfinite(c := pearson(p, f[:, col]))]
    return float(max(corrs)) if corrs else float("nan")


def oracle_summary(values: Sequence[float]) -> dict[str, float]:
    finite = np.asarray([float(v) for v in values if not math.isnan(float(v))], dtype=np.float64)
    if finite.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "sharpe": float("nan"), "max_drawdown": float("nan")}
    mean = float(np.mean(finite))
    std = float(np.sqrt(np.mean((finite - mean) ** 2)))
    sharpe = mean / std if std != 0.0 else float("nan")
    cumulative = np.cumsum(finite)
    drawdown = float(np.max(np.maximum.accumulate(cumulative) - cumulative))
    return {"mean": mean, "std": std, "sharpe": sharpe, "max_drawdown": drawdown}
