"""High-throughput numerical kernels for Numerai-style scoring."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
from numba import njit as _numba_njit
from numpy.typing import NDArray
from scipy.linalg import blas as _scipy_blas
from scipy.linalg import lapack as _scipy_lapack

from numereng.features.scoring.exact_spectrum import NONZERO, classify_residuals

njit = cast(Any, _numba_njit)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

_dsyrk: Any = getattr(_scipy_blas, "dsyrk")
_dpotrf: Any = getattr(_scipy_lapack, "dpotrf")
_dtrtri: Any = getattr(_scipy_lapack, "dtrtri")
_dpotrs: Any = getattr(_scipy_lapack, "dpotrs")
_ORIG_NP_LSTSQ = np.linalg.lstsq

try:
    from scipy.special import ndtri as _ndtri
except Exception:  # pragma: no cover - scipy.special missing
    from scipy.stats import norm as _norm

    def _ndtri(values: FloatArray) -> FloatArray:
        return cast(FloatArray, _norm.ppf(values))


_FLOAT_NAN = float("nan")
_NEUTRALIZER_RCOND = 1e-6
_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0
_RESIDUAL_BOUND_SAFETY = 64.0
_CHOLESKY_MAX_KAPPA = 1e3
_CHOLESKY_MIN_ROWS = 64
_CHOLESKY_MIN_RESID_RATIO = 1e-4


def _rank_average_fraction_1d(values: FloatArray, *, half: bool) -> FloatArray:
    """Return `(average_rank - 0.5) / n` (if `half`) or `average_rank / n` for a 1D float64 array."""
    n = values.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not bool(np.isfinite(values).all()):
        return np.full(n, _FLOAT_NAN, dtype=np.float64)
    order = np.argsort(values)
    sorted_values = values[order]
    out = np.empty(n, dtype=np.float64)
    if n == 1 or bool(np.all(sorted_values[1:] != sorted_values[:-1])):
        offset = 0.5 if half else 1.0
        out[order] = (np.arange(n, dtype=np.float64) + offset) / n
        return out
    diff = np.empty(n, dtype=np.bool_)
    diff[0] = True
    diff[1:] = sorted_values[1:] != sorted_values[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg = (0.5 * (starts + ends) if half else 0.5 * (starts + ends + 1.0)) / n
    out[order] = np.repeat(avg, ends - starts)
    return out


def _rank_average_fraction_half_1d(values: FloatArray) -> FloatArray:
    """Return `(average_rank - 0.5) / n` for one 1D array, or all-NaN if any value is non-finite."""
    return _rank_average_fraction_1d(values, half=True)


def _rank_average_fraction_full_1d(values: FloatArray) -> FloatArray:
    """Return `average_rank / n` for one 1D array, or all-NaN if any value is non-finite."""
    return _rank_average_fraction_1d(values, half=False)


def _rank_average_fraction_half_2d(values: FloatArray) -> FloatArray:
    n, p = values.shape
    out = np.empty((n, p), dtype=np.float64)
    for col_idx in range(p):
        out[:, col_idx] = _rank_average_fraction_1d(values[:, col_idx], half=True)
    return out


def _rank_average_fraction_full_2d(values: FloatArray) -> FloatArray:
    n, p = values.shape
    out = np.empty((n, p), dtype=np.float64)
    for col_idx in range(p):
        out[:, col_idx] = _rank_average_fraction_1d(values[:, col_idx], half=False)
    return out


@njit(cache=True)
def gather_f32_col_to_f64(
    src: NDArray[np.float32],
    pos: NDArray[np.int64],
    dst_col: FloatArray,
    valid: BoolArray,
    track_valid: bool,
) -> bool:
    """Gather float32 column elements at `pos` into float64 `dst_col`, tracking finite/NaN status in one pass."""
    n = pos.shape[0]
    all_finite = True
    if track_valid:
        for i in range(n):
            v = np.float64(src[pos[i]])
            dst_col[i] = v
            if np.isnan(v):
                valid[i] = False
                all_finite = False
            elif not np.isfinite(v):
                all_finite = False
    else:
        for i in range(n):
            v = np.float64(src[pos[i]])
            dst_col[i] = v
            if not np.isfinite(v):
                all_finite = False
    return all_finite


@njit(cache=True)
def _collapse_sorted_ties_numba(col: FloatArray, order: NDArray[np.int64], tie_tol: float) -> None:
    """Collapse residual runs separated by <= `tie_tol` to their exact group mean in-place."""
    n = col.size
    start = 0
    while start < n:
        end = start + 1
        prev = col[order[start]]
        while end < n:
            curr = col[order[end]]
            if curr - prev > tie_tol:
                break
            prev = curr
            end += 1
        if end - start > 1:
            total = 0.0
            for k in range(start, end):
                total += col[order[k]]
            mean_val = total / (end - start)
            for k in range(start, end):
                col[order[k]] = mean_val
        start = end


def as_2d(values: FloatArray) -> FloatArray:
    arr = cast(FloatArray, np.asarray(values, dtype=np.float64))
    if arr.ndim == 1:
        return cast(FloatArray, arr.reshape(-1, 1))
    if arr.ndim != 2:
        raise ValueError("expected 1D or 2D array")
    return arr


def signed_power_1p5(values: FloatArray) -> FloatArray:
    arr = cast(FloatArray, np.asarray(values, dtype=np.float64))
    return cast(FloatArray, np.sign(arr) * np.abs(arr) ** 1.5)


def gaussianize_centered_rank_matrix(values: FloatArray) -> FloatArray:
    ranked = _rank_average_fraction_half_2d(as_2d(values))
    return cast(FloatArray, _ndtri(ranked))


def gaussianize_centered_rank_vector(values: FloatArray) -> FloatArray:
    ranked = _rank_average_fraction_half_1d(cast(FloatArray, np.asarray(values, dtype=np.float64)))
    return cast(FloatArray, _ndtri(ranked))


def transform_predictions_for_corr(values: FloatArray) -> FloatArray:
    return signed_power_1p5(gaussianize_centered_rank_matrix(values))


def center_target_for_corr(target: np.ndarray, *, target_pow15: bool = True) -> FloatArray:
    arr = np.asarray(target)
    if np.issubdtype(arr.dtype, np.floating):
        with np.errstate(over="ignore", invalid="ignore"):
            centered = arr - np.mean(arr)
            if target_pow15:
                powered = np.sign(centered) * (np.abs(centered) ** 1.5)
                return cast(FloatArray, np.asarray(powered, dtype=np.float64))
            return cast(FloatArray, np.asarray(centered, dtype=np.float64))
    centered64 = np.asarray(arr, dtype=np.float64) - float(np.mean(arr))
    if target_pow15:
        return signed_power_1p5(centered64)
    return centered64


def center_target_for_mmc_like(target: FloatArray) -> FloatArray:
    live = cast(FloatArray, np.asarray(target, dtype=np.float64))
    if np.all(live >= 0.0) and np.all(live <= 1.0):
        live = live * 4.0
    return live - float(np.mean(live))


def pearson_corr_1d(first: FloatArray, second: FloatArray) -> float:
    """Exact 1D Pearson correlation matching `pearson_corr_matrix_vs_vector(first[:, None], second)[0]`."""
    x = cast(FloatArray, np.asarray(first, dtype=np.float64).reshape(-1))
    y = cast(FloatArray, np.asarray(second, dtype=np.float64).reshape(-1))
    n = y.size
    if n < 2 or x.size != n or not bool(np.isfinite(y).all()):
        return _FLOAT_NAN
    y_centered = y - float(np.mean(y))
    y_std = float(np.std(y_centered, ddof=1))
    if not math.isfinite(y_std) or y_std == 0.0:
        return _FLOAT_NAN
    if not bool(np.isfinite(x).all()):
        return _FLOAT_NAN
    x_centered = x - float(np.mean(x))
    x_std = float(np.std(x_centered, ddof=1))
    if not math.isfinite(x_std) or x_std == 0.0:
        return _FLOAT_NAN
    numer = float(x_centered @ y_centered)
    denom = (n - 1) * x_std * y_std
    if not math.isfinite(denom) or denom == 0.0:
        return _FLOAT_NAN
    val = numer / denom
    return val if math.isfinite(val) else _FLOAT_NAN


def correlation_contribution_from_gauss_1d(
    pred_gauss: FloatArray,
    ref_gauss: FloatArray,
    centered_target: FloatArray,
) -> float:
    """1D correlation contribution from pre-gaussianized vectors and pre-centered target."""
    n = centered_target.size
    if n == 0:
        return _FLOAT_NAN
    denom = float(ref_gauss @ ref_gauss)
    if not math.isfinite(denom) or denom == 0.0:
        return _FLOAT_NAN
    coeff = float(pred_gauss @ ref_gauss) / denom
    orth = pred_gauss - coeff * ref_gauss
    val = float((centered_target @ orth) / n)
    return val if math.isfinite(val) else _FLOAT_NAN


def pearson_corr_matrix_vs_vector(values: FloatArray, target: FloatArray) -> FloatArray:
    matrix = as_2d(values)
    y = cast(FloatArray, np.asarray(target, dtype=np.float64))
    n = y.size
    if n < 2 or not np.isfinite(y).all():
        return np.full(matrix.shape[1], _FLOAT_NAN, dtype=np.float64)
    y_centered = y - float(np.mean(y))
    y_std = float(np.std(y_centered, ddof=1))
    if not np.isfinite(y_std) or y_std == 0.0:
        return np.full(matrix.shape[1], _FLOAT_NAN, dtype=np.float64)
    x_centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    x_std = np.std(x_centered, axis=0, ddof=1)
    numer = x_centered.T @ y_centered
    denom = (n - 1) * x_std * y_std
    with np.errstate(divide="ignore", invalid="ignore"):
        out = numer / denom
    out[~np.isfinite(out)] = np.nan
    return cast(FloatArray, out.astype(np.float64, copy=False))


def numerai_corr_matrix_vs_target(
    predictions: FloatArray,
    target: FloatArray,
    *,
    target_pow15: bool = True,
) -> FloatArray:
    pred_matrix = as_2d(predictions)
    target_arr = cast(FloatArray, np.asarray(target, dtype=np.float64))
    if target_arr.size < 2 or not np.isfinite(target_arr).all():
        return np.full(pred_matrix.shape[1], _FLOAT_NAN, dtype=np.float64)
    transformed_predictions = transform_predictions_for_corr(pred_matrix)
    transformed_target = center_target_for_corr(target_arr, target_pow15=target_pow15)
    return pearson_corr_matrix_vs_vector(transformed_predictions, transformed_target)


def cwmm_matrix_vs_reference(predictions: FloatArray, reference: FloatArray) -> FloatArray:
    transformed_predictions = transform_predictions_for_corr(predictions)
    return pearson_corr_matrix_vs_vector(
        transformed_predictions,
        cast(FloatArray, np.asarray(reference, dtype=np.float64)),
    )


def orthogonalize_matrix_against_vector(values: FloatArray, neutralizer: FloatArray) -> FloatArray:
    matrix = as_2d(values)
    neutralizer_vector = cast(FloatArray, np.asarray(neutralizer, dtype=np.float64).reshape(-1))
    denom = float(neutralizer_vector @ neutralizer_vector)
    if not np.isfinite(denom) or denom == 0.0:
        return np.full(matrix.shape, np.nan, dtype=np.float64)
    coeff = (matrix.T @ neutralizer_vector) / denom
    return matrix - np.outer(neutralizer_vector, coeff)


def correlation_contribution_matrix(
    predictions: FloatArray,
    meta_model: FloatArray,
    target: FloatArray,
) -> FloatArray:
    pred_gauss = gaussianize_centered_rank_matrix(predictions)
    meta_gauss = gaussianize_centered_rank_vector(meta_model)
    neutral_predictions = orthogonalize_matrix_against_vector(pred_gauss, meta_gauss)
    centered_target = center_target_for_mmc_like(target)
    if centered_target.size == 0:
        return np.full(neutral_predictions.shape[1], _FLOAT_NAN, dtype=np.float64)
    scores = (centered_target @ neutral_predictions) / centered_target.size
    result = cast(FloatArray, np.asarray(scores, dtype=np.float64))
    result[~np.isfinite(result)] = np.nan
    return result


def spearman_corr_1d(first: FloatArray, second: FloatArray) -> float:
    """Compute Spearman correlation between two finite 1D float64 vectors of equal length."""
    a = cast(FloatArray, np.asarray(first, dtype=np.float64).reshape(-1))
    b = cast(FloatArray, np.asarray(second, dtype=np.float64).reshape(-1))
    n = a.size
    if n < 2 or b.size != n:
        return _FLOAT_NAN
    ra = _rank_average_fraction_1d(a, half=False)
    rb = _rank_average_fraction_1d(b, half=False)
    if not (bool(np.isfinite(ra).all()) and bool(np.isfinite(rb).all())):
        return _FLOAT_NAN
    ra_c = ra - float(np.mean(ra))
    rb_c = rb - float(np.mean(rb))
    da = float(ra_c @ ra_c)
    db = float(rb_c @ rb_c)
    denom = math.sqrt(da * db)
    if not math.isfinite(denom) or denom == 0.0:
        return _FLOAT_NAN
    val = float((ra_c @ rb_c) / denom)
    return val if math.isfinite(val) else _FLOAT_NAN


def bound_factors(singular: FloatArray, rows: int) -> FloatArray:
    """Rounding bound on |computed - exact| rank-k residual norm per unit ||g||_2, for k = 1..K."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gaps = (singular - np.append(singular[1:], 0.0)) / singular[0]
        return cast(FloatArray, _RESIDUAL_BOUND_SAFETY * _UNIT_ROUNDOFF * rows * (1.0 + 1.0 / gaps))


def certified_residuals(residual: FloatArray, factor: float | FloatArray, norms: FloatArray) -> BoolArray:
    """Valid rounding certificate of a nonzero residual: residual > factor * ||g||_2 with finite positive bound."""
    with np.errstate(over="ignore", invalid="ignore"):
        bound = factor * norms
        valid = np.isfinite(residual) & np.isfinite(factor) & np.isfinite(bound) & (bound > 0.0)
        return cast(BoolArray, valid & (residual > bound))


def _spectral_norm_est(matrix: FloatArray, iters: int = 12) -> float:
    """Deterministic power-iteration estimate of ||matrix||_2 for tight tie-collapse tolerances."""
    m = int(matrix.shape[0])
    if m == 0:
        return 0.0
    v = np.linspace(1.0, 2.0, m, dtype=np.float64)
    v /= float(np.linalg.norm(v))
    est = 0.0
    for _ in range(iters):
        u = matrix @ v
        nu = float(np.linalg.norm(u))
        if nu == 0.0 or not math.isfinite(nu):
            return 0.0
        u /= nu
        v = matrix.T @ u
        nv = float(np.linalg.norm(v))
        if nv == 0.0 or not math.isfinite(nv):
            return 0.0
        v /= nv
        est = nv
    return est


class DesignProjector:
    """Factorize X = [N, 1] once per unique (date/era, eligible_mask) and reuse across columns.

    Uses a rigorously certified Gram-Cholesky fast path (dsyrk + dpotrf + dtrtri + dpotrs)
    when X is strictly overdetermined (n > p + 1 and n >= 64) and mathematically proven
    well-conditioned (kappa_2(X) <= 1e3, guaranteeing exact full rank m = p + 1 well above
    rcond = 1e-6), and every projected residual is well above both the rounding floor and
    small-residual cancellation regime (||r||_2 >= 1e-4 * ||g||_2 and orth_err <= 1e-10 * ||r||_2).
    Falls back lazily to exact LAPACK `np.linalg.lstsq` (matching `numerai_tools.scoring.neutralize`
    bit-for-bit, with lazy thin SVD only when superspace certification is needed) whenever
    Cholesky fails, conditioning is not certified, or any residual fails the accuracy checks.
    """

    def __init__(self, neutralizers: FloatArray, *, rcond: float = _NEUTRALIZER_RCOND) -> None:
        arr = as_2d(neutralizers)
        if not (arr.flags.c_contiguous or arr.flags.f_contiguous):
            arr = np.ascontiguousarray(arr, dtype=np.float64)
        self._n_arr: FloatArray = arr
        self.n_rows: int = int(arr.shape[0])
        self.n_features: int = int(arr.shape[1])
        self.m: int = self.n_features + 1
        self.rcond: float = float(rcond)

        self._r_mat: FloatArray | None = None
        self._r_inv: FloatArray | None = None
        self._kappa_hi: float = float("inf")
        self._s_min_lo: float = 0.0
        self._chol_factor: float = float("inf")
        self._chol_tie_factor: float | None = None
        self.last_used_cholesky: bool = False

        self._design: FloatArray | None = None
        self._svd_u: FloatArray | None = None
        self._svd_s: FloatArray | None = None
        self._svd_sup_s: FloatArray | None = None
        self._svd_sup_factors: FloatArray | None = None
        self._svd_rank: int | None = None
        self._svd_factors: FloatArray | None = None
        self._lstsq_patched: bool = np.linalg.lstsq is not _ORIG_NP_LSTSQ

        if (
            not self._lstsq_patched
            and self.n_rows > self.m
            and self.n_rows >= _CHOLESKY_MIN_ROWS
            and self.n_features > 0
        ):
            self._try_cholesky()

    def _try_cholesky(self) -> None:
        n = self.n_rows
        p = self.n_features
        m = self.m
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if self._n_arr.flags.f_contiguous:
                nt_n = cast(FloatArray, _dsyrk(1.0, self._n_arr, lower=0, trans=1))
            else:
                nt_n = cast(FloatArray, _dsyrk(1.0, self._n_arr.T, lower=0, trans=0))
            gram = np.zeros((m, m), dtype=np.float64)
            gram[:p, :p] = nt_n
            gram[:p, p] = self._n_arr.sum(axis=0)
            gram[p, p] = float(n)
            if not bool(np.isfinite(gram).all()):
                return
            frob_sq = float(np.trace(gram))
            if not (math.isfinite(frob_sq) and frob_sq > 0.0):
                return
            r_mat, info = _dpotrf(gram, lower=0, overwrite_a=1)
            if info != 0 or not bool(np.isfinite(r_mat).all()):
                return
            r_inv, info2 = _dtrtri(r_mat, lower=0, unitdiag=0, overwrite_c=0)
            if info2 != 0 or not bool(np.isfinite(r_inv).all()):
                return
            r_frob_sq = float(np.sum(r_mat * r_mat))
            r_abs = np.abs(r_mat)
            r_1inf_sq = float(r_abs.sum(axis=0).max()) * float(r_abs.sum(axis=1).max())
            r_2_hi_sq = min(r_frob_sq, r_1inf_sq)
            ri_frob_sq = float(np.sum(r_inv * r_inv))
            ri_abs = np.abs(r_inv)
            ri_1inf_sq = float(ri_abs.sum(axis=0).max()) * float(ri_abs.sum(axis=1).max())
            ri_2_hi_sq = min(ri_frob_sq, ri_1inf_sq)
            if not (math.isfinite(r_2_hi_sq) and r_2_hi_sq > 0.0 and math.isfinite(ri_2_hi_sq) and ri_2_hi_sq > 0.0):
                return
            x_frob_sq = max(frob_sq, r_frob_sq)
            eta = 8.0 * (n + m) * _UNIT_ROUNDOFF * x_frob_sq
            s_min_r_sq = 1.0 / ri_2_hi_sq
            if not (math.isfinite(s_min_r_sq) and math.isfinite(eta) and s_min_r_sq > 2.0 * eta):
                return
            s_min_sq_lo = s_min_r_sq - eta
            s_max_sq_hi = r_2_hi_sq + eta
            kappa_hi = math.sqrt(s_max_sq_hi / s_min_sq_lo)
            if not (
                math.isfinite(kappa_hi) and kappa_hi <= _CHOLESKY_MAX_KAPPA and (1.0 / kappa_hi) > 10.0 * self.rcond
            ):
                return
            self._r_mat = cast(FloatArray, r_mat)
            self._r_inv = cast(FloatArray, r_inv)
            self._kappa_hi = kappa_hi
            self._s_min_lo = math.sqrt(s_min_sq_lo)
            self._chol_factor = _RESIDUAL_BOUND_SAFETY * _UNIT_ROUNDOFF * n * (1.0 + kappa_hi)

    def tie_bound_factor(self) -> float | None:
        """Tighter spectral-norm rounding factor on the Cholesky path for FNC tie collapsing."""
        if self._r_mat is None or self._r_inv is None:
            return None
        if self._chol_tie_factor is None:
            r_est = _spectral_norm_est(self._r_mat)
            ri_est = _spectral_norm_est(self._r_inv)
            kappa_est = min(self._kappa_hi, max(1.0, r_est * ri_est))
            self._chol_tie_factor = _RESIDUAL_BOUND_SAFETY * _UNIT_ROUNDOFF * self.n_rows * (1.0 + kappa_est)
        return self._chol_tie_factor

    def _get_design(self) -> FloatArray:
        if self._design is None:
            design = np.empty((self.n_rows, self.m), dtype=np.float64, order="F")
            if self.n_features > 0:
                design[:, : self.n_features] = self._n_arr
            design[:, self.n_features] = 1.0
            self._design = design
        return self._design

    def _project_and_certify_lstsq(
        self,
        b_mat: FloatArray,
        *,
        use_superspace: bool,
    ) -> tuple[FloatArray, BoolArray, BoolArray, FloatArray, int]:
        self.last_used_cholesky = False
        n = self.n_rows
        k = int(b_mat.shape[1])
        design = self._get_design()
        if k == 1:
            solution, _, lstsq_rank, lstsq_s = np.linalg.lstsq(design, b_mat, rcond=self.rcond)
        else:
            sol_cols: list[FloatArray] = []
            lstsq_rank = 0
            lstsq_s = np.empty(0, dtype=np.float64)
            for col_idx in range(k):
                col_sol, _, col_rank, col_s = np.linalg.lstsq(
                    design,
                    np.ascontiguousarray(b_mat[:, col_idx : col_idx + 1]),
                    rcond=self.rcond,
                )
                sol_cols.append(cast(FloatArray, col_sol))
                if col_idx == 0:
                    lstsq_rank = int(col_rank)
                    lstsq_s = cast(FloatArray, col_s)
            solution = np.hstack(sol_cols)
        rank = int(lstsq_rank)
        s = cast(FloatArray, lstsq_s)
        self._svd_rank = rank
        self._svd_s = s
        if rank <= 0 or rank >= n or s.size < rank:
            return (
                np.zeros_like(b_mat),
                np.zeros(k, dtype=np.bool_),
                np.zeros(k, dtype=np.bool_),
                np.full(k, float("inf"), dtype=np.float64),
                rank,
            )
        with np.errstate(over="ignore", invalid="ignore"):
            if k == 1:
                resid = cast(FloatArray, b_mat - (design @ solution))
            else:
                resid = np.empty_like(b_mat)
                for col_idx in range(k):
                    col_b = np.ascontiguousarray(b_mat[:, col_idx : col_idx + 1])
                    col_s_vec = np.ascontiguousarray(solution[:, col_idx : col_idx + 1])
                    resid[:, col_idx : col_idx + 1] = col_b - (design @ col_s_vec)
        if self._svd_factors is None or self._svd_factors.size != s.size:
            self._svd_factors = bound_factors(s, n)
        factors = self._svd_factors
        with np.errstate(over="ignore", invalid="ignore"):
            norms = cast(FloatArray, np.linalg.norm(b_mat, axis=0))
            r_norm = cast(FloatArray, np.linalg.norm(resid, axis=0))
            factor_r = float(factors[rank - 1])
            bounds = factor_r * norms
            direct_cert = certified_residuals(r_norm, factor_r, norms)
            cert = direct_cert.copy()
            if use_superspace and not bool(cert.all()):
                pending = ~cert
                sub_v = b_mat[:, pending]
                sub_norms = norms[pending]
                if self._svd_u is None or self._svd_sup_s is None or self._svd_sup_factors is None:
                    basis, sup_s, _ = np.linalg.svd(design, full_matrices=False)
                    self._svd_u = cast(FloatArray, basis)
                    self._svd_sup_s = cast(FloatArray, sup_s)
                    self._svd_sup_factors = bound_factors(self._svd_sup_s, n)
                basis = self._svd_u
                sup_s = self._svd_sup_s
                sup_factors = self._svd_sup_factors
                coeff = basis.T @ sub_v
                beyond = np.linalg.norm(sub_v - basis @ coeff, axis=0) ** 2
                tails = np.vstack([np.cumsum((coeff**2)[::-1], axis=0)[::-1], np.zeros((1, sub_v.shape[1]))])
                sup_cert = np.zeros(sub_v.shape[1], dtype=np.bool_)
                for cut in range(rank, len(sup_s) + 1):
                    sup_cert |= certified_residuals(
                        cast(FloatArray, np.sqrt(beyond + tails[cut])),
                        float(sup_factors[cut - 1]),
                        sub_norms,
                    )
                cert[pending] = sup_cert
        return resid, cert, direct_cert, bounds, rank

    def project_and_certify(
        self,
        vectors: FloatArray,
        *,
        use_superspace: bool = True,
    ) -> tuple[FloatArray, BoolArray, BoolArray, FloatArray, int]:
        """Project `vectors` off col([N, 1]) and certify nonzero residuals.

        Returns `(residuals, certified, direct_certified, bounds, rank)`.
        """
        b_mat = as_2d(vectors)
        self.last_used_cholesky = False
        if self._r_mat is not None:
            p = self.n_features
            m = self.m
            k = int(b_mat.shape[1])
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                norms = cast(FloatArray, np.linalg.norm(b_mat, axis=0))
                rhs = np.empty((m, k), dtype=np.float64, order="F")
                rhs[:p, :] = self._n_arr.T @ b_mat
                rhs[p, :] = b_mat.sum(axis=0)
                beta, info = _dpotrs(self._r_mat, rhs, lower=0, overwrite_b=1)
                if info == 0:
                    resid = cast(FloatArray, b_mat - (self._n_arr @ beta[:p, :] + beta[p, :]))
                    rhs2 = np.empty((m, k), dtype=np.float64, order="F")
                    rhs2[:p, :] = self._n_arr.T @ resid
                    rhs2[p, :] = resid.sum(axis=0)
                    orth_err = cast(FloatArray, np.linalg.norm(rhs2, axis=0) / self._s_min_lo)
                    needs_refine = (~np.isfinite(orth_err)) | (orth_err > 1e-12 * norms)
                    if bool(np.any(needs_refine)):
                        delta, info2 = _dpotrs(self._r_mat, rhs2, lower=0, overwrite_b=1)
                        if info2 == 0:
                            resid = cast(FloatArray, resid - (self._n_arr @ delta[:p, :] + delta[p, :]))
                            rhs3 = np.empty((m, k), dtype=np.float64, order="F")
                            rhs3[:p, :] = self._n_arr.T @ resid
                            rhs3[p, :] = resid.sum(axis=0)
                            orth_err = cast(FloatArray, np.linalg.norm(rhs3, axis=0) / self._s_min_lo)
                    r_norm = cast(FloatArray, np.linalg.norm(resid, axis=0))
                    bounds = cast(FloatArray, self._chol_factor * norms)
                    accurate = (
                        np.isfinite(resid).all(axis=0)
                        & np.isfinite(r_norm)
                        & np.isfinite(orth_err)
                        & np.isfinite(norms)
                        & (norms > 0.0)
                        & (r_norm >= _CHOLESKY_MIN_RESID_RATIO * norms)
                        & (orth_err <= 1e-10 * r_norm)
                    )
                    cert = accurate & np.isfinite(bounds) & (bounds > 0.0) & ((r_norm - orth_err) > bounds)
                    if bool(cert.all()):
                        self.last_used_cholesky = True
                        return resid, cast(BoolArray, cert), cast(BoolArray, cert), bounds, m
        return self._project_and_certify_lstsq(b_mat, use_superspace=use_superspace)

    def classify_pending(self, vectors: FloatArray) -> list[str]:
        """Run exact spectral residual classification on uncertified columns."""
        design = self._get_design()
        if self._svd_rank is not None:
            rank = self._svd_rank
        elif self._r_mat is not None:
            rank = self.m
        else:
            _, _, lstsq_rank, lstsq_s = np.linalg.lstsq(
                design, np.zeros((self.n_rows, 1), dtype=np.float64), rcond=self.rcond
            )
            rank = int(lstsq_rank)
            self._svd_rank = rank
            self._svd_s = cast(FloatArray, lstsq_s)
        return classify_residuals(design, as_2d(vectors), int(rank))


def neutralize_matrix(values: FloatArray, neutralizers: FloatArray, proportion: float = 1.0) -> FloatArray:
    matrix = as_2d(values)
    neutralizer_matrix = as_2d(neutralizers)
    if neutralizer_matrix.size == 0:
        return matrix.copy()
    intercept = np.ones((neutralizer_matrix.shape[0], 1), dtype=np.float64)
    design = np.concatenate([neutralizer_matrix, intercept], axis=1)
    least_squares = np.linalg.lstsq(design, matrix, rcond=1e-6)[0]
    adjustments = proportion * (design @ least_squares)
    return cast(FloatArray, matrix - adjustments)


def neutralize_and_normalize_for_fnc(
    predictions: FloatArray,
    features: FloatArray,
    *,
    projector: DesignProjector | None = None,
    precomputed_pred_gauss: FloatArray | None = None,
    features_all_finite: bool = False,
) -> FloatArray:
    """Rank-Gaussianize, OLS-neutralize, reject numerically zero residuals, and variance-normalize."""
    pred_matrix = as_2d(predictions)
    feature_matrix = as_2d(features)
    n_rows, n_preds = pred_matrix.shape
    out = np.full((n_rows, n_preds), _FLOAT_NAN, dtype=np.float64)
    if n_rows < 2 or n_preds == 0:
        return out
    if feature_matrix.shape[0] != n_rows:
        raise ValueError("predictions and features must have the same number of rows")
    if feature_matrix.shape[1] > 0 and not features_all_finite and not np.isfinite(feature_matrix).all():
        return out

    if precomputed_pred_gauss is not None:
        pred_gauss = as_2d(precomputed_pred_gauss)
    else:
        pred_gauss = gaussianize_centered_rank_matrix(pred_matrix)
    gp_finite = np.isfinite(pred_gauss).all(axis=0)
    with np.errstate(invalid="ignore"):
        gp_std = np.std(pred_gauss, axis=0)
        gp_norm = np.linalg.norm(pred_gauss, axis=0)
    valid_cols = gp_finite & np.isfinite(gp_std) & np.isfinite(gp_norm) & (gp_std > 0.0) & (gp_norm > 0.0)
    if not np.any(valid_cols):
        return out

    valid_gauss = pred_gauss[:, valid_cols]
    if feature_matrix.shape[1] == 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = valid_gauss / gp_std[valid_cols]
        good = np.isfinite(normalized).all(axis=0)
        if np.any(good):
            out[:, np.flatnonzero(valid_cols)[good]] = normalized[:, good]
        return out

    active_projector = projector if projector is not None else DesignProjector(feature_matrix, rcond=_NEUTRALIZER_RCOND)
    resid, certified, direct_cert, bound, rank = active_projector.project_and_certify(
        valid_gauss,
        use_superspace=False,
    )
    used_chol = active_projector.last_used_cholesky
    if rank <= 0 or rank >= n_rows:
        return out

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        resid_std = np.std(resid, axis=0)
        resid_norm = np.linalg.norm(resid, axis=0)
        finite_cols = (
            np.isfinite(resid).all(axis=0) & np.isfinite(resid_std) & np.isfinite(resid_norm) & (resid_std > 0.0)
        )
        direct_ok = finite_cols & direct_cert
        kept = (finite_cols & certified).copy()
        pending = finite_cols & ~kept
        if np.any(pending):
            outcomes = active_projector.classify_pending(valid_gauss[:, pending])
            kept[pending] = np.array([outcome == NONZERO for outcome in outcomes], dtype=bool)
        if not np.any(kept):
            return out
        kept_resid = resid[:, kept].copy()
        kept_cert = direct_ok[kept]
        kept_bound = bound[kept]
        kept_rnorm = resid_norm[kept]
        kept_gnorm = gp_norm[valid_cols][kept]
        chol_tie_checked = used_chol
        if used_chol:
            needs_lstsq = False
            chol_tie_factor: float | None = None
            for col_idx in range(kept_resid.shape[1]):
                if not kept_cert[col_idx]:
                    continue
                coarse_tol = min(float(kept_bound[col_idx]), 1e-6 * float(kept_rnorm[col_idx]))
                if not (math.isfinite(coarse_tol) and coarse_tol > 0.0):
                    continue
                sorted_col = np.sort(kept_resid[:, col_idx])
                diffs = np.diff(sorted_col)
                if not bool(np.any((diffs > 0.0) & (diffs <= coarse_tol))):
                    continue
                if chol_tie_factor is None:
                    chol_tie_factor = active_projector.tie_bound_factor()
                tight_bound = (
                    chol_tie_factor * float(kept_gnorm[col_idx])
                    if chol_tie_factor is not None
                    else float(kept_bound[col_idx])
                )
                tie_tol = min(tight_bound, 1e-6 * float(kept_rnorm[col_idx]))
                if math.isfinite(tie_tol) and tie_tol > 0.0 and bool(np.any((diffs > 0.0) & (diffs <= tie_tol))):
                    needs_lstsq = True
                    break
            if needs_lstsq:
                resid, certified, direct_cert, bound, rank = active_projector._project_and_certify_lstsq(
                    valid_gauss,
                    use_superspace=False,
                )
                if rank <= 0 or rank >= n_rows:
                    return out
                resid_std = np.std(resid, axis=0)
                resid_norm = np.linalg.norm(resid, axis=0)
                finite_cols = (
                    np.isfinite(resid).all(axis=0)
                    & np.isfinite(resid_std)
                    & np.isfinite(resid_norm)
                    & (resid_std > 0.0)
                )
                direct_ok = finite_cols & direct_cert
                kept = (finite_cols & certified).copy()
                pending = finite_cols & ~kept
                if np.any(pending):
                    outcomes = active_projector.classify_pending(valid_gauss[:, pending])
                    kept[pending] = np.array([outcome == NONZERO for outcome in outcomes], dtype=bool)
                if not np.any(kept):
                    return out
                kept_resid = resid[:, kept].copy()
                kept_cert = direct_ok[kept]
                kept_bound = bound[kept]
                kept_rnorm = resid_norm[kept]
                chol_tie_checked = False
        if not chol_tie_checked:
            for col_idx in range(kept_resid.shape[1]):
                if not kept_cert[col_idx]:
                    continue
                tie_tol = min(float(kept_bound[col_idx]), 1e-6 * float(kept_rnorm[col_idx]))
                if not (math.isfinite(tie_tol) and tie_tol > 0.0):
                    continue
                col = kept_resid[:, col_idx]
                order = np.argsort(col, kind="mergesort")
                sorted_col = col[order]
                diffs = np.diff(sorted_col)
                if not np.any((diffs > 0.0) & (diffs <= tie_tol)):
                    continue
                _collapse_sorted_ties_numba(col, order.astype(np.int64, copy=False), tie_tol)
        kept_std = np.std(kept_resid, axis=0)
        normalized = kept_resid / kept_std
    good = np.isfinite(normalized).all(axis=0)
    if not np.any(good):
        return out
    kept_indices = np.flatnonzero(valid_cols)[kept]
    out[:, kept_indices[good]] = normalized[:, good]
    return out


def feature_neutral_corr_matrix(
    predictions: FloatArray,
    features: FloatArray,
    target: FloatArray,
) -> FloatArray:
    normalized = neutralize_and_normalize_for_fnc(predictions, features)
    return numerai_corr_matrix_vs_target(normalized, target)


def feature_exposure_matrices(
    predictions: FloatArray,
    features: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    pred_matrix = as_2d(predictions)
    feature_matrix = as_2d(features)
    n_rows, n_preds = pred_matrix.shape
    if n_rows < 2 or feature_matrix.shape[1] == 0:
        nan_arr = np.full(n_preds, _FLOAT_NAN, dtype=np.float64)
        return nan_arr, nan_arr

    ranked_features = _rank_average_fraction_full_2d(feature_matrix)
    feature_centered = ranked_features - np.mean(ranked_features, axis=0, keepdims=True)
    feature_std = np.std(feature_centered, axis=0, ddof=1)
    valid_features = np.isfinite(feature_std) & (feature_std != 0.0)
    if not np.any(valid_features):
        nan_arr = np.full(n_preds, _FLOAT_NAN, dtype=np.float64)
        return nan_arr, nan_arr

    feature_centered = feature_centered[:, valid_features]
    feature_std = feature_std[valid_features]
    rms = np.empty(n_preds, dtype=np.float64)
    max_abs = np.empty(n_preds, dtype=np.float64)
    for pred_idx in range(n_preds):
        ranked_pred = _rank_average_fraction_full_1d(pred_matrix[:, pred_idx])
        pred_centered = ranked_pred - float(np.mean(ranked_pred))
        pred_std = float(np.std(pred_centered, ddof=1))
        if not np.isfinite(pred_std) or pred_std == 0.0:
            rms[pred_idx] = np.nan
            max_abs[pred_idx] = np.nan
            continue
        corr = (pred_centered @ feature_centered) / ((n_rows - 1) * pred_std * feature_std)
        corr = np.abs(corr[np.isfinite(corr)])
        if corr.size == 0:
            rms[pred_idx] = np.nan
            max_abs[pred_idx] = np.nan
            continue
        rms[pred_idx] = float(np.sqrt(np.mean(np.square(corr))))
        max_abs[pred_idx] = float(np.max(corr))
    return rms, max_abs


__all__ = [
    "DesignProjector",
    "bound_factors",
    "certified_residuals",
    "correlation_contribution_from_gauss_1d",
    "correlation_contribution_matrix",
    "cwmm_matrix_vs_reference",
    "feature_exposure_matrices",
    "feature_neutral_corr_matrix",
    "gather_f32_col_to_f64",
    "gaussianize_centered_rank_vector",
    "numerai_corr_matrix_vs_target",
    "pearson_corr_1d",
    "signed_power_1p5",
    "spearman_corr_1d",
]
