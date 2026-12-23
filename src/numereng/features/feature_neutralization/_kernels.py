"""Low-level Numba and certified LAPACK/BLAS kernels for feature neutralization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numba import njit as _numba_njit
from numpy.typing import NDArray
from scipy.linalg import blas as _scipy_blas
from scipy.linalg import lapack as _scipy_lapack

njit = cast(Any, _numba_njit)

_dsyrk: Any = getattr(_scipy_blas, "dsyrk")
_dpstrf: Any = getattr(_scipy_lapack, "dpstrf")
_dpotri: Any = getattr(_scipy_lapack, "dpotri")
_dtrtrs: Any = getattr(_scipy_lapack, "dtrtrs")
_dpotrs: Any = getattr(_scipy_lapack, "dpotrs")

RCOND = 1e-6
_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0
_TINY = float(np.finfo(np.float64).tiny)
_DEKKER_SPLIT = 134_217_729.0  # 2**27 + 1
_DEKKER_SAFE_MAX = 2.0**480
_GRAM_MIN_ROWS = 64
_GRAM_MAX_KAPPA = 1e3
_GRAM_MAG_MAX = 2.0**200
_GRAM_MAG_MIN = 2.0**-200


@dataclass(frozen=True)
class SpectralBounds:
    """Sound a posteriori spectral bounds produced by the certified Gram-dpstrf solver."""

    s_max_hi: float
    s_min_lo: float
    s_drop_hi: float
    norm_a_frob: float
    piv_kept: NDArray[np.intp] | None = None
    piv_dropped: NDArray[np.intp] | None = None
    w_mat: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class CertifiedOlsResult:
    """Certified OLS projection output matching truncated-SVD `rcond=1e-6`."""

    coeffs: NDArray[np.float64]
    z_hat: NDArray[np.float64]
    g_hat: NDArray[np.float64]
    kept: int
    spectral_bounds: SpectralBounds


@njit(cache=True)
def group_codes_i64(codes: NDArray[np.int64], n_groups: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Group non-negative integer codes `0..n_groups-1` into `(offsets, order)` in O(N) time."""
    n = codes.shape[0]
    counts = np.zeros(n_groups, dtype=np.int64)
    for i in range(n):
        counts[codes[i]] += 1
    offsets = np.empty(n_groups + 1, dtype=np.int64)
    offsets[0] = 0
    for g in range(n_groups):
        offsets[g + 1] = offsets[g] + counts[g]
    cursor = offsets[:-1].copy()
    order = np.empty(n, dtype=np.int64)
    for i in range(n):
        g = codes[i]
        pos = cursor[g]
        order[pos] = i
        cursor[g] = pos + 1
    return offsets, order


@njit(cache=True)
def scan_f32_finiteness(arr: NDArray[np.float32]) -> int:
    """Return 0 if all finite, 1 if NaN present (no inf), 2 if +/-inf present."""
    has_nan = False
    for i in range(arr.shape[0]):
        v = arr[i]
        if np.isnan(v):
            has_nan = True
        elif not np.isfinite(v):
            return 2
    return 1 if has_nan else 0


@njit(cache=True)
def scan_f64_finiteness(arr: NDArray[np.float64]) -> int:
    """Return 0 if all finite, 1 if NaN present (no inf), 2 if +/-inf present."""
    has_nan = False
    for i in range(arr.shape[0]):
        v = arr[i]
        if np.isnan(v):
            has_nan = True
        elif not np.isfinite(v):
            return 2
    return 1 if has_nan else 0


@njit(cache=True)
def scan_and_gather_4_f32_by_order(
    s0: NDArray[np.float32],
    s1: NDArray[np.float32],
    s2: NDArray[np.float32],
    s3: NDArray[np.float32],
    order: NDArray[np.int32],
    d0: NDArray[np.float32],
    d1: NDArray[np.float32],
    d2: NDArray[np.float32],
    d3: NDArray[np.float32],
) -> bool:
    """4-column batched finiteness check, NaN->0 fill, and gather sharing each `order[i]` load."""
    n = order.shape[0]
    bad = False
    z = np.float32(0.0)
    for i in range(n):
        idx = order[i]
        v0 = s0[idx]
        v1 = s1[idx]
        v2 = s2[idx]
        v3 = s3[idx]
        d0[i] = v0
        d1[i] = v1
        d2[i] = v2
        d3[i] = v3
        # IEEE-754: (v - v) is +0.0 iff v is finite, else NaN; sum == 0.0 iff all 4 are finite.
        if not ((v0 - v0) + (v1 - v1) + (v2 - v2) + (v3 - v3) == z):
            if not (v0 - v0 == z):
                if np.isnan(v0):
                    d0[i] = z
                else:
                    bad = True
            if not (v1 - v1 == z):
                if np.isnan(v1):
                    d1[i] = z
                else:
                    bad = True
            if not (v2 - v2 == z):
                if np.isnan(v2):
                    d2[i] = z
                else:
                    bad = True
            if not (v3 - v3 == z):
                if np.isnan(v3):
                    d3[i] = z
                else:
                    bad = True
    return not bad


@njit(cache=True)
def scan_and_gather_f32_by_order(
    src: NDArray[np.float32],
    order: NDArray[np.int32],
    dst_col: NDArray[np.float32],
) -> bool:
    """Single-pass finiteness check, NaN->0 fill, and era-order gather for a float32 column.

    `order` must be a bijection on `0..len(src)-1` so every element of `src` is validated.
    Returns `False` if any +/-inf is encountered.
    """
    n = order.shape[0]
    bad = False
    for i in range(n):
        v = src[order[i]]
        # IEEE-754: `v - v == 0.0` holds iff `v` is finite (False for NaN and +/-Inf).
        if v - v == 0.0:
            dst_col[i] = v
        elif np.isnan(v):
            dst_col[i] = np.float32(0.0)
        else:
            bad = True
    return not bad


@njit(cache=True)
def scan_and_gather_f64_by_order(
    src: NDArray[np.float64],
    order: NDArray[np.int32],
    dst_col: NDArray[np.float64],
) -> bool:
    """Single-pass finiteness check, NaN->0 fill, and era-order gather for a float64 column."""
    n = order.shape[0]
    bad = False
    for i in range(n):
        v = src[order[i]]
        if v - v == 0.0:
            dst_col[i] = v
        elif np.isnan(v):
            dst_col[i] = 0.0
        else:
            bad = True
    return not bad


@njit(cache=True)
def gather_f32_col_row_sq(
    src: NDArray[np.float32],
    pos: NDArray[np.int64],
    dst_col: NDArray[np.float64],
    row_sq: NDArray[np.float64],
    zero_fill_nan: bool,
) -> float:
    """Gather float32 column elements at `pos` into float64 `dst_col`, accumulating `row_sq` and returning `max_abs`."""
    n = pos.shape[0]
    max_a = 0.0
    if zero_fill_nan:
        for i in range(n):
            v = np.float64(src[pos[i]])
            if np.isnan(v):
                v = 0.0
            dst_col[i] = v
            av = abs(v)
            if av > max_a:
                max_a = av
            row_sq[i] += v * v
    else:
        for i in range(n):
            v = np.float64(src[pos[i]])
            dst_col[i] = v
            av = abs(v)
            if av > max_a:
                max_a = av
            row_sq[i] += v * v
    return max_a


@njit(cache=True)
def gather_f64_col_row_sq(
    src: NDArray[np.float64],
    pos: NDArray[np.int64],
    dst_col: NDArray[np.float64],
    row_sq: NDArray[np.float64],
    zero_fill_nan: bool,
) -> float:
    """Gather float64 column elements at `pos` into float64 `dst_col`, accumulating `row_sq` and returning `max_abs`."""
    n = pos.shape[0]
    max_a = 0.0
    if zero_fill_nan:
        for i in range(n):
            v = src[pos[i]]
            if np.isnan(v):
                v = 0.0
            dst_col[i] = v
            av = abs(v)
            if av > max_a:
                max_a = av
            row_sq[i] += v * v
    else:
        for i in range(n):
            v = src[pos[i]]
            dst_col[i] = v
            av = abs(v)
            if av > max_a:
                max_a = av
            row_sq[i] += v * v
    return max_a


@njit(cache=True)
def upper_tri_inspect(mat: NDArray[np.float64], mode: int) -> tuple[bool, float, float]:
    """Inspect upper triangle (`i <= j`) of square `mat`.

    mode 0: return `(all_finite, upper_frob_sq, sym_1norm)` without modifying `mat`.
    mode 1: zero strict lower triangle in-place; return `(all_finite, upper_frob_sq, 0.0)`.
    mode 2: mirror upper triangle into strict lower in-place; return `(all_finite, full_sym_frob_sq, sym_1norm)`.
    mode 3: return `(all_finite, upper_frob_sq, 0.0)` without modifying `mat` or computing column norms.
    """
    m = mat.shape[0]
    if mode == 3:
        frob_sq = 0.0
        for j in range(m):
            for i in range(j + 1):
                v = mat[i, j]
                if not np.isfinite(v):
                    return False, 0.0, 0.0
                frob_sq += v * v
        if not np.isfinite(frob_sq):
            return False, 0.0, 0.0
        return True, frob_sq, 0.0
    if mode == 1:
        frob_sq = 0.0
        for j in range(m):
            for i in range(j + 1):
                v = mat[i, j]
                if not np.isfinite(v):
                    return False, 0.0, 0.0
                frob_sq += v * v
            for i in range(j + 1, m):
                mat[i, j] = 0.0
        if not np.isfinite(frob_sq):
            return False, 0.0, 0.0
        return True, frob_sq, 0.0

    col_sums = np.zeros(m, dtype=np.float64)
    frob_sq = 0.0
    for j in range(m):
        for i in range(j):
            v = mat[i, j]
            if not np.isfinite(v):
                return False, 0.0, 0.0
            if mode == 2:
                mat[j, i] = v
                frob_sq += 2.0 * v * v
            else:
                frob_sq += v * v
            av = abs(v)
            col_sums[j] += av
            col_sums[i] += av
        d = mat[j, j]
        if not np.isfinite(d):
            return False, 0.0, 0.0
        frob_sq += d * d
        col_sums[j] += abs(d)
    max_sum = 0.0
    for j in range(m):
        s = col_sums[j]
        if s > max_sum:
            max_sum = s
    if not (np.isfinite(frob_sq) and np.isfinite(max_sum)):
        return False, 0.0, 0.0
    return True, frob_sq, max_sum


@njit(cache=True)
def compensated_z_and_g_f(
    design: NDArray[np.float64],
    coeffs: NDArray[np.float64],
    y_col: NDArray[np.float64],
) -> tuple[bool, float, float, float, float, float, float, float]:
    """Strict IEEE-754 Dekker/Knuth compensated residual and normal-equation gradient for F-contiguous `design`.

    Returns `(ok, norm_g, norm_e_hi, norm_e_err, norm_z_lo, z_inf, max_row_norm, norm_beta)`.
    """
    n, m = design.shape
    split = _DEKKER_SPLIT
    safe_max = _DEKKER_SAFE_MAX

    z_hi = np.zeros(n, dtype=np.float64)
    z_lo = np.zeros(n, dtype=np.float64)
    row_sq = np.zeros(n, dtype=np.float64)

    beta_sq = 0.0
    for j in range(m):
        bj = coeffs[j]
        beta_sq += bj * bj
        if bj == 0.0:
            for i in range(n):
                a = design[i, j]
                row_sq[i] += a * a
            continue
        cb = split * bj
        b_hi = cb - (cb - bj)
        b_lo = bj - b_hi
        for i in range(n):
            a = design[i, j]
            row_sq[i] += a * a
            p = a * bj
            ca = split * a
            a_hi = ca - (ca - a)
            a_lo = a - a_hi
            pe = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
            s = z_hi[i] + p
            v = s - z_hi[i]
            se = (z_hi[i] - (s - v)) + (p - v)
            z_hi[i] = s
            z_lo[i] += se + pe

    e_hi = np.empty(n, dtype=np.float64)
    e_hi_hi = np.empty(n, dtype=np.float64)
    e_hi_lo = np.empty(n, dtype=np.float64)
    e_lo = np.empty(n, dtype=np.float64)
    e_hi_sq = 0.0
    e_err_sq = 0.0
    z_lo_sq = 0.0
    z_inf = 0.0
    max_row_sq = 0.0
    for i in range(n):
        zhi = z_hi[i]
        zlo = z_lo[i]
        if not (np.isfinite(zhi) and np.isfinite(zlo)):
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        az = abs(zhi + zlo)
        if az > z_inf:
            z_inf = az
        rs = row_sq[i]
        if rs > max_row_sq:
            max_row_sq = rs
        yi = y_col[i]
        nz = -zhi
        s = yi + nz
        v = s - yi
        ee = (yi - (s - v)) + (nz - v)
        if not np.isfinite(s) or abs(s) > safe_max:
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        e_hi[i] = s
        ce = split * s
        ehi_h = ce - (ce - s)
        e_hi_hi[i] = ehi_h
        e_hi_lo[i] = s - ehi_h
        elo = ee - zlo
        if not np.isfinite(elo):
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        e_lo[i] = elo
        e_hi_sq += s * s
        e_err_sq += ee * ee
        z_lo_sq += zlo * zlo

    g_sq = 0.0
    for j in range(m):
        sh = 0.0
        sl_p = 0.0
        sl_pe = 0.0
        sl_lo = 0.0
        for i in range(n):
            a = design[i, j]
            eh = e_hi[i]
            p = a * eh
            ca = split * a
            a_hi = ca - (ca - a)
            a_lo = a - a_hi
            eh_h = e_hi_hi[i]
            eh_l = e_hi_lo[i]
            pe = ((a_hi * eh_h - p) + a_hi * eh_l + a_lo * eh_h) + a_lo * eh_l
            s = sh + p
            v = s - sh
            se = (sh - (s - v)) + (p - v)
            sh = s
            sl_p += se
            sl_pe += pe
            sl_lo += a * e_lo[i]
        gj = sh + ((sl_p + sl_pe) + sl_lo)
        if not np.isfinite(gj):
            return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        g_sq += gj * gj

    if not (
        np.isfinite(g_sq)
        and np.isfinite(e_hi_sq)
        and np.isfinite(e_err_sq)
        and np.isfinite(z_lo_sq)
        and np.isfinite(max_row_sq)
        and np.isfinite(beta_sq)
    ):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    return (
        True,
        math.sqrt(g_sq),
        math.sqrt(e_hi_sq),
        math.sqrt(e_err_sq),
        math.sqrt(z_lo_sq),
        z_inf,
        math.sqrt(max_row_sq),
        math.sqrt(beta_sq),
    )


@njit(cache=True)
def compensated_drop_frob_norm_indexed(
    design: NDArray[np.float64],
    piv_kept: NDArray[np.intp],
    piv_dropped: NDArray[np.intp],
    w_mat: NDArray[np.float64],
) -> tuple[bool, float]:
    """Compute compensated `||design[:, piv_dropped] - design[:, piv_kept] @ W||_F` without copying `B` or `C`."""
    n = design.shape[0]
    kept = piv_kept.shape[0]
    dropped = piv_dropped.shape[0]
    split = _DEKKER_SPLIT
    scale = 0.0
    sumsq = 1.0
    s_hi = np.empty(n, dtype=np.float64)
    s_lo = np.empty(n, dtype=np.float64)
    for col_idx in range(dropped):
        for i in range(n):
            s_hi[i] = 0.0
            s_lo[i] = 0.0
        for j in range(kept):
            wj = w_mat[j, col_idx]
            if wj == 0.0:
                continue
            cw = split * wj
            w_hi = cw - (cw - wj)
            w_lo = wj - w_hi
            bj_col = piv_kept[j]
            for i in range(n):
                a = design[i, bj_col]
                p = a * wj
                ca = split * a
                a_hi = ca - (ca - a)
                a_lo = a - a_hi
                pe = ((a_hi * w_hi - p) + a_hi * w_lo + a_lo * w_hi) + a_lo * w_lo
                s = s_hi[i] + p
                v = s - s_hi[i]
                se = (s_hi[i] - (s - v)) + (p - v)
                s_hi[i] = s
                s_lo[i] += se + pe
        c_col = piv_dropped[col_idx]
        for i in range(n):
            ci = design[i, c_col]
            ns = -s_hi[i]
            eh = ci + ns
            v = eh - ci
            ee = (ci - (eh - v)) + (ns - v)
            etot = eh + (ee - s_lo[i])
            if not np.isfinite(etot):
                return False, 0.0
            abs_e = abs(etot)
            if abs_e > 0.0:
                if scale < abs_e:
                    ratio = scale / abs_e
                    sumsq = 1.0 + sumsq * (ratio * ratio)
                    scale = abs_e
                else:
                    ratio = abs_e / scale
                    sumsq += ratio * ratio
    if scale == 0.0:
        return True, 0.0
    norm_val = scale * math.sqrt(sumsq)
    if not np.isfinite(norm_val):
        return False, 0.0
    return True, norm_val


def _safe_frob_norm(values: NDArray[np.float64]) -> float:
    """Overflow/underflow-safe Frobenius norm of any finite float64 array (down to subnormals)."""
    if values.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(values)))
    if max_abs == 0.0:
        return 0.0
    if not math.isfinite(max_abs):
        return float("inf")
    _, exp = math.frexp(max_abs)
    return float(math.ldexp(float(np.linalg.norm(np.ldexp(values, -exp))), exp))


def solve_ols_certified(
    design: NDArray[np.float64],
    y_work: NDArray[np.float64],
    *,
    rcond: float = RCOND,
    max_a: float | None = None,
) -> CertifiedOlsResult | None:
    """Fast BLAS-3 Gram (`dsyrk`) + pivoted Cholesky (`dpstrf`) OLS solver with rigorous a posteriori certificates.

    Handles both full-rank and exact rank-deficient (collinear/duplicate/constant) designs when well-conditioned
    (`kappa_hi <= 1e3`) with a proven gap around `rcond` (`s_min_lo > 10*rcond*s_max_hi` and
    `s_drop_hi <= 1e-2*rcond*s_max_lo`) and verified residual orthogonality
    (`||A^T e||_2 / s_min_lo <= 1e-10 * ||y||_2`).
    Returns `None` on any borderline, ill-conditioned, wide, tiny, or extreme-magnitude input so the caller
    falls back cleanly to `np.linalg.lstsq`.
    """
    n, m = design.shape
    if n < _GRAM_MIN_ROWS or m <= 0 or m > n:
        return None
    if m * _UNIT_ROUNDOFF >= 0.05 or n * _UNIT_ROUNDOFF >= 0.05:
        return None

    is_1d = y_work.ndim == 1
    if not is_1d and y_work.ndim != 2:
        return None
    if y_work.shape[0] != n:
        return None

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        max_a_val = float(np.max(np.abs(design))) if max_a is None else max_a
        if not (math.isfinite(max_a_val) and _GRAM_MAG_MIN <= max_a_val <= _GRAM_MAG_MAX):
            return None
        max_y = float(np.max(np.abs(y_work))) if y_work.size else 0.0
        if not math.isfinite(max_y) or (max_y > 0.0 and not (_GRAM_MAG_MIN <= max_y <= _GRAM_MAG_MAX)):
            return None

        a_f = design if design.flags.f_contiguous else np.asfortranarray(design, dtype=np.float64)
        gram = cast(NDArray[np.float64], _dsyrk(1.0, a_f, lower=0, trans=1))
        diag_g = np.diag(gram).copy()
        if not (bool(np.isfinite(diag_g).all()) and bool((diag_g >= 0.0).all())):
            return None
        frob_sq = float(np.sum(diag_g))
        max_diag = float(np.max(diag_g))
        if not (math.isfinite(frob_sq) and frob_sq > 0.0 and math.isfinite(max_diag) and max_diag > 0.0):
            return None

        g_fin, _, g_1_norm = upper_tri_inspect(gram, 0)
        if not g_fin:
            return None

        tol = 1e-12 * max_diag
        chol_raw, piv_1based, rank, info = _dpstrf(gram, tol=tol, lower=0, overwrite_a=1)
        rank_i = int(rank)
        if int(info) < 0 or rank_i <= 0 or rank_i > m:
            return None

        piv0 = np.asarray(piv_1based, dtype=np.intp) - 1
        piv_kept = piv0[:rank_i]
        piv_dropped = piv0[rank_i:]

        r1 = (
            chol_raw
            if (rank_i == m and chol_raw.dtype == np.float64 and chol_raw.flags.f_contiguous)
            else np.asfortranarray(chol_raw[:rank_i, :rank_i], dtype=np.float64)
        )
        r1_fin, r1_frob_sq, _ = upper_tri_inspect(r1, 3)
        if not (r1_fin and r1_frob_sq > 0.0):
            return None

        # Compute upper triangle of S = R1^{-1} @ R1^{-T} directly in one LAPACK call (dtrtri + dlauum).
        s_mat_raw, info2 = _dpotri(r1, lower=0, overwrite_c=0)
        if int(info2) != 0:
            return None
        s_mat = (
            s_mat_raw
            if (s_mat_raw.dtype == np.float64 and s_mat_raw.flags.f_contiguous)
            else np.asfortranarray(s_mat_raw, dtype=np.float64)
        )
        s_fin, _, s_1_norm = upper_tri_inspect(s_mat, 0)
        if not s_fin:
            return None
        diag_s = np.diag(s_mat)
        if not bool((diag_s >= 0.0).all()):
            return None
        tr_s = float(np.sum(diag_s))

        gamma_n = (n * _UNIT_ROUNDOFF) / (1.0 - n * _UNIT_ROUNDOFF)
        gamma_m = (m * _UNIT_ROUNDOFF) / (1.0 - m * _UNIT_ROUNDOFF)
        gamma_k = (rank_i * _UNIT_ROUNDOFF) / (1.0 - rank_i * _UNIT_ROUNDOFF)

        # trace(R1_inv @ R1_inv^T) == ||R1_inv||_F^2, so trace(S_hat)/(1 - gamma_k) soundly bounds ||R1_inv||_F^2.
        ri_frob_sq = tr_s / (1.0 - gamma_k) + float(rank_i * rank_i) * _TINY
        if not (math.isfinite(ri_frob_sq) and ri_frob_sq > 0.0):
            return None
        if 4.0 * gamma_m * math.sqrt(r1_frob_sq * ri_frob_sq) >= 0.01:
            return None

        norm_a_frob = math.sqrt(frob_sq / (1.0 - gamma_n) + float(m * n) * _TINY)
        eta_g = gamma_n * norm_a_frob * norm_a_frob + float(m * n) * _TINY
        s_max_hi = min(norm_a_frob, math.sqrt(g_1_norm + eta_g))
        s_max_lo_sq = (1.0 - gamma_n) * max_diag - float(n) * _TINY
        if not (
            math.isfinite(norm_a_frob)
            and math.isfinite(s_max_hi)
            and s_max_hi > 0.0
            and math.isfinite(s_max_lo_sq)
            and s_max_lo_sq > 0.0
        ):
            return None
        s_max_lo = math.sqrt(s_max_lo_sq)

        x_frob_sq = max(frob_sq, r1_frob_sq)
        eta = 8.0 * (n + m) * _UNIT_ROUNDOFF * x_frob_sq + float(m * n) * _TINY
        if not math.isfinite(eta):
            return None

        # Sound upper bound on ||R1^{-1}||_2^2 via symmetric 1-norm of S = R1^{-1} @ R1^{-T};
        # compute S^2 = S @ S.T lazily only if S alone does not certify kappa_hi and the rcond gap.
        s_bound = min(ri_frob_sq, s_1_norm)
        s_err_pad = gamma_k * ri_frob_sq + float(rank_i * rank_i) * _TINY
        ri_2_hi_sq = (1.01 * 1.01) * (s_bound + s_err_pad)
        s_min_lo = 0.0
        s1_certified = False
        if math.isfinite(ri_2_hi_sq) and ri_2_hi_sq > 0.0:
            s_min_r_sq = 1.0 / ri_2_hi_sq
            if math.isfinite(s_min_r_sq) and s_min_r_sq > 2.0 * eta:
                s_min_lo = math.sqrt(s_min_r_sq - eta)
                kappa_hi = s_max_hi / s_min_lo
                if math.isfinite(kappa_hi) and kappa_hi <= _GRAM_MAX_KAPPA and s_min_lo > 10.0 * rcond * s_max_hi:
                    s1_certified = True

        if not s1_certified:
            s_fin2, s_frob_sq, _ = upper_tri_inspect(s_mat, 2)
            if not s_fin2:
                return None
            s2_mat = cast(NDArray[np.float64], _dsyrk(1.0, s_mat, lower=0, trans=0))
            s2_fin, _, s2_1_norm = upper_tri_inspect(s2_mat, 0)
            if not s2_fin:
                return None
            s2_bound = math.sqrt(s2_1_norm + gamma_k * s_frob_sq + float(rank_i) * _TINY)
            if math.isfinite(s2_bound) and s2_bound < s_bound:
                s_bound = s2_bound
            ri_2_hi_sq = (1.01 * 1.01) * (s_bound + s_err_pad)
            if not (math.isfinite(ri_2_hi_sq) and ri_2_hi_sq > 0.0):
                return None
            s_min_r_sq = 1.0 / ri_2_hi_sq
            if not (math.isfinite(s_min_r_sq) and s_min_r_sq > 2.0 * eta):
                return None
            s_min_lo = math.sqrt(s_min_r_sq - eta)
            kappa_hi = s_max_hi / s_min_lo
            if not (math.isfinite(kappa_hi) and kappa_hi <= _GRAM_MAX_KAPPA and s_min_lo > 10.0 * rcond * s_max_hi):
                return None

        # Solve normal equations on pivoted basis first so `a_f @ [W, coeffs]` fuses into one BLAS-3 dgemm
        # whenever `rank_i < m`.
        aty = a_f.T @ y_work
        rhs_b = aty[piv_kept] if is_1d else np.asfortranarray(aty[piv_kept], dtype=np.float64)
        beta_b, info4 = _dpotrs(r1, rhs_b, lower=0, overwrite_b=1)
        if int(info4) != 0 or not bool(np.isfinite(beta_b).all()):
            return None

        k_y = 1 if is_1d else y_work.shape[1]
        coeffs = np.zeros((m,) if is_1d else (m, k_y), dtype=np.float64)
        coeffs[piv_kept] = beta_b

        # Eckart-Young certificate proving every dropped singular value lies strictly below rcond * s_max.
        s_drop_hi = 0.0
        w_mat: NDArray[np.float64] | None = None
        if rank_i < m:
            dropped = m - rank_i
            r2 = np.asfortranarray(chol_raw[:rank_i, rank_i:], dtype=np.float64)
            w_raw, info3 = _dtrtrs(r1, r2, lower=0, trans=0, unitdiag=0, overwrite_b=1)
            if int(info3) != 0 or not bool(np.isfinite(w_raw).all()):
                return None
            w_mat = np.asarray(w_raw, dtype=np.float64)
            rhs_fused = np.zeros((m, dropped + k_y), dtype=np.float64, order="F")
            rhs_fused[piv_kept, :dropped] = w_mat
            if is_1d:
                rhs_fused[:, dropped] = coeffs
            else:
                rhs_fused[:, dropped:] = coeffs
            prod_fused = a_f @ rhs_fused
            bw = prod_fused[:, :dropped]
            z_hat = prod_fused[:, dropped] if is_1d else prod_fused[:, dropped:]
            c_cols = a_f[:, piv_dropped]
            e_drop = c_cols - bw
            if not bool(np.isfinite(e_drop).all()):
                return None
            norm_e_drop = _safe_frob_norm(e_drop)
            norm_b = math.sqrt(float(np.sum(diag_g[piv_kept])) / (1.0 - gamma_n) + float(rank_i * n) * _TINY)
            norm_c = _safe_frob_norm(c_cols)
            norm_w = _safe_frob_norm(w_mat)
            col_norms_hi = np.sqrt(diag_g[piv_kept] / (1.0 - gamma_n) + float(n) * _TINY)
            bw_mul_bound = norm_b * norm_w
            col_mul_bound = _safe_frob_norm(col_norms_hi @ np.abs(w_mat)) / (1.0 - 2.0 * gamma_k)
            if math.isfinite(col_mul_bound) and col_mul_bound < bw_mul_bound:
                bw_mul_bound = col_mul_bound
            norm_bw = _safe_frob_norm(bw)
            s_drop_hi = (
                norm_e_drop
                + gamma_m * bw_mul_bound
                + _UNIT_ROUNDOFF * (norm_c + norm_bw)
                + math.sqrt(float(n * dropped)) * float(m) * _TINY
            )
            if not (
                math.isfinite(s_drop_hi)
                and s_drop_hi <= 1e-2 * rcond * s_max_lo
                and norm_e_drop <= 1e-11 * s_min_lo
                and s_drop_hi <= 1e-9 * s_min_lo
            ):
                return None
        else:
            z_hat = a_f @ coeffs

        e_hat = y_work - z_hat
        g_all = a_f.T @ e_hat
        if not (bool(np.isfinite(z_hat).all()) and bool(np.isfinite(g_all).all())):
            return None

        # Always run 1 step of iterative refinement so outlier rows cannot mask cancellation error in other rows.
        if is_1d:
            y_norm = float(np.linalg.norm(y_work))
            e_norm = float(np.linalg.norm(e_hat))
            g_norm = float(np.linalg.norm(g_all))
            e_cur = e_hat
            if g_norm > 0.0:
                rhs_ir = g_all[piv_kept]
                delta_b, info5 = _dpotrs(r1, rhs_ir, lower=0, overwrite_b=1)
                if int(info5) == 0 and bool(np.isfinite(delta_b).all()):
                    coeffs_ir = coeffs.copy()
                    coeffs_ir[piv_kept] += delta_b
                    z_ir = a_f @ coeffs_ir
                    e_ir = y_work - z_ir
                    g_ir = a_f.T @ e_ir
                    if bool(np.isfinite(z_ir).all()) and bool(np.isfinite(g_ir).all()):
                        g_ir_norm = float(np.linalg.norm(g_ir))
                        if g_ir_norm <= g_norm:
                            coeffs, z_hat, g_all, g_norm = coeffs_ir, z_ir, g_ir, g_ir_norm
                            e_cur = e_ir
                            e_norm = float(np.linalg.norm(e_ir))
            ref_norm = min(y_norm, e_norm)
            if ref_norm > 0.0:
                err_est = g_norm / s_min_lo
                if not (math.isfinite(err_est) and err_est <= 1e-10 * ref_norm):
                    return None
                if err_est > 1e-13 * ref_norm:
                    med_e = float(np.median(np.abs(e_cur)))
                    if med_e > 0.0 and err_est > 1e-9 * med_e:
                        return None
            elif y_norm > 0.0 and g_norm > 0.0:
                return None
        else:
            y_norms = np.linalg.norm(y_work, axis=0)
            e_norms = np.linalg.norm(e_hat, axis=0)
            g_norms = np.linalg.norm(g_all, axis=0)
            e_cur_2d = e_hat
            if bool(np.any(g_norms > 0.0)):
                rhs_ir = np.asfortranarray(g_all[piv_kept], dtype=np.float64)
                delta_b, info5 = _dpotrs(r1, rhs_ir, lower=0, overwrite_b=1)
                if int(info5) == 0 and bool(np.isfinite(delta_b).all()):
                    coeffs_ir = coeffs.copy()
                    coeffs_ir[piv_kept] += delta_b
                    z_ir = a_f @ coeffs_ir
                    e_ir = y_work - z_ir
                    g_ir = a_f.T @ e_ir
                    if bool(np.isfinite(z_ir).all()) and bool(np.isfinite(g_ir).all()):
                        g_new_n = np.linalg.norm(g_ir, axis=0)
                        improved = g_new_n <= g_norms
                        if bool(np.any(improved)):
                            coeffs[:, improved] = coeffs_ir[:, improved]
                            z_hat[:, improved] = z_ir[:, improved]
                            g_all[:, improved] = g_ir[:, improved]
                            g_norms = np.where(improved, g_new_n, g_norms)
                            if e_cur_2d is e_hat:
                                e_cur_2d = e_hat.copy()
                            e_cur_2d[:, improved] = e_ir[:, improved]
                            e_norms = np.where(improved, np.linalg.norm(e_ir, axis=0), e_norms)
            ref_norms = np.minimum(y_norms, e_norms)
            nz = ref_norms > 0.0
            if bool(np.any(nz)):
                err_ests = g_norms[nz] / s_min_lo
                if not bool(np.all(np.isfinite(err_ests) & (err_ests <= 1e-10 * ref_norms[nz]))):
                    return None
                check_cols = np.flatnonzero(nz & ((g_norms / s_min_lo) > 1e-13 * ref_norms))
                for col_j in check_cols:
                    med_e = float(np.median(np.abs(e_cur_2d[:, col_j])))
                    if med_e > 0.0 and (g_norms[col_j] / s_min_lo) > 1e-9 * med_e:
                        return None
            if bool(np.any((~nz) & (y_norms > 0.0) & (g_norms > 0.0))):
                return None

    return CertifiedOlsResult(
        coeffs=coeffs,
        z_hat=z_hat,
        g_hat=g_all,
        kept=rank_i,
        spectral_bounds=SpectralBounds(
            s_max_hi=s_max_hi,
            s_min_lo=s_min_lo,
            s_drop_hi=s_drop_hi,
            norm_a_frob=norm_a_frob,
            piv_kept=piv_kept,
            piv_dropped=piv_dropped if rank_i < m else None,
            w_mat=w_mat,
        ),
    )


@njit(cache=True)
def check_pred_dups_by_group_i64(
    offsets: NDArray[np.int64],
    order: NDArray[np.int64],
    t_codes: NDArray[np.int64],
    n_vocab: int,
) -> bool:
    """Return True iff any group in `(offsets, order)` contains duplicate `t_codes`."""
    seen = np.full(n_vocab, -1, dtype=np.int64)
    n_groups = offsets.shape[0] - 1
    for g in range(n_groups):
        s = offsets[g]
        e = offsets[g + 1]
        for k in range(s, e):
            tc = t_codes[order[k]]
            if seen[tc] == g:
                return True
            seen[tc] = g
    return False


@njit(cache=True)
def check_bench_dups_i32(
    b_tc: NDArray[np.int32],
    bench_stamp: NDArray[np.int32],
    stamp_id: int,
) -> int:
    """Check one benchmark date's vocab-indexed codes for duplicates or unmatched (-1) entries.

    Returns 0 if all codes are valid & unique, 1 if duplicate found, 2 if any `-1` unmatched code present.
    """
    n_b = b_tc.shape[0]
    for j in range(n_b):
        tc = b_tc[j]
        if tc < 0:
            return 2
        if bench_stamp[tc] == stamp_id:
            return 1
        bench_stamp[tc] = stamp_id
    return 0


@njit(cache=True)
def align_and_project_bench_date_f64(
    p_rows: NDArray[np.int64],
    p_tc: NDArray[np.int64],
    y_all: NDArray[np.float64],
    b_tc: NDArray[np.int32],
    b_vals: NDArray[np.float64],
    proportion: float,
    out: NDArray[np.float64],
    pred_stamp: NDArray[np.int32],
    bench_pos_map: NDArray[np.int64],
    bench_stamp: NDArray[np.int32],
    stamp_id: int,
    y_date_buf: NDArray[np.float64],
    b_date_buf: NDArray[np.float64],
) -> tuple[int, int]:
    """Align one benchmark date in exact prediction row order and apply closed-form O(n) 1-feature + intercept OLS.

    Status codes `(rc, info)`:
      0: ok (results written to `out[p_rows]`)
      1: duplicate benchmark ticker (`unity_identity_null_or_duplicate`)
      2: universe mismatch (`serving_unity_benchmark_universe_mismatch`)
      3: benchmark NaN count `info` (`serving_live_benchmark_values_missing`)
      4: benchmark +/-inf (`serving_live_benchmark_nonfinite`)
      5: prediction non-finite (`serving_neutralization_nonfinite_input`)
      6: constant prediction (`serving_neutralization_constant_prediction`)
      7: borderline `rcond`/magnitude/cancellation/n<=1 fallback to `np.linalg.lstsq`
      8: non-finite output (`serving_neutralization_nonfinite_output`)
      9: unmatched `-1` benchmark ticker code present (caller checks raw duplicates then raises universe mismatch)
    """
    n_p = p_rows.shape[0]
    n_b = b_tc.shape[0]
    for k in range(n_p):
        tc = p_tc[p_rows[k]]
        pred_stamp[tc] = stamp_id

    mismatch = n_b != n_p
    for j in range(n_b):
        tc = b_tc[j]
        if tc < 0:
            return 9, 0
        if bench_stamp[tc] == stamp_id:
            return 1, 0
        bench_stamp[tc] = stamp_id
        bench_pos_map[tc] = j
        if pred_stamp[tc] != stamp_id:
            mismatch = True
    if mismatch:
        return 2, 0

    # Gather both benchmark and prediction values strictly in prediction row order `k = 0..n_p-1`
    # so every reduction is bit-for-bit invariant to benchmark sidecar row permutation.
    nan_b = 0
    inf_b = False
    b_sum = 0.0
    b_max_abs = 0.0
    for k in range(n_p):
        tc = p_tc[p_rows[k]]
        bv = b_vals[bench_pos_map[tc]]
        b_date_buf[k] = bv
        if np.isnan(bv):
            nan_b += 1
        elif not np.isfinite(bv):
            inf_b = True
        else:
            ab = abs(bv)
            if ab > b_max_abs:
                b_max_abs = ab
        b_sum += bv
    if nan_b > 0:
        return 3, nan_b
    if inf_b:
        return 4, 0

    y_min = np.inf
    y_max = -np.inf
    y_max_abs = 0.0
    y_sum = 0.0
    for k in range(n_p):
        yv = y_all[p_rows[k]]
        if not np.isfinite(yv):
            return 5, 0
        y_date_buf[k] = yv
        if yv < y_min:
            y_min = yv
        if yv > y_max:
            y_max = yv
        ay = abs(yv)
        if ay > y_max_abs:
            y_max_abs = ay
        y_sum += yv
    if n_p > 1 and y_min == y_max:
        return 6, 0

    if n_p <= 1 or b_max_abs > 1e60 or y_max_abs > 1e60 or (y_max_abs > 0.0 and y_max_abs < 1e-60):
        return 7, 0

    b_mean = b_sum / n_p
    y_mean = y_sum / n_p
    b_ss = 0.0
    by_dot = 0.0
    y_ss = 0.0
    for k in range(n_p):
        bc = b_date_buf[k] - b_mean
        yc = y_date_buf[k] - y_mean
        b_ss += bc * bc
        by_dot += bc * yc
        y_ss += yc * yc

    if n_p > 1 and y_ss == 0.0:
        return 7, 0

    y_total_sq = y_ss + n_p * y_mean * y_mean

    if b_ss == 0.0:
        if y_ss <= 1e-6 * y_total_sq:
            return 7, 0
        shift_y = proportion * y_mean
        for k in range(n_p):
            val = y_date_buf[k] - shift_y
            if not np.isfinite(val):
                return 8, 0
            out[p_rows[k]] = val
        return 0, 0

    # Exact 2x2 Gram eigenvalues for [b, 1] without cancellation in det(G) = n * b_ss.
    s_bb = n_p * b_mean * b_mean + b_ss
    s_b = n_p * b_mean
    tr = s_bb + n_p
    diff = s_bb - n_p
    lam_max = 0.5 * (tr + math.sqrt(diff * diff + 4.0 * s_b * s_b))
    ratio = math.sqrt(n_p * b_ss) / lam_max
    if not np.isfinite(ratio) or ratio <= 1e-5:
        return 7, 0

    slope = by_dot / b_ss
    if not np.isfinite(slope):
        return 7, 0

    # Guard against severe cancellation where rounding error in b_mean/slope could amplify.
    if (y_ss - slope * by_dot) <= 1e-6 * y_total_sq:
        return 7, 0

    row_err_scale = 64.0 * n_p * 1.1102230246251565e-16
    e_ss = 0.0
    e_sum = 0.0
    be_dot = 0.0
    cancelled_rows = 0
    for k in range(n_p):
        bc = b_date_buf[k] - b_mean
        proj = y_mean + slope * bc
        yk = y_date_buf[k]
        ej = yk - proj
        e_ss += ej * ej
        e_sum += ej
        be_dot += bc * ej
        if row_err_scale * (abs(yk) + abs(proj)) > 1e-6 * abs(ej):
            cancelled_rows += 1
        val = yk - proportion * proj
        if not np.isfinite(val):
            return 8, 0
        out[p_rows[k]] = val

    if not np.isfinite(e_ss) or e_ss <= 1e-6 * y_total_sq or cancelled_rows * 16 >= n_p:
        return 7, 0
    e_norm = math.sqrt(e_ss)
    if abs(e_sum) / math.sqrt(n_p) > 1e-10 * e_norm or abs(be_dot) / math.sqrt(b_ss) > 1e-10 * e_norm:
        return 7, 0
    return 0, 0
