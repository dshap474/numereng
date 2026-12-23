"""Exact zero and tie certification for ranked OLS neutralization residuals.

Never uses a floating-point tolerance to decide zeros or ties. Uses sound
a posteriori float64 and compensated error bounds to identify candidate
zeros/ties, streaming O(n^2)-memory modular pivoting on wide matrices, exact
rational projection via `DateDesign` + Dixon lifting when `exact_rank == kept`,
and exact spectral classification (`exact_spectrum.classify_residuals`) when
`rcond` truncates nonzero singular values.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy import linalg as sla

from numereng.features.feature_neutralization._kernels import (
    RCOND as RCOND,
)
from numereng.features.feature_neutralization._kernels import (
    SpectralBounds,
    compensated_drop_frob_norm_indexed,
    compensated_z_and_g_f,
)
from numereng.features.scoring._fastops import _rank_average_fraction_full_1d
from numereng.features.scoring.exact_design import (
    DateDesign,
    ExactResourceLimit,
    dixon,
)
from numereng.features.scoring.exact_span import PRIME as _PRIME_MERSENNE
from numereng.features.scoring.exact_span import _components, _integer_parts, _residues
from numereng.features.scoring.exact_spectrum import RESOURCE as _SPEC_RESOURCE
from numereng.features.scoring.exact_spectrum import ZERO as _SPEC_ZERO
from numereng.features.scoring.exact_spectrum import classify_residuals

_UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0
_TINY = float(np.finfo(np.float64).tiny)
_RESIDUAL_BOUND_SAFETY = 64.0
_PRIME_SECOND = 2_147_483_629  # 2**31 - 19
_DEKKER_SAFE_MAX = 2.0**480
_MAX_SPECTRUM_COLS = 4_096
_MAX_ECKART_YOUNG_DROPPED = 64


class ExactRankResourceError(Exception):
    """Raised when required exact zero/tie certification cannot complete within memory limits."""


class FastPathRankUncertifiedError(Exception):
    """Raised when pivoted-Cholesky residuals need truncated-SVD fallback (`exact_rank != kept`)."""


def rank_neutralized_block(
    *,
    design: np.ndarray,
    y_col: np.ndarray,
    r_col: np.ndarray,
    proportion: float,
    kept: int,
    singular: np.ndarray | None = None,
    coeffs: np.ndarray | None = None,
    z_hat: np.ndarray | None = None,
    y_exact: np.ndarray | None = None,
    spectral_bounds: SpectralBounds | None = None,
    g_hat: np.ndarray | None = None,
    max_row_norm: float | None = None,
) -> np.ndarray:
    """Return average-rank percentiles for one neutralized block with exact zero/tie certification."""
    n = r_col.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(r_col)):
        return r_col.astype(np.float64, copy=True)
    exact_y = y_col if y_exact is None else y_exact
    if n == 1 or proportion <= 0.0 or kept <= 0:
        return _float_percentile_rank(exact_y if proportion <= 0.0 else r_col)

    y_norm = float(np.linalg.norm(y_col))
    if y_norm == 0.0 and not bool(np.any(exact_y)):
        if proportion == 1.0:
            return np.full(n, 0.5 * (n + 1) / float(n), dtype=np.float64)
        return _float_percentile_rank(r_col)

    pt_bound, l2_bound = _sound_residual_error_bounds(
        design=design,
        y_col=y_col,
        coeffs=coeffs,
        z_hat=z_hat,
        proportion=proportion,
        kept=kept,
        singular=singular,
        y_norm=y_norm,
        spectral_bounds=spectral_bounds,
        g_hat=g_hat,
        max_row_norm=max_row_norm,
    )
    want_zero = proportion == 1.0 and float(np.linalg.norm(r_col)) <= l2_bound
    order = np.argsort(r_col, kind="mergesort")
    sorted_vals = r_col[order]
    diffs = np.diff(sorted_vals)
    has_clusters = _has_candidate_ties_sorted(diffs, 2.0 * pt_bound)
    if not want_zero and not has_clusters:
        return _rank_from_sorted(order, sorted_vals)

    # Tighten the sound error bound using Numba compensated summation (`TwoProd` + `TwoSum`)
    # on tall/square matrices before invoking exact arithmetic (skip on wide m > n matrices so
    # they go straight to the O(n^2) streaming modular fast path).
    if coeffs is not None and design.shape[1] <= design.shape[0]:
        r_norm = float(np.linalg.norm(r_col))
        pt_tight, l2_tight = _compensated_residual_error_bounds(
            design=design,
            y_col=y_col,
            coeffs=coeffs,
            proportion=proportion,
            kept=kept,
            singular=singular,
            spectral_bounds=spectral_bounds,
            diffs=diffs,
            r_norm=r_norm,
        )
        if pt_tight < pt_bound:
            pt_bound = pt_tight
            has_clusters = _has_candidate_ties_sorted(diffs, 2.0 * pt_bound)
        if l2_tight < l2_bound:
            l2_bound = l2_tight
            want_zero = proportion == 1.0 and r_norm <= l2_bound
        if not want_zero and not has_clusters:
            return _rank_from_sorted(order, sorted_vals)

    certified = _exact_certified_ranks(
        design=design,
        y_col=exact_y,
        proportion=proportion,
        kept=kept,
        want_zero=want_zero,
        has_clusters=has_clusters,
    )
    if certified is not None:
        return certified
    if spectral_bounds is not None and kept < design.shape[1]:
        raise FastPathRankUncertifiedError("neutralization_fast_path_truncated_fallback")
    return _rank_from_sorted(order, sorted_vals)


def _has_candidate_ties_sorted(diffs: np.ndarray, gap_bound: float) -> bool:
    if diffs.size == 0 or gap_bound < 0.0:
        return False
    if not math.isfinite(gap_bound):
        return True
    return bool(np.any(diffs <= gap_bound))


def _rank_from_sorted(order: np.ndarray, sorted_vals: np.ndarray) -> np.ndarray:
    """Compute exact average-rank percentiles `average_rank / n` directly from pre-sorted `(order, sorted_vals)`."""
    n = sorted_vals.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    if n == 1 or bool(np.all(sorted_vals[1:] != sorted_vals[:-1])):
        out[order] = (np.arange(n, dtype=np.float64) + 1.0) / float(n)
        return out
    diff = np.empty(n, dtype=np.bool_)
    diff[0] = True
    diff[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    avg = 0.5 * (starts + ends + 1.0) / float(n)
    out[order] = np.repeat(avg, ends - starts)
    return out


def _float_percentile_rank(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(_rank_average_fraction_full_1d(np.asarray(values, dtype=np.float64)), dtype=np.float64)


def _fallback_error_bound(
    n: int,
    singular: np.ndarray | None,
    kept: int,
    y_norm: float,
    spectral_bounds: SpectralBounds | None = None,
) -> tuple[float, float]:
    if spectral_bounds is not None:
        if not (
            math.isfinite(spectral_bounds.s_min_lo)
            and spectral_bounds.s_min_lo > 0.0
            and math.isfinite(spectral_bounds.s_max_hi)
        ):
            return float("inf"), float("inf")
        cond = spectral_bounds.s_max_hi / spectral_bounds.s_min_lo
    else:
        if singular is None or singular.size < kept:
            return float("inf"), float("inf")
        s_min = float(singular[kept - 1])
        if not (math.isfinite(s_min) and s_min > 0.0):
            return float("inf"), float("inf")
        cond = float(singular[0]) / s_min
    bound = _RESIDUAL_BOUND_SAFETY * _UNIT_ROUNDOFF * float(n) * (1.0 + cond) * y_norm
    if not math.isfinite(bound):
        return float("inf"), float("inf")
    return bound, bound


def _resolve_spectral_bounds(
    *,
    n: int,
    m: int,
    kept: int,
    singular: np.ndarray | None,
    spectral_bounds: SpectralBounds | None,
) -> tuple[float, float, float, float] | None:
    if spectral_bounds is not None:
        s_max_hi = spectral_bounds.s_max_hi
        s_min_lo = spectral_bounds.s_min_lo
        s_drop_hi = spectral_bounds.s_drop_hi
        norm_a_frob = spectral_bounds.norm_a_frob
        if not (
            math.isfinite(norm_a_frob)
            and math.isfinite(s_max_hi)
            and math.isfinite(s_min_lo)
            and s_min_lo > 0.0
            and math.isfinite(s_drop_hi)
            and s_drop_hi >= 0.0
        ):
            return None
        return norm_a_frob, s_max_hi, s_min_lo, s_drop_hi

    if singular is None or singular.size < kept:
        return None
    s0 = float(singular[0])
    if not (math.isfinite(s0) and s0 > 0.0):
        return None
    norm_a_frob = 1.01 * s0 * float(np.linalg.norm(singular / s0))
    max_dim = float(max(n, m))
    sv_pert = 64.0 * _UNIT_ROUNDOFF * max_dim * norm_a_frob
    s_max_hi = 1.01 * s0 + sv_pert
    s_min_lo = float(singular[kept - 1]) - sv_pert
    if not (math.isfinite(norm_a_frob) and math.isfinite(s_max_hi) and math.isfinite(s_min_lo) and s_min_lo > 0.0):
        return None
    s_drop_hi = 0.0 if kept >= m else (float(singular[kept]) if kept < singular.size else 0.0) + sv_pert
    if not math.isfinite(s_drop_hi):
        return None
    return norm_a_frob, s_max_hi, s_min_lo, s_drop_hi


def _sound_residual_error_bounds(
    *,
    design: np.ndarray,
    y_col: np.ndarray,
    coeffs: np.ndarray | None,
    z_hat: np.ndarray | None,
    proportion: float,
    kept: int,
    singular: np.ndarray | None,
    y_norm: float,
    spectral_bounds: SpectralBounds | None = None,
    g_hat: np.ndarray | None = None,
    max_row_norm: float | None = None,
) -> tuple[float, float]:
    """Compute sound pointwise and L2 upper bounds on `|r_hat - r_exact|`."""
    n, m = design.shape
    if coeffs is None or z_hat is None or m * _UNIT_ROUNDOFF >= 0.25 or n * _UNIT_ROUNDOFF >= 0.25:
        return _fallback_error_bound(n, singular, kept, y_norm, spectral_bounds)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        spec = _resolve_spectral_bounds(n=n, m=m, kept=kept, singular=singular, spectral_bounds=spectral_bounds)
        if spec is None:
            return _fallback_error_bound(n, singular, kept, y_norm, spectral_bounds)
        norm_a_frob, s_max_hi, s_min_lo, s_drop_hi = spec

        gamma_m = (m * _UNIT_ROUNDOFF) / (1.0 - m * _UNIT_ROUNDOFF)
        gamma_n = (n * _UNIT_ROUNDOFF) / (1.0 - n * _UNIT_ROUNDOFF)
        sqrt_n = math.sqrt(n)
        sqrt_m = math.sqrt(m)

        norm_beta = float(np.linalg.norm(coeffs))
        delta_z_l2 = gamma_m * norm_a_frob * norm_beta + sqrt_n * m * _TINY
        delta_z_pt = (
            gamma_m * max_row_norm * norm_beta + m * _TINY
            if max_row_norm is not None and math.isfinite(max_row_norm)
            else delta_z_l2
        )
        e_hat = y_col - z_hat
        g_vec = g_hat if g_hat is not None else (design.T @ e_hat)
        norm_z = float(np.linalg.norm(z_hat))
        norm_e = float(np.linalg.norm(e_hat))
        norm_g = float(np.linalg.norm(g_vec))
        delta_e = _UNIT_ROUNDOFF * (y_norm + norm_z) + sqrt_n * _TINY + delta_z_l2
        orth_bound = norm_g + gamma_n * norm_a_frob * norm_e + sqrt_m * n * _TINY + s_max_hi * delta_e
        wedin_tilt = (
            (2.0 * s_drop_hi / max(s_min_lo - s_drop_hi, 0.5 * s_min_lo)) * y_norm
            if (spectral_bounds is not None and kept < m and s_drop_hi > 0.0)
            else 0.0
        )
        delta_proj = orth_bound / s_min_lo + s_drop_hi * norm_beta + wedin_tilt

        y_inf = float(np.max(np.abs(y_col)))
        z_inf = float(np.max(np.abs(z_hat)))
        delta_r_op = _UNIT_ROUNDOFF * y_inf + 3.0 * _UNIT_ROUNDOFF * proportion * z_inf + 2.0 * _TINY
        pt_bound = 1.1 * (delta_r_op + proportion * (delta_z_pt + delta_proj))
        l2_bound = 1.1 * (sqrt_n * delta_r_op + proportion * (delta_z_l2 + delta_proj))

    if not (math.isfinite(pt_bound) and math.isfinite(l2_bound)):
        return _fallback_error_bound(n, singular, kept, y_norm, spectral_bounds)
    return pt_bound, l2_bound


def _safe_l2_norm(values: np.ndarray) -> float:
    """Overflow/underflow-safe Euclidean norm of any finite float64 array (down to subnormals)."""
    if values.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(values)))
    if max_abs == 0.0:
        return 0.0
    if not math.isfinite(max_abs):
        return float("inf")
    _, exp = math.frexp(max_abs)
    scaled = np.ldexp(values, -exp)
    return float(math.ldexp(float(np.linalg.norm(scaled)), exp))


def _eckart_young_s_drop_bound(
    design: np.ndarray,
    kept: int,
    *,
    spectral_bounds: SpectralBounds | None = None,
    norm_a_frob: float | None = None,
) -> float | None:
    """Sound Eckart-Young upper bound on `sigma_{kept+1}(design)` via compensated `||C - B W||_F`."""
    n, m = design.shape
    dropped = m - kept
    if dropped <= 0:
        return 0.0
    if m > n or dropped > _MAX_ECKART_YOUNG_DROPPED or kept * _UNIT_ROUNDOFF >= 0.05:
        return None
    if (
        spectral_bounds is not None
        and spectral_bounds.piv_kept is not None
        and spectral_bounds.piv_dropped is not None
        and spectral_bounds.w_mat is not None
        and spectral_bounds.piv_kept.size == kept
        and spectral_bounds.piv_dropped.size == dropped
    ):
        piv_kept = spectral_bounds.piv_kept
        piv_dropped = spectral_bounds.piv_dropped
        w_mat = np.ascontiguousarray(spectral_bounds.w_mat, dtype=np.float64)
    else:
        try:
            _, r_mat, piv = sla.qr(design, mode="economic", pivoting=True)
            w_raw = sla.solve_triangular(r_mat[:kept, :kept], r_mat[:kept, kept:], lower=False)
        except (ValueError, sla.LinAlgError):
            return None
        if not np.all(np.isfinite(w_raw)):
            return None
        piv_arr = np.asarray(piv, dtype=np.intp)
        piv_kept = piv_arr[:kept]
        piv_dropped = piv_arr[kept:]
        w_mat = np.ascontiguousarray(w_raw, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if float(np.max(np.abs(w_mat))) > _DEKKER_SAFE_MAX:
            return None
        design_f = design if design.flags.f_contiguous else np.asfortranarray(design, dtype=np.float64)
        gamma_k = (kept * _UNIT_ROUNDOFF) / (1.0 - kept * _UNIT_ROUNDOFF)
        ok, norm_e = compensated_drop_frob_norm_indexed(design_f, piv_kept, piv_dropped, w_mat)
        if not ok:
            return None
        norm_b = norm_a_frob if (norm_a_frob is not None and math.isfinite(norm_a_frob)) else _safe_l2_norm(design)
        norm_w = _safe_l2_norm(w_mat)
        bound = (
            norm_e
            + 4.0 * gamma_k * gamma_k * norm_b * norm_w
            + 4.0 * _UNIT_ROUNDOFF * norm_e
            + math.sqrt(float(n * dropped)) * float(kept) * _TINY
        )
    return bound if math.isfinite(bound) else None


def _compensated_residual_error_bounds(
    *,
    design: np.ndarray,
    y_col: np.ndarray,
    coeffs: np.ndarray,
    proportion: float,
    kept: int,
    singular: np.ndarray | None,
    spectral_bounds: SpectralBounds | None = None,
    diffs: np.ndarray | None = None,
    r_norm: float | None = None,
) -> tuple[float, float]:
    """Sound compensated a posteriori bound on `|r_hat - r_exact|` using strict IEEE-754 Dekker/Knuth Numba kernel."""
    n, m = design.shape
    if m * _UNIT_ROUNDOFF >= 0.05 or n * _UNIT_ROUNDOFF >= 0.05:
        return float("inf"), float("inf")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        max_a = float(np.max(np.abs(design))) if design.size else 0.0
        max_b = float(np.max(np.abs(coeffs))) if coeffs.size else 0.0
        max_y = float(np.max(np.abs(y_col))) if y_col.size else 0.0
        if max(max_a, max_b, max_y) > _DEKKER_SAFE_MAX:
            return float("inf"), float("inf")

        spec = _resolve_spectral_bounds(n=n, m=m, kept=kept, singular=singular, spectral_bounds=spectral_bounds)
        if spec is None:
            return float("inf"), float("inf")
        norm_a_frob, s_max_hi, s_min_lo, s_drop_hi = spec

        if kept < m:
            if spectral_bounds is None:
                ey_bound = _eckart_young_s_drop_bound(
                    design,
                    kept,
                    spectral_bounds=None,
                    norm_a_frob=norm_a_frob,
                )
                if ey_bound is not None and ey_bound < s_drop_hi:
                    s_drop_hi = ey_bound
        else:
            s_drop_hi = 0.0

        design_f = design if design.flags.f_contiguous else np.asfortranarray(design, dtype=np.float64)
        coeffs_c = np.ascontiguousarray(coeffs, dtype=np.float64)
        y_c = np.ascontiguousarray(y_col, dtype=np.float64)
        ok, norm_g, norm_e_hi, norm_e_err, norm_z_lo, z_inf, max_row_norm, norm_beta = compensated_z_and_g_f(
            design_f, coeffs_c, y_c
        )
        if not ok:
            return float("inf"), float("inf")

        sqrt_n = math.sqrt(n)
        sqrt_m = math.sqrt(m)
        gamma_m = (m * _UNIT_ROUNDOFF) / (1.0 - m * _UNIT_ROUNDOFF)
        gamma_n = (n * _UNIT_ROUNDOFF) / (1.0 - n * _UNIT_ROUNDOFF)
        e_lo_mag = norm_e_err + norm_z_lo
        delta_z_comp = 4.0 * gamma_m * gamma_m * norm_a_frob * norm_beta + sqrt_n * m * _TINY
        delta_e_comp = 4.0 * _UNIT_ROUNDOFF * e_lo_mag + delta_z_comp + sqrt_n * _TINY
        # Ogita-Rump-Oishi Theorem 4.2 bound for Sum2 compensated dot products g_j = sum_i A_ij * (e_hi_i + e_lo_i).
        delta_g_comp = (
            8.0 * _UNIT_ROUNDOFF * norm_g
            + 4.0 * (gamma_n * gamma_n + gamma_n * _UNIT_ROUNDOFF) * norm_a_frob * norm_e_hi
            + 4.0 * gamma_n * norm_a_frob * e_lo_mag
            + 4.0 * sqrt_m * n * _TINY
        )
        orth_bound = norm_g + delta_g_comp + s_max_hi * delta_e_comp
        # Pointwise error of float64 `z_hat = design @ coeffs` vs exact `A @ coeffs`.
        delta_z_pt = gamma_m * max_row_norm * norm_beta + m * _TINY
        delta_z_l2 = gamma_m * norm_a_frob * norm_beta + sqrt_n * m * _TINY
        delta_r_op = _UNIT_ROUNDOFF * max_y + 3.0 * _UNIT_ROUNDOFF * proportion * z_inf + 2.0 * _TINY

        y_norm = float(np.linalg.norm(y_col))

        def _bounds_for_drop(drop_hi: float) -> tuple[float, float]:
            wedin_tilt = (
                (2.0 * drop_hi / max(s_min_lo - drop_hi, 0.5 * s_min_lo)) * y_norm
                if (spectral_bounds is not None and kept < m and drop_hi > 0.0)
                else 0.0
            )
            delta_proj = orth_bound / s_min_lo + drop_hi * norm_beta + wedin_tilt
            return (
                1.1 * (delta_r_op + proportion * (delta_z_pt + delta_proj)),
                1.1 * (sqrt_n * delta_r_op + proportion * (delta_z_l2 + delta_proj)),
            )

        pt_bound, l2_bound = _bounds_for_drop(s_drop_hi)
        if kept < m and spectral_bounds is not None and s_drop_hi > 0.0:
            still_ties = diffs is None or _has_candidate_ties_sorted(diffs, 2.0 * pt_bound)
            still_zero = proportion == 1.0 and (r_norm is None or r_norm <= l2_bound)
            if still_ties or still_zero:
                ey_bound = _eckart_young_s_drop_bound(
                    design_f,
                    kept,
                    spectral_bounds=spectral_bounds,
                    norm_a_frob=norm_a_frob,
                )
                if ey_bound is not None and ey_bound < s_drop_hi:
                    pt_bound, l2_bound = _bounds_for_drop(ey_bound)

    if not (math.isfinite(pt_bound) and math.isfinite(l2_bound)):
        return float("inf"), float("inf")
    return pt_bound, l2_bound


def _distinct_nonzero_columns(design: np.ndarray) -> np.ndarray:
    seen: set[bytes] = set()
    indices: list[int] = []
    for col_idx in range(design.shape[1]):
        col = design[:, col_idx]
        if not bool(np.any(col)):
            continue
        key = (col + 0.0).tobytes()
        if key not in seen:
            seen.add(key)
            indices.append(col_idx)
    return design[:, indices]


def _float_array_to_mod(arr: np.ndarray, q: int) -> np.ndarray:
    """Exact ring homomorphism from IEEE-754 float64 dyadic rationals into GF(q)."""
    a = np.asarray(arr, dtype=np.float64)
    if q == _PRIME_MERSENNE:
        if a.ndim == 1:
            out = np.empty(a.shape[0], dtype=np.int64)
            _residues(np.ascontiguousarray(a, dtype=np.float64), out)
            return out
        out = np.empty(a.shape, dtype=np.int64)
        for col_idx in range(a.shape[1]):
            _residues(np.ascontiguousarray(a[:, col_idx], dtype=np.float64), out[:, col_idx])
        return out

    mant, exp = np.frexp(a)
    m_int = np.rint(np.ldexp(mant, 53)).astype(np.int64)
    e_int = exp.astype(np.int64) - 53
    m_mod = np.mod(m_int, q)
    uniq_e, inv = np.unique(e_int, return_inverse=True)
    inv2 = pow(2, q - 2, q)
    pow2 = np.array([pow(2, int(e), q) if e >= 0 else pow(inv2, int(-e), q) for e in uniq_e], dtype=np.int64)
    res = (m_mod * pow2[inv].reshape(a.shape)) % q
    res[a == 0.0] = 0
    return res


def _streaming_mod_column_pivots(matrix: np.ndarray, q: int) -> list[int]:
    """Find a maximal set of linearly independent columns of `matrix` (n x m) mod q in O(n^2) memory."""
    n, m = matrix.shape
    pivots: list[int] = []
    pivot_rows: list[int] = []
    # Reduced basis columns: basis[:, k] has 1 at pivot_rows[k] and 0 at all earlier pivot_rows.
    basis = np.zeros((n, n), dtype=np.int64)
    chunk_cols = max(64, 2 * n)

    for start in range(0, m, chunk_cols):
        if len(pivots) == n:
            break
        stop = min(start + chunk_cols, m)
        block = _float_array_to_mod(matrix[:, start:stop], q)
        for offset in range(stop - start):
            vec = block[:, offset].copy()
            for k, prow in enumerate(pivot_rows):
                coeff = int(vec[prow])
                if coeff != 0:
                    vec = (vec - coeff * basis[:, k] % q) % q
            nz = np.flatnonzero(vec)
            if nz.size == 0:
                continue
            prow = int(nz[0])
            inv = pow(int(vec[prow]), q - 2, q)
            vec = (vec * inv) % q
            basis[:, len(pivots)] = vec
            pivot_rows.append(prow)
            pivots.append(start + offset)
            if len(pivots) == n:
                break
    return pivots


def _exact_left_nullspace(basis_mat: np.ndarray) -> list[list[Fraction]]:
    """Compute an exact rational basis for `{v in Q^n : v^T basis_mat = 0}` where `basis_mat` is n x r."""
    n, r = basis_mat.shape
    # RREF of basis_mat^T (r x n)
    rows = [[Fraction(float(basis_mat[i, j])) for i in range(n)] for j in range(r)]
    piv_cols: list[int] = []
    row_idx = 0
    for col in range(n):
        if row_idx >= r:
            break
        piv = next((k for k in range(row_idx, r) if rows[k][col] != 0), None)
        if piv is None:
            continue
        rows[row_idx], rows[piv] = rows[piv], rows[row_idx]
        p_val = rows[row_idx][col]
        rows[row_idx] = [v / p_val for v in rows[row_idx]]
        for k in range(r):
            if k != row_idx and rows[k][col] != 0:
                factor = rows[k][col]
                rows[k] = [a - factor * b for a, b in zip(rows[k], rows[row_idx], strict=True)]
        piv_cols.append(col)
        row_idx += 1

    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    null_basis: list[list[Fraction]] = []
    for fcol in free_cols:
        vec = [Fraction(0)] * n
        vec[fcol] = Fraction(1)
        for p_idx, pcol in enumerate(piv_cols):
            vec[pcol] = -rows[p_idx][fcol]
        null_basis.append(vec)
    return null_basis


def _verify_wide_columns_in_span(unique_design: np.ndarray, pivots: list[int]) -> bool:
    """Verify over Q that every column of `unique_design` lies in `col(unique_design[:, pivots])` in O(n^2) memory."""
    n, u_cols = unique_design.shape
    basis_mat = unique_design[:, pivots]
    null_vecs = _exact_left_nullspace(basis_mat)
    if not null_vecs:
        return True
    # Scale each rational null vector to exact integers for fast dot products.
    int_null_rows: list[list[int]] = []
    for vec in null_vecs:
        common = 1
        for frac in vec:
            common = math.lcm(common, frac.denominator)
        int_null_rows.append([int(frac.numerator * (common // frac.denominator)) for frac in vec])

    pivot_set = set(pivots)
    for col_idx in range(u_cols):
        if col_idx in pivot_set:
            continue
        col = unique_design[:, col_idx]
        if not bool(np.any(col)):
            continue
        c_mant, c_shift, _, _ = _integer_parts(col)
        c_int = [int(m) << int(s) for m, s in zip(c_mant, c_shift, strict=True)]
        for null_row in int_null_rows:
            if sum(a * b for a, b in zip(null_row, c_int, strict=True)) != 0:
                return False
    return True


def _exact_ranks_from_basis(
    *,
    target_design: np.ndarray,
    exact: DateDesign,
    cols: list[int],
    q: int,
    inverse: np.ndarray,
    y_col: np.ndarray,
    proportion: float,
) -> np.ndarray:
    """Compute exact integer residual percentile ranks from a verified full-rank `DateDesign` basis."""
    n = target_design.shape[0]
    slot = exact.slot[0]
    load = exact.gram[cols, slot]
    try:
        numerators, denominators = dixon(exact.gram[np.ix_(cols, cols)], load[:, None], q, inverse)
    except (ExactResourceLimit, MemoryError) as exc:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit") from exc

    n_vec = numerators[:, 0]
    denom = int(denominators[0])
    y_mant, y_shift, _, _ = _integer_parts(y_col)
    y_int = [int(m) << int(s) for m, s in zip(y_mant, y_shift, strict=True)]

    proj_int = [0] * n
    for coeff_idx, col_slot in enumerate(cols):
        coeff = int(n_vec[coeff_idx])
        if coeff == 0:
            continue
        c_mant, c_shift, _, _ = _integer_parts(target_design[:, exact.indices[col_slot]])
        for row_idx in range(n):
            mi = int(c_mant[row_idx])
            if mi != 0:
                proj_int[row_idx] += (mi << int(c_shift[row_idx])) * coeff

    prop_frac = Fraction(float(proportion))
    scale_y = denom * prop_frac.denominator
    scale_p = prop_frac.numerator
    r_int = [scale_y * yv - scale_p * pv for yv, pv in zip(y_int, proj_int, strict=True)]
    return _exact_int_percentile_rank(r_int)


def _exact_truncated_ranks(
    *,
    design: np.ndarray,
    y_col: np.ndarray,
    proportion: float,
    kept: int,
    want_zero: bool,
    has_clusters: bool,
) -> np.ndarray | None:
    """Resolve truncated designs (`exact_rank != kept`) via exact spectrum and kept orthogonal blocks."""
    n = design.shape[0]
    unique_design = _distinct_nonzero_columns(design)
    if unique_design.shape[1] > _MAX_SPECTRUM_COLS:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit")

    if want_zero and proportion == 1.0:
        outcome = classify_residuals(design, y_col[:, None], kept)[0]
        if outcome == _SPEC_ZERO:
            return np.full(n, 0.5 * (n + 1) / float(n), dtype=np.float64)
        if outcome == _SPEC_RESOURCE:
            raise ExactRankResourceError("neutralization_exact_rank_resource_limit")
        if not has_clusters:
            return None

    if not has_clusters:
        return None

    # When the design splits into orthogonal column blocks and a subset of whole blocks spans
    # the entire top-`kept` eigenspace S_kept, S_kept is rational and exact projection applies.
    try:
        full_exact = DateDesign(design, y_col[:, None])
        full_basis = full_exact._verified()
    except (ExactResourceLimit, MemoryError) as exc:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit") from exc

    width = full_exact.width
    gram_nz = np.asarray(full_exact.gram[:width, :width] != 0, dtype=bool)
    blocks = _components(gram_nz)
    if len(blocks) <= 1:
        return None

    basis_orig_indices = [full_exact.indices[slot] for slot in full_basis.columns]
    basis_vecs = design[:, basis_orig_indices]
    outcomes = classify_residuals(design, basis_vecs, kept)
    if _SPEC_RESOURCE in outcomes:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit")

    slot_outcome = {slot: out for slot, out in zip(full_basis.columns, outcomes, strict=True)}
    kept_orig_cols: list[int] = []
    for block in blocks:
        block_basis = [slot for slot in block if slot in slot_outcome]
        if block_basis and all(slot_outcome[slot] == _SPEC_ZERO for slot in block_basis):
            kept_orig_cols.extend(full_exact.indices[slot] for slot in block_basis)

    if len(kept_orig_cols) != kept:
        return None

    kept_design = design[:, kept_orig_cols]
    try:
        kept_exact = DateDesign(kept_design, y_col[:, None])
        kept_basis = kept_exact._verified()
    except (ExactResourceLimit, MemoryError) as exc:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit") from exc

    if len(kept_basis.columns) != kept:
        return None
    q = kept_basis.first
    inverse = kept_basis.inverses[q]
    if inverse is None:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit")
    return _exact_ranks_from_basis(
        target_design=kept_design,
        exact=kept_exact,
        cols=kept_basis.columns,
        q=q,
        inverse=inverse,
        y_col=y_col,
        proportion=proportion,
    )


def _exact_certified_ranks(
    *,
    design: np.ndarray,
    y_col: np.ndarray,
    proportion: float,
    kept: int,
    want_zero: bool,
    has_clusters: bool,
) -> np.ndarray | None:
    """Compute exact percentile ranks over Q when `exact_rank(design) == kept`, or exact truncated resolution."""
    n, m = design.shape

    # Wide-matrix O(n^2)-memory fast path: avoid forming an m x m Gram or scanning all columns when m > n.
    target_design: np.ndarray
    if m > n:
        best_pivots: list[int] = []
        for q in (_PRIME_MERSENNE, _PRIME_SECOND):
            pivots = _streaming_mod_column_pivots(design, q)
            if len(pivots) > len(best_pivots):
                best_pivots = pivots
            if len(best_pivots) == n or len(best_pivots) > kept:
                break
        if len(best_pivots) > kept:
            return _exact_truncated_ranks(
                design=design,
                y_col=y_col,
                proportion=proportion,
                kept=kept,
                want_zero=want_zero,
                has_clusters=has_clusters,
            )
        if len(best_pivots) == n and kept == n:
            # Proven full row rank: col(design) == Q^n, so P(y) == y and r_exact == (1 - p) * y.
            if proportion == 1.0:
                return np.full(n, 0.5 * (n + 1) / float(n), dtype=np.float64)
            return _float_percentile_rank(y_col)
        if len(best_pivots) == kept:
            if not _verify_wide_columns_in_span(design, best_pivots):
                return _exact_truncated_ranks(
                    design=design,
                    y_col=y_col,
                    proportion=proportion,
                    kept=kept,
                    want_zero=want_zero,
                    has_clusters=has_clusters,
                )
            target_design = design[:, best_pivots]
        else:
            unique_design = _distinct_nonzero_columns(design)
            if unique_design.shape[1] > _MAX_SPECTRUM_COLS:
                raise ExactRankResourceError("neutralization_exact_rank_resource_limit")
            target_design = unique_design
    else:
        target_design = _distinct_nonzero_columns(design)

    try:
        exact = DateDesign(target_design, y_col[:, None])
        basis = exact._verified()
    except (ExactResourceLimit, MemoryError) as exc:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit") from exc

    if len(basis.columns) != kept:
        return _exact_truncated_ranks(
            design=design,
            y_col=y_col,
            proportion=proportion,
            kept=kept,
            want_zero=want_zero,
            has_clusters=has_clusters,
        )

    if exact.zero[0]:
        return np.full(n, 0.5 * (n + 1) / float(n), dtype=np.float64)
    if want_zero and proportion == 1.0:
        try:
            if exact.member(0):
                return np.full(n, 0.5 * (n + 1) / float(n), dtype=np.float64)
        except (ExactResourceLimit, MemoryError) as exc:
            raise ExactRankResourceError("neutralization_exact_rank_resource_limit") from exc
        if not has_clusters:
            return None

    q = basis.first
    inverse = basis.inverses[q]
    if inverse is None:
        raise ExactRankResourceError("neutralization_exact_rank_resource_limit")
    return _exact_ranks_from_basis(
        target_design=target_design,
        exact=exact,
        cols=basis.columns,
        q=q,
        inverse=inverse,
        y_col=y_col,
        proportion=proportion,
    )


def _exact_int_percentile_rank(values: list[int]) -> np.ndarray:
    """Exact average-rank percentile ranking directly over arbitrary-precision Python ints."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = sorted(range(n), key=values.__getitem__)
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        anchor = values[order[start]]
        while end < n and values[order[end]] == anchor:
            end += 1
        avg_rank = 0.5 * (start + 1 + end) / float(n)
        for pos in range(start, end):
            ranks[order[pos]] = avg_rank
        start = end
    return ranks
