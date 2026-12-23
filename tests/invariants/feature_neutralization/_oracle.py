"""Independent float64 SciPy/NumPy reference oracles for feature and benchmark neutralization.

Uses zero `numerai_tools`, zero `feature_neutralization`, zero `serving`, and zero pandas ranking imports.
Implements the mathematical specifications directly from first principles:
  - `oracle_svd_neutralize`: exact float64 truncated SVD projection onto `span([X, 1])` with
    `rcond = 1e-6` (strictly `s > rcond * s_max` matching LAPACK `dgelsd`), computing
    `y - proportion * U_k (U_k^T y)`. Exact mathematical zeros (`snap_exact_zero=True`) and exact
    mathematical residual ties (`collapse_ties=True`) are resolved ONLY when exact rational
    arithmetic proves `exact_rank([X, 1]) == kept` and exact `Fraction` equality — never via a
    heuristic floating-point tolerance.
  - `oracle_select_neutralizer_columns`: canonical auto-selection of numeric `feature_*` columns,
    causally closed against targets, labels, future returns, folds, predictions, and metadata.
  - `oracle_percentile_rank`: exact average-rank percentile ranking `rankdata(x, method="average") / n`,
    matching `pd.Series.rank(pct=True, method="average")`.
  - `oracle_neutralize_grouped`: per-era (`mode="era"`) or global (`mode="global"`) neutralization
    with optional average-rank percentile ranking and exact zero/tie handling.
  - `oracle_benchmark_neutralize_per_date`: per-date raw OLS projection against `[lgbm_jupiter_60, 1]`
    at `rcond = 1e-6` with zero cross-date leakage and dictionary-keyed ticker alignment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

import numpy as np
from scipy import stats

RCOND = 1e-6
UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2.0
RESIDUAL_BOUND_SAFETY = 64.0
_MOD_PRIMES: tuple[int, ...] = (1_073_741_789, 1_073_741_741)


def oracle_select_neutralizer_columns(
    columns: Sequence[object],
    numeric_mask: Sequence[bool],
) -> tuple[str, ...]:
    """Select only numeric `feature_*` columns (causally closed against targets, labels, and metadata)."""
    if len(columns) != len(numeric_mask):
        raise ValueError("columns and numeric_mask must share length")
    selected: list[str] = []
    for raw_col, is_num in zip(columns, numeric_mask, strict=True):
        name = str(raw_col)
        if not is_num or not name.startswith("feature_"):
            continue
        selected.append(name)
    return tuple(selected)


def _float_array_to_mod(arr: np.ndarray, q: int) -> np.ndarray:
    """Exact ring homomorphism from IEEE-754 float64 dyadic rationals to F_q (for odd prime q)."""
    a = np.asarray(arr, dtype=np.float64)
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


def _mod_matmul(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """Exact matrix multiplication modulo a 30-bit prime q using chunked 15-bit float64 GEMMs."""
    mask = (1 << 15) - 1
    rows, inner = a.shape
    cols = b.shape[1]
    out = np.zeros((rows, cols), dtype=np.int64)
    for start in range(0, inner, 4096):
        end = min(start + 4096, inner)
        ac = a[:, start:end]
        bc = b[start:end, :]
        a_lo = (ac & mask).astype(np.float64)
        a_hi = (ac >> 15).astype(np.float64)
        b_lo = (bc & mask).astype(np.float64)
        b_hi = (bc >> 15).astype(np.float64)
        ll = np.rint(a_lo @ b_lo).astype(np.int64) % q
        lh = (np.rint(a_lo @ b_hi).astype(np.int64) % q + np.rint(a_hi @ b_lo).astype(np.int64) % q) % q
        hh = np.rint(a_hi @ b_hi).astype(np.int64) % q
        out = (out + ll + ((lh << 15) % q) + ((hh << 30) % q)) % q
    return out


def _mod_rref_solve(mat: np.ndarray, rhs: np.ndarray, q: int) -> np.ndarray | None:
    """Solve `mat @ x = rhs (mod q)` for square `mat`; returns None if singular mod q."""
    r = mat.shape[0]
    aug = np.concatenate([mat % q, rhs % q], axis=1).astype(np.int64)
    for col in range(r):
        nz = np.flatnonzero(aug[col:, col])
        if nz.size == 0:
            return None
        piv = col + int(nz[0])
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        inv = pow(int(aug[col, col]), q - 2, q)
        aug[col, col:] = (aug[col, col:] * inv) % q
        factors = aug[:, col].copy()
        factors[col] = 0
        rows = np.flatnonzero(factors)
        if rows.size:
            aug[rows, col:] = (aug[rows, col:] - factors[rows, None] * aug[col, col:]) % q
    return aug[:, r:]


def _mod_residual_image(
    design: np.ndarray,
    y_col: np.ndarray,
    proportion: float,
    kept: int,
) -> np.ndarray | None:
    """Compute exact residual reduction mod q when rank_F_q(design) == kept; else None."""
    for q in _MOD_PRIMES:
        aq = _float_array_to_mod(design, q)
        gq = _mod_matmul(aq.T, aq, q)
        m = gq.shape[0]
        work = gq.copy()
        pivots: list[int] = []
        row = 0
        for col in range(m):
            if row >= m:
                break
            nz = np.flatnonzero(work[row:, col])
            if nz.size == 0:
                continue
            piv = row + int(nz[0])
            if piv != row:
                work[[row, piv]] = work[[piv, row]]
            inv = pow(int(work[row, col]), q - 2, q)
            work[row, col:] = (work[row, col:] * inv) % q
            factors = work[row + 1 :, col].copy()
            nz_r = np.flatnonzero(factors)
            if nz_r.size:
                work[row + 1 + nz_r, col:] = (work[row + 1 + nz_r, col:] - factors[nz_r, None] * work[row, col:]) % q
            pivots.append(col)
            row += 1
        if len(pivots) != kept:
            continue
        pivot_set = set(pivots)
        non_pivots = [c for c in range(m) if c not in pivot_set]
        bq = aq[:, pivots]
        g_piv = gq[np.ix_(pivots, pivots)]
        yq = _float_array_to_mod(y_col, q)
        rhs_parts = [gq[np.ix_(pivots, non_pivots)]] if non_pivots else []
        rhs_parts.append(_mod_matmul(bq.T, yq[:, None], q))
        sol = _mod_rref_solve(g_piv, np.concatenate(rhs_parts, axis=1), q)
        if sol is None:
            continue
        if non_pivots and not np.array_equal(_mod_matmul(bq, sol[:, : len(non_pivots)], q), aq[:, non_pivots]):
            continue
        pq = int(_float_array_to_mod(np.array([proportion], dtype=np.float64), q)[0])
        proj = _mod_matmul(bq, sol[:, -1:], q)[:, 0]
        return (yq - pq * proj) % q
    return None


def _exact_rational_residual(
    design: np.ndarray,
    y_col: np.ndarray,
    proportion: float,
    kept: int,
) -> list[Fraction] | None:
    """Compute exact `y - proportion * P_col(design)(y)` over Q iff `exact_rank(design) == kept`."""
    n = design.shape[0]
    seen: set[bytes] = set()
    ortho: list[tuple[list[Fraction], Fraction]] = []
    for col in design.T:
        key = col.tobytes()
        if key in seen or not np.any(col):
            continue
        seen.add(key)
        u = [Fraction(float(v)) for v in col]
        for q_vec, q_norm2 in ortho:
            dot = sum(a * b for a, b in zip(u, q_vec, strict=True))
            if dot != 0:
                coeff = dot / q_norm2
                u = [a - coeff * b for a, b in zip(u, q_vec, strict=True)]
        norm2 = sum(a * a for a in u)
        if norm2 != 0:
            ortho.append((u, norm2))
            if len(ortho) > kept:
                return None
    if len(ortho) != kept:
        return None
    y_vec = [Fraction(float(v)) for v in y_col]
    proj = [Fraction(0)] * n
    for q_vec, q_norm2 in ortho:
        dot = sum(a * b for a, b in zip(y_vec, q_vec, strict=True))
        if dot != 0:
            coeff = dot / q_norm2
            proj = [p + coeff * b for p, b in zip(proj, q_vec, strict=True)]
    prop_f = Fraction(float(proportion))
    return [yv - prop_f * pv for yv, pv in zip(y_vec, proj, strict=True)]


def _candidate_tie_pairs(values: np.ndarray, gap_bound: float) -> list[tuple[int, int]]:
    """Return index pairs adjacent in sorted order separated by at most `gap_bound`."""
    if values.size <= 1 or gap_bound <= 0.0:
        return []
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    close = np.flatnonzero(np.diff(sorted_vals) <= gap_bound)
    return [(int(order[k]), int(order[k + 1])) for k in close]


def _refine_exact_zero_and_ties(
    design: np.ndarray,
    y_col: np.ndarray,
    r_col: np.ndarray,
    *,
    proportion: float,
    kept: int,
    err_bound: float,
    snap_exact_zero: bool,
    collapse_ties: bool,
) -> tuple[np.ndarray, list[Fraction] | None]:
    """Certify exact mathematical zeros and exact ties without any floating-point tolerance decisions."""
    r_norm = float(np.linalg.norm(r_col))
    want_zero = snap_exact_zero and proportion == 1.0 and r_norm <= err_bound
    cand_pairs = _candidate_tie_pairs(r_col, 2.0 * err_bound) if collapse_ties else []
    if not want_zero and not cand_pairs:
        return r_col, None

    # Sound exact modular pre-refutation: if rank_F_q(design) == kept, any exact equality
    # r_exact[i] == r_exact[j] (or r_exact == 0) MUST hold modulo q.
    rq = _mod_residual_image(design, y_col, proportion, kept)
    if rq is not None:
        if want_zero and np.any(rq):
            want_zero = False
        if cand_pairs:
            cand_pairs = [(i, j) for i, j in cand_pairs if int(rq[i]) == int(rq[j])]
        if not want_zero and not cand_pairs:
            return r_col, None

    r_exact = _exact_rational_residual(design, y_col, proportion, kept)
    if r_exact is None:
        return r_col, None

    if want_zero and all(v == 0 for v in r_exact):
        return np.zeros_like(r_col, dtype=np.float64), r_exact

    if collapse_ties:
        groups: dict[Fraction, list[int]] = {}
        for idx, val in enumerate(r_exact):
            groups.setdefault(val, []).append(idx)
        out = r_col.copy()
        for val, indices in groups.items():
            if len(indices) > 1:
                out[indices] = float(val)
        return out, r_exact

    return r_col, r_exact


def _exact_fraction_percentile_rank(values: Sequence[Fraction]) -> np.ndarray:
    """Exact average-rank percentile ranking directly over `Fraction` (zero float rounding loss)."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = sorted(range(n), key=values.__getitem__)
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and values[order[end]] == values[order[start]]:
            end += 1
        avg_rank = 0.5 * (start + 1 + end) / float(n)
        for k in range(start, end):
            ranks[order[k]] = avg_rank
        start = end
    return ranks


def _svd_neutralize_with_exact(
    values: np.ndarray,
    neutralizers: np.ndarray,
    *,
    proportion: float = 1.0,
    rcond: float = RCOND,
    snap_exact_zero: bool = False,
    collapse_ties: bool = True,
) -> tuple[np.ndarray, list[list[Fraction] | None]]:
    raw = np.asarray(values, dtype=np.float64)
    squeeze = raw.ndim == 1
    mat_y = raw.reshape(-1, 1) if squeeze else raw.copy()
    mat_x = np.asarray(neutralizers, dtype=np.float64)
    if mat_x.ndim == 1:
        mat_x = mat_x.reshape(-1, 1)
    if mat_y.shape[0] != mat_x.shape[0]:
        raise ValueError(f"row count mismatch: {mat_y.shape[0]} != {mat_x.shape[0]}")
    if mat_y.size == 0 or mat_x.shape[1] == 0:
        exact_none: list[list[Fraction] | None] = [None] * mat_y.shape[1]
        return (mat_y.reshape(-1) if squeeze else mat_y.copy()), exact_none

    design = np.column_stack([mat_x, np.ones(mat_x.shape[0], dtype=np.float64)])
    left, singular, _ = np.linalg.svd(design, full_matrices=False)
    cutoff = rcond * float(singular[0])
    kept = int(np.sum(singular > cutoff))
    basis = left[:, :kept]
    projected = basis @ (basis.T @ mat_y)
    residual = mat_y - float(proportion) * projected
    exact_cols: list[list[Fraction] | None] = [None] * residual.shape[1]

    if proportion > 0.0 and kept > 0 and (snap_exact_zero or collapse_ties):
        cond = float(singular[0] / singular[kept - 1])
        rel_floor = RESIDUAL_BOUND_SAFETY * UNIT_ROUNDOFF * mat_y.shape[0] * (1.0 + cond)
        for col in range(residual.shape[1]):
            y_col = mat_y[:, col]
            y_norm = float(np.linalg.norm(y_col))
            if y_norm == 0.0:
                if snap_exact_zero and proportion == 1.0:
                    residual[:, col] = 0.0
                    exact_cols[col] = [Fraction(0)] * mat_y.shape[0]
                continue
            refined, r_exact = _refine_exact_zero_and_ties(
                design,
                y_col,
                residual[:, col],
                proportion=float(proportion),
                kept=kept,
                err_bound=rel_floor * y_norm,
                snap_exact_zero=snap_exact_zero,
                collapse_ties=collapse_ties,
            )
            residual[:, col] = refined
            exact_cols[col] = r_exact

    return (residual.reshape(-1) if squeeze else residual), exact_cols


def oracle_svd_neutralize(
    values: np.ndarray,
    neutralizers: np.ndarray,
    *,
    proportion: float = 1.0,
    rcond: float = RCOND,
    snap_exact_zero: bool = False,
    collapse_ties: bool = True,
) -> np.ndarray:
    """Exact float64 truncated-SVD OLS neutralization with intercept `[neutralizers, 1]`."""
    residual, _ = _svd_neutralize_with_exact(
        values,
        neutralizers,
        proportion=proportion,
        rcond=rcond,
        snap_exact_zero=snap_exact_zero,
        collapse_ties=collapse_ties,
    )
    return residual


def oracle_percentile_rank(values: np.ndarray) -> np.ndarray:
    """Exact average-rank percentile ranking `rank / n` matching `Series.rank(pct=True, method='average')`."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return np.asarray(stats.rankdata(arr, method="average"), dtype=np.float64) / float(arr.size)


def normalize_era_key(value: object) -> str:
    """Canonical era normalization: strip whitespace and drop leading zeros on digit strings."""
    text = str(value).strip()
    return str(int(text)) if text.isdigit() else text


def oracle_neutralize_grouped(
    values: np.ndarray,
    neutralizers: np.ndarray,
    eras: Sequence[object],
    *,
    proportion: float = 0.5,
    mode: str = "era",
    rank_output: bool = True,
    snap_exact_zero: bool = False,
    collapse_ties: bool = True,
) -> np.ndarray:
    """Independent per-era or global neutralization + optional average-rank percentile ranking."""
    y = np.asarray(values, dtype=np.float64)
    x = np.asarray(neutralizers, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if mode == "global":
        out, exact_cols = _svd_neutralize_with_exact(
            y, x, proportion=proportion, snap_exact_zero=snap_exact_zero, collapse_ties=collapse_ties
        )
        if not rank_output:
            return out
        if exact_cols[0] is not None:
            return _exact_fraction_percentile_rank(exact_cols[0])
        return oracle_percentile_rank(out)
    if mode != "era":
        raise ValueError(f"unsupported mode: {mode!r}")

    norm_eras = [normalize_era_key(e) for e in eras]
    groups: dict[str, list[int]] = {}
    for idx, era in enumerate(norm_eras):
        groups.setdefault(era, []).append(idx)

    out = np.empty_like(y, dtype=np.float64)
    for positions in groups.values():
        pos_arr = np.asarray(positions, dtype=np.intp)
        resid, exact_cols = _svd_neutralize_with_exact(
            y[pos_arr],
            x[pos_arr],
            proportion=proportion,
            snap_exact_zero=snap_exact_zero,
            collapse_ties=collapse_ties,
        )
        if not rank_output:
            out[pos_arr] = resid
        elif exact_cols[0] is not None:
            out[pos_arr] = _exact_fraction_percentile_rank(exact_cols[0])
        else:
            out[pos_arr] = oracle_percentile_rank(resid)
    return out


def oracle_benchmark_neutralize_per_date(
    dates: Sequence[object],
    tickers: Sequence[object],
    predictions: np.ndarray,
    benchmark_lookup: Mapping[tuple[str, str], float],
    *,
    proportion: float = 1.0,
) -> np.ndarray:
    """Independent per-date raw OLS projection against `[benchmark, 1]` at `rcond=1e-6`."""
    y = np.asarray(predictions, dtype=np.float64)
    n = y.size
    date_keys = [str(d) for d in dates]
    ticker_keys = [str(t) for t in tickers]
    if len(date_keys) != n or len(ticker_keys) != n:
        raise ValueError("dates, tickers, and predictions must share length")

    by_date: dict[str, list[int]] = {}
    for idx, date in enumerate(date_keys):
        by_date.setdefault(date, []).append(idx)

    out = np.empty(n, dtype=np.float64)
    for date, positions in by_date.items():
        pos_arr = np.asarray(positions, dtype=np.intp)
        b_vec = np.array([float(benchmark_lookup[(date, ticker_keys[i])]) for i in positions], dtype=np.float64)
        out[pos_arr] = oracle_svd_neutralize(
            y[pos_arr], b_vec, proportion=proportion, snap_exact_zero=False, collapse_ties=False
        )
    return out
