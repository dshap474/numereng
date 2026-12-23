"""Exact nonzero-residual certificates for vectors the bounded exact_span proofs leave pending, one design per date.

Since repair-05 the public Unity decision is exact_spectrum.classify_residuals, which does not call these
certificates. They remain exact standalone helpers, and exact_design reuses the rational reconstruction (_rational).

Every float64 is a dyadic rational and reduction modulo the prime q = 2^31 - 1 is a ring map from the dyadic
rationals onto GF(q), so modular ranks, minors and Krylov dimensions are exact LOWER bounds of the rational ones, and
a modular rank profile proposes the rows and columns of witnesses that are then checked in integer arithmetic.
Nothing is decided by a tolerance, and neither certificate ever proves a zero residual (that stays with exact_span):

- outside col(X) (left-null witness): integers y with y^T X = 0 and y^T g != 0, verified exactly over every distinct
  column, prove g outside col(X); the official subspace S_r lies in col(X), so g's residual is nonzero. y lives on a
  modular row basis B of X plus one row i whose modular residual of g is nonzero: y = D e_i - sum_b n_b e_b with
  X_{B,J}^T (n / D) = x_{i,J} on a modular column basis J, solved exactly by Dixon p-adic lifting and rational
  reconstruction. Dependent columns, which defeat the full-column-rank modular witness, are no obstacle. If the
  modular profile undercounts the rational rank the exact check fails and nothing is decided.
- many atoms (Krylov count): the distinct eigenvalues of X X^T carrying a component of g number at least
  dim span{h, M h, M^2 h, ...} modulo q, with h = X^T g and M = X^T X W (distinct columns, W their multiplicities).
  Kept atoms are distinct eigenvalues among the top r, and an atom split by the cut leaves fewer than r kept, so r + 1
  atoms force a dropped component: the residual is nonzero.

Budgets: the design and vector residues within MODULAR_CELL_LIMIT int64 cells, a modular rank of at most SOLVE_LIMIT,
integer-scaled entries of at most ENTRY_BIT_LIMIT bits, and at most LIFT_LIMIT p-adic digits. Peak memory is a few
copies of the residue matrix (16 MB each at the cell limit) plus the Dixon digits (LIFT_LIMIT x rank int64). Beyond a
budget a certificate is not attempted, so the vector stays unproven.

USAGE:
    proven = residuals_nonzero(design, vectors, rank)  # per vector: True proven nonzero, False not proven
"""

from __future__ import annotations

from math import ceil, log2

import numpy as np

from numereng.features.scoring.exact_span import (
    MODULAR_CELL_LIMIT,
    PRIME,
    _distinct_columns,
    _integer_parts,
    _residues,
)

# --------------------------------------------------------------------------- #
# Budgets and modular arithmetic
# --------------------------------------------------------------------------- #

SOLVE_LIMIT = 2_048  # modular rank: Dixon's int64 limb products (< 2^52) summed over at most 2^11 terms stay exact
ENTRY_BIT_LIMIT = 4_096  # bits of an integer-scaled design entry (a column's exponent spread plus 53)
LIFT_LIMIT = 20_000  # p-adic digits of Dixon lifting (about 620,000 solution bits)
DIXON_LIMB_BITS = 21
HALF = 1 << 16


def _mod_matmul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """(left @ right) mod PRIME for residue matrices, exactly, through float64 BLAS: 16-bit halves keep every
    product below 2^32 and every sum below 2^53 for inner dimensions up to 2^21."""
    left_high, left_low = np.divmod(left, HALF)
    right_high, right_low = np.divmod(right, HALF)

    def exact(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64) % PRIME

    high = exact(left_high, right_high)
    middle = (exact(left_high, right_low) + exact(left_low, right_high)) % PRIME
    return (high * (HALF * HALF % PRIME) + middle * HALF + exact(left_low, right_low)) % PRIME


def _residue_columns(columns: list[np.ndarray]) -> np.ndarray:
    """One int64 row of residues per column (images in GF(PRIME) of the dyadic values)."""
    out = np.empty((len(columns), len(columns[0]) if columns else 0), dtype=np.int64)
    for slot, values in enumerate(columns):
        _residues(np.asarray(values, dtype=np.float64), out[slot])
    return out


def _inverse(matrix: np.ndarray) -> np.ndarray | None:
    """The inverse modulo PRIME of a square residue matrix, or None when it is singular modulo PRIME."""
    size = len(matrix)
    work = np.concatenate([matrix % PRIME, np.eye(size, dtype=np.int64)], axis=1)
    for col in range(size):
        candidates = np.flatnonzero(work[col:, col]) + col
        if not candidates.size:
            return None
        pivot = int(candidates[0])
        work[[col, pivot]] = work[[pivot, col]]
        work[col] = work[col] * pow(int(work[col, col]), PRIME - 2, PRIME) % PRIME
        others = np.flatnonzero(work[:, col])
        others = others[others != col]
        if others.size:
            work[others] = (work[others] - work[others, col : col + 1] * work[col]) % PRIME
    return work[:, size:]


# --------------------------------------------------------------------------- #
# Exact rational solve: Dixon p-adic lifting
# --------------------------------------------------------------------------- #


def _limbs(entries: list[list[int]], bits: int) -> np.ndarray:
    """Signed DIXON_LIMB_BITS-bit limbs of an integer matrix: entries = sum_l limbs[l] 2^(DIXON_LIMB_BITS l)."""
    count = max(1, ceil(bits / DIXON_LIMB_BITS))
    mask = (1 << DIXON_LIMB_BITS) - 1
    out = np.zeros((count, len(entries), len(entries[0])), dtype=np.int64)
    for a, row in enumerate(entries):
        for b, value in enumerate(row):
            magnitude, sign = abs(value), -1 if value < 0 else 1
            level = 0
            while magnitude:
                out[level, a, b] = sign * (magnitude & mask)
                magnitude >>= DIXON_LIMB_BITS
                level += 1
    return out


def _log2_norm(values: list[int]) -> float:
    return 0.5 * log2(sum(value * value for value in values)) if any(values) else 0.0


def _rational(value: int, modulus: int, bound: int) -> tuple[int, int] | None:
    """n / d with |n| <= bound, d > 0 and n = d value (mod modulus), by the half extended Euclidean algorithm."""
    r0, r1, s0, s1 = modulus, value % modulus, 0, 1
    while r1 > bound:
        quotient = r0 // r1
        r0, r1, s0, s1 = r1, r0 - quotient * r1, s1, s0 - quotient * s1
    if s1 == 0:
        return None
    return (r1, s1) if s1 > 0 else (-r1, -s1)


def _solve(matrix: list[list[int]], inverse: np.ndarray, rhs: list[int], bits: int) -> tuple[list[int], int] | None:
    """Exact rational solution n / D of matrix x = rhs (integer, nonsingular modulo PRIME with `inverse`), as
    numerators and one positive common denominator; None beyond LIFT_LIMIT. Unverified: callers check the identity
    they need in integer arithmetic."""
    size = len(rhs)
    columns = [_log2_norm([row[j] for row in matrix]) for j in range(size)]
    determinant = sum(columns)  # Hadamard: log2 |det| and, with rhs replacing one column, log2 |numerator|
    numerator = determinant - min(columns) + _log2_norm(rhs)
    steps = ceil((determinant + numerator + 4) / log2(PRIME))
    if steps > LIFT_LIMIT:
        return None
    limbs = _limbs(matrix, bits)
    shifts = [1 << (DIXON_LIMB_BITS * level) for level in range(len(limbs))]
    flat = limbs.reshape(-1, size)
    residual = np.array(rhs, dtype=object)
    digits = np.empty((steps, size), dtype=np.int64)
    for step in range(steps):
        digit = _mod_matmul(inverse, (residual % PRIME).astype(np.int64)[:, None])[:, 0]
        digits[step] = digit
        product = (flat @ digit).reshape(len(limbs), size).astype(object)  # each sum < 2^63
        exact = sum((product[level] * shifts[level] for level in range(len(limbs))), np.zeros(size, dtype=object))
        difference = residual - exact
        residual = difference // PRIME
        if any(difference - residual * PRIME):
            raise ArithmeticError("exact_certificates_inexact_lifting")
    level, power = digits.astype(object), PRIME
    while len(level) > 1:  # combine p-adic digits pairwise: sum_k digit_k PRIME^k
        if len(level) % 2:
            level = np.vstack([level, np.zeros((1, size), dtype=object)])
        level, power = level[0::2] + level[1::2] * power, power * power
    modulus, bound = PRIME**steps, 1 << ceil(numerator + 1)
    denominator, numerators = 1, []
    for value in level[0]:
        scaled = value * denominator % modulus
        candidate = scaled - modulus if scaled > modulus // 2 else scaled
        if abs(candidate) > bound:
            found = _rational(scaled, modulus, bound)
            if found is None:
                return None
            candidate, factor = found
            denominator *= factor
            numerators = [previous * factor for previous in numerators]
        numerators.append(candidate)
    return numerators, denominator


# --------------------------------------------------------------------------- #
# Certificates
# --------------------------------------------------------------------------- #


class _Design:
    """The distinct nonzero design columns, their multiplicities and residues, shared by every vector of a date."""

    def __init__(self, design: np.ndarray, distinct: tuple[list[int], list[int]]) -> None:
        self.design = design
        self.indices, self.weights = distinct
        self.residues = _residue_columns([design[:, index] for index in self.indices]).T  # rows x columns
        self.parts = [_integer_parts(design[:, index]) for index in self.indices]
        self._operator: np.ndarray | None = None

    def integer(self, row: int, column: int) -> int:
        mantissa, shift, _, _ = self.parts[column]
        return int(mantissa[row]) << int(shift[row])

    def operator(self) -> np.ndarray:
        """X^T X W modulo PRIME (W: column multiplicities), computed once per date."""
        if self._operator is None:
            gram = _mod_matmul(self.residues.T, self.residues)
            self._operator = gram * np.array(self.weights, dtype=np.int64) % PRIME
        return self._operator


def _krylov_atoms_exceed(design: _Design, vector: np.ndarray, rank: int) -> bool:
    """True when dim span{h, M h, ...} modulo PRIME exceeds `rank` (h = X^T g, M = X^T X W): more than `rank` atoms."""
    width = len(design.indices)
    if width <= rank:
        return False  # at most `width` nonzero atoms are visible in coefficient space
    operator = design.operator()
    current = _mod_matmul(design.residues.T, _residue_columns([vector]).T)[:, 0]
    basis = np.zeros((0, width), dtype=np.int64)  # reduced row echelon form modulo PRIME
    pivots: list[int] = []
    for _ in range(rank + 1):
        reduced = (current - _mod_matmul(current[pivots][None, :], basis)[0]) % PRIME if pivots else current.copy()
        nonzero = np.flatnonzero(reduced)
        if not nonzero.size:
            return False  # the Krylov space closed at this dimension
        pivot = int(nonzero[0])
        reduced = reduced * pow(int(reduced[pivot]), PRIME - 2, PRIME) % PRIME
        basis = (basis - np.outer(basis[:, pivot], reduced) % PRIME) % PRIME
        basis, pivots = np.vstack([basis, reduced]), [*pivots, pivot]
        current = _mod_matmul(operator, current[:, None])[:, 0]
    return True


def _row_profile(matrix: np.ndarray, width: int) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """Column-pivoted elimination modulo PRIME of the first `width` columns (later columns are carried along): pivot
    rows B and columns J with matrix[B, J] nonsingular, and the remaining rows, in which every one of the first `width`
    columns is now zero and each carried column holds y^T v for y = e_i - (combination of rows B) with y^T X = 0."""
    work = matrix.copy()
    active = np.ones(len(work), dtype=bool)
    rows: list[int] = []
    columns: list[int] = []
    for col in range(width):
        candidates = np.flatnonzero(active & (work[:, col] != 0))
        if not candidates.size:
            continue
        pivot = int(candidates[0])
        work[pivot, col:] = work[pivot, col:] * pow(int(work[pivot, col]), PRIME - 2, PRIME) % PRIME
        active[pivot] = False
        rows.append(pivot)
        columns.append(col)
        update = candidates[1:]
        if update.size:
            work[update, col:] = (work[update, col:] - work[update, col : col + 1] * work[pivot, col:]) % PRIME
    return rows, columns, np.flatnonzero(active), work[:, width:]


def _left_null_nonmembers(design: _Design, vectors: np.ndarray, open_: list[int]) -> set[int]:
    """Indices (into vectors' columns) proven outside col(X) by an exactly verified left-null witness."""
    width, count = len(design.indices), len(open_)
    if len(design.design) * (width + count) > MODULAR_CELL_LIMIT:
        return set()
    bits = max(part[3] for part in design.parts)
    if bits > ENTRY_BIT_LIMIT:
        return set()
    residues = np.concatenate([design.residues, _residue_columns([vectors[:, j] for j in open_]).T], axis=1)
    basis_rows, basis_columns, remaining, carried = _row_profile(residues, width)
    if not remaining.size or len(basis_rows) > SOLVE_LIMIT:
        return set()
    transposed = [[design.integer(row, column) for row in basis_rows] for column in basis_columns]
    inverse = _inverse(np.array([[value % PRIME for value in line] for line in transposed], dtype=np.int64))
    if inverse is None:
        raise ArithmeticError("exact_certificates_profile_singular")
    vector_parts = {j: _integer_parts(vectors[:, j]) for j in open_}
    basis_integers = [[design.integer(basis, column) for column in range(width)] for basis in basis_rows]
    proven: set[int] = set()
    tried: set[int] = set()
    for slot, j in enumerate(open_):
        if j in proven:
            continue
        nonzero = [int(row) for row in remaining[np.flatnonzero(carried[remaining, slot])] if int(row) not in tried]
        if not nonzero:
            continue
        row = nonzero[0]
        tried.add(row)
        solved = _solve(transposed, inverse, [design.integer(row, column) for column in basis_columns], bits)
        if solved is None:
            continue
        numerators, denominator = solved
        combined = np.array(numerators, dtype=object) @ np.array(basis_integers, dtype=object)
        if any(denominator * design.integer(row, column) != combined[column] for column in range(width)):
            continue  # not a left-null vector of X: the modular profile undercounted the rational rank
        for other in open_:
            mantissa, shift, _, _ = vector_parts[other]
            value = [int(mantissa[r]) << int(shift[r]) for r in (row, *basis_rows)]
            if denominator * value[0] != sum(n * v for n, v in zip(numerators, value[1:], strict=True)):
                proven.add(other)
    return proven


def residuals_nonzero(design: np.ndarray, vectors: np.ndarray, rank: int) -> list[bool]:
    """Per column of `vectors`: True when its residual after projection onto the official top-`rank` subspace of
    design @ design.T is proven nonzero (more than `rank` atoms, or outside the column space); False when not proven
    (zero, a tie, or beyond a budget). The design's residues, Gram and rank profile are built once for all vectors."""
    design = np.asarray(design, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64).reshape(len(design), -1)
    if not len(design) or len(design) * (vectors.shape[1] + 1) > MODULAR_CELL_LIMIT:
        return [False] * vectors.shape[1]
    distinct = _distinct_columns(design, MODULAR_CELL_LIMIT // len(design) - vectors.shape[1])
    if distinct is None or not distinct[0]:
        return [False] * vectors.shape[1]
    shared = _Design(design, distinct)
    proven = [
        vectors[:, j].any() and _krylov_atoms_exceed(shared, vectors[:, j], rank) for j in range(vectors.shape[1])
    ]
    open_ = [j for j, done in enumerate(proven) if not done and vectors[:, j].any()]
    if open_:
        for j in _left_null_nonmembers(shared, vectors, open_):
            proven[j] = True
    return [bool(value) for value in proven]
