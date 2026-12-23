"""Bounded exact proofs about float64 vectors and the column space of a float64 design.

Since repair-05, Unity's public defined-metric decision runs through exact_spectrum.classify_residuals (unbounded
exact design per date, operational limits only). It reuses this module's root isolation (_lowest_atom_side through a
SpectrumCounter) and integer scaling. The bounded helpers below remain exact, standalone proofs; their budgets no
longer decide a public date.

Every float64 is a dyadic rational, so these are statements over the rationals, never tolerances:

- span_membership: exact rank of the design and whether each vector lies in its column space, by fraction-free
  (Bareiss) integer elimination (each column scales exactly to integers by a power of two).
- modular_nonmembers: [distinct design columns, v] has full column rank modulo the prime P = 2^31 - 1. A nonzero
  maximal minor modulo P is a nonzero rational minor, so v lies outside the column space. Anything else (a design
  that is rank deficient modulo P, or v reducing to zero) is inconclusive and never proves membership or rank.
- spectral_residual_zero: where the residual of v after projection onto S_r, the top-r eigenspace of A = X X^T
  (the official rank-r subspace), is exactly zero. v splits into components on the eigenspaces of A; the eigenvalues
  carrying a nonzero component ("atoms") are 0 when v leaves col(X) and the roots of the minimal polynomial of
  C^T v under C^T C D (C: the distinct columns as integers, D: their multiplicities and power-of-two scales), whose
  eigenvalues are A's nonzero ones up to one common power of two. An atom mu is kept when every eigenvalue >= mu is
  among the top r (N(mu) + E(mu) <= r, with N counting eigenvalues above and E equal to it) and dropped when r of
  them lie above it (N(mu) >= r); both counts are monotone, so the lowest atom decides: dropped -> the residual
  keeps that component (False), kept with no kernel atom -> zero (True). Counts come from the exact characteristic
  polynomial (Faddeev-LeVerrier) by Descartes' rule of signs, which is exact for real-rooted polynomials, at
  power-of-two rational points bisecting a bracket of the lowest atom adaptively (no step cap) until a side is
  decided or the bracket isolates mu among all eigenvalues; E(mu) is exact (gcds of each characteristic polynomial
  and its derivatives with the atom polynomial). Distinct real algebraic numbers are separated, so the bisection
  terminates; arbitrarily close distinct eigenvalues (such as 64(1 + 2^-296) and 64(1 + 2^-298)) only cost more
  steps. Mutually orthogonal groups of columns (connected components of the exact Gram's nonzero pattern) are
  separate blocks: the eigenvalues and atoms of A are the union of the blocks'.
  None has exactly two causes, never conflated in the proof: a proven tie (N(mu) < r < N(mu) + E(mu): LAPACK keeps
  part of an exactly repeated eigenspace, so rank and eigenvalues alone cannot say which directions it keeps; a
  separate scientific tie/projector convention, not a budget), or a budget below.

Budgets: distinct nonzero columns are counted (duplicates and zero columns are free) and the budget is enforced
before any cell is converted: rows x (distinct columns + vectors) <= EXACT_CELL_LIMIT for the rational elimination
(mirroring the computability limit of the frozen Unity oracle) and <= MODULAR_CELL_LIMIT int64 cells for the modular
witness and the spectral check. The spectral check also needs at most SPECTRAL_BLOCK_LIMIT columns per orthogonal
block, at most GRAM_ROW_LIMIT rows (exact int64 limb products), limb work within GRAM_PRODUCT_LIMIT and
GRAM_COMBINE_LIMIT, and block operators within OPERATOR_BIT_LIMIT (which bounds every polynomial's integers, hence
the root separation and the bisection length). A dense wide design (one block beyond the limit) is refused from a
float Gram before any exact work; exact_certificates then proves what it can for such designs. Beyond a budget the
answer is None (not computed), never a guess. Column detection keeps at most budget + 1 distinct column keys.

USAGE:
    exact = span_membership(design, vectors)  # (exact rank, [vector in col(design)]) or None
    certified = modular_nonmembers(design, vectors)  # [True: proven outside col(design); False: inconclusive]
    zero = spectral_residual_zero(design, vector, rank)  # True zero, False nonzero, None undecided
"""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise
from math import gcd, lcm
from operator import mul
from typing import Protocol

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# --------------------------------------------------------------------------- #
# Budgets and distinct columns
# --------------------------------------------------------------------------- #

EXACT_CELL_LIMIT = 40_000
MODULAR_CELL_LIMIT = 2_000_000  # int64 cells: 16 MB (modular residues, spectral limbs)
SPECTRAL_BLOCK_LIMIT = 24  # columns per orthogonal block: exact characteristic polynomial, O(columns^4) big-int ops
GRAM_ROW_LIMIT = 2**15 - 1  # rows x (2^24 - 1)^2 < 2^63: every int64 limb product of the exact Gram is exact
LIMB_BITS = 24
GRAM_PRODUCT_LIMIT = 2**31  # int64 multiply-adds of the limb products (well under a second)
GRAM_COMBINE_LIMIT = 2**22  # Python-int accumulations recombining the limb products
OPERATOR_BIT_LIMIT = 50_000  # block size x largest entry bits: bounds the characteristic polynomial's integers
PRIME = 2**31 - 1  # 2^31 = 1 (mod PRIME), so 2^e = 2^(e mod 31); products of residues stay below 2^62


def _distinct_columns(design: np.ndarray, limit: int) -> tuple[list[int], list[int]] | None:
    """Indices and multiplicities of the distinct nonzero columns, or None as soon as there are more than `limit`."""
    keys: dict[bytes, int] = {}
    indices: list[int] = []
    counts: list[int] = []
    for index, column in enumerate(design.T):
        if not column.any():
            continue
        key = (column + 0.0).tobytes()  # -0.0 and 0.0 are the same rational
        slot = keys.get(key)
        if slot is not None:
            counts[slot] += 1
            continue
        if len(indices) == limit:
            return None
        keys[key] = len(indices)
        indices.append(index)
        counts.append(1)
    return indices, counts


def _columns_within(design: np.ndarray, extra: int, cell_limit: int) -> tuple[list[int], list[int]] | None:
    rows = len(design)
    if rows == 0 or rows * (extra + 1) > cell_limit:
        return None
    return _distinct_columns(design, cell_limit // rows - extra)


# --------------------------------------------------------------------------- #
# Exact rational span
# --------------------------------------------------------------------------- #


def _scaled_integers(column: np.ndarray) -> tuple[list[int], int]:
    """Integers c and a power of two s with column = c / s exactly."""
    ratios = [float(value).as_integer_ratio() for value in column]
    scale = max(denominator for _, denominator in ratios)
    return [numerator * (scale // denominator) for numerator, denominator in ratios], scale


def _integer_column(column: np.ndarray) -> list[int]:
    return _scaled_integers(column)[0]


def span_membership(design: np.ndarray, vectors: np.ndarray) -> tuple[int, list[bool]] | None:
    """Exact rank of `design` and whether each column of `vectors` lies in its column space."""
    design = np.asarray(design, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64).reshape(len(design), -1)
    distinct = _columns_within(design, vectors.shape[1], EXACT_CELL_LIMIT)
    if distinct is None:
        return None
    columns = [_integer_column(design[:, index]) for index in distinct[0]]
    rows, width = len(design), len(columns) + vectors.shape[1]
    matrix = [list(row) for row in zip(*columns, *(_integer_column(v) for v in vectors.T), strict=True)]
    rank, previous = 0, 1
    for col in range(len(columns)):
        pivot = next((r for r in range(rank, rows) if matrix[r][col]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        head, lead = matrix[rank], matrix[rank][col]
        for r in range(rank + 1, rows):
            row, factor = matrix[r], matrix[r][col]
            for c in range(col + 1, width):
                quotient, remainder = divmod(lead * row[c] - factor * head[c], previous)
                if remainder:
                    raise ArithmeticError("exact_span_inexact_bareiss_division")
                row[c] = quotient
            row[col] = 0
        previous, rank = lead, rank + 1
    members = [all(matrix[r][len(columns) + j] == 0 for r in range(rank, rows)) for j in range(vectors.shape[1])]
    return rank, members


# --------------------------------------------------------------------------- #
# Modular full-column-rank witness
# --------------------------------------------------------------------------- #


MODULAR_BLOCK_ROWS = 32  # elimination scratch: at most 32 rows of the residue matrix, never more than it has
RESIDUE_CHUNK = 1 << 15  # conversion temporaries: a few int64/float64 arrays of this many cells


def _residues(values: np.ndarray, out: np.ndarray) -> None:
    """Each float64 (a dyadic rational) as its image in GF(PRIME), written into `out`; exact."""
    for start in range(0, len(values), RESIDUE_CHUNK):
        chunk, target = values[start : start + RESIDUE_CHUNK], out[start : start + RESIDUE_CHUNK]
        mantissa, exponent = np.frexp(chunk)
        np.mod(np.ldexp(mantissa, 53).astype(np.int64), PRIME, out=target)  # chunk = M * 2^(exponent - 53)
        target *= np.left_shift(np.int64(1), (exponent.astype(np.int64) - 53) % 31)
        target %= PRIME


def modular_nonmembers(design: np.ndarray, vectors: np.ndarray) -> list[bool]:
    """True where [distinct design columns, v] has full column rank modulo PRIME (v proven outside col(design));
    False is inconclusive (beyond budget, design rank deficient modulo PRIME, or v reducing to zero)."""
    design = np.asarray(design, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64).reshape(len(design), -1)
    count = vectors.shape[1]
    distinct = _columns_within(design, count, MODULAR_CELL_LIMIT)
    if distinct is None or len(distinct[0]) + 1 > len(design):
        return [False] * count
    columns = distinct[0]
    matrix = np.empty((len(columns) + count, len(design)), dtype=np.int64)  # one row per column, converted in place
    for slot, values in enumerate([design[:, index] for index in columns] + list(vectors.T)):
        _residues(values, matrix[slot])
    scratch = np.empty((min(MODULAR_BLOCK_ROWS, len(matrix) - 1), len(design)), dtype=np.int64)  # largest block
    for index in range(len(columns)):
        row = matrix[index]
        nonzero = np.flatnonzero(row)
        if not nonzero.size:  # rank deficient modulo PRIME: says nothing about the rational rank
            return [False] * count
        pivot = int(nonzero[0])
        row *= pow(int(row[pivot]), PRIME - 2, PRIME)
        row %= PRIME
        for start in range(index + 1, len(matrix), MODULAR_BLOCK_ROWS):
            block = matrix[start : start + MODULAR_BLOCK_ROWS]
            product = scratch[: len(block)]
            np.multiply(block[:, pivot : pivot + 1], row, out=product)
            product %= PRIME
            block -= product
            block %= PRIME
    return [bool(row.any()) for row in matrix[len(columns) :]]


# --------------------------------------------------------------------------- #
# Exact integer Gram by int64 limbs
# --------------------------------------------------------------------------- #


def _dyadic(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """values = m * 2^q exactly, with m an odd int64 (|m| < 2^53) or zero (then q is unused)."""
    fraction, exponent = np.frexp(values)
    mantissa = np.ldexp(fraction, 53).astype(np.int64)
    low = np.where(mantissa != 0, mantissa & -mantissa, 1)  # lowest set bit of |m|, a power of two below 2^53
    trailing = np.frexp(low.astype(np.float64))[1].astype(np.int64) - 1
    return mantissa >> trailing, exponent.astype(np.int64) - 53 + trailing


def _integer_parts(column: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """column = c * 2^f with integer c[i] = sign[i] * magnitude[i] * 2^shift[i]: (magnitude, shift, f, bits of c)."""
    mantissa, exponent = _dyadic(column)
    nonzero = mantissa != 0
    lowest = int(exponent[nonzero].min())
    shift = np.where(nonzero, exponent - lowest, 0)
    magnitude = np.abs(mantissa)
    bits = np.frexp(magnitude.astype(np.float64))[1].astype(np.int64) + shift  # |m| < 2^53 converts exactly
    return mantissa, shift, lowest, int(bits.max())


def _exact_gram(matrix: np.ndarray) -> tuple[np.ndarray, list[int]] | None:
    """C^T C exactly (an object array of Python ints) for matrix[:, j] = c_j * 2^f_j with integer columns c_j, and
    the exponents f_j; None beyond the row, cell or work budgets. Each c_j is split into signed 24-bit limbs, so every
    int64 limb product summed over at most GRAM_ROW_LIMIT rows is exact, and the limb products recombine as Python
    ints."""
    rows, width = matrix.shape
    parts = [_integer_parts(matrix[:, j]) for j in range(width)]
    limbs = -(-max(bits for *_, bits in parts) // LIMB_BITS)
    pairs = limbs * (limbs + 1) // 2
    if (
        rows > GRAM_ROW_LIMIT
        or limbs * rows * width > MODULAR_CELL_LIMIT
        or pairs * rows * width * width > GRAM_PRODUCT_LIMIT
        or pairs * width * width > GRAM_COMBINE_LIMIT
    ):
        return None
    mask = (1 << LIMB_BITS) - 1
    split = np.empty((limbs, rows, width), dtype=np.int64)
    for j, (mantissa, shift, _, _) in enumerate(parts):
        magnitude, sign = np.abs(mantissa), np.sign(mantissa)
        for level in range(limbs):
            offset = LIMB_BITS * level - shift  # limb bits [24 level, 24 level + 24) of |c| = |m| * 2^shift
            right = magnitude >> np.clip(offset, 0, 63)
            left = (magnitude & (mask >> np.clip(-offset, 0, LIMB_BITS))) << np.clip(-offset, 0, LIMB_BITS)
            split[level, :, j] = sign * (np.where(offset >= 0, right, left) & mask)
    gram = np.zeros((width, width), dtype=object)
    for first in range(limbs):
        for second in range(first, limbs):
            product = (split[first].T @ split[second]).astype(object)
            weight = 1 << (LIMB_BITS * (first + second))
            gram += (product if first == second else product + product.T) * weight
    return gram, [lowest for _, _, lowest, _ in parts]


def _components(adjacent: np.ndarray) -> list[list[int]]:
    """Connected components of a symmetric adjacency pattern, each as sorted indices."""
    count, labels = connected_components(csr_matrix(adjacent), directed=False)
    return [np.flatnonzero(labels == label).tolist() for label in range(count)]


def _surely_coupled_beyond(columns: np.ndarray, limit: int) -> bool:
    """A float Gram already links more than `limit` columns (entries above a summation rounding bound): the exact
    blocks are at least that large. A screen only: answering False never decides anything."""
    if columns.shape[1] <= limit:
        return False
    rows = len(columns)
    with np.errstate(all="ignore"):
        product = columns.T @ columns
        magnitude = np.abs(columns)
        bound = (magnitude.T @ magnitude) * (4.0 * rows * np.finfo(np.float64).eps) + rows * np.finfo(np.float64).tiny
        coupled = np.abs(product) > bound
    np.fill_diagonal(coupled, False)
    return max(map(len, _components(coupled))) > limit


# --------------------------------------------------------------------------- #
# Exact polynomials: characteristic, vector-minimal, root counts
# --------------------------------------------------------------------------- #


def _characteristic(matrix: list[list[int]]) -> list[int]:
    """det(x I - matrix) for an integer matrix (constant coefficient first), by Faddeev-LeVerrier: every division
    is exact because the coefficients are integers."""
    size = len(matrix)
    coefficients = [0] * size + [1]
    current = [[0] * size for _ in range(size)]
    for step in range(1, size + 1):
        current = [[sum(map(mul, row, column)) for column in zip(*current, strict=True)] for row in matrix]
        for i in range(size):
            current[i][i] += coefficients[size - step + 1]
        trace = sum(sum(map(mul, matrix[i], column)) for i, column in enumerate(zip(*current, strict=True)))
        quotient, remainder = divmod(-trace, step)
        if remainder:
            raise ArithmeticError("exact_span_inexact_characteristic_division")
        coefficients[size - step] = quotient
    return coefficients


def _minimal(matrix: list[list[int]], vector: list[int]) -> list[int]:
    """Integer coefficients (constant first) of the minimal polynomial of a nonzero `vector` under `matrix`: the
    first Krylov vector dependent on its predecessors, by Bareiss elimination and exact back substitution."""
    size = len(vector)
    krylov = [vector]
    for _ in range(size):
        krylov.append([sum(map(mul, row, krylov[-1])) for row in matrix])
    rows = [[krylov[c][r] for c in range(size + 1)] for r in range(size)]
    degree, previous = 0, 1
    for col in range(size + 1):
        pivot = next((r for r in range(degree, size) if rows[r][col]), None)
        if pivot is None:
            break
        rows[degree], rows[pivot] = rows[pivot], rows[degree]
        head, lead = rows[degree], rows[degree][col]
        for r in range(degree + 1, size):
            row, factor = rows[r], rows[r][col]
            for c in range(col + 1, size + 1):
                quotient, remainder = divmod(lead * row[c] - factor * head[c], previous)
                if remainder:
                    raise ArithmeticError("exact_span_inexact_bareiss_division")
                row[c] = quotient
            row[col] = 0
        previous, degree = lead, degree + 1
    solution = [Fraction(0)] * degree  # A^degree v = sum solution[i] A^i v
    for r in range(degree - 1, -1, -1):
        known = sum((rows[r][c] * solution[c] for c in range(r + 1, degree)), Fraction(0))
        solution[r] = (rows[r][degree] - known) / rows[r][r]
    common = lcm(*(value.denominator for value in solution)) if solution else 1
    return [-int(value * common) for value in solution] + [common]


def _roots_above(polynomial: list[int], numerator: int, exponent: int) -> int:
    """Roots above t = numerator / 2^exponent of a real-rooted integer polynomial (constant first), with
    multiplicity: Descartes' rule of signs on 2^(exponent * degree) p((y + numerator) / 2^exponent), exact when
    every root is real. Roots at t itself become zero low coefficients and are not counted."""
    degree = len(polynomial) - 1
    shifted = [value << (exponent * (degree - i)) for i, value in enumerate(polynomial)]
    for i in range(degree):  # Taylor shift by the integer numerator
        for j in range(degree - 1, i - 1, -1):
            shifted[j] += numerator * shifted[j + 1]
    signs = [value > 0 for value in shifted if value]
    return sum(left != right for left, right in pairwise(signs))


def _projected_square(gram: list[list[int]], vector: list[int]) -> Fraction:
    """v^T G^+ v for v in the range of the integer Gram G (any solution a of G a = v gives v^T a)."""
    size = len(vector)
    rows = [[Fraction(value) for value in gram[i]] + [Fraction(vector[i])] for i in range(size)]
    pivots: list[int] = []
    for col in range(size):
        pivot = next((r for r in range(len(pivots), size) if rows[r][col]), None)
        if pivot is None:
            continue
        at = len(pivots)
        rows[at], rows[pivot] = rows[pivot], rows[at]
        head = [value / rows[at][col] for value in rows[at]]
        rows[at] = head
        for r in range(size):
            if r != at and rows[r][col]:
                factor = rows[r][col]
                rows[r] = [value - factor * top for value, top in zip(rows[r], head, strict=True)]
        pivots.append(col)
    if any(rows[r][size] for r in range(len(pivots), size)):
        raise ArithmeticError("exact_span_projection_inconsistent")
    return sum((vector[col] * rows[at][size] for at, col in enumerate(pivots)), Fraction(0))


def _trimmed(polynomial: list[int]) -> list[int]:
    """Without zero leading (highest-degree) coefficients; [] for the zero polynomial."""
    end = len(polynomial)
    while end and not polynomial[end - 1]:
        end -= 1
    return polynomial[:end]


def _primitive(polynomial: list[int]) -> list[int]:
    """The polynomial divided by its content, leading coefficient positive."""
    polynomial = _trimmed(polynomial)
    if not polynomial:
        return []
    content = gcd(*polynomial)
    sign = -1 if polynomial[-1] < 0 else 1
    return [sign * (value // content) for value in polynomial]


def _gcd(first: list[int], second: list[int]) -> list[int]:
    """A greatest common divisor over the rationals (primitive integer coefficients), by primitive pseudo-remainder
    sequences: every step is exact integer arithmetic."""
    first, second = _primitive(first), _primitive(second)
    if len(first) < len(second):
        first, second = second, first
    while second:
        remainder, lead = list(first), second[-1]
        while len(remainder) >= len(second):
            factor, shift = remainder[-1], len(remainder) - len(second)
            remainder = [lead * value for value in remainder]
            for i, value in enumerate(second):
                remainder[i + shift] -= factor * value
            remainder = _trimmed(remainder)
        first, second = second, _primitive(remainder)
    return first


def _derivative(polynomial: list[int]) -> list[int]:
    return [i * value for i, value in enumerate(polynomial)][1:]


# --------------------------------------------------------------------------- #
# Exact spectral position of a vector relative to the rank-r cut
# --------------------------------------------------------------------------- #


def _power_of_two(exponent: int) -> tuple[int, int]:
    """2^exponent as (numerator, denominator exponent) with a nonnegative denominator exponent."""
    return (1 << exponent, 0) if exponent >= 0 else (1, -exponent)


class SpectrumCounter(Protocol):
    """Exact eigenvalue counts of the design operator (all orthogonal blocks together)."""

    def above(self, numerator: int, exponent: int) -> int: ...

    def multiplicity(self, atoms: list[int], bracket: tuple[int, int], exponent: int) -> int: ...


class _Characteristic:
    """Exact eigenvalue counts from the characteristic polynomial of every orthogonal block."""

    def __init__(self, polynomials: list[list[int]]) -> None:
        self.polynomials = polynomials

    def above(self, numerator: int, exponent: int) -> int:
        """Eigenvalues above numerator / 2^exponent, with multiplicity."""
        return sum(_roots_above(polynomial, numerator, exponent) for polynomial in self.polynomials)

    def multiplicity(self, atoms: list[int], bracket: tuple[int, int], exponent: int) -> int:
        """Multiplicity of the only root of `atoms` in the bracket (see _multiplicity)."""
        return sum(_multiplicity(polynomial, atoms, bracket, exponent) for polynomial in self.polynomials)


def _lowest_atom_side(atoms: list[int], counter: SpectrumCounter, rank: int, upper: int) -> bool | None:
    """The exact position of the lowest root mu of `atoms` (simple real roots in (0, upper)) against the rank cut:
    False when dropped (N(mu) >= rank), True when kept (N(mu) + E(mu) <= rank), None only for a proven tie
    (N(mu) < rank < N(mu) + E(mu): the cut splits mu's own eigenspace). N counts the eigenvalues above mu and E those
    equal to it, both with multiplicity, from `counter` (any exact counting backend with the _Characteristic
    interface: exact_spectrum supplies one for blocks of any size).

    mu is bracketed between powers of two (binary search on the exponent from Cauchy's lower root bound), then the
    bracket (low, high] is bisected adaptively with no step cap. Each step either decides a side from the counts at
    its ends (N(high) >= rank: dropped; N(low) <= rank: kept) or, once mu is the only atom in the bracket and every
    eigenvalue in it equals mu (its multiplicity E from gcds with the atom polynomial and successive derivatives),
    proves the tie. Distinct real algebraic numbers are a positive distance apart, so bisection reaches that
    isolation: the loop terminates, and its length is log2(bracket / separation of mu from the other eigenvalues)."""
    degree = len(atoms) - 1
    if _roots_above(atoms, 0, 0) != degree or _roots_above(atoms, upper, 0):
        raise ArithmeticError("exact_span_atoms_outside_spectrum")

    above = counter.above

    def atom_at_or_below(point: tuple[int, int]) -> bool:
        return _roots_above(atoms, *point) < degree

    # Cauchy: every root has |z| >= |a0| / (|a0| + max |ai|) > 2^floor_exponent.
    floor_exponent = abs(atoms[0]).bit_length() - (abs(atoms[0]) + max(map(abs, atoms[1:]))).bit_length() - 1
    low_exponent, high_exponent = floor_exponent, upper.bit_length()  # no atom <= 2^low; one <= 2^high
    while high_exponent - low_exponent > 1:
        middle = (low_exponent + high_exponent) // 2
        if atom_at_or_below(_power_of_two(middle)):
            high_exponent = middle
        else:
            low_exponent = middle
    (low, low_shift), (high, high_shift) = _power_of_two(low_exponent), _power_of_two(high_exponent)
    exponent = max(low_shift, high_shift)
    low, high = low << (exponent - low_shift), high << (exponent - high_shift)
    count_low, count_high = above(low, exponent), above(high, exponent)
    multiplicity: int | None = None
    while True:
        if count_high >= rank:
            return False
        if count_low <= rank:
            return True
        if _roots_above(atoms, low, exponent) - _roots_above(atoms, high, exponent) == 1:  # mu alone among atoms
            if multiplicity is None:
                multiplicity = counter.multiplicity(atoms, (low, high), exponent)
            if count_low - count_high == multiplicity:  # isolated: N(mu) = count_high < rank < count_low
                return None
        low, high, exponent = 2 * low, 2 * high, exponent + 1
        middle = (low + high) // 2
        if atom_at_or_below((middle, exponent)):
            high, count_high = middle, above(middle, exponent)
        else:
            low, count_low = middle, above(middle, exponent)


def _multiplicity(polynomial: list[int], atoms: list[int], bracket: tuple[int, int], exponent: int) -> int:
    """Multiplicity of mu as a root of `polynomial`, for mu the only root of the squarefree real-rooted `atoms` in
    (low, high] = bracket / 2^exponent: the number of successive derivatives vanishing at mu, where `f` vanishes at
    mu exactly when gcd(f, atoms), whose roots are roots of `atoms`, has a root in the bracket."""
    low, high = bracket
    count, current = 0, polynomial
    while len(current) > 1:
        common = _gcd(current, atoms)
        if len(common) < 2 or _roots_above(common, low, exponent) == _roots_above(common, high, exponent):
            break
        count, current = count + 1, _derivative(current)
    return count


def spectral_residual_zero(design: np.ndarray, vector: np.ndarray, rank: int) -> bool | None:
    """Whether the residual of `vector` after projection onto the top-`rank` eigenspace of design @ design.T is
    exactly zero (True: every component kept) or provably nonzero (False: some component dropped); None for a proven
    tie (the cut splits the eigenspace of the lowest component) or when a budget is exceeded."""
    design = np.asarray(design, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    distinct = _columns_within(design, 1, MODULAR_CELL_LIMIT)
    if distinct is None or not distinct[0] or not vector.any():
        return None
    indices, weights = distinct
    columns = design[:, indices]
    if _surely_coupled_beyond(columns, SPECTRAL_BLOCK_LIMIT):
        return None
    exact = _exact_gram(np.column_stack([columns, vector]))
    if exact is None:
        return None
    gram, exponents = exact
    width = len(indices)
    blocks = _components(np.asarray(gram[:width, :width] != 0, dtype=bool))
    if max(map(len, blocks)) > SPECTRAL_BLOCK_LIMIT:
        return None
    lowest = min(exponents[:width])
    scales = [weight << (2 * (exponent - lowest)) for weight, exponent in zip(weights, exponents[:width], strict=True)]
    upper = sum(int(gram[j, j]) * scales[j] for j in range(width)) + 1  # the trace bounds every eigenvalue
    characteristic: list[list[int]] = []
    loaded: list[tuple[list[list[int]], list[list[int]], list[int]]] = []  # (Gram, operator, C^T v != 0) per block
    for block in blocks:
        local = [[int(gram[p, q]) for q in block] for p in block]
        operator = [[local[a][b] * scales[q] for b, q in enumerate(block)] for a in range(len(block))]
        if len(block) * max(abs(value).bit_length() for row in operator for value in row) > OPERATOR_BIT_LIMIT:
            return None
        characteristic.append(_characteristic(operator))
        load = [int(gram[p, width]) for p in block]
        if any(load):
            loaded.append((local, operator, load))

    sides = []
    for _, operator, load in loaded:
        side = _lowest_atom_side(_minimal(operator, load), _Characteristic(characteristic), rank, upper)
        if side is False:
            return False  # a dropped component survives in the residual whatever the cut does elsewhere
        sides.append(side)
    if int(gram[width, width]) != sum((_projected_square(local, load) for local, _, load in loaded), Fraction(0)):
        # a kernel component: dropped when the exact rank (eigenvalues above 0) is at least r
        exact_rank = sum(_roots_above(polynomial, 0, 0) for polynomial in characteristic)
        return False if exact_rank >= rank else None
    return True if all(sides) else None
