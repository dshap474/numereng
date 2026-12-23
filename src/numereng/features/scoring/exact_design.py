"""Exact per-date design for the D2 residual decision: one integer Gram, the exact rank and exact span membership.

Every float64 is a dyadic rational. Each distinct nonzero design column and each vector is scaled by its own power of
two to an integer column (spans, ranks and memberships are unchanged). `DateDesign` builds the exact Gram of those
integer columns once per date, and every decision about the date's vectors reuses it:

- Gram: signed 16-bit limbs through float64 BLAS. The limb columns are cut into tiles of at most TILE_LIMBS and
  each pair of tiles is streamed by row blocks of at most 2^20 rows: every limb product is an integer below 2^32 and
  every partial sum below 2^52, so each block product is exact whatever the summation order. Blocks accumulate in
  int64 for at most 2^30 rows (entries below 2^62), then flush into Python integers, and the limbs recombine per
  tile as Python integers (int64 only while the level sums provably fit). Memory is one tile pair, whatever the
  number of limbs or rows; nothing is capped.
- rank and basis: the row echelon pivots of the Gram modulo a prime q are columns J whose Gram G_JJ is nonsingular
  modulo q (a symmetric matrix is nonsingular on any maximal set of independent columns), hence over the rationals:
  a LOWER bound on the rank. Every other column k is then verified to lie in span(C_J) exactly: Dixon lifting
  solves G_JJ a = G_Jk, the solution is checked in integer arithmetic, and the squared distance G_kk - G_kJ a must
  be zero. A failed check proves one more independent column; RANK_PRIMES primes are tried in a fixed descending
  order below 2^31, skipping any whose modular rank is below the proven bound. A prime undercounts only when it
  divides a nonzero maximal minor; inputs can make every scheduled prime do so (a column whose squared norm is
  divisible by each of them), so after RANK_PRIMES the exact fallback decides: fraction-free (Bareiss) symmetric
  elimination with diagonal pivots per orthogonal block of the exact Gram. Each pivot is a leading principal minor
  (every division exact, by Sylvester's identity) and, the Gram being positive semidefinite, a zero Schur diagonal
  means a column in the span of the pivots: the pivots are a basis and their count the exact rank. det G_JJ is the
  product of the blocks' last pivots, so the first scheduled prime not dividing it inverts G_JJ (at most
  log2(det G_JJ) / 30 + 1 tries) for the exact solves below.
- membership: for a verified basis J, s = G_gg - h^T G_JJ^-1 h (h = G_Jg) is the squared distance of g from col(X)
  and equals det G_{J+g} / det G_JJ. s nonzero modulo a prime at which G_JJ is invertible proves g outside col(X);
  otherwise Dixon decides exactly (D G_gg - h^T n = 0 for the verified solution n / D).

Dixon (p-adic lifting with rational reconstruction) tries reconstruction at doubling checkpoints and accepts a
candidate only after an exact integer check of G_JJ n = D rhs, so it stops early when the true solution is small and
otherwise reaches the Hadamard bound, where reconstruction is guaranteed. Exact products longer than 2^21 - 1 terms
are split into chunks whose partial sums stay exact.

Every step terminates mathematically and none is capped: time grows with the input and is not bounded here. Only
the process itself can run out (MemoryError), which classify_residuals reports as "resource": unknown, never a
mathematical answer. ExactResourceLimit is kept for that report.

USAGE:
    exact = DateDesign(design, vectors)
    rank = len(exact.basis())  # the verified exact rank of the design
    inside = exact.member(0)  # vector 0 lies in col(design), exactly
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from itertools import count
from math import ceil, isqrt, log2

import numpy as np

from numereng.features.scoring.exact_certificates import _rational
from numereng.features.scoring.exact_span import _components, _distinct_columns, _integer_parts

# --------------------------------------------------------------------------- #
# Limits and primes
# --------------------------------------------------------------------------- #

LIMB_BITS = 16
LIMB_MASK = (1 << LIMB_BITS) - 1
BLOCK_ROWS = 1 << 20  # rows per streamed Gram block: limb products < 2^32 summed over them stay below 2^52
BLOCK_CELLS = 1 << 22  # float64 limb cells per streamed block (32 MB)
TILE_LIMBS = 2_048  # limb columns per Gram tile: one int64 tile pair is at most 32 MB (memory, not a cap)
FLUSH_ROWS = 1 << 30  # rows summed in an int64 limb tile before it flushes into Python ints: entries < 2^62
INNER_LIMIT = (1 << 21) - 1  # inner terms per float64 product of 16-bit limbs: sums < 2^53 (longer: chunked)
RANK_PRIMES = 8  # modular rank attempts before the exact fraction-free fallback (not a cap)
SCHUR_PRIMES = 3  # modular nonmember witnesses tried before the exact membership solve


class ExactResourceLimit(Exception):
    """The process could not complete exact work (memory): the decision is unknown, never a mathematical answer."""


def _is_prime(value: int) -> bool:
    """Deterministic Miller-Rabin, exact below 3,215,031,751 with bases 2, 3, 5, 7."""
    if value < 2:
        return False
    for small in (2, 3, 5, 7):
        if value % small == 0:
            return value == small
    odd, twos = value - 1, 0
    while odd % 2 == 0:
        odd, twos = odd // 2, twos + 1
    for base in (2, 3, 5, 7):
        x = pow(base, odd, value)
        if x in (1, value - 1):
            continue
        for _ in range(twos - 1):
            x = x * x % value
            if x == value - 1:
                break
        else:
            return False
    return True


_PRIMES: list[int] = []
_PRIMES_LOCK = threading.Lock()


def prime(index: int) -> int:
    """The index-th prime below 2^31 in descending order (2^31 - 1, 2^31 - 19, ...): one fixed sequence."""
    with _PRIMES_LOCK:
        candidate = _PRIMES[-1] - 2 if _PRIMES else 2**31 - 1
        while len(_PRIMES) <= index:
            if _is_prime(candidate):
                _PRIMES.append(candidate)
            candidate -= 2
        return _PRIMES[index]


# --------------------------------------------------------------------------- #
# Modular arithmetic (residues in [0, q), q < 2^31)
# --------------------------------------------------------------------------- #


def mod_matmul(left: np.ndarray, right: np.ndarray, q: int) -> np.ndarray:
    """(left @ right) mod q exactly through float64 BLAS: 16-bit halves keep every product below 2^32 and every sum
    below 2^53 for inner dimensions below 2^21; longer inner dimensions are summed by chunks modulo q."""
    if left.shape[1] > INNER_LIMIT:
        total = np.zeros((left.shape[0], right.shape[1]), dtype=np.int64)
        for start in range(0, left.shape[1], INNER_LIMIT):
            stop = start + INNER_LIMIT
            total = (total + mod_matmul(left[:, start:stop], right[start:stop], q)) % q
        return total
    left_high, left_low = np.divmod(left, 1 << 16)
    right_high, right_low = np.divmod(right, 1 << 16)

    def exact(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64) % q

    high = exact(left_high, right_high)
    middle = (exact(left_high, right_low) + exact(left_low, right_high)) % q
    return (high * ((1 << 32) % q) + middle * (1 << 16) + exact(left_low, right_low)) % q


def residues(matrix: np.ndarray, q: int) -> np.ndarray:
    """An object array of Python ints modulo q, as int64."""
    return (matrix % q).astype(np.int64)


def mod_pivots(matrix: np.ndarray, q: int) -> list[int]:
    """Pivot columns of the row echelon form of a residue matrix modulo q: a maximal set of independent columns."""
    work = matrix % q
    rank, pivots = 0, []
    for col in range(work.shape[1]):
        if rank == len(work):
            break
        nonzero = np.flatnonzero(work[rank:, col])
        if not nonzero.size:
            continue
        pivot = rank + int(nonzero[0])
        if pivot != rank:
            work[[rank, pivot]] = work[[pivot, rank]]
        work[rank, col:] = work[rank, col:] * pow(int(work[rank, col]), q - 2, q) % q
        below = rank + 1 + np.flatnonzero(work[rank + 1 :, col])
        if below.size:
            work[below, col:] = (work[below, col:] - work[below, col : col + 1] * work[rank, col:] % q) % q
        pivots.append(col)
        rank += 1
    return pivots


def mod_inverse(matrix: np.ndarray, q: int) -> np.ndarray | None:
    """The inverse modulo q of a square residue matrix, or None when it is singular modulo q."""
    size = len(matrix)
    work = np.concatenate([matrix % q, np.eye(size, dtype=np.int64)], axis=1)
    for col in range(size):
        candidates = np.flatnonzero(work[col:, col]) + col
        if not candidates.size:
            return None
        pivot = int(candidates[0])
        work[[col, pivot]] = work[[pivot, col]]
        work[col] = work[col] * pow(int(work[col, col]), q - 2, q) % q
        others = np.flatnonzero(work[:, col])
        others = others[others != col]
        if others.size:
            work[others] = (work[others] - work[others, col : col + 1] * work[col] % q) % q
    return work[:, size:]


# --------------------------------------------------------------------------- #
# Exact integer products by limbs
# --------------------------------------------------------------------------- #


def _column_limbs(mantissa: np.ndarray, shift: np.ndarray, levels: int) -> np.ndarray:
    """Signed 16-bit limbs (rows x levels, float64) of the integers mantissa * 2^shift (|mantissa| < 2^53)."""
    magnitude, sign = np.abs(mantissa)[:, None], np.sign(mantissa)[:, None]
    offset = LIMB_BITS * np.arange(levels)[None, :] - shift[:, None]  # limb bits [16 l, 16 l + 16) of |m| 2^shift
    right = magnitude >> np.clip(offset, 0, 63)
    up = np.clip(-offset, 0, LIMB_BITS)
    left = (magnitude & (LIMB_MASK >> up)) << up
    return (sign * (np.where(offset >= 0, right, left) & LIMB_MASK)).astype(np.float64)


def _tiles(levels: list[int]) -> list[list[int]]:
    """Consecutive column groups whose limbs total at most TILE_LIMBS (a wider single column forms its own group)."""
    tiles: list[list[int]] = [[]]
    used = 0
    for j, count_ in enumerate(levels):
        if tiles[-1] and used + count_ > TILE_LIMBS:
            tiles.append([])
            used = 0
        tiles[-1].append(j)
        used += count_
    return tiles


def _limb_tile(
    columns: list[tuple[np.ndarray, np.ndarray, int]], levels: list[int], tile: tuple[list[int], list[int]], rows: int
) -> np.ndarray:
    """The exact limb Gram between two column tiles (int64, or object once any entry could exceed 2^62)."""
    first, second = tile
    same = first is second
    widths = [sum(levels[j] for j in group) for group in (first, second)]
    block = max(1, min(rows, BLOCK_ROWS, BLOCK_CELLS // (widths[0] if same else widths[0] + widths[1])))
    flushed: np.ndarray | None = None
    accumulated = np.zeros((widths[0], widths[1]), dtype=np.int64)
    pending = 0  # rows summed into `accumulated` since the last flush
    for begin in range(0, rows, block):
        stop = min(rows, begin + block)
        parts = []
        for group in (first,) if same else (first, second):
            part = np.empty((stop - begin, sum(levels[j] for j in group)), dtype=np.float64)
            offset = 0
            for j in group:
                mantissa, shift, _ = columns[j]
                part[:, offset : offset + levels[j]] = _column_limbs(mantissa[begin:stop], shift[begin:stop], levels[j])
                offset += levels[j]
            parts.append(part)
        if pending + (stop - begin) > FLUSH_ROWS:
            flushed = accumulated.astype(object) if flushed is None else flushed + accumulated.astype(object)
            accumulated[:] = 0
            pending = 0
        accumulated += (parts[0].T @ parts[-1]).astype(np.int64)  # exact: < 2^20 terms below 2^32 each
        pending += stop - begin
    return accumulated if flushed is None else flushed + accumulated.astype(object)


def exact_gram(columns: list[tuple[np.ndarray, np.ndarray, int]], rows: int) -> np.ndarray:
    """C^T C as an object array of Python ints for integer columns c_j = mantissa_j * 2^shift_j, given as
    (mantissa, shift, bits); exact, by tiles of limb columns streamed by row blocks."""
    levels = [max(1, -(-bits // LIMB_BITS)) for _, _, bits in columns]
    width = len(columns)
    gram = np.zeros((width, width), dtype=object)
    tiles = _tiles(levels)
    for a, first in enumerate(tiles):
        for second in tiles[a:]:
            limbs = _limb_tile(columns, levels, (first, second), rows)
            block = _recombine(limbs, [levels[j] for j in first], [levels[j] for j in second], rows)
            gram[np.ix_(first, second)] = block
            if second is not first:
                gram[np.ix_(second, first)] = block.T
    return gram


def _recombine(limbs: np.ndarray, first: list[int], second: list[int], rows: int) -> np.ndarray:
    """sum_{a,b} L[(i, a), (j, b)] 2^(16 (a + b)) per column pair (i, j) of a limb tile, as Python ints. Each level sum
    adds at most min(depths) entries below rows 2^32: int64 while that stays below 2^62, else Python ints."""
    deep = (max(first), max(second))
    owners = [np.repeat(np.arange(len(levels)), levels) for levels in (first, second)]
    by_level = [
        [np.flatnonzero(np.concatenate([np.arange(n) for n in levels]) == a) for a in range(depth)]
        for levels, depth in zip((first, second), deep, strict=True)
    ]
    wide = limbs.dtype == object or rows * min(deep) >= 1 << 30
    limbs = limbs.astype(object) if wide else limbs  # Python ints throughout the wide path
    gram = np.zeros((len(first), len(second)), dtype=object)
    for total_level in range(deep[0] + deep[1] - 1):
        accumulated = np.zeros((len(first), len(second)), dtype=object if wide else np.int64)
        for a in range(max(0, total_level - deep[1] + 1), min(total_level, deep[0] - 1) + 1):
            rows_, cols_ = by_level[0][a], by_level[1][total_level - a]
            accumulated[np.ix_(owners[0][rows_], owners[1][cols_])] += limbs[np.ix_(rows_, cols_)]
        gram += (accumulated if wide else accumulated.astype(object)) * (1 << (LIMB_BITS * total_level))
    return gram


def _object_limbs(matrix: np.ndarray) -> list[np.ndarray]:
    """Signed 16-bit limbs (float64) of an object array of Python ints."""
    magnitude = np.abs(matrix)
    sign = ((matrix > 0).astype(np.int64) - (matrix < 0).astype(np.int64)).astype(np.float64)
    bits = max((int(value).bit_length() for value in magnitude.flat), default=0)
    return [
        sign * ((magnitude >> (LIMB_BITS * level)) & LIMB_MASK).astype(np.float64)
        for level in range(max(1, -(-bits // LIMB_BITS)))
    ]


def exact_matmul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """left @ right exactly for object arrays of Python ints, through float64 BLAS on signed 16-bit limbs (inner
    dimensions beyond INNER_LIMIT are summed by chunks)."""
    if left.shape[1] > INNER_LIMIT:
        result = np.zeros((left.shape[0], right.shape[1]), dtype=object)
        for start in range(0, left.shape[1], INNER_LIMIT):
            result = result + exact_matmul(left[:, start : start + INNER_LIMIT], right[start : start + INNER_LIMIT])
        return result
    first, second = _object_limbs(left), _object_limbs(right)
    shallow = min(len(first), len(second))
    result = np.zeros((left.shape[0], right.shape[1]), dtype=object)
    for total_level in range(len(first) + len(second) - 1):
        pairs = [(a, total_level - a) for a in range(len(first)) if 0 <= total_level - a < len(second)]
        if shallow * left.shape[1] < 1 << 29:  # each product < inner 2^32: int64 sums of `shallow` of them are exact
            accumulated = sum((first[a] @ second[b]).astype(np.int64) for a, b in pairs).astype(object)
        else:
            accumulated = sum((first[a] @ second[b]).astype(np.int64).astype(object) for a, b in pairs)
        result += accumulated * (1 << (LIMB_BITS * total_level))
    return result


# --------------------------------------------------------------------------- #
# Exact rational solve: Dixon p-adic lifting with early reconstruction
# --------------------------------------------------------------------------- #


def _log2_norm(values: np.ndarray) -> float:
    square = sum(int(value) * int(value) for value in values)
    return 0.5 * log2(square) if square else 0.0


def _combine(digits: list[np.ndarray], q: int) -> np.ndarray:
    """sum_k digits[k] q^k (object), combined pairwise."""
    level, power = [digit.astype(object) for digit in digits], q
    while len(level) > 1:
        if len(level) % 2:
            level.append(np.zeros_like(level[0]))
        level = [level[i] + level[i + 1] * power for i in range(0, len(level), 2)]
        power *= power
    return level[0]


def _reconstruct(values: np.ndarray, modulus: int, bound: int) -> tuple[np.ndarray, int] | None:
    """Numerators and one positive common denominator with |n| <= bound and n = d values (mod modulus)."""
    denominator, numerators = 1, []
    for value in values:
        scaled = int(value) * denominator % modulus
        candidate = scaled - modulus if scaled > modulus // 2 else scaled
        if abs(candidate) > bound:
            found = _rational(scaled, modulus, bound)
            if found is None:
                return None
            candidate, factor = found
            denominator *= factor
            numerators = [previous * factor for previous in numerators]
        numerators.append(candidate)
    return np.array(numerators, dtype=object), denominator


def dixon(matrix: np.ndarray, rhs: np.ndarray, q: int, inverse: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """The exact rational solution of matrix x = rhs (object arrays of Python ints; matrix square and invertible
    modulo q with `inverse`): numerators shaped like rhs and one positive denominator per right-hand side, each
    verified exactly (matrix @ n = d rhs)."""
    size, width = rhs.shape
    check = prime(1) if q != prime(1) else prime(0)
    check_matrix = residues(matrix, check)
    bits = max((int(value).bit_length() for value in np.abs(matrix).flat), default=1)
    limb_bits = 62 - 31 - size.bit_length()  # |limb| digit size < 2^62: exact int64 products
    levels = max(1, ceil(bits / limb_bits))
    magnitude = np.abs(matrix)
    sign = (matrix > 0).astype(np.int64) - (matrix < 0).astype(np.int64)
    mask = (1 << limb_bits) - 1
    limbs = np.stack(
        [sign * ((magnitude >> (limb_bits * level)) & mask).astype(np.int64) for level in range(levels)]
    ).reshape(levels * size, size)
    shifts = [1 << (limb_bits * level) for level in range(levels)]
    norms = [_log2_norm(matrix[:, j]) for j in range(size)]
    determinant = sum(norms)  # Hadamard: log2 |det|; with one column replaced by rhs, log2 |Cramer numerator|
    numerator = determinant - min(norms, default=0.0) + max(_log2_norm(rhs[:, c]) for c in range(width))
    steps = ceil((determinant + numerator + 4) / log2(q)) + 1
    residual = rhs.copy()
    digits: list[np.ndarray] = []
    solved: dict[int, tuple[np.ndarray, int]] = {}
    checkpoint = 1
    for step in range(1, steps + 1):
        digit = mod_matmul(inverse, residues(residual, q), q)
        digits.append(digit)
        product = (limbs @ digit).reshape(levels, size, width).astype(object)  # each sum < 2^62
        exact = sum((product[level] * shifts[level] for level in range(levels)), np.zeros((size, width), dtype=object))
        difference = residual - exact
        residual = difference // q
        if (difference - residual * q).any():
            raise ArithmeticError("exact_design_inexact_lifting")
        if step not in (checkpoint, steps):
            continue
        checkpoint *= 2
        combined, modulus = _combine(digits, q), q**step
        bound = (1 << ceil(numerator + 1)) if step == steps else isqrt(modulus // 2)
        for column in range(width):
            if column in solved:
                continue
            found = _reconstruct(combined[:, column], modulus, bound)
            if found is None:
                continue
            numerators, denominator = found
            target = rhs[:, column]
            checked = mod_matmul(check_matrix, residues(numerators, check)[:, None], check)[:, 0]
            if ((checked - residues(target, check) * (denominator % check)) % check).any():
                continue  # a cheap modular refutation before the exact check
            if (matrix.dot(numerators) == target * denominator).all():
                solved[column] = (numerators, denominator)
        if len(solved) == width:
            break
    if len(solved) != width:
        raise ArithmeticError("exact_design_dixon_unverified")
    numerators = np.column_stack([solved[column][0] for column in range(width)])
    return numerators, [solved[column][1] for column in range(width)]


# --------------------------------------------------------------------------- #
# The shared per-date design
# --------------------------------------------------------------------------- #


@dataclass
class _Basis:
    columns: list[int]
    inverses: dict[int, np.ndarray | None] = field(default_factory=dict)  # prime -> G_JJ^-1 modulo it (None: singular)
    first: int = 0  # the prime the basis was verified with


def _bareiss_pivots(gram: np.ndarray) -> tuple[list[int], int]:
    """A maximal independent set J of columns of a symmetric positive semidefinite integer matrix and det G_JJ, by
    fraction-free symmetric elimination with diagonal pivots. After pivots P, entry (i, j) is det G_{P+i, P+j} =
    det G_PP times the Schur complement entry, so each division is exact and each pivot is the principal minor of the
    pivots so far; a zero diagonal entry is a zero Schur row (positive semidefinite), a column in span(C_P)."""
    work = np.array(gram, dtype=object)
    remaining = list(range(len(work)))
    pivots: list[int] = []
    previous = 1
    while True:
        pivot = next((k for k in remaining if work[k, k] != 0), None)
        if pivot is None:
            return pivots, previous  # every remaining column lies in the span of the pivots
        remaining.remove(pivot)
        pivots.append(pivot)
        lead = work[pivot, pivot]
        if remaining:
            rest = np.array(remaining)
            border = work[rest, pivot]
            updated = lead * work[np.ix_(rest, rest)] - np.outer(border, border)
            quotient = updated // previous
            if (quotient * previous != updated).any():
                raise ArithmeticError("exact_design_inexact_bareiss_division")
            work[np.ix_(rest, rest)] = quotient
        previous = lead


def _exact_basis(gram: np.ndarray) -> _Basis:
    """The exact basis of the column space of a positive semidefinite Gram, block by orthogonal block (ranks add and
    the bases unite), with G_JJ inverted modulo the first scheduled prime not dividing det G_JJ."""
    pivots: list[int] = []
    determinant = 1
    for block in _components(np.asarray(gram != 0, dtype=bool)):
        chosen, minor = _bareiss_pivots(gram[np.ix_(block, block)])
        pivots.extend(block[k] for k in chosen)
        determinant *= minor  # G_JJ is block diagonal across orthogonal blocks
    pivots.sort()
    for index in count():
        q = prime(index)
        if determinant % q:  # nonzero modulo q: G_JJ is invertible modulo q
            inverse = mod_inverse(residues(gram[np.ix_(pivots, pivots)], q), q)
            if inverse is None:
                raise ArithmeticError("exact_design_singular_basis")
            return _Basis(pivots, {q: inverse}, q)
    raise AssertionError("unreachable")


class DateDesign:
    """The distinct nonzero design columns (multiplicities, power-of-two exponents) and the nonzero vectors as integer
    columns with their exact Gram: `gram[:width, :width]` is the design Gram, `slot[j]` indexes vector j."""

    def __init__(self, design: np.ndarray, vectors: np.ndarray) -> None:
        design = np.asarray(design, dtype=np.float64)
        vectors = np.asarray(vectors, dtype=np.float64).reshape(len(design), -1)
        distinct = _distinct_columns(design, design.shape[1])
        assert distinct is not None  # no limit: every column fits
        self.indices, self.weights = distinct
        self.width = len(self.indices)
        parts = [_integer_parts(design[:, index]) for index in self.indices]
        self.exponents = [lowest for _, _, lowest, _ in parts]
        columns = [(mantissa, shift, bits) for mantissa, shift, _, bits in parts]
        self.zero = [not vectors[:, j].any() for j in range(vectors.shape[1])]
        self.slot: dict[int, int] = {}
        for j in range(vectors.shape[1]):
            if not self.zero[j]:
                mantissa, shift, _, bits = _integer_parts(vectors[:, j])
                self.slot[j] = len(columns)
                columns.append((mantissa, shift, bits))
        self.gram = exact_gram(columns, len(design)) if columns else np.zeros((0, 0), dtype=object)
        self._basis: _Basis | None = None

    def basis(self) -> list[int]:
        """A verified basis J of col(design) among the distinct columns: len(J) is the exact rank."""
        return self._verified().columns

    def _verified(self) -> _Basis:
        if self._basis is not None:
            return self._basis
        width = self.width
        gram = self.gram[:width, :width]
        proven = 0
        for index in range(RANK_PRIMES):
            q = prime(index)
            reduced = residues(gram, q)
            pivots = mod_pivots(reduced, q)
            if len(pivots) < proven:
                continue  # this prime undercounts the proven rank
            inverse = mod_inverse(reduced[np.ix_(pivots, pivots)], q)
            if inverse is None:
                raise ArithmeticError("exact_design_singular_pivots")
            chosen = set(pivots)
            dependent = [k for k in range(width) if k not in chosen]
            if dependent:
                basis_gram = gram[np.ix_(pivots, pivots)]
                numerators, denominators = dixon(basis_gram, gram[np.ix_(pivots, dependent)], q, inverse)
                distances = [
                    denominator * gram[k, k] - gram[k, pivots].dot(numerators[:, slot])
                    for slot, (k, denominator) in enumerate(zip(dependent, denominators, strict=True))
                ]
                if any(distances):
                    proven = len(pivots) + 1  # an exactly independent column the prime missed
                    continue
            self._basis = _Basis(pivots, {q: inverse}, q)
            return self._basis
        self._basis = _exact_basis(gram)  # every modular attempt undercounted: decide exactly
        return self._basis

    def member(self, vector: int) -> bool:
        """Whether vector `vector` lies in col(design), exactly."""
        if self.zero[vector]:
            return True
        basis = self._verified()
        columns, slot = basis.columns, self.slot[vector]
        if not columns:
            return False
        load, square = self.gram[columns, slot], self.gram[slot, slot]
        for q in self._schur_primes(basis):
            inverse = basis.inverses[q]
            assert inverse is not None
            reduced = residues(load, q)
            solved = mod_matmul(inverse, reduced[:, None], q)
            if (int(square) - int(mod_matmul(reduced[None, :], solved, q)[0, 0])) % q:
                return False  # det G_{J+g} is nonzero modulo q: g is independent of the basis
        q, inverse = basis.first, basis.inverses[basis.first]
        assert inverse is not None  # the basis prime inverts G_JJ by construction
        numerators, denominators = dixon(self.gram[np.ix_(columns, columns)], load[:, None], q, inverse)
        return denominators[0] * square == load.dot(numerators[:, 0])

    def _schur_primes(self, basis: _Basis) -> list[int]:
        """Up to SCHUR_PRIMES primes at which G_JJ is invertible, the basis prime first."""
        chosen, index = [basis.first], 0
        gram = self.gram[np.ix_(basis.columns, basis.columns)]
        while len(chosen) < SCHUR_PRIMES and index < 4 * SCHUR_PRIMES:
            q = prime(index)
            index += 1
            if q in chosen:
                continue
            if q not in basis.inverses:
                basis.inverses[q] = mod_inverse(residues(gram, q), q)
            if basis.inverses[q] is not None:
                chosen.append(q)
        return chosen
