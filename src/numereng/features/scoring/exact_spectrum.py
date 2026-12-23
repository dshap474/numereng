"""Exact D2 residual classes: where each pending vector's rank-r residual sits, from one exact design per date.

Official scoring projects g onto S_r, the top-r eigenspace of A = X X^T (r: the official rcond-truncated rank). With
rho the exact rank of X and exact membership (exact_design), each vector's class follows from exact facts only:

- g outside col(X): its kernel component (eigenvalue 0) is orthogonal to S_r when rho >= r, so the residual is
  nonzero; when rho < r the cut splits the kernel eigenspace itself (which r - rho of its directions LAPACK keeps
  decides the residual): a proven tie.
- g in col(X) and r >= rho: S_r contains col(X), so the residual is exactly zero.
- g in col(X) and r < rho: spectral. The eigenvalues carrying a component of g ("atoms") are the roots of the minimal
  polynomial of h = C^T g under M = C^T C S (C: the distinct integer columns; S: their multiplicities and power-of-two
  scales; M is similar to a symmetric PSD matrix whose nonzero eigenvalues are A's up to one positive scale). More
  than r atoms (a Krylov dimension modulo a prime, a lower bound) force a dropped component: nonzero. Otherwise, per
  orthogonal block of the exact Gram that g loads, exact_span._lowest_atom_side locates the block's lowest atom mu
  against the cut: dropped (N(mu) >= r) means nonzero; every loaded block kept (N + E <= r) means zero; anything else
  is a proven tie (N < r < N + E: the cut splits mu's own eigenspace).

Counts N (eigenvalues above a dyadic point, with multiplicity) and multiplicities E sum over every block:
- blocks of at most SMALL_BLOCK columns: the exact characteristic polynomial (Faddeev-LeVerrier) and Descartes' rule
  of signs (exact for real-rooted polynomials);
- larger blocks: an exact congruence. For an integer matrix Y (rounded eigenvectors of a float approximation),
  H(t) = Y^T (G' - t W^-1) Y is computed exactly (G' = Z G Z: the block Gram with its power-of-two scales, W: the
  multiplicities). When H(t) is strictly diagonally dominant it is nonsingular, so Y is; its eigenvalue signs are its
  diagonal signs (Gershgorin along the path that removes the off-diagonal part); and by Sylvester's law of inertia
  its positive diagonal entries count the block eigenvalues above t. Without dominance the exact characteristic
  polynomial decides: multimodular (Hessenberg form modulo primes, no bad primes) and Chinese remaindering (a
  balanced remainder tree) up to the rigorous bound 2^n T^n on its coefficients (eigenvalues in [0, T], T the
  trace): about n (1 + bits(T)) / 30 primes, however many that is. Counts are monotone and cached.
- minimal polynomials: exact Krylov elimination for small blocks; otherwise multimodular, accepted only when verified.
  It is monic with integer coefficients (Gauss's lemma); minimal, because some prime reaches its degree and a modular
  degree never exceeds the rational one; annihilating, because p(M) h vanishes modulo primes whose product exceeds a
  bound on the entries of the integer vector p(M) h (a stopping rule, not a cap: about that bound / 30 primes). Bad
  primes (a modular degree below the rational one) are finitely many but not bounded in advance, so after
  MINIMAL_BAD_PRIMES of them (skipped, discarded or refuted images) the exact Krylov elimination decides instead.

The operator, blocks, counts and characteristic polynomials are shared by every vector of the date. Nothing is
decided by a tolerance and no step is capped: each terminates mathematically, and time is not bounded here. Only the
process running out of memory makes a vector "resource" (ExactResourceLimit or MemoryError): unknown, never zero.

USAGE:
    outcomes = classify_residuals(design, vectors, rank)  # per vector: "nonzero", "zero", "tie" or "resource"
"""

from __future__ import annotations

from itertools import count
from math import lcm

import numpy as np

from numereng.features.scoring.exact_design import (
    DateDesign,
    ExactResourceLimit,
    exact_matmul,
    mod_matmul,
    prime,
    residues,
)
from numereng.features.scoring.exact_span import (
    _characteristic,
    _components,
    _lowest_atom_side,
    _minimal,
    _multiplicity,
    _roots_above,
)

# --------------------------------------------------------------------------- #
# Outcomes and limits
# --------------------------------------------------------------------------- #

NONZERO, ZERO, TIE, RESOURCE = "nonzero", "zero", "tie", "resource"
SMALL_BLOCK = 24  # columns: exact Faddeev characteristic and Bareiss minimal polynomials
CONGRUENCE_BITS = 40  # bits of each rounded near-eigenvector column
MINIMAL_BAD_PRIMES = 8  # bad-prime events tolerated before the exact minimal polynomial (not a cap)


def classify_residuals(design: np.ndarray, vectors: np.ndarray, rank: int) -> list[str]:
    """Per column of `vectors`: the exact class of its residual after projection onto the official top-`rank`
    subspace of design @ design.T ("nonzero", "zero", "tie") or "resource" when exact work exceeds a limit."""
    design = np.asarray(design, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64).reshape(len(design), -1)
    try:
        exact = DateDesign(design, vectors)
        exact_rank = len(exact.basis())
    except (ExactResourceLimit, MemoryError):
        return [RESOURCE] * vectors.shape[1]
    spectrum: _Spectrum | None = None
    outcomes: list[str] = []
    for j in range(vectors.shape[1]):
        try:
            if not exact.member(j):
                outcomes.append(NONZERO if exact_rank >= rank else TIE)
            elif rank >= exact_rank or exact.zero[j]:
                outcomes.append(ZERO)
            else:
                spectrum = spectrum or _Spectrum(exact)
                outcomes.append(spectrum.side(exact.slot[j], rank))
        except (ExactResourceLimit, MemoryError):
            outcomes.append(RESOURCE)
    return outcomes


# --------------------------------------------------------------------------- #
# Modular polynomials
# --------------------------------------------------------------------------- #


def _mod_matvec(matrix: np.ndarray, vector: np.ndarray, q: int) -> np.ndarray:
    return mod_matmul(matrix, vector[:, None], q)[:, 0]


def _characteristic_mod(matrix: np.ndarray, q: int) -> list[int]:
    """det(x I - matrix) modulo q (constant first): similarity to upper Hessenberg form, then its recurrence."""
    h, size = matrix % q, len(matrix)
    for k in range(size - 2):
        nonzero = np.flatnonzero(h[k + 1 :, k])
        if not nonzero.size:
            continue
        pivot = k + 1 + int(nonzero[0])
        if pivot != k + 1:
            h[[k + 1, pivot]] = h[[pivot, k + 1]]
            h[:, [k + 1, pivot]] = h[:, [pivot, k + 1]]
        multipliers = h[k + 2 :, k] * pow(int(h[k + 1, k]), q - 2, q) % q
        if not multipliers.any():
            continue
        h[k + 2 :] = (h[k + 2 :] - multipliers[:, None] * h[k + 1][None, :] % q) % q  # rows i -= m_i row k+1
        h[:, k + 1] = (h[:, k + 1] + _mod_matvec(h[:, k + 2 :], multipliers, q)) % q  # column k+1 += sum m_i col i
    polys = np.zeros((size + 1, size + 1), dtype=np.int64)
    polys[0, 0] = 1
    for k in range(size):  # p_{k+1} = (x - h_kk) p_k - sum_{i<k} h_ik (prod_{j=i+1..k} h_{j,j-1}) p_i
        current = np.zeros(size + 1, dtype=np.int64)
        current[1 : k + 2] = polys[k, : k + 1]
        current[: k + 1] = (current[: k + 1] - int(h[k, k]) * polys[k, : k + 1]) % q
        chain = 1
        for i in range(k - 1, -1, -1):
            chain = chain * int(h[i + 1, i]) % q
            if not chain:
                break
            factor = int(h[i, k]) * chain % q
            if factor:
                current[: i + 1] = (current[: i + 1] - factor * polys[i, : i + 1]) % q
        polys[k + 1] = current
    return [int(value) for value in polys[size]]


def _minimal_mod(matrix: np.ndarray, vector: np.ndarray, q: int) -> list[int]:
    """The monic minimal polynomial (constant first) of `vector` under `matrix` modulo q: the first Krylov vector
    dependent on its predecessors, with the dependency tracked through a reduced row echelon basis."""
    size = len(vector)
    basis = np.zeros((0, size), dtype=np.int64)
    combos = np.zeros((0, size + 1), dtype=np.int64)  # each basis row as a combination of Krylov vectors
    pivots: list[int] = []
    current = vector % q
    for degree in range(size + 1):
        combo = np.zeros(size + 1, dtype=np.int64)
        combo[degree] = 1
        reduced = current.copy()
        if pivots:
            factors = current[pivots][None, :]
            reduced = (current - mod_matmul(factors, basis, q)[0]) % q
            combo = (combo - mod_matmul(factors, combos, q)[0]) % q
        nonzero = np.flatnonzero(reduced)
        if not nonzero.size:
            return [int(value) for value in combo[: degree + 1]]
        pivot = int(nonzero[0])
        inverse = pow(int(reduced[pivot]), q - 2, q)
        reduced, combo = reduced * inverse % q, combo * inverse % q
        column = basis[:, pivot].copy()[:, None]
        basis = np.vstack([(basis - column * reduced[None, :] % q) % q, reduced])
        combos = np.vstack([(combos - column * combo[None, :] % q) % q, combo])
        pivots.append(pivot)
        current = _mod_matvec(matrix, current, q)
    raise ArithmeticError("exact_spectrum_krylov_overflow")


def _crt(images: list[list[int]], moduli: list[int]) -> list[int]:
    """Symmetric integer representatives of coefficient images modulo the product of distinct primes, combined by a
    balanced remainder tree (pairs of residue vectors and coprime moduli merged level by level)."""
    level = [([int(value) for value in image], q) for image, q in zip(images, moduli, strict=True)]
    while len(level) > 1:
        merged = []
        for (first, m), (second, n) in zip(level[0::2], level[1::2], strict=False):
            inverse = pow(m, -1, n)  # x = a (mod m), x = b (mod n): x = a + m ((b - a) m^-1 mod n), in [0, m n)
            merged.append(([a + m * ((b - a) * inverse % n) for a, b in zip(first, second, strict=True)], m * n))
        if len(level) % 2:
            merged.append(level[-1])
        level = merged
    values, modulus = level[0]
    half = modulus // 2
    return [value - modulus if value > half else value for value in values]


def _multimodular_characteristic(operator: np.ndarray, bits: int) -> list[int]:
    """The exact characteristic polynomial of an integer matrix whose coefficients are below 2^bits (every prime is
    good: Hessenberg reduction is a similarity over any field)."""
    images, moduli, product = [], [], 1
    while product.bit_length() <= bits + 1:
        q = prime(len(moduli))
        images.append(_characteristic_mod(residues(operator, q), q))
        moduli.append(q)
        product *= q
    return _crt(images, moduli)


def _annihilates(operator: np.ndarray, vector: np.ndarray, polynomial: list[int]) -> bool:
    """p(operator) vector = 0 over the integers: every entry is below 2^bits in magnitude, and the vector vanishes
    modulo primes whose product exceeds 2^bits."""
    norm = max(sum(abs(int(value)) for value in row) for row in operator).bit_length()  # ||M||_inf
    bits = max(abs(c).bit_length() + k * norm for k, c in enumerate(polynomial))
    bits += max(abs(int(value)) for value in vector).bit_length() + len(polynomial).bit_length() + 1
    product, index = 1, 0
    while product.bit_length() <= bits:
        q = prime(index)
        matrix, start = residues(operator, q), residues(vector, q)
        accumulated = np.zeros(len(vector), dtype=np.int64)
        for coefficient in reversed(polynomial):  # Horner
            accumulated = (_mod_matvec(matrix, accumulated, q) + coefficient % q * start) % q
        if accumulated.any():
            return False
        product, index = product * q, index + 1
    return True


def _multimodular_minimal(operator: np.ndarray, vector: np.ndarray, trace: int) -> list[int]:
    """The verified minimal polynomial (monic integer, constant first) of `vector` under an integer matrix whose
    eigenvalues are real and in [0, trace]: its coefficients are below 2^(d (1 + bits(trace))). After more than
    MINIMAL_BAD_PRIMES bad-prime events, exact Krylov elimination (exact_span._minimal) decides instead."""
    degree, refuted, images, moduli, product, bad = -1, -1, [], [], 1, 0
    for index in count():
        if bad > MINIMAL_BAD_PRIMES:
            return _minimal(operator.tolist(), [int(value) for value in vector])
        q = prime(index)
        image = _minimal_mod(residues(operator, q), residues(vector, q), q)
        if len(image) - 1 < degree or len(image) - 1 == refuted:
            bad += 1  # a bad prime: its degree is below one already observed (or already refuted)
            continue
        if len(image) - 1 > degree:
            bad += bool(images)  # every image collected so far came from bad primes
            degree, images, moduli, product = len(image) - 1, [], [], 1
        images.append(image)
        moduli.append(q)
        product *= q
        if product.bit_length() > degree * (1 + trace.bit_length()) + 1:
            candidate = _crt(images, moduli)
            if _annihilates(operator, vector, candidate):
                return candidate  # monic by construction, minimal by its degree, annihilating by verification
            refuted, bad = degree, bad + 1  # every prime so far undercounted the degree
            images, moduli, product = [], [], 1
    raise AssertionError("unreachable")


# --------------------------------------------------------------------------- #
# Blocks: exact counts, characteristic and minimal polynomials
# --------------------------------------------------------------------------- #


def _at_most(first: tuple[int, int], second: tuple[int, int]) -> bool:
    """first <= second for dyadic points numerator / 2^exponent."""
    return first[0] << second[1] <= second[0] << first[1]


class _Congruence:
    """Exact H1 = Y^T G' Y and H2 = Y^T Omega Y for one block (Omega = lcm(W) W^-1), so that
    Y^T (lcm(W) 2^e (G' - t W^-1)) Y = (lcm(W) << e) H1 - n H2 at t = n / 2^e."""

    def __init__(self, block: _Block) -> None:
        size, relative = block.size, block.relative
        scaled = np.array(
            [[int(block.gram[a, b]) << (relative[a] + relative[b]) for b in range(size)] for a in range(size)],
            dtype=object,
        )
        self.lcm = lcm(*block.weights)
        omega = np.array([self.lcm // weight for weight in block.weights], dtype=object)
        shift = max(0, max(abs(int(value)).bit_length() for value in scaled.flat) - 960)
        roots = np.sqrt(np.array(block.weights, dtype=np.float64))
        approx = np.array([[float(int(value) >> shift) for value in row] for row in scaled])
        self.first: np.ndarray | None = None
        try:
            _, vectors = np.linalg.eigh(approx * roots[:, None] * roots[None, :])
        except np.linalg.LinAlgError:
            return
        if not np.isfinite(vectors).all():
            return
        vectors = vectors / roots[:, None]
        peak = np.frexp(np.abs(vectors).max(axis=0))[1]
        y = np.rint(np.ldexp(vectors, CONGRUENCE_BITS - peak[None, :])).astype(np.int64).astype(object)
        self.first = exact_matmul(y.T, exact_matmul(scaled, y))
        self.second = exact_matmul(y.T, omega[:, None] * y)

    def count(self, numerator: int, exponent: int) -> int | None:
        """Block eigenvalues above numerator / 2^exponent, or None when H(t) is not strictly diagonally dominant."""
        if self.first is None:
            return None
        form = self.first * (self.lcm << exponent) - self.second * numerator
        diagonal = form.diagonal()
        magnitude = np.abs(diagonal)
        if not (magnitude > np.abs(form).sum(axis=1) - magnitude).all():
            return None
        return int((diagonal > 0).sum())


class _Block:
    """One orthogonal block of distinct columns: its operator Gram x scales and cached exact spectral facts."""

    def __init__(self, gram: np.ndarray, indices: list[int], spectrum: _Spectrum) -> None:
        self.indices, self.size = indices, len(indices)
        self.gram = gram[np.ix_(indices, indices)]
        self.relative = [spectrum.relative[j] for j in indices]
        self.weights = [spectrum.weights[j] for j in indices]
        scales = [spectrum.scales[j] for j in indices]
        self.operator = np.array(
            [[int(self.gram[a, b]) * scales[b] for b in range(self.size)] for a in range(self.size)], dtype=object
        )
        self.trace = sum(int(self.operator[a, a]) for a in range(self.size))
        self._characteristic: list[int] | None = None
        self._congruence: _Congruence | None = None
        self._full: tuple[int, int] | None = None  # largest point known with every eigenvalue above it
        self._empty: tuple[int, int] | None = None  # smallest point known with no eigenvalue above it

    def characteristic(self) -> list[int]:
        if self._characteristic is None:
            if self.size <= SMALL_BLOCK:
                self._characteristic = _characteristic(self.operator.tolist())
            else:
                bound = self.size * (1 + self.trace.bit_length())  # |coefficients| <= 2^n T^n
                self._characteristic = _multimodular_characteristic(self.operator, bound)
        return self._characteristic

    def minimal(self, load: list[int]) -> list[int]:
        if self.size <= SMALL_BLOCK:
            return _minimal(self.operator.tolist(), load)
        return _multimodular_minimal(self.operator, np.array(load, dtype=object), self.trace)

    def count(self, numerator: int, exponent: int) -> int:
        """Eigenvalues of the block operator above numerator / 2^exponent, with multiplicity."""
        point = (numerator, exponent)
        if numerator >= self.trace << exponent:
            return 0  # every eigenvalue is at most the trace
        if self._full is not None and _at_most(point, self._full):
            return self.size
        if self._empty is not None and _at_most(self._empty, point):
            return 0
        value = None
        if self.size > SMALL_BLOCK:
            if self._congruence is None:
                self._congruence = _Congruence(self)
            value = self._congruence.count(numerator, exponent)
        if value is None:
            value = _roots_above(self.characteristic(), numerator, exponent)
        if value == self.size and (self._full is None or _at_most(self._full, point)):
            self._full = point
        if value == 0 and (self._empty is None or _at_most(point, self._empty)):
            self._empty = point
        return value

    def multiplicity(self, atoms: list[int], bracket: tuple[int, int], exponent: int) -> int:
        low, high = bracket
        if self.count(low, exponent) == self.count(high, exponent):
            return 0  # no eigenvalue of this block in (low, high]
        return _multiplicity(self.characteristic(), atoms, bracket, exponent)


# --------------------------------------------------------------------------- #
# The date's spectrum and the spectral decision
# --------------------------------------------------------------------------- #


class _Spectrum:
    """The operator M = G S of one date split into orthogonal blocks; an exact_span.SpectrumCounter."""

    def __init__(self, exact: DateDesign) -> None:
        width = exact.width
        self.exact, self.weights = exact, exact.weights
        self.gram = exact.gram[:width, :width]
        lowest = min(exact.exponents)
        self.relative = [exponent - lowest for exponent in exact.exponents]
        self.scales = [weight << (2 * shift) for weight, shift in zip(self.weights, self.relative, strict=True)]
        self.blocks = [_Block(self.gram, block, self) for block in _components(np.asarray(self.gram != 0, dtype=bool))]
        self.upper = sum(block.trace for block in self.blocks) + 1  # above every eigenvalue
        self._operator_mod: np.ndarray | None = None

    def above(self, numerator: int, exponent: int) -> int:
        return sum(block.count(numerator, exponent) for block in self.blocks)

    def multiplicity(self, atoms: list[int], bracket: tuple[int, int], exponent: int) -> int:
        return sum(block.multiplicity(atoms, bracket, exponent) for block in self.blocks)

    def side(self, slot: int, rank: int) -> str:
        """The class of a member vector's residual at a cut below the exact rank."""
        load = self.exact.gram[: self.exact.width, slot]
        if self._krylov_exceeds(load, rank):
            return NONZERO
        loaded = [block for block in self.blocks if any(int(load[j]) for j in block.indices)]
        sides = []
        for block in sorted(loaded, key=lambda block: block.size):
            atoms = block.minimal([int(load[j]) for j in block.indices])
            side = _lowest_atom_side(atoms, self, rank, self.upper)
            if side is False:
                return NONZERO  # a dropped component survives in the residual whatever the cut does elsewhere
            sides.append(side)
        return ZERO if all(sides) else TIE

    def _krylov_exceeds(self, load: np.ndarray, rank: int) -> bool:
        """dim span{h, M h, M^2 h, ...} modulo a prime exceeds `rank`: more than `rank` atoms carry g."""
        width = self.exact.width
        if width <= rank:
            return False
        q = prime(0)
        if self._operator_mod is None:
            scales = np.array([scale % q for scale in self.scales], dtype=np.int64)
            self._operator_mod = residues(self.gram, q) * scales[None, :] % q
        basis = np.zeros((0, width), dtype=np.int64)  # reduced row echelon form modulo q
        pivots: list[int] = []
        current = residues(load, q)
        for _ in range(rank + 1):
            reduced = (current - mod_matmul(current[pivots][None, :], basis, q)[0]) % q if pivots else current.copy()
            nonzero = np.flatnonzero(reduced)
            if not nonzero.size:
                return False  # the Krylov space closed at this dimension
            pivot = int(nonzero[0])
            reduced = reduced * pow(int(reduced[pivot]), q - 2, q) % q
            basis = np.vstack([(basis - basis[:, pivot : pivot + 1] * reduced[None, :] % q) % q, reduced])
            pivots.append(pivot)
            current = _mod_matvec(self._operator_mod, current, q)
        return True
