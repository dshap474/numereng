"""Independent float64 oracle for Unity scoring (no numerai_tools, no pandas ranking).

Specification implemented here, per scored date and per requested target T:
  1. Rows are the complete dated universe of the prediction date, ordered by ticker.
  2. Eligible rows are those with a finite T label (selected *after* universe checks).
  3. g(x) = ndtri((average_rank(x) - 0.5) / n) over eligible rows only.
  4. resid(v) = v - P v, with P the orthogonal projection onto span([N, 1]) after
     discarding singular directions below 1e-6 * s_max (the documented lstsq rcond).
     When that truncated rank equals the eligible row count the design is saturated:
     P = I, every exact residual is the zero vector, and ncorr/contributions are
     mathematically undefined (D2). Small populations are otherwise valid (n=4, rank 1).
  5. ncorr = pearson(resid(g(p)), y); undefined when resid(g(p)) is exactly zero.
  6. contribution(ref) = mean(t * (rp - rm * <rp,rm>/<rm,rm>)) with rp = resid(g(p)),
     rm = resid(g(ref)), t = centered (4*y if all y in [0,1] else y); undefined when rm
     is exactly zero, and exactly 0 when rp is exactly zero but rm is not.
Residual classification (no near-zero cutoff, no population-size rule): a residual is
`nonzero` when its computed norm exceeds a first-order rounding bound for the projection
(64 u n (1 + s_max/gap) |g|, gap = retained-to-discarded singular gap); `zero` when it is
provably zero in exact arithmetic (the exact rational rank of [N, 1] equals the truncated
rank and every tie-level indicator vector of the ranked input lies in its exact column
span, so g, a combination of those vectors, does too); otherwise the oracle raises
OracleUncertified instead of returning a tolerance-limited value.
Summaries: mean, population std (ddof=0), sharpe=mean/std (None if std == 0),
max_drawdown = max(running_max(cumsum) - cumsum) over date-sorted values, n_dates;
last-200 statistics are None unless at least 200 dates exist.

USAGE:
    expected = expected_unity(data, targets=("target_jupiter_60",))
    expected.values["ncorr"]["2024-01-12"]
    expected.undefined  # {"ncorr": {"2024-01-19": "saturated" | "exact_span"}, ...}
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy import special, stats

from ._synth import JUPITER60, UnityData

# --------------------------------------------------------------------------- #
# Scalar and linear-algebra primitives
# --------------------------------------------------------------------------- #

RCOND = 1e-6


def rank_gauss(values: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(np.asarray(values, dtype=np.float64), method="average")
    return special.ndtri((ranks - 0.5) / ranks.size)


def residualize(vectors: np.ndarray, neutralizers: np.ndarray, *, method: str = "svd") -> np.ndarray:
    """Remove the projection onto [neutralizers, 1]; `qr` is valid only at full rank."""
    design = np.column_stack([np.asarray(neutralizers, dtype=np.float64), np.ones(len(neutralizers))])
    if method == "qr":
        basis, _ = np.linalg.qr(design)
    else:
        left, singular, _ = np.linalg.svd(design, full_matrices=False)
        basis = left[:, singular >= RCOND * singular[0]]
    vectors = np.asarray(vectors, dtype=np.float64)
    return vectors - basis @ (basis.T @ vectors)


def design_rank(neutralizers: np.ndarray) -> int:
    design = np.column_stack([np.asarray(neutralizers, dtype=np.float64), np.ones(len(neutralizers))])
    singular = np.linalg.svd(design, compute_uv=False)
    return int((singular >= RCOND * singular[0]).sum())


def relative_singular_values(neutralizers: np.ndarray) -> np.ndarray:
    """Singular values of [N, 1] divided by the largest (the quantity rcond thresholds)."""
    design = np.column_stack([np.asarray(neutralizers, dtype=np.float64), np.ones(len(neutralizers))])
    singular = np.linalg.svd(design, compute_uv=False)
    return singular / singular[0]


def saturated(neutralizers: np.ndarray) -> bool:
    """True when the truncated projection is the identity, so every residual is exactly zero."""
    return design_rank(neutralizers) >= len(neutralizers)


# --------------------------------------------------------------------------- #
# Exact-zero residual classification
# --------------------------------------------------------------------------- #

UNIT_ROUNDOFF = float(np.finfo(np.float64).eps) / 2
BOUND_SAFETY = 64.0
EXACT_CELL_LIMIT = 40_000  # rows x distinct nonzero columns for exact rational rank checks


class OracleUncertified(AssertionError):
    """The oracle can neither certify a residual nonzero nor prove it exactly zero."""


def _exact_rank(columns: list[list[Fraction]]) -> int:
    """Rank over the rationals by fraction Gaussian elimination (columns given as lists)."""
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


def _distinct_columns(design: np.ndarray) -> list[list[Fraction]]:
    seen, columns = set(), []
    for column in design.T:
        key = column.tobytes()
        if key in seen or not np.any(column):
            continue
        seen.add(key)
        columns.append([Fraction(float(value)) for value in column])
    return columns


def tie_levels(values: np.ndarray) -> list[np.ndarray]:
    """Indicator vectors of exactly tied values; rank_gauss(values) is a combination of them."""
    values = np.asarray(values, dtype=np.float64)
    return [(values == level).astype(np.float64) for level in np.unique(values)]


def exact_span_zero(values: np.ndarray, neutralizers: np.ndarray) -> bool | None:
    """True when resid(rank_gauss(values)) is exactly zero, False when exact arithmetic shows
    some tie-level vector outside the span, None when the check is not applicable/affordable."""
    design = np.column_stack([np.asarray(neutralizers, dtype=np.float64), np.ones(len(neutralizers))])
    columns = _distinct_columns(design)
    if len(design) * (len(columns) + 1) > EXACT_CELL_LIMIT:
        return None
    base = _exact_rank(columns)
    if base != design_rank(neutralizers):  # rcond truncation is not the exact column span
        return None
    for level in tie_levels(values):
        if _exact_rank([*columns, [Fraction(float(v)) for v in level]]) != base:
            return False
    return True


def residual_bound(neutralizers: np.ndarray, vector_norm: float) -> float:
    """First-order rounding bound for |resid(v)| computed through the truncated SVD basis."""
    design = np.column_stack([np.asarray(neutralizers, dtype=np.float64), np.ones(len(neutralizers))])
    singular = np.linalg.svd(design, compute_uv=False)
    kept = int((singular >= RCOND * singular[0]).sum())
    discarded = float(singular[kept]) if kept < len(singular) else 0.0
    gap = (float(singular[kept - 1]) - discarded) / float(singular[0])
    return BOUND_SAFETY * UNIT_ROUNDOFF * len(design) * (1.0 + 1.0 / gap) * vector_norm


def classified_residual(values: np.ndarray, neutralizers: np.ndarray, *, where: str) -> np.ndarray | None:
    """resid(rank_gauss(values)), or None when it is provably zero in exact arithmetic."""
    gaussian = rank_gauss(values)
    if not np.any(gaussian):  # one tie level: g = Phi^-1(1/2) 1 is exactly the zero vector
        return None
    residual = residualize(gaussian, neutralizers)
    norm = float(np.linalg.norm(residual))
    bound = residual_bound(neutralizers, float(np.linalg.norm(gaussian)))
    if norm > bound:
        return residual
    exact = exact_span_zero(values, neutralizers)
    if exact:
        return None
    raise OracleUncertified(f"{where}: |resid|={norm:.3e} <= rounding bound {bound:.3e}; exact check={exact}")


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64) - np.mean(left)
    b = np.asarray(right, dtype=np.float64) - np.mean(right)
    return float(a @ b / math.sqrt(float(a @ a) * float(b @ b)))


def neutral_corr(pred: np.ndarray, neutralizers: np.ndarray, target: np.ndarray, *, method: str = "svd") -> float:
    return pearson(residualize(rank_gauss(pred), neutralizers, method=method), target)


def contribution(rp: np.ndarray | None, rm: np.ndarray, target: np.ndarray) -> float:
    """mean(t * (rp - rm <rp,rm>/<rm,rm>)); an exactly zero rp (None) contributes exactly 0."""
    if rp is None:
        return 0.0
    orth = rp - rm * (float(rp @ rm) / float(rm @ rm))
    t = np.asarray(target, dtype=np.float64)
    if bool(np.all(t >= 0)) and bool(np.all(t <= 1)):
        t = t * 4.0
    t = t - t.mean()
    return float(t @ orth / t.size)


def neutral_contrib(
    pred: np.ndarray, ref: np.ndarray, neutralizers: np.ndarray, target: np.ndarray, *, method: str = "svd"
) -> float:
    rp = residualize(rank_gauss(pred), neutralizers, method=method)
    rm = residualize(rank_gauss(ref), neutralizers, method=method)
    return contribution(rp, rm, target)


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #


def summarize(values: Sequence[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"mean": None, "std": None, "sharpe": None, "max_drawdown": None, "n_dates": 0}
    mean = float(array.mean())
    std = float(np.sqrt(np.mean((array - mean) ** 2)))
    cumulative = np.cumsum(array)
    drawdown = float(np.max(np.maximum.accumulate(cumulative) - cumulative))
    return {
        "mean": mean,
        "std": std,
        "sharpe": mean / std if std != 0 else None,
        "max_drawdown": drawdown,
        "n_dates": int(array.size),
    }


def summarize_windows(series: dict[str, float]) -> dict[str, dict[str, object]]:
    dates = sorted(series)
    full = summarize([series[date] for date in dates])
    tail = [series[date] for date in dates[-200:]]
    last = summarize(tail)
    if len(tail) < 200:
        last = {key: (len(tail) if key == "n_dates" else None) for key in last}
    return {"": full, "_last_200_dates": last}


# --------------------------------------------------------------------------- #
# Whole-workload expectation
# --------------------------------------------------------------------------- #


def metric_suffix(target: str) -> str:
    return "" if target == JUPITER60 else "_" + target.removeprefix("target_").replace("_", "")


def resolved_targets(requested: Iterable[str]) -> tuple[str, ...]:
    mapped = (JUPITER60 if target == "target" else target for target in requested)
    return tuple(dict.fromkeys([JUPITER60, *mapped]))


@dataclass
class Expected:
    values: dict[str, dict[str, float]] = field(default_factory=dict)
    coverage: list[dict[str, object]] = field(default_factory=list)
    undefined: dict[str, dict[str, str]] = field(default_factory=dict)  # metric -> date -> reason
    population_sha256: str = ""
    prediction_rows: int = 0
    scored_rows: int = 0
    excluded_rows: int = 0

    def summaries(self) -> dict[str, dict[str, object]]:
        out = {}
        for key, series in self.values.items():
            for suffix, stats_ in summarize_windows(series).items():
                out[key + suffix] = stats_
        return out


def expected_unity(
    data: UnityData,
    *,
    targets: Sequence[str] = (JUPITER60,),
    benchmark: bool = True,
    meta: bool = False,
    excluded_dates: Iterable[str] = (),
    restrict_dates: Iterable[str] | None = None,
    method: str = "svd",
) -> Expected:
    """Compute the full expected Unity result from in-memory truth."""
    resolved = resolved_targets(targets)
    excluded = set(excluded_dates)
    restrict = set(restrict_dates) if restrict_dates is not None else None
    expected = Expected()
    population = hashlib.sha256()
    for block in data.blocks:
        if block.prediction is None:
            continue
        n = len(block.tickers)
        expected.prediction_rows += n
        if block.date in excluded or (restrict is not None and block.date not in restrict):
            continue
        counts: dict[str, int] = {}
        bench = block.benchmark if benchmark else None
        meta_values = block.meta if meta else None
        for target in resolved:
            label = block.labels[target].astype(np.float64)
            eligible = np.isfinite(label)
            counts[target] = int(eligible.sum())
            if target == JUPITER60:
                expected.scored_rows += counts[target]
                expected.excluded_rows += n - counts[target]
                for ticker in block.tickers[eligible]:
                    population.update(f"{block.date}\0{ticker}\n".encode())
            if counts[target] == 0:
                continue
            p = block.prediction[eligible]
            neutral = block.neutralizers[eligible]
            y = label[eligible]
            suffix = metric_suffix(target)
            references = {"neutral_benchmark_contribution": bench, "nmmc": meta_values}
            keys = ["ncorr" + suffix] + [name + suffix for name, ref in references.items() if ref is not None]
            if saturated(neutral):
                for key in keys:
                    expected.undefined.setdefault(key, {})[block.date] = "saturated"
                continue
            values: dict[str, float | None] = {}
            if method == "qr":  # full-rank validation path: no classification
                values["ncorr" + suffix] = neutral_corr(p, neutral, y, method=method)
                for name, ref in references.items():
                    if ref is not None:
                        values[name + suffix] = neutral_contrib(p, ref[eligible], neutral, y, method=method)
            else:
                where = f"{block.date}/{target}"
                rp = classified_residual(p, neutral, where=f"{where}/prediction")
                values["ncorr" + suffix] = None if rp is None else pearson(rp, y)
                for name, ref in references.items():
                    if ref is None:
                        continue
                    rm = classified_residual(ref[eligible], neutral, where=f"{where}/{name}")
                    values[name + suffix] = None if rm is None else contribution(rp, rm, y)
            for key, value in values.items():
                if value is None:
                    expected.undefined.setdefault(key, {})[block.date] = "exact_span"
                else:
                    expected.values.setdefault(key, {})[block.date] = value
        expected.coverage.append(
            {
                "date": block.date,
                "prediction_rows": n,
                "targets": counts,
                "benchmark_available": bench is not None,
                "meta_model_available": meta_values is not None,
            }
        )
    expected.population_sha256 = population.hexdigest()
    return expected


def population_sha256(rows: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for date, ticker in rows:
        digest.update(f"{date}\0{ticker}\n".encode())
    return digest.hexdigest()


def file_sha256(path: object) -> str:
    with open(str(path), "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
