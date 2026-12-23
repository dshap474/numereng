"""Synthetic, labeled-synthetic Unity v6 scoring inputs written as real Parquet files.

Mirrors the observed v6.0 layout (string `date`/`numerai_ticker`, float32 targets in
{0,.25,.5,.75,1}, 300 float32 `neutralizer_column_*` columns, float32 `lgbm_jupiter_60`)
without copying any private data. Every knob exists to exercise one scoring contract:
target-specific maturity, missing reference dates, ties, rank deficiency, sidecar-only
dates, within-date shuffling, train/validation splits and CV folds.

USAGE:
    data = write_unity_dataset(tmp_path, UnitySpec(seed=3, n_dates=6, rows=420))
    data.predictions_path, data.data_root  # pass to score_unity_predictions
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# --------------------------------------------------------------------------- #
# Specification
# --------------------------------------------------------------------------- #

JUPITER60 = "target_jupiter_60"
BENCHMARK_COL = "lgbm_jupiter_60"
META_COL = "numerai_meta_model"
N_NEUTRALIZERS = 300
NEUTRALIZER_COLS = tuple(f"neutralizer_column_{index}" for index in range(N_NEUTRALIZERS))
CONTINUOUS_TARGETS = frozenset({"target_raw_return_20", "target_raw_return_60"})


@dataclass(frozen=True)
class UnitySpec:
    """One deterministic synthetic Unity workload; all fields are JSON-serializable."""

    seed: int = 0
    n_dates: int = 6
    rows: int | tuple[int, ...] = 420
    lead_dates: int = 1
    validation_from: int = 3
    targets: tuple[str, ...] = (JUPITER60,)
    immature_tail: tuple[tuple[str, int], ...] = ()
    partial_nan: tuple[tuple[str, float], ...] = ()
    benchmark: bool = True
    benchmark_missing: tuple[int, ...] = ()
    meta: bool = False
    meta_missing: tuple[int, ...] = ()
    tie_decimals: int | None = None
    pred_dtype: str = "float64"
    shuffle_within_date: bool = True
    cv_folds: int = 0
    neutralizer_rank: int | None = None
    split_files: bool = True
    extra_target_columns: tuple[str, ...] = ("target_jupiter_20",)
    pred_name: str = "prediction"

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


@dataclass
class DateBlock:
    """In-memory truth for one date (rows in canonical ticker order)."""

    date: str
    tickers: np.ndarray
    prediction: np.ndarray | None
    labels: dict[str, np.ndarray]
    neutralizers: np.ndarray
    benchmark: np.ndarray | None
    meta: np.ndarray | None
    cv_fold: int | None


@dataclass
class UnityData:
    """Written file locations plus the independent in-memory truth used by oracles."""

    spec: UnitySpec
    root: Path
    data_root: Path
    version_root: Path
    predictions_path: Path
    meta_path: Path | None
    blocks: list[DateBlock] = field(default_factory=list)

    @property
    def scored_dates(self) -> list[str]:
        return [block.date for block in self.blocks if block.prediction is not None]

    def block(self, date: str) -> DateBlock:
        return next(block for block in self.blocks if block.date == date)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


def _dates(count: int) -> list[str]:
    start = pd.Timestamp("2024-01-05")
    return [(start + pd.Timedelta(weeks=index)).strftime("%Y-%m-%d") for index in range(count)]


def _ticker_pool(rng: np.random.Generator, size: int) -> np.ndarray:
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    names = set()
    while len(names) < size:
        width = int(rng.integers(1, 5))
        stem = "".join(rng.choice(letters, width))
        suffix = rng.choice(["", " US", ".L", "-B", "_1"])
        names.add(f"{stem}{suffix}")
    return np.array(sorted(names), dtype=object)


def _neutralizers(rng: np.random.Generator, n: int, rank: int | None) -> np.ndarray:
    if rank is None:
        factors = rng.normal(size=(n, 24))
        loadings = rng.normal(scale=0.4, size=(24, N_NEUTRALIZERS))
        matrix = (factors @ loadings + rng.normal(size=(n, N_NEUTRALIZERS))) * 0.03
        return matrix.astype(np.float32)
    base = (rng.normal(size=(n, rank)) * 0.03).astype(np.float32)
    columns = [base[:, index % rank] for index in range(N_NEUTRALIZERS)]
    return np.column_stack(columns).astype(np.float32)


def _bucket(values: np.ndarray) -> np.ndarray:
    ranks = pd.Series(values).rank(method="first").to_numpy()
    return (np.floor((ranks - 1) * 5 / len(values)) / 4).astype(np.float32)


def generate_blocks(spec: UnitySpec) -> list[DateBlock]:
    """Create every date block (lead sidecar-only dates first) deterministically."""
    rng = np.random.default_rng(spec.seed)
    total = spec.lead_dates + spec.n_dates
    rows = spec.rows if isinstance(spec.rows, tuple) else (spec.rows,) * spec.n_dates
    if len(rows) != spec.n_dates:
        raise ValueError("rows tuple must match n_dates")
    rows = (rows[0],) * spec.lead_dates + tuple(rows)
    pool = _ticker_pool(rng, int(max(rows) * 1.6) + 8)
    immature = dict(spec.immature_tail)
    partial = dict(spec.partial_nan)
    targets = tuple(dict.fromkeys((*spec.targets, *spec.extra_target_columns)))
    blocks = []
    for index, date in enumerate(_dates(total)):
        n = rows[index]
        tickers = np.sort(rng.choice(pool, size=n, replace=False))
        scored = index >= spec.lead_dates
        position = index - spec.lead_dates
        neutralizers = _neutralizers(rng, n, spec.neutralizer_rank)
        exposure = neutralizers[:, :8].astype(np.float64).sum(axis=1) * 3.0
        signal = rng.normal(size=n)
        bench_latent = 0.5 * signal + 0.5 * exposure + rng.normal(size=n)
        labels = {}
        for target in targets:
            raw = 0.3 * signal + exposure + rng.normal(size=n)
            if target in CONTINUOUS_TARGETS:
                values = (raw * 0.05).astype(np.float32)
            else:
                values = _bucket(raw)
            if scored and position >= spec.n_dates - immature.get(target, 0):
                values = np.full(n, np.nan, dtype=np.float32)
            elif target in partial:
                values = values.copy()
                values[rng.random(n) < partial[target]] = np.nan
            labels[target] = values
        prediction = None
        if scored:
            raw_pred = 0.4 * signal + 0.5 * bench_latent + 0.3 * exposure + rng.normal(size=n)
            if spec.tie_decimals is not None:
                raw_pred = np.round(raw_pred, spec.tie_decimals)
            prediction = raw_pred.astype(spec.pred_dtype)
        benchmark = None
        if spec.benchmark and not (scored and position in spec.benchmark_missing):
            benchmark = bench_latent.astype(np.float32)
        meta = None
        if spec.meta and scored and position not in spec.meta_missing:
            meta = (0.3 * signal + 0.6 * bench_latent + rng.normal(size=n)).astype(np.float32)
        fold = None
        if spec.cv_folds and scored:
            fold = int(position * spec.cv_folds // spec.n_dates)
        blocks.append(DateBlock(date, tickers, prediction, labels, neutralizers, benchmark, meta, fold))
    return blocks


def straddle_rcond(block: DateBlock, *, ratio: float, seed: int, column: int = N_NEUTRALIZERS - 1) -> float:
    """Give a rank-deficient date one new direction at `ratio` x s_max (official rcond is 1e-6).

    `column` must duplicate another column (UnitySpec.neutralizer_rank). The new direction
    mixes the Jupiter60 label residual with noise, so keeping or discarding it changes every
    metric materially without making any of them exactly zero. Returns the achieved ratio of
    the float32-stored design, which callers check against the intended side of the cutoff.
    """
    rng = np.random.default_rng(seed)
    base = block.neutralizers.astype(np.float64)
    design = np.column_stack([base, np.ones(len(base))])
    left, singular, _ = np.linalg.svd(design, full_matrices=False)
    rank = int((singular >= 1e-6 * singular[0]).sum())
    basis = left[:, :rank]

    def perp(vector: np.ndarray) -> np.ndarray:
        vector = vector - vector.mean()
        vector = vector - basis @ (basis.T @ vector)
        return vector / np.linalg.norm(vector)

    direction = perp(perp(block.labels[JUPITER60].astype(np.float64)) + perp(rng.normal(size=len(base))))
    scale, achieved = 1e-3, 0.0
    for _ in range(6):
        updated = block.neutralizers.copy()
        updated[:, column] = (base[:, column] + scale * direction).astype(np.float32)
        stored = np.column_stack([updated.astype(np.float64), np.ones(len(base))])
        values = np.linalg.svd(stored, compute_uv=False)
        achieved = float(values[rank] / values[0])
        if abs(achieved / ratio - 1.0) < 0.01:
            break
        scale *= ratio / achieved
    block.neutralizers = updated
    return achieved


# --------------------------------------------------------------------------- #
# Parquet writing
# --------------------------------------------------------------------------- #


def _order(rng: np.random.Generator, n: int, shuffle: bool) -> np.ndarray:
    return rng.permutation(n) if shuffle else np.arange(n)


def _write(path: Path, columns: dict[str, np.ndarray], types: dict[str, pa.DataType]) -> None:
    arrays = {name: pa.array(values, type=types.get(name)) for name, values in columns.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(arrays), path, compression="zstd", row_group_size=1 << 20)


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not parts:
        return {}
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def write_unity_dataset(root: Path, spec: UnitySpec, blocks: list[DateBlock] | None = None) -> UnityData:
    """Write targets, neutralizers, benchmarks, predictions and optional meta files."""
    blocks = generate_blocks(spec) if blocks is None else blocks
    rng = np.random.default_rng(spec.seed + 1_000_003)
    version_root = root / "datasets" / "v6.0"
    targets = list(blocks[0].labels)
    split_parts: dict[str, dict[str, list[dict[str, np.ndarray]]]] = {}
    pred_parts: list[dict[str, np.ndarray]] = []
    meta_parts: list[dict[str, np.ndarray]] = []
    for index, block in enumerate(blocks):
        split = "validation" if spec.split_files and index >= spec.validation_from else "train"
        n = len(block.tickers)
        dates = np.array([block.date] * n, dtype=object)
        parts = split_parts.setdefault(split, {"targets": [], "neutralizers": [], "benchmark": []})
        order = _order(rng, n, spec.shuffle_within_date)
        label_part = {"numerai_ticker": block.tickers[order], "composite_figi": block.tickers[order], "date": dates}
        label_part["data_type"] = np.array([split] * n, dtype=object)
        label_part["feature_intelligence_1"] = rng.random(n).astype(np.float32)
        label_part.update({target: block.labels[target][order] for target in targets})
        parts["targets"].append(label_part)
        order = _order(rng, n, spec.shuffle_within_date)
        neutral_part = {"numerai_ticker": block.tickers[order], "date": dates}
        neutral_part["data_type"] = np.array([split] * n, dtype=object)
        neutral_part["composite_figi"] = block.tickers[order]
        neutral_part.update({name: block.neutralizers[order, j] for j, name in enumerate(NEUTRALIZER_COLS)})
        parts["neutralizers"].append(neutral_part)
        if block.benchmark is not None:
            order = _order(rng, n, spec.shuffle_within_date)
            bench = {"numerai_ticker": block.tickers[order], "date": dates, BENCHMARK_COL: block.benchmark[order]}
            parts["benchmark"].append(bench)
        if block.prediction is not None:
            order = _order(rng, n, spec.shuffle_within_date)
            pred = {"numerai_ticker": block.tickers[order], "date": dates, spec.pred_name: block.prediction[order]}
            if block.cv_fold is not None:
                pred["cv_fold"] = np.full(n, block.cv_fold, dtype=np.int64)
            pred_parts.append(pred)
        if block.meta is not None:
            order = _order(rng, n, spec.shuffle_within_date)
            meta_parts.append({"numerai_ticker": block.tickers[order], "date": dates, META_COL: block.meta[order]})
    for split, parts in split_parts.items():
        _write(version_root / f"{split}.parquet", _concat(parts["targets"]), {})
        _write(version_root / f"{split}_neutralizer.parquet", _concat(parts["neutralizers"]), {})
        if parts["benchmark"]:
            _write(version_root / f"{split}_benchmark_models.parquet", _concat(parts["benchmark"]), {})
    predictions_path = root / "predictions.parquet"
    _write(predictions_path, _concat(pred_parts), {})
    meta_path = None
    if meta_parts:
        meta_path = root / "meta_model.parquet"
        _write(meta_path, _concat(meta_parts), {})
    return UnityData(spec, root, root / "datasets", version_root, predictions_path, meta_path, blocks)


def rewrite_frame(path: Path, frame: pd.DataFrame) -> None:
    """Rewrite one Parquet file from a pandas frame (used by adversarial edits)."""
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd")


def read_frame(path: Path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas()
