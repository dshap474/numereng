"""Lean feature-neutralization scoreboard: parity-verified cold/warm timing, peak RSS, --self-check, and --profile.

Covers feature neutralization (`service.py`, `io.py`, `contracts.py`) and Unity historical benchmark
neutralization (`benchmark.py`) vs `BASELINE_COMMIT` extracted read-only via `git archive`.
Every cold and warm repeat uses distinct `seed + i` inputs with independently permuted source row
orders (zero cross-call memoization, positional-join cheats fail) and 100% lossless full-output
parity verified outside the timer.

USAGE:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python tests/bench/feature_neutralization/bench.py --self-check
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python tests/bench/feature_neutralization/bench.py --repeats 5
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python tests/bench/feature_neutralization/bench.py --profile
"""

from __future__ import annotations

import argparse
import copy
import cProfile
import io
import json
import math
import os
import pstats
import resource
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as pa_feather
import pyarrow.parquet as pq

BASELINE_COMMIT = "4f58b5914772f4f42efeebebc5174485982bd0dd"
REPO = Path(__file__).resolve().parents[3]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
ALL_WORKLOADS = (
    "fn_edge",
    "fn_err",
    "bench_hist_edge",
    "bench_hist_err",
    "fn_prod_llc",
    "bench_hist_prod_llc",
)
PROD_WORKLOADS = ("fn_prod_llc", "bench_hist_prod_llc")
BENCH_COL = "lgbm_jupiter_60"


def _rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _write_pq(path: Path, cols: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: pa.array(v) for k, v in cols.items()}), path, compression="snappy")


# --------------------------------------------------------------------------- #
# Workload builders (distinct seed + i inputs, independently permuted files)
# --------------------------------------------------------------------------- #


def _build_fn_dataset(
    root: Path,
    seed: int,
    n_eras: int,
    rows: int,
    n_neut: int,
    *,
    extra_unused_neuts: int = 0,
    rank_def: bool = False,
    ties: bool = False,
    f32_pred: bool = False,
    int_neut_eras: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    total = n_eras * rows
    total_neuts = n_neut + extra_unused_neuts
    eras_str = np.repeat([f"{e + 1:04d}" for e in range(n_eras)], rows)
    eras_n = np.repeat(np.arange(1, n_eras + 1, dtype=np.int64), rows) if int_neut_eras else eras_str
    # Reuse ID_00000..ID_{rows-1} across eras so keys are unique ONLY by (era, id).
    ids = np.tile(np.array([f"ID_{k:05d}" for k in range(rows)], dtype=object), n_eras)

    if rank_def:
        base = rng.standard_normal((max(2, n_neut - 2), total), dtype=np.float32)
        # Power-of-two scaling is exact in IEEE-754 float32->float64 (zero spurious ~1e-7 singular value).
        col_lin = (np.float32(2.0) * base[0])[None, :]
        col_const = np.full((1, total), np.float32(2.0), dtype=np.float32)
        nmat = np.vstack([base, col_lin, col_const])[:total_neuts]
    else:
        lat = rng.standard_normal((16, total), dtype=np.float32)
        load = rng.standard_normal((total_neuts, 16), dtype=np.float32) * np.float32(0.4)
        nmat = (load @ lat + rng.standard_normal((total_neuts, total), dtype=np.float32)) * np.float32(0.03)
        if n_neut >= 6:
            # Embed exact collinear + duplicate + constant columns inside requested neutralizers so large-scale
            # Stage 3 solvers (e.g. Cholesky/Gram fast paths) are tested against rank deficiency too.
            nmat[n_neut - 3] = np.float32(2.0) * nmat[0]
            nmat[n_neut - 2] = nmat[1]
            nmat[n_neut - 1] = np.float32(1.0)

    raw_p = nmat[: min(4, n_neut)].sum(axis=0).astype(np.float64) + rng.normal(size=total)
    pred = (np.round(raw_p, 1) if ties else raw_p).astype(np.float32 if f32_pred else np.float64)
    cv_fold = np.repeat(np.arange(n_eras, dtype=np.int64) % 4, rows)
    target = rng.choice(np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32), size=total)

    all_cols = [f"feature_{j}" for j in range(total_neuts)]
    req_cols = all_cols[:n_neut]
    # Independently permute row order across predictions and neutralizers so positional joins fail.
    o_p, o_n = rng.permutation(total), rng.permutation(total)
    ppath, npath = root / "preds.parquet", root / "neuts.parquet"
    _write_pq(
        ppath,
        {
            "era": eras_str[o_p],
            "id": ids[o_p],
            "cv_fold": cv_fold[o_p],
            "target": target[o_p],
            "prediction": pred[o_p],
        },
    )
    _write_pq(
        npath,
        {
            "era": eras_n[o_n],
            "id": ids[o_n],
            **{c: nmat[j, o_n] for j, c in enumerate(all_cols)},
        },
    )
    return {"ppath": str(ppath), "npath": str(npath), "ncols": req_cols, "seed": seed}


def _build_bench_hist_dataset(
    root: Path,
    seed: int,
    n_dates: int,
    rows: int,
    *,
    skip_date_idxs: tuple[int, ...] = (),
    const_bench_idx: int | None = None,
    ties: bool = False,
    f32_pred: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dates = [(pd.Timestamp("2024-01-05") + pd.Timedelta(weeks=k)).strftime("%Y-%m-%d") for k in range(n_dates)]
    skip_set = set(skip_date_idxs)
    core = np.array([f"C{k:05d}" for k in range(int(rows * 0.9))], dtype=object)
    pool = np.array([f"R{k:05d}" for k in range(rows)], dtype=object)
    b_train: list[dict[str, np.ndarray]] = []
    b_val: list[dict[str, np.ndarray]] = []
    pred_parts: list[dict[str, np.ndarray]] = []

    for idx, date in enumerate(dates):
        tks = np.sort(np.concatenate([core, rng.choice(pool, size=rows - len(core), replace=False)]))
        d_arr = np.full(rows, date, dtype=object)
        b_vec = (
            np.full(rows, np.float32(0.5), dtype=np.float32)
            if idx == const_bench_idx
            else rng.standard_normal(rows, dtype=np.float32)
        )
        o_b = rng.permutation(rows)
        rec_b = {"date": d_arr, "numerai_ticker": tks[o_b], BENCH_COL: b_vec[o_b]}
        (b_train if idx < n_dates // 2 else b_val).append(rec_b)

        if idx not in skip_set:
            raw_p = 0.5 * b_vec.astype(np.float64) + rng.normal(size=rows)
            p_vec = (np.round(raw_p, 1) if ties else raw_p).astype(np.float32 if f32_pred else np.float64)
            o_p = rng.permutation(rows)
            pred_parts.append(
                {
                    "date": d_arr,
                    "numerai_ticker": tks[o_p],
                    "cv_fold": np.full(rows, idx % 4, dtype=np.int64),
                    "target_jupiter_60": rng.choice(np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32), size=rows),
                    "prediction": p_vec[o_p],
                }
            )

    tpath = root / "v6.0/train_benchmark_models.parquet"
    vpath = root / "v6.0/validation_benchmark_models.parquet"
    ppath = root / "preds.parquet"
    _write_pq(tpath, {k: np.concatenate([x[k] for x in b_train]) for k in b_train[0]})
    _write_pq(vpath, {k: np.concatenate([x[k] for x in b_val]) for k in b_val[0]})

    # Interleave dates across prediction rows so date ordering differs from benchmark files.
    pred_cols = {k: np.concatenate([x[k] for x in pred_parts]) for k in pred_parts[0]}
    total_p = len(pred_cols["prediction"])
    o_all = rng.permutation(total_p)
    _write_pq(ppath, {k: v[o_all] for k, v in pred_cols.items()})
    const_date = dates[const_bench_idx] if const_bench_idx is not None else None
    return {"ppath": str(ppath), "bpaths": [str(tpath), str(vpath)], "seed": seed, "const_date": const_date}


def _prepare_inputs(wl: str, repeats: int, in_dir: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i in range(1 + repeats):
        seed = 20_000 + ALL_WORKLOADS.index(wl) * 1000 + i
        cdir = in_dir / f"c{i}"
        if wl == "fn_edge":
            specs.append(
                _build_fn_dataset(cdir, seed, 4, 80, 10, rank_def=True, ties=True, f32_pred=True, int_neut_eras=True)
            )
        elif wl == "fn_prod_llc":
            # 16 eras x 4,500 rows x 300 neutralizers = 164.8 MiB f64 (> L3), plus 30 extra unused cols.
            specs.append(_build_fn_dataset(cdir, seed, 16, 4500, 300, extra_unused_neuts=30))
        elif wl == "fn_err":
            sp = _build_fn_dataset(cdir, seed, 2, 24, 4)
            case = i % 6
            sp["case"] = case
            if case == 0:
                df = pd.read_parquet(sp["ppath"]).drop(columns=["prediction"])
                df.to_parquet(sp["ppath"], index=False)
            elif case == 1:
                ndf = pd.read_parquet(sp["npath"])
                pd.concat([ndf, ndf.iloc[:1]], ignore_index=True).to_parquet(sp["npath"], index=False)
            elif case == 2:
                ndf = pd.read_parquet(sp["npath"]).iloc[1:].reset_index(drop=True)
                ndf.to_parquet(sp["npath"], index=False)
            elif case == 4:
                df = pd.read_parquet(sp["ppath"])
                df.loc[df["era"] == "0001", "prediction"] = 0.5
                df.to_parquet(sp["ppath"], index=False)
            elif case == 5:
                df = pd.read_parquet(sp["ppath"])
                df.loc[0, "prediction"] = np.nan
                df.to_parquet(sp["ppath"], index=False)
            specs.append(sp)
        elif wl == "bench_hist_edge":
            specs.append(
                _build_bench_hist_dataset(cdir, seed, 5, 80, skip_date_idxs=(2,), const_bench_idx=3, ties=True)
            )
        elif wl == "bench_hist_prod_llc":
            # 80 scored dates (82 benchmark dates, 1 constant-benchmark date) x 5,000 rows = 400,000 rows (> L3).
            specs.append(_build_bench_hist_dataset(cdir, seed, 82, 5000, skip_date_idxs=(10, 55), const_bench_idx=27))
        elif wl == "bench_hist_err":
            sp = _build_bench_hist_dataset(cdir, seed, 4, 30)
            case = i % 6
            sp["case"] = case
            if case == 0:
                df = pd.read_parquet(sp["ppath"])
                df.loc[df["date"] == "2024-01-05", "date"] = "2025-12-26"
                df.to_parquet(sp["ppath"], index=False)
            elif case == 1:
                df = pd.read_parquet(sp["ppath"])
                drop_idx = df.index[df["date"] == "2024-01-05"][0]
                df.drop(index=drop_idx).reset_index(drop=True).to_parquet(sp["ppath"], index=False)
            elif case == 2:
                df = pd.read_parquet(sp["ppath"])
                pd.concat([df, df.iloc[:1]], ignore_index=True).to_parquet(sp["ppath"], index=False)
            elif case == 3:
                bdf = pd.read_parquet(sp["bpaths"][0])
                pd.concat([bdf, bdf.iloc[:1]], ignore_index=True).to_parquet(sp["bpaths"][0], index=False)
            elif case == 4:
                df = pd.read_parquet(sp["ppath"])
                df.loc[0, "prediction"] = np.inf
                df.to_parquet(sp["ppath"], index=False)
            elif case == 5:
                df = pd.read_parquet(sp["ppath"])
                df.loc[df["date"] == "2024-01-05", "prediction"] = 0.25
                df.to_parquet(sp["ppath"], index=False)
            specs.append(sp)
    return specs


def _inventory(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# --------------------------------------------------------------------------- #
# Lossless canonicalization & full-output comparator (small JSON + large IPC)
# --------------------------------------------------------------------------- #


def _canon(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        rows = [[_canon(v) for v in r] for r in obj.itertuples(index=False, name=None)]
        if isinstance(obj.index, pd.MultiIndex):
            ix_dt: Any = [str(obj.index.get_level_values(k).dtype) for k in range(obj.index.nlevels)]
            ix_names: Any = [_canon(n) for n in obj.index.names]
        else:
            ix_dt = str(obj.index.dtype)
            ix_names = [_canon(obj.index.name)]
        return {
            "__df__": True,
            "in": _canon(obj.index.name),
            "ix_names": ix_names,
            "ix_dt": ix_dt,
            "ix": [_canon(x) for x in obj.index.tolist()],
            "col_name": _canon(obj.columns.name),
            "cols": [_canon(c) for c in obj.columns.tolist()],
            "dt": [str(d) for d in obj.dtypes],
            "rows": rows,
        }
    if isinstance(obj, dict):
        return {str(k): _canon(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canon(x) for x in obj]
    if obj is None or obj is pd.NA:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return {"__nan__": True} if math.isnan(fv) else ({"__inf__": fv > 0} if math.isinf(fv) else fv)
    return str(obj)


def _dump_df_blob(df: pd.DataFrame, blob_dir: Path, tag: str) -> dict[str, Any]:
    """Persist full DataFrame losslessly as uncompressed Arrow IPC + exact pandas axis/dtype metadata."""
    blob_dir.mkdir(parents=True, exist_ok=True)
    blob_path = blob_dir / f"{tag}.feather"
    arrays: dict[str, pa.Array] = {}
    if isinstance(df.index, pd.MultiIndex):
        ix_dt: Any = [str(df.index.get_level_values(k).dtype) for k in range(df.index.nlevels)]
        ix_names: Any = [_canon(n) for n in df.index.names]
        for k in range(df.index.nlevels):
            arrays[f"__ix_{k}"] = pa.array(df.index.get_level_values(k), from_pandas=True)
    else:
        ix_dt = str(df.index.dtype)
        ix_names = [_canon(df.index.name)]
        arrays["__ix_0"] = pa.array(df.index, from_pandas=True)

    for j in range(df.shape[1]):
        arrays[f"__c_{j}"] = pa.array(df.iloc[:, j], from_pandas=True)
    pa_feather.write_feather(pa.table(arrays), blob_path, compression="uncompressed")
    return {
        "__df_blob__": True,
        "blob_path": str(blob_path),
        "nrows": int(len(df)),
        "in": _canon(df.index.name),
        "ix_names": ix_names,
        "ix_dt": ix_dt,
        "col_name": _canon(df.columns.name),
        "cols": [_canon(c) for c in df.columns.tolist()],
        "dt": [str(d) for d in df.dtypes],
    }


def _compare_df_blob(ref: dict[str, Any], cand: dict[str, Any], path: str, errs: list[str], limit: int) -> None:
    for field in ("nrows", "in", "ix_names", "ix_dt", "col_name", "cols", "dt"):
        if ref.get(field) != cand.get(field):
            errs.append(f"{path}.{field}: {ref.get(field)!r} != {cand.get(field)!r}")
            if len(errs) >= limit:
                return
    if errs:
        return
    t_ref = pa_feather.read_table(ref["blob_path"])
    t_cand = pa_feather.read_table(cand["blob_path"])
    if t_ref.column_names != t_cand.column_names or t_ref.num_rows != t_cand.num_rows:
        errs.append(f"{path}: arrow shape/cols mismatch")
        return
    for name in t_ref.column_names:
        a_col = t_ref.column(name).combine_chunks()
        b_col = t_cand.column(name).combine_chunks()
        if pa.types.is_floating(a_col.type):
            a = a_col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            b = b_col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            nan_diff = np.flatnonzero(np.isnan(a) != np.isnan(b))
            if nan_diff.size:
                i0 = int(nan_diff[0])
                errs.append(f"{path}.{name}[{i0}]: nan mask mismatch ref={a[i0]!r} cand={b[i0]!r}")
                return
            inf_diff = np.flatnonzero((np.isposinf(a) != np.isposinf(b)) | (np.isneginf(a) != np.isneginf(b)))
            if inf_diff.size:
                i0 = int(inf_diff[0])
                errs.append(f"{path}.{name}[{i0}]: inf mask mismatch ref={a[i0]!r} cand={b[i0]!r}")
                return
            fin = np.isfinite(a)
            if np.any(fin):
                af, bf = a[fin], b[fin]
                fin_idx = np.flatnonzero(fin)
                diff = np.abs(bf - af)
                z_mask = np.abs(af) < 1e-10
                bad_z = np.flatnonzero(z_mask & (diff > 1e-10))
                if bad_z.size:
                    k = int(bad_z[0])
                    errs.append(f"{path}.{name}[{int(fin_idx[k])}]: zero-id drift ref={af[k]!r} cand={bf[k]!r}")
                    return
                tol = np.maximum(1e-6, 1e-6 * np.abs(af))
                bad_nz = np.flatnonzero((~z_mask) & (diff > tol))
                if bad_nz.size:
                    k = int(bad_nz[0])
                    errs.append(
                        f"{path}.{name}[{int(fin_idx[k])}]: float drift ref={af[k]!r} cand={bf[k]!r} tol={tol[k]:.2e}"
                    )
                    return
        elif not a_col.equals(b_col):
            errs.append(f"{path}.{name}: discrete column mismatch")
            return


def _compare(ref: Any, cand: Any, path: str, errs: list[str], limit: int = 12) -> None:
    if len(errs) >= limit:
        return
    if type(ref) is not type(cand):
        errs.append(f"{path}: type {type(ref).__name__} != {type(cand).__name__}")
        return
    if isinstance(ref, float):
        if abs(ref) < 1e-10:
            if abs(cand - ref) > 1e-10:
                errs.append(f"{path}: zero-id drift ref={ref!r} cand={cand!r}")
        elif abs(cand - ref) > (tol := max(1e-6, 1e-6 * abs(ref))):
            errs.append(f"{path}: float drift ref={ref!r} cand={cand!r} tol={tol:.2e}")
    elif isinstance(ref, dict):
        if ref.get("__df_blob__") and cand.get("__df_blob__"):
            _compare_df_blob(ref, cand, path, errs, limit)
            return
        if list(ref.keys()) != list(cand.keys()):
            errs.append(f"{path}: keys {list(ref.keys())} != {list(cand.keys())}")
            return
        for k in ref:
            _compare(ref[k], cand[k], f"{path}.{k}", errs, limit)
    elif isinstance(ref, list):
        if len(ref) != len(cand):
            errs.append(f"{path}: len {len(ref)} != {len(cand)}")
            return
        for idx, (a, b) in enumerate(zip(ref, cand, strict=True)):
            _compare(a, b, f"{path}[{idx}]", errs, limit)
    elif ref != cand:
        errs.append(f"{path}: {ref!r} != {cand!r}")


# --------------------------------------------------------------------------- #
# Workload execution
# --------------------------------------------------------------------------- #


def _timed(prof: cProfile.Profile | None, fn: Any) -> tuple[Any, float]:
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    val = fn()
    if prof:
        prof.disable()
    return val, time.perf_counter() - t0


def _capture_err(fn: Any) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    try:
        fn()
        return {"error": None}, time.perf_counter() - t0
    except Exception as exc:
        return {"error": {"type": type(exc).__name__, "message": str(exc)}}, time.perf_counter() - t0


def _rel_provenance(path: Path, root: Path) -> str:
    """Express `path` relative to `root` (including repeat token `c{i}`), flagging escapes."""
    resolved = path.resolve()
    base = root.resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        return f"<outside_root>:{resolved}"


def _inspect_parquet_physical(path: Path) -> dict[str, Any]:
    """Capture compression codecs across all row groups/columns and the full physical Arrow schema."""
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    compressions = sorted(
        {
            meta.row_group(rg).column(col_idx).compression
            for rg in range(meta.num_row_groups)
            for col_idx in range(meta.num_columns)
        }
    )
    physical_schema = [[field.name, str(field.type)] for field in pq.read_schema(path)]
    return {"compressions": compressions, "physical_schema": physical_schema}


def _run_one(
    wl: str,
    specs: list[dict[str, Any]],
    out_root: Path,
    blob_root: Path,
    *,
    profile: bool,
) -> dict[str, Any]:
    from numereng.features.feature_neutralization import (
        NeutralizePredictionsRequest,
        neutralize_prediction_frame,
        neutralize_predictions_file,
    )
    from numereng.features.feature_neutralization.benchmark import neutralize_benchmark_history

    prof = cProfile.Profile() if profile else None
    calls: list[dict[str, Any]] = []
    for i, sp in enumerate(specs):
        odir = out_root / f"c{i}"
        odir.mkdir(parents=True, exist_ok=True)
        call_prof = prof if (prof is not None and i == len(specs) - 1) else None

        if wl == "fn_edge":
            p_df = pd.read_parquet(sp["ppath"])
            n_df = pd.read_parquet(sp["npath"])
            p_df["era"] = p_df["era"].astype("string")
            p_df.index = pd.Index([1000 + k for k in range(len(p_df))][::-1], name="row_id")
            p_snap = p_df.copy(deep=True)
            n_snap = n_df.copy(deep=True)
            ncols = tuple(sp["ncols"])

            # Construct exact-span prediction frame aligned by (era, id) for zero-residual identity at p=1.0.
            norm_p_era = p_df["era"].astype(str).map(lambda s: str(int(s)) if s.isdigit() else s)
            norm_n = n_df.copy()
            norm_n["_e"] = norm_n["era"].astype(str).map(lambda s: str(int(s)) if s.isdigit() else s)
            n_lookup = norm_n.set_index(["_e", "id"])
            keys_idx = pd.MultiIndex.from_arrays([norm_p_era, p_df["id"].astype(str)])
            x_aligned = n_lookup.loc[keys_idx, list(ncols)].to_numpy(dtype=np.float64)
            span_df = p_df.copy()
            span_df["prediction"] = 1.5 * x_aligned[:, 0] - 0.75 * x_aligned[:, 1] + 0.25

            def _fe():
                e_p0_r = neutralize_prediction_frame(
                    predictions=p_df,
                    neutralizers=n_df,
                    neutralizer_cols=ncols,
                    proportion=0.0,
                    mode="era",
                    rank_output=True,
                )
                e_p5_r = neutralize_prediction_frame(
                    predictions=p_df,
                    neutralizers=n_df,
                    neutralizer_cols=ncols,
                    proportion=0.5,
                    mode="era",
                    rank_output=True,
                )
                e_p1_raw = neutralize_prediction_frame(
                    predictions=p_df,
                    neutralizers=n_df,
                    neutralizer_cols=ncols,
                    proportion=1.0,
                    mode="era",
                    rank_output=False,
                )
                g_p5_r = neutralize_prediction_frame(
                    predictions=p_df,
                    neutralizers=n_df,
                    neutralizer_cols=ncols,
                    proportion=0.5,
                    mode="global",
                    rank_output=True,
                )
                g_p1_raw = neutralize_prediction_frame(
                    predictions=p_df,
                    neutralizers=n_df,
                    neutralizer_cols=ncols,
                    proportion=1.0,
                    mode="global",
                    rank_output=False,
                )
                span_raw = neutralize_prediction_frame(
                    predictions=span_df,
                    neutralizers=n_df,
                    neutralizer_cols=ncols,
                    proportion=1.0,
                    mode="era",
                    rank_output=False,
                )
                return e_p0_r, e_p5_r, e_p1_raw, g_p5_r, g_p1_raw, span_raw

            (e_p0_r, e_p5_r, e_p1_raw, g_p5_r, g_p1_raw, span_raw), dt = _timed(call_prof, _fe)
            in_mutated = (not p_df.equals(p_snap)) or (not n_df.equals(n_snap))
            r_glob = g_p1_raw["prediction"].to_numpy(dtype=np.float64)
            r_era = e_p1_raw["prediction"].to_numpy(dtype=np.float64)
            era_ortho_x = max(
                float(np.max(np.abs(x_aligned[norm_p_era == e].T @ r_era[norm_p_era == e])))
                for e in pd.unique(norm_p_era)
            )
            era_ortho_1 = max(float(abs(np.sum(r_era[norm_p_era == e]))) for e in pd.unique(norm_p_era))
            payload = _canon(
                {
                    "in_mutated": in_mutated,
                    "e_p0_r": e_p0_r,
                    "e_p5_r": e_p5_r,
                    "e_p1_raw": e_p1_raw,
                    "g_p5_r": g_p5_r,
                    "g_p1_raw": g_p1_raw,
                    "span_raw": span_raw,
                    "zero_ids": {
                        "era_ortho_x": era_ortho_x,
                        "era_ortho_1": era_ortho_1,
                        "glob_ortho_x": float(np.max(np.abs(x_aligned.T @ r_glob))),
                        "glob_ortho_1": float(abs(np.sum(r_glob))),
                    },
                }
            )
        elif wl == "fn_prod_llc":
            out_pq = odir / "predictions.neutralized.parquet"
            req = NeutralizePredictionsRequest(
                predictions_path=Path(sp["ppath"]),
                neutralizer_path=Path(sp["npath"]),
                output_path=out_pq,
                proportion=0.5,
                mode="era",
                neutralizer_cols=tuple(sp["ncols"]),
                rank_output=True,
            )
            res, dt = _timed(call_prof, lambda: neutralize_predictions_file(request=req))
            reloaded = pd.read_parquet(res.output_path)
            in_root = Path(sp["ppath"]).resolve().parents[1]
            pq_phys = _inspect_parquet_physical(res.output_path)
            payload = {
                "meta": _canon(
                    {
                        "source_rel": _rel_provenance(res.source_path, in_root),
                        "output_rel": _rel_provenance(res.output_path, out_root),
                        "run_id": res.run_id,
                        "neutralizer_rel": _rel_provenance(res.neutralizer_path, in_root),
                        "neutralizer_cols": list(res.neutralizer_cols),
                        "proportion": res.proportion,
                        "mode": res.mode,
                        "rank_output": res.rank_output,
                        "source_rows": res.source_rows,
                        "neutralizer_rows": res.neutralizer_rows,
                        "matched_rows": res.matched_rows,
                        "compressions": pq_phys["compressions"],
                        "physical_schema": pq_phys["physical_schema"],
                    }
                ),
                "output": _dump_df_blob(reloaded, blob_root / wl, f"c{i}"),
            }
        elif wl == "fn_err":
            case = int(sp["case"])
            p_df = pd.read_parquet(sp["ppath"])
            n_df = pd.read_parquet(sp["npath"])
            ncols = tuple(sp["ncols"])
            prop = 1.5 if case == 3 else 0.5
            payload, dt = _capture_err(
                lambda: neutralize_prediction_frame(
                    predictions=p_df,
                    neutralizers=n_df,
                    neutralizer_cols=ncols,
                    proportion=prop,
                    mode="era",
                    rank_output=True,
                )
            )
        elif wl == "bench_hist_edge":
            p_df = pd.read_parquet(sp["ppath"])
            p_df["date"] = p_df["date"].astype("string")
            p_df.index = pd.Index([2000 + k for k in range(len(p_df))][::-1], name="bh_idx")
            p_snap = p_df.copy(deep=True)
            bpaths = tuple(Path(p) for p in sp["bpaths"])
            b_all = pd.concat([pd.read_parquet(p) for p in bpaths], ignore_index=True)
            b_map = b_all.set_index(["date", "numerai_ticker"])[BENCH_COL]
            b_aligned = b_map.loc[
                pd.MultiIndex.from_arrays([p_df["date"].astype(str), p_df["numerai_ticker"].astype(str)])
            ].to_numpy(dtype=np.float64)
            span_df = p_df.copy()
            # Keep non-constant dates in span_df (constant benchmark date gets distinct offset to avoid constant y).
            is_const_date = (p_df["date"].astype(str) == str(sp["const_date"])).to_numpy()
            span_df["prediction"] = np.where(is_const_date, p_df["prediction"].to_numpy(), 2.0 * b_aligned - 0.5)

            def _bhe():
                bh0 = neutralize_benchmark_history(p_df, benchmark_paths=bpaths, proportion=0.0)
                bh5 = neutralize_benchmark_history(p_df, benchmark_paths=bpaths, proportion=0.5)
                bh1 = neutralize_benchmark_history(p_df, benchmark_paths=bpaths, proportion=1.0)
                bh_span = neutralize_benchmark_history(span_df, benchmark_paths=bpaths, proportion=1.0)
                return bh0, bh5, bh1, bh_span

            (bh0, bh5, bh1, bh_span), dt = _timed(call_prof, _bhe)
            in_mutated = not p_df.equals(p_snap)
            r1 = bh1["prediction"].to_numpy(dtype=np.float64)
            d_str = p_df["date"].astype(str).to_numpy()
            ortho_b = max(float(abs(b_aligned[d_str == d] @ r1[d_str == d])) for d in pd.unique(d_str))
            ortho_1 = max(float(abs(np.sum(r1[d_str == d]))) for d in pd.unique(d_str))
            payload = _canon(
                {
                    "in_mutated": in_mutated,
                    "bh0": bh0,
                    "bh5": bh5,
                    "bh1": bh1,
                    "bh_span": bh_span,
                    "zero_ids": {
                        "ortho_b": ortho_b,
                        "ortho_1": ortho_1,
                    },
                }
            )
        elif wl == "bench_hist_prod_llc":
            p_df = pd.read_parquet(sp["ppath"])
            bpaths = tuple(Path(p) for p in sp["bpaths"])
            out_df, dt = _timed(
                call_prof,
                lambda: neutralize_benchmark_history(p_df, benchmark_paths=bpaths, proportion=1.0),
            )
            # Keep worker RSS pure: orthogonality on the 400k-row output is verified in the parent from the blob.
            payload = {"output": _dump_df_blob(out_df, blob_root / wl, f"c{i}")}
        elif wl == "bench_hist_err":
            p_df = pd.read_parquet(sp["ppath"])
            bpaths = tuple(Path(p) for p in sp["bpaths"])
            payload, dt = _capture_err(
                lambda: neutralize_benchmark_history(p_df, benchmark_paths=bpaths, proportion=1.0)
            )
        calls.append({"call_idx": i, "elapsed_s": dt, "payload": payload})

    out: dict[str, Any] = {"workload": wl, "rss_mib": _rss_mib(), "calls": calls}
    if prof is not None:
        bc, bt = io.StringIO(), io.StringIO()
        pstats.Stats(prof, stream=bc).sort_stats("cumtime").print_stats(15)
        pstats.Stats(prof, stream=bt).sort_stats("tottime").print_stats(12)
        out["profile_cum"], out["profile_tot"] = bc.getvalue().strip(), bt.getvalue().strip()
    return out


# --------------------------------------------------------------------------- #
# Harness: baseline archive extraction, isolated workers, judge, CLI modes
# --------------------------------------------------------------------------- #


def _extract_baseline(scratch: Path) -> Path:
    raw = subprocess.run(
        ["git", "archive", "--format=tar", BASELINE_COMMIT, "src/numereng"],
        cwd=REPO,
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        tar.extractall(scratch / "baseline", filter="data")
    return scratch / "baseline/src"


def _spawn(
    src_root: Path,
    specs_file: Path,
    numba_dir: Path,
    scratch: Path,
    *,
    crash: bool = False,
    profile: bool = False,
) -> dict[str, dict[str, Any]]:
    out_file = scratch / "out.json"
    blob_dir = scratch / "blobs"
    numba_dir.mkdir(parents=True, exist_ok=True)
    blob_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(
        {
            "PYTHONPATH": str(src_root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "NUMBA_CACHE_DIR": str(numba_dir),
        }
    )
    for v in THREAD_VARS:
        env.setdefault(v, "1")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        str(specs_file),
        str(src_root),
        str(out_file),
        str(blob_dir),
    ]
    cmd += (["--_crash"] if crash else []) + (["--_profile"] if profile else [])
    proc = subprocess.run(cmd, cwd=scratch, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_file.is_file():
        raise RuntimeError(f"worker failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
    return json.loads(out_file.read_text(encoding="utf-8"))


def _verify_bh_prod_orthogonality(blob_meta: dict[str, Any], sp: dict[str, Any], path: str, errs: list[str]) -> None:
    """Verify exact per-date orthogonality (b^T r == 0, 1^T r == 0) in the parent without inflating worker RSS."""
    tbl = pa_feather.read_table(blob_meta["blob_path"])
    cols = blob_meta["cols"]
    d_arr = tbl.column(f"__c_{cols.index('date')}").to_pandas().astype(str).to_numpy()
    t_arr = tbl.column(f"__c_{cols.index('numerai_ticker')}").to_pandas().astype(str).to_numpy()
    r1 = (
        tbl.column(f"__c_{cols.index('prediction')}").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64)
    )
    b_all = pd.concat(
        [pd.read_parquet(p, columns=["date", "numerai_ticker", BENCH_COL]) for p in sp["bpaths"]], ignore_index=True
    )
    b_map = b_all.set_index(["date", "numerai_ticker"])[BENCH_COL]
    b_aligned = b_map.loc[pd.MultiIndex.from_arrays([d_arr, t_arr])].to_numpy(dtype=np.float64)
    codes, _ = pd.factorize(d_arr, sort=False)
    ortho_b = float(np.max(np.abs(np.bincount(codes, weights=b_aligned * r1))))
    ortho_1 = float(np.max(np.abs(np.bincount(codes, weights=r1))))
    if ortho_b >= 1e-10:
        errs.append(f"{path}.ortho_b: zero-id violated {ortho_b!r}")
    if ortho_1 >= 1e-10:
        errs.append(f"{path}.ortho_1: zero-id violated {ortho_1!r}")


def _judge(ref: dict[str, Any], cand: dict[str, Any], wl: str, specs: list[dict[str, Any]] | None = None) -> list[str]:
    errs: list[str] = []
    if len(ref["calls"]) != len(cand["calls"]):
        return [f"call count mismatch {len(ref['calls'])} != {len(cand['calls'])}"]
    for rc, cc in zip(ref["calls"], cand["calls"], strict=True):
        idx = rc["call_idx"]
        for side, dt in (("ref", rc["elapsed_s"]), ("cand", cc["elapsed_s"])):
            if not (isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0.0):
                errs.append(f"call[{idx}].{side}.elapsed_s invalid: {dt!r}")
        if wl.endswith("_err") and rc["payload"].get("error") is None:
            errs.append(f"call[{idx}]: error workload ref did not raise")
        if rc["payload"].get("in_mutated") or cc["payload"].get("in_mutated"):
            errs.append(f"call[{idx}]: input dataframe mutated in memory")
        for zk, zv in rc["payload"].get("zero_ids", {}).items():
            if not (isinstance(zv, (int, float)) and abs(zv) < 1e-10):
                errs.append(f"call[{idx}].ref.zero_ids.{zk} not zero: {zv!r}")
        if wl == "fn_edge":
            span_d = rc["payload"].get("span_raw")
            if isinstance(span_d, dict) and "cols" in span_d and "prediction" in span_d["cols"]:
                p_col = span_d["cols"].index("prediction")
                for r_idx, row in enumerate(span_d["rows"]):
                    v = row[p_col]
                    if not (isinstance(v, (int, float)) and abs(v) < 1e-10):
                        errs.append(f"call[{idx}].ref.span_raw[{r_idx}] not zero: {v!r}")
                        break
        elif wl == "bench_hist_edge" and specs is not None:
            bh_span_d = rc["payload"].get("bh_span")
            const_date = specs[idx].get("const_date")
            if isinstance(bh_span_d, dict) and "cols" in bh_span_d:
                d_col = bh_span_d["cols"].index("date")
                p_col = bh_span_d["cols"].index("prediction")
                const_vals: list[float] = []
                for r_idx, row in enumerate(bh_span_d["rows"]):
                    v = row[p_col]
                    if row[d_col] == const_date:
                        if isinstance(v, (int, float)):
                            const_vals.append(abs(float(v)))
                    elif not (isinstance(v, (int, float)) and abs(v) < 1e-10):
                        errs.append(f"call[{idx}].ref.bh_span[{r_idx}] non-const date not zero: {v!r}")
                        break
                if const_date is not None and (not const_vals or max(const_vals) <= 0.1):
                    errs.append(f"call[{idx}].ref.bh_span const_date={const_date!r} missing nonzero residuals")
        elif wl == "fn_prod_llc":
            rmeta = rc["payload"].get("meta", {})
            if rmeta.get("compressions") != ["ZSTD"]:
                errs.append(f"call[{idx}].ref.meta.compressions invalid: {rmeta.get('compressions')!r}")
            for key in ("source_rel", "neutralizer_rel", "output_rel"):
                if not str(rmeta.get(key, "")).startswith(f"c{idx}/"):
                    errs.append(f"call[{idx}].ref.meta.{key} missing repeat token c{idx}/: {rmeta.get(key)!r}")
        _compare(rc["payload"], cc["payload"], f"call[{idx}]", errs)
        if not errs and wl == "bench_hist_prod_llc" and specs is not None:
            _verify_bh_prod_orthogonality(cc["payload"]["output"], specs[idx], f"call[{idx}]", errs)
    return errs


def _run_suite(workloads: tuple[str, ...], repeats: int) -> int:
    light = tuple(w for w in workloads if w not in PROD_WORKLOADS)
    groups = ([light] if light else []) + [(w,) for w in workloads if w in PROD_WORKLOADS]
    with tempfile.TemporaryDirectory(prefix="fn-bench-") as td:
        scratch, base_src, cand_src, failures = Path(td), _extract_baseline(Path(td)), REPO / "src", []
        nb_ref, nb_cand = scratch / "nb_ref", scratch / "nb_cand"
        print(f"Baseline: {BASELINE_COMMIT[:12]} | repeats={repeats} (1 cold + {repeats} warm per workload)")
        print(
            f"{'workload':<20} {'ref_cold':>8} {'cnd_cold':>8}"
            f" {'ref_med':>8} {'cnd_med':>8} {'speedup':>7} {'rssMiB':>7} parity"
        )
        for g_idx, group in enumerate(groups):
            in_dir = scratch / f"in_g{g_idx}"
            sfile = scratch / f"specs_g{g_idx}.json"
            group_specs = {w: _prepare_inputs(w, repeats, in_dir / w) for w in group}
            sfile.write_text(json.dumps(group_specs), encoding="utf-8")
            before = _inventory(in_dir)
            w_r, w_c = scratch / f"r_g{g_idx}", scratch / f"c_g{g_idx}"
            w_r.mkdir(), w_c.mkdir()
            if g_idx % 2 == 0:
                refs, cands = _spawn(base_src, sfile, nb_ref, w_r), _spawn(cand_src, sfile, nb_cand, w_c)
            else:
                cands, refs = _spawn(cand_src, sfile, nb_cand, w_c), _spawn(base_src, sfile, nb_ref, w_r)
            mutated = _inventory(in_dir) != before
            for wl in group:
                ref, cand = refs[wl], cands[wl]
                errs = _judge(ref, cand, wl, group_specs[wl]) + (["input_mutated"] if mutated else [])
                rc, cc = ref["calls"][0]["elapsed_s"], cand["calls"][0]["elapsed_s"]
                rm = statistics.median(c["elapsed_s"] for c in ref["calls"][1:])
                cm = statistics.median(c["elapsed_s"] for c in cand["calls"][1:])
                tag = "PASS" if not errs else f"FAIL ({errs[0]})"
                print(
                    f"{wl:<20} {rc:7.3f}s {cc:7.3f}s {rm:7.3f}s {cm:7.3f}s {rm / cm:6.2f}x {cand['rss_mib']:7.1f} {tag}"
                )
                if errs:
                    failures.append(f"{wl}: {'; '.join(errs)}")
        print("VERDICT: PASS" if not failures else "VERDICT: FAIL\n  - " + "\n  - ".join(failures))
        return 0 if not failures else 1


def _mutate_blob_col(blob_meta: dict[str, Any], scratch: Path, tag: str, col_idx: int, fn: Any) -> None:
    tbl = pa_feather.read_table(blob_meta["blob_path"])
    col_name = f"__c_{col_idx}"
    arr = tbl.column(col_name).combine_chunks().to_numpy(zero_copy_only=False).copy()
    fn(arr)
    idx = tbl.schema.get_field_index(col_name)
    mut_tbl = tbl.set_column(idx, col_name, pa.array(arr))
    out_p = scratch / f"mut_{tag}.feather"
    pa_feather.write_feather(mut_tbl, out_p, compression="uncompressed")
    blob_meta["blob_path"] = str(out_p)


def _run_self_check() -> int:
    with tempfile.TemporaryDirectory(prefix="fn-selfcheck-") as td:
        scratch, base_src, cand_src = Path(td), _extract_baseline(Path(td)), REPO / "src"
        sfile = scratch / "specs.json"
        batch: dict[str, list[dict[str, Any]]] = {
            wl: _prepare_inputs(wl, 2, scratch / f"in/{wl}")
            for wl in ("fn_edge", "fn_err", "bench_hist_edge", "bench_hist_err")
        }
        # Lightweight prod_llc contract fixtures covering full Arrow blob + NeutralizationResult paths.
        batch["fn_prod_llc"] = [
            _build_fn_dataset(scratch / f"in/fn_prod_llc/c{i}", 90_000 + i, 2, 40, 8, extra_unused_neuts=4)
            for i in range(2)
        ]
        batch["bench_hist_prod_llc"] = [
            _build_bench_hist_dataset(scratch / f"in/bench_hist_prod_llc/c{i}", 95_000 + i, 4, 40) for i in range(2)
        ]
        sfile.write_text(json.dumps(batch), encoding="utf-8")
        (scratch / "r").mkdir(), (scratch / "c").mkdir()
        refs = _spawn(base_src, sfile, scratch / "nb_r", scratch / "r")
        cands = _spawn(cand_src, sfile, scratch / "nb_c", scratch / "c")
        e_all = [f"{wl}: {err}" for wl in batch for err in _judge(refs[wl], cands[wl], wl, batch[wl])]
        checks: list[tuple[str, bool, str]] = [("clean_control", not e_all, "ok" if not e_all else e_all[0])]

        try:
            (scratch / "crash").mkdir()
            _spawn(cand_src, sfile, scratch / "nb_c", scratch / "crash", crash=True)
            checks.append(("crash_rejected", False, "unexpectedly succeeded"))
        except RuntimeError as exc:
            checks.append(("crash_rejected", True, str(exc).splitlines()[-1]))

        # Direct _canon check: object vs string index dtype and column-axis name must diverge.
        df_obj = pd.DataFrame({"a": [1.0]}, index=pd.Index(["x"], dtype="object", name="era"))
        df_str = pd.DataFrame({"a": [1.0]}, index=pd.Index(["x"], dtype="string", name="era"))
        dt_errs: list[str] = []
        _compare(_canon(df_obj), _canon(df_str), "df", dt_errs)
        checks.append(("canon_ix_dtype_rejected", bool(dt_errs), dt_errs[0] if dt_errs else "NOT REJECTED"))

        def _pred_col(df_dict: dict[str, Any]) -> int:
            return df_dict["cols"].index("prediction")

        # Write a real index=True Parquet file so stray physical `__index_level_0__` detection is proven end-to-end.
        stray_idx_pq = scratch / "stray_idx.parquet"
        pd.read_parquet(batch["fn_prod_llc"][0]["ppath"]).to_parquet(stray_idx_pq, index=True, compression="zstd")
        stray_schema = _inspect_parquet_physical(stray_idx_pq)["physical_schema"]
        if not any(name == "__index_level_0__" for name, _ in stray_schema):
            raise RuntimeError("expected __index_level_0__ in index=True parquet fixture")

        bh_const_date = batch["bench_hist_edge"][0]["const_date"]

        def _zero_bh_span_const_date(c: dict[str, Any]) -> None:
            bh_span_d = c["calls"][0]["payload"]["bh_span"]
            d_col = bh_span_d["cols"].index("date")
            p_col = bh_span_d["cols"].index("prediction")
            changed = 0
            for row in bh_span_d["rows"]:
                if row[d_col] == bh_const_date:
                    row[p_col] = 0.0
                    changed += 1
            if changed == 0:
                raise RuntimeError(f"no bh_span rows matched const_date={bh_const_date!r}")

        muts: list[tuple[str, str, Any]] = [
            (
                "wrong_float",
                "fn_edge",
                lambda c: c["calls"][0]["payload"]["e_p5_r"]["rows"][0].__setitem__(
                    _pred_col(c["calls"][0]["payload"]["e_p5_r"]),
                    c["calls"][0]["payload"]["e_p5_r"]["rows"][0][_pred_col(c["calls"][0]["payload"]["e_p5_r"])] + 5e-5,
                ),
            ),
            (
                "prod_fn_mid_row_drift",
                "fn_prod_llc",
                lambda c: _mutate_blob_col(
                    c["calls"][0]["payload"]["output"],
                    scratch,
                    "fn_mid",
                    _pred_col(c["calls"][0]["payload"]["output"]),
                    lambda a: a.__setitem__(len(a) // 2, a[len(a) // 2] + 5e-5),
                ),
            ),
            (
                "prod_bh_mid_row_drift",
                "bench_hist_prod_llc",
                lambda c: _mutate_blob_col(
                    c["calls"][0]["payload"]["output"],
                    scratch,
                    "bh_mid",
                    _pred_col(c["calls"][0]["payload"]["output"]),
                    lambda a: a.__setitem__(len(a) // 2, a[len(a) // 2] + 5e-5),
                ),
            ),
            (
                "zero_id_drift",
                "fn_edge",
                lambda c: c["calls"][0]["payload"]["zero_ids"].__setitem__("era_ortho_x", 1e-8),
            ),
            (
                "bh_zero_id_drift",
                "bench_hist_edge",
                lambda c: c["calls"][0]["payload"]["zero_ids"].__setitem__("ortho_b", 1e-8),
            ),
            (
                "sign_flip",
                "bench_hist_edge",
                lambda c: c["calls"][0]["payload"]["bh1"]["rows"][0].__setitem__(
                    _pred_col(c["calls"][0]["payload"]["bh1"]),
                    -c["calls"][0]["payload"]["bh1"]["rows"][0][_pred_col(c["calls"][0]["payload"]["bh1"])],
                ),
            ),
            (
                "row_swap",
                "fn_edge",
                lambda c: c["calls"][0]["payload"]["e_p1_raw"]["rows"].__setitem__(
                    slice(0, 2), c["calls"][0]["payload"]["e_p1_raw"]["rows"][1::-1]
                ),
            ),
            (
                "index_dtype",
                "fn_edge",
                lambda c: c["calls"][0]["payload"]["e_p1_raw"].__setitem__("ix_dt", "object"),
            ),
            (
                "col_axis_name",
                "bench_hist_edge",
                lambda c: c["calls"][0]["payload"]["bh1"].__setitem__("col_name", "field"),
            ),
            (
                "blob_nan_drift",
                "fn_prod_llc",
                lambda c: _mutate_blob_col(
                    c["calls"][0]["payload"]["output"],
                    scratch,
                    "fn_nan",
                    _pred_col(c["calls"][0]["payload"]["output"]),
                    lambda a: a.__setitem__(3, np.nan),
                ),
            ),
            ("in_mutated_flag", "fn_edge", lambda c: c["calls"][0]["payload"].__setitem__("in_mutated", True)),
            (
                "blob_dtype_drift",
                "fn_prod_llc",
                lambda c: c["calls"][0]["payload"]["output"]["dt"].__setitem__(0, "string"),
            ),
            (
                "meta_path_drift",
                "fn_prod_llc",
                lambda c: c["calls"][0]["payload"]["meta"].__setitem__("output_rel", "c0/wrong.parquet"),
            ),
            (
                "stale_repeat_source_path",
                "fn_prod_llc",
                lambda c: c["calls"][1]["payload"]["meta"].__setitem__(
                    "source_rel", c["calls"][0]["payload"]["meta"]["source_rel"]
                ),
            ),
            (
                "stray_parquet_index_col",
                "fn_prod_llc",
                lambda c: c["calls"][0]["payload"]["meta"].__setitem__("physical_schema", stray_schema),
            ),
            (
                "parquet_col_codec_drift",
                "fn_prod_llc",
                lambda c: c["calls"][0]["payload"]["meta"]["compressions"].append("SNAPPY"),
            ),
            (
                "span_raw_zero_id_drift",
                "fn_edge",
                lambda c: c["calls"][0]["payload"]["span_raw"]["rows"][0].__setitem__(
                    _pred_col(c["calls"][0]["payload"]["span_raw"]),
                    c["calls"][0]["payload"]["span_raw"]["rows"][0][_pred_col(c["calls"][0]["payload"]["span_raw"])]
                    + 1e-8,
                ),
            ),
            (
                "bh_span_const_date_zeroed",
                "bench_hist_edge",
                _zero_bh_span_const_date,
            ),
            ("wrong_fn_error", "fn_err", lambda c: c["calls"][0]["payload"]["error"].__setitem__("message", "bad")),
            (
                "wrong_bh_error",
                "bench_hist_err",
                lambda c: c["calls"][0]["payload"]["error"].__setitem__("type", "RuntimeError"),
            ),
            (
                "wrong_middle_call",
                "fn_edge",
                lambda c: c["calls"][1]["payload"]["e_p1_raw"]["rows"][0].__setitem__(
                    _pred_col(c["calls"][1]["payload"]["e_p1_raw"]),
                    c["calls"][1]["payload"]["e_p1_raw"]["rows"][0][_pred_col(c["calls"][1]["payload"]["e_p1_raw"])]
                    + 5e-5,
                ),
            ),
        ]
        for name, wl, mutate in muts:
            bad = copy.deepcopy(cands[wl])
            mutate(bad)
            errs = _judge(refs[wl], bad, wl, batch[wl])
            checks.append((f"{name}_rejected", bool(errs), errs[0] if errs else "NOT REJECTED"))

        for name, ok, detail in checks:
            print(f"  [{'ok' if ok else 'FAIL'}] {name:<36} -> {detail[:80]}")
        passed = sum(ok for _, ok, _ in checks)
        print(f"SELF-CHECK: {'PASS' if passed == len(checks) else 'FAIL'} ({passed}/{len(checks)})")
        return 0 if passed == len(checks) else 1


def _run_profile(workloads: tuple[str, ...]) -> int:
    with tempfile.TemporaryDirectory(prefix="fn-profile-") as td:
        root, nb = Path(td), Path(td) / "nb"
        for wl in workloads:
            sfile = root / f"s_{wl}.json"
            # Call 0 warms caches; cProfile profiles call 1 (distinct seed + 1) for clean steady-state hotspots.
            sfile.write_text(json.dumps({wl: _prepare_inputs(wl, 1, root / f"in_{wl}")}), encoding="utf-8")
            wdir = root / wl
            wdir.mkdir()
            res = _spawn(REPO / "src", sfile, nb, wdir, profile=True)[wl]
            cold_s, warm_s, rss = res["calls"][0]["elapsed_s"], res["calls"][1]["elapsed_s"], res["rss_mib"]
            print(f"\n=== PROFILE {wl} | cold_s={cold_s:.3f}s | warm_s={warm_s:.3f}s | peak_rss={rss:.1f} MiB ===")
            print("-- Top cumulative time --\n" + res.get("profile_cum", ""))
            print("-- Top self time --\n" + res.get("profile_tot", ""))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Feature-neutralization verification & performance scoreboard")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--workloads", type=str, default="")
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--_worker", nargs=4, metavar=("SPECS", "SRC_ROOT", "OUT", "BLOB_DIR"))
    p.add_argument("--_crash", action="store_true")
    p.add_argument("--_profile", action="store_true")
    args = p.parse_args()
    if args._worker:
        specs_s, src_root_s, out_s, blob_s = args._worker
        if args._crash:
            raise RuntimeError("injected_crash")
        expected = Path(src_root_s).resolve()
        sys.path.insert(0, str(expected))
        import numereng

        if Path(numereng.__file__).resolve().parents[1] != expected:
            raise RuntimeError(f"import root mismatch: {numereng.__file__} vs {expected}")
        batch: dict[str, list[dict[str, Any]]] = json.loads(Path(specs_s).read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="w-fn-") as td:
            results = {
                wl: _run_one(wl, specs, Path(td) / wl, Path(blob_s), profile=args._profile)
                for wl, specs in batch.items()
            }
        Path(out_s).write_text(json.dumps(results), encoding="utf-8")
        return 0
    if args.self_check:
        return _run_self_check()
    if args.repeats < 1:
        raise SystemExit("repeats must be >= 1")
    sel = tuple(w.strip() for w in args.workloads.split(",") if w.strip()) if args.workloads else None
    if sel and (bad := [w for w in sel if w not in ALL_WORKLOADS]):
        raise SystemExit(f"unknown workloads: {', '.join(bad)}")
    return _run_profile(sel or PROD_WORKLOADS) if args.profile else _run_suite(sel or ALL_WORKLOADS, args.repeats)


if __name__ == "__main__":
    raise SystemExit(main())
