"""Lean scoring scoreboard: parity-verified cold/warm timing, peak RSS, --self-check, and --profile.

Covers canonical (`metrics.py`, `_fastops.py`, `service.py`) and Unity (`unity.py`, `unity_artifacts.py`,
`dated.py`, `exact_*.py`) scoring vs `BASELINE_COMMIT` extracted via `git archive`.
Every cold and warm repeat uses distinct `seed + i` sources and predictions (zero cross-call
memoization) with lossless output parity checked outside the timer.

USAGE:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python tests/bench/scoring/bench.py --self-check
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python tests/bench/scoring/bench.py --repeats 5
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python tests/bench/scoring/bench.py --profile
"""

from __future__ import annotations

import argparse
import copy
import cProfile
import dataclasses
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
import pyarrow.parquet as pq

BASELINE_COMMIT = "e937e1fb2a38668a674e8a2f660aab352217a1b7"
REPO = Path(__file__).resolve().parents[3]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
ALL_WORKLOADS = ("unity_edge", "unity_err", "classic_edge", "classic_err", "unity_prod_llc", "classic_prod_llc")
PROD_WORKLOADS = ("unity_prod_llc", "classic_prod_llc")
N_NEUT, JUP60, BENCH_U, META_COL = 300, "target_jupiter_60", "lgbm_jupiter_60", "numerai_meta_model"
NEUT_COLS = tuple(f"neutralizer_column_{i}" for i in range(N_NEUT))


class _LocalClient:
    def download_dataset(self, filename: str, *, dest_path: str | None = None, round_num: int | None = None) -> str:
        raise AssertionError(f"unexpected download_dataset({filename!r})")


def _rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _write_pq(path: Path, cols: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({k: pa.array(v) for k, v in cols.items()}), path, compression="snappy")


def _build_unity(
    root: Path,
    seed: int,
    n_dates: int,
    rows: int,
    lead: int,
    rank: int | None,
    skip_b: int | None,
    *,
    ties: bool = False,
    f32: bool = False,
    folds: int = 0,
    self_meta: bool = False,
) -> dict[str, Any]:
    rng, vroot, total = np.random.default_rng(seed), root / "datasets/v6.0", lead + n_dates
    dates = [(pd.Timestamp("2024-01-05") + pd.Timedelta(weeks=k)).strftime("%Y-%m-%d") for k in range(total)]
    core = np.array([f"C{k:05d}" for k in range(int(rows * 0.95))], dtype=object)
    pool = np.array([f"R{k:05d}" for k in range(rows)], dtype=object)
    splits: dict[str, dict[str, list[Any]]] = {}
    meta_p, pred_p = [], []
    for idx, date in enumerate(dates):
        tks = np.sort(np.concatenate([core, rng.choice(pool, size=rows - len(core), replace=False)]))
        split = "validation" if idx >= lead + n_dates // 2 else "train"
        sp = splits.setdefault(split, {"t": [], "n": [], "b": []})
        if rank is None:
            f = rng.standard_normal((16, rows), dtype=np.float32)
            l_ = rng.standard_normal((N_NEUT, 16), dtype=np.float32) * np.float32(0.4)
            neut = (l_ @ f + rng.standard_normal((N_NEUT, rows), dtype=np.float32)) * np.float32(0.03)
        else:
            base = rng.standard_normal((rank, rows), dtype=np.float32) * np.float32(0.03)
            neut = base[np.arange(N_NEUT) % rank]
        sig = rng.standard_normal(rows, dtype=np.float32)
        exp = neut[:6].sum(axis=0) * np.float32(2.5)
        raw_y = np.float32(0.3) * sig + exp + rng.standard_normal(rows, dtype=np.float32)
        order = np.empty(rows, dtype=np.int64)
        order[np.argsort(raw_y, kind="mergesort")] = np.arange(rows)
        y = ((order * 5 // rows) / 4.0).astype(np.float32)
        if rank is not None and idx == lead + 1:
            y[:12] = np.nan
        d_arr, dt_arr = np.full(rows, date, dtype=object), np.full(rows, split, dtype=object)
        # Independently permute within-date ticker order across every source file so positional joins fail.
        o_t, o_n = rng.permutation(rows), rng.permutation(rows)
        sp["t"].append({"date": d_arr, "numerai_ticker": tks[o_t], "data_type": dt_arr, JUP60: y[o_t]})
        sp["n"].append((d_arr, tks[o_n], neut[:, o_n]))
        if idx != skip_b:
            o_b = rng.permutation(rows)
            b = np.float32(0.5) * sig + np.float32(0.4) * exp + rng.standard_normal(rows, dtype=np.float32)
            sp["b"].append({"date": d_arr, "numerai_ticker": tks[o_b], BENCH_U: b[o_b]})
        if idx >= lead:
            pv = (np.round(rng.normal(size=rows), 1) if ties else rng.normal(size=rows)).astype(
                np.float32 if f32 else np.float64
            )
            o_p = rng.permutation(rows)
            part: dict[str, np.ndarray] = {"date": d_arr, "numerai_ticker": tks[o_p], "prediction": pv[o_p]}
            if folds:
                part["cv_fold"] = np.full(rows, (idx - lead) % folds, dtype=np.int64)
            pred_p.append(part)
            mv = pv.astype(np.float32) if self_meta else np.float32(0.4) * sig + rng.standard_normal(rows, np.float32)
            o_m = rng.permutation(rows)
            meta_p.append({"date": d_arr, "numerai_ticker": tks[o_m], META_COL: mv[o_m]})
    for split, sp in splits.items():
        _write_pq(vroot / f"{split}.parquet", {k: np.concatenate([p[k] for p in sp["t"]]) for k in sp["t"][0]})
        nmat = np.concatenate([x[2] for x in sp["n"]], axis=1)
        nd = np.concatenate([x[0] for x in sp["n"]])
        nt = np.concatenate([x[1] for x in sp["n"]])
        _write_pq(
            vroot / f"{split}_neutralizer.parquet",
            {"date": nd, "numerai_ticker": nt, **{c: nmat[j] for j, c in enumerate(NEUT_COLS)}},
        )
        if sp["b"]:
            _write_pq(
                vroot / f"{split}_benchmark_models.parquet",
                {k: np.concatenate([p[k] for p in sp["b"]]) for k in sp["b"][0]},
            )
    ppath, mpath = root / "preds.parquet", root / "meta_model.parquet"
    _write_pq(ppath, {k: np.concatenate([p[k] for p in pred_p]) for k in pred_p[0]})
    _write_pq(mpath, {k: np.concatenate([p[k] for p in meta_p]) for k in meta_p[0]})
    return {"ppath": str(ppath), "droot": str(root / "datasets"), "mpath": str(mpath), "d0": dates[lead]}


def _build_classic(
    root: Path,
    seed: int,
    n_eras: int,
    rows: int,
    n_feat: int,
    rank_def: bool,
    *,
    ties: bool = False,
    disjoint_target_nans: bool = False,
) -> dict[str, Any]:
    rng, droot, total = np.random.default_rng(seed), root / "datasets", n_eras * rows
    vdir = droot / "v5.2"
    vdir.mkdir(parents=True, exist_ok=True)
    fcols = [f"feature_{j}" for j in range(n_feat)]
    eras = np.repeat([f"{e + 1:04d}" for e in range(n_eras)], rows)
    ids = np.array([f"id_{k:06d}" for k in range(total)], dtype=object)
    fmat = rng.standard_normal((n_feat, total), dtype=np.float32)
    if rank_def and n_feat >= 4:
        fmat[-2], fmat[-1] = fmat[0] * np.float32(1.5) - np.float32(0.5) * fmat[1], np.float32(1.0)
    sig = fmat[0].astype(np.float64) * 0.25 + rng.normal(size=total)
    t_nat = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=total).astype(np.float32)
    t_end = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=total).astype(np.float32)
    if disjoint_target_nans and n_eras >= 2 and rows >= 20:
        # Distinct same-size NaN masks on era 0002 so count-keyed FNC cache reuse fails parity.
        t_nat[rows : rows + 8] = np.nan
        t_end[2 * rows - 8 : 2 * rows] = np.nan
    bench = (0.4 * sig + rng.normal(size=total)).astype(np.float64)
    meta = (0.3 * sig + 0.5 * bench + rng.normal(size=total)).astype(np.float64)
    pred = np.round(rng.normal(size=total), 1) if ties else rng.normal(size=total)
    train_p, bpath, mpath, ppath = (
        vdir / "train.parquet",
        root / "bench.parquet",
        root / "meta.parquet",
        root / "preds.parquet",
    )
    # Independently permute row order across every source parquet file so positional joins fail.
    o_tr, o_b, o_m, o_p = (
        rng.permutation(total),
        rng.permutation(total),
        rng.permutation(total),
        rng.permutation(total),
    )
    fmat_tr = fmat[:, o_tr]
    _write_pq(
        train_p,
        {
            "id": ids[o_tr],
            "era": eras[o_tr],
            "data_type": np.full(total, "train", dtype=object),
            "target": t_nat[o_tr],
            "target_ender_20": t_end[o_tr],
            **{c: fmat_tr[j] for j, c in enumerate(fcols)},
        },
    )
    (vdir / "features.json").write_text(json.dumps({"feature_sets": {"small": fcols, "fncv3_features": fcols}}))
    _write_pq(bpath, {"id": ids[o_b], "era": eras[o_b], "v52_lgbm_ender20": bench[o_b]})
    _write_pq(mpath, {"id": ids[o_m], "era": eras[o_m], META_COL: meta[o_m]})
    folds = np.repeat(np.arange(n_eras) % 4, rows)
    _write_pq(
        ppath,
        {
            "id": ids[o_p],
            "era": eras[o_p],
            "cv_fold": folds[o_p],
            "target": t_nat[o_p],
            "prediction": pred[o_p],
        },
    )
    return {
        "ppath": str(ppath),
        "droot": str(droot),
        "train": str(train_p),
        "bpath": str(bpath),
        "mpath": str(mpath),
        "fcols": fcols,
    }


def _prepare_inputs(wl: str, repeats: int, in_dir: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i in range(1 + repeats):
        seed, cdir = 10_000 + ALL_WORKLOADS.index(wl) * 1000 + i, in_dir / f"c{i}"
        if wl == "unity_edge":
            specs.append(_build_unity(cdir, seed, 2, 320, 1, 25, 2, ties=True, f32=True, self_meta=True))
        elif wl == "unity_prod_llc":
            # 3 scored dates x 5,000 rows x 300 neutralizers = 36.0 MB f64 (> L3), distinct per repeat.
            specs.append(_build_unity(cdir, seed, 3, 5000, 0, None, None, folds=2))
        elif wl == "unity_err":
            sp = _build_unity(cdir, seed, 2, 320, 0, 20, None)
            df = pd.read_parquet(sp["ppath"])
            if i == 0:
                df.loc[0, "prediction"] = np.nan
            else:
                npq = Path(sp["droot"]) / "v6.0/train_neutralizer.parquet"
                neut, mask = pd.read_parquet(npq), df["date"] == sp["d0"]
                n_mask = neut["date"] == sp["d0"]
                # Align exact-span indicator by numerai_ticker (files have independent row permutations).
                d0_tickers = sorted(df.loc[mask, "numerai_ticker"].tolist())
                ind_map = {t: float(k % 2) for k, t in enumerate(d0_tickers)}
                neut.loc[n_mask, list(NEUT_COLS)] = 0.0
                neut.loc[n_mask, "neutralizer_column_0"] = (
                    neut.loc[n_mask, "numerai_ticker"].map(ind_map).astype(np.float32)
                )
                neut.to_parquet(npq, index=False)
                df.loc[mask, "prediction"] = df.loc[mask, "numerai_ticker"].map(ind_map).astype(np.float64)
            df.to_parquet(sp["ppath"], index=False)
            specs.append(sp)
        elif wl == "classic_edge":
            specs.append(_build_classic(cdir, seed, 4, 60, 8, True, ties=True, disjoint_target_nans=True))
        elif wl == "classic_prod_llc":
            # 5 eras x 5,000 rows x 150 features = 30.0 MB f64 matrix (>60 MB active > L3), distinct per repeat.
            specs.append(_build_classic(cdir, seed, 5, 5000, 150, False))
        elif wl == "classic_err":
            sp = _build_classic(cdir, seed, 2, 20, 4, False)
            if i == 0:
                pd.DataFrame({"id": ["a"], "era": ["0001"], "target": [0.5]}).to_parquet(sp["ppath"], index=False)
            sp["stale"] = i > 0
            specs.append(sp)
    return specs


def _inventory(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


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


def _req(sp: dict[str, Any], unity: bool, stage: Any = "all", ef: Any = None):
    from numereng.features.scoring.models import BenchmarkSource, RunScoringRequest

    droot = Path(sp["droot"])
    bpath = droot / "v6.0/validation_benchmark_models.parquet" if unity else Path(sp["bpath"])
    bcol, bname = (BENCH_U, BENCH_U) if unity else ("v52_lgbm_ender20", "active_benchmark")
    tcol = JUP60 if unity else "target"
    return RunScoringRequest(
        run_id="bench",
        config_hash="h",
        seed=1,
        predictions_path=Path(sp["ppath"]),
        pred_cols=("prediction",),
        target_col=tcol,
        scoring_target_cols=(tcol,),
        data_version="v6.0" if unity else "v5.2",
        dataset_variant="non_downsampled",
        feature_set="all" if unity else "small",
        feature_source_paths=None if unity else (Path(sp["train"]),),
        dataset_scope="train_plus_validation",
        benchmark_source=BenchmarkSource("path", bname, bpath, bcol),
        meta_model_col=META_COL,
        meta_model_data_path=Path(sp["mpath"]),
        era_col="date" if unity else "era",
        id_col="numerai_ticker" if unity else "id",
        data_root=droot,
        stage=stage,
        era_filter=ef,
    )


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


def _run_one(wl: str, specs: list[dict[str, Any]], out_root: Path, *, profile: bool) -> dict[str, Any]:
    from numereng.features.holdout import EraFilter
    from numereng.features.scoring import metrics
    from numereng.features.scoring.artifacts import persist_scoring_artifacts
    from numereng.features.scoring.service import run_scoring
    from numereng.features.scoring.unity import score_unity_predictions
    from numereng.features.scoring.unity_artifacts import run_unity_scoring

    client, prof, calls = _LocalClient(), (cProfile.Profile() if profile else None), []
    for i, sp in enumerate(specs):
        odir = out_root / f"o{i}"
        sdir = odir / "artifacts/scoring"
        call_prof = prof if (prof is not None and i == len(specs) - 1) else None
        if wl == "unity_edge":
            (summ, prov, ser), dt = _timed(
                call_prof,
                lambda: score_unity_predictions(
                    predictions_path=Path(sp["ppath"]),
                    pred_cols=["prediction"],
                    data_root=Path(sp["droot"]),
                    meta_model_path=Path(sp["mpath"]),
                ),
            )
            payload = _canon({"summaries": summ, "series": ser, "prov": prov})
        elif wl in PROD_WORKLOADS:
            is_u = wl == "unity_prod_llc"
            req = _req(sp, is_u)

            def _prod():
                r = run_unity_scoring(request=req) if is_u else run_scoring(request=req, client=client)
                return r, persist_scoring_artifacts(
                    r.artifacts, scoring_dir=sdir, output_dir=odir, selected_stage="all"
                )

            (res, pers), dt = _timed(call_prof, _prod)
            stages = {
                k: pd.read_parquet(p) for k, p in {**pers.series_paths, **pers.chart_paths, **pers.stage_paths}.items()
            }
            payload = _canon(
                {
                    "summaries": res.summaries,
                    "policy": dataclasses.asdict(res.policy),
                    "requested_stage": res.requested_stage,
                    "refreshed": list(res.refreshed_stages),
                    "artifacts": {
                        "series_frames": res.artifacts.series_frames,
                        "stage_frames": res.artifacts.stage_frames,
                        "manifest": res.artifacts.manifest,
                    },
                    "persisted_paths": {
                        "scoring_dir": str(pers.scoring_dir.relative_to(odir)),
                        "manifest_path": str(pers.manifest_path.relative_to(odir)),
                        "manifest_relative": str(pers.manifest_relative),
                        "series_paths": {k: str(p.relative_to(odir)) for k, p in pers.series_paths.items()},
                        "series_relatives": {k: str(p) for k, p in pers.series_relatives.items()},
                        "chart_paths": {k: str(p.relative_to(odir)) for k, p in pers.chart_paths.items()},
                        "chart_relatives": {k: str(p) for k, p in pers.chart_relatives.items()},
                        "stage_paths": {k: str(p.relative_to(odir)) for k, p in pers.stage_paths.items()},
                        "stage_relatives": {k: str(p) for k, p in pers.stage_relatives.items()},
                    },
                    "stages": stages,
                    "manifest": json.loads(pers.manifest_path.read_text(encoding="utf-8")),
                    "prov": res.score_provenance,
                }
            )
        elif wl == "unity_err":
            payload, dt = _capture_err(
                lambda: score_unity_predictions(
                    predictions_path=Path(sp["ppath"]),
                    pred_cols=["prediction"],
                    data_root=Path(sp["droot"]),
                    meta_model_path=Path(sp["mpath"]),
                )
            )
        elif wl == "classic_edge":
            frame = pd.read_parquet(sp["train"]).merge(pd.read_parquet(sp["ppath"])[["id", "prediction"]], on="id")
            frame = frame.merge(pd.read_parquet(sp["bpath"]).reset_index()[["id", "v52_lgbm_ender20"]], on="id")
            frame = frame.merge(pd.read_parquet(sp["mpath"]).reset_index()[["id", META_COL]], on="id")
            frame["pred_nan"] = frame["prediction"].where(np.arange(len(frame)) % 11 != 0, np.nan)
            fc = sp["fcols"]

            def _ce():
                c = metrics.per_era_corr(frame, ["prediction", "pred_nan"], "target")
                b = metrics.per_era_bmc(frame, ["prediction", "pred_nan"], "v52_lgbm_ender20", "target_ender_20")
                era1 = frame.loc[frame["era"] == "0001"]
                sb = float(metrics.per_era_bmc(era1, ["prediction"], "prediction", "target_ender_20").iloc[0, 0])
                m = metrics.per_era_mmc(frame, ["prediction"], META_COL, "target_ender_20")
                cw = metrics.per_era_cwmm(frame, ["prediction"], META_COL)
                fn_map = metrics.per_era_fnc_targets(frame, ["prediction"], fc, ["target", "target_ender_20"])
                rms, mx = metrics.per_era_feature_exposure(frame, ["prediction"], fc)
                mfc = metrics.per_era_max_feature_correlation(frame, ["prediction"], fc)
                return c, b, sb, m, cw, fn_map, rms, mx, mfc, metrics.summarize_scores(c)

            (c, b, sb, m, cw, fn_map, rms, mx, mfc, summ), dt = _timed(call_prof, _ce)
            ser = {
                k: v.reset_index()
                for k, v in [
                    ("corr", c),
                    ("bmc", b),
                    ("mmc", m),
                    ("cwmm", cw),
                    *((f"fnc_{t}", fn_df) for t, fn_df in fn_map.items()),
                    ("rms", rms),
                    ("max_exp", mx),
                    ("max_fc", mfc),
                ]
            }
            payload = _canon({"summaries": {"corr": summ}, "series": ser, "self_bmc": sb})
        elif wl == "classic_err":
            ef = (
                EraFilter("restrict", frozenset({"0001"}), row_keys=frozenset({"0001\0NO_SUCH_ID"}), id_col="id")
                if sp["stale"]
                else None
            )
            payload, dt = _capture_err(
                lambda: run_scoring(request=_req(sp, False, "post_training_core", ef), client=client)
            )
        calls.append({"call_idx": i, "elapsed_s": dt, "payload": payload})
    out: dict[str, Any] = {"workload": wl, "rss_mib": _rss_mib(), "calls": calls}
    if prof is not None:
        bc, bt = io.StringIO(), io.StringIO()
        pstats.Stats(prof, stream=bc).sort_stats("cumtime").print_stats(15)
        pstats.Stats(prof, stream=bt).sort_stats("tottime").print_stats(12)
        out["profile_cum"], out["profile_tot"] = bc.getvalue().strip(), bt.getvalue().strip()
    return out


def _extract_baseline(scratch: Path) -> Path:
    raw = subprocess.run(
        ["git", "archive", "--format=tar", BASELINE_COMMIT, "src/numereng"], cwd=REPO, check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        tar.extractall(scratch / "baseline", filter="data")
    return scratch / "baseline/src"


def _spawn(
    src_root: Path, specs_file: Path, numba_dir: Path, scratch: Path, *, crash: bool = False, profile: bool = False
) -> dict[str, dict[str, Any]]:
    out_file = scratch / "out.json"
    numba_dir.mkdir(parents=True, exist_ok=True)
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
    cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker", str(specs_file), str(src_root), str(out_file)]
    cmd += (["--_crash"] if crash else []) + (["--_profile"] if profile else [])
    proc = subprocess.run(cmd, cwd=scratch, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_file.is_file():
        raise RuntimeError(f"worker failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
    return json.loads(out_file.read_text(encoding="utf-8"))


def _judge(ref: dict[str, Any], cand: dict[str, Any], wl: str) -> list[str]:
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
        _compare(rc["payload"], cc["payload"], f"call[{idx}]", errs)
    return errs


def _run_suite(workloads: tuple[str, ...], repeats: int) -> int:
    light = tuple(w for w in workloads if w not in PROD_WORKLOADS)
    groups = ([light] if light else []) + [(w,) for w in workloads if w in PROD_WORKLOADS]
    with tempfile.TemporaryDirectory(prefix="scoring-bench-") as td:
        scratch, base_src, cand_src, failures = Path(td), _extract_baseline(Path(td)), REPO / "src", []
        nb_ref, nb_cand = scratch / "nb_ref", scratch / "nb_cand"
        print(f"Baseline: {BASELINE_COMMIT[:12]} | repeats={repeats} (1 cold + {repeats} warm per workload)")
        print(
            f"{'workload':<17} {'ref_cold':>8} {'cnd_cold':>8}"
            f" {'ref_med':>8} {'cnd_med':>8} {'speedup':>7} {'rssMiB':>7} parity"
        )
        for g_idx, group in enumerate(groups):
            in_dir = scratch / f"in_g{g_idx}"
            sfile = scratch / f"specs_g{g_idx}.json"
            sfile.write_text(json.dumps({w: _prepare_inputs(w, repeats, in_dir / w) for w in group}), encoding="utf-8")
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
                errs = _judge(ref, cand, wl) + (["input_mutated"] if mutated else [])
                rc, cc = ref["calls"][0]["elapsed_s"], cand["calls"][0]["elapsed_s"]
                rm = statistics.median(c["elapsed_s"] for c in ref["calls"][1:])
                cm = statistics.median(c["elapsed_s"] for c in cand["calls"][1:])
                tag = "PASS" if not errs else f"FAIL ({errs[0]})"
                print(
                    f"{wl:<17} {rc:7.3f}s {cc:7.3f}s {rm:7.3f}s {cm:7.3f}s {rm / cm:6.2f}x {cand['rss_mib']:7.1f} {tag}"
                )
                if errs:
                    failures.append(f"{wl}: {'; '.join(errs)}")
        print("VERDICT: PASS" if not failures else "VERDICT: FAIL\n  - " + "\n  - ".join(failures))
        return 0 if not failures else 1


def _run_self_check() -> int:
    with tempfile.TemporaryDirectory(prefix="scoring-selfcheck-") as td:
        scratch, base_src, cand_src = Path(td), _extract_baseline(Path(td)), REPO / "src"
        sfile = scratch / "specs.json"
        batch = {wl: _prepare_inputs(wl, 2, scratch / f"in/{wl}") for wl in ("unity_edge", "classic_edge", "unity_err")}
        # Lightweight prod_llc contract fixture (runs full run_scoring + persist_scoring_artifacts + full payload).
        batch["classic_prod_llc"] = [
            _build_classic(scratch / f"in/classic_prod_llc/c{i}", 99_000 + i, 2, 40, 6, False) for i in range(2)
        ]
        sfile.write_text(json.dumps(batch), encoding="utf-8")
        (scratch / "r").mkdir(), (scratch / "c").mkdir()
        refs = _spawn(base_src, sfile, scratch / "nb_r", scratch / "r")
        cands = _spawn(cand_src, sfile, scratch / "nb_c", scratch / "c")
        e_all = [f"{wl}: {err}" for wl in batch for err in _judge(refs[wl], cands[wl], wl)]
        checks: list[tuple[str, bool, str]] = [("clean_control", not e_all, "ok" if not e_all else e_all[0])]
        try:
            (scratch / "crash").mkdir()
            _spawn(cand_src, sfile, scratch / "nb_c", scratch / "crash", crash=True)
            checks.append(("crash_rejected", False, "unexpectedly succeeded"))
        except RuntimeError as exc:
            checks.append(("crash_rejected", True, str(exc).splitlines()[-1]))

        # Direct _canon check: object vs string index dtype and column-axis name must produce distinct canon dicts.
        df_obj = pd.DataFrame({"a": [1.0]}, index=pd.Index(["x"], dtype="object", name="era"))
        df_str = pd.DataFrame({"a": [1.0]}, index=pd.Index(["x"], dtype="string", name="era"))
        dt_errs: list[str] = []
        _compare(_canon(df_obj), _canon(df_str), "df", dt_errs)
        checks.append(("canon_ix_dtype_rejected", bool(dt_errs), dt_errs[0] if dt_errs else "NOT REJECTED"))

        def _rows(c: dict[str, Any], k: str, i: int = 0) -> list[list[Any]]:
            return c["calls"][i]["payload"]["series"][k]["rows"]

        muts: list[tuple[str, str, Any]] = [
            (
                "wrong_float",
                "unity_edge",
                lambda c: _rows(c, "ncorr")[0].__setitem__(1, _rows(c, "ncorr")[0][1] + 5e-5),
            ),
            ("zero_drift", "unity_edge", lambda c: _rows(c, "nmmc")[0].__setitem__(1, 1e-8)),
            ("sign_flip", "classic_edge", lambda c: _rows(c, "corr")[0].__setitem__(1, -_rows(c, "corr")[0][1])),
            (
                "fnc_ender20_drift",
                "classic_edge",
                lambda c: _rows(c, "fnc_target_ender_20")[1].__setitem__(
                    1, _rows(c, "fnc_target_ender_20")[1][1] + 5e-5
                ),
            ),
            ("row_swap", "unity_edge", lambda c: _rows(c, "ncorr").__setitem__(slice(0, 2), _rows(c, "ncorr")[1::-1])),
            ("schema_drop", "classic_edge", lambda c: c["calls"][0]["payload"]["summaries"]["corr"]["cols"].pop()),
            (
                "index_dtype",
                "classic_edge",
                lambda c: c["calls"][0]["payload"]["summaries"]["corr"].__setitem__("ix_dt", "string"),
            ),
            (
                "col_axis_name",
                "classic_edge",
                lambda c: c["calls"][0]["payload"]["summaries"]["corr"].__setitem__("col_name", "metric"),
            ),
            (
                "policy_mismatch",
                "classic_prod_llc",
                lambda c: c["calls"][0]["payload"]["policy"].__setitem__("scoring_contract", "tampered"),
            ),
            (
                "rel_path_mismatch",
                "classic_prod_llc",
                lambda c: c["calls"][0]["payload"]["persisted_paths"]["stage_paths"].__setitem__(
                    "post_training_core_summary", "artifacts/scoring/wrong.parquet"
                ),
            ),
            (
                "artifact_schema",
                "classic_prod_llc",
                lambda c: c["calls"][0]["payload"]["artifacts"]["stage_frames"]["post_training_core_summary"][
                    "dt"
                ].__setitem__(0, "int64"),
            ),
            ("wrong_error", "unity_err", lambda c: c["calls"][0]["payload"]["error"].__setitem__("message", "bad")),
            (
                "wrong_middle",
                "unity_edge",
                lambda c: _rows(c, "ncorr", 1)[0].__setitem__(1, _rows(c, "ncorr", 1)[0][1] + 5e-5),
            ),
        ]
        for name, wl, mutate in muts:
            bad = copy.deepcopy(cands[wl])
            mutate(bad)
            errs = _judge(refs[wl], bad, wl)
            checks.append((f"{name}_rejected", bool(errs), errs[0] if errs else "NOT REJECTED"))
        for name, ok, detail in checks:
            print(f"  [{'ok' if ok else 'FAIL'}] {name:<28} -> {detail[:80]}")
        passed = sum(ok for _, ok, _ in checks)
        print(f"SELF-CHECK: {'PASS' if passed == len(checks) else 'FAIL'} ({passed}/{len(checks)})")
        return 0 if passed == len(checks) else 1


def _run_profile(workloads: tuple[str, ...]) -> int:
    with tempfile.TemporaryDirectory(prefix="scoring-profile-") as td:
        root, nb = Path(td), Path(td) / "nb"
        for wl in workloads:
            sfile = root / f"s_{wl}.json"
            # Call 0 warms JIT/caches; cProfile profiles call 1 (distinct seed + 1) for clean steady-state hotspots.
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
    p = argparse.ArgumentParser(description="Scoring verification & performance scoreboard")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--workloads", type=str, default="")
    p.add_argument("--self-check", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--_worker", nargs=3, metavar=("SPECS", "SRC_ROOT", "OUT"))
    p.add_argument("--_crash", action="store_true")
    p.add_argument("--_profile", action="store_true")
    args = p.parse_args()
    if args._worker:
        specs_s, src_root_s, out_s = args._worker
        if args._crash:
            raise RuntimeError("injected_crash")
        expected = Path(src_root_s).resolve()
        sys.path.insert(0, str(expected))
        import numereng

        if Path(numereng.__file__).resolve().parents[1] != expected:
            raise RuntimeError(f"import root mismatch: {numereng.__file__} vs {expected}")
        batch: dict[str, list[dict[str, Any]]] = json.loads(Path(specs_s).read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="w-scoring-") as td:
            results = {wl: _run_one(wl, specs, Path(td) / wl, profile=args._profile) for wl, specs in batch.items()}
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
