"""End-to-end real-Parquet workflows for feature and benchmark neutralization.

Uses real temporary Parquet files on disk with zero mocks and independently permuted row orders
across predictions, neutralizers, and benchmark tables so positional-join shortcuts fail immediately.
Verifies all reloaded outputs and metadata against the independent SciPy/NumPy oracle
(`tests/invariants/feature_neutralization/_oracle.py`).

USAGE: uv run pytest tests/e2e/feature_neutralization/test_feature_neutralization_workflow.py -q
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from numereng.features.feature_neutralization import (
    NeutralizationResult,
    NeutralizePredictionsRequest,
    neutralize_predictions_file,
    neutralize_run_predictions,
)
from numereng.features.feature_neutralization.benchmark import (
    benchmark_paths,
    neutralize_benchmark_history,
)

from ...invariants.feature_neutralization._oracle import (
    oracle_benchmark_neutralize_per_date,
    oracle_neutralize_grouped,
)

pytestmark = pytest.mark.e2e


@dataclass(frozen=True)
class ClassicNeutralizationFixture:
    predictions_path: Path
    neutralizer_path: Path
    neutralizer_cols: tuple[str, ...]
    truth: pd.DataFrame


def _write_classic_fixture(
    root: Path,
    *,
    seed: int = 601,
    n_eras: int = 5,
    rows_per_era: int = 40,
    n_features: int = 8,
) -> ClassicNeutralizationFixture:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    total = n_eras * rows_per_era
    eras_str = np.repeat([f"{e + 1:04d}" for e in range(n_eras)], rows_per_era)
    eras_int = np.repeat(np.arange(1, n_eras + 1, dtype=np.int64), rows_per_era)
    # Reuse ID_0000..ID_{rows_per_era-1} across eras so keys are unique ONLY by (era, id).
    ids = np.tile(np.array([f"ID_{k:04d}" for k in range(rows_per_era)], dtype=object), n_eras)

    f_base = rng.normal(size=(total, n_features - 2)).astype(np.float32)
    f_collinear = np.float32(2.0) * f_base[:, 0]
    f_const = np.full(total, 3.0, dtype=np.float32)
    f_mat = np.column_stack([f_base, f_collinear, f_const])
    fcols = tuple(f"feature_{j}" for j in range(n_features))

    sig = rng.normal(size=total)
    pred = (0.5 * f_base[:, 0].astype(np.float64) - 0.25 * f_base[:, 1].astype(np.float64) + sig).astype(np.float64)
    target = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=total).astype(np.float32)
    cv_fold = np.repeat(np.arange(n_eras, dtype=np.int64) % 2, rows_per_era)

    truth = pd.DataFrame(
        {
            "era": eras_str,
            "era_int": eras_int,
            "id": ids,
            "cv_fold": cv_fold,
            "target": target,
            "prediction": pred,
            **{c: f_mat[:, j] for j, c in enumerate(fcols)},
        }
    )

    # Independently permute on-disk predictions and neutralizers so positional joins fail.
    o_p = rng.permutation(total)
    o_n = rng.permutation(total)
    predictions_path = root / "predictions.parquet"
    neutralizer_path = root / "neutralizers.parquet"

    truth.iloc[o_p][["era", "id", "cv_fold", "target", "prediction"]].to_parquet(predictions_path, index=False)
    neut_df = pd.DataFrame(
        {
            "era": eras_int[o_n],
            "id": ids[o_n],
            "target": target[o_n],
            "target_ender_20": target[o_n],
            **{c: f_mat[o_n, j] for j, c in enumerate(fcols)},
        }
    )
    neut_df.to_parquet(neutralizer_path, index=False)
    return ClassicNeutralizationFixture(
        predictions_path=predictions_path,
        neutralizer_path=neutralizer_path,
        neutralizer_cols=fcols,
        truth=truth,
    )


def _assert_classic_parquet_and_result_contract(
    result: NeutralizationResult,
    *,
    source_path: Path,
    output_path: Path,
    neutralizer_path: Path,
    run_id: str | None,
    neutralizer_cols: tuple[str, ...],
    proportion: float,
    mode: str,
    rank_output: bool,
    expected_rows: int,
) -> None:
    assert result.source_path == source_path.resolve()
    assert result.output_path == output_path.resolve()
    assert result.neutralizer_path == neutralizer_path.resolve()
    assert result.run_id == run_id
    assert result.neutralizer_cols == neutralizer_cols
    assert result.proportion == proportion
    assert result.mode == mode
    assert result.rank_output is rank_output
    assert result.source_rows == expected_rows
    assert result.neutralizer_rows == expected_rows
    assert result.matched_rows == expected_rows

    pq_file = pq.ParquetFile(result.output_path)
    pq_meta = pq_file.metadata
    assert pq_meta.num_row_groups > 0
    assert {
        pq_meta.row_group(rg).column(c).compression
        for rg in range(pq_meta.num_row_groups)
        for c in range(pq_meta.num_columns)
    } == {"ZSTD"}

    src_schema = pq.read_schema(source_path)
    out_schema = pq.read_schema(result.output_path)
    expected_fields = [(f.name, pa.float64() if f.name == "prediction" else f.type) for f in src_schema]
    actual_fields = [(f.name, f.type) for f in out_schema]
    assert actual_fields == expected_fields


def test_e2e_neutralize_predictions_file_sidecar_and_custom_output_match_oracle(tmp_path: Path) -> None:
    fx = _write_classic_fixture(tmp_path, seed=601)
    # Guard that IDs recur across eras (unique only by (era, id)) and row orderings differ on disk.
    pred_disk = pd.read_parquet(fx.predictions_path)
    neut_disk = pd.read_parquet(fx.neutralizer_path)
    assert pred_disk["id"].nunique() == 40
    assert pred_disk["id"].nunique() < len(pred_disk)
    assert not np.array_equal(pred_disk["id"].to_numpy(), neut_disk["id"].to_numpy())

    # 1. Default ZSTD sidecar with auto-selected neutralizers (mode="era", proportion=0.5, rank_output=True).
    res_era = neutralize_predictions_file(
        request=NeutralizePredictionsRequest(
            predictions_path=fx.predictions_path,
            neutralizer_path=fx.neutralizer_path,
            proportion=0.5,
            mode="era",
            neutralizer_cols=None,
            rank_output=True,
        )
    )
    _assert_classic_parquet_and_result_contract(
        res_era,
        source_path=fx.predictions_path,
        output_path=fx.predictions_path.with_name("predictions.neutralized.parquet"),
        neutralizer_path=fx.neutralizer_path,
        run_id=None,
        neutralizer_cols=fx.neutralizer_cols,
        proportion=0.5,
        mode="era",
        rank_output=True,
        expected_rows=len(fx.truth),
    )

    out_era = pd.read_parquet(res_era.output_path)
    assert list(out_era.columns) == list(pred_disk.columns)
    assert out_era["era"].tolist() == pred_disk["era"].tolist()
    assert out_era["id"].tolist() == pred_disk["id"].tolist()
    assert out_era["cv_fold"].tolist() == pred_disk["cv_fold"].tolist()

    truth_by_key = fx.truth.set_index(["era", "id"])
    pred_keys = pd.MultiIndex.from_frame(pred_disk[["era", "id"]])
    aligned_x = truth_by_key.loc[pred_keys, list(fx.neutralizer_cols)].to_numpy(dtype=np.float64)
    exp_era = oracle_neutralize_grouped(
        pred_disk["prediction"].to_numpy(dtype=np.float64),
        aligned_x,
        pred_disk["era"].tolist(),
        proportion=0.5,
        mode="era",
        rank_output=True,
    )
    np.testing.assert_allclose(out_era["prediction"].to_numpy(), exp_era, rtol=1e-6, atol=1e-6)

    # 2. Custom output path with explicit subset of neutralizer_cols, mode="global", proportion=1.0, rank_output=False.
    subset_cols = fx.neutralizer_cols[:4]
    custom_out = tmp_path / "custom" / "global_neutralized.parquet"
    res_global = neutralize_predictions_file(
        request=NeutralizePredictionsRequest(
            predictions_path=fx.predictions_path,
            neutralizer_path=fx.neutralizer_path,
            output_path=custom_out,
            proportion=1.0,
            mode="global",
            neutralizer_cols=subset_cols,
            rank_output=False,
        )
    )
    _assert_classic_parquet_and_result_contract(
        res_global,
        source_path=fx.predictions_path,
        output_path=custom_out,
        neutralizer_path=fx.neutralizer_path,
        run_id=None,
        neutralizer_cols=subset_cols,
        proportion=1.0,
        mode="global",
        rank_output=False,
        expected_rows=len(fx.truth),
    )
    out_global = pd.read_parquet(res_global.output_path)
    aligned_x_sub = truth_by_key.loc[pred_keys, list(subset_cols)].to_numpy(dtype=np.float64)
    exp_global = oracle_neutralize_grouped(
        pred_disk["prediction"].to_numpy(dtype=np.float64),
        aligned_x_sub,
        pred_disk["era"].tolist(),
        proportion=1.0,
        mode="global",
        rank_output=False,
    )
    np.testing.assert_allclose(out_global["prediction"].to_numpy(), exp_global, rtol=1e-6, atol=1e-6)
    # Exact global orthogonality check.
    r_glob = out_global["prediction"].to_numpy(dtype=np.float64)
    assert np.max(np.abs(aligned_x_sub.T @ r_glob)) < 1e-10
    assert abs(float(np.sum(r_glob))) < 1e-10


def test_e2e_neutralize_run_predictions_manifest_and_fallback_discovery(tmp_path: Path) -> None:
    fx = _write_classic_fixture(tmp_path / "src_data", seed=602, n_eras=3, rows_per_era=30, n_features=6)
    store_root = tmp_path / ".numereng"

    # Run 1: resolved via run.json manifest.
    run1_dir = store_root / "runs" / "run-manifest"
    run1_pdir = run1_dir / "artifacts" / "predictions"
    run1_pdir.mkdir(parents=True)
    pred_bytes = fx.predictions_path.read_bytes()
    run1_pred = run1_pdir / "custom_preds.parquet"
    run1_pred.write_bytes(pred_bytes)
    (run1_dir / "run.json").write_text(
        json.dumps({"artifacts": {"predictions": "artifacts/predictions/custom_preds.parquet"}}),
        encoding="utf-8",
    )

    res1 = neutralize_run_predictions(
        run_id="run-manifest",
        neutralizer_path=fx.neutralizer_path,
        store_root=store_root,
        proportion=1.0,
        mode="era",
        rank_output=False,
    )
    _assert_classic_parquet_and_result_contract(
        res1,
        source_path=run1_pred,
        output_path=run1_pred.with_name("custom_preds.neutralized.parquet"),
        neutralizer_path=fx.neutralizer_path,
        run_id="run-manifest",
        neutralizer_cols=fx.neutralizer_cols,
        proportion=1.0,
        mode="era",
        rank_output=False,
        expected_rows=len(fx.truth),
    )

    # Run 2: resolved via fallback candidate discovery (no run.json).
    run2_pdir = store_root / "runs" / "run-fallback" / "artifacts" / "predictions"
    run2_pdir.mkdir(parents=True)
    run2_pred = run2_pdir / "val_predictions.parquet"
    run2_pred.write_bytes(pred_bytes)

    res2 = neutralize_run_predictions(
        run_id="run-fallback",
        neutralizer_path=fx.neutralizer_path,
        store_root=store_root,
        proportion=1.0,
        mode="era",
        rank_output=False,
    )
    _assert_classic_parquet_and_result_contract(
        res2,
        source_path=run2_pred,
        output_path=run2_pred.with_name("val_predictions.neutralized.parquet"),
        neutralizer_path=fx.neutralizer_path,
        run_id="run-fallback",
        neutralizer_cols=fx.neutralizer_cols,
        proportion=1.0,
        mode="era",
        rank_output=False,
        expected_rows=len(fx.truth),
    )

    # Both outputs must match each other and the independent oracle.
    out1 = pd.read_parquet(res1.output_path)
    out2 = pd.read_parquet(res2.output_path)
    pd.testing.assert_frame_equal(out1, out2)

    pred_disk = pd.read_parquet(fx.predictions_path)
    truth_by_key = fx.truth.set_index(["era", "id"])
    pred_keys = pd.MultiIndex.from_frame(pred_disk[["era", "id"]])
    aligned_x = truth_by_key.loc[pred_keys, list(fx.neutralizer_cols)].to_numpy(dtype=np.float64)
    expected = oracle_neutralize_grouped(
        pred_disk["prediction"].to_numpy(dtype=np.float64),
        aligned_x,
        pred_disk["era"].tolist(),
        proportion=1.0,
        mode="era",
        rank_output=False,
    )
    np.testing.assert_allclose(out1["prediction"].to_numpy(), expected, rtol=1e-6, atol=1e-6)
    # Exact per-era orthogonality against all neutralizers (including exact collinear and constant cols).
    for era in pd.unique(pred_disk["era"]):
        mask = (pred_disk["era"] == era).to_numpy()
        r_e = out1.loc[mask, "prediction"].to_numpy(dtype=np.float64)
        assert np.max(np.abs(aligned_x[mask].T @ r_e)) < 1e-10
        assert abs(float(np.sum(r_e))) < 1e-10


def test_e2e_unity_benchmark_history_workflow_matches_oracle_with_permuted_files(tmp_path: Path) -> None:
    """Real multi-split train+validation benchmark parquets with independently permuted tickers & dates."""
    rng = np.random.default_rng(603)
    data_root = tmp_path / "datasets"
    vdir = data_root / "v6.0"
    vdir.mkdir(parents=True)

    all_dates = [f"2024-01-{day:02d}" for day in (5, 12, 19, 26)] + ["2024-02-02", "2024-02-09"]
    scored_dates = ("2024-01-05", "2024-01-19", "2024-02-02", "2024-02-09")  # skips two benchmark dates
    rows_per_date = 60

    bench_lookup: dict[tuple[str, str], float] = {}
    train_parts, val_parts, pred_parts = [], [], []
    for idx, d in enumerate(all_dates):
        tks = np.array([f"U_{idx}_{k:04d}" for k in range(rows_per_date)], dtype=object)
        b = rng.normal(size=rows_per_date).astype(np.float32)
        for tk, bv in zip(tks, b, strict=True):
            bench_lookup[(d, str(tk))] = float(bv)
        ob = rng.permutation(rows_per_date)
        bpart = pd.DataFrame({"date": [d] * rows_per_date, "numerai_ticker": tks[ob], "lgbm_jupiter_60": b[ob]})
        (train_parts if idx < 3 else val_parts).append(bpart)

        if d in scored_dates:
            p = (0.6 * b.astype(np.float64) + rng.normal(size=rows_per_date)).astype(np.float64)
            op = rng.permutation(rows_per_date)
            pred_parts.append(
                pd.DataFrame(
                    {
                        "date": [d] * rows_per_date,
                        "numerai_ticker": tks[op],
                        "cv_fold": np.full(rows_per_date, idx % 3, dtype=np.int64),
                        "target_jupiter_60": rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=rows_per_date),
                        "prediction": p[op],
                    }
                )
            )

    tpath = vdir / "train_benchmark_models.parquet"
    vpath = vdir / "validation_benchmark_models.parquet"
    pd.concat(train_parts, ignore_index=True).to_parquet(tpath, index=False)
    pd.concat(val_parts, ignore_index=True).to_parquet(vpath, index=False)

    preds_path = tmp_path / "unity_predictions.parquet"
    preds_raw = pd.concat(pred_parts, ignore_index=True)
    # Interleave dates across prediction rows on disk.
    preds_raw = preds_raw.iloc[rng.permutation(len(preds_raw))].reset_index(drop=True)
    preds_raw.to_parquet(preds_path, index=False)

    # Guard that benchmark and prediction ticker orderings differ on disk.
    d0_pred_tks = preds_raw.loc[preds_raw["date"] == "2024-01-05", "numerai_ticker"].to_numpy()
    d0_bench = pd.read_parquet(tpath)
    d0_bench_tks = d0_bench.loc[d0_bench["date"] == "2024-01-05", "numerai_ticker"].to_numpy()
    assert not np.array_equal(d0_pred_tks, d0_bench_tks)

    paths = benchmark_paths(data_root, "v6.0")
    assert paths == (tpath.resolve(), vpath.resolve())

    loaded_preds = pd.read_parquet(preds_path)
    for prop in (0.0, 0.5, 1.0):
        neutralized = neutralize_benchmark_history(loaded_preds, benchmark_paths=paths, proportion=prop)
        expected = oracle_benchmark_neutralize_per_date(
            loaded_preds["date"].tolist(),
            loaded_preds["numerai_ticker"].tolist(),
            loaded_preds["prediction"].to_numpy(dtype=np.float64),
            bench_lookup,
            proportion=prop,
        )
        assert list(neutralized.columns) == list(loaded_preds.columns)
        assert neutralized["date"].tolist() == loaded_preds["date"].tolist()
        assert neutralized["numerai_ticker"].tolist() == loaded_preds["numerai_ticker"].tolist()
        assert neutralized["cv_fold"].tolist() == loaded_preds["cv_fold"].tolist()
        np.testing.assert_allclose(neutralized["prediction"].to_numpy(), expected, rtol=1e-6, atol=1e-6)
        if prop == 1.0:
            for d in scored_dates:
                mask = neutralized["date"] == d
                r_d = neutralized.loc[mask, "prediction"].to_numpy(dtype=np.float64)
                b_d = np.array(
                    [bench_lookup[(d, str(t))] for t in neutralized.loc[mask, "numerai_ticker"]],
                    dtype=np.float64,
                )
                assert abs(float(b_d @ r_d)) < 1e-10
                assert abs(float(np.sum(r_d))) < 1e-10

    # Zero cross-date leakage: corrupting one validation date on disk cannot alter earlier train dates.
    base_full = neutralize_benchmark_history(loaded_preds, benchmark_paths=paths, proportion=1.0)
    val_mod = pd.read_parquet(vpath)
    val_mod.loc[val_mod["date"] == "2024-02-09", "lgbm_jupiter_60"] *= -3.0
    val_mod.to_parquet(vpath, index=False)
    after_mod = neutralize_benchmark_history(loaded_preds, benchmark_paths=paths, proportion=1.0)
    earlier = loaded_preds["date"] != "2024-02-09"
    np.testing.assert_allclose(
        after_mod.loc[earlier, "prediction"], base_full.loc[earlier, "prediction"], rtol=0, atol=1e-12
    )
