"""End-to-end Classic scoring workflow (`run_scoring` -> `persist_scoring_artifacts` -> reload).

Uses real temporary Parquet datasets and features.json with zero mocks, checking every metric
family (CORR, FNC, MMC, CWMM, BMC, BMC_LAST_200, corr_delta_vs_baseline, avg_corr_with_benchmark)
against the independent scalar/SciPy oracle (`tests/invariants/scoring/_oracle.py`).

USAGE: uv run pytest tests/e2e/scoring/test_classic_scoring_workflow.py -q
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from numereng.features.holdout import EraFilter, population_fingerprint, prediction_row_keys
from numereng.features.scoring.artifacts import persist_scoring_artifacts
from numereng.features.scoring.models import BenchmarkSource, CanonicalScoringStage, RunScoringRequest
from numereng.features.scoring.service import run_scoring
from numereng.features.training.errors import TrainingDataError, TrainingError

from ...invariants.scoring._oracle import (
    oracle_contribution,
    oracle_cwmm,
    oracle_fnc,
    oracle_numerai_corr,
    oracle_summary,
)

pytestmark = pytest.mark.e2e


class _LocalOnlyClient:
    """Protocol-compatible client that must never be invoked when all local parquet files exist."""

    def download_dataset(self, filename: str, *, dest_path: str | None = None, round_num: int | None = None) -> str:
        raise AssertionError(f"unexpected download_dataset({filename!r}, {dest_path!r}, {round_num!r})")


@dataclass(frozen=True)
class ClassicFixture:
    data_root: Path
    predictions_path: Path
    benchmark_path: Path
    meta_path: Path
    feature_cols: tuple[str, ...]
    truth: pd.DataFrame


def _write_classic_fixture(
    root: Path,
    *,
    seed: int = 301,
    n_eras: int = 6,
    rows_per_era: int = 30,
    n_features: int = 4,
    early_losses: bool = False,
) -> ClassicFixture:
    rng = np.random.default_rng(seed)
    data_root = root / "datasets"
    version_dir = data_root / "v5.2"
    version_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = tuple(f"feature_{i}" for i in range(n_features))

    rows: list[pd.DataFrame] = []
    for era_idx in range(n_eras):
        era = f"{era_idx + 1:04d}"
        ids = [f"{era}_{r:04d}" for r in range(rows_per_era)]
        f_mat = rng.normal(size=(rows_per_era, n_features))
        signal = rng.normal(size=rows_per_era)
        t_native = (
            np.floor(
                (pd.Series(0.35 * signal + rng.normal(size=rows_per_era)).rank(method="first") - 1) * 5 / rows_per_era
            )
            / 4
        )
        t_ender = (
            np.floor(
                (pd.Series(0.4 * signal + rng.normal(size=rows_per_era)).rank(method="first") - 1) * 5 / rows_per_era
            )
            / 4
        )
        pred = (
            -t_ender.to_numpy()
            if (early_losses and era_idx < 5)
            else 0.45 * signal + 0.25 * f_mat[:, 0] + rng.normal(size=rows_per_era)
        )
        bench = 0.35 * signal + rng.normal(size=rows_per_era)
        meta = 0.3 * signal + 0.5 * bench + rng.normal(size=rows_per_era)
        frame = pd.DataFrame(
            {
                "id": ids,
                "era": [era] * rows_per_era,
                "data_type": ["train" if era_idx < n_eras // 2 else "validation"] * rows_per_era,
                "cv_fold": [era_idx % 2] * rows_per_era,
                "prediction": pred.astype(np.float64),
                "target": t_native.to_numpy(dtype=np.float64),
                "target_ender_20": t_ender.to_numpy(dtype=np.float64),
                "v52_lgbm_ender20": bench.astype(np.float64),
                "numerai_meta_model": meta.astype(np.float64),
            }
        )
        for j, col in enumerate(feature_cols):
            frame[col] = f_mat[:, j]
        rows.append(frame)

    truth = pd.concat(rows, ignore_index=True)
    train_df = truth.loc[truth["data_type"] == "train"].reset_index(drop=True)
    val_df = truth.loc[truth["data_type"] == "validation"].reset_index(drop=True)
    dataset_cols = ["id", "era", "data_type", "target", "target_ender_20", *feature_cols]
    # Independently permute row order across every source parquet file so positional joins fail immediately.
    train_df.iloc[rng.permutation(len(train_df))][dataset_cols].to_parquet(version_dir / "train.parquet", index=False)
    val_df.iloc[rng.permutation(len(val_df))][dataset_cols].to_parquet(version_dir / "validation.parquet", index=False)
    (version_dir / "features.json").write_text(
        json.dumps(
            {"feature_sets": {"small": list(feature_cols), "fncv3_features": list(feature_cols)}}, sort_keys=True
        ),
        encoding="utf-8",
    )

    predictions_path = root / "predictions.parquet"
    truth.iloc[rng.permutation(len(truth))][["id", "era", "cv_fold", "target", "prediction"]].to_parquet(
        predictions_path, index=False
    )

    benchmark_path = root / "benchmark.parquet"
    truth.iloc[rng.permutation(len(truth))][["id", "era", "v52_lgbm_ender20"]].set_index("id").to_parquet(
        benchmark_path
    )

    meta_path = root / "meta_model.parquet"
    truth.iloc[rng.permutation(len(truth))][["id", "era", "numerai_meta_model"]].set_index("id").to_parquet(meta_path)

    return ClassicFixture(
        data_root=data_root,
        predictions_path=predictions_path,
        benchmark_path=benchmark_path,
        meta_path=meta_path,
        feature_cols=feature_cols,
        truth=truth,
    )


def _request(
    fx: ClassicFixture,
    *,
    stage: CanonicalScoringStage = "all",
    era_filter: EraFilter | None = None,
) -> RunScoringRequest:
    return RunScoringRequest(
        run_id="classic-e2e-run",
        config_hash="classic-cfg",
        seed=42,
        predictions_path=fx.predictions_path,
        pred_cols=("prediction",),
        target_col="target",
        scoring_target_cols=("target",),
        data_version="v5.2",
        dataset_variant="non_downsampled",
        feature_set="small",
        feature_source_paths=(fx.data_root / "v5.2/train.parquet", fx.data_root / "v5.2/validation.parquet"),
        dataset_scope="train_plus_validation",
        benchmark_source=BenchmarkSource("path", "active_benchmark", fx.benchmark_path, "v52_lgbm_ender20"),
        meta_model_col="numerai_meta_model",
        meta_model_data_path=fx.meta_path,
        era_col="era",
        id_col="id",
        data_root=fx.data_root,
        stage=stage,
        era_filter=era_filter,
    )


def test_classic_run_scoring_and_persistence_match_independent_oracle(tmp_path: Path) -> None:
    fx = _write_classic_fixture(tmp_path, seed=301, n_eras=6, rows_per_era=30, n_features=4)
    # Guard that on-disk source files use distinct row orderings (positional joins would fail).
    pred_ids = pd.read_parquet(fx.predictions_path, columns=["id"])["id"].to_numpy()
    bench_ids = pd.read_parquet(fx.benchmark_path).index.to_numpy()
    meta_ids = pd.read_parquet(fx.meta_path).index.to_numpy()
    source_ids = np.concatenate(
        [
            pd.read_parquet(fx.data_root / "v5.2/train.parquet", columns=["id"])["id"].to_numpy(),
            pd.read_parquet(fx.data_root / "v5.2/validation.parquet", columns=["id"])["id"].to_numpy(),
        ]
    )
    assert not np.array_equal(pred_ids, bench_ids)
    assert not np.array_equal(pred_ids, meta_ids)
    assert not np.array_equal(pred_ids, source_ids)
    result = run_scoring(request=_request(fx, stage="all"), client=_LocalOnlyClient())

    # Compute independent per-era oracle expectations across all emitted metric families.
    per_era_corr_native, per_era_corr_ender = [], []
    per_era_fnc_native, per_era_fnc_ender = [], []
    per_era_bmc, per_era_mmc, per_era_cwmm, per_era_bench_corr, per_era_delta = [], [], [], [], []
    for _, grp in fx.truth.groupby("era", sort=True):
        p = grp["prediction"].to_numpy()
        tn = grp["target"].to_numpy()
        te = grp["target_ender_20"].to_numpy()
        b = grp["v52_lgbm_ender20"].to_numpy()
        m = grp["numerai_meta_model"].to_numpy()
        f = grp[list(fx.feature_cols)].to_numpy()
        c_n = oracle_numerai_corr(p, tn)
        c_e = oracle_numerai_corr(p, te)
        c_b = oracle_numerai_corr(b, te)
        per_era_corr_native.append(c_n)
        per_era_corr_ender.append(c_e)
        per_era_fnc_native.append(oracle_fnc(p, f, tn))
        per_era_fnc_ender.append(oracle_fnc(p, f, te))
        per_era_bmc.append(oracle_contribution(p, b, te))
        per_era_mmc.append(oracle_contribution(p, m, te))
        per_era_cwmm.append(oracle_cwmm(p, m))
        per_era_bench_corr.append(oracle_numerai_corr(p, b))
        per_era_delta.append(c_e - c_b)

    expected_families = {
        "corr": per_era_corr_native,
        "corr_ender20": per_era_corr_ender,
        "fnc": per_era_fnc_native,
        "fnc_ender20": per_era_fnc_ender,
        "bmc": per_era_bmc,
        "mmc": per_era_mmc,
        "cwmm": per_era_cwmm,
        "corr_delta_vs_baseline": per_era_delta,
    }
    for key, values in expected_families.items():
        summary = oracle_summary(values)
        for stat, expected_val in summary.items():
            actual_val = float(result.summaries[key].loc["prediction", stat])
            assert actual_val == pytest.approx(expected_val, abs=1e-6, rel=1e-6), (key, stat)
    assert float(result.summaries["bmc"].loc["prediction", "avg_corr_with_benchmark"]) == pytest.approx(
        float(np.mean(per_era_bench_corr)), abs=1e-6, rel=1e-6
    )

    out = tmp_path / "run_out"
    persisted = persist_scoring_artifacts(
        result.artifacts, scoring_dir=out / "artifacts/scoring", output_dir=out, selected_stage="all"
    )
    assert sorted(persisted.stage_paths) == [
        "post_fold_per_era",
        "post_fold_snapshots",
        "post_training_core_summary",
        "post_training_full_summary",
    ]
    core = pd.read_parquet(persisted.stage_paths["post_training_core_summary"])
    full = pd.read_parquet(persisted.stage_paths["post_training_full_summary"])
    series = pd.read_parquet(persisted.chart_paths["run_metric_series"])
    manifest = json.loads(persisted.manifest_path.read_text(encoding="utf-8"))

    assert float(core.iloc[0]["bmc_mean"]) == pytest.approx(float(np.mean(per_era_bmc)), abs=1e-6, rel=1e-6)
    assert float(full.iloc[0]["fnc_native_mean"]) == pytest.approx(
        float(np.mean(per_era_fnc_native)), abs=1e-6, rel=1e-6
    )
    assert "baseline_corr" not in set(series["metric_key"])
    assert manifest["requested_stage"] == "all"
    assert set(manifest["refreshed_canonical_stages"]) >= {
        "run_metric_series",
        "post_fold",
        "post_training_core",
        "post_training_full",
    }

    # Verify alternate stage="fnc" emits FNC summaries only and matches the oracle.
    fnc_res = run_scoring(request=_request(fx, stage="fnc"), client=_LocalOnlyClient())
    assert set(fnc_res.summaries) == {"fnc", "fnc_ender20"}
    assert float(fnc_res.summaries["fnc"].loc["prediction", "mean"]) == pytest.approx(
        float(np.mean(per_era_fnc_native)), abs=1e-6, rel=1e-6
    )


def test_classic_205_eras_bmc_last_200_and_holdout_zero_leakage(tmp_path: Path) -> None:
    """205 eras separate full BMC from trailing-200 BMC; excluded holdout eras cannot leak into visible outputs."""
    fx = _write_classic_fixture(
        tmp_path / "w205", seed=302, n_eras=205, rows_per_era=12, n_features=2, early_losses=True
    )
    result = run_scoring(request=_request(fx, stage="post_training_core"), client=_LocalOnlyClient())

    per_era_bmc = [
        oracle_contribution(
            grp["prediction"].to_numpy(), grp["v52_lgbm_ender20"].to_numpy(), grp["target_ender_20"].to_numpy()
        )
        for _, grp in fx.truth.groupby("era", sort=True)
    ]
    full_oracle = oracle_summary(per_era_bmc)
    tail_oracle = oracle_summary(per_era_bmc[-200:])
    assert abs(full_oracle["mean"] - tail_oracle["mean"]) > 0.01  # distinctness guard
    for stat in ("mean", "std", "sharpe", "max_drawdown"):
        assert float(result.summaries["bmc"].loc["prediction", stat]) == pytest.approx(
            full_oracle[stat], abs=1e-6, rel=1e-6
        )
        assert float(result.summaries["bmc_last_200_eras"].loc["prediction", stat]) == pytest.approx(
            tail_oracle[stat], abs=1e-6, rel=1e-6
        )

    # Holdout exclusion zero-leakage: corrupting excluded eras must not alter visible scores.
    hidden = frozenset({"0204", "0205"})
    visible_rows = fx.truth.loc[~fx.truth["era"].isin(hidden)]
    keys = frozenset(prediction_row_keys(visible_rows, era_col="era", id_col="id"))
    era_filter = EraFilter(
        "exclude", hidden, row_keys=keys, id_col="id", population_fingerprint=population_fingerprint(keys)
    )
    clean = run_scoring(
        request=_request(fx, stage="post_training_core", era_filter=era_filter), client=_LocalOnlyClient()
    )
    corrupt_preds = pd.read_parquet(fx.predictions_path)
    corrupt_preds.loc[corrupt_preds["era"].isin(hidden), "prediction"] = np.nan
    corrupt_preds.to_parquet(fx.predictions_path, index=False)
    after = run_scoring(
        request=_request(fx, stage="post_training_core", era_filter=era_filter), client=_LocalOnlyClient()
    )

    for key in clean.summaries:
        pd.testing.assert_frame_equal(clean.summaries[key], after.summaries[key])

    # Stale row_keys (including a key absent from predictions) must be rejected before scoring.
    stale_keys = frozenset([*sorted(keys)[1:], "0001\0NOT-A-ROW"])
    bad_filter = EraFilter("exclude", hidden, row_keys=stale_keys, id_col="id")
    with pytest.raises(TrainingError, match="scoring_common_population_mismatch"):
        run_scoring(request=_request(fx, stage="post_training_core", era_filter=bad_filter), client=_LocalOnlyClient())

    # Missing prediction column must raise TrainingDataError.
    bad_path = tmp_path / "missing_col.parquet"
    pd.DataFrame({"id": ["a"], "era": ["0001"], "target": [0.5]}).to_parquet(bad_path, index=False)
    bad_fx = ClassicFixture(fx.data_root, bad_path, fx.benchmark_path, fx.meta_path, fx.feature_cols, fx.truth)
    with pytest.raises(TrainingDataError, match="training_predictions_missing_columns"):
        run_scoring(request=_request(bad_fx, stage="post_training_core"), client=_LocalOnlyClient())
