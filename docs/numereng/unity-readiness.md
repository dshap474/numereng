# Classic Unity preparation

This guide records the Unity runtime contract and dated readiness evidence. Execute
compute examples on the live-store host described in the
[installation guide](getting-started/installation.md). Candidate training, package,
churn, and hosted validation evidence belongs with its actual experiment.

Unity (`v6.0`) uses `(date, numerai_ticker)` row identity, Jupiter60 as the
payout target, and 300 supplied neutralizer columns. Repeated tickers across dates
are valid; duplicate dated tickers, incomplete date universes, nonfinite
predictions, and mismatched sidecars are errors.

## Scoring without training

Install the locked environment with `uv sync --locked --extra dev`. Keep the
supplied train/validation, benchmark-model, and neutralizer Parquets under
`.numereng/datasets/v6.0/`.

```bash
# Three complete dates for a quick check; output directories must be new.
uv run numereng run score-benchmark \
  --output-dir .numereng/tmp/unity-smoke \
  --dates 2019-01-04,2019-01-11,2019-01-18

# All validation dates; does not fit a model, create a trained run, or submit.
uv run numereng run score-benchmark \
  --output-dir .numereng/tmp/unity-validation
```

The scorer calls `numerai-tools`' official `neutral_correlation` and
`neutral_contribution` functions date by date. It uses complete matched
prediction/target/neutralizer universes, then filters rows by each selected
target's maturity. Default scoring is Jupiter60. Input SHA-256 hashes, package
version, dated coverage, population hash, metric semantics, and canonical chart
artifacts accompany each result. Do not mutate the input files while scoring.
Relative output paths resolve against `--workspace`.

`neutral_benchmark_contribution_last_200_dates.mean` (local NBMC200) is the
default Unity ranking metric. Local NBMC uses official neutral contribution
against the fixed public `lgbm_jupiter_60` benchmark on Jupiter60. It is an offline
proxy, distinct from live leaderboard NBMC and NMMC. NMMC is omitted unless an
explicit, fully matched historical meta-model is supplied.

Full-history and last-200-date summaries include mean, standard deviation,
Sharpe, maximum drawdown and date count. NBMC200 requires 200 eligible scored
dates in the evaluation partition; otherwise its scores are unavailable. It
never borrows frozen holdout dates. New research requires at least 200 search
dates after holdout exclusion; existing research retains its frozen objective.
Legacy v5 CORR/MMC/BMC values and aliases are unchanged. Mixed scoring contracts
cannot be ranked together.

Unity Analysis has Contribution (NCORR versus local NBMC), Performance
(cumulative sums and rolling 52-date means), and Stability (local NBMC mean
versus Sharpe) views. Both contribution axes use the same full-history or
last-200-date window. Every run with available metrics is plotted; Performance
includes all scored runs without a selection limit. Unscored and failed runs
have no plotted coordinates. The chart stays focused on plotting: a top-right
info button explains the three views, links to official Numerai documentation,
and houses the collapsed secondary Diagnostics section. Run Ops retains date
counts, drawdown and individual run details. The v5 charts retain their existing
views. Run Ops defaults to local NBMC200, local NBMC,
NBMC Sharpe/drawdown, NCORR mean/Sharpe and scored-date count; other summaries
remain available in the column picker.

Existing Unity artifacts can gain window summaries without retraining or
rescoring prediction universes:

```bash
uv run numereng store materialize-viz-artifacts --kind scoring-artifacts --run-id <run_id>
```

The upgrade reads canonical saved per-date scores, preserves full-history
scores and scoring provenance, retains original artifacts under
`artifacts/scoring/before_summary_windows_v1/`, and reindexes that run. Existing
v5 scoring artifacts are untouched. Dashboard requests remain read-only.

## Configuration prepared for later model work

No training is needed for the benchmark command. For a later numeric baseline,
this JSON has the required identity and horizon defaults:

```json
{
  "data": {
    "data_version": "v6.0",
    "dataset_variant": "non_downsampled",
    "dataset_scope": "train_plus_validation",
    "feature_set": "small",
    "target_col": "target_jupiter_60"
  },
  "model": {
    "type": "LGBMRegressor",
    "params": {"n_estimators": 100, "num_leaves": 15, "n_jobs": 4, "random_state": 42}
  },
  "training": {
    "engine": {"profile": "simple"},
    "post_training_scoring": "core",
    "resources": {"parallel_folds": 1, "max_threads_per_worker": 4}
  }
}
```

The loader supplies `date`, `numerai_ticker`, and the Jupiter60 benchmark source.
Generic `target` resolves to `target_jupiter_60`; contradictory target horizons
are rejected. Both simple holdout and purged walk-forward use the horizon purge
(16 weekly dates for 60-day targets). Training excludes unlabeled fitting rows;
Unity validation predictions retain complete date universes for scoring.
Continuous numeric features remain numeric. `feature_country` is excluded from
the numeric feature list; categorical encoding requires a separately validated
model contract. Legacy all-twos missing-value conversion is rejected for Unity.

## HPO and ensemble boundaries

For Unity HPO, explicitly set `objective.metric` to
`neutral_benchmark_contribution_last_200_dates.mean` (CLI:
`--metric neutral_benchmark_contribution_last_200_dates.mean`). Missing neutral metrics trigger deferred core scoring.
`neutral_benchmark_contribution.mean` is also available; `nmmc.mean` requires
matched historical meta-model data. The legacy BMC default is rejected before
study creation or training. Prediction-stage HPO neutralization is unsupported
for Unity and rejected before fitting; the official neutralization within NCORR
scoring is already applied by the scorer.

Standalone `ensemble build` and `ensemble select` reject Unity runs explicitly.
Their era/id alignment and CORR/BMC objectives need a dated, complete-universe
neutral-scoring implementation before they can admit Unity. This boundary is
separate from serving-package blends, which support per-date ranking. Research
round memos label results using the frozen objective, including historical `ncorr_mean` objectives.

These boundaries were checked against the official
[data contract](https://docs.numer.ai/numerai-tournament/data),
[Unity announcement](https://blog.numer.ai/unifying-numerai-and-signals/), and
[model-upload contract](https://docs.numer.ai/numerai-tournament/submissions/model-uploads)
on 2026-10-19. Preserve feature names and order from the supplied metadata;
obfuscated names do not require decoding or renaming in model code.

## Current validation and boundaries

On the supplied 2026-10-16 snapshot, benchmark validation covered 406 dates,
including 393 mature Jupiter60 dates: 2,617,874 scored rows and 92,707 immature
rows excluded. Benchmark NCORR mean was **0.04179646895591811**, with Sharpe
**1.9488263068921488**. Self-contribution was exactly zero. These are supplied
benchmark results, not evidence for a newly trained model.

The preparation experiment is `.numereng/experiments/2026-10-18_unity-readiness/`.
Its analysis directory contains the full scoring receipts and direct official
first-date parity check. No trained runs or champion were created.

Autonomous research supports Unity with the `purged_walk_forward` and `purged_walk_forward_52w` profiles. New
research freezes a common Jupiter60 local NBMC200 objective; historical searches
retain their frozen objective, including NCORR. It also freezes complete dated stock universes, input
hashes (including neutralizers and benchmarks), and the search/holdout partition.
Whole dates without benchmark coverage are excluded; partial coverage fails.
Training-target changes do not shrink the evaluation universe to an intersection
of all target labels. Resume and deferred scoring verify the frozen inputs.

The supplied snapshot resolves to 22 admitted targets and 1,071 eligible dates
(6,350,459 rows). A read-only partition check rebuilt that exact population and
excluded a 52-date holdout plus a 16-date gap, leaving 1,003 search dates.
This validates research setup and scoring boundaries without executing a search
or training a candidate.

Package validation supports local and pickle runtimes with date/ticker identity
and NCORR scoring. Pickle evaluation streams complete dates, supplies any required
benchmark column, and aligns outputs by ticker. Per-date blend ranking is required.
Unity package scoring reads only validation targets, neutralizers and benchmark
sidecars; it does not stream or hash training sidecars. Classic packages using a
benchmark baseline fall back to local evaluation with `--runtime auto`; explicit
`--runtime pickle` reports that evaluation path as unsupported.
Local/pickle parity was exact on 18,512 real validation rows across three dates,
using synthetic predictors with benchmark inputs, both with and without final
feature neutralization. Package scores are labeled as refit/in-sample-or-mixed
evidence, not OOF results. These checks do not certify a trained package or hosted
execution; validate the actual candidate package before deploying it.

Existing custom neural models are not certified for continuous/text Unity inputs.
This preparation does not certify neutral churn or categorical country encoding;
recipe-specific support requires its own evidence. Known Unity uploads are excluded with a warning
from legacy live-calibration regressions; enable a separate Unity calibration
only after its resolved live metric schema is verified.

Submission accepts explicit dataset version and round and checks the active
round again before uploading. An unspecified version retains the legacy v5
selection rather than selecting a newly listed v6 dataset. Unity additionally
requires an active-round capability and explicit v6 availability from Numerai;
its full ticker universe and headers are validated. This preparation does not
prove hosted execution or a future live submission and does not change any
existing deployment.

Live package builds select the package's exact dataset version and its matching
benchmark file. Unity submission files use `numerai_ticker,prediction`; internal
package predictions retain `era,id` for blending. Package/component mismatches
between Classic v5 and Unity v6 block both local builds and hosted uploads, and
upload overrides cannot cross those contracts. Same-contract Classic v5
cross-version packages retain a compatibility warning. Set `--data-version v6.0`
explicitly when creating a Unity package or submitting a Unity file; package
creation and unspecified-version submissions retain their Classic defaults.
