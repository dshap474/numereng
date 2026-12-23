# Metrics

Numereng writes canonical scoring outputs to run artifacts and exposes normalized metric views through the store and dashboard.

## Files

For scored runs, the primary scoring artifacts are:

- `results.json`
- `metrics.json`
- `score_provenance.json`

`run score` refreshes those files from persisted predictions and updates the run index rows in SQLite.

## Classic Metric Families

`metrics.json` exposes these canonical families:

- `corr`
- `corr_<alias>`
- `fnc`
- `fnc_<alias>`
- `mmc`
- `mmc_<alias>`
- `cwmm`
- `bmc`
- `bmc_<alias>`
- `bmc_last_200_eras`
- `bmc_last_200_eras_<alias>`
- `corr_delta_vs_baseline`
- `corr_delta_vs_baseline_<alias>`
- `max_drawdown`

Numereng does not emit payout-estimate fields.

## Interpretation

- `corr`: Numerai correlation against the native or aliased scoring target
- `fnc`: feature-neutral correlation using `fncv3_features`
- `mmc`: payout-target meta-model contribution on the available overlapping meta window
- `mmc_<alias>`: explicit extra-target meta-model contribution
- `cwmm`: diagnostic correlation between Numerai-transformed predictions and the raw meta-model series
- `bmc`: payout-target benchmark contribution against the configured benchmark model
- `bmc_<alias>`: explicit extra-target benchmark contribution
- `bmc_last_200_eras`: payout-target benchmark contribution restricted to the trailing 200 eras
- `bmc_last_200_eras_<alias>`: explicit extra-target trailing-200 benchmark contribution
- `corr_delta_vs_baseline`: model payout-target CORR minus the benchmark model's payout-target CORR on the same scored eras
- `corr_delta_vs_baseline_<alias>`: the same delta on one explicit extra scoring target
- `max_drawdown`: drawdown derived from the relevant per-era score series

## Coverage And Provenance

`score_provenance.json` records the scoring-policy and join-coverage context used to produce the metrics.

Important fields include:

- `joins.predictions_rows`
- `joins.benchmark_source_rows`
- `joins.benchmark_overlap_rows`
- `joins.benchmark_missing_rows`
- `joins.benchmark_missing_eras`
- `joins.meta_source_rows`
- `joins.meta_overlap_rows`
- `joins.meta_overlap_eras`
- `policy.fnc_feature_set`
- `policy.fnc_target_policy`
- `policy.benchmark_min_overlap_ratio`
- `baseline_corr.mode`

Current rules:

- benchmark and meta-model joins require strict era alignment
- benchmark diagnostics score only overlapping rows
- meta metrics are emitted whenever there is usable overlap
- Classic runs compute FNC once after all folds finish, including when other scoring is disabled or deferred to a round. Unity retains its separate NCORR workflow.
- `post_training_full` and `all` compute FNC; `run score --stage fnc` adds only FNC and preserves existing non-FNC metrics and series. A lighter rescore retains FNC only when its prediction, target, feature-source and population provenance still match; otherwise it recomputes FNC, and if that fails it keeps the core metrics and marks FNC failed instead of reusing stale values.
- FNC uses the installed official `numerai_tools.scoring.feature_neutral_corr` definition and `fncv3_features`. Neutralization is reused across scoring targets only when their eligible rows match exactly; target-dependent missing values get separate calculations.
- Eras with at most `feature_count + 1` eligible rows or constant predictions have unavailable FNC; they are excluded from summaries. With 400 neutralizers, at least 402 eligible rows are required. If no era qualifies, FNC is unavailable.
- Automatic Classic core scoring and FNC run independently; an FNC failure never removes successful core metrics or changes the core scoring status. FNC-only summaries use `fnc_summary.parquet` and do not mark the full scoring stage complete; an FNC-only pass leaves a deferred or failed core scoring status unchanged.
- Prediction IDs define the scoring population; feature joins require complete coverage and matching eras. Frozen holdout exclusions still apply. Missing required inputs produce an explicit scoring failure, never a zero score.
- `score_provenance.json.fnc` records the library version, source paths, prediction hash, feature-source file metadata, targets, evaluation kind and any era filter.
- `baseline_corr` itself is no longer persisted as a run metric; payout-target benchmark CORR is read from the shared active-benchmark artifact when available, or computed transiently for delta fallback

## Dashboard Contract

The dashboard normalizes a subset of the metric space into common ranking fields, including:

- `corr_mean`
- `corr_sharpe`
- `fnc_mean`
- `mmc_mean`
- `bmc_mean`

`mmc_mean`, `bmc_mean`, and `bmc_last_200_eras_mean` normalize to the payout-backed surface for newly written runs, with legacy `*_ender20` fallback for historical runs.

Aliased target families remain available in `metrics.json` even when the dashboard presents only canonical scalar keys.

## Special Case: `full_history_refit`

`full_history_refit` is final-fit only. All of its scores, including Jupiter metrics and Classic FNC, are in-sample diagnostics. Both inline and deferred scoring record top-level `score_provenance.json.evaluation_kind: in_sample`; other training runs record `out_of_sample`. FNC records the same label in its own provenance. In-sample metrics must not be compared to validation scores as validation evidence, and automatic champion selection excludes these runs.

The dashboard reads canonical FNC metrics first and uses target-checked saved full-scoring summaries for historical runs. Missing FNC remains unavailable; it is never inferred as zero.

## Unity metrics and coverage

Unity's `scoring_contract` is distinct from Classic. Canonical neutral metric
families include:

- `ncorr`
- `neutral_benchmark_contribution`
- `neutral_benchmark_contribution_last_200_dates`
- `nmmc` when a matched historical meta-model is supplied

Local NBMC200 is `neutral_benchmark_contribution_last_200_dates.mean`; it requires
200 eligible scored dates in the selected evaluation partition. Missing coverage
remains unavailable, and frozen holdout dates cannot fill that window. Do not rank
these values together with Classic CORR/MMC/BMC. See [Unity](../unity-readiness.md)
for supplied-benchmark validation and training/serving boundaries.

For v6 datasets, omitted `data.scoring_targets` defaults to `target_jupiter_60` in both training and later scoring. Classic retains its run-target plus `target_ender_20` default.

Jupiter scoring requires complete date-and-ticker coverage for targets and neutralizers. A wholly absent benchmark or meta-model date leaves only its contribution metric unavailable; NCORR still scores that date. Partially covered dates, duplicate identities and nonfinite benchmark or meta-model values remain errors. `joins.dates` records per-date availability and eligible target counts; each metric summary reports its own `n_dates`. Fold diagnostics retain dates without contributions and summarize each metric over its available observations. Frozen research benchmark populations and holdout exclusions remain enforced.
