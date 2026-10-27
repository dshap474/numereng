# Training Canonical Standards

This folder defines the canonical training contract for Numereng.
Any downstream consumer (viz, reports, automation) must treat training artifacts
written by this pipeline as source of truth.

## Source-of-Truth Modules

- `_pipeline.py`: staged training orchestration and artifact writes
- `service.py`: public entrypoints, config resolution and artifact payloads
- `repo.py`: canonical file paths and persistence helpers
- `run_store.py`: run identity + manifest schema
- `../scoring/`: scoring computation, per-era math and provenance shape

## Canonical Run Artifact Contract

Each training run writes to `.numereng/runs/<run_id>/`.

Required artifacts:

- `run.json`
- `runtime.json`
- `resolved.json`
- `metrics.json`
- `results.json`
- `artifacts/predictions/<predictions_name>.parquet`
  - parquet artifacts are written with `ZSTD` compression level `3`

Conditionally required:

- `artifacts/checkpoints/manifest.json` and `artifacts/checkpoints/fold_<index>.parquet`
  - Native CV runs atomically commit each fold's predictions and metadata before scoring callbacks.
  - Checkpointed CV retains completed predictions on disk during training and loads them for final OOF assembly.
  - Relaunching the same unfinished run reuses verified completed folds; the interrupted fold starts over.
  - The checkpoint identity binds resolved settings, feature order, fold definitions, native input fingerprints,
    model/pipeline source hashes, backend versions and the actual loaded LightGBM native library SHA-256. Changed identities or corrupt committed files are rejected.
  - Lazy input files use path/size/mtime/ctime fingerprints; materialized inputs and joins use value hashes.
  - These are partial CV outputs, not submit-ready predictions. Full-history refits do not use fold checkpoints.
  - The run manifest exposes the checkpoint manifest as `artifacts.fold_checkpoints`.
  - An explicitly reviewed implementation-only migration may append `identity_migrations` provenance (original manifest backup, source changes, validation evidence, retained fold checksums). Ordinary retry never approves migrations or bypasses identity/checksum checks.
- `score_provenance.json`
  - Present when deferred scoring has been materialized by `run score` or `experiment score-round`.
  - Classic runs attempt FNC at the end of training, even when other scoring is deferred; failures are explicit in scoring metadata. Unity keeps its existing scoring policy.
- `artifacts/scoring/manifest.json`
- `artifacts/scoring/*.parquet`
  - CV writes `post_fold` artifacts during training unless an experiment holdout is requested or frozen; those runs defer diagnostics to the filtered post-run pass. Successful Classic end-of-run FNC also writes `run_metric_series` and `fnc_summary`.
  - Deferred `post_training_core` / `post_training_full` artifacts appear after later scoring passes.
  - This bundle is the canonical persisted scoring surface for viz/report consumers.

Not guaranteed by the canonical training pipeline:

- `artifacts/reports/trials.parquet`
- `artifacts/reports/best_params.json`

CSV-only auxiliary artifacts are not part of the supported contract.

Consumers should treat `artifacts/scoring/manifest.json` as the scoring
artifact entrypoint and may use the store rescoring backfill path for legacy
runs. Other optional diagnostics must not be derived at request time.

Lifecycle contract:

- `runtime.json` is the canonical in-flight lifecycle snapshot and remains on disk as the final lifecycle snapshot after terminalization.
- `runtime.json` also carries canonical backend-owned progress fields:
  `progress_percent`, `progress_label`, `progress_current`, `progress_total`.
- `run.json` remains the canonical run artifact and terminal summary.
- Terminal `run.json.status` may be `FINISHED`, `FAILED`, `CANCELED`, or `STALE`.
- Terminal `run.json.lifecycle` carries `terminal_reason`, `terminal_detail`, `cancel_requested_at`, and `reconciled`.
- Progress percent is not a frontend guess. Training writes the fixed pipeline progress plan and fold-aware `train_model` updates into both `runtime.json` and `run_lifecycles`.
- Checkpoint retries retain the run ID, original creation time and append-only log. Active locks and completed runs remain protected.
  A retry may reclaim a lock marker only when its owner is a confirmed-dead PID on this host; a kernel lock serializes recovery.

## Canonical Field Names

Target identity:

- `run.json -> data.target_col` is the canonical run target field.
- `results.json -> data.target` is the canonical target in results payload.
- `data.scoring_targets` is optional; when omitted, scoring defaults to the run
  target plus `target_ender_20` for Classic; Unity scores only the selected Jupiter target.

Training does not require `target_train` / `target_payout` for single-target runs.
Consumers must not assume those fields exist.

Canonical viz/read metric names:

- `corr_mean` from `corr.mean`
- `corr_sharpe` from `corr.sharpe`
- `mmc_mean` from `mmc.mean`
- extra scoring-target families may also be present as `corr_<alias>` /
  `mmc_<alias>` in `metrics.json` and `results.json`
- `bmc_mean` from `bmc.mean`
- `bmc_last_200_eras_mean` from `bmc_last_200_eras.mean`
- `cwmm_mean` from `cwmm.mean` when meta-model overlap exists
- `max_drawdown` from `corr.max_drawdown`
- Unity uses `ncorr`, `nmmc` and neutral benchmark contribution metrics, with a separate `classic-unity-v1` scoring contract; Classic metric names are not interchangeable.
- no payout estimate field is emitted by training scoring artifacts or viz APIs

## Score Provenance Contract

When `score_provenance.json` exists, it must include:

- `columns`: id/era/target/prediction/meta/benchmark names used
- `sources`: fingerprinted paths for predictions, meta model, benchmark
- `joins`: overlap counters (rows, eras)
- `era_filter` (only when a frozen holdout exclusion was applied): `{mode, eras}` naming the eras dropped before metrics were computed. Loop-visible scoring resolves this from the run's experiment `metadata.agentic_research_holdout` (see `features.holdout`); it is an explicit optional scoring param (default None = no filter), never LLM-mutable, and leaves the prediction parquet unfiltered.

Canonical feature-neutral diagnostics:

- Scoring reuses the canonical `fncv3_features` join path and official Numerai library transformation for FNC. Neutralization is reused only for identical eligible populations within an era.
- `run score --stage fnc` backfills FNC without changing existing non-FNC metrics or saved predictions; its distinct summary does not imply a full scoring pass.
- Classic core scoring and FNC are independent. Missing FNC features or ineligible eras never discard core metrics. Eras need more than feature_count + 1 eligible rows and nonconstant predictions.
- `score_provenance.json.fnc` records definition, library version, targets, prediction hash, feature-source file metadata, evaluation kind and holdout filter. Full-history FNC is explicitly in-sample.
- `post_training_full` persists only FNC-derived summaries in canonical scoring artifacts.

Canonical coverage ratio derivation:

- `mmc_coverage_ratio_rows = joins.meta_overlap_rows / joins.predictions_rows`
- benchmark metrics are computed on the available overlapping window when any strictly era-aligned benchmark overlap exists; meta-model metrics are computed on the available overlapping window when any strictly era-aligned meta overlap exists.

## Consumer Rules

- Prefer canonical artifacts first (`run.json`, `metrics.json`, `results.json`,
  `score_provenance.json`, predictions parquet).
- If precomputed visualization tables are absent, read-only consumers may materialize canonical per-era CORR for legacy runs once, but should otherwise surface missing diagnostics as unavailable.
- Do not infer non-canonical schema fields that training did not write.

## Anti-Drift Policy

Any change to run artifact schema, metric shape, or canonical field naming must update:

- `src/numereng/features/training/AGENTS.md`
- `docs/numereng/` reference pages that describe run artifacts or metrics
- Relevant viz adapter mappings and tests

Full-history refits emit in-sample diagnostics only. Automatic experiment promotion excludes them; reports label their evaluation kind and keep them below validation runs. Explicit manual promotion remains available.
