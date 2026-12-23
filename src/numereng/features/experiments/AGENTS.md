# Experiment rules

Manifests:

- Write `experiment.json` only through `service._update_manifest` (or `_create_experiment_locked`). Make conditional
  decisions inside its mutate function, never by checking first and writing later.
- Read manifests with `holdout.decode_manifest`, which refuses duplicate keys.
- Archive and unarchive also take `manifest_store.research_lock` without waiting. Never put a lock inside the directory
  it protects.
- Re-index after a metadata change (`upsert_experiment`, `index_run`); the dashboard reads SQLite first.

Evaluation:

- Never score, report or display holdout or gap eras in loop-visible results. Only closeout opens the holdout, once.
  Leave the prediction parquet unfiltered and record the exclusion in `score_provenance.json`.
- Never alias Unity metrics (`ncorr`, `nmmc`, `neutral_benchmark_contribution`) to Classic CORR, MMC or BMC names, and
  never rank runs with different dataset versions or scoring contracts together.
- A scoring failure must not change a completed training result.
- Full-history refits are in-sample: keep them out of automatic promotion and below validation runs in reports.
