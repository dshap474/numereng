# Store Operations

Use `numereng store` when filesystem artifacts and SQLite state need initialization, reconciliation, repair, or viz backfill.

## Initialize

```bash
uv run numereng store init
```

## Index Or Rebuild

Index one run:

```bash
uv run numereng store index --run-id <run_id>
```

Rebuild the full SQLite index from canonical artifacts:

```bash
uv run numereng store rebuild
```

## Diagnose Drift

```bash
uv run numereng store doctor
```

Clean targeted stray paths:

```bash
uv run numereng store doctor --fix-strays
```

### Restoring artifacts that were pruned

If `store doctor` reports `run_count_mismatch` with `filesystem_runs` far below
`indexed_runs`, inspect the canonical `.numereng/runs/<run_id>/` directories on the host
that owns the live store. An authoring checkout may intentionally lack those files.
The dashboard reads scoring Parquets from that store; missing artifacts cannot be
recovered by rebuilding SQLite. Restore the expected files from their original
backup or the documented [cloud pull/extract workflow](cloud-training.md), verify
their identity, then index them. `store rebuild` reconciles only files already on disk.

## Repair And Backfill

Backfill missing execution metadata for exactly one scope:

```bash
# one run
uv run numereng store backfill-run-execution --run-id <run_id>

# all runs
uv run numereng store backfill-run-execution --all
```

Repair active lifecycle rows only:

```bash
uv run numereng store repair-run-lifecycles
```

Widen the sweep to all lifecycle rows:

```bash
uv run numereng store repair-run-lifecycles --all
```

## Viz Backfill

Materialize missing viz diagnostics:

```bash
uv run numereng store materialize-viz-artifacts \
  --kind scoring-artifacts \
  --run-id <run_id>
```

Or backfill older per-era compatibility artifacts:

```bash
uv run numereng store materialize-viz-artifacts \
  --kind per-era-corr \
  --experiment-id <experiment_id>
```

## Prediction pruning

Preview one explicit scope before deleting saved predictions:

```bash
uv run numereng store prune-predictions --experiment-id <experiment_id> --format json
```

Choose exactly one of repeated `--run-id`, `--experiment-id`, or `--all`. Without
`--apply`, this command reports eligible paths, bytes, and exclusions. Adding
`--apply` deletes the eligible `artifacts/predictions/` directories and reindexes
the affected runs.

The implementation excludes experiment champions, submission-package components,
unfinished or unindexed runs, missing/invalid manifests, missing predictions, and
symlinked prediction directories. Those checks do not establish that every other
run is expendable: review research evidence and any external dependencies first.
Retained metrics and reports can still be inspected, but rescoring, new ensembles,
and other prediction-consuming workflows need those files. CV fold checkpoints
are a separate artifact and are not removed by this command.

## High-Risk Gotchas

- filesystem artifacts are canonical; SQLite is an index over them
- use rebuild when broad reconciliation is needed, not repeated one-off indexing
- `backfill-run-execution` is strict XOR: pass exactly one of `--run-id` or `--all`
- `repair-run-lifecycles` defaults to active-only repair; `--all` broadens the sweep
- `--fix-strays` is a cleanup action; do not run it casually on a workspace you have not inspected
- archiving an experiment changes its location; prediction pruning deletes artifacts

## Read Next

- [Runtime Artifacts & Paths](../reference/runtime-artifacts.md)
- [Dashboard & Monitor](dashboard.md)
