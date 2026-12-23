# Submissions

Use `run submit` when you already have a submit-ready predictions source: either a run-backed artifact or an explicit predictions file.

If you still need to freeze a package, rebuild live predictions, or prepare a hosted upload, use [Serving & Model Uploads](serving.md) first.

Historical CV/OOF predictions are evaluation artifacts. A run ID is submit-ready
only when its resolved predictions satisfy the live-artifact checks. Building a
current live package is a separate step from training or scoring a candidate.

## Submit By Run ID

```bash
uv run numereng run submit \
  --model-name MY_MODEL \
  --run-id <run_id>
```

## Submit By Predictions File

```bash
uv run numereng run submit \
  --model-name MY_MODEL \
  --predictions .numereng/predictions/live.parquet
```

## Optional Pre-Submit Neutralization

```bash
uv run numereng run submit \
  --model-name MY_MODEL \
  --run-id <run_id> \
  --neutralize \
  --neutralizer-path .numereng/datasets/custom/neutralizer.parquet
```

Useful controls:

- `--neutralization-proportion <0..1>`
- `--neutralization-mode <era|global>`
- `--neutralizer-cols <csv>`
- `--no-neutralization-rank`

## Resolution Rules

When submitting by run ID, numereng resolves predictions from:

1. the artifact path recorded in `run.json`
2. canonical files under `artifacts/predictions/`
3. single-file fallback inside that predictions directory

## High-Risk Gotchas

- exactly one of `--run-id` or `--predictions` is required
- `--model-name` is required
- `--tournament` defaults to `classic`
- if `--neutralize` is set, `--neutralizer-path` is required
- `--allow-non-live-artifact` bypasses the normal classic live-artifact eligibility check
- `--data-version <v>` and `--round <n>` pin the requested dataset and round;
  the active round is checked again before upload. Unity submissions need an
  explicit v6 dataset version and a complete current ticker universe. An omitted
  version retains Classic selection rather than automatically selecting v6.

## Saved submissions and live calibration

The separate `submissions` family reads live scores and maintains local snapshots.
Run it on the host owning `.numereng/submissions/`; it does not submit predictions, upload
models, or change stakes.

Refresh one saved model, then rebuild and inspect calibration:

```bash
uv run numereng submissions refresh --model MY_MODEL --format json
uv run numereng submissions calibration materialize --format json
uv run numereng submissions calibration report --resolved-only --format json
```

Or refresh and rebuild in one command:

```bash
uv run numereng submissions calibration update --model MY_MODEL --resolved-only --format json
```

Repeat `--model` to select several models; omitting it refreshes the saved-model
population. Refresh/update query Numerai even with `--dry-run`. A dry-run update
previews that pull only: it writes no snapshots and returns no fresh materialization
or report. `materialize` rebuilds from saved files without fetching new scores;
`report` reads the saved calibration view.

Per-model state lives under `.numereng/submissions/<model>/` as `submission.json` and
`live_rounds.parquet`. Aggregate calibration artifacts live under
`.numereng/analysis/live_calibration/`:

- `calibration_rows.parquet`: attributed model-round observations
- `calibration_observations.parquet`: upload-level observations for each scope
- `report.json` and `manifest.json`: comparisons and source provenance

Use resolved-only evidence for final comparisons and label all-scored/provisional
results separately. Inspect upload attribution, local metric provenance, sample
counts, and coverage before interpreting correlations. Known Unity uploads are
excluded from this legacy calibration with a warning; it does not establish a
Unity local-to-live relationship.

The dashboard reads these saved artifacts. [Allocation replay](allocation-replay.md)
also uses saved live-round snapshots for retrospective portfolio research.

## Read Next

- [Serving & Model Uploads](serving.md)
- [Numerai Operations](numerai-ops.md)
