---
name: numereng::experiment-ops
description: "Concrete numereng experiment contract: folder layout, config templates, CLI entrypoints, scoring artifacts, and comparison publication."
user-invocable: true
argument-hint: "<experiment operation intent>"
---

# Numereng Experiment Ops

Resolve `<store>` from the workspace profile before using the paths below:

```bash
uv run python -c 'from numereng.config.workspace import resolve_runtime_root; print(resolve_runtime_root())'
```

`<store>` is the configured runtime root (unconfigured public workspaces default to `.numereng/`). Use `experiment-design` for strategy/gates and `utility-store-ops` for store maintenance.

## Layout Contract

Keep one directory per line of inquiry under `<store>/experiments/<YYYY-MM-DD_slug>/`:
- `experiment.json` — manifest (`status`: `draft | active | complete | archived`, `runs`, `champion_run_id`). Lead `name` with any short ledger/series ID followed by a concise topic (e.g., `ID-08: Short Topic`) instead of repeating generic project/version prefixes so sidebar truncation keeps both the ID and topic visible.
- `EXPERIMENT.md` — canonical plan and final decision memo (overwrite `numereng experiment create`'s legacy scaffold with `assets/EXPERIMENT.template.md`)
- `EXPERIMENT.pack.md` — generated Run Ops snapshot (do not hand-edit as source of truth)
- `configs/*.json` — immutable per-run configs (start from `assets/training-config-template.json` or `assets/hpo-study-template.json`; name files for the changed axis + seed)
- `designs/*.json`, `plan.json`, `run_plan.csv` — optional preregistered sweep specs
- `run_scripts/` — optional experiment-local launchers
- `analysis/` — comparison receipts, fold comparisons, and `analysis/fold-comparisons.json`
- `<store>/experiments/_archive/<id>/` — archived experiments (read-only; archiving does not delete `<store>/runs/<run_id>/`)

## Valid CLI Entrypoints

```bash
numereng experiment create --id <YYYY-MM-DD_slug> --name "<name>" --hypothesis "<text>" --tags "tag1,tag2"
numereng experiment list | details --id <id> | archive --id <id> | unarchive --id <id>
numereng experiment train --id <id> --config <path.json> [--post-training-scoring none|core|full|round_core|round_full]
numereng experiment score-round --id <id> --round <rN> --stage post_training_core|post_training_full
numereng experiment report --id <id> | pack --id <id> | promote --id <id> --run <run_id>
numereng run train --config <path.json> | run score --run-id <id> --stage post_training_core|post_training_full
numereng ensemble build ... | hpo create ... | store init|index|rebuild|doctor|publish-unity-eval ...
```

Avoid removed legacy commands (`orchestrator`, `optimize`, `baselines`, `neutralize-sweep`, `experiment summarize|compare|set-status|conclude`, `db validate|rebuild`).

## Config & Scoring Rules

- Default to `data.dataset_variant = "non_downsampled"`. Record any `downsampled` override explicitly in `EXPERIMENT.md`.
- Specify explicit `data.benchmark_source` when no active shared benchmark exists.
- **Raw vs. benchmark-neutralized predictions:** When a training regime writes both benchmark-neutralized `predictions.parquet` and raw `predictions_raw.parquet`, never compare across the two scales. Score matched prediction files and publish matched comparisons in `analysis/fold-comparisons.json`.
- **Dashboard comparison publication:**
  - Publish held-out comparisons in `analysis/fold-comparisons.json` (group display name → mapping of candidate labels to `metrics.json` paths relative to `analysis/`, primary comparison group first).
  - For custom-harness Unity experiments that score canonical full-history (`>= 500` dates) predictions outside `numereng run train`, also publish the scored comparison parquets (`neutral_benchmark_contribution.parquet`, `ncorr.parquet`, `neutral_churn.parquet`) into `<store>/runs/` + SQLite + `experiment.json` via `numereng store publish-unity-eval --experiment-id <id> --comparison-dir <dir> ...` so the experiment appears in the workspace `/experiments` Frontier, Progress, Performance, and Run Ops views.
  - Keep `<store>/experiments/benchmarks.json` in automatic mode unless explicitly overriding baselines.

See `references/` and `assets/` in this skill folder for config schemas and templates.
