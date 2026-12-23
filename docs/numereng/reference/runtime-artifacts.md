# Runtime Artifacts & Paths

This page describes where numereng writes durable runtime state and which files matter when you are debugging, comparing runs, or operating agents against the workspace.

## Workspace Model

The repo checkout is the workspace.

The workspace profile selects the runtime root. In this checkout it is:

- `.numereng/`

Repo-local extension roots live under:

- `src/numereng/features/models/custom_models/`
- `.numereng/experiments/<id>/agentic_research/PROGRAM.md`
- `.agents/skills/` for tracked agent skills

## Store Roots

Important top-level paths under `.numereng/`:

- `numereng.db`
- `runs/`
- `experiments/`
- `datasets/`
- `submissions/`
- `cache/`
- `tmp/`
- `remote_ops/`
- optional `hpo/`
- optional `ensembles/`
- optional `analysis/live_calibration/` for aggregate local-versus-live reports

## Run Artifacts

Canonical files under `.numereng/runs/<run_id>/` include:

- `run.json`
- `runtime.json`
- `run.log`
- `resolved.json`
- `results.json`
- `metrics.json`
- `score_provenance.json`
- `artifacts/predictions/*.parquet`
- `artifacts/checkpoints/manifest.json` (CV input identity and committed fold checksums/metadata)
- `artifacts/checkpoints/fold_<index>.parquet` (completed CV folds, zero-based index)
- `artifacts/scoring/*`
- `artifacts/model/model.pkl`
- `artifacts/model/manifest.json`

Fold checkpoints are saved before fold scoring callbacks. Repeating the same
unfinished training command reuses matching, intact checkpoints and then
assembles the canonical prediction parquet. Temporary or uncommitted files are
ignored. Checkpoints are not consumed as final predictions by serving or the
dashboard. See [resuming interrupted CV](../workflows/training.md#resume-interrupted-cv-training)
for identity checks and lock recovery rules. LightGBM identities also bind the SHA-256
of the actual loaded native library; same-version CPU/CUDA builds cannot reuse
each other's completed folds.
Completed fold predictions are released from RAM during training and reloaded
for final assembly; checkpoint integrity is checked again on each read.
An explicitly reviewed implementation migration may record `identity_migrations`
in the checkpoint manifest. Each record must identify the original manifest
backup, exact source changes, validation evidence and unchanged fold checksums.
Ordinary training never approves a migration or relaxes identity checks.

## Experiment Artifacts

Canonical files under `.numereng/experiments/<experiment_id>/` include:

- `experiment.json`
- `EXPERIMENT.md`
- `EXPERIMENT.pack.md`
- `configs/*.json`
- `run_plan.csv`
- `run_scripts/*`
- `submission_packages/<package_id>/*`
- `agentic_research/*`
- `hpo/<study_id>/*`
- `ensembles/<ensemble_id>/*`

Archived experiments move to:

- `.numereng/experiments/_archive/<experiment_id>/`

## Dataset And Baseline Artifacts

Key dataset locations:

- `.numereng/datasets/<data_version>/train.parquet`
- `.numereng/datasets/<data_version>/validation.parquet`
- `.numereng/datasets/<data_version>/downsampled_full.parquet`
- `.numereng/datasets/<data_version>/downsampled_full_benchmark_models.parquet`
- `.numereng/datasets/<data_version>/features.json`
- Unity's matched `train_neutralizer.parquet`, `validation_neutralizer.parquet`,
  and split benchmark-model sidecars under the same version root

Downsampled artifacts are Classic-only. Unity preserves complete dated universes;
see [Unity](../unity-readiness.md).

Named baselines live under:

- `.numereng/datasets/baselines/<baseline_name>/`

The promoted shared active benchmark lives under:

- `.numereng/datasets/baselines/active_benchmark/predictions.parquet`
- `.numereng/datasets/baselines/active_benchmark/benchmark.json`

## Submission snapshots and calibration

- `.numereng/submissions/<model>/submission.json`: model identity, upload provenance,
  and refresh metadata
- `.numereng/submissions/<model>/live_rounds.parquet`: saved live-round score data
- `.numereng/analysis/live_calibration/calibration_rows.parquet`
- `.numereng/analysis/live_calibration/calibration_observations.parquet`
- `.numereng/analysis/live_calibration/report.json` and `manifest.json`

These are runtime data, separate from distilled findings under
`.numereng/notes/__RESEARCH_MEMORY__/scoring/`. See [Submissions](../workflows/submission.md#saved-submissions-and-live-calibration).

## Cloud and compatibility state

Cloud orchestration uses `.numereng/cache/cloud/<provider>/...`. Legacy execution and
pulled-cache compatibility paths may also exist:

- `.numereng/remote_ops/`
- `.numereng/cache/remote_ops/`

Cloud pull archives are staging artifacts. Durable run provenance still lands under `.numereng/runs/<run_id>/`.

Dashboard SSH profiles monitor independent stores without copying their complete
runtime trees. These compatibility directories do not imply a remote-control CLI.

## Research knowledge

Repo-local notes live under:

- `.numereng/notes/`

The collection is configured independently of the runtime store. Its current
understanding and durable learning are organized under:

- `.numereng/notes/__RESEARCH_MEMORY__/CURRENT.md`
- `.numereng/notes/__RESEARCH_MEMORY__/topics/`
- `.numereng/notes/__RESEARCH_MEMORY__/experiments/<experiment_id>/`
- `.numereng/notes/__RESEARCH_MEMORY__/scoring/`
- `.numereng/notes/hypotheses/`
- `.numereng/notes/research/`
- `.numereng/notes/research/research-briefs/`
- `.numereng/notes/reference/`
- `.numereng/notes/sources/`
- `.numereng/notes/archive/`

Keep execution configs and full reports under their owning `.numereng/experiments/<id>/`.
Research findings distill those results. The [workspace profile](workspace-profile.md)
defines the paths used by the reader and tools.

## Path Rules

- Treat filesystem artifacts as canonical; SQLite is an index over them.
- Keep experiment work inside one experiment root instead of spreading configs and reports around the repo.
- Use `--workspace` only when you intentionally want to target another checkout’s `.numereng/` store.

## Read Next

- [Project Layout](../getting-started/project-layout.md)
- [Store Operations](../workflows/store-ops.md)
- [Experiments](../workflows/experiments.md)
