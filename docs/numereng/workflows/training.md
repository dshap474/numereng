# Training Models

Use `run train` when you want one local run that is not primarily managed as an experiment round.

Run these commands on the live-store host; the [installation guide](../getting-started/installation.md)
describes this checkout's dispatch workflow. This page's minimal config is Classic
v5.2. [Unity](../unity-readiness.md) describes v6 identities and neutral scoring.

## Use This When

- you are validating a single config quickly
- you do not need experiment-local reports, run plans, or champion tracking
- you want one run ID linked to one JSON config

For tracked model-development work, prefer [Experiments](experiments.md).

## Prerequisites

- `.numereng/` is initialized
- required Numerai dataset parquet files already exist locally
- your config path ends in `.json`
- Classic benchmark-relative scoring needs an active benchmark or an explicit
  `data.benchmark_source`; see [Baselines](baselines.md)

## Minimal Config

```json
{
  "data": {
    "data_version": "v5.2",
    "dataset_variant": "non_downsampled",
    "feature_set": "small",
    "target_col": "target"
  },
  "model": {
    "type": "LGBMRegressor",
    "params": {
      "n_estimators": 2000,
      "learning_rate": 0.01,
      "num_leaves": 64,
      "colsample_bytree": 0.1,
      "random_state": 42
    }
  },
  "training": {
    "engine": {
      "profile": "purged_walk_forward"
    },
    "post_training_scoring": "none"
  }
}
```

## Train

```bash
uv run numereng run train --config configs/run.json
```

Useful overrides:

- `--output-dir <path>`
- `--profile <simple|purged_walk_forward|purged_walk_forward_52w|purged_walk_forward_104w|full_history_refit>`
- `--experiment-id <id>`
- `--post-training-scoring <none|core|full|round_core|round_full>`

## Resume Interrupted CV Training

Native CV training saves each completed fold under
`.numereng/runs/<run_id>/artifacts/checkpoints/`. Rerun the same `run train` or
`experiment train` command after an interruption. Verified completed folds are
loaded from disk; the first unfinished fold is trained again. This works with
sequential and parallel folds and also recovers after failure during final
assembly or scoring. It does not resume partway through a fold's model fit.
Completed folds are validated one at a time and remain on disk while unfinished
folds train. Their prediction frames are materialized together only for final
OOF assembly; that final assembly still needs memory proportional to the output.

Each fold parquet is committed atomically with its checksum and fold metadata.
The checkpoint identity includes resolved configuration, features, fold layout,
input fingerprints, model/pipeline source and backend versions. Lazy parquet
inputs use path, size, modification time and change time; materialized inputs
and baseline joins use value hashes. Input files must remain immutable while a
run executes. Changed identities and corrupt committed checkpoints stop the
retry rather than mixing incompatible predictions. Python source under numereng
and the custom model's source directory is fingerprinted. Custom model assets
and other external dependencies must be versioned in the config when changed.

Only unfinished runs can resume. A stale lock is reclaimed automatically only
when its owning PID is confirmed dead on the same host. Active, foreign-host
and unknown-owner locks still block training. Completed runs remain protected;
use `run score` to refresh their metrics.

Checkpoints are partial CV outputs, not submission artifacts. Full-history
refits have no fold checkpoints. Runs created before checkpoint support cannot
recover folds that existed only in memory.

## Re-Score A Saved Run

```bash
uv run numereng run score --run-id <run_id>
```

Use `run score` when predictions already exist and you want to rebuild:

- `results.json`
- `metrics.json`
- `score_provenance.json`
- store index rows

For Classic FNC alone, use `--stage fnc`. This preserves existing non-FNC metrics
and does not mark deferred core scoring complete. Full-history refit scores remain
in-sample diagnostics under every scoring stage. See [Metrics](../reference/metrics.md).

## Run Outputs

Successful runs write under `.numereng/runs/<run_id>/`:

- `run.json`
- `runtime.json`
- `run.log`
- `resolved.json`
- `results.json`
- `metrics.json`
- `artifacts/predictions/*`
- optional `artifacts/scoring/*`
- optional `artifacts/model/*`

## High-Risk Gotchas

- training and HPO configs are JSON-only and reject unknown keys
- supported profiles are only `simple`, `purged_walk_forward`, `purged_walk_forward_52w`, `purged_walk_forward_104w`, and `full_history_refit`
- `full_history_refit` is final-fit only; any scores are explicitly in-sample diagnostics, excluded from automatic champion selection
- `round_core` and `round_full` are experiment-oriented policies; `experiment train` scores only the newly finished run. Use `experiment score-round` to explicitly refresh the whole requested round.
- `data.embargo_eras` raises the effective gap for both `simple` and walk-forward profiles; full-history refits use no validation gap
- training requires successful run indexing before the command is considered successful
- Classic benchmark-relative scoring expects an active benchmark unless you configure `benchmark_source.source = "path"`; Unity uses its supplied Jupiter benchmark.

## Read Next

- [Configuration](../reference/configuration.md)
- [Experiments](experiments.md)
- [Runtime Artifacts & Paths](../reference/runtime-artifacts.md)


## Native LightGBM CUDA

Keep `model.type` as `LGBMRegressor` and set `model.device` to `cuda` (or
`model.params.device_type` to `cuda`). CUDA requires a CUDA-enabled LightGBM
native library, compatible NVIDIA driver/runtime and sufficient VRAM. A stock
CPU LightGBM wheel does not supply this learner. Training runs a tiny actual CUDA
fit through the same bounded Sequence path before reading features; a missing or broken runtime fails with
`training_model_cuda_runtime_unavailable`. CUDA fit failures never retry on CPU.
Preview and config hashing do not exercise the GPU. The existing default `gpu`
(OpenCL) behavior and explicit CPU fitting remain unchanged.

**Depth contract:** the unpatched LightGBM 4.6.0 CUDA learner records
`max_depth` but does not enforce it. Apply the depth patch below to reject splits
at or beyond a positive depth limit, using root depth zero as on CPU. Values
`max_depth <= 0` remain unlimited. This affects newly grown trees, including after
configuration resets or continuation; it does not rewrite existing trees.
The separate `num_leaves` limit and other model settings remain unchanged.
Full-history capacity and sustained all-fold behavior require recipe-specific
validation and authorization; a CUDA smoke fit does not establish either.

For LightGBM 4.6.0, apply these four pinned native patches in order before building:
[`cuda-partition-width.patch`](../../../scripts/lgbm_cuda/lightgbm-4.6.0-cuda-partition-width.patch),
[`cuda-bounded-dense-upload.patch`](../../../scripts/lgbm_cuda/lightgbm-4.6.0-cuda-bounded-dense-upload.patch),
[`cuda-stream-dense-bins.patch`](../../../scripts/lgbm_cuda/lightgbm-4.6.0-cuda-stream-dense-bins.patch),
and [`cuda-max-depth.patch`](../../../scripts/lgbm_cuda/lightgbm-4.6.0-cuda-max-depth.patch).
The unpatched CUDA learner can divide by zero when a histogram
partition exceeds its 504-thread column limit, including wide, low-bin Numerai
features. The patch splits partitions at that limit without removing columns or
changing feature values, bins or model parameters. The second patch uploads dense
binned rows through an 8192-row staging buffer instead of allocating another full
host matrix for the GPU partition layout. It copies identical bin values to the
same GPU offsets; sparse uploads keep their upstream implementation. With the
504-column partition limit, staging uses at most 3.94 MiB for 8-bit bins or
15.75 MiB for 32-bit bins, independent of training row count. The third patch
also avoids constructing the full host row matrix for CUDA datasets with ordinary
dense feature groups. It keeps the same histogram metadata and builds the identical
GPU layout directly from the original column-bin iterators in bounded batches.
Sparse and multi-value groups retain upstream construction; CPU learners still
build their normal host bins, even when reusing a CUDA-created Dataset. Original
host column bins and both final GPU allocations remain present. The fourth patch
tracks per-tree leaf depths and uses the existing split-candidate invalidation path
to enforce `max_depth` before choosing the next leaf to split. From the repository root, with
the PyPI source archive downloaded as `lightgbm-4.6.0.tar.gz`:

```bash
echo 'cb1c59720eb569389c0ba74d14f52351b573af489f230032a1c9f314f8bab7fe  lightgbm-4.6.0.tar.gz' | sha256sum -c -
tar -xf lightgbm-4.6.0.tar.gz
patch --dry-run -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-partition-width.patch
patch -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-partition-width.patch
patch --dry-run -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-bounded-dense-upload.patch
patch -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-bounded-dense-upload.patch
patch --dry-run -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-stream-dense-bins.patch
patch -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-stream-dense-bins.patch
patch --dry-run -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-max-depth.patch
patch -d lightgbm-4.6.0 -p1 < scripts/lgbm_cuda/lightgbm-4.6.0-cuda-max-depth.patch
cmake -S lightgbm-4.6.0 -B lightgbm-cuda-build -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build lightgbm-cuda-build --target _lightgbm --parallel 4
```

LightGBM 4.6.0 selects architecture targets from the CUDA toolkit version; verify
that the build includes the installed GPU. Build `_lightgbm` explicitly: the default CLI target conflicts with the
Python package directory in this source archive. Load the resulting CUDA native
library through the isolated runtime used for training. These patches are pinned to
4.6.0; a version upgrade requires fresh source review and CUDA validation.

Use `training.resources.parallel_folds: 1`: CUDA currently permits one fold at a
time; `num_gpu` must also remain 1. Each fold reads selected eras into temporary memory mappings under its run's
`scratch/features/` directory, with a disk check retaining 1 GiB of free space.
Mappings are released and deleted after their final views disappear; an abruptly
terminated process can leave scratch files for later operator cleanup. On Linux,
clean mapped pages are discarded after bounded reads to keep RSS from accumulating.
Labels, identifiers, feature order, floating point values and NaNs retain their
original semantics. Missing/nonfinite labels are removed using narrow metadata
before allocating feature buffers. Parquet decoding retains 32-column groups, bounded
readahead, serial scan order and mapped-page flush/discard boundaries; increasing
the column group is a throughput-versus-buffer-budget choice that needs measurement.
Redundant pre-fit metadata batches are released
before fitting; validation features and their metadata are read after fitting.

The CUDA wrapper uses LightGBM `Sequence` batches and native `train`, then
predicts in 8192-row batches. Float32 features widen exactly to float64 in each
construction batch; this does not quantize features or change the binning recipe.
The bin-construction sample is gathered directly by column using LightGBM's own
sampled row indices and zero/NaN filtering. This avoids duplicate sampled-row
matrices and releases the samples before pushing the full dataset. Sample size,
seeds, values and bin limits are unchanged. The Sequence-construction hook is
private to LightGBM **4.6.0**; other versions fail explicitly with
`training_model_cuda_sequence_version_unsupported` until revalidated.
LightGBM still allocates its full host binned Dataset, its standard bin-construction
sample, CUDA buffers and training temporaries. Mapping raw features does **not**
establish a fixed total RAM/VRAM bound. Use the operator's aggregate process-memory
and minimum-free-RAM guards and capacity-test the largest fold before long fits.
Full-history fitting has a larger capacity ceiling than CV and needs separate
capacity evidence; serving refits still load their prepared full-history frame,
and partial-label or baseline joins can add copies there.

The bounded CUDA path supports the canonical pipeline's `fit(X, y)` plus
`sample_weight`, `init_score`, string `eval_metric`, `feature_name`,
`categorical_feature`, `callbacks` and `init_model`. It explicitly rejects
sklearn `eval_set` families, callable objectives/metrics, noninteger random-state
objects and `class_weight`; use CPU fitting for those interfaces. Numeric features
are required. `nan_missing_all_twos` is rejected for CUDA until that preprocessing
can preserve the same bounded loading behavior. The fitted native Booster remains
available as `booster_` and follows the existing model persistence/hosted export path.

CV checkpoint identities include the SHA-256 of the actual loaded LightGBM native
library in addition to package versions, model/pipeline source hashes, resolved
device/settings and input fingerprints. Replacing a same-version CPU build with a
CUDA build therefore rejects old completed-fold checkpoints. An interrupted fold
restarts from its beginning; completed compatible folds keep their existing atomic
prediction checkpoint behavior.
