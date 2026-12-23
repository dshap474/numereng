# Full-feature LightGBM on Windows

This retained workflow runs on Windows. Use the [installation guide](getting-started/installation.md)
for this checkout's normal execution host and dispatch commands.

Use `scripts/lgbm_cpu/train.py` for memory-bounded full-feature CPU CV and full-history refits on a Windows host. This is an explicit workflow; the ordinary `numereng experiment train` command does not acquire these process and memory controls by itself.

For full-history work, first build and validate the isolated native runtime described under **Native scratch optimization for full-history fits**, then use `scripts/lgbm_cpu/launch.py` with `--native`. The stock wheel failed the 6.76-million-row full-history build under the same memory cap. The commands below also document the original CV path.

## Setup and commands

Run from the Windows repository root with the repo environment (`uv sync --extra dev`). The adapter checks for LightGBM **4.6.0**, the version validated for its disk-backed Sequence sampling. Do not silently upgrade that private API. `psutil` is a declared development dependency for memory supervision.

Create an experiment normally and put its JSON config under `.numereng/experiments/<id>/configs/`. Run preflight first:

```powershell
uv run python scripts/lgbm_cpu/train.py --config .numereng/experiments/<id>/configs/<recipe>.json --preflight --score-era-start 313 --score-era-end 1142
```

Preflight checks source/config hashes, native fold populations, benchmark coverage and prediction parity against the normal wrapper. The parity fixture includes more than 200,000 rows so binning actually samples rows. It builds with four threads and fits with twelve. A successful preflight is not proof that a larger model will fit.

Start one authorized recipe with the same command, omitting `--preflight`. Each invocation creates a fresh attempt under the experiment's `analysis/` directory. `--work` can name that attempt explicitly; never reuse an existing attempt for an automatic retry.

The era arguments are an explicit scoring restriction, not a training restriction. For the Cyrus60 full-feature search use 0313–1142, with BMC200 evaluated on 0943–1142. Do not drop that restriction when rescoring this experiment. For other experiments choose the scoring population from their design; omitting both arguments requests the ordinary scoring population. Do not rank partial-coverage MMC as if it covered the full period; inspect `score_provenance.json`.

## Supported contract

- Windows CPU, canonical `LGBMRegressor`, `feature_set: all`, non-downsampled train-plus-validation data, `era`/`id` columns, native `purged_walk_forward` or `full_history_refit` profile.
- JSON model parameters explicitly include `device_type: cpu`, `force_col_wise: true`, `n_jobs: 12`, and a positive `n_estimators`.
- Resources: `parallel_folds: 1`, `max_threads_per_worker: 12`; scoring policy `none` because the guarded workflow invokes final scoring after assembly.
- Features must be native `int8`. No all-twos-to-NaN preprocessing, custom `x_groups`, GPU backend or row-wise histogram mode in this command.
- Explicit benchmark path and an available meta-model file. Missing labels are excluded consistently; wholly unlabeled eras need not appear in predictions.
- The source datasets and code remain frozen for the entire attempt. Changing them causes the next stage to stop.

## Resource behavior

The supervisor remains small. Preparation, dataset construction, training, prediction and final result assembly each run in a fresh child process. Completed folds stay on disk; the parent does not accumulate OOF DataFrames while another fold trains.

Dataset construction uses **four threads** and reads only the target column from training metadata. It samples through bounded disk-backed buffers, preserving the native sample indices, feature order and binning parameters. Training uses **twelve threads** and column-wise histograms. Each fold builds its own binary, so changing binning or minimum-child parameters cannot accidentally reuse an incompatible binary. Explicit recovery may reuse a binary only after checking parameter, feature-order, label, source and artifact identities.

The entire process tree has a **22 GiB committed-memory cap**, plus an aggregate RSS stop at 22 GiB. The supervisor records current private commitment, peak Windows job commitment, RSS and free physical RAM separately. It stops below **4 GiB free system RAM** and requires **8 GiB free** before each stage. Dataset preparation/build also require disk headroom (100 GiB initially, 64 GiB before heavy stages). Working-set trimming can evict pages; it does not reduce the committed-memory limit.

There is one guarded CPU job per checkout. Workers use below-normal priority, a six-hour stage timeout and kill-on-supervisor-exit jobs. Never raise the cap to make a recipe fit. New dataset sizes, larger trees and full-history production fits need a separate maximum-size capacity check.

## Monitoring, stopping and recovery

Read the attempt's `status.json`, `active-stage.json`, per-stage logs/status receipts, and `fold-NN/progress.json`. The canonical run is assembled through the normal experiment CLI only after all fits finish, so the dashboard does not display this launcher as an ordinary active training run during fitting.

Create an empty `STOP` file in the attempt or experiment directory to cancel. Do not delete the completed folds. A failed stage ends the attempt; it does not launch another recipe or retry automatically. Models, predictions, labeled metadata, hashes and receipts are retained. Completed-fold raw matrices, samples and temporary binaries are removed only after prediction completion.

After a failure, verify saved model/prediction hashes and exact labeled IDs, era values, targets and fold assignments before reusing outputs. Preserve the previous canonical failure evidence. Finish through native experiment/store APIs; do not fabricate successful manifests or edit SQLite rows manually. An era with no finite target labels is correctly absent, but missing labeled rows must fail validation.

For SSH launches, detach the supervisor from the SSH job using Windows `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`, with stdin redirected and logs under the attempt. The supervisor establishes its own bounded job. Verify that its worker is still alive after SSH disconnects; a successful process-spawn response alone is insufficient.

Completed results stay in the remote store; read them there or through the dashboard.

## Validation evidence

The Cyrus60 full-feature baseline completed seven folds and native discovery scoring. The final fold had **5,840,912 training rows**, **3,555 features** and **3,000 trees**. Isolated training peaked at **20.637 GiB committed memory**, with at least **6.719 GiB free RAM**. The earlier four-thread maximum-fold dataset build also completed under the 22 GiB guard. These establish this recipe's capacity; they do not guarantee capacity for every LightGBM configuration.

The reusable builder itself was validated on the same maximum fold on 2026-09-24: **5,840,912 rows × 3,555 features**, four build threads, **447.1 seconds**, **20.124 GiB peak committed memory**, **14.006 GiB peak RSS** and **7.167 GiB minimum free RAM**. It completed with exit code 0 under the unchanged 22 GiB cap. Receipts are in the experiment’s `analysis/reusable-max-build-v1/`; this was dataset construction only and did not retrain the baseline.

Regression tests live in `tests/unit/scripts/test_lgbm_cpu.py`. They cover native prediction parity through a four-thread-built binary, unchanged twelve-thread fitting, labeled-population integrity, rejection of unsafe resource settings, frozen-source checks, stage ordering and termination when system RAM drops below the safety floor.

## Native scratch optimization for full-history fits

LightGBM 4.6.0 allocates both packed four-bit bins and an equally sized odd-row
scratch buffer during construction. The stock binary loader also retains that
scratch. At 6.76 million rows this exceeds the 22 GiB budget for the full feature
set. `mapped_scratch.hpp` changes only the temporary buffer's storage: Windows
file-backed mappings replace pagefile-backed allocation. Row writes and the final
bin merge are unchanged. Scratch is released after merging and before binary load;
delete-on-close handles clean up temporary files when a worker exits or is killed.
The ordinary installed LightGBM remains untouched.

Build once in WSL, using MinGW's **POSIX** cross compiler and CMake 3.31.6. The
builder downloads a SHA256-pinned 4.6.0 source archive, applies a checked patch,
builds with two workers, and records source, header, compiler, DLL and Python-file
identities in `manifest.json`. Use a fresh build directory for each version.

```bash
# One-time WSL compiler setup, if absent:
sudo apt-get install --no-install-recommends g++-mingw-w64-x86-64-posix

# Run with a live WSL connection until completion (systemd alone does not keep WSL alive).
sudo systemd-run --wait --pipe --uid="$(id -un)" --gid="$(id -gn)" \
  -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=200% -p RuntimeMaxSec=1200 \
  "$HOME/.local/bin/uv" run --no-project --with cmake==3.31.6 python \
  <windows-repo-in-wsl>/scripts/lgbm_cpu/build_native.py --output <new-linux-build>
```

Copy the generated `python/` directory and `manifest.json` into a new local-only
Windows directory such as `.numereng/cache/lgbm-native/<build>/`. Do not replace the
installed wheel or copy a Linux `.so` in place of the generated Windows DLL.

Validate on Windows before using the build:

```powershell
.venv/Scripts/python.exe scripts/lgbm_cpu/validate_native.py `
  --native .numereng/cache/lgbm-native/<build> `
  --output .numereng/experiments/<id>/analysis/<new-native-validation>
```

The gate compares stock, patched ordinary-memory and patched mapped-memory
runtimes in separate processes. Fixtures cover odd/even row counts, one/four build
threads, twelve fit threads, sparse/constant/missing features, a population larger
than the binning sample, and binary reload. Bin counts, tree dumps and predictions
must match exactly. Fixtures use deterministic mode for reproducible comparisons;
production model settings are not changed. Only successful comparisons create a
`validation.json` tied to the exact manifest. The normal runner refuses a changed
DLL, changed Python package or missing/mismatched validation evidence.

For either CV or full-history configs, launch from the Windows repository root:

```powershell
.venv/Scripts/python.exe scripts/lgbm_cpu/launch.py `
  --native .numereng/cache/lgbm-native/<build> `
  --config .numereng/experiments/<id>/configs/<recipe>.json `
  --work .numereng/experiments/<id>/analysis/<new-attempt>
```

Add `--preflight` for startup checks only. Preserve the experiment's explicit era
limits for CV. Full-history runs reject scoring-era limits and persist in-sample
predictions plus a native fitted-model artifact; they do not calculate new OOF
scores, create a package, upload or submit. Package/pickle validation follows
separately. The runner now supports this profile directly; experiment-specific
production launchers are historical evidence, not the reusable entrypoint.

All existing memory, disk and timeout limits remain active. Below 6 GiB free RAM,
the supervisor records the largest memory consumers once; below 4 GiB it stops.
Full-size build and training receipts are required before claiming capacity for a
new workload. A parity fixture alone never establishes full-size capacity.


## Completed full-history capacity proof

On 2026-09-27 Pacific, the mapped-scratch workflow completed the Cyrus60 seed43
production refit: **6,761,186 labeled rows × 3,555 features × 3,000 trees**. Dataset
construction took **463 seconds** at **12.390 GiB peak commitment**. Training took
**4,947 seconds**; the entire staged run peaked at **12.725 GiB**, under the
unchanged 22 GiB cap. Minimum free RAM was **4.868 GiB** during construction and
**15.597 GiB** during training. Keep those guards for every future recipe.

Prediction and native assembly completed with all labeled rows and exact saved
adapter serialization comparisons. Run `794ba5ef4466` is FINISHED. Its hosted
pickle passed explicit Python 3.12 isolated smoke with pinned serving dependencies,
plus separate stock-runtime ranked-output comparisons on 24,576 historical rows
and reordered feature columns. This establishes capacity and sampled serialization
consistency for this recipe; full-history predictions are in-sample, and these
checks do not establish live model quality. Evidence lives under the experiment's
`analysis/production-seed43-v4/` and `analysis/production-seed43-pickle-validation-v2/`.

Lightweight pullback preserves explicitly deferred scoring: an absent scoring
directory is allowed only when the required metrics record says scoring was
disabled. Missing scored artifacts and permission errors still fail. Package smoke
checks now select the Python version named by the hosted runtime label explicitly.
