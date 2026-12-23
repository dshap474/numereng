# Validation

Numereng uses profile-driven era-aware validation. There is no standalone `validation` config block.

## Why Era-Aware Validation

Numerai data is temporal: Classic uses `era`, and Unity uses `date`. Validation must
preserve time ordering and the configured purge gaps.

## Training Profiles

Validation behavior is controlled by `training.engine.profile`:

| Profile | Behavior | Notes |
|---------|----------|-------|
| `simple` | Train on split train sources, evaluate split validation sources | Classic defaults to no purge; Unity uses the target horizon purge |
| `purged_walk_forward` | Purged walk-forward CV over train+validation eras (156-era chunks) | Recommended default evaluation mode |
| `purged_walk_forward_52w` | Purged annual walk-forward CV (`initial_train_eras=156`, 52-era chunks) | Optional lower-staleness walk-forward cadence |
| `purged_walk_forward_104w` | Purged biennial walk-forward CV (`initial_train_eras=156`, 104-era chunks) | Optional faster development walk-forward cadence |
| `full_history_refit` | One-shot fit on full history | Final fit mode; scores are in-sample diagnostics |

## Embargo and Horizon

For `purged_walk_forward*`:

- Walk-forward chunk size is fixed by profile: `156` eras for `purged_walk_forward`, `52` eras for `purged_walk_forward_52w` (`initial_train_eras=156`), and `104` eras for `purged_walk_forward_104w` (`initial_train_eras=156`).
- Optional `data.min_era` and `data.max_era` push chronological era/date filtering down before feature reads; `full_history_refit` rejects `data.max_era`.
- Embargo is horizon-based: `20d -> 8`, `60d -> 16`.
- Horizon resolution uses `data.target_horizon` first, then `target_col` naming.
- Generic `target` means 20 days for Classic and resolves to Jupiter60 for Unity.
- Explicit horizons cannot contradict a target's `_20` or `_60` suffix. Other
  numeric suffixes need an explicit supported horizon; there is no separate
  4-day purge schedule.
- If neither yields a clear horizon, training fails with `training_engine_target_horizon_ambiguous`.

`data.embargo_eras` can increase the effective gap for `simple` and walk-forward
profiles. It cannot reduce the profile's default. Unity `simple` uses the same
horizon defaults (8 or 16 weekly dates); full-history refits use no validation gap.

## Frozen experiment holdouts

`experiment create --holdout-n-eras <n> --holdout-era-gap <n>` requests a reserved
evaluation partition. It freezes when the first predictions are saved, before
post-run scoring. Visible scoring excludes held-out eras, and holdout-enabled
training defers fold diagnostics. Agentic research closeout opens and seals the
reserved partition for its selected recipe; see [Agentic Research](../workflows/agentic-research.md#finish-and-closeout).

## Overfitting Signals

| Signal | Meaning |
|--------|---------|
| High `corr_sharpe` + low `mmc_mean` | Limited meta-model contribution upside |
| Proxy metrics far exceed full-history expectations | Possible selection bias |
| High mean + high std | Unstable era-level performance |
| Very high sharpe on tiny data slices | Often overfit |

## High-Risk Gotchas

- `full_history_refit` metrics are labeled `evaluation_kind: in_sample` and excluded
  from automatic champion selection; they do not establish validation performance.
- Training does not apply row-level subsampling; use dataset-level downsampling when reducing training size.
- Validation behavior is controlled only by `training.engine.profile`; legacy engine parameters are not supported.
