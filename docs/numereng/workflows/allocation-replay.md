# Allocation replay

Allocation replay compares weekly model allocations on saved live-round scores.
Open the dashboard's Portfolio view, select at least two models, choose the score
regime and upload scope, then compare an allocator with equal weight. An optional
second allocator uses the same observations and evaluation rounds with its own
paper capital ledger.

This is read-only retrospective research. Results are score units, not NMR returns;
the engine has no staking, wallet, submission, or order-placement integration.

## Inputs and timing

The dashboard reads `submission.json` and `live_rounds.parquet` from
`.numereng/submissions/<model>/`. Refresh those snapshots through the
[submissions workflow](submission.md#saved-submissions-and-live-calibration) before
requesting a newer data view. Replaying does not fetch live scores automatically.

- The saved-snapshot cutoff is the oldest selected model's refresh time.
- The adapter separates rounds before 1343 (`legacy20`) from later rounds
  (`ender60`) and requires the selected metric's horizon to match. BMC is also
  scoped to that regime; this adapter does not provide Unity neutral-score replay.
- Current-upload scope uses the latest recorded upload start. Missing starts or
  unknown round timing cannot be guessed into eligibility.
- Decisions occur Monday at 00:00 UTC. Histories include only scores available
  strictly before that decision; at least two models need the full lookback.
- Date-only resolution becomes available the next UTC day. Future openings and
  unresolved outcomes do not become historical evidence.

## Capital and score accounting

The initial capital and per-round budget are paper principal. Allocated principal
stays locked until the round's availability timestamp, then returns unchanged.
Existing positions are not rebalanced; unfunded weight remains cash. Each strategy
and the equal-weight baseline have separate books with the same capital settings.

Both strategies score the same eligible universe of complete resolved outcomes.
Partially funded allocations contribute proportionately and cash contributes zero.
Turnover includes cash. Fees, burns, payouts, and stake-setting delays are not
simulated. Earlier history supplies warmup only; evaluation begins with fresh capital.

Saved final scores may be revised and today's model selection is known in hindsight.
Date gating does not turn the result into original point-in-time or prospective
evidence. Inspect the evaluated population and missing inputs alongside the score.

## Custom allocators

The public baseline is `equal_weight`. Copy
`src/numereng/features/allocation/custom_allocators/template_allocator.py` to a new
lowercase snake-case filename beside it, then implement `allocate(context)`.
The context supplies immutable eligible histories, prior weights, cash, locked
positions, parameters, and the metric identifier. Return finite, nonnegative
weights for eligible models summing to at most one; invalid weights fail the replay.

Other allocator files are ignored and excluded from public exports and packages.
Keep a private source backup and save replay receipts with the owning experiment
under `.numereng/experiments/<id>/`. Selecting a plugin executes trusted local Python;
it is not a sandbox for untrusted uploads.

## Python and HTTP surfaces

The shared engine is available separately from the root API facade:

```python
from numereng.features.allocation import Observation, ReplayConfig, load_allocator, replay

allocator, source_hash = load_allocator("equal_weight")
# observations contains saved Observation values; snapshot_time is timezone-aware.
result = replay(observations, allocator, as_of=snapshot_time,
                config=ReplayConfig(lookback=20))
```

The dashboard uses `GET /api/submissions/allocators` for discovery and
`POST /api/submissions/allocation-replay` for read-only computation from saved
submissions. A comparison allocator and its parameters belong in that same request.
The JSON receipt records the request, source uploads/dates, observation hash,
allocator source hashes, weights, and capital ledgers. Source hashes identify inputs;
they do not preserve ignored code or its imported dependencies.

Each `Observation` has a model name, round, timezone-aware opening and availability
timestamps, and a finite resolved score or `None`. Model/round keys must be unique and
round timing must agree across models. Saved receipts cover the allocator file's hash,
not its private imports, so freeze those separately for reproducible research.

The contracts are in
[`contracts.py`](../../../src/numereng/features/allocation/contracts.py) and the engine in
[`replay.py`](../../../src/numereng/features/allocation/replay.py). See the
[dashboard architecture](../../../apps/docs/ARCHITECTURE.md#allocation-replay) for the
adapter.
