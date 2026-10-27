# Allocation research

A shared, read-only engine for comparing weekly allocations on saved scores. The
Portfolio tab calls this engine through the local viz API. It has no staking,
submission, wallet, or order-placement integration.

```python
from numereng.features.allocation import ReplayConfig, load_allocator, replay

allocator, source_hash = load_allocator("equal_weight")
result = replay(observations, allocator, as_of=snapshot_time,
                config=ReplayConfig(lookback=20))
```

`Observation` contains a model name, round, timezone-aware opening and score
availability timestamps, and a finite resolved score (or `None`). Inputs must
have unique model/round keys and consistent round timing across models.

## Custom allocators

Copy `custom_allocators/template_allocator.py` to a new lowercase snake-case
Python filename in the same directory. Define `allocate(context)` and return a
mapping of eligible model names to weights. Listing discovers filenames without
importing them. Selecting an allocator executes trusted local Python: this is
an extension mechanism, not a sandbox. The local dashboard should not be exposed
to untrusted users.

The template and equal-weight allocator are public. Other files in that directory
are gitignored, excluded from wheel and source distributions, and rejected by
OSS preflight if accidentally tracked. Keep configurations and replay receipts
under `.numereng/experiments/<id>/`. Ignored code needs a separate private backup.

Context contains only the last `lookback` available observations for each eligible
model, previous target weights, idle paper capital, locked positions and the
request's JSON parameters and optional score metric identifier. Histories and weights are immutable. Custom code owns
its parameter validation. Returned weights must be finite, nonnegative, name only
eligible models and sum to at most one. The remainder is cash. Invalid output
fails the replay; the engine does not silently normalize or substitute weights.

## Timing and capital

Decisions occur Monday at 00:00 UTC. Only scores available strictly before the
decision enter history. At least two models need full warmup. Target weights apply
to new rounds throughout the week. Each round receives up to the configured
budget, reduced if idle capital is insufficient. Allocated principal remains
locked until that round's availability timestamp, then returns unchanged to cash.
Existing positions are never rebalanced. The equal-weight baseline has a separate
book with identical initial capital and round budget. Turnover includes cash.

Both score sums use the entire eligible universe's complete resolved outcomes.
Missing outcomes are excluded for both strategies, even when one assigned zero
weight. Partially funded allocations contribute proportionately; cash contributes
zero. These are cumulative score units per requested round budget, **not NMR
returns**. Fees, burns, payouts and stake-setting delays are not simulated.
Evaluation starts with fresh capital and no positions; earlier history supplies
warmup only. Ledger snapshots and final idle/locked totals accompany results.

## Saved-submission adapter and limits

The viz adapter separates legacy rounds before 1343 (20-day metrics) from rounds
1343 onward (60-day metrics). BMC is scoped to that regime too. It rejects a
mismatched metric. Date-only resolution becomes available the next UTC day;
unknown timing is excluded. Current-upload selection uses the latest recorded
upload start; unknown upload starts are excluded. The as-of cutoff is the oldest
selected saved snapshot, not wall-clock time. Future openings are excluded.

The response/export includes the request, source upload IDs and dates, allocator
source hash and observation hash. Hashes identify inputs; they do not preserve
private code or replace frozen source artifacts. Imported private dependencies
are not covered by the allocator-file hash and must be frozen separately for
reproducible research.

Saved final scores can be revised, and the selected model universe is known today.
This is retrospective research with date gating, not original point-in-time or
prospective evidence. A staking simulator would require a separately validated
payout and settlement model plus actual stake-setting delays. Live execution
requires a separate explicitly authorized integration.

The Portfolio API accepts an optional comparison allocator and its own parameters.
Both selected allocators run on the same loaded observations, metric, dates,
universe and capital configuration, alongside the equal-weight baseline. The
API verifies matching evaluated rounds; charts, weight CSV and JSON receipts
include the comparison. Each allocator owns a separate principal ledger.
