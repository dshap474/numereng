# Dashboard architecture

## Overview

`viz` is numereng’s workspace monitoring package.

Application code lives under `apps/api` and `apps/web`. This checkout selects `.numereng/`
for runtime artifacts and root `.numereng/notes/` for knowledge through the
[configuration reference](../../docs/numereng/reference/configuration.md). Follow the
[workspace guide](../../docs/numereng/index.md) for execution and deployment.

It is intentionally read-only. It does not own run execution, store mutation, or remote state replication. Its job is to present one consistent monitoring surface over multiple independent numereng stores.

## High-Level Shape

```text
local browser
    |
    v
React mission control (`apps/web`)
    |
    v
FastAPI backend (`apps/api/numereng_viz`)
    |
    +--> local store snapshot
    |      `build_monitor_snapshot(store_root=...)`
    |
    +--> SSH remote snapshot(s)
           `ssh <target> ... numereng monitor snapshot --json`
```

## Why Federation Exists

Numereng stores are SQLite plus filesystem run state. That is a good fit for one machine, but a bad fit for live multi-machine replication.

So `viz` uses federation:
- each configured source owns its runtime store
- the local backend fetches a normalized snapshot from each store
- the UI renders one merged overview
- run artifacts remain with their owning store under `.numereng/runs/<run_id>/`; a thin authoring checkout can hold only report and configuration text

This avoids:
- SQLite-over-network problems
- active lifecycle replication and cross-machine DB coupling
- accidental cross-machine state corruption

## Backend Layers

### `apps/api/serve.py`

Tiny launcher shim. No business logic should live here.

### `apps/api/numereng_viz/services.py`

Thin orchestration layer. For mission control it does:
- local snapshot build
- remote snapshot fetch
- merged overview return

### `apps/api/numereng_viz/monitor_snapshot.py`

This is the core mission-control integration layer.

Responsibilities:
- build one normalized store snapshot
- decorate entries with source metadata
- fetch SSH remote snapshots
- merge local + remote experiments/live activity
- canonicalize duplicate local+remote experiment ids into one local-primary row with remote overlay metadata
- emit one merged overview payload with `generated_at`

Important invariants:
- remote source success does not imply remote live runs
- overview merge must preserve remote-only rows but collapse exact local+remote experiment-id matches into one canonical local row
- merged overview must emit a current `generated_at`

### `apps/api/numereng_viz/store_adapter.py`

Local store reader and overview builder for one store.

Important invariants:
- live rows come from real lifecycle/cloud state, not stale active-looking jobs
- experiment attribution may be synthesized when remote/external config runs have no indexed experiment row
- config labels must tolerate Windows-style paths
- local-first detail reads treat canonical local artifacts as the hot path and do not probe remote overlay metadata on successful local reads; explicit remote-source requests and genuine local misses still fall through to pulled-cache compatibility and then SSH fallback

### Submissions surface

`/api/submissions` lists one entry per folder under `.numereng/submissions/<model>/`. Each entry carries the raw `submission.json` as `metadata` plus a derived `summary`; `/api/submissions/{model}` adds every `live_rounds.parquet` column as `rounds`. `/api/submissions?include_rounds=true` returns every model's detail payload in one response (cached by submission file stats), and `/api/submissions/calibration?include_rows=false` omits the per-round rows table while keeping `row_total`.

`summary` includes derived deployment/provenance fields so the list view never has to dig into `metadata`:

```text
uploaded_at, live_started_at, live_ended_at, upload_id
data_version, docker_image, pickle_path
source_experiment_id, source_package_id, source_package_path
pulled_at, refresh_status, refresh_source
latest_resolved_round, latest_scored_round_number
upload_count, has_upload_metadata
```

Important invariants:
- snapshots written on another machine can be thin (`model_id`/`refresh`/`status` only); every derived field degrades to `null` and `has_upload_metadata` is `false` rather than raising or inventing values
- `latest_round`/`latest_scored_round` stay round rows; the refresh-derived round numbers use the `_number` suffix
- the list payload emits `generated_at` (UTC iso) as the page pulse; the page shows per-model `pulled_at` in the selected-model metadata rather than a header staleness badge

### Docs reader

The Numerai reader uses the mirrored upstream `SUMMARY.md`, then adds unlisted
local `community/*/README.md` indexes and the generated forum archive from the
sibling `docs/numerai-community/` directory, including its private `sources/`
collection. Research links route to these documents in the Numerai reader.
Community, source, and forum document paths
resolve against that archive without editing upstream contents. Refreshing
official docs writes only upstream files inside `docs/numerai/`.

## Frontend Layers

React Router maps the existing URLs in `apps/web/src/App.tsx`; Vite emits a static SPA.
The local `apps/numereng-ui` package owns shared UI primitives, tables, theme tokens,
and WebGPU chart infrastructure. API clients, research transformations and polling
remain in `apps/web`. See [the migration record](REACT-MIGRATION.md).

### `apps/web/src/routes/live/+page.ts`

Initial route load for Live Ops (`/live`).

Important invariant:
- fetch `/api/experiments/overview?include_remote=false` on first load
- start the first history request alongside that overview
- refresh remote-aware overview immediately after hydration only when the initial
  response reports `remote_sources_pending` (or an older API omits that field)
- keep the small Live Ops route eager to avoid a separate lazy-component reveal delay

### `apps/web/src/routes/live/LiveOps.tsx`

Live operations page: runs training now and the queue on the left, a paged
history of every run job (`/api/run-jobs`, 20 per page) on the right, and the
experiment index in a drawer.

Important invariants:
- treat `/api/experiments/overview` as the single source of live, queued and recent state
- allow only one in-flight overview refresh at a time
- hold the last good snapshot on failure
- keyed lists must be source-aware
- poll every 10 seconds while visible, not from the root shell; the header pulse is `generated_at`

### `apps/web/src/routes/experiments/RunsWorkspace.tsx`

Workspace-wide view of every run (`/experiments?version=v6|v5&scope=dev_764|lockbox|legacy_915&tab=…`). It reads
`GET /api/runs?scoring_contract=…` (which lists every indexed run in the local
store with its experiment name, config label, and `evaluation_partition`, cached server-side until the
runs or metrics tables change) plus `GET /api/eval/summary` (read-only Unity Eval v2 calendar, Lockbox budget/ledger, and Stage-1 summary, degrading gracefully when absent). The version switch is a hard partition: v6 uses
`classic-unity-v1` (Jupiter60, NBMC/NCORR) and v5 uses `classic-v5-v1` (CORR/BMC/MMC).
Inside `v6 · Jupiter`, a second hard non-mixing **Evaluation scope** switcher isolates runs by `evaluation_partition` (`dev_*` -> `Dev-764`, `lockbox_*` -> `Lockbox-135+`, unset/other -> `Legacy 915w`); automatic experiment benchmarks (`apps/api/numereng_viz/benchmarks.py`) enforce the same partition bucket isolation. `Dev-764` defaults to full-window `Dev-764` NBMC (with a secondary `Recent Dev 200d` toggle), `Lockbox-135+` locks to the full Lockbox window and displays the `K = 15` cycle budget (with a sealed empty state while `0/15`), and `Legacy 915w` retains `NBMC200` as primary.
Tabs reuse the experiment components: Analysis (`UnityAnalysis` without
benchmarks; v5 benchmark-similarity and payout-proxy charts), Research
(`.numereng/notes/<version>/` memory), Progress (record frontier of seed-averaged primary NBMC
per config for the active scope, or BMC200 for v5) and Run Ops (sortable table with per-scope column preferences plus run detail). An
experiment filter narrows every tab. Remote-only stores are not included.

v6 assumes Numerai's January 1, 2027 payout rules are in force: NBMC replaces
NCORR (roughly a × NBMC + b × NMMC, multipliers unannounced) and positive payouts
are cut by the neutral-churn penalty `min(1, 2 / (1 + exp(10 × (churn − 0.10))))`.
NMMC needs the unpublished Meta Model, so `routes/experiments/payout.ts` ranks
seed-averaged configs (label stripped of `.json`, a leading `rNN_` and a trailing
`_sNN`) by local NBMC200. That drives the experiment sidebar, the Progress tab and
the default Run Ops sort.
Run Ops highlights NBMC and `neutral_churn[_last_200_dates]_{mean,max,
share_above_threshold,payout_retained}` columns (retention is computed client-side
from the mean when missing); the old `8 × NCORR + 32 × NMMC` estimate survives only
as an unhighlighted "Payout est. (to Dec 31)" column. Analysis has three tabs. Frontier
(`FrontierChart.tsx` via `leadView`, with its chart-guide section via `leadView.guide`):
one dot per seed-averaged config at NBMC Sharpe (x) × local NBMC (y), coloured by neutral
churn (green < 0.08, amber to 0.10, red above, grey until scored), seed-range whiskers;
NCORR, drawdown and payout kept are in the tooltip. Performance: all scored experiments
(best config per experiment, seed-averaged by date via `performanceGroup`, ordered by the
sidebar Best/Recent toggle), with `performanceExtras` adding a Neutral churn metric plotted
as a rolling mean from the `neutral_churn` per-date series. Complementarity
(`ComplementarityLab.tsx` via `trailingViews`, with its own guide snippet): plots all
scored experiments and follows the Best/Recent toggle without changing Frontier or Performance —
per-era NBMC curves (rolling 26w, drawdown, raw, cumulative) with live weighted portfolio
preview (Newey-West 12w Sharpe and compound `g(k=20)`), pairwise temporal `NBMC(t)` correlation
and worst-20% burn gap-fill heatmaps, and non-collinear Risk & Regime scatters (`NBMC` vs
inverted `Max DD`, `NBMC200` vs `NBMC915`, `NBMC` vs `NCORR`). Both Performance and
Complementarity load per-era series in a single batch call via `POST /api/runs/scoring-series`
(mtime-cached in `StoreAdapter`, with fallback to per-run `scoring-dashboard`). `baseViews`
hides the built-in Contribution and Stability tabs on the overview. These `UnityAnalysis`
props (`borderless`, `performanceSort`, `trailingViews`) are opt-in; single-experiment pages
pass none and are unchanged.

Required keys:

```text
experiments      -> source_kind:source_id:experiment_id
live experiments -> source_kind:source_id:experiment_id
recent activity  -> source + job/run identity
```

If the page keys by `experiment_id` only, remote-only rows can still collide with each other. For canonical local+remote duplicates, the backend now collapses them before the frontend sees them.

## Polling and Freshness

Mission control uses a 10-second visible-only poll. When no SSH sources are
configured, the initial local overview is complete and the first poll waits ten
seconds. Configured SSH sources trigger an immediate post-hydration refresh.

Each adapter resolves its workspace layout once. Overview reads select only the
job/lifecycle columns and visible-run execution metadata that the page uses, then
sort the experiment list once. Command-label parsing has a bounded cache keyed by
the command text; job state and experiment data are still read on every refresh.
The API compresses responses of at least 1 KiB when the client accepts gzip.

The critical client rule is single-flight polling:
- start one overview request
- do not start another until the first resolves
- if a request fails, keep the last good snapshot and mark feed state as holding

Why:
- SSH remote snapshots can be slower than local-only responses
- overlapping requests can cause the UI to discard slow successful responses and remain on an older payload

## Pulse Semantics

The mission-control header needs a reliable freshness signal.

Use:
- `overview.generated_at`

Do not rely only on:
- first experiment timestamp
- last activity of a single row

Reason:
- remote and local experiments can be terminal while the overview itself is still fresh
- pulse should represent overview freshness, not just workload freshness

## Debugging Checklist

When a user says “the live run is not showing”:

1. Check backend overview directly:
   - `curl http://127.0.0.1:8502/api/experiments/overview`
2. Check remote snapshot directly:
   - `ssh <target> ... numereng monitor snapshot --json`
3. Check whether the run simply finished before the screenshot:
   - inspect remote `runtime.json`
4. Check for client-side stale tab/session:
   - compare visible `Last pulse` against `overview.generated_at`
5. Check whether the backend collapsed a local+remote duplicate into one canonical row with overlay metadata

## Problems Solved in This Iteration

The federated mission-control work uncovered and fixed these concrete issues:

1. Duplicate local+remote experiment rows
- local and remote stores can both have the same experiment id
- fix: backend canonicalizes to one local-primary row and keeps remote freshness as overlay metadata

2. Fallback-only initial route load
- page initially rendered parent experiments only
- fix: fetch real overview in `+page.ts`

3. Misleading pulse
- header could show stale experiment timestamps instead of current overview freshness
- fix: emit and use merged `generated_at`

4. Overlapping client polls
- slow SSH overview refreshes could be overtaken by the next interval tick
- fix: single-flight polling

5. Remote attribution gaps
- remote/external-config runs needed synthesized experiment rows, Windows path-safe config labels, and a local-first fallback path for pulled cache artifacts

## Future Hardening

Useful next hardening steps:
- add an explicit frontend test that verifies canonical local+remote experiment collapse plus overlay rendering
- add a browser test that simulates a slow overview response and verifies single-flight polling
- expose poll latency in a lightweight debug panel or response header for mission-control troubleshooting
- consider marking the current overview source age directly in the UI when the feed is holding

### Allocation replay

Portfolio's Allocation replay calls `POST /api/submissions/allocation-replay`.
`VizService` reads selected saved submissions through `VizStoreAdapter`; the
`allocation.py` adapter validates regime, upload and snapshot boundaries, then
calls `numereng.features.allocation.replay`. No browser-supplied histories are
trusted. `GET /api/submissions/allocators` lists the public equal-weight baseline
and ignored local plugins. This POST computes a read-only result; it writes no
store or staking state. Plugins are trusted local Python. The browser handles
controls, plots and receipt export; timing, weights and principal accounting
belong to the shared Python engine in `src/numereng/features/allocation/`. Scores
are not NMR returns: fees, burns, payouts and stake-setting delays are not simulated.

An optional comparison allocator runs inside the same allocation request, using
the same mapped observations and replay configuration. Strategies have separate
capital books, and evaluated round IDs must match before a response is returned.
Metric identity is passed to allocator context so extensions can reject
unsupported score types. Private strategy formulas stay in ignored plugins.

### Automatic historical chart references

`GET /api/experiments/{id}/benchmarks` reads the current store's
`experiments/benchmarks.json`. With `{"schema_version": 2, "mode": "automatic"}`,
each request selects the top three eligible native runs by NBMC200, breaking ties
with full-history NBMC and then run ID. No run IDs or cutoff dates are hardcoded.
Finished, complete, non-downsampled native walk-forward runs qualify; capped-row
scouts, incomplete scores, and incompatible training folds are excluded.

Saved provenance must match the chart's observation identities, target/neutralizer
columns, data/scorer versions, and reference-file hashes. Fold comparisons reuse
the selected references' saved scores on exactly the requested dates. Fold-only
experiments use the largest complete matching OOF population and fail closed if
that population is ambiguous. Missing evidence returns an explanation.

Benchmarks defaults on and remembers the browser's visibility preference. Visible
charts poll serially every 15 seconds, independently of the current experiment's
scores. Failed refreshes retain the last references with a warning; navigation
and hidden tabs cancel pending reads. Contribution and Stability highlight a
current-experiment leader once; Performance includes its saved series; Held-out
folds overlays the matched dated scores. Selection remains based on NBMC200 when
switching windows. HTTP responses require revalidation.

Legacy files containing `references`, `pinned_at`, and `comparison_identity` keep
their explicit pinned policy. Both modes are read-only: they do not rescore runs,
change experiment membership, or promote champions. Remote requests use that
source's store and policy.
