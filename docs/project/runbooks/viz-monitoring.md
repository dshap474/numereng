# Viz monitoring

## Symptoms

- `/healthz` fails
- `/experiments` or experiment detail pages show stale state
- run detail charts are missing even though a run finished

## First checks

1. Start the dashboard with `numereng viz` from the workspace root. For source development, `just dev` prints `http://numereng.localhost:5173` (or the next available web port) without opening a browser. Use `DEV_OPEN=1 just dev` to open it explicitly. No proxy or certificate setup is needed.
2. Confirm the API health check: `http://127.0.0.1:8502/healthz` (or the API port printed by `just dev` and recorded in `viz/ports.env`).
3. Inspect the backend stdout/stderr for the running `numereng viz` process. If you launched via `just dev`, inspect `viz/api.log` and `viz/vite.log`.
4. Confirm the underlying run artifacts exist under `.numereng/runs/<run_id>/`.

## Contract reminders

- Viz is monitor-only; launch/control flows remain CLI/API-driven.
- Progress state is backend-owned and sourced from lifecycle/store data.
- Persisted scoring artifacts are the preferred source for run charts.

## Agentic research artifacts

The experiment page's **Research** tab reads the research loop's existing files
directly. It does not require run indexing and does not launch, resume, score, or
close out research. The current source refreshes while the tab is visible.

Paths below are relative to the experiment directory:

| Artifact | Dashboard use |
| --- | --- |
| `agentic_research/PROGRAM.md` | Original research intent, shown in the document reader. |
| `experiment.json` metadata | Round budget, frozen objective, and payout target. |
| `agentic_research/state.json` | Controller status, consumed slots, pending round, best recorded run, and final recommendation. |
| `agentic_research/journal.jsonl` | Ordered round outcomes, including failed attempts, recovery, every seed, proposed changes, agent identity, and finish decisions. |
| `agentic_research/rounds/rNNN.md` | Latest saved agent memo and machine result for the selected round. Earlier attempts remain visible in the journal. |
| `configs/*.json` | Existing baseline and generated training configurations. |
| `agentic_research/closeout/evidence_summary.json` | Saved closeout evidence in the document reader. |
| `agentic_research/closeout/EXPERIMENT.closeout.md` | Final research memo. |
| `agentic_research/closeout/holdout_result.json` | Sealed holdout score, kept separate from search scores. |
| `agentic_research/SCOUT.md` | Optional externally supplied research digest. |

`EXPERIMENT.md` remains the narrative displayed under **Analysis**. Optional
`rNNN.debug.*` files and `closeout/finalize_response.md` remain diagnostics on disk;
they are not treated as round memos or outcomes.

For saved evidence under `analysis/<archive>/experiment/`, the artifact source
selector offers snapshots whose manifest and controller state match the experiment
ID. Snapshot selection is explicit and labeled. The reader never merges snapshots
with current research or promotes them into live state. If only `PROGRAM.md` exists
in the normal folder, the current view reports that controller state is unavailable.

The read-only endpoints are `GET /api/experiments/<id>/research` and
`GET /api/experiments/<id>/research/document?document=<listed-artifact>`. Both accept
the existing remote `source_kind` / `source_id` parameters and an artifact `source`
(`current` by default, or a snapshot ID returned by the first endpoint). A remote
target must have the matching Viz reader installed; unsupported remote reads are
shown as errors rather than replaced with local data.

Invalid or partially written journal lines produce visible warnings while valid
history remains available. Missing counts and scores stay unknown. Reads are
confined to listed experiment artifacts, limited to 8 MiB per file, and never
modify research state. Generated memos render without active HTML or embedded media.

## Common recovery paths

- Use the `http://numereng.localhost:<port>` URL printed by `just dev`, including the port. Old HTTPS bookmarks no longer apply.
- If charts are missing for older runs, backfill canonical scoring artifacts through store tooling.
- If monitor state is stale, inspect lifecycle reconciliation before changing frontend code.
- If the API is healthy but the UI is stale, inspect the read-only backend routes before touching Svelte code.
