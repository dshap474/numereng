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

## Common recovery paths

- Use the `http://numereng.localhost:<port>` URL printed by `just dev`, including the port. Old HTTPS bookmarks no longer apply.
- If charts are missing for older runs, backfill canonical scoring artifacts through store tooling.
- If monitor state is stale, inspect lifecycle reconciliation before changing frontend code.
- If the API is healthy but the UI is stale, inspect the read-only backend routes before touching Svelte code.
