# Applications

- Monitoring is read-only. Never add training, upload or staking controls, and never sync or share full runtime stores between machines.
- `experiment_id` is not unique across stores. Key experiment and live-experiment rows by `source_kind:source_id:experiment_id`, and keep the source on detail links.
- `/api/experiments/overview` is the only source of truth for Live Ops (`/live`); only its paged history reads `/api/run-jobs`. Never overlap overview polls: a slow SSH snapshot can lose to a newer request and leave the page stale.
- Page freshness is the overview's `generated_at`, never an experiment timestamp. A remote `state = live` means its snapshot fetch succeeded, not that runs are live.
- Never mix v5 (`classic-v5-v1`) and v6 (`classic-unity-v1`) scores in one view.
- Keep the last successful data through a failed refresh, and discard responses that belong to a previous experiment or source.

## Delivering a dashboard change

- After changing frontend source, run `pnpm check` and `pnpm lint` in `apps/web`, then `just sync-packaged-viz` from the repository root. Commit the source and `src/numereng/assets/viz_static/` together. Data-only updates use the existing build.
- Verify the served build: `/_app/version.json` matches the committed packaged version, and the affected route shows what the API returns for the intended store.
