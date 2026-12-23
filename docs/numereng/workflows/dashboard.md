# Dashboard and monitoring

Numereng provides a read-only dashboard over the configured runtime store, research
collection, and documentation. The public defaults are `.numereng/` and
`.numereng/notes/`.

## Launch

```bash
just dev
```

Use the printed frontend URL, normally `http://numereng.localhost:5173`. The local API
normally uses `http://127.0.0.1:8502`. Ports can move when occupied; the selected
`DEV_API_URL`, ports, PIDs, and logs are under `.numereng/tmp/dev/`.

Source locations are `apps/web/` for the frontend, `apps/api/numereng_viz/` for the API,
and `apps/api/serve.py` for its development launcher. Stop owned processes with
`just kill`.

An existing API can serve a local frontend:

```bash
VIZ_API_URL=https://host:port just dev
```

The backend can also run directly:

```bash
uv run numereng viz --workspace . --host 127.0.0.1 --port 8502
```

## What the reader uses

- `.numereng/experiments/`: configs and reports.
- `.numereng/runs/`: run and scoring artifacts.
- `.numereng/submissions/`: submitted-model snapshots and live rounds.
- `.numereng/numereng.db`: SQLite index.
- `.numereng/notes/`: research and notes, selected by the workspace profile.
- `docs/numereng/`: maintained workflow documentation.
- `docs/numerai/`: the optional official mirror and preserved local archives.

Local community indexes and forum navigation are added separately from upstream
`SUMMARY.md`. The dashboard reads these artifacts without launching training or
modifying store state.

## Analysis surfaces

- Experiment Analysis and Run Ops read saved scoring artifacts. Classic and Unity
  use different metric contracts; unavailable scores remain unavailable.
- The Benchmarks toggle defaults on across Unity analysis views. Set
  `{"schema_version": 2, "mode": "automatic"}` in the store's
  `experiments/benchmarks.json` to select the top three eligible historical NBMC200
  runs automatically, with full-history NBMC breaking ties. Complete full-population
  walk-forward runs need matching scoring provenance and training folds; sampled
  scouts are excluded. Visible charts refresh every 15 seconds and highlight a
  current-experiment leader once. Explicit legacy pins remain supported. Selection
  is read-only and does not promote a champion.
- Submissions reads saved upload metadata and live rounds. Refresh and calibration
  are explicit [CLI workflows](submission.md#saved-submissions-and-live-calibration).
- Portfolio's [allocation replay](allocation-replay.md) compares weekly allocators
  on saved snapshots with separate paper capital ledgers and receipt exports.
  It does not change stakes or submit models.

## CLI snapshot

```bash
uv run numereng monitor snapshot --json
```

Optional controls include `--workspace <path>` and `--no-refresh-cloud`.
SSH profiles add other stores as read-only sources; see the next section.

## Monitor another machine

A fresh clone runs in single-machine mode: training, storage, and the dashboard share one
store and need no profile. To watch a store on another host, add an SSH profile. The local
dashboard then reads that host's store over SSH, alongside your own. Do not copy the whole
store between machines.

1. Copy a template from `src/numereng/platform/remotes/examples/` to
   `src/numereng/platform/remotes/profiles/<id>.yaml`: `ssh.example.yaml` for Linux or
   macOS (`shell: posix`), `windows.example.yaml` for Windows (`shell: powershell`).
2. Set `repo_root`, `store_root`, and exactly one of `ssh_config_host` or `host`.
3. Put usernames and key paths in environment variables named by `user_env` and
   `identity_file_env`. Never put secrets in the YAML.
4. Run `uv sync` on the remote once, and check that
   `uv run numereng monitor snapshot --json` works there. Raise
   `command_timeout_seconds` (default 15) if the first call is slow.

Profiles are gitignored; do not copy them to the remote. Set `enabled: false` to hide one,
or `NUMERENG_REMOTE_PROFILES_DIR` to use another folder. No dashboard server is started on
the remote. If a host is unreachable, the dashboard still starts and marks that source
unavailable.

## Read next

- [Workspace profile](../reference/workspace-profile.md)
- [Store operations](store-ops.md)
- [Monitoring runbook](../../project/runbooks/viz-monitoring.md)
