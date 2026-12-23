# Installation

Use numereng from a source checkout with Python 3.12+, `uv`, and `just`. Node.js 20+
is needed for frontend development.

## Clone and bootstrap

```bash
git clone https://github.com/dshap474/numereng.git
cd numereng
uv sync --extra dev
uv run numereng store init
```

Use the repository-managed `.venv`. The default runtime store is `.numereng/`, with
its SQLite index at `.numereng/numereng.db`. Research defaults to `.numereng/notes/`.
A [workspace profile](../reference/workspace-profile.md) can select other locations.

## Verify the environment

```bash
uv run numereng --help
uv run python -c "import numereng.api, numereng.api.pipeline"
```

## Numerai credentials

Keep real credentials local. `.env.example` lists supported variable names. Provide
`NUMERAI_PUBLIC_ID` and `NUMERAI_SECRET_KEY` in the environment executing authenticated
dataset, model, round, or submission operations.

## Documentation

```bash
uv run numereng docs sync numerai
```

This refreshes `docs/numerai/` while preserving local `community/` and `forum/`
archives. See [SYNC_POLICY.md](../../numerai-community/SYNC_POLICY.md).

## Dashboard

```bash
just dev
```

Use the URL printed by the command, normally `http://numereng.localhost:5173`.
The local API normally uses `http://127.0.0.1:8502`; selected ports and logs are under
`.numereng/tmp/dev/`. The API and frontend source live in `apps/api` and `apps/web`.
Use `just kill` to stop the checkout's owned development processes.

To point the frontend at an existing API:

```bash
VIZ_API_URL=https://host:port just dev
```

To start the backend directly:

```bash
uv run numereng viz --workspace . --host 127.0.0.1 --port 8502
```

Run training and scoring commands on the host that owns the selected store and
its datasets. See [First model](first-model.md) and the [dashboard guide](../workflows/dashboard.md).
