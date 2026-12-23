# Public repository boundary

Numereng is supported as a source-checkout workspace. Clone the repository, use its
managed environment, and keep runtime state local.

## Workspace contract

- Runtime defaults to `.numereng/`, including datasets, runs, submissions, and SQLite.
- Research defaults to `.numereng/notes/`; the workspace profile can change either root.
- Application source lives in `apps/api` and `apps/web`.
- `.agents/skills/` is the canonical tracked skill library. The packaged subset is
  listed in `src/numereng/assets/shipped_skills/SHIPPED.txt`.
- Internal wheels support cloud transfer and serving validation. The normal user
  workflow operates from the source checkout.

## Retained references

| Surface | Purpose |
| --- | --- |
| `docs/numerai/` | Complete official upstream reference; governed by the sync policy |
| `docs/numerai-community/` | Locally maintained community indexes and archives |
| `docs/assets/` | Maintained README and documentation screenshots |
| `src/numereng/assets/docs/assets/` | Packaged copies of shared documentation images |
| Vendored reference sources | Compatibility and research references governed by their upstream licenses |

The docs mirror and vendor references are excluded from internal build artifacts
where configured. See [SYNC_POLICY.md](../numerai-community/SYNC_POLICY.md) before refreshing
the mirror.

## Keep local and untracked

- The configured runtime store, generated datasets, predictions, and model artifacts.
- Real `.env` files and credentials; `.env.example` contains setup placeholders.
- Real YAML monitoring profiles under `src/numereng/platform/remotes/profiles/`.
- `docs/numerai-community/forum/`, Council transcripts/captions, and `docs/.numerai-sync-meta.json`.
- Development state under `.numereng/tmp/dev/`.

Do not use the dashboard as an execution control plane. Follow [AGENTS.md](../../AGENTS.md)
for development and validation, and the [runbooks](runbooks/) for recovery.
