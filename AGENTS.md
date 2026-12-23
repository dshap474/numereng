# numereng User Guide For Agents

This file is for agents operating `numereng` after a user clones the repo to do Numerai model development. It holds rules only. Setup, paths, commands, and workflows are in the [Numereng guide](docs/numereng/index.md); `uv run numereng --help` lists every command.

**Claude Code is the default agent.** The agentic research loop uses `claude-code` by default; `codex-exec` and `droid-exec` are also supported. Set the backend in `src/numereng/config/openrouter/active-model.py`.

Default assumption:
- the user wants to use numereng to train, score, compare, bundle, and submit models
- the user does not want routine edits to `src/` unless they explicitly ask for core numereng development work

## Working Model
- The repo checkout is the workspace.
- `numereng` is supported as a repo-clone workspace, not as a public downloadable package.
- Run everything from the repo root.
- Use the repo-managed environment: `uv sync --extra dev`.
- Prefer `uv run numereng ...` for numereng commands.
- Runtime state lives under `.numereng/`; initialize it with `uv run numereng store init`.
- `docs/numerai/` is a synced mirror (`uv run numereng docs sync numerai`). Follow `docs/numerai-community/SYNC_POLICY.md` and do not hand-edit synced upstream docs in place.

## Local-Only Surfaces
Keep these untracked:
- `.numereng/`
- `.env` and nested `.env.*` files, except `.env.example`
- `src/numereng/platform/remotes/profiles/*.yaml` and `*.yml`
- `docs/numerai-community/forum/`
- `docs/numerai-community/community/numerai-council-of-elders/episodes/`
- `docs/numerai-community/community/numerai-council-of-elders/shorts/`
- `docs/.numerai-sync-meta.json`
- `.numereng/tmp/dev/`

## Choosing A Workflow
- Use `experiment ...` when comparing related configs, tracking champions, or preparing a tracked project; use `run train` only for one standalone run.
- Use `run submit` only when a submit-ready parquet or run artifact already exists; use `serve ...` to freeze a production model or prepare a hosted upload.
- Run `submissions calibration update` with `--dry-run --format json` first, and keep resolved rounds separate from provisional rounds.
- Use `store ...` when filesystem artifacts and the SQLite index need repair or reconciliation.

## Windows Full-Feature LightGBM
- For full-feature CPU LightGBM CV or full-history refits on Windows, follow [the validated workflow](docs/numereng/windows-full-feature-lgbm.md) and use `scripts/lgbm_cpu/launch.py --native <validated-build> --config <experiment-config> --work <fresh-attempt>`.
- Reuse the validated isolated LightGBM runtime. Rebuild and rerun native parity validation when its inputs change. The ordinary `experiment train` / `run train` commands do not automatically select this runtime or apply the process-memory guards.
- Keep the 22 GiB aggregate memory cap, 4 GiB free-RAM stop, source freezing and parity checks. Do not retry the stock full-history build or raise the cap to bypass a failure. Larger populations or model settings require fresh capacity evidence.

## Default Agent Loop
1. Confirm the user’s current experiment or create one with `numereng experiment create`.
2. Keep configs under `.numereng/experiments/<id>/configs/` when the work belongs to an experiment.
3. Train with `experiment train` for tracked experiment work, or `run train` for a one-off run; use the guarded workflow above for full-feature Windows CPU LightGBM.
4. Materialize deferred scoring with `run score` or `experiment score-round` when needed.
5. Review results with `experiment report`, `monitor snapshot`, or the dashboard.
6. Use `serve` or `run submit` only after validating the winning run or model bundle.

## Safety Rules
- Do not treat the dashboard as a control plane. It is read-only.
- Do not delete or rewrite `.numereng/` state casually.
- Do not introduce tracked local-only files such as `.env`, real remote profile YAMLs, generated forum exports, or machine-specific paths.
- Prefer `store doctor` and `store rebuild` over manual SQLite edits.
- Keep experiment-local work under one experiment root instead of scattering configs around the repo.
- Submission source is XOR: exactly one of `run_id` or `predictions_path`.
- Neutralization source is XOR: exactly one of `run_id` or `predictions_path`.
- Training and HPO configs are JSON-only and reject unknown keys.
- `experiment train` is the correct path for experiment-linked round scoring policies.
- `research run` is self-initializing. New experiments take a literal `agentic_research/PROGRAM.md`, `--config`, and `--budget-rounds`; the agent proposes train/finish and the harness validates, trains, scores, and resumes.
- `serve pickle build` and `serve pickle upload` are stricter than local live builds; do not assume local success implies hosted-upload success.
- Cloud commands can create or pull runtime state; confirm the target experiment or run before launching them.
- If a change touches tracked repo content, run `just oss-preflight` and `just readiness` before treating the work as clean.

## When To Touch `src/`
Only edit `src/` when the user explicitly wants core numereng development, bug fixes, new features, or documentation changes to numereng itself.

If the user just wants to develop Numerai models with numereng, stay in:
- `.numereng/experiments/`
- `.numereng/notes/`
- `.numereng/datasets/`
- `docs/numereng/`
