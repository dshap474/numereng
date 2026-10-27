"""Agent-first usage guidance for numereng users working from a cloned checkout."""

# numereng User Guide For Agents

This file is for agents operating `numereng` after a user clones the repo to do Numerai model development.

**Factory Droid is the default agent.** The agentic research loop dispatches to `droid exec` by default, which provides easy API key access and a powerful harness for multi-model agentic research. Claude Code and Codex are also supported.

Default assumption:
- the user wants to use numereng to train, score, compare, bundle, and submit models
- the user does not want routine edits to `src/` unless they explicitly ask for core numereng development work

## Working Model
- The repo checkout is the workspace.
- `numereng` is supported as a repo-clone workspace, not as a public downloadable package.
- Run everything from the repo root.
- Use the repo-managed environment: `uv sync --extra dev`.
- Prefer `uv run numereng ...` for numereng commands.
- Runtime state lives under `.numereng/`.

## First Commands
```bash
uv sync --extra dev
uv run numereng store init
uv run numereng --help
just dev
```

If Numerai docs are needed locally:
```bash
uv run numereng docs sync numerai
```

This mirror is intentional for repo-clone use. Follow `docs/numerai/SYNC_POLICY.md` and do not hand-edit synced upstream docs in place.

## Canonical Paths
- `.numereng/runs/`: run artifacts and scored outputs
- `.numereng/experiments/`: experiment manifests, configs, reports, round-scored workflows
- `.numereng/notes/`: repo-local notes and research memory
- `.numereng/datasets/`: local Numerai datasets, downsampled artifacts, baselines
- `.numereng/cache/`: runtime caches, pulled cloud archives, remote/cache state
- `.numereng/tmp/`: managed scratch paths
- `.numereng/remote_ops/`: experiment run-plan state
- `docs/numerai/`: tracked synced Numerai docs mirror for local browsing; see `docs/numerai/SYNC_POLICY.md`
- `src/numereng/features/models/custom_models/`: default custom model discovery root
- `.numereng/experiments/<id>/agentic_research/PROGRAM.md`: user-authored research intent for `research run`
- `src/numereng/agentic_research/prompts/agent.md`: internal operating prompt for program-based research
- `src/numereng/platform/remotes/profiles/`: local-only read-only dashboard monitoring profiles; keep real YAMLs gitignored
- `.agents/skills/`: tracked agent skills; packaged subset listed in `src/numereng/assets/shipped_skills/SHIPPED.txt`

## Local-Only Surfaces
- `.numereng/`
- `.env` and nested `.env.*` files, except `.env.example`
- `src/numereng/platform/remotes/profiles/*.yaml` and `*.yml`
- `docs/numerai/forum/`
- `docs/numerai/community/numerai-council-of-elders/episodes/`
- `docs/numerai/community/numerai-council-of-elders/shorts/`
- `docs/numerai/.sync-meta.json`
- `viz/*.pid`

## Choose The Right Workflow
- Use `run train` for one standalone local run.
- Use `experiment ...` when the user is comparing related configs, tracking champions, or preparing a tracked project workflow.
- Use `research ...` when the user wants numereng to mutate configs and run an autonomous research loop.
- Use `hpo ...` for Optuna-backed search over one config/search space.
- Use `ensemble ...` when combining scored runs into one ranked blend.
- Use `serve ...` when freezing a production model bundle, rebuilding live predictions, or preparing a Numerai model upload.
- Use `run submit` when a submit-ready parquet or run artifact already exists.
- Use `submissions calibration update` to pull resolved live rounds from Numerai and rebuild the local-BMC200-vs-live calibration dashboard artifacts; see the `numerai-submissions-ops` skill for the refresh/materialize/update commands and the resolved-round gating.
- Use `cloud ...` for EC2, managed AWS, or Modal workflows.
- Use `store ...` when the filesystem artifacts and SQLite index need repair or reconciliation.
- Use `monitor snapshot` and `just dev` / `numereng viz` for read-only monitoring.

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

## High-Signal Commands
```bash
uv run numereng experiment list
uv run numereng experiment details --id <experiment_id>
uv run numereng experiment report --id <experiment_id>
uv run numereng run score --run-id <run_id>
uv run numereng monitor snapshot --json
uv run numereng submissions calibration update --format json
just dev
```

## When To Touch `src/`
Only edit `src/` when the user explicitly wants core numereng development, bug fixes, new features, or documentation changes to numereng itself.

If the user just wants to develop Numerai models with numereng, stay in:
- `.numereng/experiments/`
- `.numereng/notes/`
- `.numereng/datasets/`
- `docs/numereng/`
