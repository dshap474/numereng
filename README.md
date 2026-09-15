![Numereng landing page with live telemetry hero](docs/assets/screenshot-dashboard-hero.png)

# numereng

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/dshap474/numereng/actions/workflows/ci.yml/badge.svg)](https://github.com/dshap474/numereng/actions/workflows/ci.yml)

`numereng` is a local-first workspace for Numerai model development. One repo, one CLI, and a read-only dashboard for training, experiments, ensembles, and submissions.

Built for Numerai participants who want an end-to-end local workflow for iterating on tournament models — experiment-centric, not just a CLI wrapper. `numereng` is pre-1.0 and community-built; the CLI is stable enough to build on but will continue to evolve.

`numereng` builds on the official Numerai Python packages [`numerapi`](https://github.com/numerai/numerapi) and [`numerai-tools`](https://github.com/numerai/numerai-tools).

`numereng` is designed for agentic development. It uses [Factory Droid](https://docs.factory.ai/) by default, which provides easy API key access and a powerful harness for multi-model agentic research. The CLI, typed Python API, and a library of [agent skills](#agent-skills) give Factory Droid (and similar agents like Claude Code and Codex) a stable surface to train, score, compare, and submit models end-to-end.

## Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [What You'll See](#what-youll-see)
- [I Want To…](#i-want-to)
- [Your First Model](#your-first-model)
- [Workspace Layout](#workspace-layout)
- [Agentic Research](#agentic-research)
- [Python API](#python-api)
- [Agent Skills](#agent-skills)
- [Docs](#docs)
- [Contributing](#contributing)
- [Project Notes](#project-notes)
- [Support, Security, License](#support-security-license)

## Features

- **Local-first workspace.** All runtime state lives under `.numereng/` in your repo. No global daemon, no cloud account required.
- **Experiment-centric.** Track configs, champions, reports, and full history under one experiment root.
- **Hyperparameter optimization.** Optuna-backed search over one config and its search space.
- **Ensembles.** Blend scored runs into one ranked prediction set.
- **Feature neutralization.** Apply feature-neutralization to any set of predictions.
- **Serving and hosted uploads.** Freeze production packages and push pickles to Numerai-hosted models.
- **Remote and cloud training.** SSH-driven remote workstations, EC2, and Modal for when local compute runs out.
- **Read-only dashboard.** `just dev` gives you a mission-control UI over the current checkout.
- **Custom models.** Drop model wrappers into `src/numereng/features/models/custom_models/` and they are auto-discovered by the training pipeline.
- **Agent-extensible.** Drop your own skills into `.agents/skills/` so Factory Droid (or similar agents like Claude Code and Codex) can be pointed at workflows you author.

## Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) package manager
- `git`
- **Node.js 20+** — required for `just dev` (dashboard)
- **Numerai API credentials** — `NUMERAI_PUBLIC_ID` and `NUMERAI_SECRET_KEY` exported in your shell. Required for dataset, round, and submission operations. See [Installation](docs/numereng/getting-started/installation.md#configure-numerai-credentials).
- (Optional) Docker — only if building hosted Numerai pickle packages locally.

## Quick Start

Clone the repo, install deps, initialize the local store, and launch the dashboard:

```bash
git clone https://github.com/dshap474/numereng.git
cd numereng
uv sync
uv run numereng store init
just dev
```

- Dashboard UI: [http://numereng.localhost:5173](http://numereng.localhost:5173)
- Backend API: [http://127.0.0.1:8502](http://127.0.0.1:8502)

`just dev` reuses a healthy stack and prints the named HTTP address with the selected
web port. Modern browsers resolve `.localhost` names to your own computer; no
proxy, certificates, or machine setup is required. Servers bind only to loopback.
Ports fall forward when occupied, and the launcher prints the actual URL.
`just kill` stops this checkout's processes. Run `just help` to see all commands.

The browser stays closed by default. Use `DEV_OPEN=1 just dev` to open it explicitly.
`DEV_BOOTSTRAP_REMOTES=0 just dev` skips the existing remote bootstrap when
starting a fresh stack for local frontend work.

Contributors should use `uv sync --extra dev`, which adds test and lint tooling plus additional model backends. See [CONTRIBUTING.md](CONTRIBUTING.md).

## What You'll See

![Mission control experiments overview with tracked systems and recent activity](docs/assets/screenshot-monitor-mission-control.png)

The dashboard is read-only: it surfaces experiments, runs, notes, and the embedded Numerai docs reader over your local workspace. See [Dashboard & Monitor](docs/numereng/workflows/dashboard.md).

## I Want To…

| Task                                       | Command                                                   |
| ------------------------------------------ | --------------------------------------------------------- |
| Train one standalone model                 | `uv run numereng run train --config <config-path>`        |
| Train inside a tracked experiment          | `uv run numereng experiment train ...`                    |
| Compare configs in one experiment          | `uv run numereng experiment report --id <experiment-id>`  |
| Hyperparameter search (Optuna)             | `uv run numereng hpo create ...`                          |
| Autonomous agent research loop             | `uv run numereng research init / run ...`                 |
| Blend runs into an ensemble                | `uv run numereng ensemble build --run-ids ...`            |
| Feature-neutralize predictions             | `uv run numereng neutralize apply ...`                    |
| Package a production model                 | `uv run numereng serve package create ...`                |
| Upload a hosted Numerai pickle             | `uv run numereng serve pickle upload ...`                 |
| Submit a round                             | `uv run numereng run submit ...`                          |
| Train on a remote machine over SSH         | `uv run numereng remote experiment launch ...`            |
| Train on EC2 / Modal                       | `uv run numereng cloud ...`                               |
| Monitor live state                         | `just dev` or `uv run numereng monitor snapshot`          |
| Sync official Numerai docs locally         | `uv run numereng docs sync numerai`                       |
| Scrape the Numerai forum                   | `uv run numereng numerai forum scrape`                    |

## Your First Model

Before you start, populate the required Numerai datasets under `.numereng/datasets/<data-version>/` — see [Numerai Operations](docs/numereng/workflows/numerai-ops.md).

Create an experiment, train one config, inspect, and submit:

```bash
uv run numereng experiment create \
  --id 2026-04-19_baseline \
  --name "Baseline" \
  --hypothesis "LGBM on v5.2 small features"

# Author .numereng/experiments/2026-04-19_baseline/configs/r1_baseline.json
# (see the full walkthrough for the config schema)

uv run numereng experiment train \
  --id 2026-04-19_baseline \
  --config .numereng/experiments/2026-04-19_baseline/configs/r1_baseline.json

uv run numereng experiment report --id 2026-04-19_baseline
uv run numereng run submit --model-name <model-name> --run-id <run-id>
```

The experiment report starts with the high-level readout: current winner, resolved ambiguity, plateau rules, and the score-vs-scale chart for the runs in the experiment.

![Full experiment analysis view for the Small LGBM All-Targets 3-Seed Baseline](docs/assets/screenshot-experiment-report.png)

From there, Run Ops turns the same experiment into a dense comparison table. It keeps every run side by side, so you can sort by live metrics, inspect feature choices, and spot candidates worth opening.

![Run Ops table for the March 6 Small LGBM All-Targets experiment](docs/assets/screenshot-experiment-run-ops-table.png)

Opening a run gives you the per-run drilldown: performance cards, cumulative diagnostics, artifacts, and lifecycle details in one place before you decide whether to keep iterating or submit.

![Run Ops chart drilldown for the top March 6 Small LGBM run](docs/assets/screenshot-experiment-run-ops-chart.png)

The full walkthrough — including the config schema, scoring, and submission — is in [`docs/numereng/getting-started/first-model.md`](docs/numereng/getting-started/first-model.md).

## Workspace Layout

The repo checkout is the workspace. Runtime state is local and gitignored:

```
.numereng/
├── experiments/   # manifests, configs, reports, round-scored workflows
├── runs/          # run artifacts and scored outputs
├── datasets/      # Numerai datasets, baselines, downsampled variants
├── notes/         # research memory
├── cache/         # runtime caches (incl. pulled cloud archives)
├── tmp/           # managed scratch
├── remote_ops/    # remote orchestration state
└── numereng.db    # SQLite store index
```

Extension and authoring roots:

- `src/numereng/features/models/custom_models/` — drop in a custom model wrapper (auto-discovered)
- `.numereng/experiments/<id>/agentic_research/PROGRAM.md` — user-authored research intent for `numereng research run`
- `.agents/skills/` — tracked agent skills; the subset packaged into the wheel is listed in `.agents/skills/SHIPPED.txt`

## Agentic Research

`numereng` includes an agentic research workflow for autonomously proposing,
training, scoring, and comparing model configurations within a tracked
experiment. The workflow is driven by a research program in
`.numereng/experiments/<id>/agentic_research/PROGRAM.md` and can be started with
`uv run numereng research run`.

By default, we recommend using Factory AI's [Droid](https://docs.factory.ai/)
as the LLM provider for agentic research. Droid provides easy API key access
and a powerful harness for multi-model research. Other supported coding agents,
including Claude Code and Codex, can also work with numereng through its CLI,
typed Python API, and agent skills.

## Python API

For typed automation, the stable surface lives under `numereng.api`:

```python
from numereng import api
from numereng.api.contracts import ExperimentReportRequest

report = api.experiment_report(
    ExperimentReportRequest(experiment_id="2026-04-19_baseline", limit=5)
)
```

See the [Python API reference](docs/numereng/reference/python-api.md). For full local training orchestration, use `numereng.api.pipeline`.

## Agent Skills

`numereng` ships a library of user-invocable agent skills under [`.agents/skills/`](.agents/skills/). Each is a self-contained `SKILL.md` you can point Factory Droid (or a similar agent like Claude Code or Codex) at to drive a specific workflow.

- **`experiment-design`** — Plan and run numereng experiments: round design, scout-to-scale decisions, plateau logic, reporting, and champion handoff.
- **`experiment-ops`** — Source of truth for the numereng experiment contract: layout, config schema, templates, run artifacts, and valid CLI entrypoints.
- **`model-implement-custom`** — Add a custom model plugin under `custom_models/` using the existing wrapper and factory patterns.
- **`utility-store-ops`** — Safely maintain the local store: drift diagnosis, run cleanup and reset, reindex, and postcondition verification.
- **`numerai-api-ops`** — Run API-only Numerai operations through `numerapi` plus direct GraphQL helpers.

## Docs

- [Installation](docs/numereng/getting-started/installation.md)
- [First Model](docs/numereng/getting-started/first-model.md)
- [Project Layout](docs/numereng/getting-started/project-layout.md)
- [Dashboard & Monitor](docs/numereng/workflows/dashboard.md)
- [Custom Models](docs/numereng/reference/custom-models.md)
- [Serving & Model Uploads](docs/numereng/workflows/serving.md)
- [Troubleshooting Runbooks](docs/project/runbooks/)
- [Agent Usage Guide](AGENTS.md)

To mirror the official Numerai docs locally (~500 files including images):

```bash
uv run numereng docs sync numerai
```

![Docs reader with Numereng project docs and the bundled Numerai mirror](docs/assets/screenshot-docs-reader.png)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Project Notes

`numereng` is distributed as a repo-clone workspace, not a PyPI package. Runtime state stays under gitignored paths (`.numereng/`, `.env`, real remote profile YAMLs). See [Public Repo Boundary](docs/project/public-repo-boundary.md) for the full contract and retained-corpus inventory.

## Support, Security, License

- Questions and bugs: see [SUPPORT.md](SUPPORT.md) and the repo's GitHub issues.
- Security: see [SECURITY.md](SECURITY.md).
- Licensed under [MIT](LICENSE).

---

Built by [@dshap474](https://github.com/dshap474). `numereng` is community-built and is not affiliated with, endorsed by, or supported by Numerai.
