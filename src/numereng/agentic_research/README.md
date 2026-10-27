<!--
README.md — operating guide for the bounded agentic-research loop.
USAGE: read before running `numereng research run` or `numereng research closeout`.
-->

# Agentic Research

Agentic research is a bounded LLM-guided search over an existing supported model configuration.
The user supplies a plain-language program, a working config, and a round budget. The agent may
propose a config experiment or finish; the harness alone validates, trains, scores, persists, and
recovers the work. Research cannot write model code, run shell commands, submit models, or change
deployments.

## Start and resume

Create the experiment through the normal experiment service, then write the sole authored research
document:

```text
.numereng/experiments/<id>/agentic_research/PROGRAM.md
```

`PROGRAM.md` is required, nonempty, literal prose. It has no placeholders and no companion strategy
document.

```bash
uv run numereng research run \
  --experiment-id <id> \
  --config path/to/existing-model-config.json \
  --budget-rounds 100
```

The harness copies and content-pins the selected config without changing its source. Resume uses
only `--experiment-id`. `--max-rounds` can reduce work for one invocation. A larger explicit
`--budget-rounds` extends a budget-exhausted search; the same or a smaller value never replenishes
slots. An agent-finished search stays terminal.

Legacy state, journals, reports, strategies, and memos remain readable. Continuing a legacy
experiment requires explicit compatible program/config/evaluation identity; otherwise create a new
experiment. There is no active global PROGRAM/STRATEGY fallback or INIT-PROGRAM workflow.

## Decisions and boundaries

Every decision receives the operating prompt, the user's literal program, and bounded evidence:
the finite target/feature catalog, enforced constraints, remaining budget, frozen evaluation
summary, recipe leaderboard with seed counts, recent outcomes, latest valid memo, and last error.

- `train` names an experiment-local parent config, zero to five path/value changes, and optionally
  one to three seeds. Zero changes is valid only with explicit seeds.
- `finish` names an eligible scored experiment-local config or `null` for no recommendation.

The default mutable paths are `data.target_col`, `data.feature_set`, and configured
`model.params.*` fields. Model identity, module path, output paths, evaluator settings, target
horizon, scoring target, dataset scope, benchmark, embargo, split policy, and holdout are frozen.
Unsupported values are rejected before training. The configured transport is preflighted for an
actual no-tool/proposal-only mode; unsupported backends fail closed without silent substitution.

## Research model backend

`src/numereng/config/openrouter/active-model.py` selects `claude-code`, `droid-exec`,
or `codex-exec`. The current selection is Claude Code, `claude-opus-5-5`, with
`medium` effort and no model rotation. Claude Code uses the existing `claude` login;
check it with `claude auth status`.

The Claude transport invokes `claude -p --model claude-opus-5-5 --effort medium`,
disables every built-in tool, supplies an empty strict MCP configuration, and uses
safe mode to suppress customizations such as hooks and project instructions. It
does not persist a Claude session. Decisions use the existing JSON parser and
validation; closeout receives plain Markdown. CLI capability preflight does not
prove authentication, so verify a real no-tool call before launching a budgeted run.
Changing this setting does not replenish an exhausted experiment budget.

## Comparable evidence

Startup uses already-present dataset and feature metadata; it never downloads data. It enumerates
available named feature sets and target columns, derives every target horizon, and uses the longest
admitted horizon's purge. Only `purged_walk_forward` is currently supported for cross-target
research.

The common BMC payout target, benchmark content identity, split policy, evaluation eras and rows,
dataset file identities, and holdout partition are frozen before the first run. The common row
population is the intersection with labels for every admitted target. Prediction coverage and
provenance must match that population before a run can enter the leaderboard. Training-target
metrics remain diagnostics and seed means are summaries, not ensemble scores.

## Budget and recovery

The baseline consumes one round. Each later reserved attempt consumes one round whether it trains,
fails, or skips as a duplicate; correction and up to three seed runs remain inside that slot.
Reservation and the exact proposal/config/run/seed outcomes are checkpointed before expensive
work. Completed seeds are not replayed. A finished same-experiment run missing its score is rescored
when artifacts permit; unfinished non-resumable artifacts are preserved and reported as an
interruption.

At exhaustion the agent gets one bounded finish-only decision, which cannot train or consume a
slot. A null or unavailable recommendation is recorded honestly and never replaced by the
mechanical champion.

## Artifacts

Everything is under `.numereng/experiments/<id>/`:

| Path | Meaning |
| --- | --- |
| `configs/` | pinned baseline and generated child configs |
| `agentic_research/PROGRAM.md` | literal user intent |
| `agentic_research/state.json` | budget, terminal reason, pending recovery, champion, recommendation |
| `agentic_research/journal.jsonl` | append-only machine outcomes |
| `agentic_research/rounds/rNNN.md` | accepted working memo plus machine result |
| `agentic_research/closeout/` | deterministic evidence, optional sealed holdout result, final memo |

`total_rounds_completed` remains a reporting statistic; `consumed_rounds` enforces the budget.
Historical `run` journal actions remain readable, but new decisions are `train` or `finish`.

## Closeout

```bash
uv run numereng research closeout --experiment-id <id> --format json
```

Closeout remains separate from research. It is allowed after agent finish or budget exhaustion and
refuses an active run. A recommendation opens the already-frozen holdout exactly once and seals it;
no recommendation produces an honest report without opening holdout. Closeout also preflights the
proposal-only transport before evidence or holdout side effects.

Remote authoring pushes send the literal program, pinned baseline, and initial authoring settings.
They exclude state, journal, round memos, generated configs, run plans, and reports, and compare
established execution/evaluation/holdout identity before overwriting any authored file.

### Explicit evaluation target

Before starting a new experiment, use `merge_experiment_metadata` to set
`agentic_research_evaluation_target` to a locally available target such as `target_ender_60`.
The default remains `target_ender_20`. Startup freezes that target and requests its existing
labeled scorer outputs. Ender60 research ranks on `bmc_last_200_eras_ender60.mean` and reports
common-target diagnostics; missing diagnostics remain null. Resume rejects a changed target.
Closeout reads the same frozen metric. This setting does not change the global payout target or
the native metrics shown in general run reports.

When training consumes a fixed baseline column, startup also intersects the common row population
with that model input and excludes validation folds whose training eras have no teacher-backed
rows. Scoring rebuilds the same input intersection and checks its content identity. These exclusions
are established before fitting; they cannot be silently applied to an already frozen experiment.
