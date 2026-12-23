<!--
agentic-research.md — user workflow for bounded configuration research.
USAGE: follow from the repository root after creating a numereng experiment.
-->

# Agentic Research

Use `numereng research` for autonomous, round-bounded configuration research over an existing
supported model. The user writes one paragraph, selects a working training JSON, and sets a round
budget. The agent proposes `train` or `finish`; the existing harness validates, executes, scores,
records, and resumes.

Research changes configurations only. It cannot write model code, execute tools, submit models, or
change live deployments.

## Start

Create an experiment through the normal experiment workflow. Then write literal, nonempty prose to:

```text
.numereng/experiments/<id>/agentic_research/PROGRAM.md
```

For example:

> Explore all available targets and feature sets using this NN. Start broadly, investigate
> promising results, and converge on the strongest configurations. Repeat promising candidates
> enough to distinguish improvements from seed noise.

Launch with an existing valid model config and a round budget:

```bash
uv run numereng research run \
  --experiment-id <id> \
  --config path/to/existing-model-config.json \
  --budget-rounds 100
```

The config is copied into the experiment and pinned by content. Its source is never modified.
Startup fails before training if the program, local datasets, target/feature catalog, model seed or
parameter support, benchmark identity, split profile, or common evaluation coverage cannot be
resolved. Startup does not download datasets.

Comparable research currently supports the `purged_walk_forward` and `purged_walk_forward_52w` profiles. Custom wrappers must
expose the existing defaults, validator, and seed capabilities described in
[Custom models](../reference/custom-models.md#agentic-research-support). Parameter research
uses keys already present in the selected config, plus its seed field.

### What the agent can change

By default the agent can change `data.target_col`, `data.feature_set`, and the configured
`model.params.*` fields. Model identity, module path, output paths, split policy, scoring
target, benchmark, embargo, and holdout stay frozen.

The model backend is set in `src/numereng/config/openrouter/active-model.py`:
`claude-code`, `codex-exec`, or `droid-exec`. It must support a proposal-only mode with
tools disabled; startup fails otherwise and never switches backend. That check does not
prove you are logged in, so make one real call before starting a long run.

The default evaluation target is `target_ender_20` for Classic data and
`target_jupiter_60` for Unity. To rank on another local target, set
`agentic_research_evaluation_target` in the experiment metadata before the first run. It
is frozen at startup and a changed value is rejected on resume.

## Resume and budget

Resume with only the experiment id:

```bash
uv run numereng research run --experiment-id <id>
```

Research and closeout share one exclusive experiment lock. A concurrent invocation fails with
`agentic_research_already_active`; process exit or termination releases the lock so recovery can
proceed. Archived experiments are rejected without creating runtime files.

`--max-rounds` limits one invocation and cannot exceed the remaining experiment budget. The
baseline consumes one slot. Each distinct reserved round consumes one slot whether it succeeds,
fails, or is skipped; up to three seeds and the single correction attempt share that slot.

Reservations and exact proposal/config/run/seed outcomes are durable. Completed seed runs are not
replayed after interruption. A finished experiment-owned run missing its score is recovered and
scored when possible; an unfinished non-resumable run is preserved and reported distinctly.

An explicitly larger `--budget-rounds` extends an exhausted search. An unchanged or smaller value
does not replenish budget. Agent finish remains terminal.

## Comparable target and feature research

The prompt exposes only locally available named feature sets and supported targets. The harness
derives target horizons, applies the longest admitted horizon's purge, and freezes a common
evaluation population before any run. The common BMC payout target, benchmark content, split,
evaluation rows/eras, dataset identities, and holdout partition cannot change inside the experiment.
Scoring eligibility intersects label-complete validation rows with finite benchmark observations;
excluded rows and eras are recorded and shown to the agent. Benchmark files must contain unique
IDs and an era column. This eligibility check does not change the training CV windows.
Auxiliary baseline predictions consumed by the model are also pinned by content and checked on
resume, before training, and during scoring. Changing that file requires a new experiment.
The prompt includes the fixed model structure and target-transform settings alongside mutable
recipe parameters. These descriptive fields do not expand the agent's mutation permissions.

Predictions must cover the frozen population exactly before they can rank. This prevents targets
with different label availability from silently using different last-200-era windows. Native target
scores are diagnostic; the common primary score ranks recipes.
The benchmark join must preserve that same population; further narrowing or nonfinite scoring
values are rejected.

Scoring rechecks dataset content and rebuilds the common label-row population. Full datasets can
therefore add substantial verification I/O and memory cost; the round budget is not a time or
memory limit.

## Finish and closeout

The agent may finish early with an eligible scored config or `null`. At budget exhaustion it gets
one finish-only decision, which cannot train or consume another slot. The recommendation is stored
separately from the deterministic champion; null is never replaced with the champion.

Run closeout separately after agent finish or budget exhaustion:

```bash
uv run numereng research closeout --experiment-id <id> --format json
```

Closeout refuses an active run. A recommended recipe opens the frozen holdout once and seals it. A
no-candidate outcome produces a report without opening holdout.
Once the holdout is sealed, research cannot resume or extend its budget. Repeating closeout reuses
the saved result only when its recipe, run IDs, and holdout fingerprint still match; missing or
mismatched sealed evidence is an error.

## Inspect

```bash
uv run numereng research status --experiment-id <id> --format json
uv run numereng experiment report --id <id>
```

Status exposes budget, consumed and remaining slots, terminal reason, mechanical champion, and
agent recommendation. Durable evidence lives in `state.json`, append-only `journal.jsonl`, and
`rounds/rNNN.md` beneath the experiment's `agentic_research/` directory.

Historical experiments remain readable. Start a new experiment for the program workflow when an
existing experiment already has execution evidence or a frozen holdout. Adoption cannot establish
that older scores used the same evaluation population, and it must not reset a holdout seal.
