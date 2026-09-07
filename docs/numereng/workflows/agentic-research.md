# Agentic Research

Use `numereng research` when you want numereng to run a bounded autonomous config loop over an
existing model implementation. The user writes a plain-language program, selects a working config,
and supplies a round budget. The agent proposes `train` or `finish`; the harness validates, trains,
scores, records, and resumes.

The LLM does not write model code, invent architectures, execute shell commands, or submit models.

## Use This When

- an experiment already exists
- you have a working training JSON for a supported model
- you want the agent to search targets, named feature sets, parameters, and seeds

## Research Prompt

Every round's prompt is three parts: internal operating instructions
(`src/numereng/agentic_research/prompts/agent.md`), the experiment's literal
`.numereng/experiments/<id>/agentic_research/PROGRAM.md`, and bounded evidence JSON. The user
program is not a template and is not compiled into execution policy.

`uv run numereng research status --experiment-id <id> --format json` reports status, champion,
budget remaining, and whether the closeout memo exists. See
`src/numereng/agentic_research/README.md`.

## Run The Loop

```bash
uv run numereng research run \
  --experiment-id 2026-04-18_research-root \
  --config path/to/existing-model-config.json \
  --budget-rounds 100
```

Resume with only `--experiment-id`. `--max-rounds` is an optional per-invocation cap and cannot
exceed the remaining budget. Legacy experiments without a program workflow still default
`--max-rounds` to 1 and keep their previous prompt/strategy behavior.

Useful inspection commands:

```bash
uv run numereng research status --experiment-id 2026-04-18_research-root
uv run numereng experiment report --id 2026-04-18_research-root
```

## What Numereng Persists

Under `.numereng/experiments/<experiment_id>/agentic_research/`:

- `PROGRAM.md` — the sole required user-authored research document.
- `state.json` — small session state (schema v2): status, counters, champion, recommendation, consumed rounds, heartbeat, last error.
- `journal.jsonl` — one append-only line per round attempt (machine-readable), carrying each run's `seed`, `metric` (BMC200), and `fnc`.
- `rounds/rNNN.md` — the model's verbatim round memo with one `## Machine Result` block appended by the harness.
- `rounds/rNNN.debug.*` — written only on an LLM/Codex failure.

Durable history lives in `journal.jsonl` plus `rounds/*.md`. `EXPERIMENT.md` (one level up, next to `configs/`) is the model-curated working set. The latest `rounds/rNNN.md` plus the bounded context assembled from `journal.jsonl` are what the next prompt sees; no context term grows with round count.

## Round Actions

- **`train`** — propose one parent config, path/value changes, and up to three seeds.
- **`finish`** — recommend an eligible scored recipe, or `null` if none merits recommendation.

The harness never edits the proposal. Unknown or frozen evaluator fields are rejected, never
clamped. Ranking uses a frozen common BMC objective and payout target; native training-target
scores are diagnostics. Legacy experiments that still emit `run` remain readable.

## High-Risk Gotchas

- The mutable research surface is config JSON, not Python source.
- Python rejects changes outside the allowed paths in `context.allowed_change_paths`, and never clamps or repairs a proposal.
- Codex CLI runs with a JSON output schema so successful responses contain `decision_form` and `round_markdown`.
- Candidate configs must validate as `TrainingConfig`.
- A rejected proposal or a duplicate config comes back to the model once as `context.last_error` for one in-round retry; the round is only recorded as failed (or skipped, for a duplicate) if the second proposal fails too. The round memo's `## Machine Result` block carries the first token as `retry: <token>`.
- Planner backend selection is controlled by `ACTIVE_MODEL_SOURCE=codex-exec|droid-exec`.
- `PROGRAM.md` must keep the `{{STRATEGY}}` and `{{CONTEXT_JSON}}` placeholders exactly once each, and a brief must contain neither; the run refuses to start otherwise.
- `decision_form.seeds` (optional, 1 to 3 integers) trains the same child recipe once per seed inside one round; the seed is written to the experiment's `agentic_research_seed_path`, which must be an allowed change path.
- `research run` still relies on the normal training/scoring stack, so broken configs or missing datasets fail the same way they would in manual workflows.
- Boundary violations (disallowed change path, out-of-cap value, target/horizon mismatch, invalid `TrainingConfig`, non-`run` action, cross-experiment stale-run reuse) fail the round and count toward the five-consecutive-failure bail; a duplicate-by-hash is a soft skip that does not count.

## Read Next

- [Experiments](experiments.md)
- [Hyperparameter Optimization](optimization.md)
- [Runtime Artifacts & Paths](../reference/runtime-artifacts.md)
