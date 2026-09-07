# Agentic research failures

## Symptoms

- `numereng research run` stops after planner errors
- a `rounds/rNNN.md` notes file is missing
- a prompt/decision exists but the child config or follow-on train step did not materialize

## First checks

1. Inspect `experiments/<id>/agentic_research/state.json`.
2. Inspect `experiments/<id>/agentic_research/journal.jsonl`.
3. Inspect the most recent `rounds/rNNN.md` notes file.
4. If the planner failed, inspect `rounds/rNNN.debug.*`.

## Contract reminders

- Numerai rounds are config-centric and materialize at most one recipe (up to three seeds) per round.
- The mutable surface is config JSON, not Python code.
- `journal.jsonl` is the append-only machine evidence.
- `rounds/rNNN.md` is the working memo plus a harness `## Machine Result` block; the latest valid memo is loaded into the next prompt.
- Successful LLM responses contain `action`, `reason`, and `memo` (`train` or `finish`).

## Common recovery paths

- If the planner response is invalid, fix the parser/prompt contract rather than hand-editing round artifacts.
- If the child config was not written, inspect validation feedback and duplicate-detection paths.
- If train/score steps failed after planner success, diagnose those flows with the training/store runbooks.
- If `pending_round` names a finished run without a primary score, restore its scoring prerequisites and resume; the harness reuses the same slot and run.
- If `pending_round` names an unfinished run, do not delete or relaunch its artifacts. The harness reports `agentic_research_unfinished_model_unsafe_to_resume`; inspect that run before deciding whether to start a new experiment.
- Compare `consumed_rounds` with the persisted budget. Failed, skipped, and interrupted reservations still consume their original slot.
- A budget-exhausted search receives one finish-only decision. A persisted null/unavailable recommendation is intentional and does not fall back to champion.
