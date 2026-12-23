# Training rules

Run identity and recovery:

- A retry keeps its run ID, creation time and log. Never overwrite a finished run or take an active lock; reclaim a lock
  only when its owner is a confirmed-dead PID on this host.
- Never bypass checkpoint identity or checksum checks. Fold checkpoints are partial CV output, not submittable
  predictions.
- A new setting that changes predictions must take part in the run hash and checkpoint identity.

Predictions and scoring:

- Keep raw forecasts when neutralizing. Checkpoints stay raw, and the projection is applied once, to the assembled
  predictions.
- Never pass holdout eras to a metric before closeout. The era filter is an explicit scoring parameter that a research
  agent cannot change.
- Never alias Unity metrics to Classic names.
- FNC and core scoring are independent: missing FNC inputs must not discard core metrics.
- Label full-history results `in_sample`.

Evidence:

- `results.json` output paths describe the latest score. Never use them as proof of where a run's predictions came
  from; only records bound by the run's own `run.json` count.
- Refuse a present but malformed receipt. Only an absent one means a legacy run.
- Readers must show a missing field or diagnostic as unavailable, never infer it.
