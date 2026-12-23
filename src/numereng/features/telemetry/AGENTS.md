# Telemetry rules

- Bind launch metadata (`bind_launch_metadata`) in every local training entry point. Missing metadata or a failed
  lifecycle bootstrap must stop the run before any data or model work.
- After bootstrap, telemetry writes must fail open: log the error and never kill training.
- `run_lifecycles` and `runtime.json` hold current state. The event, log and sample tables are append-only.
- The dashboard matches these statuses exactly: `queued`, `starting`, `running`, `completed`, `failed`, `canceled`,
  `stale`.
