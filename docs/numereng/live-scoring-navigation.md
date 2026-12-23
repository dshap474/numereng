# Experiment navigation and live scoring

This is the retained implementation and validation record for the completed change.
For current operation, start with the [dashboard guide](workflows/dashboard.md).

## Problem and intended behavior

Experiment detail navigation currently waits for eight API sections before the
route changes. A slow response makes a successful click appear ignored. The route
should change immediately, display an accessible loading state, and replace it
with the workspace or an actionable error. Results from an earlier destination
must never replace the current experiment.

Deferred scoring currently bypasses run telemetry. Training can finish while
scoring continues invisibly. Each config being scored should appear once in Live
Operations with the existing post-run scoring stage, a heartbeat, and its actual
terminal outcome. Completed training artifacts must remain completed if a later
scoring attempt fails or is interrupted.

## KISS implementation plan

1. Defer the detail route's existing workspace fetch and use a keyed loading/error
   boundary. Reuse the workspace UI and SvelteKit navigation; add no routing layer.
2. Wrap the canonical persisted-run scorer in the existing run lock and telemetry
   lifecycle. Both standalone scoring and round scoring already use this entrypoint.
   Keep telemetry alive through artifact persistence and indexing, then terminate
   it on success, failure, or interruption.
3. Match overview jobs to their own lifecycle job ID so earlier training attempts
   cannot duplicate or inherit the current scoring stage. Preserve completed
   training manifests during scoring lifecycle reconciliation.
4. Verify delayed navigation and retry in a short browser test, and scoring lifecycle
   visibility and cleanup with an isolated store. Run repository required checks
   and show the updated dashboard in the in-app browser.

## Boundaries

- No production run restart, synthetic production progress, or new dependency.
- An already-running scorer keeps its loaded code; new telemetry applies to future
  scoring invocations.
- Scoring reports the active stage, not an invented percentage or ETA. Finer
  progress is justified only when the underlying scorer exposes measurable work.
- The dashboard remains read-only and uses the existing overview endpoint.

## Validation completed

- Both the Experiments index and individual experiment routes now defer their real
  initial requests behind loading and retry boundaries. Browser regressions cover
  delayed responses, stale destinations, error recovery, and serial overview polling.
- 108 backend scoring, lifecycle, and visualization checks passed, including
  completion, failure, interruption, exclusive locking, duplicate suppression, and
  preservation of trained artifacts after scoring reconciliation.
- An isolated scorer fixture exercised the real lifecycle, API, and packaged UI:
  one Scoring card appeared with unknown percentage, then disappeared on completion.
  Only numerical computation was held by the fixture; production state was untouched.
- A browser smoke check against the live dashboard navigated to the Unity experiment
  in 818 ms and rendered its workspace. This is one local observation, not a latency
  guarantee.
- Frontend type checks, browser regressions, packaged build/smoke, configured Python
  type checks, Ruff, OSS preflight, and repository readiness passed. An additional
  explicit type check of the scoring module reproduces its 16 pre-existing
  diagnostics with no new diagnostics.
