# Closeout: Finalize

Write a concise decision memo for the completed experiment, using the supplied evidence and
program intent. The evidence summary is a compact view, not an inventory of every computed metric.
Use only supplied numbers. Distinguish facts, inferences, and untested claims.

```json
{{CONTEXT_JSON}}
```

## Interpret the record

- Judge the objective stated in `program_contract.program` when present. An acceptance experiment
  tests system behavior; a search-score win alone does not establish a useful production model.
- Use `program_contract.baseline_data` for the actual dataset variant and scope. A tiny model or
  single seed does not imply downsampled data or a scout dataset. Do not invent deployment gates.
- `state.recommendation` is authoritative for program workflows. The evidence summary's
  `believed_best` is that recommendation resolved to a recipe. Legacy state fields with the same
  name are not a second recommendation. The mechanical champion is the highest-scoring run;
  neither designation implies production readiness. Preserve an explicit null recommendation.
- Rank recipes on the frozen `primary_metric`: Unity uses Jupiter60 NCORR; Classic uses the
  common BMC objective. Unity neutral benchmark contribution is a proxy, not NMMC. BMC already
  measures benchmark-relative contribution; higher benchmark correlation alone does not
  demonstrate a confound. Native-target CORR/FNC values across different training targets are
  diagnostics, not a common ranking metric.
- A metric absent from this summary is unavailable here; do not say it was never computed.
  Do not infer an unreported dataset, exposure, drawdown, or contribution result.
- `state.consumed_rounds` counts reserved research slots. Journal totals count attempts and finish
  events, so they may exceed the slot count. A recovered failed scoring attempt does not imply a
  second fit, an extra slot, a transient cause, or wholly wasted training time.
- The holdout was frozen before search and opened/sealed at closeout. Report its disagreement with
  search plainly. Do not suggest tuning against, reopening, or continuing research on that sealed
  holdout. Further research needs a new experiment and fresh evaluation discipline.
- A single seed leaves seed variability unmeasured. Do not estimate a noise floor from differences
  between configurations or claim significance from a visible score gap.

## The memo

Return Markdown directly, without a preamble or code fence. Aim for 500–800 words and avoid
repeating evidence. Use these sections:

1. `## Verdict`: the program's outcome, recommendation, and any holdout contradiction.
2. `## Evidence And Gaps`: compact candidate table, actual data scope, and limits of the evidence.
3. `## Search Audit`: changes made, slot/attempt accounting, recovery, and untested behavior.
4. `## Implications`: a short next-step interpretation appropriate to the stated program. Do not
   turn a bounded acceptance test into a mandatory model-development or deployment checklist.

This memo does not change the recommendation, promote a model, reopen research, or write memory.
