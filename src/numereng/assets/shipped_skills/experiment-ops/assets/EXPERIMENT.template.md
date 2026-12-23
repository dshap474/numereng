# <experiment-name>

**ID:** `<YYYY-MM-DD_slug>`
**Created:** `<YYYY-MM-DD>` · **Updated:** `<YYYY-MM-DD>` · **Status:** `<draft | active | complete | archived>`
**Verdict:** `<pending | supported | partially supported | rejected>` · **Champion:** `<none | run_id>`

## Question & Hypothesis

- **Question:** <what specific question this experiment answers>
- **Why distinct:** <why this differs from closed routes in research memory>
- **Metric basis:** <primary metric, stability windows, and gates from `paths.current`>

## Arms, Controls & Preregistered Gates

- **Population & CV:** <dataset, target, benchmark, folds, embargo, date window>
- **Control arm(s):** <exact matched baseline(s) and seeds>
- **Treatment arm(s):** <exact single-axis change(s), capacity/negative controls, and seeds>
- **Fixed blend / ensemble rule:** <exact rank-average weights, if applicable; no post-hoc weight tuning>
- **Pass criteria:** <concrete numeric gates on primary mean, full-history/recent windows, drawdown, correlation, per-seed consistency>
- **Stop rule:** <exact condition that closes the arm cleanly>

## Results

| Arm / Candidate | Seeds | Primary Metric | Full History | Recent Window | Drawdown | Supporting Corr | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `<control>` | `<seeds>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| `<treatment>` | `<seeds>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

- **Evidence receipts:** `<analysis/fold-comparisons.json, comparisons.json, decision.json>` (full per-run Run Ops table lives in `EXPERIMENT.pack.md`).
- **Operational caveats:** <raw vs. neutralized scale, missing Run Ops scores on full-history refits, unmeasured gates such as FNC/NMMC/exposure>.

## Verdict & Mechanism

- **Verdict:** <supported | partially supported | rejected> — <concise reason tied to preregistered gates>
- **Mechanism learned:** <what actually drove gains or regressions, including benchmark overlap, churn, or regime concentration>
- **Risks / limitations:** <seed variance, reused historical dates, missing live diagnostics>
- **Next step:** <close, seed-replicate, prospective confirmation, or package validation with explicit gate>
