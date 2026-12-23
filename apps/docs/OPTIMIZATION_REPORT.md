# Viz optimization pass — 2026-09-04

Reviewed every active route and the shared frontend components: home, experiment overview, experiment documents/charts/progress/Run Ops, standalone run/HPO/ensemble details, submissions and calibration, Docs, Numerai Docs, and Notes. Changes retain the existing visual design and focus on request lifecycles, repeated computation, animation cost, and small interaction bugs.

| Area | Before | After |
| --- | --- | --- |
| Home animation | WebGL grain rendered at the display refresh rate, including 120 Hz screens. | Grain is capped at 30 fps. |
| Home animation lifecycle | Decorative work continued without explicit visibility or reduced-motion handling. | Animation pauses while hidden; reduced-motion mode renders a static frame. Timers, listeners, shaders, buffers, and observers are released on teardown. |
| Home resizing and bars | Canvas followed window resizing only; bars changed layout height. | Canvas follows its actual container, including sidebar resizing; bars animate with transforms. |
| Polling | Progress could overlap slow requests; hidden pages could leave work in flight. | Shared polling waits for completion, aborts on hide/unmount, and refreshes immediately on return. Overview retains its last good snapshot on failures. |
| Invisible monitoring | A hidden Run Ops monitoring surface still started background jobs/monitor work. | Polling and streams start only for the enabled, visible monitoring surface. Initial route data remains available for Progress. |
| Initial run loading | Two reactive effects could initiate the same performance request. | The request is marked in flight before either effect can start another one. |
| Run selection races | Late request completion could change the next selection's loading state; identical run IDs on different sources did not reset details. | Source changes reset state, and superseded requests cannot alter the current selection. |
| Detail and reader races | Older HPO, ensemble, submission, Markdown, or reader responses could outlive their selected item. | Selection-scoped cancellation and response guards prevent stale results and stale fallback navigation. |
| Run cache growth and freshness | Run data accumulated without limits or expiry. | Both caches are bounded to 32 entries with a 30-second expiry; refreshing one section does not extend the lifetime of older sections. Events/resources bypass bundle cache hits. |
| Concurrent cache loads | Two section responses could overwrite each other's cached sections. | Each completed response merges into the current cache entry. |
| Run chart data | Each chart repeatedly filtered and copied the entire scoring series. | Series are indexed once per dashboard payload and reused by the charts. |
| Ensemble artifact tables | Each row rescanned the full dataset to discover its columns. | Column lists are derived once per dataset in both embedded and standalone views. |
| Grouped Pareto chart | An invalid series reference broke grouped marks; hover rebuilt the series configuration. | Uses the current LayerChart series API, keeps grouping stable during hover, and gives each chart a unique clipping ID. |
| Chart compatibility and styling | Three charts passed an invalid boolean tooltip prop; global axis styles used a Svelte-only selector in plain CSS. | Compatible tooltip defaults and valid CSS selectors. |
| HPO convergence | Best-so-far always maximized; negative objectives could be clipped by the bounds. | Honors minimization/maximization and pads signed/constant ranges; ignores non-finite values. |
| HPO metadata | Backend `study_name` and `completed_trials` could display as missing. | Correct fallbacks in embedded and standalone HPO views. |
| Run Ops navigation | The run panel had no Back control; closing details could immediately reopen the first operation. | Back returns to the table and stays there for runs, HPO studies, and ensembles. |
| Run Ops preferences and identities | Preferences could carry into another experiment/source; different operation types could share a render key. | Preferences reset and load for the selected experiment/source; operation keys include their type. |
| Missing metric sorting | Missing values rose to the top when sorting ascending. | Missing/non-finite metrics remain last in both directions. |
| Trial table alignment | Row object insertion order could put values under the wrong headers. | Cells use the header's column keys. |
| Markdown responsiveness | Unlabelled fences triggered language detection; large code blocks ran syntax grammars. | Unlabelled, unknown-language, and over-20,000-character blocks render as escaped plain text; supported smaller explicit fences retain highlighting. |
| Markdown correctness | Relative links could be based on the next selection before its content arrived; invalid numeric entities could throw. | Links use the displayed document's path; numeric entities are range-checked. |
| Submissions | Sort control could retain an old prop value; date-only strings could display the previous day in western time zones. | Sort follows its parent value; calendar dates retain their intended day. |
| Mobile readers | A fixed 304-pixel rail left only 86 pixels for content at a 390-pixel viewport. | Collection and document stack on small screens; the reader uses the full width. Desktop remains two-pane. |
| Small-screen shell and controls | Wide content could force the main flex pane wider; mobile sidebar Escape/focus handling was incomplete. | Main pane can shrink, run metadata wraps, Escape closes the mobile sidebar and restores toggle focus, and the skip link has a focusable destination. |
| Dropdown keyboard handling | Arrow keys could run through both button and window handlers, skipping options. | Each key is handled once; disabled options are skipped; Home/End, scrolling to the highlight, Escape, and Tab work consistently. |
| Dropdown listener cost | Closed selects retained global placement listeners; scroll events recalculated placement directly. | Placement listeners exist only while open; animation frames combine repeated viewport updates. |
| Small visual details | Over-broad transitions and inconsistent chart/text rendering. | Narrow transitions to the changing property, correct chart axis styles, and apply font smoothing. |
| Long-session diagnostics | Development performance marks/measures accumulated. | Marks are bounded and reused; measures are cleared after delivery to observers. Copy feedback timers are cleared on replacement/teardown. |
| Validation and packaging | Existing type errors obscured frontend regressions. | Added `check` and `test:ui` commands, fixed Vite environment typing, and rebuilt packaged assets. |

Measured locally in headless Chromium at 1440 × 900 using two-second home-page samples: WebGL draw rate fell from about **119.5 to 25.5 draws/second**, and main-thread task time fell from **1,914 ms to 484 ms**, approximately **75% less**. These are development-browser samples, not a claim that every route is 75% faster. Route-load timing was not compared because the readiness criteria differed between the initial and follow-up navigation audits.

Verification completed:

- `pnpm run check`: zero Svelte/TypeScript errors and warnings.
- `pnpm run test:ui`: passed fixture-backed browser checks for charts, dropdown keys, duplicate requests, cache merging/bounds/expiry, source changes, reader races, preference isolation, navigation, polling, mobile layout, and animation cleanup.
- Production Vite/Svelte build: passed.
- `just oss-preflight`: passed.
- `just readiness`: passed dependency/import rules and the packaged-browser desktop layout smoke test.
- Live local browsing: home, overview, submissions, both documentation readers, Notes, and a 120-run experiment loaded without uncaught browser errors.
- Real scored run: seven cumulative/per-era metric pairs rendered; Diagnostics, Artifacts, Timeline, and Performance tabs worked without uncaught errors; one initial bundle request.
- Mobile checks at 390 × 844: Docs, Notes, experiment overview, and submissions had no outer horizontal overflow.

The packaged build used a temporary copy of tracked frontend files plus this task's new polling module, keeping a pre-existing untracked submission route out of generated assets. Existing local servers and research state were preserved. No dependencies were added and nothing was published.
