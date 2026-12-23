# React and numereng-ui migration

The dashboard now uses React 19, React Router, and Vite. `apps/numereng-ui` is the
local UI kit, owned and changed in this repository.

The migration was merged into `main` on 2026-12-12 as `da05de40`. The preview-only
and undeployed statuses below describe earlier verification checkpoints.

## Preserved application surfaces

| Routes | Existing behavior retained |
| --- | --- |
| `/` | Launch view and bounded decorative animation |
| `/notes`, `/docs`, `/docs/numerai` | Research and documentation readers, URL document state, stale-response protection |
| `/experiments` | v5/v6 partition, analysis, research, progress, filters, sorting and run operations |
| `/experiments/:id` | Experiment report, research, analysis, progress and operations |
| `/experiments/:id/runs/:runId` | Performance, diagnostics, artifacts and timeline |
| `/experiments/:id/studies/:studyId` | Study summary, trials and convergence |
| `/experiments/:id/ensembles/:ensembleId` | Weights, component metrics, correlations and artifacts |
| `/live` | Serial overview polling, source identities, live runs, queue and paged history |
| `/submissions`, `/submissions/:model` | Scores, history, portfolio replay, payouts and calibration |
| `/settings` | Workspace settings information |

Page sections and scientific calculations remain application-owned. The shared
kit supplies navigation, buttons, inputs, native and popup selects, tables,
loading states, tokens and typography. Numeric and dated research charts use the
kit's GPU host with SVG axes and scientific annotations. Existing specialized
SVG plots retain their data semantics. No API endpoints, research protocols,
training code, submission slots or staking settings are changed.

## Build and verification

The pnpm workspace is rooted at `apps/`. `just sync-packaged-viz` copies the Vite
build to `src/numereng/assets/viz_static/`, including `/_app/version.json`.
The existing API's SPA fallback continues to serve direct nested routes.
Development, readiness CI and the public-export dependency installation use the
same workspace lockfile.

The copied kit retains its existing component and chart verification fixtures.
The dashboard's existing browser harness now mounts React components; its
selectors follow the kit's focused-option dropdown behavior and GPU canvas
readiness. Historical Live Ops checks target `/live`, and reader checks expand
the existing collapsed archive section before selecting a document.

Validation results are recorded at handoff. Local browser checks and packaged
asset checks do not establish deployed PC behavior. This migration is prepared
in an isolated worktree for review before merging or deployment.

## Verification record — 2026-12-11

- Dashboard: TypeScript check, Biome lint and production Vite build passed.
- Kit: TypeScript check, Biome lint and library build passed; 102 existing test
  files / 727 tests passed. Existing lint warnings remain; no lint errors.
- Existing browser regression suite passed in Chrome: keyboard dropdowns,
  chart rendering and hover, lazy run sections, source changes, polling and
  cache limits, reader races, navigation failures/recovery, research artifact
  safety, submission history/payout math, mobile navigation and animation cleanup.
- `just readiness` passed, including the packaged FastAPI dashboard smoke,
  dependency and architecture checks, and research-memory validation.
- `just oss-preflight` and a committed export dry run with `--skip-gates` passed.
  The dry run scanned the public tree without publishing; full local gates are
  recorded separately.
- `just dev` startup and reuse passed against a read-only API. Desktop main
  routes and nested experiment/run/model views were inspected locally; Research,
  Live Ops, Experiments and Submissions were checked at 390px width.
- Browser-tab titles were checked on Experiments, Live Ops and model detail;
  sidebar Escape handling preserves page focus while closed.
- Packaged version: `d04c2423-cc75-4459-bad8-94dbc9dac47b`.
- `just test-all` passed: 2,987 Python tests across the primary and isolated
  groups; combined coverage 73.89% (60% required). Ruff and Python type checking
  passed as part of the same command.

The migration has not been merged into `main` or deployed to the PC. GPU-backed
plots retain the source kit's WebGPU browser requirement; unsupported browsers
show its explicit unavailable state. Specialized SVG research and history plots
remain available independently of WebGPU.

## Live Ops performance — 2026-12-11

The Live Ops optimization in `55a570ac` reduced complete-load median latency by
**6.7×** in seven paired fresh-browser measurements against the same store:

| Packaged page | Median | Observed range |
| --- | ---: | ---: |
| Before | 2,756 ms | 1,898–3,585 ms |
| Optimized | 412 ms | 255–440 ms |
| Synthetic zero-API-delay reference | 83 ms | 68–93 ms |

Transferred response bodies fell from 1.53 MB to 0.28 MB (82%). All measurements
showed the expected 20 history rows with no JavaScript errors. The requested
50× target would require 55 ms and was not achieved. The synthetic reference is
an empirical comparison for this build, not a universal browser lower bound.

The comparison used local packaged assets, a warm read-only API process, and
the same remote store with 117 experiments and 1,090 jobs. Before/after order
alternated; shared machine load varied. Cloud status refresh was disabled and
no SSH sources were configured, so these are controlled measurements rather
than production or federated-cloud performance guarantees. Pure command-label
parsing is cached; overview and job state remain fresh.

Twenty final-code service comparisons returned identical payloads, excluding
the clock and new pending-source flag. All 98 existing API tests and the
packaged readiness checks passed. The Live Ops browser scenarios passed.
The broader browser suite has an intermittent research-unmount assertion:
instrumentation showed its extra document request before the asynchronous
component switch finished, with no request after unmount. Tests were not edited.
`just test-all` passed with 2,987 tests (2,939 portable and 48 repository-aware)
and 73.55% combined coverage. The complete 98-test API suite was also rerun after
the final API edits. TypeScript, Biome, Ruff, Python types, OSS preflight and
release readiness passed.

The optimization remains in the React worktree. The ordinary development preview
uses the production API and will receive the backend speedup after deployment.

## Chart hover restoration — 2026-12-12

The numeric research adapter restores LayerChart-style spring-following tooltips,
100ms tooltip fades, a vertical time-series guide with a dot per series, and both
coordinate guides with a point halo on scatter plots. The overlay uses the old
spring stiffness/damping defaults (0.15/0.8), with transform-only motion; reduced
motion disables interpolation and fades. Data curves remain linear and the GPU
data-rendering path is unchanged.

Tooltip placement measures its actual content and flips at viewport edges. A
portal prevents scrolling containers from clipping it; leaving, scrolling,
resizing, changing data or unmounting clears the hover. Numeric charts without
custom tooltip content also get a default value tooltip.

Pointer events are coalesced per frame. Sorted date groups support binary-search
line picking; a spatial index supports scatter picking, including coincident
points. Cursor movement within one selected sample updates only overlay
transforms, while changing the selected sample updates the tooltip/markers.
The GPU data and static axes do not rerender on hover.

Live preview checks confirmed 47 series dots, both scatter guides, continuous
spring motion, viewport containment and fade-out on leave. A local 100,000-point
lookup measurement took 0.0031ms at p95 for scatter and 0.0003ms for lines across
2,000 queries; this measures lookup only, not whole-chart rendering or frame rate.

The final production bundle (`17a681c5-a566-4aaf-88cc-04de4339a3c0`) was served
locally against the PC API and its version verified. A 90-frame pointer sweep
over the 47-series Performance chart had 8.3ms median, 8.6ms p95 and 9.8ms maximum
animation-frame intervals on this browser; these are local observations, not a
cross-device guarantee. The existing 727 kit tests, TypeScript checks, builds,
lint (with existing warnings), packaged readiness and OSS preflight passed.
The full browser regression suite passed on rerun after its previously documented
research-unmount timing race. No new tests or dependencies were added.

`just test-all` passed: 2,987 Python tests (2,939 portable and 48 repository-aware),
with 73.86% combined coverage (60% required). Ruff formatting/lint and Python
type checking passed as part of the same command. The changes remain in the
React worktree and have not been merged or deployed to the PC.

## Navigation theme and alignment — 2026-12-12

The primary sidebar now uses the theme's sunken surface, foreground and interaction
tokens throughout, including its experiment links. The collapsed 64px rail centers
consistent 36px square targets for the brand, routes and collapse control. The
expanded sidebar keeps those icons on the same centerline, and its 64px brand band
aligns with the workspace header.

The mobile drawer uses 40px navigation targets and always shows full labels. Opening
it preserves the desktop collapse preference; returning to desktop closes the
drawer and restores that preference. Keyboard focus and collapsed hover labels
retain the shared theme styling.

Desktop and mobile browser checks confirmed alignment, active/hover/focus states,
drawer sizing, Escape focus restoration and resize behavior. The final packaged
version (`878ad83e-dfe6-4ec4-a6ec-3b02157fc39a`) was served locally against the PC API;
its version matched the packaged assets and experiment labels matched the API.
TypeScript, lint (16 existing warnings), production build and packaged readiness
passed. The full browser regression suite passed on rerun after the previously
documented research-unmount timing race; OSS preflight also passed. No new tests or
dependencies were added. The changes remain in the React worktree; no merge or PC
deployment occurred.

`just test-all` passed with 2,987 Python tests (2,939 portable and 48 repository-aware)
and 73.86% combined coverage. Ruff formatting/lint and Python type checking also
passed. The implementation and packaged assets are committed as `4176df92`.

## Connected experiment navigation — 2026-12-12

Experiments now has one combined navigation row: its label opens the workspace,
and its arrow expands a scrolling list connected by curved branches. The current
experiment has a selected fill and brighter branch. The collapsed desktop rail
keeps its square icon target, and the mobile drawer retains full labels. Keyboard
focus uses the shared ring; reduced motion disables the arrow rotation transition.

The production bundle (`715d9447-bec6-42b9-8a44-fb3eb7a479b0`) was served locally
against the PC API and matched the packaged version. Direct browser checks covered
label navigation, arrow and keyboard disclosure, selected branches, the 119-item
scrolling list, the 36px collapsed rail, and the 40px mobile row with drawer closure
and desktop preference restoration. No browser exceptions or mobile horizontal
overflow occurred. TypeScript, lint (16 existing warnings), build, readiness and
OSS preflight passed. The PC dashboard was healthy; this change remains in the
React worktree without a merge or PC deployment.

The existing browser regression suite passed on rerun after the documented
research-unmount timing race. No tests or dependencies were added.

`just test-all` passed, including Ruff formatting/lint, Python type checking and
both Python test groups. Combined coverage was 73.86% (60% required).

### Connector refinement — 2026-12-12

Tree connectors now use 2px SVG strokes aligned to whole pixels. The selected
path lights the stem from the Experiments row through every preceding item, then
curves into the selected experiment. Other branches remain muted. The last row
ends at its branch, and the workspace index clears the selected path.

Standard and Retina browser inspections confirmed the sharper strokes. The final
packaged build (`23fb8738-6e39-47ca-9bce-3541885c06c4`) was served locally against
the PC API; its version matched the packaged assets, and all 119 labels matched
the API. First, middle and last selections highlighted exactly the preceding
stem segments; clearing the selection restored the muted tree. Collapsed and
mobile layouts remained aligned, with no horizontal overflow or browser errors.
TypeScript, lint, production build, the existing browser regression suite,
readiness and OSS preflight passed. The PC dashboard remained healthy; the
refinement stays in the React preview worktree without deployment.

`just test-all` passed again: 2,987 Python tests across both groups, with 73.86%
combined coverage. Ruff formatting/lint and Python type checking passed as well.
No tests or dependencies were added.

### Cool neutral theme — 2026-12-12

Numereng's default theme now uses off-black surfaces with blue hue 255 at chroma
0.006, with an off-white accent. The shared kit owns the accent and chart fallback
colours, replacing the application-only override. Text and neutral chart marks
follow the same subtle cool direction; semantic statuses and the multi-series
colour rotation retain their meanings. The legacy `sand` preference id is kept
for compatibility and is labelled Numereng. The quant kit keeps its warm palette.

Verification: all 727 kit tests passed after updating only the existing palette
assertions. The 191 contrast checks passed. Kit/app TypeScript, lint (existing
warnings only), builds, packaged rendering, readiness, OSS preflight, and the
existing browser regression suite passed. A rendered `/experiments` preview
confirmed the cool surface tokens and off-white accent with no browser errors.
The PC dashboard was healthy; this theme remains in the React preview worktree.

`just test-all` passed: 2,939 portable and 48 repository-aware Python tests,
with 73.86% combined coverage. Ruff formatting/lint and Python type checking also
passed. Only existing palette assertions were updated; no new tests or
dependencies were added. The theme and packaged assets are committed as `9ef12fe0`.

## Promotion to main — 2026-12-12

The conflict-free merge preserves the latest research and experiment work on
`main`. Application source, packaged assets, Python package code and tests match
the verified React branch exactly. The main checkout's kit build, application
TypeScript check and lint passed; the full Python result immediately above applies
to the same code. Local preview logs, screenshots and coverage data were preserved
with SHA-256 verification before retiring the worktree.

## Immediate loading feedback — 2026-12-12

Shared page and chart skeletons now render on the first pending frame; both
180 ms visibility delays were removed. Live Ops uses its training, queue and
history layout while loading, with the shared skeleton components throughout.
Route changes reset the destination's loading boundary, version changes isolate
the run workspace, and cached run indexes render immediately. Readers and
run-detail tabs show skeletons while their first content is pending. Background
refreshes retain the last successful content.

Delayed browser navigation covered every route type, including experiment, run,
study, ensemble and model details, both document readers and run-detail tabs.
Live Ops was also checked at mobile width and during background polling; cached
run-workspace revisits retained content. Kit/app type checks, lint (existing
warnings only), 727 kit tests, production builds, packaged rendering, readiness,
security, the existing browser regression suite and 48 repository-aware Python
tests passed. The earlier full Python suite remains applicable to unchanged
package, backend and test sources.

Page titles, tabs and static labels render immediately as well. Navigation opts
out of deferred router transitions. Loading reuses the real Live Ops layout and
submission-table headings, and experiment titles reuse names already present in
the sidebar. Reader loading views keep their normal frame and collection labels.
Only data values and fetched content use placeholders; the Live Ops title retains
the same geometry before and after its response. Its mobile header clears the
navigation toggle. Delayed navigation, cached names, desktop/mobile presentation,
the existing browser suite, type checks, lint, builds and release readiness were
verified for this follow-up.
