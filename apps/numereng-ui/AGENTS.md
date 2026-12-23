# numereng-ui

Before handing off, run `pnpm lint`, `pnpm typecheck`, `pnpm test` and `pnpm build` here, then `pnpm check`, `pnpm lint` and `pnpm build` in `../web`, and `pnpm test:packaged` there after syncing the packaged assets.

## Guardrails

- **Portable:** never import `apps/`, `@/`, API modules, React Router or TanStack Query. Links go through `useNumerengRouter()`. The kit never fetches data.
- **One engine each:** ChartGPU is imported only under `src/charts`, with its lifecycle in `core/NumerengGpuChart.tsx` and no non-WebGPU fallback. The root barrel never reaches `src/charts`. Popups use Base UI only; toast callers use `toast-store.ts`.
- **Tokens are roles:** use the semantic variables in `styles/tokens.css`, `Tone` / `statusTone()`, `ControlSize` and the `--z-*` scale. The off-white accent marks only the primary button, active tab underline, leading hairline of a highlighted table row, text selection and chart series 1.
- **Layout primitives own spacing:** children carry no outer margins. Add a missing relationship to `src/layout/`.
- **Charts:** lines are linear by default; held or regime data declares `interpolation: 'step-end'`; smoothing is opt-in and shows a "Smoothed" `ChartNote`. Benchmarks stay dim, dashed, on a hidden axis and out of legends.
- **Performance:** motion moves only `transform` or `opacity`, and is off under reduced motion; hover and press switch instantly. Nothing shifts as data lands: reserve the final size and show the placeholder on the first pending frame. Heavy code loads behind a route or `lazyNamed`. No task may exceed 50ms.
- **Public API:** every public prop and return type is named and exported. Keep the inherited component contracts and their verification fixtures intact.

## Composing pages

- Preserve the application's existing page sections, order and research behavior; the rules below apply to new pages.
- One `TerminalPage`: the header band holds identity only, page-wide controls go in `toolbar`, and section filters sit directly above what they filter.
- Chart first, then tables, then at most one prose section. State goes in header facts or a badge, never in a paragraph or grey caption text.
- One full-width primary `ChartFrame`; like-for-like peers share a `ChartGrid`. Never box a section or nest cards.
