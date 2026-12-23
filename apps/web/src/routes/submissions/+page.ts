/** Load saved submission snapshots: render any saved copy at once, then revalidate.
 * USAGE: Dashboard route `/submissions`.
 */
import type { SubmissionCalibrationResponse, SubmissionListResponse } from '$lib/api/client';
import { submissionList } from '$lib/components/submissions/data';
import { SubmissionModel, Submissions } from './lazyRoutes';

// --------------------------------------------------------------------------- //
// Empty shapes for independently unavailable snapshots
// --------------------------------------------------------------------------- //

function fallbackSubmissions(): SubmissionListResponse {
  return {
    items: [],
    total: 0,
    root: '.numereng/submissions',
  };
}

export function fallbackCalibration(): SubmissionCalibrationResponse {
  return {
    observations: [],
    rows: [],
    total: 0,
    row_total: 0,
    root: '.numereng/analysis/live_calibration',
    report: {},
    manifest: {},
  };
}

// --------------------------------------------------------------------------- //
// Load
// --------------------------------------------------------------------------- //

export const load = () => {
  // A saved copy (this session or the last visit) renders immediately; the request below
  // replaces it only when the content changed, and a failed refresh keeps it on screen.
  const cached = submissionList.peek();
  return {
    submissions: cached ?? fallbackSubmissions(),
    cached: cached !== null,
    calibration: fallbackCalibration(),
    submissionSnapshot: submissionList.refresh().then(
      (value) => ({ value, error: null }),
      () =>
        cached
          ? { value: cached, error: null, stale: true }
          : { value: fallbackSubmissions(), error: 'Submission snapshots could not be loaded.' },
    ),
    calibrationDeferred: true,
  };
};

// --------------------------------------------------------------------------- //
// Intent prefetch: this module loads with the app shell, so hovering, focusing or touching a
// Submissions link warms the route code and the list before the click.
// --------------------------------------------------------------------------- //

function warm(pathname: string): void {
  const model = /^\/submissions\/([^/]+)/.exec(pathname)?.[1];
  void (model ? SubmissionModel : Submissions).preload().catch(() => {});
  if (!model) void submissionList.refresh().catch(() => {});
}

if (typeof document !== 'undefined') {
  const onIntent = (event: Event) => {
    const link =
      event.target instanceof Element ? event.target.closest('a[href^="/submissions"]') : null;
    if (link instanceof HTMLAnchorElement) warm(new URL(link.href).pathname);
  };
  document.addEventListener('pointerover', onIntent, { passive: true });
  document.addEventListener('touchstart', onIntent, { passive: true });
  document.addEventListener('focusin', onIntent);
}
