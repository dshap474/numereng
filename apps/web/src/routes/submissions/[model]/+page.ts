/**
 * Loader for one submitted model's dedicated detail page.
 *
 * USAGE:
 *   route `/submissions/<model_name>`; data comes from `/api/submissions/<model_name>`.
 *
 * `SubmissionDetail` extends `SubmissionItem`, so the single per-model fetch supplies both the
 * identity/summary shape the detail panel needs and the live-round list. Rounds already loaded by
 * the Submissions page render at once while the request revalidates them. A failed fetch retains
 * an error so unavailable data is not mistaken for an empty snapshot.
 */

import { peekDetails, requestDetail } from '$lib/components/submissions/data';
import type { RouteLoadArgs } from '$lib/react/navigation';

// --------------------------------------------------------------------------- //
// Load
// --------------------------------------------------------------------------- //

export const load = ({ params }: RouteLoadArgs) => {
  return {
    modelName: params.model,
    detail: peekDetails()?.find((detail) => detail.model_name === params.model) ?? null,
    snapshot: requestDetail(params.model).then(
      (detail) => ({ detail, error: null }),
      () => ({ detail: null, error: 'Submission snapshot could not be loaded.' }),
    ),
  };
};
