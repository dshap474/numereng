/**
 * Loader for one submitted model's dedicated detail page.
 *
 * USAGE:
 *   route `/submissions/<model_name>`; data comes from `/api/submissions/<model_name>`.
 *
 * `SubmissionDetail` extends `SubmissionItem`, so the single per-model fetch supplies both the
 * identity/summary shape the detail panel needs and the live-round list. A failed fetch resolves
 * to a null detail so the page can render an honest not-found state instead of erroring.
 */

import { createApi, type SubmissionDetail } from '$lib/api/client';
import type { PageLoad } from './$types';

// --------------------------------------------------------------------------- //
// Load
// --------------------------------------------------------------------------- //

export const load: PageLoad = async ({ params, fetch }) => {
	const api = createApi(fetch);
	const detail = await api.getSubmission(params.model).catch(() => null as SubmissionDetail | null);
	return { modelName: params.model, detail };
};
