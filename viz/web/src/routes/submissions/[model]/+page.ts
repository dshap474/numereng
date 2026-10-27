/**
 * Loader for one submitted model's dedicated detail page.
 *
 * USAGE:
 *   route `/submissions/<model_name>`; data comes from `/api/submissions/<model_name>`.
 *
 * `SubmissionDetail` extends `SubmissionItem`, so the single per-model fetch supplies both the
 * identity/summary shape the detail panel needs and the live-round list. A failed fetch retains an error so unavailable data is not mistaken for an empty snapshot.
 */

import { createApi, type SubmissionDetail } from '$lib/api/client';
import type { PageLoad } from './$types';

// --------------------------------------------------------------------------- //
// Load
// --------------------------------------------------------------------------- //

export const load: PageLoad = async ({ params, fetch }) => {
	const api = createApi(fetch);
	try {
		const detail = await api.getSubmission(params.model);
		return { modelName: params.model, detail, error: null };
	} catch {
		return { modelName: params.model, detail: null as SubmissionDetail | null, error: 'Submission snapshot could not be loaded.' };
	}
};
