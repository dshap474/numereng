/** Load saved submission and calibration snapshots, retaining independent failures.
 * USAGE: SvelteKit route `/submissions`.
 */
import {
	createApi,
	type SubmissionCalibrationResponse,
	type SubmissionListResponse
} from '$lib/api/client';
import type { PageLoad } from './$types';

// --------------------------------------------------------------------------- //
// Empty shapes for independently unavailable snapshots
// --------------------------------------------------------------------------- //

function fallbackSubmissions(): SubmissionListResponse {
	return {
		items: [],
		total: 0,
		root: '.numereng/submissions'
	};
}

function fallbackCalibration(): SubmissionCalibrationResponse {
	return {
		observations: [],
		rows: [],
		total: 0,
		row_total: 0,
		root: '.numereng/analysis/live_calibration',
		report: {},
		manifest: {}
	};
}

// --------------------------------------------------------------------------- //
// Load
// --------------------------------------------------------------------------- //

export const load: PageLoad = async ({ fetch }) => {
	const api = createApi(fetch);
	const [submissions, calibration] = await Promise.allSettled([
		api.listSubmissions(),
		api.getSubmissionCalibration()
	]);
	return {
		submissions: submissions.status === 'fulfilled' ? submissions.value : fallbackSubmissions(),
		calibration: calibration.status === 'fulfilled' ? calibration.value : fallbackCalibration(),
		submissionsError: submissions.status === 'rejected' ? 'Submission snapshots could not be loaded.' : null,
		calibrationError: calibration.status === 'rejected' ? 'Calibration observations could not be loaded.' : null
	};
};
