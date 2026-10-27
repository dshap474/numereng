/** Start the real local overview without delaying navigation. USAGE: /experiments */
import { createApi } from '$lib/api/client';
import type { PageLoad } from './$types';

// --------------------------------------------------------------------------- //
// Initial local overview; visible mission control owns serial remote polling
// --------------------------------------------------------------------------- //
export const load: PageLoad = ({ fetch }) => ({
	overview: createApi(fetch).getExperimentsOverview({ include_remote: false })
});
