/** Load experiment sections independently. USAGE: /experiments/<id>?tab=research */
import { error } from '@sveltejs/kit';
import { createApi } from '$lib/api/client';
import type { PageLoad } from './$types';

// --------------------------------------------------------------------------- //
// Experiment workspace
// --------------------------------------------------------------------------- //
export const load: PageLoad = async ({ params, fetch, url }) => {
	const api = createApi(fetch);
	const loadWarnings: string[] = [];
	async function section<T>(name: string, request: Promise<T>, fallback: T): Promise<T> {
		try {
			return await request;
		} catch {
			loadWarnings.push(`${name} could not be loaded. Reload to retry.`);
			return fallback;
		}
	}
	const source = {
		source_kind: url.searchParams.get('source_kind'),
		source_id: url.searchParams.get('source_id')
	};
	const workspace = Promise.all([
		api.getExperiment(params.id, source).catch(() =>
			error(503, 'Experiment details could not be loaded. Reload to retry.')
		),
		section('Runs', api.getExperimentRuns(params.id, source), []),
		section('Round results', api.getExperimentRoundResults(params.id, source), []),
		section('Configs', api.getExperimentConfigs(params.id, { limit: 500, offset: 0, ...source }), {
			experiment_id: params.id, items: [], total: 0
		}),
		section('Run jobs', api.listRunJobs({ experiment_id: params.id, limit: 200, offset: 0, ...source }), {
			items: [], total: 0
		}),
		section('Studies', api.getExperimentStudies(params.id, source), []),
		section('Ensembles', api.getExperimentEnsembles(params.id, source), []),
		api.getSystemCapabilities().catch(() => ({ read_only: true, write_controls: false }))
	]).then(([experiment, runs, roundResults, configs, runJobs, studies, ensembles, capabilities]) => ({
		experiment, runs, roundResults, configs, runJobs, studies, ensembles, capabilities, source, loadWarnings
	}));
	// Let SvelteKit commit the destination immediately; the page owns pending/error UI.
	return { workspace };
};
