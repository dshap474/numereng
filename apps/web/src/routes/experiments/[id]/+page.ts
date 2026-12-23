/** Load experiment sections independently. USAGE: /experiments/<id>?tab=research */

import {
  createApi,
  type Ensemble,
  type ExperimentRoundResult,
  type ExperimentRun,
  type HpoStudy,
} from '$lib/api/client';
import { defer } from '$lib/deferred';
import type { RouteLoadArgs } from '$lib/react/navigation';
import { routeError as error } from '$lib/react/navigation';

// --------------------------------------------------------------------------- //
// Experiment workspace
// --------------------------------------------------------------------------- //
type Source = { source_kind: string | null; source_id: string | null };

/** Start every request the workspace needs; sections resolve independently of each other. */
function startRequests(api: ReturnType<typeof createApi>, id: string, source: Source) {
  async function section<T>(name: string, request: Promise<T>, fallback: T) {
    try {
      return { value: await request, warning: null };
    } catch {
      return { value: fallback, warning: `${name} could not be loaded. Reload to retry.` };
    }
  }
  // Start essential chrome data before the larger section requests compete for connections.
  const metadata = api
    .getExperiment(id, source)
    .catch(() => error(503, 'Experiment details could not be loaded. Reload to retry.'));
  const capabilities = api
    .getSystemCapabilities()
    .catch(() => ({ read_only: true, write_controls: false }));
  const sections = {
    runs: section('Runs', api.getExperimentRuns(id, source), initial().runs),
    roundResults: section(
      'Round results',
      api.getExperimentRoundResults(id, source),
      initial().roundResults,
    ),
    configs: section(
      'Configs',
      api.getExperimentConfigs(id, { limit: 500, offset: 0, ...source }),
      initial(id).configs,
    ),
    runJobs: section(
      'Run jobs',
      api.listRunJobs({ experiment_id: id, limit: 200, offset: 0, ...source }),
      initial().runJobs,
    ),
    studies: section('Studies', api.getExperimentStudies(id, source), initial().studies),
    ensembles: section('Ensembles', api.getExperimentEnsembles(id, source), initial().ensembles),
  };
  return { metadata, capabilities, sections };
}

function initial(id = '') {
  return {
    runs: [] as ExperimentRun[],
    roundResults: [] as ExperimentRoundResult[],
    configs: { experiment_id: id, items: [], total: 0 },
    runJobs: { items: [], total: 0 },
    studies: [] as HpoStudy[],
    ensembles: [] as Ensemble[],
  };
}

// --------------------------------------------------------------------------- //
// Intent prefetch: a hovered or focused link starts the requests, navigation adopts them once
// --------------------------------------------------------------------------- //

const PREFETCH_TTL_MS = 10_000;
const prefetched = new Map<string, { at: number; requests: ReturnType<typeof startRequests> }>();

function prefetchKey(id: string, source: Source): string {
  return `${source.source_kind ?? 'local'}:${source.source_id ?? 'local'}:${id}`;
}

export function prefetchExperiment(
  id: string,
  source: Source = { source_kind: null, source_id: null },
): void {
  const key = prefetchKey(id, source);
  const existing = prefetched.get(key);
  if (existing && Date.now() - existing.at < PREFETCH_TTL_MS) return;
  const requests = startRequests(createApi(), id, source);
  requests.metadata.catch(() => {});
  prefetched.set(key, { at: Date.now(), requests });
}

function adoptPrefetched(id: string, source: Source) {
  const key = prefetchKey(id, source);
  const entry = prefetched.get(key);
  prefetched.delete(key);
  return entry && Date.now() - entry.at < PREFETCH_TTL_MS ? entry.requests : undefined;
}

export const load = ({ params, fetch, url }: RouteLoadArgs) => {
  const source = {
    source_kind: url.searchParams.get('source_kind'),
    source_id: url.searchParams.get('source_id'),
  };
  const { metadata, capabilities, sections } =
    adoptPrefetched(params.id, source) ?? startRequests(createApi(fetch), params.id, source);
  const workspace = Promise.all([metadata, capabilities]).then(([experiment, capabilities]) => ({
    ...initial(params.id),
    experiment,
    capabilities,
    source,
    loadWarnings: [] as string[],
    pendingSections: Object.keys(sections),
  }));
  // Let the router commit the destination immediately; the page owns pending/error UI.
  return { workspace: defer(workspace), sections };
};
