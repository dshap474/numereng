/** Start a run view independently of experiment metadata. USAGE: /experiments/<id>/runs/<runId>. */
import { createApi } from '$lib/api/client';
import type { RouteLoadArgs } from '$lib/react/navigation';

// --------------------------------------------------------------------------- //
// Deferred run context
// --------------------------------------------------------------------------- //
export const load = ({ params, fetch, url }: RouteLoadArgs) => {
  const api = createApi(fetch);
  const source = {
    source_kind: url.searchParams.get('source_kind'),
    source_id: url.searchParams.get('source_id'),
  };
  return {
    runId: params.runId,
    experimentId: params.id,
    context: Promise.all([
      api.getExperiment(params.id, source).catch(() => null),
      api.getSystemCapabilities().catch(() => ({ read_only: true, write_controls: false })),
    ]).then(([experiment, capabilities]) => ({ experiment, capabilities })),
    source,
  };
};
