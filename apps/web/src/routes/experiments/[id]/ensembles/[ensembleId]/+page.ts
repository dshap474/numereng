/** Open an ensemble shell while saved artifacts load. USAGE: /experiments/<id>/ensembles/<ensembleId>. */
import { createApi } from '$lib/api/client';
import { defer } from '$lib/deferred';
import type { RouteLoadArgs } from '$lib/react/navigation';

// --------------------------------------------------------------------------- //
// Deferred ensemble data
// --------------------------------------------------------------------------- //
export const load = ({ params, fetch, url }: RouteLoadArgs) => {
  const api = createApi(fetch);
  const source = {
    source_kind: url.searchParams.get('source_kind'),
    source_id: url.searchParams.get('source_id'),
  };
  const workspace = defer(
    Promise.all([
      api.getEnsemble(params.ensembleId, source),
      api
        .getEnsembleCorrelations(params.ensembleId, source)
        .catch(() => ({ labels: [], matrix: [] })),
      api.getEnsembleArtifacts(params.ensembleId, source).catch(() => null),
    ]).then(([ensemble, correlations, artifacts]) => ({
      experimentId: params.id,
      ensemble,
      correlations,
      artifacts,
      source,
    })),
  );
  return { ensembleId: params.ensembleId, workspace };
};
