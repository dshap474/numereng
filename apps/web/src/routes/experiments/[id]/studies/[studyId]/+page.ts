/** Open a study shell while its saved snapshot loads. USAGE: /experiments/<id>/studies/<studyId>. */
import { createApi } from '$lib/api/client';
import { defer } from '$lib/deferred';
import type { RouteLoadArgs } from '$lib/react/navigation';

// --------------------------------------------------------------------------- //
// Deferred study data
// --------------------------------------------------------------------------- //
export const load = ({ params, fetch, url }: RouteLoadArgs) => {
  const api = createApi(fetch);
  const source = {
    source_kind: url.searchParams.get('source_kind'),
    source_id: url.searchParams.get('source_id'),
  };
  const workspace = defer(
    Promise.all([
      api.getStudy(params.studyId, source),
      api.getStudyTrials(params.studyId, source).catch(() => []),
    ]).then(([study, trials]) => ({ experimentId: params.id, study, trials, source })),
  );
  return { studyId: params.studyId, workspace };
};
