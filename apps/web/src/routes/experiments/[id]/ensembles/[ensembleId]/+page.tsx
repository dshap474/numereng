import { useMemo } from 'react';
import { AsyncContent, KeyedContent } from '$lib/react/view';

type PageData = Awaited<ReturnType<typeof import('./+page').load>>;

import LoadError from '$lib/components/ui/LoadError';
import PageSkeleton from '$lib/components/ui/PageSkeleton';
import { defer } from '$lib/deferred';

// --------------------------------------------------------------------------- //
// Ensemble request and component loading run concurrently
// --------------------------------------------------------------------------- //

export default function Page(props: { data: PageData }) {
  // --------------------------------------------------------------------------- //
  // Ensemble request and component loading run concurrently
  // --------------------------------------------------------------------------- //
  const { data } = props;
  const component = useMemo(() => defer(import('./EnsembleWorkspace')), []);
  const _modulePromise = useMemo(() => Promise.all([data.workspace, component]), []);
  return (
    <KeyedContent identity={data.workspace}>
      <AsyncContent
        value={_modulePromise}
        pending={<PageSkeleton title={`Ensemble ${data.ensembleId}`}></PageSkeleton>}
        rejected={(_error) => (
          <>
            <LoadError message="Ensemble could not be loaded."></LoadError>
          </>
        )}
      >
        {([workspace, { default: EnsembleWorkspace }]) => (
          <>
            <EnsembleWorkspace data={workspace}></EnsembleWorkspace>
          </>
        )}
      </AsyncContent>
    </KeyedContent>
  );
}
