import { useMemo } from 'react';
import { AsyncContent, KeyedContent } from '$lib/react/view';

type PageData = Awaited<ReturnType<typeof import('./+page').load>>;

import LoadError from '$lib/components/ui/LoadError';
import PageSkeleton from '$lib/components/ui/PageSkeleton';
import { defer } from '$lib/deferred';

// --------------------------------------------------------------------------- //
// Study request and component loading run concurrently
// --------------------------------------------------------------------------- //

export default function Page(props: { data: PageData }) {
  // --------------------------------------------------------------------------- //
  // Study request and component loading run concurrently
  // --------------------------------------------------------------------------- //
  const { data } = props;
  const component = useMemo(() => defer(import('./StudyWorkspace')), []);
  const _modulePromise = useMemo(() => Promise.all([data.workspace, component]), []);
  return (
    <KeyedContent identity={data.workspace}>
      <AsyncContent
        value={_modulePromise}
        pending={<PageSkeleton title={`Study ${data.studyId}`}></PageSkeleton>}
        rejected={(_error) => (
          <>
            <LoadError message="Study could not be loaded."></LoadError>
          </>
        )}
      >
        {([workspace, { default: StudyWorkspace }]) => (
          <>
            <StudyWorkspace data={workspace}></StudyWorkspace>
          </>
        )}
      </AsyncContent>
    </KeyedContent>
  );
}
