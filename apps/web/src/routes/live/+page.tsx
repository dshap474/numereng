import { Button } from 'numereng-ui';
import type { ExperimentOverviewResponse } from '$lib/api/client';
import { AsyncContent, KeyedContent } from '$lib/react/view';

type PageData = ReturnType<typeof import('./+page').load>;

import PageSkeleton from '$lib/components/ui/PageSkeleton';
import LiveOps from './LiveOps';

function isOverview(value: PageData['overview']): value is ExperimentOverviewResponse {
  return !(value instanceof Promise);
}

export default function Page(props: { data: PageData }) {
  const { data } = props;
  // Merged poll snapshots omit `remote_sources_pending`; only a fresh network load is pending.
  const page = (overview: ExperimentOverviewResponse, cached: boolean) => (
    <LiveOps
      data={{
        overview,
        overviewPending: overview.remote_sources_pending ?? !cached,
        overviewStale: cached && data.overviewStale,
        initialHistory: data.history,
      }}
    ></LiveOps>
  );
  // A cached snapshot renders in the first frame; the page refreshes it immediately when stale.
  if (isOverview(data.overview)) return page(data.overview, true);
  return (
    <KeyedContent identity={data.overview}>
      <AsyncContent
        value={data.overview}
        pending={<PageSkeleton path="/live"></PageSkeleton>}
        rejected={(_error) => (
          <>
            <section aria-label="Live operations unavailable" className="mx-auto max-w-xl py-16">
              <h1 className="text-xl font-semibold">{'Live operations could not be loaded'}</h1>
              <p role="alert" className="mt-3 text-sm text-muted-foreground">
                {'The connection was interrupted. Reload to reconnect to workspace activity.'}
              </p>
              <Button
                variant="control"
                type="button"
                onClick={() => window.location.reload()}
                className="mt-5 rounded-md border border-border px-4 py-2 text-sm hover:bg-muted"
              >
                {'Reload live operations'}
              </Button>
            </section>
          </>
        )}
      >
        {(overview) => page(overview, false)}
      </AsyncContent>
    </KeyedContent>
  );
}
