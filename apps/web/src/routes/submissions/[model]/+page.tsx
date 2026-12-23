import { Button } from 'numereng-ui';
import { useEffect, useMemo, useState } from 'react';
import { clearSnapshotCache, type SubmissionDetail } from '$lib/api/client';
import { formatStatusLabel } from '$lib/components/submissions/format';
import SubmissionDetailPanel from '$lib/components/submissions/SubmissionDetailPanel';
import AccentCard from '$lib/components/ui/AccentCard';
import LoadingState from '$lib/components/ui/LoadingState';
import { AppLink, useInvalidateAll } from '$lib/react/navigation';

// ----------------------------------------------------------------------- //
// Props
// ----------------------------------------------------------------------- //

export default function Page(props: {
  data: {
    modelName: string;
    detail: SubmissionDetail | null;
    error?: string | null;
    snapshot?: Promise<{
      detail: SubmissionDetail | null;
      error: string | null;
    }>;
  };
}) {
  function retrySnapshot() {
    clearSnapshotCache();
    void invalidateAll();
  }
  const invalidateAll = useInvalidateAll();
  // ----------------------------------------------------------------------- //
  // Props
  // ----------------------------------------------------------------------- //

  const { data } = props;

  // ----------------------------------------------------------------------- //
  // Derived state
  // ----------------------------------------------------------------------- //

  let [detail, updateDetail] = useState<SubmissionDetail | null>(() => data.detail);
  let [loading, updateLoading] = useState(() => data.detail === null);
  let [error, updateError] = useState<string | null>(() => null);
  const summary = useMemo(() => detail?.summary ?? null, [detail]);
  const statusLabel = useMemo(
    () =>
      summary ? formatStatusLabel(summary.status ?? summary.refresh_status ?? summary.role) : null,
    [summary],
  );
  const roundCount = useMemo(() => detail?.rounds?.length ?? 0, [detail]);
  useEffect(() => {
    let active = true;
    detail = data.detail;
    updateDetail(detail);
    error = data.error ?? null;
    updateError(error);
    loading = detail === null && Boolean(data.snapshot);
    updateLoading(loading);
    data.snapshot?.then((result) => {
      if (!active) return;
      // A failed revalidation keeps the already-loaded rounds on screen.
      if (result.detail || data.detail === null) {
        detail = result.detail;
        updateDetail(detail);
        error = result.error;
        updateError(error);
      }
      loading = false;
      updateLoading(loading);
    });
    return () => {
      active = false;
    };
  }, [data]);
  return (
    <>
      <title>{`${data.modelName} · Submissions · Numereng`}</title>
      <div className="-mx-8 -mt-14 -mb-8 flex min-h-screen flex-col overflow-x-hidden md:-mt-8">
        <header className="flex shrink-0 flex-wrap items-end justify-between gap-4 px-8 pt-14 pb-5 md:pt-8">
          <div className="min-w-0">
            <AppLink
              href="/submissions"
              className="text-sm text-muted-foreground transition-colors hover:text-foreground"
            >
              {'← Submissions'}
            </AppLink>
            <div className="mt-2 flex flex-wrap items-center gap-3">
              <h1 className="font-mono text-2xl font-semibold tracking-tight text-foreground">
                {data.modelName}
              </h1>
              {summary?.data_version ? (
                <span className="rounded border border-white/10 px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">
                  {summary.data_version}
                </span>
              ) : null}
              {statusLabel ? (
                <span className="rounded bg-white/[0.05] px-2 py-0.5 text-xs text-muted-foreground">
                  {statusLabel}
                </span>
              ) : null}
            </div>
          </div>
          {detail ? (
            <span className="shrink-0 rounded-md border border-white/10 px-2.5 py-1 text-xs text-muted-foreground">
              {roundCount}
              {roundCount === 1 ? 'slot round' : 'slot rounds'}
            </span>
          ) : null}
        </header>
        {loading ? (
          <div className="px-8 pb-8">
            <LoadingState variant="chart" label="Loading model snapshot"></LoadingState>
          </div>
        ) : error ? (
          <p role="alert" className="px-8 py-5 text-sm text-red-300">
            {error}
            <Button
              variant="control"
              onClick={retrySnapshot}
              className="underline underline-offset-2"
            >
              {'Retry'}
            </Button>
          </p>
        ) : !detail ? (
          <div className="px-8 pb-8">
            <AccentCard paddingClass="px-5 py-5" roundedClass="rounded-lg">
              {() => (
                <>
                  <div className="flex flex-col gap-2">
                    <p className="text-sm font-medium text-foreground">
                      {' No submission snapshot found for '}
                      <code className="font-mono">{data.modelName}</code>
                      {'. '}
                    </p>
                    <p className="text-sm text-muted-foreground">
                      {' Refresh with '}
                      <code className="font-mono text-foreground">
                        {'uv run numereng submissions refresh'}
                      </code>
                      {', or go back to the '}
                      <AppLink href="/submissions" className="underline underline-offset-2">
                        {'submissions list'}
                      </AppLink>
                      {'. '}
                    </p>
                  </div>
                </>
              )}
            </AccentCard>
          </div>
        ) : (
          <div className="flex flex-1 flex-col border-t-[1.5px] border-white/12">
            <SubmissionDetailPanel
              item={detail}
              detail={detail}
              loading={false}
              showHeader={false}
            ></SubmissionDetailPanel>
          </div>
        )}
      </div>
    </>
  );
}
