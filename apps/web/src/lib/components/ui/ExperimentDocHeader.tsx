import { Fragment, useMemo } from 'react';
import {
  type ExperimentDocContext,
  type ExperimentDocHeaderEntry,
  normalizedHeaderLabel,
} from '$lib/markdown/experiment';
import { renderMarkdownInline } from '$lib/markdown/render';
export default function ExperimentDocHeader(props: {
  title: string | null;
  headerEntries?: ExperimentDocHeaderEntry[];
  context: ExperimentDocContext;
}) {
  function formatDate(value: string | null, includeTime: boolean): string {
    if (!value) return '—';
    const parsed = new Date(value);
    if (Number.isNaN(parsed.getTime())) return value;
    const formatter = new Intl.DateTimeFormat('en-US', {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      ...(includeTime
        ? {
            hour: '2-digit',
            minute: '2-digit',
            timeZoneName: 'short',
          }
        : {}),
    });
    return formatter.format(parsed);
  }
  const _defaultheaderEntries = useMemo<NonNullable<(typeof props)['headerEntries']>>(() => [], []);
  const { title, headerEntries = _defaultheaderEntries, context } = props;
  const HEADER_FIELDS = new Set([
    'id',
    'created',
    'updated',
    'status',
    'champion run',
    'champion',
    'tags',
  ]);
  const entryMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const entry of headerEntries) {
      map.set(normalizedHeaderLabel(entry.label), entry.value);
    }
    return map;
  }, [headerEntries]);
  const displayTitle = useMemo(
    () => title?.trim() || context.name || context.experimentId,
    [title, context],
  );
  const displayCreated = useMemo(
    () => formatDate(context.createdAt || entryMap.get('created') || null, false),
    [context, entryMap],
  );
  const extraEntries = useMemo(
    () =>
      headerEntries.filter((entry) => {
        const normalized = normalizedHeaderLabel(entry.label);
        if (
          normalized === 'tags' ||
          normalized === 'champion' ||
          normalized === 'champion run' ||
          normalized === 'id' ||
          normalized === 'status'
        ) {
          return false;
        }
        return !HEADER_FIELDS.has(normalized);
      }),
    [headerEntries],
  );
  const runSummary = useMemo(() => {
    const { completedRuns, failedRuns, totalRuns } = context.stats;
    const completed =
      completedRuns + failedRuns === totalRuns
        ? `${completedRuns} completed`
        : `${completedRuns}/${totalRuns} completed`;
    return failedRuns > 0
      ? `${completed} / ${failedRuns} failed attempt${failedRuns === 1 ? '' : 's'}`
      : completed;
  }, [context]);
  const statItems = useMemo(
    () => [
      {
        label: 'Runs',
        value: runSummary,
      },
      {
        label: 'HPO Studies',
        value: String(context.stats.studyCount),
      },
      {
        label: 'Ensembles',
        value: String(context.stats.ensembleCount),
      },
    ],
    [runSummary, context],
  );
  return (
    <section className="mb-4 pb-0">
      <div className="space-y-3">
        <div>
          <h1 className="text-4xl leading-tight font-semibold tracking-tight text-foreground">
            {displayTitle}
          </h1>
        </div>
        <div className="space-y-2 text-sm">
          <div className="flex flex-wrap gap-x-8 gap-y-2">
            <div className="flex items-baseline gap-3">
              <span className="text-[11px] font-medium uppercase tracking-[0.18em] text-muted-foreground">
                {'Created'}
              </span>
              <span className="font-medium text-foreground">{displayCreated}</span>
            </div>
          </div>
          <div className="flex flex-wrap gap-x-8 gap-y-2">
            {statItems.length
              ? Array.from(statItems).map((item, __index) => (
                  <Fragment key={item.label}>
                    <div className="flex items-baseline gap-3">
                      <span className="text-[11px] font-medium uppercase tracking-[0.18em] text-muted-foreground">
                        {item.label}
                      </span>
                      <span className="tabular-nums font-medium text-foreground">{item.value}</span>
                    </div>
                  </Fragment>
                ))
              : null}
          </div>
        </div>
        <div className="space-y-0">
          {extraEntries.length > 0 ? (
            <div className="grid gap-2 py-3 md:grid-cols-[140px_minmax(0,1fr)] md:items-start">
              <div className="text-[11px] font-medium uppercase tracking-[0.18em] text-muted-foreground">
                {'Notes'}
              </div>
              <div className="space-y-2 text-sm leading-6 text-foreground experiment-header-inline">
                {extraEntries.length
                  ? Array.from(extraEntries).map((entry, __index) => (
                      <Fragment key={entry.label}>
                        <div>
                          <span className="mr-2 font-semibold text-foreground">
                            {entry.label}
                            {':'}
                          </span>
                          <span
                            className="raw-html"
                            dangerouslySetInnerHTML={{
                              __html: renderMarkdownInline(entry.value),
                            }}
                          />
                        </div>
                      </Fragment>
                    ))
                  : null}
              </div>
            </div>
          ) : null}
        </div>
      </div>
    </section>
  );
}
