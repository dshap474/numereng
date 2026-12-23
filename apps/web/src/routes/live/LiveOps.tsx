import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import type * as React from 'react';
import './LiveOps.css';
import { Button, Input, LoadingSkeleton } from 'numereng-ui';
import { Fragment, useDeferredValue, useEffect, useMemo, useRef, useState } from 'react';
import type {
  ExperimentOverviewItem,
  ExperimentOverviewResponse,
  LiveExperimentOverview,
  LiveRunOverview,
  RunJob,
  RunJobListResponse,
} from '$lib/api/client';
import { createApi } from '$lib/api/client';
import AccentCard from '$lib/components/ui/AccentCard';
import LoadingState from '$lib/components/ui/LoadingState';
import { ensureClientPerfObservers, mark, measure } from '$lib/perf';
import { startVisiblePolling } from '$lib/polling';
import { AppLink } from '$lib/react/navigation';
import { DynamicElement, parseStyle, renderSlot, WindowEvents } from '$lib/react/view';
import {
  cachedHistory,
  HISTORY_PAGE_SIZE,
  isFresh,
  loadHistory,
  rememberOverview,
} from './liveCache';

type OverviewSource = NonNullable<ExperimentOverviewResponse['sources']>[number];
type LiveRunRow = LiveRunOverview & {
  experiment: LiveExperimentOverview;
};
const timeFormatter = new Intl.DateTimeFormat(undefined, {
  hour: 'numeric',
  minute: '2-digit',
});
const dateFormatter = new Intl.DateTimeFormat(undefined, {
  month: 'short',
  day: 'numeric',
});
export default function LiveOps(props: {
  pending?: boolean;
  data: {
    overview: ExperimentOverviewResponse;
    overviewPending: boolean;
    /** The overview came from the client cache and needs an immediate refresh. */
    overviewStale?: boolean;
    /** Page 0: a request in flight, or a cached page already rendered. */
    initialHistory?: RunJobListResponse | Promise<RunJobListResponse>;
  };
}) {
  async function refreshOverview(signal: AbortSignal) {
    const session = ++overviewPollSessionRef.current;
    mark(`live:remote-refresh:${session}:start`);
    try {
      const next = await createApi(globalThis.fetch, signal).getExperimentsOverview({
        include_remote: true,
      });
      if (!signal.aborted) {
        overview = next;
        rememberOverview(next);
        updateOverview(overview);
        updateOverviewHolding(false);
      }
    } catch {
      // Keep the last good snapshot while the feed is unavailable.
      if (!signal.aborted) updateOverviewHolding(true);
    } finally {
      mark(`live:remote-refresh:${session}:end`);
      measure(
        `live_remote_refresh:${session}`,
        `live:remote-refresh:${session}:start`,
        `live:remote-refresh:${session}:end`,
      );
      if (!signal.aborted) {
        overviewBootstrapPending = false;
        updateOverviewBootstrapPending(overviewBootstrapPending);
      }
    }
  }
  function handleKeydown(event: KeyboardEvent | React.KeyboardEvent) {
    if (event.key === 'Escape' && experimentDrawerOpen) {
      experimentDrawerOpen = false;
      updateExperimentDrawerOpen(experimentDrawerOpen);
    }
  }

  // --------------------------------------------------------------------------- //
  // Labels and tones
  // --------------------------------------------------------------------------- //
  function formatStatusLabel(status: string | null | undefined): string {
    const normalized = (status ?? '').toLowerCase();
    switch (normalized) {
      case 'running':
      case 'starting':
      case 'canceling':
        return 'TRAINING';
      case 'completed':
      case 'complete':
      case 'finished':
        return 'COMPLETED';
      default:
        return normalized ? normalized.toUpperCase() : 'UNKNOWN';
    }
  }
  function formatAttentionLabel(state: string | null | undefined): string {
    const normalized = (state ?? '').toLowerCase();
    return !normalized || normalized === 'none' ? 'stable' : normalized;
  }
  function formatStageLabel(stage: string | null | undefined): string {
    if (!stage) return 'awaiting stage';
    if (stage === 'score_predictions_post_run') return 'Scoring';
    return stage.replaceAll('_', ' ');
  }
  function experimentStatusClass(status: string | null | undefined): string {
    switch ((status ?? '').toLowerCase()) {
      case 'active':
        return 'bg-sky-400/8 text-sky-100 ring-1 ring-sky-400/14';
      case 'complete':
      case 'completed':
        return 'bg-emerald-400/10 text-emerald-200 ring-1 ring-emerald-400/20';
      default:
        return 'bg-white/[0.06] text-slate-300 ring-1 ring-white/8';
    }
  }
  function statusChipClass(status: string | null | undefined): string {
    switch ((status ?? '').toLowerCase()) {
      case 'running':
      case 'starting':
      case 'canceling':
        return 'bg-sky-400/10 text-sky-100 ring-1 ring-sky-400/16';
      case 'queued':
        return 'bg-white/[0.06] text-slate-200 ring-1 ring-white/10';
      case 'completed':
      case 'complete':
      case 'finished':
        return 'bg-emerald-400/12 text-emerald-200 ring-1 ring-emerald-400/20';
      case 'failed':
        return 'bg-red-400/12 text-red-200 ring-1 ring-red-400/20';
      case 'stale':
        return 'bg-amber-400/12 text-amber-200 ring-1 ring-amber-400/20';
      case 'canceled':
        return 'bg-yellow-400/12 text-yellow-100 ring-1 ring-yellow-400/20';
      default:
        return 'bg-white/[0.06] text-slate-300 ring-1 ring-white/8';
    }
  }
  function attentionClass(state: string | null | undefined): string {
    switch ((state ?? '').toLowerCase()) {
      case 'failed':
        return 'text-red-200 bg-red-500/[0.08] border-red-400/20';
      case 'stale':
        return 'text-amber-200 bg-amber-500/[0.08] border-amber-400/20';
      case 'canceled':
        return 'text-yellow-100 bg-yellow-500/[0.08] border-yellow-400/20';
      default:
        return 'text-slate-300 bg-transparent border-transparent';
    }
  }
  function experimentAccentClass(item: ExperimentOverviewItem): string {
    if (item.has_live) return 'border-l-sky-400/70';
    switch ((item.attention_state ?? '').toLowerCase()) {
      case 'failed':
        return 'border-l-red-400/80';
      case 'stale':
        return 'border-l-amber-400/80';
      case 'canceled':
        return 'border-l-yellow-400/80';
      default:
        return 'border-l-transparent';
    }
  }
  function formatSurfaceTime(value: string | null | undefined): string {
    if (!value) return 'No activity';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    const now = new Date();
    const isSameDay =
      date.getFullYear() === now.getFullYear() &&
      date.getMonth() === now.getMonth() &&
      date.getDate() === now.getDate();
    if (isSameDay) return timeFormatter.format(date);
    return `${dateFormatter.format(date)} · ${timeFormatter.format(date)}`;
  }
  function formatSurfaceDate(value: string | null | undefined): string {
    if (!value) return 'Unknown';
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? value : dateFormatter.format(date);
  }
  function formatDuration(
    start: string | null | undefined,
    end: string | null | undefined,
  ): string {
    if (!start) return '—';
    const ms = (end ? new Date(end).getTime() : Date.now()) - new Date(start).getTime();
    if (!Number.isFinite(ms) || ms < 0) return '—';
    const minutes = Math.round(ms / 60_000);
    if (minutes < 60) return `${minutes}m`;
    const hours = Math.floor(minutes / 60);
    return hours < 48 ? `${hours}h ${minutes % 60}m` : `${Math.floor(hours / 24)}d ${hours % 24}h`;
  }
  function fileName(value: string | null | undefined): string {
    return value ? value.split(/[\\/]/).pop() || value : '—';
  }
  function experimentMeta(item: ExperimentOverviewItem): string {
    const parts = [`${item.run_count ?? 0} runs`];
    if (item.tags.length > 0) parts.push(item.tags.slice(0, 3).join(' · '));
    return parts.join(' · ');
  }
  function sourceMeta(
    sourceKind: string | null | undefined,
    sourceLabel: string | null | undefined,
  ): string | null {
    if (!sourceKind || sourceKind === 'local') return null;
    return sourceLabel ? `${sourceKind.toUpperCase()} · ${sourceLabel}` : sourceKind.toUpperCase();
  }
  function sourceAvailabilityClass(source: OverviewSource): string {
    switch ((source.state ?? '').toLowerCase()) {
      case 'live':
        return 'bg-emerald-400/12 text-emerald-200 ring-1 ring-emerald-400/20';
      case 'cached':
        return 'bg-amber-400/12 text-amber-100 ring-1 ring-amber-400/20';
      case 'unavailable':
        return 'bg-red-400/12 text-red-200 ring-1 ring-red-400/20';
      default:
        return 'bg-white/[0.06] text-slate-300 ring-1 ring-white/8';
    }
  }
  function sourceDetail(source: OverviewSource): string {
    if (source.last_bootstrap_error) return source.last_bootstrap_error;
    if ((source.state ?? '').toLowerCase() === 'cached') return 'using last successful snapshot';
    if ((source.state ?? '').toLowerCase() === 'unavailable') return 'snapshot unavailable';
    if (source.last_bootstrap_at)
      return `bootstrapped ${formatSurfaceTime(source.last_bootstrap_at)}`;
    return 'remote source ready';
  }
  function sourceStatusDotClass(source: OverviewSource | null): string {
    return (source?.state ?? '').toLowerCase() === 'live' ? 'bg-emerald-400' : 'bg-red-400';
  }

  // --------------------------------------------------------------------------- //
  // Source-aware keys and run progress
  // --------------------------------------------------------------------------- //
  function experimentKey(item: ExperimentOverviewItem): string {
    return `${item.source_kind ?? 'local'}:${item.source_id ?? 'local'}:${item.experiment_id}`;
  }
  function liveRunKey(run: LiveRunRow): string {
    return [
      run.source_kind ?? run.experiment.source_kind ?? 'local',
      run.source_id ?? run.experiment.source_id ?? 'local',
      run.experiment.experiment_id,
      run.job_id ?? 'job',
      run.run_id,
    ].join(':');
  }
  function normalizedProgressMode(run: LiveRunOverview): 'exact' | 'estimated' | 'indeterminate' {
    const mode = (run.progress_mode ?? '').toLowerCase();
    if (mode === 'exact' || mode === 'estimated' || mode === 'indeterminate') return mode;
    return run.progress_percent == null ? 'indeterminate' : 'exact';
  }
  function liveStatusLabel(run: Pick<LiveRunOverview, 'status' | 'current_stage'>): string {
    if (
      run.current_stage === 'score_predictions_post_run' &&
      ['starting', 'running'].includes(run.status.toLowerCase())
    )
      return 'SCORING';
    return formatStatusLabel(run.status);
  }
  function runDetail(run: LiveRunOverview): string {
    if (run.current_stage === 'score_predictions_post_run')
      return formatStageLabel(run.current_stage);
    return (
      run.progress_label ||
      (run.current_stage ? formatStageLabel(run.current_stage) : 'Awaiting progress signal')
    );
  }
  function progressValueLabel(run: LiveRunOverview): string {
    if (run.progress_percent == null || Number.isNaN(run.progress_percent)) return '—';
    return `${Math.round(run.progress_percent)}%`;
  }
  function progressWidth(value: number | null | undefined): string {
    if (value == null || Number.isNaN(value)) return '0%';
    return `${Math.max(0, Math.min(100, value))}%`;
  }
  function progressFillClass(run: LiveRunOverview): string {
    const classes = ['mission-progress-fill', 'mission-progress-fill-active'];
    if (normalizedProgressMode(run) === 'estimated')
      classes.push('mission-progress-fill-estimated');
    return classes.join(' ');
  }
  function experimentHref(experimentId: string | null | undefined, tab = 'runops'): string | null {
    return experimentId ? `/experiments/${encodeURIComponent(experimentId)}?tab=${tab}` : null;
  }
  const { data, pending = false } = props;
  const cachedFirstHistory = data.initialHistory instanceof Promise ? null : data.initialHistory;
  const routeOverview = () => data.overview;
  const routeOverviewPending = () => data.overviewPending;
  let [overview, updateOverview] = useState<ExperimentOverviewResponse>(() => routeOverview());
  let [overviewBootstrapPending, updateOverviewBootstrapPending] = useState(() =>
    routeOverviewPending(),
  );
  const [overviewHolding, updateOverviewHolding] = useState(false);
  let [remoteSourcesViewOpen, updateRemoteSourcesViewOpen] = useState(() => false);
  let [experimentDrawerOpen, updateExperimentDrawerOpen] = useState(() => false);
  let [experimentQuery, updateExperimentQuery] = useState(() => '');
  const overviewPollSessionRef = useRef(0);
  const initialHistoryRef = useRef(data.initialHistory);
  let [historyPage, updateHistoryPage] = useState(() => 0);
  const [historyJobs, updateHistoryJobs] = useState<RunJob[]>(
    () => cachedFirstHistory?.items ?? [],
  );
  const [historyTotal, updateHistoryTotal] = useState(() => cachedFirstHistory?.total ?? 0);
  const [historyLoading, updateHistoryLoading] = useState(() => !cachedFirstHistory);
  const [historyError, updateHistoryError] = useState(() => false);
  const deferredExperimentQuery = useDeferredValue(experimentQuery);
  const experiments = useMemo(() => overview.experiments ?? [], [overview]);
  const liveExperiments = useMemo(() => overview.live_experiments ?? [], [overview]);
  const sources = useMemo(() => overview.sources ?? [], [overview]);
  const remoteSources = useMemo(() => sources.filter((source) => source.kind === 'ssh'), [sources]);
  const primaryRemoteSource = useMemo(() => remoteSources[0] ?? null, [remoteSources]);
  const summary = useMemo(() => overview.summary, [overview]);
  const liveRows = useMemo(
    () =>
      liveExperiments.flatMap((experiment) =>
        experiment.runs.map(
          (run): LiveRunRow => ({
            ...run,
            experiment,
          }),
        ),
      ),
    [liveExperiments],
  );
  const trainingRows = useMemo(
    () =>
      liveRows
        .filter((run) => (run.status ?? '').toLowerCase() !== 'queued')
        .toSorted((a, b) => String(b.updated_at ?? '').localeCompare(String(a.updated_at ?? ''))),
    [liveRows],
  );
  const queuedRows = useMemo(
    () => liveRows.filter((run) => (run.status ?? '').toLowerCase() === 'queued'),
    [liveRows],
  );
  const liveLoading = useMemo(
    () => overviewBootstrapPending && liveRows.length === 0,
    [overviewBootstrapPending, liveRows],
  );
  const remoteSourcesLoading = useMemo(
    () => overviewBootstrapPending && remoteSources.length === 0,
    [overviewBootstrapPending, remoteSources],
  );
  const historyPageCount = useMemo(
    () => Math.max(1, Math.ceil(historyTotal / HISTORY_PAGE_SIZE)),
    [historyTotal],
  );
  const filteredExperiments = useMemo(() => {
    const query = deferredExperimentQuery.trim().toLowerCase();
    if (!query) return experiments;
    return experiments.filter((item) =>
      [item.name, item.experiment_id, ...item.tags].join(' ').toLowerCase().includes(query),
    );
  }, [deferredExperimentQuery, experiments]);
  useEffect(() => {
    ensureClientPerfObservers();
  }, []);
  useEffect(() => {
    mark('live:local-ready:start');
    overview = routeOverview();
    updateOverview(overview);
    overviewBootstrapPending = routeOverviewPending();
    updateOverviewBootstrapPending(overviewBootstrapPending);
    queueMicrotask(() => {
      mark('live:local-ready:end');
      measure('live_local_payload_ready', 'live:local-ready:start', 'live:local-ready:end');
    });
  }, [data]);

  // --------------------------------------------------------------------------- //
  // Serial overview and history polling
  // --------------------------------------------------------------------------- //
  useEffect(() => {
    if (pending) return;
    return startVisiblePolling(refreshOverview, 10_000, {
      immediate: data.overviewPending || data.overviewStale === true,
    });
  }, [pending]);
  // Paging shows a cached page in the same frame as the click, then revalidates it.
  function showHistoryPage(page: number) {
    const cached = cachedHistory(page);
    historyPage = page;
    updateHistoryPage(page);
    if (cached) {
      updateHistoryJobs(cached.value.items);
      updateHistoryTotal(cached.value.total);
    }
    updateHistoryLoading(!cached);
  }
  useEffect(() => {
    if (pending) return;
    const page = historyPage;
    const initial = page === 0 ? initialHistoryRef.current : undefined;
    initialHistoryRef.current = undefined;
    let initialRequest = initial instanceof Promise ? initial : undefined;
    const cached = initialRequest ? null : cachedHistory(page);
    // Warm the next page once per visit so "Older" renders from cache.
    let nextPagePrefetched = false;
    const prefetchNextPage = (total: number) => {
      if (nextPagePrefetched || (page + 1) * HISTORY_PAGE_SIZE >= total) return;
      nextPagePrefetched = true;
      if (!cachedHistory(page + 1)) void loadHistory(page + 1).catch(() => {});
    };
    if (cached) prefetchNextPage(cached.value.total);
    return startVisiblePolling(
      async (signal) => {
        try {
          const request = initialRequest ?? loadHistory(page, signal);
          initialRequest = undefined;
          const next = await request;
          if (signal.aborted) return;
          updateHistoryJobs(next.items);
          updateHistoryTotal(next.total);
          updateHistoryError(false);
          prefetchNextPage(next.total);
        } catch {
          if (!signal.aborted) updateHistoryError(true);
        } finally {
          if (!signal.aborted) updateHistoryLoading(false);
        }
      },
      30_000,
      { immediate: !isFresh(cached) },
    );
  }, [historyPage, pending]);
  return (() => {
    const paneHeader = (kicker: string, title: string, meta: string, loading = false) => (
      <>
        <div
          className={[
            'mission-pane-header border-y-[1.5px] border-white/12 px-5 py-4',
            'nui-p4mqfw',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={['flex items-end justify-between gap-4', 'nui-p4mqfw']
              .filter(Boolean)
              .join(' ')}
          >
            <div className="nui-p4mqfw">
              <p
                className={[
                  'font-mono text-[11px] uppercase tracking-[0.28em] text-slate-400',
                  'nui-p4mqfw',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {kicker}
              </p>
              <h2
                className={['mt-2 text-lg font-semibold text-white', 'nui-p4mqfw']
                  .filter(Boolean)
                  .join(' ')}
              >
                {title}
              </h2>
            </div>
            {loading ? (
              <LoadingSkeleton
                variant="text"
                width="10ch"
                label={`Loading ${title.toLowerCase()}`}
              />
            ) : (
              <p
                className={[
                  'font-mono text-[11px] uppercase tracking-[0.18em] text-slate-300/80',
                  'nui-p4mqfw',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {meta}
              </p>
            )}
          </div>
        </div>
      </>
    );
    const emptyState = (title: string, detail: string) => (
      <>
        <div
          className={[
            'flex flex-1 items-center justify-center px-6 py-10 text-center',
            'nui-p4mqfw',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div className="nui-p4mqfw">
            <p
              className={['text-sm font-medium text-white', 'nui-p4mqfw'].filter(Boolean).join(' ')}
            >
              {title}
            </p>
            <p className={['mt-2 text-sm text-slate-400', 'nui-p4mqfw'].filter(Boolean).join(' ')}>
              {detail}
            </p>
          </div>
        </div>
      </>
    );
    return (
      <>
        <WindowEvents onkeydown={handleKeydown} />
        <title className="nui-p4mqfw">{'Live Ops · Numereng'}</title>
        <div
          aria-busy={pending || undefined}
          data-page-skeleton={pending ? 'live' : undefined}
          className={[
            'mission-shell -mx-8 -mt-14 -mb-8 flex h-screen min-h-0 flex-col overflow-x-hidden overflow-y-auto md:-mt-8 xl:overflow-hidden',
            'nui-p4mqfw',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <section
            className={[
              'mission-panel mission-surface flex min-h-0 flex-1 flex-col overflow-hidden border-t border-white/8',
              'nui-p4mqfw',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            <header
              className={['mission-toolbar px-5 pt-14 pb-4 sm:px-6 md:pt-4', 'nui-p4mqfw']
                .filter(Boolean)
                .join(' ')}
            >
              <div
                className={[
                  'flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between',
                  'nui-p4mqfw',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <div className={['min-w-0', 'nui-p4mqfw'].filter(Boolean).join(' ')}>
                  <p
                    className={[
                      'font-mono text-[11px] uppercase tracking-[0.32em] text-slate-400',
                      'nui-p4mqfw',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Mission Control'}
                  </p>
                  <div
                    className={['mt-2 flex flex-wrap items-end gap-x-4 gap-y-2', 'nui-p4mqfw']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <h1
                      className={[
                        'text-[clamp(1.95rem,3.2vw,2.7rem)] font-semibold tracking-[-0.05em] text-white',
                        'nui-p4mqfw',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Live Ops'}
                    </h1>
                    <p
                      className={[
                        'pb-1 font-mono text-[11px] uppercase tracking-[0.18em] text-slate-400',
                        'nui-p4mqfw',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {pending ? (
                        <LoadingSkeleton variant="text" width="2ch" />
                      ) : (
                        trainingRows.length
                      )}
                      {' training · '}
                      {pending ? <LoadingSkeleton variant="text" width="2ch" /> : queuedRows.length}
                      {' queued · pulse '}
                      {pending ? (
                        <LoadingSkeleton variant="text" width="7ch" />
                      ) : (
                        formatSurfaceTime(overview.generated_at)
                      )}
                      {overviewHolding ? (
                        <span
                          role="status"
                          title="The latest refresh failed; showing the last good snapshot."
                          className="text-amber-300"
                        >
                          {' · holding'}
                        </span>
                      ) : null}
                    </p>
                  </div>
                </div>
                <div
                  className={['flex flex-wrap items-center gap-3 xl:justify-end', 'nui-p4mqfw']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <Button
                    variant="control"
                    type="button"
                    aria-haspopup="dialog"
                    disabled={pending}
                    aria-expanded={experimentDrawerOpen}
                    onClick={() => {
                      experimentDrawerOpen = true;
                      updateExperimentDrawerOpen(experimentDrawerOpen);
                      return experimentDrawerOpen;
                    }}
                    className={['remote-summary-link', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                  >
                    <span
                      className={['text-sm font-semibold text-white', 'nui-p4mqfw']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Experiments'}
                    </span>
                    <span
                      className={['font-mono text-[11px] text-slate-400', 'nui-p4mqfw']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {pending ? (
                        <LoadingSkeleton variant="text" width="3ch" />
                      ) : (
                        summary.total_experiments
                      )}
                    </span>
                  </Button>
                  {remoteSourcesLoading ? (
                    <LoadingSkeleton variant="text" width="14ch" label="Loading sources" />
                  ) : primaryRemoteSource ? (
                    <Button
                      variant="control"
                      type="button"
                      onClick={() => {
                        remoteSourcesViewOpen = !remoteSourcesViewOpen;
                        updateRemoteSourcesViewOpen(remoteSourcesViewOpen);
                        return remoteSourcesViewOpen;
                      }}
                      className={['remote-summary-link', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                    >
                      <span
                        className={[
                          `remote-status-dot rounded-full ${sourceStatusDotClass(primaryRemoteSource)}`,
                          'nui-p4mqfw',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      ></span>
                      <span
                        className={['truncate text-sm font-semibold text-white', 'nui-p4mqfw']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {primaryRemoteSource.label}
                      </span>
                    </Button>
                  ) : (
                    <div
                      className={['remote-summary-empty text-sm', 'nui-p4mqfw']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'No remote sources'}
                    </div>
                  )}
                </div>
              </div>
            </header>
            {remoteSourcesViewOpen ? (
              <section
                className={['flex min-h-0 flex-1 flex-col', 'nui-p4mqfw'].filter(Boolean).join(' ')}
              >
                <div
                  className={[
                    'flex items-start justify-between gap-4 border-b border-white/8 px-5 py-4 sm:px-6',
                    'nui-p4mqfw',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div className="nui-p4mqfw">
                    <p
                      className={[
                        'font-mono text-[11px] uppercase tracking-[0.28em] text-slate-400',
                        'nui-p4mqfw',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Remote Sources'}
                    </p>
                    <h2
                      className={['mt-2 text-lg font-semibold text-white', 'nui-p4mqfw']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Federated monitors'}
                    </h2>
                  </div>
                  <Button
                    variant="control"
                    type="button"
                    aria-label="Close remote sources"
                    onClick={() => {
                      remoteSourcesViewOpen = false;
                      updateRemoteSourcesViewOpen(remoteSourcesViewOpen);
                      return remoteSourcesViewOpen;
                    }}
                    className={['remote-close-button', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                  >
                    <span aria-hidden="true" className="nui-p4mqfw">
                      {'X'}
                    </span>
                  </Button>
                </div>
                <div
                  className={['flex-1 min-h-0 overflow-y-auto px-5 py-5 sm:px-6', 'nui-p4mqfw']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div
                    className={['grid gap-4 xl:grid-cols-2 2xl:grid-cols-3', 'nui-p4mqfw']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {remoteSources.length
                      ? Array.from(remoteSources).map((source, __index) => (
                          <Fragment key={source.id}>
                            <article
                              className={[
                                'remote-source-detail-card rounded-[1.1rem] border border-white/8 px-4 py-4',
                                'nui-p4mqfw',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <div
                                className={['flex items-start justify-between gap-3', 'nui-p4mqfw']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['min-w-0', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                                >
                                  <p
                                    className={[
                                      'truncate text-sm font-semibold text-white',
                                      'nui-p4mqfw',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {source.label}
                                  </p>
                                  <p
                                    className={[
                                      'mt-1 font-mono text-[10px] uppercase tracking-[0.14em] text-slate-400',
                                      'nui-p4mqfw',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {source.id}
                                    {source.host ? (
                                      <>
                                        {' · '}
                                        {source.host}
                                      </>
                                    ) : null}
                                  </p>
                                </div>
                                <span
                                  className={[
                                    `rounded-full px-2.5 py-1 text-[10px] font-medium uppercase ${sourceAvailabilityClass(source)}`,
                                    'nui-p4mqfw',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {(source.state ?? 'unknown').toUpperCase()}
                                </span>
                              </div>
                              <p
                                className={['mt-3 text-xs leading-5 text-slate-400', 'nui-p4mqfw']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {sourceDetail(source)}
                              </p>
                            </article>
                          </Fragment>
                        ))
                      : null}
                  </div>
                </div>
              </section>
            ) : (
              <div
                className={[
                  'flex min-h-0 flex-1 flex-col xl:grid xl:grid-cols-[minmax(0,1.45fr)_minmax(340px,1fr)]',
                  'nui-p4mqfw',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <section
                  aria-label="Active training"
                  className={[
                    'mission-pane flex min-h-0 flex-col border-b-[1.5px] border-white/12 xl:border-r-[1.5px] xl:border-b-0',
                    'nui-p4mqfw',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {renderSlot(
                    paneHeader,
                    'Live Operations',
                    'Training now',
                    `${trainingRows.length} active · 10s cadence`,
                    liveLoading,
                  )}
                  <div
                    className={['flex-1 min-h-0 overflow-y-auto', 'nui-p4mqfw']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {liveLoading ? (
                      <div className="p-5">
                        <LoadingState variant="cards" label="Loading active training" rows={2} />
                      </div>
                    ) : trainingRows.length === 0 ? (
                      renderSlot(
                        emptyState,
                        'Nothing is training right now.',
                        'Runs appear here the moment a worker picks them up.',
                      )
                    ) : (
                      <div
                        className={['space-y-3 px-4 py-4', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                      >
                        {trainingRows.length
                          ? Array.from(trainingRows).map((run, __index) => (
                              <Fragment key={liveRunKey(run)}>
                                {(() => {
                                  const href =
                                    run.detail_href ?? experimentHref(run.experiment.experiment_id);
                                  return (
                                    <article
                                      className={[
                                        'mission-primary-run rounded-[1.15rem] border border-white/8 px-4 py-4',
                                        'nui-p4mqfw',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <div
                                        className={[
                                          'flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between',
                                          'nui-p4mqfw',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <div
                                          className={['min-w-0', 'nui-p4mqfw']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <div
                                            className={[
                                              'flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.18em] text-slate-400',
                                              'nui-p4mqfw',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            <span
                                              className={[
                                                'live-dot rounded-full bg-sky-400',
                                                'nui-p4mqfw',
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                            ></span>
                                            <span
                                              className={['truncate', 'nui-p4mqfw']
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {run.experiment.name}
                                            </span>
                                          </div>
                                          <p
                                            className={[
                                              'mt-2 truncate text-base font-semibold text-white',
                                              'nui-p4mqfw',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            <DynamicElement
                                              as={href ? AppLink : 'span'}
                                              href={href ?? undefined}
                                              className={[
                                                href
                                                  ? 'hover:underline underline-offset-4'
                                                  : undefined,
                                                'nui-p4mqfw',
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {run.config_label}
                                            </DynamicElement>
                                          </p>
                                          <p
                                            className={[
                                              'mt-1 font-mono text-[11px] text-slate-400',
                                              'nui-p4mqfw',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {run.run_id}
                                            {run.backend ? (
                                              <>
                                                {' · '}
                                                {run.backend}
                                              </>
                                            ) : null}
                                            {sourceMeta(run.source_kind, run.source_label) ? (
                                              <>
                                                {' · '}
                                                {sourceMeta(run.source_kind, run.source_label)}
                                              </>
                                            ) : null}
                                          </p>
                                        </div>
                                        <div
                                          className={[
                                            'flex shrink-0 items-center gap-2',
                                            'nui-p4mqfw',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {(run.experiment.attention_state ?? 'none') !== 'none' ? (
                                            <span
                                              className={[
                                                `rounded-full border px-2 py-0.5 text-[10px] uppercase ${attentionClass(run.experiment.attention_state)}`,
                                                'nui-p4mqfw',
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {formatAttentionLabel(run.experiment.attention_state)}
                                            </span>
                                          ) : null}
                                          <span
                                            className={[
                                              `inline-flex rounded-full px-2.5 py-1 text-[10px] font-medium uppercase ${statusChipClass(run.status)}`,
                                              'nui-p4mqfw',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {liveStatusLabel(run)}
                                          </span>
                                        </div>
                                      </div>
                                      <div
                                        className={['mission-progress-layout mt-4', 'nui-p4mqfw']
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <div
                                          className={['min-w-0', 'nui-p4mqfw']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <div
                                            role="progressbar"
                                            aria-label={`${run.experiment.name} ${run.config_label}`}
                                            aria-valuemin={0}
                                            aria-valuemax={100}
                                            aria-valuenow={
                                              normalizedProgressMode(run) === 'indeterminate'
                                                ? undefined
                                                : Math.round(run.progress_percent ?? 0)
                                            }
                                            aria-valuetext={`${progressValueLabel(run)}, ${runDetail(run)}`}
                                            className={['mission-progress-rail', 'nui-p4mqfw']
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {normalizedProgressMode(run) === 'indeterminate' ? (
                                              <span
                                                className={[
                                                  'mission-progress-indeterminate',
                                                  'nui-p4mqfw',
                                                ]
                                                  .filter(Boolean)
                                                  .join(' ')}
                                              ></span>
                                            ) : (
                                              <span
                                                className={[progressFillClass(run), 'nui-p4mqfw']
                                                  .filter(Boolean)
                                                  .join(' ')}
                                                style={{
                                                  ...parseStyle(
                                                    `width: ${progressWidth(run.progress_percent)}`,
                                                  ),
                                                }}
                                              ></span>
                                            )}
                                          </div>
                                          <p
                                            className={[
                                              'mt-2 font-mono text-[11px] uppercase tracking-[0.14em] text-slate-400',
                                              'nui-p4mqfw',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {runDetail(run)}
                                            {' · updated '}
                                            {formatSurfaceTime(run.updated_at)}
                                          </p>
                                        </div>
                                        <div
                                          className={['mission-progress-value-wrap', 'nui-p4mqfw']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <p
                                            className={['mission-progress-value', 'nui-p4mqfw']
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {progressValueLabel(run)}
                                          </p>
                                          {normalizedProgressMode(run) === 'estimated' ? (
                                            <span
                                              className={['mission-estimate-pill', 'nui-p4mqfw']
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {'EST'}
                                            </span>
                                          ) : null}
                                        </div>
                                      </div>
                                    </article>
                                  );
                                })()}
                              </Fragment>
                            ))
                          : null}
                      </div>
                    )}
                    <div
                      className={['border-t-[1.5px] border-white/12', 'nui-p4mqfw']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {renderSlot(
                        paneHeader,
                        'Queue',
                        'Waiting to train',
                        `${queuedRows.length} queued`,
                        liveLoading,
                      )}
                      {liveLoading ? (
                        <div className="p-5">
                          <LoadingState variant="list" label="Loading queued runs" rows={3} />
                        </div>
                      ) : queuedRows.length === 0 ? (
                        <p
                          className={['px-5 py-6 text-sm text-slate-400', 'nui-p4mqfw']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'The queue is empty.'}
                        </p>
                      ) : (
                        <ol
                          className={['divide-y divide-white/8', 'nui-p4mqfw']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {queuedRows.length
                            ? Array.from(queuedRows).map((run, index) => (
                                <Fragment key={liveRunKey(run)}>
                                  <li
                                    className={['flex items-center gap-4 px-5 py-3', 'nui-p4mqfw']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <span
                                      className={[
                                        'w-6 shrink-0 font-mono text-[11px] text-slate-500',
                                        'nui-p4mqfw',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {index + 1}
                                    </span>
                                    <div
                                      className={['min-w-0 flex-1', 'nui-p4mqfw']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <p
                                        className={[
                                          'truncate text-sm font-medium text-white',
                                          'nui-p4mqfw',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {run.config_label}
                                      </p>
                                      <p
                                        className={[
                                          'truncate font-mono text-[11px] text-slate-400',
                                          'nui-p4mqfw',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {run.experiment.name}
                                      </p>
                                    </div>
                                    <span
                                      className={[
                                        'shrink-0 font-mono text-[11px] text-slate-400',
                                        'nui-p4mqfw',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'since '}
                                      {formatSurfaceTime(run.updated_at)}
                                    </span>
                                  </li>
                                </Fragment>
                              ))
                            : null}
                        </ol>
                      )}
                    </div>
                  </div>
                </section>
                <aside
                  aria-label="Run history"
                  className={['mission-pane flex min-h-0 flex-col', 'nui-p4mqfw']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div
                    className={['flex-1 min-h-0 overflow-y-auto', 'nui-p4mqfw']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {renderSlot(
                      paneHeader,
                      'History',
                      'All run jobs',
                      `${historyTotal} total`,
                      historyLoading && historyJobs.length === 0,
                    )}
                    {historyError ? (
                      <p
                        role="status"
                        className={['px-5 pt-3 text-xs text-amber-300', 'nui-p4mqfw']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {
                          'History could not refresh. Showing the last loaded page and retrying automatically.'
                        }
                      </p>
                    ) : null}
                    <Table
                      aria-busy={historyLoading || undefined}
                      className={[
                        'w-full text-left text-xs transition-opacity',
                        historyLoading && historyJobs.length > 0 ? 'opacity-60' : undefined,
                        'nui-p4mqfw',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <TableHeader
                        className={[
                          'font-mono text-[10px] uppercase tracking-[0.14em] text-slate-500',
                          'nui-p4mqfw',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <TableRow
                          className={['border-b border-white/8', 'nui-p4mqfw']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <TableHead
                            scope="col"
                            className={['px-5 py-2 font-normal', 'nui-p4mqfw']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Config'}
                          </TableHead>
                          <TableHead
                            scope="col"
                            className={['px-2 py-2 font-normal', 'nui-p4mqfw']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Status'}
                          </TableHead>
                          <TableHead
                            scope="col"
                            className={['px-2 py-2 text-right font-normal', 'nui-p4mqfw']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Took'}
                          </TableHead>
                          <TableHead
                            scope="col"
                            className={['px-5 py-2 text-right font-normal', 'nui-p4mqfw']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Finished'}
                          </TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody
                        className={['divide-y divide-white/6', 'nui-p4mqfw']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {historyJobs.length ? (
                          Array.from(historyJobs).map((job, __index) => (
                            <Fragment key={job.job_id}>
                              {(() => {
                                const href = experimentHref(job.experiment_id);
                                return (
                                  <TableRow
                                    className={['hover:bg-white/[0.03]', 'nui-p4mqfw']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <TableCell
                                      className={['max-w-0 px-5 py-2', 'nui-p4mqfw']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <DynamicElement
                                        as={href ? AppLink : 'span'}
                                        href={href ?? undefined}
                                        title={job.config_id}
                                        className={[
                                          `block truncate text-slate-100 ${href ? 'hover:underline underline-offset-4' : ''}`,
                                          'nui-p4mqfw',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {fileName(job.config_id)}
                                      </DynamicElement>
                                      <span
                                        className={[
                                          'block truncate font-mono text-[10px] text-slate-500',
                                          'nui-p4mqfw',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {job.experiment_id ?? 'no experiment'}
                                      </span>
                                    </TableCell>
                                    <TableCell
                                      className={['px-2 py-2', 'nui-p4mqfw']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <span
                                        className={[
                                          `rounded-full px-2 py-0.5 text-[10px] font-medium uppercase ${statusChipClass(job.status)}`,
                                          'nui-p4mqfw',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {formatStatusLabel(job.status)}
                                      </span>
                                    </TableCell>
                                    <TableCell
                                      className={[
                                        'px-2 py-2 text-right font-mono text-slate-300 tabular-nums',
                                        'nui-p4mqfw',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {formatDuration(job.started_at, job.finished_at)}
                                    </TableCell>
                                    <TableCell
                                      className={[
                                        'px-5 py-2 text-right font-mono text-slate-400 tabular-nums',
                                        'nui-p4mqfw',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {job.finished_at ? formatSurfaceTime(job.finished_at) : '—'}
                                    </TableCell>
                                  </TableRow>
                                );
                              })()}
                            </Fragment>
                          ))
                        ) : (
                          <TableRow className="nui-p4mqfw">
                            <TableCell
                              colSpan={4}
                              className={['px-5 py-6 text-center text-slate-400', 'nui-p4mqfw']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {historyLoading ? (
                                <LoadingState
                                  variant="table"
                                  label="Loading run history"
                                  rows={10}
                                  compact
                                />
                              ) : (
                                'No run jobs recorded.'
                              )}
                            </TableCell>
                          </TableRow>
                        )}
                      </TableBody>
                    </Table>
                    <nav
                      aria-label="History pages"
                      className={[
                        'flex items-center justify-between gap-3 px-5 py-3 font-mono text-[11px] text-slate-400',
                        'nui-p4mqfw',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <Button
                        variant="control"
                        type="button"
                        disabled={historyPage === 0}
                        onClick={() => showHistoryPage(historyPage - 1)}
                        className={['history-page-button', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                      >
                        {'← Newer'}
                      </Button>
                      <span className="nui-p4mqfw">
                        {'Page '}
                        {historyLoading && historyJobs.length === 0 ? (
                          <LoadingSkeleton variant="text" width="2ch" />
                        ) : (
                          historyPage + 1
                        )}
                        {' of '}
                        {historyLoading && historyJobs.length === 0 ? (
                          <LoadingSkeleton variant="text" width="2ch" />
                        ) : (
                          historyPageCount
                        )}
                      </span>
                      <Button
                        variant="control"
                        type="button"
                        disabled={historyPage + 1 >= historyPageCount}
                        onClick={() => showHistoryPage(historyPage + 1)}
                        className={['history-page-button', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                      >
                        {'Older →'}
                      </Button>
                    </nav>
                  </div>
                </aside>
              </div>
            )}
          </section>
        </div>
        {experimentDrawerOpen ? (
          <>
            <Button
              variant="control"
              type="button"
              aria-label="Close experiments"
              onClick={() => {
                experimentDrawerOpen = false;
                updateExperimentDrawerOpen(experimentDrawerOpen);
                return experimentDrawerOpen;
              }}
              className={['fixed inset-0 z-40 bg-black/55', 'nui-p4mqfw'].filter(Boolean).join(' ')}
            ></Button>
            <div
              role="dialog"
              aria-modal="true"
              aria-label="Experiment index"
              className={[
                'experiment-drawer fixed inset-y-0 right-0 z-50 flex w-[min(420px,100vw)] flex-col border-l border-white/10',
                'nui-p4mqfw',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              <div
                className={[
                  'flex items-start justify-between gap-4 border-b border-white/10 px-5 py-4',
                  'nui-p4mqfw',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <div className="nui-p4mqfw">
                  <p
                    className={[
                      'font-mono text-[11px] uppercase tracking-[0.28em] text-slate-400',
                      'nui-p4mqfw',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Experiment Index'}
                  </p>
                  <h2
                    className={['mt-2 text-lg font-semibold text-white', 'nui-p4mqfw']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'All experiments'}
                  </h2>
                  <p
                    className={[
                      'mt-1 font-mono text-[11px] uppercase tracking-[0.18em] text-slate-400',
                      'nui-p4mqfw',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {summary.total_experiments}
                    {' tracked · '}
                    {summary.attention_count ?? 0}
                    {' need attention'}
                  </p>
                </div>
                <Button
                  variant="control"
                  type="button"
                  aria-label="Close experiments"
                  onClick={() => {
                    experimentDrawerOpen = false;
                    updateExperimentDrawerOpen(experimentDrawerOpen);
                    return experimentDrawerOpen;
                  }}
                  className={['remote-close-button', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                >
                  <span aria-hidden="true" className="nui-p4mqfw">
                    {'X'}
                  </span>
                </Button>
              </div>
              <div className={['px-4 pt-3', 'nui-p4mqfw'].filter(Boolean).join(' ')}>
                <Input
                  type="search"
                  value={experimentQuery}
                  onChange={(event) => {
                    const next = event.currentTarget.value;
                    experimentQuery = next;
                    updateExperimentQuery(experimentQuery);
                  }}
                  autoFocus={true}
                  placeholder="Filter by name, id or tag"
                  aria-label="Filter experiments"
                  className={[
                    'w-full rounded-md border border-white/10 bg-white/[0.03] px-3 py-2 text-sm text-white placeholder:text-slate-500 focus:border-white/25 focus:outline-none',
                    'nui-p4mqfw',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                />
              </div>
              <div
                className={['flex-1 min-h-0 overflow-y-auto px-3 py-3', 'nui-p4mqfw']
                  .filter(Boolean)
                  .join(' ')}
              >
                <div className={['space-y-2.5', 'nui-p4mqfw'].filter(Boolean).join(' ')}>
                  {filteredExperiments.length ? (
                    Array.from(filteredExperiments).map((experiment, __index) => (
                      <Fragment key={experimentKey(experiment)}>
                        <AccentCard
                          href={experiment.detail_href ?? null}
                          paddingClass="px-4 py-3"
                          roundedClass="rounded-[1.05rem]"
                          accentClass={experimentAccentClass(experiment)}
                          className="experiment-row transition-colors duration-200 hover:bg-white/[0.04]"
                        >
                          {() => (
                            <>
                              <div
                                className={['flex items-start justify-between gap-4', 'nui-p4mqfw']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['min-w-0', 'nui-p4mqfw'].filter(Boolean).join(' ')}
                                >
                                  <div
                                    className={[
                                      'flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.18em] text-slate-400',
                                      'nui-p4mqfw',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <span className="nui-p4mqfw">
                                      {formatSurfaceDate(experiment.created_at)}
                                    </span>
                                    {experiment.has_live ? (
                                      <span
                                        className={[
                                          'inline-flex items-center gap-1.5 text-slate-300',
                                          'nui-p4mqfw',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            'live-dot rounded-full bg-sky-400',
                                            'nui-p4mqfw',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        ></span>
                                        {'live'}
                                      </span>
                                    ) : null}
                                  </div>
                                  <h3
                                    className={[
                                      'mt-1.5 truncate text-sm font-semibold text-white',
                                      'nui-p4mqfw',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {experiment.name}
                                  </h3>
                                </div>
                                <span
                                  className={[
                                    `inline-flex shrink-0 rounded-full px-2.5 py-1 text-[10px] font-medium uppercase ${experimentStatusClass(experiment.status)}`,
                                    'nui-p4mqfw',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {formatStatusLabel(experiment.status)}
                                </span>
                              </div>
                              <div
                                className={[
                                  'mt-2 flex items-center justify-between gap-3',
                                  'nui-p4mqfw',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <p
                                  className={[
                                    'min-w-0 truncate font-mono text-[11px] text-slate-300/90',
                                    'nui-p4mqfw',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {experimentMeta(experiment)}
                                </p>
                                {(experiment.attention_state ?? 'none') !== 'none' ? (
                                  <span
                                    className={[
                                      `rounded-full border px-2 py-0.5 text-[10px] uppercase ${attentionClass(experiment.attention_state)}`,
                                      'nui-p4mqfw',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {formatAttentionLabel(experiment.attention_state)}
                                  </span>
                                ) : null}
                              </div>
                              <div
                                className={[
                                  'mt-1.5 font-mono text-[11px] text-slate-500',
                                  'nui-p4mqfw',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {'Last activity '}
                                {formatSurfaceTime(experiment.latest_activity_at)}
                              </div>
                              {sourceMeta(experiment.source_kind, experiment.source_label) ? (
                                <div
                                  className={[
                                    'mt-1.5 font-mono text-[10px] uppercase tracking-[0.12em] text-slate-500',
                                    'nui-p4mqfw',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {sourceMeta(experiment.source_kind, experiment.source_label)}
                                </div>
                              ) : null}
                            </>
                          )}
                        </AccentCard>
                      </Fragment>
                    ))
                  ) : (
                    <p
                      className={['px-2 py-6 text-center text-sm text-slate-400', 'nui-p4mqfw']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'No experiments match.'}
                    </p>
                  )}
                </div>
              </div>
            </div>
          </>
        ) : null}
      </>
    );
  })();
}
