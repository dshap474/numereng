import './WorkspaceLiveOps.css';
import { Fragment, useEffect, useMemo, useState } from 'react';
import { createApi, type LiveExperimentOverview, type LiveRunOverview } from '$lib/api/client';
import { startVisiblePolling } from '$lib/polling';
import { AppLink } from '$lib/react/navigation';
import { normalizedSource, withSourceHref } from '$lib/source';

// --------------------------------------------------------------------------- //
// Live overview lifecycle
// --------------------------------------------------------------------------- //
type LiveRunRow = LiveRunOverview & {
  experiment: LiveExperimentOverview;
};
export default function WorkspaceLiveOps(
  props: {
    panelId: string;
    expanded?: boolean;
    activeCount?: number;
    holding?: boolean;
  } & {
    onExpandedChange?: (
      value: NonNullable<
        {
          panelId: string;
          expanded?: boolean;
          activeCount?: number;
          holding?: boolean;
        }['expanded']
      >,
    ) => void;
    onActiveCountChange?: (
      value: NonNullable<
        {
          panelId: string;
          expanded?: boolean;
          activeCount?: number;
          holding?: boolean;
        }['activeCount']
      >,
    ) => void;
    onHoldingChange?: (
      value: NonNullable<
        {
          panelId: string;
          expanded?: boolean;
          activeCount?: number;
          holding?: boolean;
        }['holding']
      >,
    ) => void;
  },
) {
  // --------------------------------------------------------------------------- //
  // Display helpers
  // --------------------------------------------------------------------------- //
  function liveRunKey(run: LiveRunRow): string {
    const src = normalizedSource(run.source_kind ? run : run.experiment);
    return [
      src.source_kind,
      src.source_id,
      run.experiment.experiment_id,
      run.job_id ?? 'job',
      run.run_id,
    ].join(':');
  }
  function runHref(run: LiveRunRow): string {
    if (run.detail_href) return run.detail_href;
    const experimentId = run.experiment.experiment_id;
    if (!experimentId || experimentId === '_standalone') return '/live';
    const src = normalizedSource(run.source_kind ? run : run.experiment);
    return withSourceHref(`/experiments/${encodeURIComponent(experimentId)}?tab=runops`, src);
  }
  function progressValue(run: LiveRunOverview): number | null {
    if (
      run.progress_mode === 'indeterminate' ||
      run.progress_percent == null ||
      !Number.isFinite(run.progress_percent)
    ) {
      return null;
    }
    return Math.min(100, Math.max(0, run.progress_percent));
  }
  function statusLabel(run: LiveRunOverview): string {
    const status = (run.status ?? '').toLowerCase();
    if (
      run.current_stage === 'score_predictions_post_run' &&
      (status === 'starting' || status === 'running')
    ) {
      return 'scoring';
    }
    if (status === 'running' || status === 'starting' || status === 'canceling') return 'training';
    return status || 'unknown';
  }
  function stageLabel(run: LiveRunOverview): string {
    if (run.current_stage === 'score_predictions_post_run') return 'Scoring';
    return run.progress_label || run.current_stage?.replaceAll('_', ' ') || statusLabel(run);
  }
  function remoteBadge(run: LiveRunRow): string | null {
    const src = normalizedSource(run.source_kind ? run : run.experiment);
    if (src.source_kind === 'local') return null;
    return run.source_label || run.experiment.source_label || src.source_id;
  }
  let {
    panelId,
    expanded = false,
    activeCount = 0,
    holding = false,
    onExpandedChange,
    onActiveCountChange,
    onHoldingChange,
  } = props;
  const activeStatuses = new Set(['queued', 'starting', 'running', 'canceling']);
  let [rows, updateRows] = useState<LiveRunRow[]>(() => []);
  let [lastConfirmed, updateLastConfirmed] = useState<string | null>(() => null);
  const trainingRows = useMemo(
    () =>
      rows
        .filter((run) => (run.status ?? '').toLowerCase() !== 'queued')
        .toSorted((a, b) => String(b.updated_at ?? '').localeCompare(String(a.updated_at ?? ''))),
    [rows],
  );
  const queuedRows = useMemo(
    () => rows.filter((run) => (run.status ?? '').toLowerCase() === 'queued'),
    [rows],
  );
  const orderedRows = useMemo(() => [...trainingRows, ...queuedRows], [trainingRows, queuedRows]);
  useEffect(() => {
    activeCount = rows.length;
    onActiveCountChange?.(activeCount);
  }, [rows]);
  useEffect(
    () =>
      startVisiblePolling(async (signal) => {
        try {
          const overview = await createApi(globalThis.fetch, signal).getExperimentsOverview({
            include_remote: true,
          });
          if (signal.aborted) return;
          const sources = overview.sources ?? [];
          const liveSources = new Set(
            sources
              .filter((item) => item.state === 'live')
              .map((item) => `${item.kind}:${item.id}`),
          );
          const hasSourceInfo = sources.length > 0;
          const next = new Map<string, LiveRunRow>();
          for (const experiment of overview.live_experiments ?? []) {
            for (const run of experiment.runs ?? []) {
              const runSource = normalizedSource(run.source_kind ? run : experiment);
              if (
                hasSourceInfo &&
                !liveSources.has(`${runSource.source_kind}:${runSource.source_id}`)
              )
                continue;
              if (!activeStatuses.has((run.status ?? '').toLowerCase()) || !run.run_id) continue;
              const row: LiveRunRow = {
                ...run,
                experiment,
              };
              next.set(liveRunKey(row), row);
            }
          }
          rows = [...next.values()];
          updateRows(rows);
          holding = hasSourceInfo && liveSources.size === 0;
          onHoldingChange?.(holding);
          lastConfirmed = overview.generated_at ?? null;
          updateLastConfirmed(lastConfirmed);
        } catch {
          // Preserve the last confirmed snapshot while retrying automatically.
          if (!signal.aborted) {
            holding = true;
            onHoldingChange?.(holding);
          }
        }
      }, 10_000),
    [],
  );
  return (
    <aside
      id={panelId}
      hidden={!expanded}
      aria-label="Workspace live operations"
      className={['live-runs', 'nui-qc6vht'].filter(Boolean).join(' ')}
    >
      <div className={['live-heading', 'nui-qc6vht'].filter(Boolean).join(' ')}>
        <span
          aria-hidden="true"
          className={[
            'live-dot',
            holding ? 'paused' : '',
            rows.length === 0 ? 'idle' : '',
            'nui-qc6vht',
          ]
            .filter(Boolean)
            .join(' ')}
        ></span>
        <h2 className={['font-medium text-foreground', 'nui-qc6vht'].filter(Boolean).join(' ')}>
          {'Live ops'}
        </h2>
        {lastConfirmed ? (
          <span className={['text-muted-foreground', 'nui-qc6vht'].filter(Boolean).join(' ')}>
            {trainingRows.length}
            {' training · '}
            {queuedRows.length}
            {' queued'}
          </span>
        ) : null}
        <div className={['live-heading-meta', 'nui-qc6vht'].filter(Boolean).join(' ')}>
          {lastConfirmed ? (
            <span
              className={['last-pulse text-muted-foreground', 'nui-qc6vht']
                .filter(Boolean)
                .join(' ')}
            >
              {'Updated '}
              {new Date(lastConfirmed).toLocaleTimeString()}
            </span>
          ) : null}
          <AppLink
            href="/live"
            className={['live-ops-link', 'nui-qc6vht'].filter(Boolean).join(' ')}
          >
            {' Live Ops '}
            <span aria-hidden="true" className="nui-qc6vht">
              {'↗'}
            </span>
          </AppLink>
        </div>
      </div>
      <div className={['live-content', 'nui-qc6vht'].filter(Boolean).join(' ')}>
        {holding ? (
          <p
            role="status"
            className={[
              'border-b border-border/60 px-4 py-2.5 text-xs text-amber-200',
              'nui-qc6vht',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            {lastConfirmed
              ? 'Showing last known live ops; live status is unconfirmed.'
              : 'Live status could not be loaded. Retrying automatically.'}
            {lastConfirmed ? (
              <>
                {' Last confirmed '}
                {new Date(lastConfirmed).toLocaleTimeString()}
                {'. '}
              </>
            ) : null}
          </p>
        ) : null}
        {orderedRows.length === 0 ? (
          <p
            role="status"
            className={['px-4 pb-4 text-sm text-muted-foreground', 'nui-qc6vht']
              .filter(Boolean)
              .join(' ')}
          >
            {holding
              ? 'Waiting for a live update.'
              : lastConfirmed
                ? 'Nothing is training or queued right now.'
                : 'Loading live ops…'}
          </p>
        ) : (
          <ul className={['live-run-list', 'nui-qc6vht'].filter(Boolean).join(' ')}>
            {orderedRows.length
              ? Array.from(orderedRows).map((run, __index) => (
                  <Fragment key={liveRunKey(run)}>
                    {(() => {
                      const percent = progressValue(run);
                      const isQueued = (run.status ?? '').toLowerCase() === 'queued';
                      const badge = remoteBadge(run);
                      return (
                        <li className={['px-4 py-3', 'nui-qc6vht'].filter(Boolean).join(' ')}>
                          <div
                            className={['flex items-center justify-between gap-3', 'nui-qc6vht']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <AppLink
                              href={runHref(run)}
                              title={run.config_label}
                              className={[
                                'run-link min-w-0 truncate text-xs font-medium text-foreground',
                                'nui-qc6vht',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <span
                                className={['truncate', 'nui-qc6vht'].filter(Boolean).join(' ')}
                              >
                                {run.config_label}
                              </span>
                              <span
                                aria-hidden="true"
                                className={['shrink-0 text-muted-foreground', 'nui-qc6vht']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {'↗'}
                              </span>
                            </AppLink>
                            <div
                              className={['flex shrink-0 items-center gap-1.5', 'nui-qc6vht']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {badge ? (
                                <span
                                  className={[
                                    'rounded border border-border/70 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-muted-foreground',
                                    'nui-qc6vht',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {badge}
                                </span>
                              ) : null}
                              <span
                                className={[
                                  `text-[10px] uppercase tracking-wide ${holding ? 'text-amber-200' : isQueued ? 'text-slate-300' : 'text-sky-200'}`,
                                  'nui-qc6vht',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {holding ? 'Last: ' : ''}
                                {statusLabel(run)}
                              </span>
                            </div>
                          </div>
                          <p
                            title={`${run.experiment.name} · ${run.run_id}`}
                            className={[
                              'mt-0.5 truncate font-mono text-[11px] text-muted-foreground',
                              'nui-qc6vht',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {run.experiment.name}
                            {run.backend ? (
                              <>
                                {' · '}
                                {run.backend}
                              </>
                            ) : null}
                          </p>
                          <div
                            className={[
                              'mt-2.5 flex items-start justify-between gap-3 text-xs',
                              'nui-qc6vht',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <span
                              title={stageLabel(run)}
                              className={['min-w-0 truncate text-slate-300', 'nui-qc6vht']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {stageLabel(run)}
                            </span>
                            {!isQueued && percent !== null ? (
                              <span
                                className={['shrink-0 text-muted-foreground', 'nui-qc6vht']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {run.progress_mode === 'estimated' ? '~' : ''}
                                {percent.toFixed(0)}
                                {'%'}
                              </span>
                            ) : null}
                          </div>
                          {!isQueued ? (
                            percent !== null ? (
                              <progress
                                value={percent}
                                max="100"
                                aria-label={`${run.config_label} progress`}
                                className={['mt-2 block h-1.5 w-full', 'nui-qc6vht']
                                  .filter(Boolean)
                                  .join(' ')}
                              ></progress>
                            ) : (
                              <div
                                role="progressbar"
                                aria-label={`${run.config_label} progress`}
                                aria-valuetext={`${stageLabel(run)}; percentage unavailable`}
                                className={[
                                  'indeterminate-progress mt-2 h-1.5 w-full',
                                  holding ? 'paused' : '',
                                  'nui-qc6vht',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              ></div>
                            )
                          ) : null}
                        </li>
                      );
                    })()}
                  </Fragment>
                ))
              : null}
          </ul>
        )}
      </div>
    </aside>
  );
}
