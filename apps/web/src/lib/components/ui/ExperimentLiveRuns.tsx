import './ExperimentLiveRuns.css';
import { Fragment, useEffect, useMemo, useState } from 'react';
import { createApi, type LiveRunOverview } from '$lib/api/client';
import { startVisiblePolling } from '$lib/polling';
import { AppLink } from '$lib/react/navigation';
import { normalizedSource, type SourceContext, withSourceHref } from '$lib/source';

// --------------------------------------------------------------------------- //
// Live snapshot lifecycle
// --------------------------------------------------------------------------- //

export default function ExperimentLiveRuns(
  props: {
    experimentId: string;
    source: SourceContext;
    panelId: string;
    expanded?: boolean;
  } & {
    onExpandedChange?: (
      value: NonNullable<
        {
          experimentId: string;
          source: SourceContext;
          panelId: string;
          expanded?: boolean;
        }['expanded']
      >,
    ) => void;
  },
) {
  // --------------------------------------------------------------------------- //
  // Display helpers
  // --------------------------------------------------------------------------- //
  function progressValue(run: LiveRunOverview): number | null {
    if (
      run.progress_mode === 'indeterminate' ||
      run.progress_percent == null ||
      !Number.isFinite(run.progress_percent)
    )
      return null;
    return Math.min(100, Math.max(0, run.progress_percent));
  }
  function stageLabel(run: LiveRunOverview): string {
    return run.progress_label || run.current_stage?.replaceAll('_', ' ') || run.status;
  }
  // --------------------------------------------------------------------------- //
  // Live snapshot lifecycle
  // --------------------------------------------------------------------------- //
  let { experimentId, source, panelId, expanded = false, onExpandedChange } = props;
  let [runs, updateRuns] = useState<LiveRunOverview[]>(() => []);
  let [holding, updateHolding] = useState(() => false);
  let [lastConfirmed, updateLastConfirmed] = useState<string | null>(() => null);
  const activeStatuses = new Set(['queued', 'starting', 'running', 'canceling']);
  const selectedExperimentId = useMemo(() => experimentId, [experimentId]);
  const selectedSourceKind = useMemo(() => normalizedSource(source).source_kind, [source]);
  const selectedSourceId = useMemo(() => normalizedSource(source).source_id, [source]);
  const sourceLabel = useMemo(
    () => runs[0]?.source_label ?? source.source_label ?? normalizedSource(source).source_id,
    [runs, source],
  );
  useEffect(() => {
    const id = selectedExperimentId;
    const selectedSource = {
      source_kind: selectedSourceKind,
      source_id: selectedSourceId,
    };
    runs = [];
    updateRuns(runs);
    expanded = false;
    onExpandedChange?.(expanded);
    holding = false;
    updateHolding(holding);
    lastConfirmed = null;
    updateLastConfirmed(lastConfirmed);
    return startVisiblePolling(async (signal) => {
      try {
        const overview = await createApi(globalThis.fetch, signal).getExperimentsOverview({
          include_remote: true,
        });
        if (signal.aborted) return;
        const liveSources = new Set(
          (overview.sources ?? [])
            .filter((item) => item.state === 'live')
            .map((item) => `${item.kind}:${item.id}`),
        );
        if (!liveSources.has(`${selectedSource.source_kind}:${selectedSource.source_id}`)) {
          holding = true;
          updateHolding(holding);
          return;
        }
        const next = new Map<string, LiveRunOverview>();
        for (const experiment of overview.live_experiments) {
          if (experiment.experiment_id !== id) continue;
          for (const run of experiment.runs) {
            const runSource = normalizedSource(run);
            if (
              runSource.source_kind !== selectedSource.source_kind ||
              runSource.source_id !== selectedSource.source_id
            )
              continue;
            if (!liveSources.has(`${runSource.source_kind}:${runSource.source_id}`)) continue;
            if (!activeStatuses.has(run.status) || !run.run_id) continue;
            next.set(run.run_id, run);
          }
        }
        runs = [...next.values()];
        updateRuns(runs);
        holding = false;
        updateHolding(holding);
        lastConfirmed = overview.generated_at ?? null;
        updateLastConfirmed(lastConfirmed);
      } catch {
        // Preserve the last good snapshot, clearly labeled as unconfirmed.
        if (!signal.aborted) {
          holding = true;
          updateHolding(holding);
        }
      }
    }, 10_000);
  }, [selectedExperimentId, selectedSourceKind, selectedSourceId]);
  return (
    <aside
      id={panelId}
      hidden={!expanded}
      aria-label="Current experiment live runs"
      className={['live-runs', 'nui-fl8jx3'].filter(Boolean).join(' ')}
    >
      <div className={['live-heading', 'nui-fl8jx3'].filter(Boolean).join(' ')}>
        <span
          aria-hidden="true"
          className={['live-dot', holding ? 'paused' : '', !runs.length ? 'idle' : '', 'nui-fl8jx3']
            .filter(Boolean)
            .join(' ')}
        ></span>
        <h2 className={['font-medium', 'nui-fl8jx3'].filter(Boolean).join(' ')}>
          {'Live run status'}
        </h2>
        <span className={['text-muted-foreground', 'nui-fl8jx3'].filter(Boolean).join(' ')}>
          {sourceLabel}
        </span>
        {lastConfirmed ? (
          <span
            className={['last-pulse text-muted-foreground', 'nui-fl8jx3'].filter(Boolean).join(' ')}
          >
            {'Updated '}
            {new Date(lastConfirmed).toLocaleTimeString()}
          </span>
        ) : null}
      </div>
      <div className={['live-content', 'nui-fl8jx3'].filter(Boolean).join(' ')}>
        {holding ? (
          <p
            role="status"
            className={['border-b border-border/60 px-4 py-3 text-xs text-amber-200', 'nui-fl8jx3']
              .filter(Boolean)
              .join(' ')}
          >
            {lastConfirmed
              ? 'Showing last known runs; live status is unconfirmed.'
              : 'Live status could not be loaded. Retrying automatically.'}
            {lastConfirmed ? (
              <>
                {'Last confirmed '}
                {new Date(lastConfirmed).toLocaleTimeString()}
                {'.'}
              </>
            ) : null}
          </p>
        ) : null}
        {runs.length === 0 ? (
          <p
            role="status"
            className={['px-4 pb-4 text-sm text-muted-foreground', 'nui-fl8jx3']
              .filter(Boolean)
              .join(' ')}
          >
            {holding
              ? 'Waiting for a live update.'
              : lastConfirmed
                ? 'No active runs for this experiment.'
                : 'Loading live run status…'}
          </p>
        ) : (
          <ul className={['live-run-list', 'nui-fl8jx3'].filter(Boolean).join(' ')}>
            {runs.length
              ? Array.from(runs).map((run, __index) => (
                  <Fragment key={`${run.source_kind}:${run.source_id}:${run.run_id}`}>
                    {(() => {
                      const percent = progressValue(run);
                      return (
                        <li className={['px-4 py-3', 'nui-fl8jx3'].filter(Boolean).join(' ')}>
                          <div
                            className={['flex items-center justify-between gap-3', 'nui-fl8jx3']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <AppLink
                              href={withSourceHref(
                                `/experiments/${encodeURIComponent(experimentId)}/runs/${encodeURIComponent(run.run_id)}`,
                                source,
                              )}
                              title={run.run_id}
                              className={[
                                'run-link min-w-0 truncate font-mono text-xs text-foreground',
                                'nui-fl8jx3',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {run.run_id}
                              <span aria-hidden="true" className="nui-fl8jx3">
                                {'↗'}
                              </span>
                            </AppLink>
                            <span
                              className={[
                                `shrink-0 text-[10px] uppercase tracking-wide ${holding ? 'text-amber-200' : 'text-sky-200'}`,
                                'nui-fl8jx3',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {holding ? 'Last: ' : ''}
                              {run.status}
                            </span>
                          </div>
                          <p
                            title={run.config_label}
                            className={['mt-1 truncate text-xs text-muted-foreground', 'nui-fl8jx3']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {run.config_label}
                          </p>
                          <div
                            className={[
                              'mt-3 flex items-start justify-between gap-3 text-xs',
                              'nui-fl8jx3',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <span
                              className={['min-w-0 text-slate-300', 'nui-fl8jx3']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {stageLabel(run)}
                            </span>
                            {percent !== null ? (
                              <span
                                className={['shrink-0 text-muted-foreground', 'nui-fl8jx3']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {run.progress_mode === 'estimated' ? '~' : ''}
                                {percent.toFixed(0)}
                                {'%'}
                              </span>
                            ) : null}
                          </div>
                          {percent !== null ? (
                            <progress
                              value={percent}
                              max="100"
                              aria-label={`${run.run_id} progress`}
                              className={['mt-2 block h-1.5 w-full', 'nui-fl8jx3']
                                .filter(Boolean)
                                .join(' ')}
                            ></progress>
                          ) : (
                            <div
                              role="progressbar"
                              aria-label={`${run.run_id} progress`}
                              aria-valuetext={`${stageLabel(run)}; percentage unavailable`}
                              className={[
                                'indeterminate-progress mt-2 h-1.5 w-full',
                                holding ? 'paused' : '',
                                'nui-fl8jx3',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            ></div>
                          )}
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
