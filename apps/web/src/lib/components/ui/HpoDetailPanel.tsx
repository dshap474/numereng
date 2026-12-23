import { Button } from 'numereng-ui';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useEffect, useMemo, useState } from 'react';
import { createApi, type HpoStudy, type HpoTrial } from '$lib/api/client';
import TrialConvergenceChart from '$lib/components/charts/TrialConvergenceChart';
import LoadingState from '$lib/components/ui/LoadingState';
import { AppLink } from '$lib/react/navigation';
import { type SourceContext, withSourceHref } from '$lib/source';
import { fmt } from '$lib/utils';
export default function HpoDetailPanel(props: {
  studyId: string;
  experimentId: string;
  source?: SourceContext;
  onClose: () => void;
}) {
  function statusClass(status: string | null): string {
    switch (status) {
      case 'completed':
        return 'bg-positive/15 text-positive';
      case 'running':
        return 'bg-blue-500/15 text-blue-400';
      case 'failed':
        return 'bg-negative/15 text-negative';
      default:
        return 'bg-muted text-muted-foreground';
    }
  }
  function trialStateClass(state: string | undefined): string {
    switch (state) {
      case 'COMPLETE':
        return 'text-positive';
      case 'FAIL':
        return 'text-negative';
      case 'PRUNED':
        return 'text-amber-400';
      default:
        return 'text-muted-foreground';
    }
  }
  function fmtDuration(seconds: number | undefined | null): string {
    if (seconds == null) return '-';
    if (seconds < 60) return `${seconds.toFixed(0)}s`;
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return `${m}m ${s.toFixed(0)}s`;
  }
  const { studyId, experimentId, source, onClose } = props;
  let [loading, updateLoading] = useState(() => true);
  let [error, updateError] = useState<string | null>(() => null);
  let [study, updateStudy] = useState<HpoStudy | null>(() => null);
  let [trials, updateTrials] = useState<HpoTrial[]>(() => []);

  // --------------------------------------------------------------------------- //
  // Selection lifecycle
  // --------------------------------------------------------------------------- //

  const bestTrial = useMemo(() => {
    if (study?.best_trial_number == null) return null;
    return trials.find((t) => (t.number ?? t.trial_number) === study?.best_trial_number) ?? null;
  }, [study, trials]);
  const bestParams = useMemo(() => {
    if (!bestTrial) return null;
    const params = (bestTrial.params ?? bestTrial.user_attrs ?? {}) as Record<string, unknown>;
    if (Object.keys(params).length === 0) return null;
    return params;
  }, [bestTrial]);
  useEffect(() => {
    const controller = new AbortController();
    const api = createApi(globalThis.fetch, controller.signal);
    const id = studyId;
    loading = true;
    updateLoading(loading);
    error = null;
    updateError(error);
    study = null;
    updateStudy(study);
    trials = [];
    updateTrials(trials);
    Promise.all([api.getStudy(id, source), api.getStudyTrials(id, source)]).then(
      ([s, t]) => {
        if (controller.signal.aborted) return;
        study = s;
        updateStudy(study);
        trials = t;
        updateTrials(trials);
        loading = false;
        updateLoading(loading);
      },
      (err) => {
        if (controller.signal.aborted) return;
        error = err instanceof Error ? err.message : 'Failed to load study.';
        updateError(error);
        loading = false;
        updateLoading(loading);
      },
    );
    return () => controller.abort();
  }, [studyId, source]);
  return (
    <>
      {loading ? (
        <LoadingState variant="chart" label="Loading study details"></LoadingState>
      ) : error ? (
        <div className="flex flex-col items-center justify-center h-full gap-3">
          <p className="text-sm text-negative">{error}</p>
          <Button
            variant="control"
            type="button"
            onClick={onClose}
            className="text-sm text-muted-foreground hover:text-foreground underline underline-offset-2"
          >
            {'← Back'}
          </Button>
        </div>
      ) : study ? (
        <div className="space-y-6 min-w-0">
          <header className="sticky top-0 z-20 -mx-2 px-2 py-3 bg-background/90 backdrop-blur border-b border-border/60">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <span className="inline-block rounded px-1.5 py-0.5 text-[10px] uppercase bg-violet-500/20 text-violet-300">
                    {'HPO'}
                  </span>
                  <h1 className="text-xl font-semibold">
                    {study.name || study.study_name || study.study_id}
                  </h1>
                  <span
                    className={[
                      `inline-block rounded px-2 py-0.5 text-xs uppercase ${statusClass(study.status)}`,
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {study.status ?? 'unknown'}
                  </span>
                </div>
                <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
                  <span className="font-mono">{study.study_id}</span>
                </div>
              </div>
              <Button
                variant="control"
                type="button"
                onClick={onClose}
                className="rounded-md border border-border px-2.5 py-1.5 text-xs text-muted-foreground hover:text-foreground hover:bg-muted/30 whitespace-nowrap"
              >
                {'← Back'}
              </Button>
            </div>
          </header>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="rounded-lg border border-border bg-card px-4 py-3">
              <div className="text-xs text-muted-foreground uppercase">{'Mode'}</div>
              <div className="mt-1 font-medium">{study.mode ?? '-'}</div>
            </div>
            <div className="rounded-lg border border-border bg-card px-4 py-3">
              <div className="text-xs text-muted-foreground uppercase">{'Trials'}</div>
              <div className="mt-1 font-medium">
                {study.n_completed ?? study.completed_trials ?? 0}
                {' / '}
                {study.n_trials ?? '?'}
              </div>
            </div>
            <div className="rounded-lg border border-border bg-card px-4 py-3">
              <div className="text-xs text-muted-foreground uppercase">{'Best Value'}</div>
              <div className="mt-1 font-medium tabular-nums">{fmt(study.best_value)}</div>
            </div>
            <div className="rounded-lg border border-border bg-card px-4 py-3">
              <div className="text-xs text-muted-foreground uppercase">{'Best Run'}</div>
              <div className="mt-1 font-medium">
                {study.best_run_id ? (
                  <AppLink
                    href={withSourceHref(
                      `/experiments/${experimentId}/runs/${study.best_run_id}`,
                      source,
                    )}
                    className="text-primary underline underline-offset-2"
                  >
                    {study.best_run_id.slice(0, 12)}
                  </AppLink>
                ) : (
                  ' - '
                )}
              </div>
            </div>
          </div>
          {trials.length > 0 ? (
            <div className="rounded-lg border border-border bg-card p-4">
              <h2 className="text-sm font-medium mb-3">{'Trial Convergence'}</h2>
              <div className="h-64">
                <TrialConvergenceChart trials={trials} className="h-full"></TrialConvergenceChart>
              </div>
            </div>
          ) : null}
          {bestParams ? (
            <div className="rounded-lg border border-border bg-card p-4">
              <h2 className="text-sm font-medium mb-3">
                {'Best Trial #'}
                {study.best_trial_number}
                {' Parameters'}
              </h2>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
                {Object.entries(bestParams).length
                  ? Array.from(Object.entries(bestParams)).map(([key, val], __index) => (
                      <Fragment key={key}>
                        <div className="rounded-md border border-border/50 bg-background/50 px-3 py-2">
                          <div className="text-[10px] text-muted-foreground">{key}</div>
                          <div className="text-xs font-mono tabular-nums mt-0.5">
                            {typeof val === 'number' ? val.toPrecision(5) : String(val)}
                          </div>
                        </div>
                      </Fragment>
                    ))
                  : null}
              </div>
            </div>
          ) : null}
          {trials.length > 0 ? (
            <div className="rounded-lg border border-border bg-card overflow-hidden">
              <h2 className="text-sm font-medium px-4 py-3 border-b border-border">
                {'Trials ('}
                {trials.length}
                {')'}
              </h2>
              <div className="overflow-auto max-h-96">
                <Table className="w-full text-xs">
                  <TableHeader className="sticky top-0 bg-card">
                    <TableRow className="border-b border-border text-left">
                      <TableHead className="px-3 py-2 text-muted-foreground font-medium">
                        {'#'}
                      </TableHead>
                      <TableHead className="px-3 py-2 text-muted-foreground font-medium">
                        {'State'}
                      </TableHead>
                      <TableHead className="px-3 py-2 text-muted-foreground font-medium text-right">
                        {'Value'}
                      </TableHead>
                      <TableHead className="px-3 py-2 text-muted-foreground font-medium text-right">
                        {'Duration'}
                      </TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody className="divide-y divide-border/50">
                    {trials.length
                      ? Array.from(trials).map((trial, i) => (
                          <Fragment key={i}>
                            {(() => {
                              const num = (trial.number ?? trial.trial_number ?? i) as number;
                              const state = (trial.state ?? 'COMPLETE') as string;
                              const value = trial.value as number | undefined;
                              const duration = trial.duration as number | undefined;
                              return (
                                <TableRow
                                  className={[
                                    `hover:bg-muted/20 ${num === study?.best_trial_number ? 'bg-primary/5' : ''}`,
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <TableCell className="px-3 py-1.5 tabular-nums">{num}</TableCell>
                                  <TableCell
                                    className={[`px-3 py-1.5 ${trialStateClass(state)}`]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {state}
                                  </TableCell>
                                  <TableCell className="px-3 py-1.5 text-right tabular-nums">
                                    {value != null ? value.toFixed(5) : '-'}
                                  </TableCell>
                                  <TableCell className="px-3 py-1.5 text-right tabular-nums">
                                    {fmtDuration(duration)}
                                  </TableCell>
                                </TableRow>
                              );
                            })()}
                          </Fragment>
                        ))
                      : null}
                  </TableBody>
                </Table>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}
    </>
  );
}
