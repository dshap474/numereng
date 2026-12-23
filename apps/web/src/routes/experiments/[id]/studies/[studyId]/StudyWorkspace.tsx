import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useMemo } from 'react';
import type { HpoStudy, HpoTrial } from '$lib/api/client';
import TrialConvergenceChart from '$lib/components/charts/TrialConvergenceChart';
import { AppLink } from '$lib/react/navigation';
import { type SourceContext, withSourceHref } from '$lib/source';
import { fmt } from '$lib/utils';
export default function StudyWorkspace(props: {
  data: {
    experimentId: string;
    study: HpoStudy;
    trials: HpoTrial[];
    source: SourceContext;
  };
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
  const { data } = props;
  const bestTrial = useMemo(() => {
    if (data.study.best_trial_number == null) return null;
    return (
      data.trials.find((t) => (t.number ?? t.trial_number) === data.study.best_trial_number) ?? null
    );
  }, [data]);
  const bestParams = useMemo(() => {
    if (!bestTrial) return null;
    const params = (bestTrial.params ?? bestTrial.user_attrs ?? {}) as Record<string, unknown>;
    if (Object.keys(params).length === 0) return null;
    return params;
  }, [bestTrial]);
  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <AppLink
          href={withSourceHref(`/experiments/${data.experimentId}`, data.source)}
          className="text-sm text-muted-foreground hover:text-foreground transition-colors"
        >
          {'← Experiment'}
        </AppLink>
        <h1 className="text-xl font-semibold">
          {data.study.name || data.study.study_name || data.study.study_id}
        </h1>
        <span
          className={[
            `inline-block rounded px-2 py-0.5 text-xs uppercase ${statusClass(data.study.status)}`,
          ]
            .filter(Boolean)
            .join(' ')}
        >
          {data.study.status ?? 'unknown'}
        </span>
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="rounded-lg border border-border bg-card px-4 py-3">
          <div className="text-xs text-muted-foreground uppercase">{'Mode'}</div>
          <div className="mt-1 font-medium">{data.study.mode ?? '-'}</div>
        </div>
        <div className="rounded-lg border border-border bg-card px-4 py-3">
          <div className="text-xs text-muted-foreground uppercase">{'Trials'}</div>
          <div className="mt-1 font-medium">
            {data.study.n_completed ?? data.study.completed_trials ?? 0}
            {' / '}
            {data.study.n_trials ?? '?'}
          </div>
        </div>
        <div className="rounded-lg border border-border bg-card px-4 py-3">
          <div className="text-xs text-muted-foreground uppercase">{'Best Value'}</div>
          <div className="mt-1 font-medium tabular-nums">{fmt(data.study.best_value)}</div>
        </div>
        <div className="rounded-lg border border-border bg-card px-4 py-3">
          <div className="text-xs text-muted-foreground uppercase">{'Best Run'}</div>
          <div className="mt-1 font-medium">
            {data.study.best_run_id ? (
              <AppLink
                href={withSourceHref(
                  `/experiments/${data.experimentId}/runs/${data.study.best_run_id}`,
                  data.source,
                )}
                className="text-primary underline underline-offset-2"
              >
                {data.study.best_run_id.slice(0, 12)}
              </AppLink>
            ) : (
              ' - '
            )}
          </div>
        </div>
      </div>
      {data.trials.length > 0 ? (
        <div className="rounded-lg border border-border bg-card p-4">
          <h2 className="text-sm font-medium mb-3">{'Trial Convergence'}</h2>
          <div className="h-64">
            <TrialConvergenceChart
              trials={data.trials}
              direction={data.study.direction}
              className="h-full"
            ></TrialConvergenceChart>
          </div>
        </div>
      ) : null}
      {bestParams ? (
        <div className="rounded-lg border border-border bg-card p-4">
          <h2 className="text-sm font-medium mb-3">
            {'Best Trial #'}
            {data.study.best_trial_number}
            {' Parameters'}
          </h2>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
            {Object.entries(bestParams).length
              ? Array.from(Object.entries(bestParams)).map(([key, val], __index) => (
                  <Fragment key={__index}>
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
      {data.trials.length > 0 ? (
        <div className="rounded-lg border border-border bg-card overflow-hidden">
          <h2 className="text-sm font-medium px-4 py-3 border-b border-border">
            {'Trials ('}
            {data.trials.length}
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
                {data.trials.length
                  ? Array.from(data.trials).map((trial, i) => (
                      <Fragment key={i}>
                        {(() => {
                          const num = (trial.number ?? trial.trial_number ?? i) as number;
                          const state = (trial.state ?? 'COMPLETE') as string;
                          const value = trial.value as number | undefined;
                          const duration = trial.duration as number | undefined;
                          return (
                            <TableRow
                              className={[
                                `hover:bg-muted/20 ${num === data.study.best_trial_number ? 'bg-primary/5' : ''}`,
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
  );
}
