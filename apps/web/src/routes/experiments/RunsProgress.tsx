import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useMemo, useState } from 'react';
import type { WorkspaceRun } from '$lib/api/client';
import { metricNumber } from '$lib/metrics/canonical';
import { AppLink } from '$lib/react/navigation';
import { useResizeRef } from '$lib/react/view';

// --------------------------------------------------------------------------- //
// Scored points, running best and records
// --------------------------------------------------------------------------- //
type Point = {
  run: WorkspaceRun;
  time: number;
  value: number;
};
type Record = Point & {
  previous: number | null;
};
export default function RunsProgress(props: {
  runs: WorkspaceRun[];
  metric: string;
  metricLabel: string;
}) {
  function sx(time: number): number {
    return domain ? PAD.left + ((time - domain.t0) / (domain.t1 - domain.t0)) * plotWidth : 0;
  }
  function sy(value: number): number {
    if (!domain) return 0;
    const clamped = Math.max(domain.y0, Math.min(domain.y1, value));
    return PAD.top + (1 - (clamped - domain.y0) / (domain.y1 - domain.y0)) * plotHeight;
  }
  function label(run: WorkspaceRun): string {
    return run.run_name ?? run.config_label?.replace(/\.json$/, '') ?? run.run_id;
  }
  function formatDate(time: number): string {
    return new Date(time).toISOString().slice(0, 10);
  }
  function digits(value: number): string {
    return value.toFixed(Math.abs(value) < 0.1 ? 5 : 4);
  }
  function daysSince(time: number): number {
    return Math.max(0, Math.floor((Date.now() - time) / 86_400_000));
  }
  const { runs, metric, metricLabel } = props;

  // --------------------------------------------------------------------------- //
  // Scored points, running best and records
  // --------------------------------------------------------------------------- //
  const HEIGHT = 360;
  const PAD = {
    top: 16,
    right: 20,
    bottom: 34,
    left: 76,
  };
  let [width, updateWidth] = useState(() => 800);
  const points = useMemo(
    () =>
      runs
        .flatMap((run): Point[] => {
          const value = metricNumber(run.metrics, metric);
          const time = Date.parse(run.created_at);
          return value != null && Number.isFinite(value) && Number.isFinite(time)
            ? [
                {
                  run,
                  time,
                  value,
                },
              ]
            : [];
        })
        .toSorted((a, b) => a.time - b.time),
    [runs, metric],
  );
  const records = useMemo(() => {
    const result: Record[] = [];
    for (const point of points) {
      const best = result.at(-1)?.value ?? null;
      if (best == null || point.value > best)
        result.push({
          ...point,
          previous: best,
        });
    }
    return result;
  }, [points]);
  const best = useMemo(() => records.at(-1) ?? null, [records]);
  const domain = useMemo(() => {
    if (!points.length) return null;
    const values = points.map((point) => point.value).toSorted((a, b) => a - b);
    const low = values[Math.floor(values.length * 0.02)];
    const high = values[values.length - 1];
    const pad = (high - low || Math.abs(high) || 1) * 0.06;
    const t0 = points[0].time;
    const t1 = Math.max(points[points.length - 1].time, t0 + 86_400_000);
    return {
      y0: low - pad,
      y1: high + pad,
      t0,
      t1,
    };
  }, [points]);
  const plotWidth = useMemo(() => Math.max(100, width - PAD.left - PAD.right), [width]);
  const plotHeight = HEIGHT - PAD.top - PAD.bottom;
  const frontierPath = useMemo(() => {
    if (!records.length || !domain) return '';
    let path = `M ${sx(records[0].time)} ${sy(records[0].value)}`;
    for (const record of records.slice(1)) path += ` H ${sx(record.time)} V ${sy(record.value)}`;
    return `${path} H ${sx(domain.t1)}`;
  }, [records, domain, plotWidth]);
  const yTicks = useMemo(
    () =>
      domain
        ? Array.from(
            {
              length: 5,
            },
            (_, i) => domain.y0 + ((domain.y1 - domain.y0) * i) / 4,
          )
        : [],
    [domain],
  );
  const xTicks = useMemo(
    () =>
      domain
        ? Array.from(
            {
              length: 6,
            },
            (_, i) => domain.t0 + ((domain.t1 - domain.t0) * i) / 5,
          )
        : [],
    [domain],
  );
  const tickFormatter = useMemo(
    () =>
      new Intl.DateTimeFormat(
        undefined,
        domain && domain.t1 - domain.t0 > 300 * 86_400_000
          ? {
              month: 'short',
              year: '2-digit',
              timeZone: 'UTC',
            }
          : {
              month: 'short',
              day: 'numeric',
              timeZone: 'UTC',
            },
      ),
    [domain],
  );
  const _elementRef = useResizeRef((next) => {
    width = next;
    updateWidth(width);
  });
  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-5">
      <div className="mx-auto flex max-w-6xl flex-col gap-5">
        <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-lg border border-border bg-card px-4 py-3">
            <dt className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              {'Best '}
              {metricLabel}
            </dt>
            <dd className="mt-1 text-lg font-semibold tabular-nums">
              {best ? digits(best.value) : '—'}
            </dd>
          </div>
          <div className="rounded-lg border border-border bg-card px-4 py-3">
            <dt className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              {'Held by'}
            </dt>
            <dd
              title={best ? `${label(best.run)} · ${best.run.experiment_name}` : undefined}
              className="mt-1 truncate text-sm font-medium"
            >
              {best ? label(best.run) : '—'}
            </dd>
          </div>
          <div className="rounded-lg border border-border bg-card px-4 py-3">
            <dt className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              {'Records set'}
            </dt>
            <dd className="mt-1 text-lg font-semibold tabular-nums">{records.length}</dd>
          </div>
          <div className="rounded-lg border border-border bg-card px-4 py-3">
            <dt className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              {'Since last record'}
            </dt>
            <dd className="mt-1 text-lg font-semibold tabular-nums">
              {best ? `${daysSince(best.time)}d` : '—'}
            </dd>
          </div>
        </dl>
        <section
          aria-label={`${metricLabel} frontier over time`}
          className="rounded-lg border border-border bg-card p-4"
        >
          <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-sm font-semibold">
              {metricLabel}
              {' frontier'}
            </h2>
            <p className="text-xs text-muted-foreground">
              {points.length}
              {
                ' scored runs · each dot is a run at its creation date · the line is the best so far'
              }
            </p>
          </div>
          <div ref={_elementRef} className="w-full">
            {domain ? (
              <svg
                width={width}
                height={HEIGHT}
                role="img"
                aria-label={`${metricLabel} by run date with running best`}
              >
                {yTicks.length
                  ? Array.from(yTicks).map((nextFrame, __index) => (
                      <Fragment key={__index}>
                        <line
                          x1={PAD.left}
                          x2={PAD.left + plotWidth}
                          y1={sy(nextFrame)}
                          y2={sy(nextFrame)}
                          stroke="currentColor"
                          strokeDasharray="4 3"
                          className="text-border"
                        ></line>
                        <text
                          x={PAD.left - 8}
                          y={sy(nextFrame)}
                          dy="0.32em"
                          textAnchor="end"
                          className="fill-muted-foreground text-[11px] tabular-nums"
                        >
                          {digits(nextFrame)}
                        </text>
                      </Fragment>
                    ))
                  : null}
                {xTicks.length
                  ? Array.from(xTicks).map((nextFrame, __index) => (
                      <Fragment key={__index}>
                        <text
                          x={sx(nextFrame)}
                          y={HEIGHT - 10}
                          textAnchor="middle"
                          className="fill-muted-foreground text-[11px]"
                        >
                          {tickFormatter.format(nextFrame)}
                        </text>
                      </Fragment>
                    ))
                  : null}
                {points.length
                  ? Array.from(points).map((point, __index) => (
                      <Fragment key={point.run.run_id}>
                        <circle
                          cx={sx(point.time)}
                          cy={sy(point.value)}
                          r="2.6"
                          className="fill-slate-400/35"
                        >
                          <title>
                            {label(point.run)}
                            {' · '}
                            {point.run.experiment_name}
                            {' · '}
                            {digits(point.value)}
                          </title>
                        </circle>
                      </Fragment>
                    ))
                  : null}
                <path d={frontierPath} fill="none" stroke="#34d399" strokeWidth="1.75"></path>
                {records.length
                  ? Array.from(records).map((record, __index) => (
                      <Fragment key={record.run.run_id}>
                        <circle
                          cx={sx(record.time)}
                          cy={sy(record.value)}
                          r="4.2"
                          fill="#34d399"
                          stroke="#0f0f11"
                          strokeWidth="1.5"
                        >
                          <title>
                            {'New record · '}
                            {label(record.run)}
                            {' · '}
                            {record.run.experiment_name}
                            {' · '}
                            {digits(record.value)}
                          </title>
                        </circle>
                      </Fragment>
                    ))
                  : null}
              </svg>
            ) : (
              <p className="py-16 text-center text-sm text-muted-foreground">
                {'No runs with '}
                {metricLabel}
                {' scores in this selection.'}
              </p>
            )}
          </div>
        </section>
        <section aria-label="Record log" className="rounded-lg border border-border bg-card">
          <h2 className="border-b border-border px-4 py-3 text-sm font-semibold">{'Record log'}</h2>
          <Table className="w-full text-left text-xs">
            <TableHeader className="text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
              <TableRow className="border-b border-border/60">
                <TableHead scope="col" className="px-4 py-2 font-normal">
                  {'Date'}
                </TableHead>
                <TableHead scope="col" className="px-2 py-2 font-normal">
                  {'Run'}
                </TableHead>
                <TableHead scope="col" className="px-2 py-2 font-normal">
                  {'Experiment'}
                </TableHead>
                <TableHead scope="col" className="px-2 py-2 text-right font-normal">
                  {metricLabel}
                </TableHead>
                <TableHead scope="col" className="px-4 py-2 text-right font-normal">
                  {'Gain'}
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody className="divide-y divide-border/40">
              {records.toReversed().length
                ? Array.from(records.toReversed()).map((record, __index) => (
                    <Fragment key={record.run.run_id}>
                      <TableRow className="hover:bg-white/[0.03]">
                        <TableCell className="px-4 py-2 font-mono tabular-nums text-muted-foreground">
                          {formatDate(record.time)}
                        </TableCell>
                        <TableCell className="max-w-[280px] truncate px-2 py-2 font-mono">
                          {label(record.run)}
                        </TableCell>
                        <TableCell className="max-w-[360px] truncate px-2 py-2">
                          <AppLink
                            href={`/experiments/${encodeURIComponent(record.run.experiment_id)}`}
                            className="hover:underline underline-offset-4"
                          >
                            {record.run.experiment_name ?? record.run.experiment_id}
                          </AppLink>
                        </TableCell>
                        <TableCell className="px-2 py-2 text-right font-mono tabular-nums">
                          {digits(record.value)}
                        </TableCell>
                        <TableCell className="px-4 py-2 text-right font-mono tabular-nums text-emerald-300">
                          {record.previous == null
                            ? 'first'
                            : `+${digits(record.value - record.previous)}`}
                        </TableCell>
                      </TableRow>
                    </Fragment>
                  ))
                : null}
            </TableBody>
          </Table>
        </section>
      </div>
    </div>
  );
}
