import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import type * as React from 'react';
import './SubmissionScoreHistory.css';
import { Button, Input, NativeSelect } from 'numereng-ui';
import { Fragment, memo, useEffect, useMemo, useState } from 'react';
import type { SubmissionDetail, SubmissionItem } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import { untrack } from '$lib/react/view';
import { loadDetails, peekDetails, restoreDetails } from './data';
import {
  dateTime,
  formatDate,
  formatNumber,
  formatShortDate,
  isScoredRound,
  neutralMetrics,
  roundSortValue,
  signToneClass,
} from './format';
import {
  finite,
  type HistoryMetric,
  type HistoryMode,
  type HistoryPoint,
  type HistorySeries,
  historySeries,
  historyStats,
  selectHistory,
  transformHistory,
} from './history';

// ----------------------------------------------------------------------- //
// Plot geometry and per-model layer
// ----------------------------------------------------------------------- //

const W = 1100,
  H = 420,
  LEFT = 62,
  RIGHT = 20,
  TOP = 20,
  BOTTOM = 45;
const preferenceKey = 'numereng:submission-history:models';

type PlotScale = {
  axis: string;
  minAxis: number;
  maxAxis: number;
  minimum: number;
  maximum: number;
};

function pointCoordinate(axis: string, point: HistoryPoint): number | null {
  if (axis === 'round') return point.round;
  const value = dateTime(axis === 'close' ? point.closeDate : point.resolveDate);
  return value > 0 ? value : null;
}

function plotX(scale: PlotScale, point: HistoryPoint): number {
  const value = pointCoordinate(scale.axis, point) ?? scale.minAxis;
  const span = scale.maxAxis - scale.minAxis;
  return LEFT + (span === 0 ? 0.5 : (value - scale.minAxis) / span) * (W - LEFT - RIGHT);
}

function plotY(scale: PlotScale, value: number): number {
  return (
    H - BOTTOM - ((value - scale.minimum) / (scale.maximum - scale.minimum)) * (H - TOP - BOTTOM)
  );
}

function savedPreferences(): { hidden: string[]; sidebarOpen: boolean } {
  try {
    const saved = JSON.parse(localStorage.getItem(preferenceKey) ?? 'null');
    return {
      hidden:
        saved && Array.isArray(saved.hidden)
          ? saved.hidden.filter((name: unknown) => typeof name === 'string')
          : [],
      sidebarOpen: saved && typeof saved.sidebarOpen === 'boolean' ? saved.sidebarOpen : true,
    };
  } catch {
    /* Storage may be unavailable; selection still works in this view. */
    return { hidden: [], sidebarOpen: true };
  }
}

/**
 * One model's lines, bars and points. Memoized so hovering a round or focusing another model
 * does not rebuild thousands of SVG nodes; consecutive segments share one path per line style.
 */
const HistoryModelPlot = memo(function HistoryModelPlot({
  model,
  modelIndex,
  chart,
  emphasized,
  crowded,
  scale,
  barSpan,
  barWidth,
  metric,
  percentile,
}: {
  model: HistorySeries;
  modelIndex: number;
  chart: string;
  emphasized: boolean;
  crowded: boolean;
  scale: PlotScale;
  barSpan: number;
  barWidth: number;
  metric: HistoryMetric;
  percentile: boolean;
}) {
  let solid = '';
  let dashed = '';
  if (chart === 'line')
    for (let index = 1; index < model.points.length; index++) {
      const previous = model.points[index - 1];
      const point = model.points[index];
      if (point.round !== previous.round + 1) continue;
      const segment = `M${plotX(scale, previous)} ${plotY(scale, previous.value)}L${plotX(scale, point)} ${plotY(scale, point.value)}`;
      if (point.resolved && previous.resolved) solid += segment;
      else dashed += segment;
    }
  const strokeWidth = emphasized ? 2.5 : 1.5;
  const strokeOpacity = crowded && !emphasized ? 0.8 : 1;
  const radius = emphasized ? 3 : crowded ? 1.75 : 2.5;
  const zero = plotY(scale, 0);
  return (
    <>
      {solid ? (
        <path
          d={solid}
          fill="none"
          stroke={model.color}
          strokeWidth={strokeWidth}
          strokeOpacity={strokeOpacity}
        ></path>
      ) : null}
      {dashed ? (
        <path
          d={dashed}
          fill="none"
          stroke={model.color}
          strokeWidth={strokeWidth}
          strokeOpacity={strokeOpacity}
          strokeDasharray="5 4"
        ></path>
      ) : null}
      {model.points.map((point, index) => {
        const x = plotX(scale, point);
        const y = plotY(scale, point.value);
        const value = percentile ? `${formatNumber(point.value, 1)}%` : formatNumber(point.value);
        const tooltip = `${model.name} · round ${point.round} · close ${formatDate(point.closeDate)} · resolve ${formatDate(point.resolveDate)}: ${value} · raw ${formatNumber(finite(point.row[metric]))} · percentile ${point.percentile === null ? '—' : `${formatNumber(point.percentile * 100, 1)}%`} (${point.resolved ? 'resolved' : 'provisional'})`;
        return (
          <Fragment key={index}>
            {chart === 'bar' ? (
              <rect
                x={x - barSpan / 2 + modelIndex * barWidth}
                y={Math.min(zero, y)}
                width={Math.max(0.4, barWidth * 0.85)}
                height={Math.max(1, Math.abs(y - zero))}
                fill={model.color}
                fillOpacity={point.resolved ? 0.8 : 0.3}
              >
                <title>{tooltip}</title>
              </rect>
            ) : null}
            <circle
              cx={x}
              cy={y}
              r={radius}
              fill={point.resolved ? model.color : 'var(--color-background)'}
              stroke={model.color}
              pointerEvents={chart === 'bar' ? 'none' : undefined}
            >
              {chart === 'bar' ? null : <title>{tooltip}</title>}
            </circle>
          </Fragment>
        );
      })}
    </>
  );
});

// ----------------------------------------------------------------------- //
// Saved snapshots and persistent model selection
// ----------------------------------------------------------------------- //

export default function SubmissionScoreHistory(props: {
  items: SubmissionItem[];
  view?: 'scores' | 'payouts';
}) {
  function numberTone(value: number | null | undefined): string {
    return percentile ? 'text-foreground' : signToneClass(value);
  }
  function metricLabel(key: HistoryMetric): string {
    if (key in neutralMetrics) return neutralMetrics[key as keyof typeof neutralMetrics];
    return key === 'payout_nmr'
      ? 'Payout (NMR)'
      : key === 'at_risk_nmr'
        ? 'At risk (NMR)'
        : key === 'season_score'
          ? 'Season score'
          : key.toUpperCase();
  }
  function formatValue(value: number | null | undefined): string {
    return percentile && value !== null && value !== undefined
      ? `${formatNumber(value, 1)}%`
      : formatNumber(value);
  }
  function coordinate(point: HistoryPoint): number | null {
    if (axis === 'round') return point.round;
    const value = dateTime(axis === 'close' ? point.closeDate : point.resolveDate);
    return value > 0 ? value : null;
  }
  function axisX(value: number): number {
    return (
      LEFT +
      (maxAxis === minAxis ? 0.5 : (value - minAxis) / (maxAxis - minAxis)) * (W - LEFT - RIGHT)
    );
  }
  function x(point: HistoryPoint): number {
    return axisX(coordinate(point) ?? minAxis);
  }
  function y(value: number): number {
    return H - BOTTOM - ((value - minimum) / (maximum - minimum)) * (H - TOP - BOTTOM);
  }
  function toggle(name: string): void {
    hidden = hidden.includes(name) ? hidden.filter((item) => item !== name) : [...hidden, name];
    updateHidden(hidden);
  }
  function inspect(event: PointerEvent | React.PointerEvent): void {
    const bounds = (event.currentTarget as SVGSVGElement).getBoundingClientRect();
    const position = ((event.clientX - bounds.left) / bounds.width) * W;
    hoveredRound =
      points.reduce<HistoryPoint | null>(
        (best, point) =>
          best === null || Math.abs(x(point) - position) < Math.abs(x(best) - position)
            ? point
            : best,
        null,
      )?.round ?? null;
    updateHoveredRound(hoveredRound);
  }
  function zoomStart(event: Event | React.SyntheticEvent): void {
    customFrom = Number((event.target as HTMLInputElement).value);
    updateCustomFrom(customFrom);
    customTo = to;
    updateCustomTo(customTo);
    range = 'custom';
    updateRange(range);
  }
  function zoomEnd(event: Event | React.SyntheticEvent): void {
    customTo = Number((event.target as HTMLInputElement).value);
    updateCustomTo(customTo);
    customFrom = from;
    updateCustomFrom(customFrom);
    range = 'custom';
    updateRange(range);
  }
  // ----------------------------------------------------------------------- //
  // Saved snapshots and persistent model selection
  // ----------------------------------------------------------------------- //
  const { items, view = 'scores' } = props;
  // Bundled list rounds render on the first frame; only older APIs need a fetch.
  const [details, updateDetails] = useState<SubmissionDetail[]>(() => peekDetails() ?? []);
  const [failed, updateFailed] = useState<string[]>(() => []);
  const [loading, updateLoading] = useState(() => peekDetails() === null);
  let [retry, updateRetry] = useState(() => 0);
  let [metric, updateMetric] = useState<HistoryMetric>(() =>
    untrack(() => view) === 'payouts' ? 'payout_nmr' : 'neutral_bmc',
  );
  let [scope, updateScope] = useState(() => 'all');
  const [preferences] = useState(savedPreferences);
  let [hidden, updateHidden] = useState<string[]>(() => preferences.hidden);
  let [focus, updateFocus] = useState<string | null>(() => null);
  let [sidebarOpen, updateSidebarOpen] = useState(() => preferences.sidebarOpen);
  let [search, updateSearch] = useState(() => '');
  let [selectedOnly, updateSelectedOnly] = useState(() => false);
  let [sort, updateSort] = useState(() => 'name');
  let [hoveredRound, updateHoveredRound] = useState<number | null>(() => null);
  let [range, updateRange] = useState(() => 'all');
  let [customFrom, updateCustomFrom] = useState<number | undefined>();
  let [customTo, updateCustomTo] = useState<number | undefined>();
  let [mode, updateMode] = useState<HistoryMode>(() => 'raw');
  let [percentile, updatePercentile] = useState(() => false);
  let [window, updateWindow] = useState(() => 20);
  let [axis, updateAxis] = useState(() => 'round');
  let [chart, updateChart] = useState(() => (untrack(() => view) === 'payouts' ? 'bar' : 'line'));
  let [upload, updateUpload] = useState(() => 'all');
  let [common, updateCommon] = useState(() => false);
  let [showBoundaries, updateShowBoundaries] = useState(() => false);
  const metrics = useMemo<HistoryMetric[]>(
    () =>
      view === 'payouts'
        ? ['payout_nmr', 'at_risk_nmr']
        : [
            'neutral_bmc',
            'neutral_mmc',
            'neutral_corr',
            'bmc',
            'mmc20',
            'corr20',
            'mmc60',
            'corr60',
            'fnc',
            'season_score',
            'cwmm',
            'mcwnm',
            'apcwnm',
          ],
    [view],
  );
  // ----------------------------------------------------------------------- //
  // Period selection, comparison summaries and display modes
  // ----------------------------------------------------------------------- //
  const series = useMemo(
    () =>
      historySeries(details, {
        metric,
        scope,
        upload,
        percentile,
      }),
    [details, metric, scope, upload, percentile],
  );
  const availableRounds = useMemo(
    () => [...new Set(series.flatMap((s) => s.points.map((p) => p.round)))].sort((a, b) => a - b),
    [series],
  );
  const baseMin = useMemo(() => availableRounds[0] ?? 0, [availableRounds]);
  const baseMax = useMemo(() => availableRounds.at(-1) ?? 1, [availableRounds]);
  const from = useMemo(
    () =>
      range === 'custom'
        ? Math.max(baseMin, customFrom ?? baseMin)
        : range === 'all'
          ? baseMin
          : Math.max(baseMin, baseMax - Number(range) + 1),
    [range, baseMin, customFrom, baseMax],
  );
  const to = useMemo(
    () => (range === 'custom' ? Math.min(baseMax, customTo ?? baseMax) : baseMax),
    [range, baseMax, customTo],
  );
  const selected = useMemo(
    () =>
      selectHistory(series, {
        hidden,
        from,
        to,
        common,
      }),
    [series, hidden, from, to, common],
  );
  const summaries = useMemo(
    () =>
      selected.map((s) => ({
        ...s,
        stats: historyStats(s.points),
      })),
    [selected],
  );
  const visible = useMemo(
    () =>
      transformHistory(selected, mode, Math.max(2, Math.floor(window || 20))).map((s) => ({
        ...s,
        points: s.points.filter((p) => coordinate(p) !== null),
      })),
    [selected, mode, window, axis],
  );
  const points = useMemo(() => visible.flatMap((s) => s.points), [visible]);
  const rounds = useMemo(
    () => [...new Set(points.map((p) => p.round))].sort((a, b) => a - b),
    [points],
  );
  const low = useMemo(() => Math.min(0, ...points.map((p) => p.value)), [points]);
  const high = useMemo(() => Math.max(0, ...points.map((p) => p.value)), [points]);
  const padding = useMemo(
    () => (high - low) * 0.08 || (view === 'payouts' ? 0.1 : 0.01),
    [high, low, view],
  );
  const minimum = useMemo(() => (percentile ? 0 : low - padding), [percentile, low, padding]);
  const maximum = useMemo(() => (percentile ? 100 : high + padding), [percentile, high, padding]);
  const coordinates = useMemo(() => points.map((p) => coordinate(p) ?? 0), [points, axis]);
  const minAxis = useMemo(
    () => Math.min(...coordinates, ...(coordinates.length ? [] : [0])),
    [coordinates],
  );
  const maxAxis = useMemo(
    () => Math.max(...coordinates, ...(coordinates.length ? [] : [1])),
    [coordinates],
  );
  const ticks = useMemo(
    () => [
      ...new Set(
        Array.from(
          {
            length: 6,
          },
          (_, i) =>
            axis === 'round'
              ? Math.round(minAxis + ((maxAxis - minAxis) * i) / 5)
              : minAxis + ((maxAxis - minAxis) * i) / 5,
        ),
      ),
    ],
    [axis, minAxis, maxAxis],
  );
  const yTicks = useMemo(
    () =>
      Array.from(
        {
          length: 5,
        },
        (_, i) => minimum + ((maximum - minimum) * i) / 4,
      ),
    [minimum, maximum],
  );
  const selectedRound = useMemo(
    () => (hoveredRound !== null && rounds.includes(hoveredRound) ? hoveredRound : null),
    [hoveredRound, rounds],
  );
  const scale = useMemo<PlotScale>(
    () => ({ axis, minAxis, maxAxis, minimum, maximum }),
    [axis, minAxis, maxAxis, minimum, maximum],
  );
  const sidebarModels = useMemo(
    () =>
      series
        .filter(
          (s) =>
            s.name.toLowerCase().includes(search.toLowerCase()) &&
            (!selectedOnly || !hidden.includes(s.name)),
        )
        .map((s) => ({
          ...s,
          stats: historyStats(
            selected.find((item) => item.name === s.name)?.points ??
              s.points.filter((p) => p.round >= from && p.round <= to),
          ),
        }))
        .sort((a, b) =>
          sort === 'name'
            ? a.name.localeCompare(b.name)
            : (sort === 'mean' ? (b.stats.mean ?? -Infinity) : (b.stats.latest?.raw ?? -Infinity)) -
                (sort === 'mean'
                  ? (a.stats.mean ?? -Infinity)
                  : (a.stats.latest?.raw ?? -Infinity)) || a.name.localeCompare(b.name),
        ),
    [series, search, selectedOnly, hidden, selected, from, to, sort],
  );
  const pulledDates = useMemo(
    () =>
      details
        .map((s) => s.summary.pulled_at ?? s.summary.latest_refresh_at)
        .filter((date): date is string => Boolean(date))
        .sort((a, b) => dateTime(a) - dateTime(b)),
    [details],
  );
  const latestScored = useMemo(
    () =>
      Math.max(0, ...details.flatMap((s) => s.rounds.filter(isScoredRound).map(roundSortValue))),
    [details],
  );
  const latestObserved = useMemo(
    () => Math.max(0, ...details.flatMap((s) => s.rounds.map(roundSortValue))),
    [details],
  );
  const knownStake = useMemo(
    () =>
      summaries
        .map((s) => finite(s.detail.finance?.stake_nmr))
        .filter((value): value is number => value !== null),
    [summaries],
  );
  const payoutPoints = useMemo(
    () =>
      selectHistory(
        historySeries(details, {
          metric: 'payout_nmr',
          scope,
          upload,
        }),
        {
          hidden,
          from,
          to,
          common,
        },
      ).flatMap((s) => s.points),
    [details, scope, upload, hidden, from, to, common],
  );
  const payoutStats = useMemo(() => historyStats(payoutPoints), [payoutPoints]);
  const payoutModels = useMemo(
    () =>
      selectHistory(
        historySeries(details, {
          metric: 'payout_nmr',
          scope,
          upload,
        }),
        {
          hidden,
          from,
          to,
          common,
        },
      ).map((s) => ({
        name: s.name,
        stats: historyStats(s.points),
      })),
    [details, scope, upload, hidden, from, to, common],
  );
  const barSpan = useMemo(
    () => Math.min(36, ((W - LEFT - RIGHT) / (rounds.length + 1)) * 0.8),
    [rounds],
  );
  const barWidth = useMemo(() => barSpan / Math.max(1, visible.length), [barSpan, visible]);
  const markers = useMemo(
    () =>
      visible.flatMap((model) =>
        model.boundaries.flatMap((boundary) => {
          const row = model.detail.rounds.find((row) => roundSortValue(row) === boundary.round);
          const value =
            axis === 'round'
              ? boundary.round
              : dateTime(axis === 'close' ? row?.close_date : row?.resolve_date);
          return value >= minAxis && value <= maxAxis
            ? [
                {
                  ...boundary,
                  name: model.name,
                  color: model.color,
                  value,
                },
              ]
            : [];
        }),
      ),
    [visible, axis, minAxis, maxAxis],
  );
  const unstakedZero = useMemo(
    () =>
      view === 'payouts' &&
      points.length > 0 &&
      knownStake.length === 0 &&
      points.every((p) => p.value === 0),
    [view, points, knownStake],
  );
  const stakeHistory = useMemo(
    () =>
      summaries
        .flatMap((s) =>
          (s.detail.finance?.stake_history ?? [])
            .filter((p) => p.date && finite(p.value) !== null)
            .map((p) => ({
              name: s.name,
              ...p,
            })),
        )
        .sort((a, b) => dateTime(b.date) - dateTime(a.date)),
    [summaries],
  );
  useEffect(() => {
    try {
      localStorage.setItem(
        preferenceKey,
        JSON.stringify({
          hidden,
          sidebarOpen,
        }),
      );
    } catch {
      /* Session-only fallback. */
    }
  }, [hidden, sidebarOpen]);
  useEffect(() => {
    // Saved rounds paint at once; the revalidated bundle keeps the same object when unchanged.
    let active = true;
    updateFailed([]);
    if (peekDetails() === null) {
      updateLoading(true);
      void restoreDetails().then((saved) => {
        if (active && saved) {
          updateDetails(saved);
          updateLoading(false);
        }
      });
    }
    loadDetails(items, { force: retry > 0 }).then((result) => {
      if (!active) return;
      updateDetails(result.details);
      updateFailed(result.failed);
      updateLoading(false);
    });
    return () => {
      active = false;
    };
  }, [items, retry]);
  return (
    <section
      aria-label={view === 'payouts' ? 'Payout history' : 'Score history'}
      className={[
        'history-workspace flex min-h-0 flex-1 flex-col overflow-hidden bg-[#111115]',
        'nui-bt4rwr',
      ]
        .filter(Boolean)
        .join(' ')}
    >
      <div
        className={['shrink-0 border-b border-white/10 bg-card px-5 py-4', 'nui-bt4rwr']
          .filter(Boolean)
          .join(' ')}
      >
        <div
          className={['mb-4 flex flex-wrap items-center justify-between gap-2', 'nui-bt4rwr']
            .filter(Boolean)
            .join(' ')}
        >
          <div className="nui-bt4rwr">
            <h2
              className={['text-base font-semibold text-foreground', 'nui-bt4rwr']
                .filter(Boolean)
                .join(' ')}
            >
              {view === 'payouts' ? 'Payouts over time' : 'Scores over time'}
            </h2>
            <p
              className={['mt-1 text-xs text-muted-foreground', 'nui-bt4rwr']
                .filter(Boolean)
                .join(' ')}
            >
              {'Latest observed round '}
              {latestObserved || '—'}
              {' · latest scored '}
              {latestScored || '—'}
              {' · refreshed '}
              {pulledDates[0]
                ? new Date(pulledDates[0]).toLocaleString(undefined, {
                    month: 'short',
                    day: 'numeric',
                    hour: 'numeric',
                    minute: '2-digit',
                  })
                : '—'}
            </p>
          </div>
          {view === 'payouts' ? (
            <p
              className={['text-xs text-muted-foreground', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              {'Final '}
              <strong className={['text-foreground', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                {formatNumber(payoutStats.final)}
                {' NMR'}
              </strong>
              {' · estimated '}
              <strong className={['text-foreground', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                {formatNumber(payoutStats.pending)}
                {' NMR'}
              </strong>
              {' · '}
              {payoutPoints.length}
              {' known payouts · known stake '}
              {knownStake.length ? formatNumber(knownStake.reduce((a, b) => a + b, 0)) : '—'}
              {' NMR ('}
              {knownStake.length}
              {'/'}
              {summaries.length}
              {' models)'}
            </p>
          ) : null}
        </div>
        <div className={['flex flex-wrap items-end gap-3', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
          <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            {'Metric'}
            <NativeSelect
              value={metric}
              onChange={(event) => {
                const next = event.currentTarget.value;
                if (event.currentTarget.querySelector(`option[value="${CSS.escape(next)}"]`)) {
                  metric = next as HistoryMetric;
                  updateMetric(metric);
                }
              }}
              aria-label="History metric"
              className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              {metrics.length
                ? Array.from(metrics).map((key, __index) => (
                    <Fragment key={__index}>
                      <option value={key} className="nui-bt4rwr">
                        {metricLabel(key)}
                      </option>
                    </Fragment>
                  ))
                : null}
            </NativeSelect>
          </label>
          <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            {view === 'payouts' ? 'Payouts' : 'Scores'}
            <NativeSelect
              value={scope}
              onChange={(event) => {
                const next = event.currentTarget.value;
                scope = next;
                updateScope(scope);
              }}
              aria-label="History score scope"
              className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              <option value="resolved" className="nui-bt4rwr">
                {'Resolved only'}
              </option>
              <option value="all" className="nui-bt4rwr">
                {'Include provisional'}
              </option>
              {view === 'payouts' ? (
                <option value="provisional" className="nui-bt4rwr">
                  {'Unresolved only'}
                </option>
              ) : null}
            </NativeSelect>
          </label>
          <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            {'Period'}
            <NativeSelect
              value={range}
              onChange={(event) => {
                const next = event.currentTarget.value;
                range = next;
                updateRange(range);
              }}
              aria-label="History period"
              className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              <option value="20" className="nui-bt4rwr">
                {'Last 20 rounds'}
              </option>
              <option value="60" className="nui-bt4rwr">
                {'Last 60 rounds'}
              </option>
              <option value="all" className="nui-bt4rwr">
                {'All rounds'}
              </option>
              <option value="custom" className="nui-bt4rwr">
                {'Custom rounds'}
              </option>
            </NativeSelect>
          </label>
          {range === 'custom' ? (
            <>
              <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                {'From'}
                <Input
                  type="number"
                  min={baseMin}
                  max={to}
                  value={customFrom}
                  onChange={(event) => {
                    const next = event.currentTarget.valueAsNumber;
                    customFrom = next;
                    updateCustomFrom(customFrom);
                  }}
                  placeholder={String(baseMin)}
                  aria-label="First history round"
                  className={['control-input', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                />
              </label>
              <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                {'To'}
                <Input
                  type="number"
                  min={from}
                  max={baseMax}
                  value={customTo}
                  onChange={(event) => {
                    const next = event.currentTarget.valueAsNumber;
                    customTo = next;
                    updateCustomTo(customTo);
                  }}
                  placeholder={String(baseMax)}
                  aria-label="Last history round"
                  className={['control-input', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                />
              </label>
            </>
          ) : null}
          {view === 'scores' ? (
            <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
              {'Values'}
              <NativeSelect
                value={String(percentile)}
                onChange={(event) => {
                  ((event) => {
                    const next = event.currentTarget.value;
                    percentile = next === 'true';
                    updatePercentile(percentile);
                  })(event);
                  (() => {
                    if (mode === 'cumulative') {
                      mode = 'raw';
                      updateMode(mode);
                    }
                  })();
                }}
                aria-label="History values"
                className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
              >
                <option value="false" className="nui-bt4rwr">
                  {'Score'}
                </option>
                <option value="true" className="nui-bt4rwr">
                  {'Percentile'}
                </option>
              </NativeSelect>
            </label>
          ) : null}
          <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            {'Display'}
            <NativeSelect
              value={mode}
              onChange={(event) => {
                const next = event.currentTarget.value;
                if (next === 'raw' || next === 'rolling' || next === 'cumulative') {
                  mode = next;
                  updateMode(next);
                }
              }}
              aria-label="History display"
              className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              <option value="raw" className="nui-bt4rwr">
                {'Raw'}
              </option>
              <option value="rolling" className="nui-bt4rwr">
                {'Rolling average'}
              </option>
              <option value="cumulative" disabled={percentile} className="nui-bt4rwr">
                {'Cumulative'}
              </option>
            </NativeSelect>
          </label>
          {mode === 'rolling' ? (
            <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
              {'Window'}
              <Input
                type="number"
                min="2"
                max="200"
                value={window}
                onChange={(event) => {
                  const next = event.currentTarget.valueAsNumber;
                  window = next;
                  updateWindow(window);
                }}
                aria-label="Rolling window"
                className={['control-input', 'nui-bt4rwr'].filter(Boolean).join(' ')}
              />
            </label>
          ) : null}
          <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            {'Axis'}
            <NativeSelect
              value={axis}
              onChange={(event) => {
                const next = event.currentTarget.value;
                axis = next;
                updateAxis(axis);
              }}
              aria-label="History axis"
              className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              <option value="round" className="nui-bt4rwr">
                {'Round'}
              </option>
              <option value="close" className="nui-bt4rwr">
                {'Close date'}
              </option>
              <option value="resolve" className="nui-bt4rwr">
                {'Resolve date'}
              </option>
            </NativeSelect>
          </label>
          <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            {'Chart'}
            <NativeSelect
              value={chart}
              onChange={(event) => {
                const next = event.currentTarget.value;
                chart = next;
                updateChart(chart);
              }}
              aria-label="History chart"
              className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              <option value="line" className="nui-bt4rwr">
                {'Line'}
              </option>
              <option value="bar" className="nui-bt4rwr">
                {'Bar'}
              </option>
            </NativeSelect>
          </label>
          <label className={['control-label', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            {'Upload'}
            <NativeSelect
              value={upload}
              onChange={(event) => {
                const next = event.currentTarget.value;
                upload = next;
                updateUpload(upload);
              }}
              aria-label="History upload"
              className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
            >
              <option value="all" className="nui-bt4rwr">
                {'Slot history'}
              </option>
              <option value="current" className="nui-bt4rwr">
                {'Current upload'}
              </option>
            </NativeSelect>
          </label>
          <div className={['flex flex-wrap gap-2', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
            <label className={['control-toggle', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
              <Input
                type="checkbox"
                checked={common}
                onChange={(event) => {
                  const next = event.currentTarget.checked;
                  common = next;
                  updateCommon(common);
                }}
                className="nui-bt4rwr"
              />
              {'Common rounds only'}
            </label>
            <label className={['control-toggle', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
              <Input
                type="checkbox"
                checked={showBoundaries}
                onChange={(event) => {
                  const next = event.currentTarget.checked;
                  showBoundaries = next;
                  updateShowBoundaries(showBoundaries);
                }}
                className="nui-bt4rwr"
              />
              {'Upload markers'}
            </label>
          </div>
        </div>
      </div>
      <div
        className={['history-layout flex min-h-0 flex-1', 'nui-bt4rwr'].filter(Boolean).join(' ')}
      >
        <aside
          aria-label="Model selection"
          className={[
            'model-sidebar flex shrink-0 flex-col border-r border-white/10 bg-background',
            !sidebarOpen ? 'collapsed' : '',
            'nui-bt4rwr',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={['flex h-14 shrink-0 items-center justify-between px-1', 'nui-bt4rwr']
              .filter(Boolean)
              .join(' ')}
          >
            {sidebarOpen ? (
              <h3
                className={['pl-3 text-sm font-medium text-foreground', 'nui-bt4rwr']
                  .filter(Boolean)
                  .join(' ')}
              >
                {'Models '}
                <span
                  className={['ml-1 text-xs tabular-nums text-muted-foreground', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {series.filter((s) => !hidden.includes(s.name)).length}
                  {'/'}
                  {series.length}
                </span>
              </h3>
            ) : null}
            <Button
              variant="control"
              aria-label={sidebarOpen ? 'Collapse model sidebar' : 'Expand model sidebar'}
              aria-expanded={sidebarOpen}
              aria-controls="score-history-models"
              onClick={() => {
                sidebarOpen = !sidebarOpen;
                updateSidebarOpen(sidebarOpen);
                focus = null;
                updateFocus(focus);
              }}
              className={[
                'flex h-10 w-10 shrink-0 items-center justify-center rounded text-muted-foreground hover:bg-white/5 hover:text-foreground',
                'nui-bt4rwr',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                aria-hidden="true"
                className="nui-bt4rwr"
              >
                <rect x="3" y="4" width="18" height="16" rx="2" className="nui-bt4rwr"></rect>
                <path d="M9 4v16" className="nui-bt4rwr"></path>
                <path
                  d={sidebarOpen ? 'm16 9-3 3 3 3' : 'm13 9 3 3-3 3'}
                  className="nui-bt4rwr"
                ></path>
              </svg>
            </Button>
          </div>
          <div
            id="score-history-models"
            hidden={!sidebarOpen}
            className={['min-h-0 flex-1 overflow-y-auto', 'nui-bt4rwr'].filter(Boolean).join(' ')}
          >
            <div
              className={['space-y-2 border-b border-white/10 px-3 pb-3', 'nui-bt4rwr']
                .filter(Boolean)
                .join(' ')}
            >
              <Input
                type="search"
                value={search}
                onChange={(event) => {
                  const next = event.currentTarget.value;
                  search = next;
                  updateSearch(search);
                }}
                placeholder="Search models…"
                aria-label="Search history models"
                className={['control-input w-full', 'nui-bt4rwr'].filter(Boolean).join(' ')}
              />
              <div
                className={['flex items-center justify-between gap-2', 'nui-bt4rwr']
                  .filter(Boolean)
                  .join(' ')}
              >
                <label
                  className={['flex items-center gap-2 text-xs text-muted-foreground', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <Input
                    type="checkbox"
                    checked={selectedOnly}
                    onChange={(event) => {
                      const next = event.currentTarget.checked;
                      selectedOnly = next;
                      updateSelectedOnly(selectedOnly);
                    }}
                    className="nui-bt4rwr"
                  />
                  {'Selected only'}
                </label>
                <NativeSelect
                  value={sort}
                  onChange={(event) => {
                    const next = event.currentTarget.value;
                    sort = next;
                    updateSort(sort);
                  }}
                  aria-label="Sort history models"
                  className={['control-select', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                >
                  <option value="name" className="nui-bt4rwr">
                    {'Name'}
                  </option>
                  <option value="latest" className="nui-bt4rwr">
                    {'Latest score'}
                  </option>
                  <option value="mean" className="nui-bt4rwr">
                    {'Period mean'}
                  </option>
                </NativeSelect>
              </div>
              <div
                className={['control-segment flex w-full', 'nui-bt4rwr'].filter(Boolean).join(' ')}
              >
                <Button
                  variant="control"
                  onClick={() => {
                    hidden = [];
                    updateHidden(hidden);
                    return hidden;
                  }}
                  className="nui-bt4rwr"
                >
                  {'Show all'}
                </Button>
                <Button
                  variant="control"
                  onClick={() => {
                    hidden = series.map((s) => s.name);
                    updateHidden(hidden);
                    return hidden;
                  }}
                  className="nui-bt4rwr"
                >
                  {'Hide all'}
                </Button>
              </div>
            </div>
            <p
              className={[
                'px-4 py-3 text-[10px] uppercase tracking-wider text-muted-foreground',
                'nui-bt4rwr',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {selectedRound === null ? 'Latest in period' : `Round ${selectedRound}`}
              {' · '}
              {metricLabel(metric)}
              {percentile ? ' percentile' : ''}
            </p>
            {sidebarModels.length
              ? Array.from(sidebarModels).map((model, __index) => (
                  <Fragment key={model.name}>
                    {(() => {
                      const point =
                        selectedRound === null
                          ? model.stats.latest
                          : model.points.find((p) => p.round === selectedRound);
                      return (
                        <fieldset
                          aria-label={model.name}
                          onFocus={() => {
                            focus = model.name;
                            updateFocus(focus);
                            return focus;
                          }}
                          onBlur={() => {
                            focus = null;
                            updateFocus(focus);
                            return focus;
                          }}
                          onPointerEnter={() => {
                            focus = model.name;
                            updateFocus(focus);
                            return focus;
                          }}
                          onPointerLeave={() => {
                            focus = null;
                            updateFocus(focus);
                            return focus;
                          }}
                          className={[
                            `group flex items-center px-2 transition-opacity hover:bg-white/[0.03] ${model.stats.n === 0 ? 'opacity-55 hover:opacity-100 focus-within:opacity-100' : ''}`,
                            'nui-bt4rwr',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <label
                            className={[
                              'flex min-h-14 min-w-0 flex-1 cursor-pointer items-center gap-2 px-2 text-xs',
                              'nui-bt4rwr',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <Input
                              aria-label={`Enable ${model.name}`}
                              type="checkbox"
                              checked={!hidden.includes(model.name)}
                              onChange={() => toggle(model.name)}
                              className="nui-bt4rwr"
                              style={{
                                accentColor: model.color,
                              }}
                            />
                            <span className={['min-w-0', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                              <span
                                className={['font-mono text-foreground', 'nui-bt4rwr']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {model.name}
                              </span>
                              <span
                                className={[
                                  'mt-1 block text-[10px] text-muted-foreground',
                                  'nui-bt4rwr',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {model.stats.n}
                                {' rounds · mean '}
                                {formatValue(model.stats.mean)}
                              </span>
                            </span>
                          </label>
                          <span
                            className={['font-mono text-xs tabular-nums', 'nui-bt4rwr']
                              .filter(Boolean)
                              .join(' ')}
                            style={{
                              color: model.color,
                            }}
                          >
                            {formatValue(point?.raw)}
                          </span>
                          <Button
                            variant="control"
                            aria-label={`Show only ${model.name}`}
                            onClick={() => {
                              hidden = series
                                .filter((s) => s.name !== model.name)
                                .map((s) => s.name);
                              updateHidden(hidden);
                              return hidden;
                            }}
                            className={[
                              'ml-2 inline-flex h-6 shrink-0 items-center rounded border border-white/10 bg-white/[0.03] px-2 text-[10px] text-muted-foreground opacity-70 transition-[opacity,background-color,color] group-hover:opacity-100 hover:bg-white/[0.08] hover:text-foreground focus-visible:opacity-100',
                              'nui-bt4rwr',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Only'}
                          </Button>
                        </fieldset>
                      );
                    })()}
                  </Fragment>
                ))
              : null}
          </div>
        </aside>
        <div
          className={['history-chart min-w-0 flex-1 overflow-y-auto px-5 py-4', 'nui-bt4rwr']
            .filter(Boolean)
            .join(' ')}
        >
          <p
            className={['mb-3 text-xs text-muted-foreground', 'nui-bt4rwr']
              .filter(Boolean)
              .join(' ')}
          >
            {percentile
              ? 'Numerai percentile rank: 90% is approximately top 10%. Missing ranks are excluded.'
              : ''}
            {scope === 'resolved'
              ? 'Final resolved observations.'
              : 'Provisional observations can change; hollow points and dashed lines mark estimates.'}
            {common
              ? 'Only rounds shared by every selected model.'
              : 'Models may cover different periods.'}
            {upload === 'current'
              ? 'Rounds opened after the recorded current upload start; unknown boundaries excluded.'
              : 'Slot history includes prior uploads.'}
            {mode === 'cumulative'
              ? view === 'payouts'
                ? 'Sum within the selected period; missing payouts are excluded.'
                : 'Sum of scores within the selected period, not a financial return.'
              : mode === 'rolling'
                ? `Requires ${Math.max(2, Math.floor(window || 20))} consecutive rounds in this period.`
                : ''}
          </p>
          {loading ? (
            <LoadingState variant="chart" label="Loading model histories"></LoadingState>
          ) : (
            <>
              {failed.length ? (
                <p
                  role="alert"
                  className={['mb-4 text-sm text-amber-300', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Could not load: '}
                  {failed.join(', ')}
                  {'. '}
                  <Button
                    variant="control"
                    onClick={() => {
                      retry++;
                      updateRetry(retry);
                      return retry;
                    }}
                    className={['underline', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                  >
                    {'Retry loading histories'}
                  </Button>
                </p>
              ) : null}
              {view === 'payouts' && details.some((s) => s.finance_refresh_warning) ? (
                <p
                  className={['mb-3 text-xs text-amber-300', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {
                    'Some stake snapshots could not refresh. Saved values may be older; check their timestamps below.'
                  }
                </p>
              ) : null}
              {unstakedZero ? (
                <p className={['data-callout mb-3', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                  {'No known NMR stake for the '}
                  {summaries.length}
                  {' selected models; all '}
                  {points.length}
                  {' plotted '}
                  {metricLabel(metric)}
                  {' observations are 0.'}
                </p>
              ) : null}
              {points.length ? (
                <div
                  className={[
                    'overflow-x-auto rounded-md border border-white/10 bg-background',
                    'nui-bt4rwr',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <svg
                    viewBox={`0 0 ${W} ${H}`}
                    role="img"
                    aria-label={`${metricLabel(metric)}${percentile ? ' percentile' : ''} history by ${axis}`}
                    onPointerMove={inspect}
                    onPointerLeave={() => {
                      hoveredRound = null;
                      updateHoveredRound(hoveredRound);
                      return hoveredRound;
                    }}
                    className={['min-w-[640px] w-full', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                  >
                    {yTicks.length
                      ? Array.from(yTicks).map((nextFrame, __index) => (
                          <Fragment key={__index}>
                            <line
                              x1={LEFT}
                              x2={W - RIGHT}
                              y1={y(nextFrame)}
                              y2={y(nextFrame)}
                              stroke="white"
                              strokeOpacity="0.07"
                              className="nui-bt4rwr"
                            ></line>
                            <text
                              x={LEFT - 10}
                              y={y(nextFrame) + 4}
                              textAnchor="end"
                              fill="#a1a1aa"
                              fontSize="11"
                              className="nui-bt4rwr"
                            >
                              {percentile
                                ? `${formatNumber(nextFrame, 0)}%`
                                : formatNumber(nextFrame, 3)}
                            </text>
                          </Fragment>
                        ))
                      : null}
                    <line
                      x1={LEFT}
                      x2={W - RIGHT}
                      y1={y(0)}
                      y2={y(0)}
                      stroke="white"
                      strokeOpacity="0.25"
                      className="nui-bt4rwr"
                    ></line>
                    {ticks.length
                      ? Array.from(ticks).map((nextFrame, __index) => (
                          <Fragment key={__index}>
                            <text
                              x={axisX(nextFrame)}
                              y={H - 23}
                              textAnchor="middle"
                              fill="#a1a1aa"
                              fontSize="11"
                              className="nui-bt4rwr"
                            >
                              {axis === 'round'
                                ? nextFrame
                                : formatShortDate(new Date(nextFrame).toISOString())}
                            </text>
                          </Fragment>
                        ))
                      : null}
                    <text
                      x={W / 2}
                      y={H - 5}
                      textAnchor="middle"
                      fill="#a1a1aa"
                      fontSize="11"
                      className="nui-bt4rwr"
                    >
                      {axis === 'round'
                        ? 'Numerai round'
                        : axis === 'close'
                          ? 'Round close date'
                          : 'Round resolve date'}
                    </text>
                    {showBoundaries
                      ? markers.length
                        ? Array.from(markers).map((marker, __index) => (
                            <Fragment key={__index}>
                              <line
                                x1={axisX(marker.value)}
                                x2={axisX(marker.value)}
                                y1={TOP}
                                y2={H - BOTTOM}
                                stroke={marker.color}
                                strokeOpacity="0.5"
                                strokeDasharray="2 5"
                                className="nui-bt4rwr"
                              >
                                <title className="nui-bt4rwr">
                                  {marker.name}
                                  {' · '}
                                  {marker.id}
                                  {' · '}
                                  {formatDate(marker.date)}
                                </title>
                              </line>
                            </Fragment>
                          ))
                        : null
                      : null}
                    {visible.map((model, modelIndex) => (
                      <g
                        key={model.name}
                        opacity={focus && focus !== model.name ? 0.12 : 1}
                        data-model={model.name}
                        className="nui-bt4rwr"
                      >
                        <HistoryModelPlot
                          model={model}
                          modelIndex={modelIndex}
                          chart={chart}
                          emphasized={focus === model.name}
                          crowded={visible.length > 5}
                          scale={scale}
                          barSpan={barSpan}
                          barWidth={barWidth}
                          metric={metric}
                          percentile={percentile}
                        />
                      </g>
                    ))}
                    {selectedRound !== null
                      ? visible.flatMap((model) =>
                          model.points
                            .filter((point) => point.round === selectedRound)
                            .map((point, index) => (
                              <circle
                                key={`${model.name}:${index}`}
                                cx={x(point)}
                                cy={y(point.value)}
                                r={4}
                                fill={point.resolved ? model.color : 'var(--color-background)'}
                                stroke={model.color}
                                opacity={focus && focus !== model.name ? 0.12 : 1}
                                pointerEvents="none"
                                className="nui-bt4rwr"
                              ></circle>
                            )),
                        )
                      : null}
                    {selectedRound !== null
                      ? (() => {
                          const inspected = points.find((p) => p.round === selectedRound);
                          return (
                            <>
                              {inspected ? (
                                <line
                                  x1={x(inspected)}
                                  x2={x(inspected)}
                                  y1={TOP}
                                  y2={H - BOTTOM}
                                  stroke="white"
                                  strokeOpacity="0.4"
                                  strokeDasharray="3 4"
                                  pointerEvents="none"
                                  className="nui-bt4rwr"
                                ></line>
                              ) : null}
                            </>
                          );
                        })()
                      : null}
                  </svg>
                </div>
              ) : (
                <p
                  className={[
                    'rounded-md border border-white/10 py-20 text-center text-sm text-muted-foreground',
                    'nui-bt4rwr',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {hidden.length === series.length && series.length
                    ? 'Enable a model in the sidebar to show its history.'
                    : `No ${metricLabel(metric)}${percentile ? ' percentile' : ''} observations match this period, scope and display. Missing values are not zero.`}
                </p>
              )}
              <div
                className={[
                  'my-4 flex flex-wrap items-center justify-between gap-3 text-xs text-muted-foreground',
                  'nui-bt4rwr',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <p className="nui-bt4rwr">
                  {visible.filter((s) => s.points.length).length}
                  {' models plotted · '}
                  {points.length}
                  {' observations · rounds '}
                  {from}
                  {'–'}
                  {to}
                </p>
                <p className="nui-bt4rwr">
                  {selectedRound === null ? 'Hover to inspect a round' : `Round ${selectedRound}`}
                </p>
              </div>
              <div
                className={[
                  'mb-5 flex items-center gap-3 rounded-md border border-white/8 bg-white/[0.015] px-3 py-1.5 text-[11px] text-muted-foreground',
                  'nui-bt4rwr',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <span
                  className={['shrink-0 uppercase tracking-[0.12em]', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Zoom'}
                </span>
                <span
                  className={['shrink-0 font-mono tabular-nums text-foreground', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {from}
                </span>
                <label
                  className={['flex min-w-0 flex-1 items-center', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <span className={['sr-only', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                    {'Zoom start'}
                  </span>
                  <Input
                    type="range"
                    min={baseMin}
                    max={Math.max(baseMin, to)}
                    value={from}
                    onInput={zoomStart}
                    aria-label="Zoom start round"
                    className={['control-range', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                  />
                </label>
                <label
                  className={['flex min-w-0 flex-1 items-center', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <span className={['sr-only', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                    {'Zoom end'}
                  </span>
                  <Input
                    type="range"
                    min={Math.min(from, baseMax)}
                    max={baseMax}
                    value={to}
                    onInput={zoomEnd}
                    aria-label="Zoom end round"
                    className={['control-range', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                  />
                </label>
                <span
                  className={['shrink-0 font-mono tabular-nums text-foreground', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {to}
                </span>
              </div>
              <details
                className={['rounded-md border border-white/10 bg-background', 'nui-bt4rwr']
                  .filter(Boolean)
                  .join(' ')}
              >
                <summary
                  className={[
                    'cursor-pointer px-4 py-3 text-xs font-medium text-foreground hover:bg-white/[0.02]',
                    'nui-bt4rwr',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Period comparison · '}
                  {summaries.length}
                  {' selected models'}
                </summary>
                <div
                  className={['overflow-x-auto px-4 pb-4', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                >
                  <p
                    className={['mb-3 text-xs text-muted-foreground', 'nui-bt4rwr']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {percentile
                      ? 'Per-round percentiles in the selected period. Above 50% counts rounds ranked above the median.'
                      : 'Raw observations in the selected period. Positive % excludes missing values.'}
                    {' Standard deviation is population-based. N is observed rounds.'}
                  </p>
                  <Table
                    className={['w-full whitespace-nowrap text-left text-xs', 'nui-bt4rwr']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <TableHeader
                      className={['text-muted-foreground', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                    >
                      <TableRow className="nui-bt4rwr">
                        <TableHead className="nui-bt4rwr">{'Model'}</TableHead>
                        <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                          {'N'}
                        </TableHead>
                        <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                          {'Mean'}
                        </TableHead>
                        <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                          {'Std dev'}
                        </TableHead>
                        <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                          {percentile ? 'Above 50%' : 'Positive %'}
                        </TableHead>
                        <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                          {'Latest'}
                        </TableHead>
                        {view === 'payouts' ? (
                          <>
                            <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                              {'Final NMR'}
                            </TableHead>
                            <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                              {'Estimated NMR'}
                            </TableHead>
                            <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                              {'Stake NMR'}
                            </TableHead>
                          </>
                        ) : null}
                      </TableRow>
                    </TableHeader>
                    <TableBody className="nui-bt4rwr">
                      {summaries.length
                        ? Array.from(summaries).map((model, __index) => (
                            <Fragment key={__index}>
                              <TableRow
                                className={['border-t border-white/5', 'nui-bt4rwr']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <TableCell
                                  className={['font-mono', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                  style={{
                                    color: model.color,
                                  }}
                                >
                                  {model.name}
                                </TableCell>
                                <TableCell
                                  className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                >
                                  {model.stats.n}
                                </TableCell>
                                <TableCell
                                  className={[`num ${numberTone(model.stats.mean)}`, 'nui-bt4rwr']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {formatValue(model.stats.mean)}
                                </TableCell>
                                <TableCell
                                  className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                >
                                  {formatValue(model.stats.std)}
                                </TableCell>
                                <TableCell
                                  className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                >
                                  {model.stats.positive === null
                                    ? '—'
                                    : formatNumber(
                                        (percentile
                                          ? model.points.filter((p) => p.raw > 50).length /
                                            model.stats.n
                                          : model.stats.positive) * 100,
                                        1,
                                      )}
                                </TableCell>
                                <TableCell
                                  className={[
                                    `num ${numberTone(model.stats.latest?.raw)}`,
                                    'nui-bt4rwr',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {formatValue(model.stats.latest?.raw)}
                                </TableCell>
                                {view === 'payouts' ? (
                                  <>
                                    <TableCell
                                      className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(
                                        payoutModels.find((s) => s.name === model.name)?.stats
                                          .final,
                                      )}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(
                                        payoutModels.find((s) => s.name === model.name)?.stats
                                          .pending,
                                      )}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(model.detail.finance?.stake_nmr)}
                                    </TableCell>
                                  </>
                                ) : null}
                              </TableRow>
                            </Fragment>
                          ))
                        : null}
                    </TableBody>
                  </Table>
                </div>
              </details>
              {view === 'payouts' ? (
                <details
                  className={['mt-3 rounded-md border border-white/10 bg-background', 'nui-bt4rwr']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <summary
                    className={[
                      'cursor-pointer px-4 py-3 text-xs font-medium text-foreground hover:bg-white/[0.02]',
                      'nui-bt4rwr',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Stake history and returns'}
                  </summary>
                  <div
                    className={['overflow-x-auto px-4 pb-4', 'nui-bt4rwr']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <p
                      className={['mb-3 text-xs text-muted-foreground', 'nui-bt4rwr']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {
                        'Missing stake and returns remain unavailable. Payout totals include only known observations. Returns are supplied by Numerai.'
                      }
                    </p>
                    <Table
                      className={['w-full whitespace-nowrap text-left text-xs', 'nui-bt4rwr']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <TableHeader
                        className={['text-muted-foreground', 'nui-bt4rwr']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <TableRow className="nui-bt4rwr">
                          <TableHead className="nui-bt4rwr">{'Model'}</TableHead>
                          <TableHead className="nui-bt4rwr">{'Snapshot'}</TableHead>
                          <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                            {'1 day'}
                          </TableHead>
                          <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                            {'3 months'}
                          </TableHead>
                          <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                            {'1 year'}
                          </TableHead>
                          <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                            {'All time'}
                          </TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody className="nui-bt4rwr">
                        {summaries.length
                          ? Array.from(summaries).map((model, __index) => (
                              <Fragment key={__index}>
                                <TableRow
                                  className={['border-t border-white/5', 'nui-bt4rwr']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <TableCell
                                    className={['font-mono', 'nui-bt4rwr']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {model.name}
                                  </TableCell>
                                  <TableCell className="nui-bt4rwr">
                                    {formatDate(model.detail.finance?.pulled_at)}
                                  </TableCell>
                                  {(['oneDay', 'threeMonths', 'oneYear', 'allTime'] as const).length
                                    ? Array.from([
                                        'oneDay',
                                        'threeMonths',
                                        'oneYear',
                                        'allTime',
                                      ] as const).map((key, __index) => (
                                        <Fragment key={__index}>
                                          <TableCell
                                            className={[
                                              `num ${signToneClass(model.detail.finance?.returns?.[key])}`,
                                              'nui-bt4rwr',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {formatNumber(model.detail.finance?.returns?.[key])}
                                          </TableCell>
                                        </Fragment>
                                      ))
                                    : null}
                                </TableRow>
                              </Fragment>
                            ))
                          : null}
                      </TableBody>
                    </Table>
                    {stakeHistory.length ? (
                      <Table
                        className={['mt-4 w-full text-left text-xs', 'nui-bt4rwr']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <TableHeader
                          className={['text-muted-foreground', 'nui-bt4rwr']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <TableRow className="nui-bt4rwr">
                            <TableHead className="nui-bt4rwr">{'Model'}</TableHead>
                            <TableHead className="nui-bt4rwr">{'Date'}</TableHead>
                            <TableHead className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}>
                              {'Stake NMR'}
                            </TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody className="nui-bt4rwr">
                          {stakeHistory.length
                            ? Array.from(stakeHistory).map((point, __index) => (
                                <Fragment key={__index}>
                                  <TableRow
                                    className={['border-t border-white/5', 'nui-bt4rwr']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <TableCell
                                      className={['font-mono', 'nui-bt4rwr']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {point.name}
                                    </TableCell>
                                    <TableCell className="nui-bt4rwr">
                                      {formatDate(point.date)}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-bt4rwr'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(point.value)}
                                    </TableCell>
                                  </TableRow>
                                </Fragment>
                              ))
                            : null}
                        </TableBody>
                      </Table>
                    ) : (
                      <p
                        className={['mt-4 text-xs text-muted-foreground', 'nui-bt4rwr']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'No stake history is available in these saved snapshots.'}
                      </p>
                    )}
                  </div>
                </details>
              ) : null}
            </>
          )}
        </div>
      </div>
    </section>
  );
}
