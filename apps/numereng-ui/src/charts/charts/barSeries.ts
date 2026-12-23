/**
 * Bar (histogram) geometry for the multi-series time chart: per-period quantities such as
 * flows and volumes drawn as stacked, zero-based bars one sample wide.
 *
 * The line renderer draws a bar as a step-end area to zero. Stacking draws each series at its
 * running total (positives and negatives stacked apart) with the first series in front, so each
 * series shows only its own slice. A day with no sample draws no bar rather than holding the
 * previous one, so a weekday-only source leaves its weekends empty.
 *
 * USAGE:
 *   const bars = buildBarSeries(visibleSeries, 'bars');
 *   const domain = barDomain(bars);
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { chartColor } from '../theme/chartColor';
import type { MultiSeriesNullablePoint, MultiSeriesPlotSeries } from './multiSeriesModel';

// --------------------------------------------------------------------------- #
// Types and constants
// --------------------------------------------------------------------------- #

/** How a chart draws its series: lines, bars stacked by series, or bars coloured by sign. */
export type MultiSeriesMark = 'line' | 'bars' | 'signed-bars';

/** Headroom past the tallest bar, matching the padding the line domains keep. */
const BAR_DOMAIN_PADDING = 0.08;

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

/** The shortest gap between samples: the width every bar takes. */
function barWidthMs(times: readonly number[]): number {
  let width = Number.POSITIVE_INFINITY;
  for (let i = 1; i < times.length; i += 1) {
    const gap = (times[i] as number) - (times[i - 1] as number);
    if (gap > 0 && gap < width) width = gap;
  }
  return Number.isFinite(width) ? width : 86_400_000;
}

/** Every sample time across the series, sorted and unique. */
function unionTimes(series: readonly MultiSeriesPlotSeries[]): number[] {
  const times = new Set<number>();
  for (const item of series) for (const point of item.points) times.add(point.date.getTime());
  return Array.from(times).sort((left, right) => left - right);
}

/** One bar per sample, plus a zero where a sample's bar ends before the next one starts. */
function barPoints(
  times: readonly number[],
  width: number,
  valueAt: (time: number) => number,
): MultiSeriesNullablePoint[] {
  const points: MultiSeriesNullablePoint[] = [];
  for (let i = 0; i < times.length; i += 1) {
    const time = times[i] as number;
    points.push({ date: new Date(time), value: valueAt(time) });
    const next = times[i + 1];
    if (next === undefined || next - time > width) {
      points.push({ date: new Date(time + width), value: 0 });
    }
  }
  return points;
}

/**
 * Bar geometry for the visible, non-benchmark series. 'bars' stacks the series in their own
 * colours; 'signed-bars' colours each series' bars by sign and is meant for a single series.
 */
export function buildBarSeries(
  series: readonly MultiSeriesPlotSeries[],
  mark: Exclude<MultiSeriesMark, 'line'>,
): MultiSeriesPlotSeries[] {
  const plotted = series.filter((item) => !item.isBenchmark);
  const times = unionTimes(plotted);
  if (times.length === 0) return [];
  const width = barWidthMs(times);
  const values = plotted.map((item) => {
    const byTime = new Map<number, number>();
    for (const point of item.points) {
      if (point.value !== null && Number.isFinite(point.value)) {
        byTime.set(point.date.getTime(), point.value);
      }
    }
    return byTime;
  });

  if (mark === 'signed-bars') {
    return plotted.flatMap((item, index) => {
      const byTime = values[index] as Map<number, number>;
      const value = (time: number) => byTime.get(time) ?? 0;
      return [
        bar(
          item,
          item.metric,
          chartColor('positive'),
          barPoints(times, width, (time) => Math.max(value(time), 0)),
        ),
        bar(
          item,
          `${item.metric}:negative`,
          chartColor('negative'),
          barPoints(times, width, (time) => Math.min(value(time), 0)),
        ),
      ];
    });
  }

  // Running totals per time, positives and negatives apart, accumulated in series order.
  const positive = new Map<number, number>();
  const negative = new Map<number, number>();
  const stacked = plotted.map((item, index) => {
    const byTime = values[index] as Map<number, number>;
    const tops = new Map<number, number>();
    for (const time of times) {
      const value = byTime.get(time);
      if (value === undefined || value === 0) continue;
      const totals = value > 0 ? positive : negative;
      const top = (totals.get(time) ?? 0) + value;
      totals.set(time, top);
      tops.set(time, top);
    }
    return bar(
      item,
      item.metric,
      item.color,
      barPoints(times, width, (time) => tops.get(time) ?? 0),
    );
  });
  // Later series draw first, so each one's taller running total sits behind the series below it.
  return stacked.reverse();
}

function bar(
  item: MultiSeriesPlotSeries,
  metric: string,
  color: string,
  points: MultiSeriesNullablePoint[],
): MultiSeriesPlotSeries {
  return { ...item, metric, color, points, bars: true, interpolation: 'step-end' };
}

/** A value domain that keeps zero, the bars' base, padded only on the sides bars reach. */
export function barDomain(bars: readonly MultiSeriesPlotSeries[]): [number, number] {
  let min = 0;
  let max = 0;
  for (const item of bars) {
    if (item.isBenchmark) continue;
    for (const point of item.points) {
      const value = point.value;
      if (value === null) continue;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  if (min === max) return [0, 1];
  const padding = (max - min) * BAR_DOMAIN_PADDING;
  return [min < 0 ? min - padding : 0, max > 0 ? max + padding : 0];
}
