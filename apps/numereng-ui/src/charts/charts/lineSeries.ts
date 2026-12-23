/**
 * LineChart's public data types and the series helpers it has always exported: legend /
 * plotted split, value-axis assignment, the primary value range, and the benchmark
 * re-indexing and shared domain behind `benchmarkScale`. Pure data; no rendering.
 *
 * USAGE:
 *   const model = normalizeLineSeries(series, hiddenSeries);
 *   axisIndexForSeries(model.plotted[0]);            // 0 primary, 1 secondary, ...
 *   indexBenchmarksToPrimary(model.plotted, start);  // benchmarks rebased onto the primary
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { NumerengPoint, NumerengSeries } from '../types/contracts';
import type { NumerengInterpolation, NumerengLegacyCurve } from './interpolation';

// --------------------------------------------------------------------------- #
// Public types
// --------------------------------------------------------------------------- #

export interface NumerengLinePoint extends NumerengPoint {}

export interface NumerengAreaGradientStop {
  offset: number;
  color: string;
}

export interface NumerengAreaGradient {
  stops: readonly NumerengAreaGradientStop[];
}

export interface NumerengLineSeries extends NumerengSeries {
  points: readonly NumerengLinePoint[];
  area?: boolean;
  areaColor?: string | NumerengAreaGradient;
  areaOpacity?: number;
  /** `zero` fills from the value axis origin; `range` (default) fills from the axis edge. */
  areaBaseline?: 'range' | 'zero';
  /** @deprecated use interpolation; `interpolation` wins when both are set. */
  curve?: NumerengLegacyCurve;
  /** How this line joins its points; overrides the chart's `interpolation`. */
  interpolation?: NumerengInterpolation;
  defined?: (point: NumerengLinePoint) => boolean;
  opacity?: number;
  /**
   * `false` draws the area fill alone with no stroke. Every drawn line is
   * NUMERENG_CHART_LINE_WIDTH wide; there is no per-series width.
   */
  showLine?: boolean;
  /** Trade arrows on this line: green buys point up from below the value, red sells down from above. */
  marks?: readonly NumerengLineMark[];
}

/** One trade on a line: its time, the line's value there, and its direction. */
export interface NumerengLineMark {
  date: Date;
  value: number;
  side: 'buy' | 'sell';
}

/** Shaded time interval drawn behind every series (an evaluation window, a holdout). */
export interface NumerengXBand {
  from: Date;
  to: Date;
  color: string;
  opacity?: number;
}

/** Shaded value range on the primary axis, across the whole plot (an extreme-fear zone). */
export interface NumerengYBand {
  from: number;
  to: number;
  color: string;
  opacity?: number;
}

export interface NumerengLineModel {
  legend: readonly NumerengLineSeries[];
  plotted: readonly NumerengLineSeries[];
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const EMPTY_HIDDEN = new Set<string>();
/** Headroom around a shared benchmark domain, as a share of the plotted range. */
const SHARED_DOMAIN_PAD = 0.05;

// --------------------------------------------------------------------------- #
// Series helpers (public)
// --------------------------------------------------------------------------- #

export function normalizeLineSeries(
  series: readonly NumerengLineSeries[],
  hiddenSeries: ReadonlySet<string> = EMPTY_HIDDEN,
): NumerengLineModel {
  return {
    legend: series,
    plotted: series.filter((item) => !hiddenSeries.has(item.key)),
  };
}

export function axisIndexForSeries(
  series: NumerengLineSeries,
  hasNonBenchmarkSecondary = false,
  hasNonBenchmarkTertiary = false,
): number {
  if (series.isBenchmark)
    return 1 + Number(hasNonBenchmarkSecondary) + Number(hasNonBenchmarkTertiary);
  if (series.axis === 'tertiary') return hasNonBenchmarkSecondary ? 2 : 1;
  return series.axis === 'secondary' ? 1 : 0;
}

const plottedValue = (point: NumerengLinePoint): point is NumerengLinePoint & { value: number } =>
  point.value != null && Number.isFinite(point.value);

/** Value range of the primary axis: the caller's domain, else the plotted extent. */
export function primaryValueDomain(
  plotted: readonly NumerengLineSeries[],
  yDomain: readonly [number, number] | undefined,
): readonly [number, number] | null {
  if (yDomain) return yDomain;
  const hasNonBenchmarkSecondary = plotted.some(
    (item) => item.axis === 'secondary' && !item.isBenchmark,
  );
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const item of plotted) {
    if (axisIndexForSeries(item, hasNonBenchmarkSecondary) !== 0) continue;
    for (const point of item.points) {
      if (point.value == null || !Number.isFinite(point.value)) continue;
      min = Math.min(min, point.value);
      max = Math.max(max, point.value);
    }
  }
  return Number.isFinite(min) && Number.isFinite(max) ? [min, max] : null;
}

/** The primary range widened to every indexed benchmark, so a shared scale clips nothing. */
export function sharedValueDomain(
  plotted: readonly NumerengLineSeries[],
): readonly [number, number] | null {
  let [min, max] = primaryValueDomain(plotted, undefined) ?? [
    Number.POSITIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
  ];
  for (const item of plotted) {
    if (!item.isBenchmark) continue;
    for (const point of item.points) {
      if (!plottedValue(point)) continue;
      min = Math.min(min, point.value);
      max = Math.max(max, point.value);
    }
  }
  return Number.isFinite(min) && Number.isFinite(max) ? [min, max] : null;
}

/** The value at or before `time`: the series' last plotted point not after it. */
function valueAt(points: readonly NumerengLinePoint[], time: number): number | null {
  let value: number | null = null;
  for (const point of points) {
    if (point.date.getTime() > time) break;
    if (plottedValue(point)) value = point.value;
  }
  return value;
}

/**
 * Rebase each benchmark onto the primary series that starts first (from `from` on):
 * both start together and the benchmark takes that series' value there, so equal
 * returns sit at equal heights. Benchmark points before the shared start are dropped.
 */
export function indexBenchmarksToPrimary(
  plotted: readonly NumerengLineSeries[],
  from?: Date,
): readonly NumerengLineSeries[] {
  const after = from?.getTime() ?? Number.NEGATIVE_INFINITY;
  const firstTime = (item: NumerengLineSeries) =>
    item.points
      .find((point) => plottedValue(point) && point.date.getTime() >= after)
      ?.date.getTime();
  const anchor = plotted
    .filter((item) => !item.isBenchmark && (item.axis ?? 'primary') === 'primary')
    .map((item) => ({ item, time: firstTime(item) }))
    .filter(
      (entry): entry is { item: NumerengLineSeries; time: number } => entry.time !== undefined,
    )
    .sort((left, right) => left.time - right.time)[0];
  if (!anchor) return plotted;
  return plotted.map((item) => {
    if (!item.isBenchmark) return item;
    const own = firstTime(item);
    if (own === undefined) return { ...item, points: [] };
    const start = Math.max(own, anchor.time);
    const base = valueAt(item.points, start);
    const level = valueAt(anchor.item.points, start);
    if (base == null || level == null || base === 0) return { ...item, points: [] };
    return {
      ...item,
      points: item.points
        .filter((point) => point.date.getTime() >= start)
        .map((point) =>
          plottedValue(point) ? { ...point, value: (point.value * level) / base } : point,
        ),
    };
  });
}

/** The primary data range with headroom; ratio headroom on a log scale keeps it positive. */
export function paddedDomain(
  domain: readonly [number, number] | null,
  scale: 'linear' | 'log',
): readonly [number, number] | undefined {
  if (!domain) return undefined;
  const [min, max] = domain;
  if (scale === 'log') return [min / (1 + SHARED_DOMAIN_PAD), max * (1 + SHARED_DOMAIN_PAD)];
  const pad = (max - min) * SHARED_DOMAIN_PAD || Math.abs(max) * SHARED_DOMAIN_PAD || 1;
  return [min - pad, max + pad];
}
