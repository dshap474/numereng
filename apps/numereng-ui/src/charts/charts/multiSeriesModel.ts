/**
 * Package-owned multi-series chart model, formatting, downsampling, and lookup.
 *
 * USAGE:
 *   import { formatYAxis, lttb, findNearestPoint } from './multiSeriesModel';
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { extentOf } from '../../lib/extent';
import { parseLocalDay } from '../../lib/time-format';
import { chartPaletteColor } from '../theme/chartColor';
import type { NumerengInterpolation } from './interpolation';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type MultiSeriesAxis = 'left' | 'right' | 'tertiary';
export type MultiSeriesValueFormat =
  | 'basis-points'
  | 'number'
  | 'money'
  | 'money-exact'
  | 'money-millions'
  | 'percent'
  | 'percent-delta'
  | 'percent-points'
  | 'percentage-points'
  | 'rank'
  | 'rank-delta';

export interface MultiSeriesPoint {
  date: Date;
  value: number;
  /**
   * Optional segment flag for discontinuous areas (e.g. regime membership).
   * When set on series with `defined`, only points where active !== false paint.
   */
  active?: boolean;
}

export interface MultiSeriesNullablePoint extends Omit<MultiSeriesPoint, 'value'> {
  value: number | null;
}

export interface MultiSeriesSourcePoint {
  x: string | Date;
  y: number;
}

export interface MultiSeriesNullableSourcePoint extends Omit<MultiSeriesSourcePoint, 'y'> {
  y: number | null;
}

export interface MultiSeriesSourceSeries {
  metric: string;
  axis: MultiSeriesAxis;
  label: string;
  valueFormat?: MultiSeriesValueFormat;
  isBenchmark?: boolean;
  /** Plots on the series' own axis but stays out of the legend (a main-axis benchmark overlay). */
  hideFromLegend?: boolean;
  /** How this line joins its points; overrides the chart's `interpolation`. */
  interpolation?: NumerengInterpolation;
  points: readonly MultiSeriesSourcePoint[];
  /** Earlier observations used to initialize transforms but never plotted directly. */
  transformHistory?: readonly MultiSeriesSourcePoint[];
}

export interface MultiSeriesNullableSourceSeries
  extends Omit<MultiSeriesSourceSeries, 'points' | 'transformHistory'> {
  points: readonly MultiSeriesNullableSourcePoint[];
  transformHistory?: readonly MultiSeriesNullableSourcePoint[];
}

export interface MultiSeriesPlotSeries {
  metric: string;
  axis: MultiSeriesAxis;
  label: string;
  valueFormat?: MultiSeriesValueFormat;
  color: string;
  isBenchmark?: boolean;
  hideFromLegend?: boolean;
  interpolation?: NumerengInterpolation;
  opacity?: number;
  /** Draws as zero-based bars (a step-end area without a line) rather than a line. */
  bars?: boolean;
  points: MultiSeriesNullablePoint[];
  transformHistory?: MultiSeriesNullablePoint[];
}

export interface MultiSeriesOverlay {
  id: string;
  label: string;
  points: MultiSeriesPoint[];
}

// --------------------------------------------------------------------------- #
// Normalization and domains
// --------------------------------------------------------------------------- #

/**
 * Default series colours when the host passes no `metricColors`: the first plotted
 * series takes `primaryColor` (series 1, the brand gold) and each later one the next
 * palette slot, so an uncoloured chart never draws every line in the primary colour.
 * Benchmarks are skipped; they always use the semantic benchmark tone.
 */
export function paletteMetricColors(
  source: readonly Pick<MultiSeriesSourceSeries, 'metric' | 'isBenchmark'>[],
  primaryColor: string,
): Readonly<Record<string, string>> {
  const colors: Record<string, string> = {};
  let index = 0;
  for (const item of source) {
    if (item.isBenchmark || item.metric in colors) continue;
    colors[item.metric] = index === 0 ? primaryColor : chartPaletteColor(index);
    index += 1;
  }
  return colors;
}

export function parseMultiSeries(
  source: readonly (MultiSeriesSourceSeries | MultiSeriesNullableSourceSeries)[],
  colors: Readonly<Record<string, string>>,
  fallbackColor: string,
): MultiSeriesPlotSeries[] {
  const parsed: MultiSeriesPlotSeries[] = [];
  for (const item of source) {
    const points = parseSourcePoints(item.points);
    if (points.length === 0) continue;
    const transformHistory = parseSourcePoints(item.transformHistory ?? []);
    parsed.push({
      metric: item.metric,
      axis: item.axis,
      label: item.label,
      ...(item.valueFormat === undefined ? {} : { valueFormat: item.valueFormat }),
      color: colors[item.metric] ?? fallbackColor,
      ...(item.isBenchmark === undefined ? {} : { isBenchmark: item.isBenchmark }),
      ...(item.hideFromLegend === undefined ? {} : { hideFromLegend: item.hideFromLegend }),
      ...(item.interpolation === undefined ? {} : { interpolation: item.interpolation }),
      points,
      ...(transformHistory.length === 0 ? {} : { transformHistory }),
    });
  }
  return parsed;
}

export function parseSourcePoints(
  source: readonly MultiSeriesNullableSourcePoint[],
): MultiSeriesNullablePoint[] {
  const len = source.length;
  const points = new Array<MultiSeriesNullablePoint>(len);
  let count = 0;
  let prevTime = Number.NEGATIVE_INFINITY;
  let sorted = true;
  for (let i = 0; i < len; i += 1) {
    const sourcePoint = source[i] as MultiSeriesNullableSourcePoint;
    const rawY = sourcePoint.y;
    const value = rawY === null ? null : typeof rawY === 'number' ? rawY : Number(rawY);
    if (value !== null && !Number.isFinite(value)) continue;
    const date = parseSourceDate(sourcePoint.x);
    const time = date.getTime();
    if (Number.isNaN(time)) continue;
    if (time < prevTime) sorted = false;
    prevTime = time;
    points[count++] = { date, value };
  }
  if (count !== len) points.length = count;
  if (!sorted) points.sort((left, right) => left.date.getTime() - right.date.getTime());
  return points;
}

function parseSourceDate(value: string | Date): Date {
  if (value instanceof Date) return new Date(value.getTime());
  if (value.length === 10 && value.charCodeAt(4) === 45 && value.charCodeAt(7) === 45) {
    const parsed = parseLocalDay(value);
    if (!Number.isNaN(parsed.getTime())) return parsed;
  }
  return new Date(value);
}

export function collectDomainPoints(series: readonly MultiSeriesPlotSeries[]): MultiSeriesPoint[] {
  const seriesCount = series.length;
  if (seriesCount === 0) return [];
  // Fast path: series from parseMultiSeries are sorted and usually share aligned timestamps.
  const firstPoints = (series[0] as MultiSeriesPlotSeries).points;
  const firstLen = firstPoints.length;
  const points: MultiSeriesPoint[] = [];
  const times: number[] = [];
  let prev = Number.NEGATIVE_INFINITY;
  let fastOk = true;
  for (let i = 0; i < firstLen; i += 1) {
    const pt = firstPoints[i] as MultiSeriesNullablePoint;
    const t = pt.date.getTime();
    if (t < prev) {
      fastOk = false;
      break;
    }
    if (t !== prev) {
      times.push(t);
      points.push({ date: pt.date, value: 0 });
      prev = t;
    }
  }
  if (fastOk) {
    const extras: MultiSeriesPoint[] = [];
    let extraSet: Set<number> | null = null;
    for (let s = 1; s < seriesCount && fastOk; s += 1) {
      const pts = (series[s] as MultiSeriesPlotSeries).points;
      const baseLen = times.length;
      let cursor = 0;
      let sPrev = Number.NEGATIVE_INFINITY;
      for (let i = 0; i < pts.length; i += 1) {
        const pt = pts[i] as MultiSeriesNullablePoint;
        const t = pt.date.getTime();
        if (t < sPrev) {
          fastOk = false;
          break;
        }
        sPrev = t;
        while (cursor < baseLen && (times[cursor] as number) < t) cursor += 1;
        if (cursor < baseLen && times[cursor] === t) continue;
        extraSet ??= new Set<number>();
        if (!extraSet.has(t)) {
          extraSet.add(t);
          extras.push({ date: pt.date, value: 0 });
        }
      }
    }
    if (fastOk) {
      if (extras.length === 0) return points;
      for (let i = 0; i < extras.length; i += 1) points.push(extras[i] as MultiSeriesPoint);
      points.sort((left, right) => left.date.getTime() - right.date.getTime());
      return points;
    }
  }

  // Fallback for unsorted inputs.
  const seen = new Set<number>();
  const fallback: MultiSeriesPoint[] = [];
  for (let s = 0; s < seriesCount; s += 1) {
    const itemPoints = (series[s] as MultiSeriesPlotSeries).points;
    for (let i = 0; i < itemPoints.length; i += 1) {
      const point = itemPoints[i] as MultiSeriesNullablePoint;
      const time = point.date.getTime();
      if (seen.has(time)) continue;
      seen.add(time);
      fallback.push({ date: point.date, value: 0 });
    }
  }
  return fallback.sort((left, right) => left.date.getTime() - right.date.getTime());
}

/** `[min, max]` of the finite-or-infinite values (NaN skipped); `[Infinity, -Infinity]` when none. */
export function extent(values: readonly number[]): [number, number] {
  const range = extentOf(values);
  return range ? [range.min, range.max] : [Infinity, -Infinity];
}

function paddedFromBounds(min: number, max: number): [number, number] {
  if (min === max) {
    const padding = Math.abs(min || 1) * 0.08;
    return [min - padding, max + padding];
  }
  const padding = (max - min) * 0.08;
  return [min - padding, max + padding];
}

export function paddedDomain(values: readonly number[]): [number, number] {
  if (values.length === 0) return [0, 1];
  const [min, max] = extent(values);
  return paddedFromBounds(min, max);
}

export function axisDomain(
  series: readonly MultiSeriesPlotSeries[],
  axis: MultiSeriesAxis,
  format: MultiSeriesValueFormat = 'number',
): [number, number] {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let found = false;
  for (let s = 0; s < series.length; s += 1) {
    const item = series[s] as MultiSeriesPlotSeries;
    if (item.isBenchmark || item.axis !== axis) continue;
    const pts = item.points;
    for (let i = 0; i < pts.length; i += 1) {
      const val = (pts[i] as MultiSeriesNullablePoint).value;
      if (val === null || Number.isNaN(val)) continue;
      found = true;
      if (val < min) min = val;
      if (val > max) max = val;
    }
  }
  if (format === 'rank') {
    if (!found) return [1, 2];
    return [1, Math.max(2, Math.ceil(max))];
  }
  if (format === 'rank-delta') {
    if (!found) return [-1, 1];
    const magnitude = Math.max(1, Math.ceil(Math.max(Math.abs(min), Math.abs(max))));
    return [-magnitude, magnitude];
  }
  if (!found) return [0, 1];
  return paddedFromBounds(min, max);
}

/** Value axis a hover dot is measured against: the plotted domain, its scale, and direction. */
export interface MultiSeriesValueAxis {
  domain: readonly [number, number];
  scale: 'linear' | 'log';
  inverse: boolean;
}

/**
 * Vertical pixel of `value` on a value axis spanning `innerHeight` below `marginTop`,
 * or null when the value falls outside the axis or cannot be placed on it.
 */
export function valueToPlotY(
  value: number,
  axis: MultiSeriesValueAxis,
  marginTop: number,
  innerHeight: number,
): number | null {
  const [min, max] = axis.domain;
  if (axis.scale === 'log') {
    if (!(value > 0 && min > 0 && max > 0)) return null;
    const minL = Math.log10(min);
    const ratio = (Math.log10(value) - minL) / (Math.log10(max) - minL);
    if (!Number.isFinite(ratio) || ratio < -1e-9 || ratio > 1 + 1e-9) return null;
    return marginTop + (axis.inverse ? ratio : 1 - ratio) * innerHeight;
  }
  const ratio = (value - min) / (max - min);
  if (!Number.isFinite(ratio) || ratio < -1e-9 || ratio > 1 + 1e-9) return null;
  return marginTop + (axis.inverse ? ratio : 1 - ratio) * innerHeight;
}

/** Multiplicatively padded positive domain for a log-scaled axis; non-positive values are dropped. */
export function logAxisDomain(
  series: readonly MultiSeriesPlotSeries[],
  axis: MultiSeriesAxis,
): [number, number] {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let found = false;
  for (let s = 0; s < series.length; s += 1) {
    const item = series[s] as MultiSeriesPlotSeries;
    if (item.isBenchmark || item.axis !== axis) continue;
    const pts = item.points;
    for (let i = 0; i < pts.length; i += 1) {
      const val = (pts[i] as MultiSeriesNullablePoint).value;
      if (val === null || !(val > 0)) continue;
      found = true;
      if (val < min) min = val;
      if (val > max) max = val;
    }
  }
  if (!found) return [1, 10];
  return [min / 1.05, max * 1.05];
}

export function dateDomain(
  points: readonly MultiSeriesPoint[],
  selected?: readonly [Date, Date],
): [Date, Date] {
  if (selected) return [selected[0], selected[1]];
  const len = points.length;
  if (len === 0) {
    const now = new Date();
    return [now, new Date(now.getTime() + DAY_MS)];
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < len; i += 1) {
    const time = (points[i] as MultiSeriesPoint).date.getTime();
    if (Number.isNaN(time)) continue;
    if (time < min) min = time;
    if (time > max) max = time;
  }
  if (min === max) return [new Date(min - DAY_MS), new Date(max + DAY_MS)];
  return [new Date(min), new Date(max)];
}

const DAY_MS = 24 * 60 * 60 * 1000;

// `toLocaleString` builds a formatter per call; tooltips format every row on every frame.
const TWO_DECIMALS = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const SIX_SIGNIFICANT = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 6 });
const WHOLE = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const ONE_DECIMAL = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const USD_EXACT = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' });

export function formatYAxis(value: number, format: MultiSeriesValueFormat = 'number'): string {
  if (format === 'money-exact') return USD_EXACT.format(value);
  if (format === 'rank' || format === 'rank-delta') return formatRank(value);
  if (format === 'basis-points') return `${formatYAxis(value, 'number')} bp`;

  if (
    format === 'percent' ||
    format === 'percent-delta' ||
    format === 'percent-points' ||
    format === 'percentage-points'
  ) {
    const percentage = format === 'percent-points' ? value : value * 100;
    const displayed = format === 'percentage-points' ? value : percentage;
    const absolutePercentage = Math.abs(displayed);
    const formatted =
      absolutePercentage >= 100
        ? displayed.toFixed(0)
        : absolutePercentage >= 1
          ? displayed.toFixed(2)
          : displayed.toPrecision(3);
    return `${trimZeros(formatted)}${format === 'percentage-points' ? ' pp' : '%'}`;
  }

  const normalizedValue = format === 'money-millions' ? value * 1_000_000 : value;
  const absolute = Math.abs(normalizedValue);
  const isMoney = format === 'money' || format === 'money-millions';
  const displayed = isMoney ? absolute : normalizedValue;
  const prefix = isMoney ? `${normalizedValue < 0 ? '-' : ''}$` : '';
  if (absolute >= 1_000_000_000)
    return `${prefix}${trimZeros((displayed / 1_000_000_000).toFixed(2))}B`;
  if (absolute >= 1_000_000) return `${prefix}${trimZeros((displayed / 1_000_000).toFixed(2))}M`;
  if (absolute >= 1_000) return `${prefix}${trimZeros((displayed / 1_000).toFixed(1))}K`;
  if (absolute >= 1) return `${prefix}${trimZeros(displayed.toFixed(2))}`;
  return `${prefix}${trimZeros(displayed.toPrecision(3))}`;
}

/**
 * Drops trailing fractional zeros ("1.50K" -> "1.5K", "100.00" -> "100"). Axis ticks
 * sit on round values, so padded zeros only widen the gutter and make `100.00` and
 * `1.0K` read as different precisions on one axis; tooltips keep their fixed digits.
 */
function trimZeros(text: string): string {
  const dot = text.indexOf('.');
  if (dot < 0) return text;
  const exp = text.indexOf('e', dot + 1);
  let end = exp < 0 ? text.length - 1 : exp - 1;
  while (end > dot && text.charCodeAt(end) === 48) end -= 1;
  const cut = end === dot ? dot : end + 1;
  if (exp < 0) return cut === text.length ? text : text.slice(0, cut);
  return text.slice(0, cut) + text.slice(exp);
}

export function formatTooltipValue(
  value: number,
  format: MultiSeriesValueFormat = 'number',
): string {
  if (format === 'money-exact') return formatYAxis(value, format);
  if (format === 'rank' || format === 'rank-delta') return formatRank(value);
  if (format === 'basis-points') return `${formatTooltipValue(value, 'number')} bp`;

  if (
    format === 'percent' ||
    format === 'percent-delta' ||
    format === 'percent-points' ||
    format === 'percentage-points'
  ) {
    const percentage = format === 'percent-points' ? value : value * 100;
    const displayed = format === 'percentage-points' ? value : percentage;
    const absolutePercentage = Math.abs(displayed);
    const formatted =
      absolutePercentage >= 1000
        ? TWO_DECIMALS.format(displayed)
        : absolutePercentage >= 1
          ? displayed.toFixed(4)
          : displayed.toPrecision(4);
    return `${formatted}${format === 'percentage-points' ? ' pp' : '%'}`;
  }

  const normalizedValue = format === 'money-millions' ? value * 1_000_000 : value;
  const absolute = Math.abs(normalizedValue);
  const isMoney = format === 'money' || format === 'money-millions';
  const displayed = isMoney ? absolute : normalizedValue;
  // Six significant digits keep neighbouring tooltip rows at one precision: 1,063.37
  // above 1,000 and 383.455 below it, instead of 383.4545 beside 1,063.37.
  const formatted =
    absolute >= 1000
      ? TWO_DECIMALS.format(displayed)
      : absolute >= 1
        ? SIX_SIGNIFICANT.format(displayed)
        : displayed.toPrecision(4);
  return isMoney ? `${normalizedValue < 0 ? '-' : ''}$${formatted}` : formatted;
}

function formatRank(value: number): string {
  return (Number.isInteger(value) ? WHOLE : ONE_DECIMAL).format(value);
}

export { formatDateTick, formatTimeTick, formatTooltipDate } from './timeAxisFormat';

export function upperBound<T extends { date: Date }>(points: readonly T[], target: number): number {
  let lo = 0;
  let hi = points.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    const point = points[mid];
    if (!point) break;
    if (point.date.getTime() <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

const LTTB_SCRATCH_MAX = 131_072;
let lttbTimesScratch = new Float64Array(0);
let lttbValuesScratch = new Float64Array(0);

/**
 * Largest-Triangle-Three-Buckets downsampling for a time-ordered line series. Reduces a dense
 * series to `threshold` points while preserving visual shape (peaks/valleys/inflections), so a
 * ~1900-point line renders as ~1 point per pixel with no perceptible loss. Returns the input
 * unchanged when it already has `threshold` points or fewer (so sparse charts are untouched).
 * Points are assumed sorted ascending by date (the callers order server-side by time).
 */
export function lttb(points: MultiSeriesPoint[], threshold: number): MultiSeriesPoint[];
export function lttb(
  points: MultiSeriesNullablePoint[],
  threshold: number,
): MultiSeriesNullablePoint[];
export function lttb(
  points: MultiSeriesNullablePoint[],
  threshold: number,
): MultiSeriesNullablePoint[] {
  const n = points.length;
  if (threshold >= n || threshold < 3) return points;
  const first = points[0];
  const last = points[n - 1];
  if (!first || !last) return points;

  let times: Float64Array;
  let values: Float64Array;
  if (n <= LTTB_SCRATCH_MAX) {
    if (lttbTimesScratch.length < n) {
      const cap = Math.min(LTTB_SCRATCH_MAX, Math.max(4096, n * 2));
      lttbTimesScratch = new Float64Array(cap);
      lttbValuesScratch = new Float64Array(cap);
    }
    times = lttbTimesScratch;
    values = lttbValuesScratch;
  } else {
    times = new Float64Array(n);
    values = new Float64Array(n);
  }
  for (let i = 0; i < n; i += 1) {
    const point = points[i] as MultiSeriesNullablePoint;
    const val = point.value;
    if (val === null) return points;
    times[i] = point.date.getTime();
    values[i] = val;
  }

  const sampled = new Array<MultiSeriesNullablePoint>(threshold);
  sampled[0] = first;
  const bucketSize = (n - 2) / (threshold - 2);
  let a = 0;
  let rangeStart = 1;
  let rangeEnd = Math.floor(bucketSize) + 1;

  for (let i = 0; i < threshold - 2; i += 1) {
    const avgStart = rangeEnd;
    let avgEnd = Math.floor((i + 2) * bucketSize) + 1;
    if (avgEnd > n) avgEnd = n;
    const avgLen = avgEnd - avgStart || 1;
    let avgX = 0;
    let avgY = 0;
    for (let j = avgStart; j < avgEnd; j += 1) {
      avgX += times[j] as number;
      avgY += values[j] as number;
    }
    avgX /= avgLen;
    avgY /= avgLen;

    const aX = times[a] as number;
    const aY = values[a] as number;
    const dxA = aX - avgX;
    const dyA = avgY - aY;
    let maxArea2 = -1;
    let nextA = rangeStart;
    for (let j = rangeStart; j < rangeEnd; j += 1) {
      const area2 = Math.abs(
        dxA * ((values[j] as number) - aY) - (aX - (times[j] as number)) * dyA,
      );
      if (area2 > maxArea2) {
        maxArea2 = area2;
        nextA = j;
      }
    }
    sampled[i + 1] = points[nextA] as MultiSeriesNullablePoint;
    a = nextA;
    rangeStart = avgStart;
    rangeEnd = avgEnd;
  }

  sampled[threshold - 1] = last;
  return sampled;
}

export function findNearestPoint(
  points: readonly MultiSeriesPoint[],
  targetDate: Date,
  maxDistanceMs?: number,
): MultiSeriesPoint | null;
export function findNearestPoint(
  points: readonly MultiSeriesNullablePoint[],
  targetDate: Date,
  maxDistanceMs?: number,
): MultiSeriesNullablePoint | null;
export function findNearestPoint(
  points: readonly MultiSeriesNullablePoint[],
  targetDate: Date,
  maxDistanceMs = Number.POSITIVE_INFINITY,
): MultiSeriesNullablePoint | null {
  if (points.length === 0) return null;
  const target = targetDate.getTime();
  const index = upperBound(points, target);
  const prev = points[index - 1];
  const next = points[index];
  const nearest = !prev
    ? (next ?? null)
    : !next
      ? prev
      : Math.abs(next.date.getTime() - target) < Math.abs(target - prev.date.getTime())
        ? next
        : prev;
  if (!nearest || Math.abs(nearest.date.getTime() - target) > maxDistanceMs) return null;
  return nearest;
}
