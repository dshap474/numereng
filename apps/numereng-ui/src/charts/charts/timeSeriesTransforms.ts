/**
 * Package-owned trailing Z-score and EMA transforms for time-series charts.
 *
 * USAGE:
 *   const transformed = applyTimeSeriesTransforms(series, { zScore: 30, ema: 90 });
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type {
  MultiSeriesNullablePoint,
  MultiSeriesPlotSeries,
  MultiSeriesPoint,
  MultiSeriesValueFormat,
} from './multiSeriesModel';

// --------------------------------------------------------------------------- #
// Public contract
// --------------------------------------------------------------------------- #

/** Every window a chart may offer; charts opt into the longer ones explicitly. */
export const CHART_TRANSFORM_WINDOWS = [30, 90, 180, 365, 730, 1095] as const;
export const CHART_Z_SCORE_WINDOWS = [30, 90, 180, 365] as const;
export const CHART_EMA_WINDOWS = [30, 90] as const;

export type ChartTransformWindow = (typeof CHART_TRANSFORM_WINDOWS)[number];

export interface ChartTransformControls {
  readonly zScore?: boolean | readonly ChartTransformWindow[];
  readonly ema?: boolean | readonly ChartTransformWindow[];
}

export interface ChartTransformState {
  readonly zScore: ChartTransformWindow | null;
  readonly ema: ChartTransformWindow | null;
}

export const DEFAULT_CHART_TRANSFORM_STATE: ChartTransformState = {
  zScore: null,
  ema: null,
};

export function resolveChartTransformWindows(
  control: boolean | readonly ChartTransformWindow[] | undefined,
  defaults: readonly ChartTransformWindow[],
): readonly ChartTransformWindow[] {
  if (Array.isArray(control)) return control;
  return control ? defaults : [];
}

// --------------------------------------------------------------------------- #
// Point transforms
// --------------------------------------------------------------------------- #

const DAY_MS = 24 * 60 * 60 * 1000;

export function trailingZScore(
  points: readonly MultiSeriesNullablePoint[],
  windowDays: number,
): MultiSeriesPoint[] {
  if (!Number.isInteger(windowDays) || windowDays < 1) return [];
  const total = points.length;
  if (total === 0) return [];
  const times = new Float64Array(total);
  const values = new Float64Array(total);
  const kept = new Array<MultiSeriesNullablePoint>(total);
  let n = 0;
  for (let i = 0; i < total; i += 1) {
    const point = points[i] as MultiSeriesNullablePoint;
    if (point.value === null) continue;
    times[n] = point.date.getTime();
    values[n] = point.value;
    kept[n] = point;
    n += 1;
  }
  if (n === 0) return [];

  const firstTime = times[0] as number;
  const windowMs = windowDays * DAY_MS;
  let count = 0;
  let mean = 0;
  let squaredDeviation = 0;
  const transformed: MultiSeriesPoint[] = [];
  let startIndex = 0;

  for (let i = 0; i < n; i += 1) {
    const val = values[i] as number;
    const t = times[i] as number;
    count += 1;
    const delta = val - mean;
    mean += delta / count;
    squaredDeviation += delta * (val - mean);

    const cutoff = t - windowMs;
    while (startIndex < n && (times[startIndex] as number) <= cutoff) {
      const oldestVal = values[startIndex] as number;
      if (count <= 1) {
        count = 0;
        mean = 0;
        squaredDeviation = 0;
      } else {
        const nextCount = count - 1;
        const nextMean = (count * mean - oldestVal) / nextCount;
        squaredDeviation = Math.max(
          0,
          squaredDeviation - (oldestVal - mean) * (oldestVal - nextMean),
        );
        count = nextCount;
        mean = nextMean;
      }
      startIndex += 1;
    }

    if (t - firstTime < windowMs || count < 2) continue;
    const deviation = Math.sqrt(squaredDeviation / count);
    const value = deviation === 0 ? 0 : (val - mean) / deviation;
    transformed.push({ ...(kept[i] as MultiSeriesNullablePoint), value });
  }
  return transformed;
}

export function exponentialMovingAverage(
  points: readonly MultiSeriesNullablePoint[],
  windowDays: number,
  displayFrom?: Date,
): MultiSeriesPoint[] {
  if (!Number.isInteger(windowDays) || windowDays < 1) return [];
  const total = points.length;
  if (total === 0) return [];
  const times = new Float64Array(total);
  const values = new Float64Array(total);
  const kept = new Array<MultiSeriesNullablePoint>(total);
  let n = 0;
  for (let i = 0; i < total; i += 1) {
    const point = points[i] as MultiSeriesNullablePoint;
    if (point.value === null) continue;
    times[n] = point.date.getTime();
    values[n] = point.value;
    kept[n] = point;
    n += 1;
  }
  if (n === 0) return [];

  const firstTime = times[0] as number;
  const windowMs = windowDays * DAY_MS;
  let fullWindowSeedIndex = -1;
  for (let i = 0; i < n; i += 1) {
    if ((times[i] as number) - firstTime >= windowMs) {
      fullWindowSeedIndex = i;
      break;
    }
  }
  const displayTime = displayFrom?.getTime();
  let displayIndex = -1;
  if (displayTime !== undefined) {
    for (let i = 0; i < n; i += 1) {
      if ((times[i] as number) >= displayTime) {
        displayIndex = i;
        break;
      }
    }
  }
  const seedIndex =
    displayIndex >= 0 && (fullWindowSeedIndex < 0 || displayIndex < fullWindowSeedIndex)
      ? displayIndex
      : fullWindowSeedIndex;
  if (seedIndex < 0 || seedIndex >= n) return [];

  let previousTime = times[seedIndex] as number;
  const seedCutoff = previousTime - windowMs;
  let seedSum = 0;
  let seedCount = 0;
  for (let i = 0; i <= seedIndex; i += 1) {
    if ((times[i] as number) > seedCutoff) {
      seedSum += values[i] as number;
      seedCount += 1;
    }
  }
  let previous = seedSum / seedCount;
  const dailyRetention = 1 - 2 / (windowDays + 1);
  const transformed: MultiSeriesPoint[] = [];
  if (displayTime === undefined || previousTime >= displayTime) {
    transformed.push({ ...(kept[seedIndex] as MultiSeriesNullablePoint), value: previous });
  }

  for (let i = seedIndex + 1; i < n; i += 1) {
    const t = times[i] as number;
    const elapsedMs = t - previousTime;
    const retention =
      elapsedMs === DAY_MS
        ? dailyRetention
        : elapsedMs <= 0
          ? 1
          : dailyRetention ** (elapsedMs / DAY_MS);
    previous = (1 - retention) * (values[i] as number) + retention * previous;
    previousTime = t;
    if (displayTime === undefined || t >= displayTime) {
      transformed.push({ ...(kept[i] as MultiSeriesNullablePoint), value: previous });
    }
  }
  return transformed;
}

// --------------------------------------------------------------------------- #
// Series transforms
// --------------------------------------------------------------------------- #

export function applyTimeSeriesTransforms(
  series: readonly MultiSeriesPlotSeries[],
  state: ChartTransformState,
): readonly MultiSeriesPlotSeries[] {
  if (state.zScore == null && state.ema == null) return series;
  return series.map((item) => {
    if (item.isBenchmark) return item;
    const transformHistory = mergeTransformHistory(item.transformHistory, item.points);
    const displayFrom = item.transformHistory === undefined ? undefined : item.points[0]?.date;
    const normalized =
      state.zScore == null ? transformHistory : trailingZScore(transformHistory, state.zScore);
    const transformed =
      state.ema == null ? normalized : exponentialMovingAverage(normalized, state.ema, displayFrom);
    let points: MultiSeriesNullablePoint[];
    if (displayFrom === undefined || state.ema != null) {
      points = transformed as MultiSeriesNullablePoint[];
    } else {
      const displayTime = displayFrom.getTime();
      points = [];
      for (let i = 0; i < transformed.length; i += 1) {
        const pt = transformed[i] as MultiSeriesNullablePoint;
        if (pt.date.getTime() >= displayTime) points.push(pt);
      }
    }
    return { ...item, points };
  });
}

function isSortedByTime(points: readonly MultiSeriesNullablePoint[]): boolean {
  let prev = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < points.length; i += 1) {
    const t = (points[i] as MultiSeriesNullablePoint).date.getTime();
    if (t < prev) return false;
    prev = t;
  }
  return true;
}

function mergeTransformHistory(
  history: readonly MultiSeriesNullablePoint[] | undefined,
  points: readonly MultiSeriesNullablePoint[],
): readonly MultiSeriesNullablePoint[] {
  if (history === undefined || history.length === 0) return points;
  if (points.length === 0) return history;
  if (isSortedByTime(history) && isSortedByTime(points)) {
    const merged: MultiSeriesNullablePoint[] = [];
    let i = 0;
    let j = 0;
    const hLen = history.length;
    const pLen = points.length;
    while (i < hLen && j < pLen) {
      const hp = history[i] as MultiSeriesNullablePoint;
      const pp = points[j] as MultiSeriesNullablePoint;
      const ht = hp.date.getTime();
      const pt = pp.date.getTime();
      if (ht < pt) {
        if (
          merged.length === 0 ||
          (merged[merged.length - 1] as MultiSeriesNullablePoint).date.getTime() !== ht
        ) {
          merged.push(hp);
        } else {
          merged[merged.length - 1] = hp;
        }
        i += 1;
      } else if (pt < ht) {
        if (
          merged.length === 0 ||
          (merged[merged.length - 1] as MultiSeriesNullablePoint).date.getTime() !== pt
        ) {
          merged.push(pp);
        } else {
          merged[merged.length - 1] = pp;
        }
        j += 1;
      } else {
        // Equal timestamp: `points` overrides `history`, matching Map insertion order.
        if (
          merged.length === 0 ||
          (merged[merged.length - 1] as MultiSeriesNullablePoint).date.getTime() !== pt
        ) {
          merged.push(pp);
        } else {
          merged[merged.length - 1] = pp;
        }
        i += 1;
        j += 1;
      }
    }
    while (i < hLen) {
      const hp = history[i] as MultiSeriesNullablePoint;
      const ht = hp.date.getTime();
      if (
        merged.length === 0 ||
        (merged[merged.length - 1] as MultiSeriesNullablePoint).date.getTime() !== ht
      ) {
        merged.push(hp);
      } else {
        merged[merged.length - 1] = hp;
      }
      i += 1;
    }
    while (j < pLen) {
      const pp = points[j] as MultiSeriesNullablePoint;
      const pt = pp.date.getTime();
      if (
        merged.length === 0 ||
        (merged[merged.length - 1] as MultiSeriesNullablePoint).date.getTime() !== pt
      ) {
        merged.push(pp);
      } else {
        merged[merged.length - 1] = pp;
      }
      j += 1;
    }
    return merged;
  }
  const byTime = new Map<number, MultiSeriesNullablePoint>();
  for (const point of history) byTime.set(point.date.getTime(), point);
  for (const point of points) byTime.set(point.date.getTime(), point);
  return [...byTime.values()].sort((left, right) => left.date.getTime() - right.date.getTime());
}

export function transformedValueFormat(
  valueFormat: MultiSeriesValueFormat,
  state: ChartTransformState,
): MultiSeriesValueFormat {
  return state.zScore == null ? valueFormat : 'number';
}
