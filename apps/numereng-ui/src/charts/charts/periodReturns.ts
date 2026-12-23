/**
 * Calendar-bucketed returns of a value series (an equity curve) and the bar geometry that
 * draws them on a time axis. Each bucket's return chains from the previous bucket's last
 * value, so compounding the buckets gives the series' total return. Buckets follow the
 * points' local calendar; weeks start on Monday. Pure; no DOM, no GPU.
 *
 * USAGE:
 *   const buckets = periodReturns(points, 'week');      // [{ start, end, value: 0.031 }, …]
 *   const bars = periodReturnBars(buckets);             // { up, down } step points for LineChart
 *   const bucket = bucketAt(buckets, hoveredDate);      // the bucket holding a date
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { NumerengPoint } from '../types/contracts';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type NumerengReturnPeriod = 'day' | 'week' | 'month' | 'quarter' | 'year';

/** One calendar bucket: [start, end) and its return as a fraction (0.02 = +2%). */
export interface NumerengPeriodReturn {
  start: Date;
  end: Date;
  value: number;
}

/** Positive and negative bars as step-end points (bar top, then back to zero). */
export interface NumerengPeriodReturnBars {
  up: NumerengPoint[];
  down: NumerengPoint[];
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

export const NUMERENG_RETURN_PERIOD_LABELS: Readonly<Record<NumerengReturnPeriod, string>> = {
  day: 'Daily',
  week: 'Weekly',
  month: 'Monthly',
  quarter: 'Quarterly',
  year: 'Yearly',
};

/** Share of a bucket's width its bar fills; the rest is the gap before the next bar. */
const BAR_FILL = 0.8;

// --------------------------------------------------------------------------- #
// Calendar buckets
// --------------------------------------------------------------------------- #

function bucketStart(date: Date, period: NumerengReturnPeriod): Date {
  const year = date.getFullYear();
  const month = date.getMonth();
  const day = date.getDate();
  switch (period) {
    case 'day':
      return new Date(year, month, day);
    case 'week':
      // getDay: Sunday 0 … Saturday 6; step back to Monday.
      return new Date(year, month, day - ((date.getDay() + 6) % 7));
    case 'month':
      return new Date(year, month, 1);
    case 'quarter':
      return new Date(year, month - (month % 3), 1);
    default:
      return new Date(year, 0, 1);
  }
}

function bucketEnd(start: Date, period: NumerengReturnPeriod): Date {
  const year = start.getFullYear();
  const month = start.getMonth();
  const day = start.getDate();
  switch (period) {
    case 'day':
      return new Date(year, month, day + 1);
    case 'week':
      return new Date(year, month, day + 7);
    case 'month':
      return new Date(year, month + 1, 1);
    case 'quarter':
      return new Date(year, month + 3, 1);
    default:
      return new Date(year + 1, 0, 1);
  }
}

// --------------------------------------------------------------------------- #
// Returns
// --------------------------------------------------------------------------- #

/**
 * Chronological values -> one return per calendar bucket holding an observation. The first
 * bucket chains from the first value; buckets without observations are skipped and the
 * next one chains across them.
 */
export function periodReturns(
  points: readonly NumerengPoint[],
  period: NumerengReturnPeriod,
): NumerengPeriodReturn[] {
  const out: NumerengPeriodReturn[] = [];
  let anchor: number | null = null;
  // A point inside the open bucket's [start, end) joins it without building a Date, so the
  // calendar math runs once per bucket rather than once per point.
  let current: { start: Date; end: Date; startMs: number; endMs: number; last: number } | null =
    null;
  const close = () => {
    if (!current || anchor === null || anchor <= 0) return;
    out.push({ start: current.start, end: current.end, value: current.last / anchor - 1 });
  };
  for (const point of points) {
    const value = point.value;
    if (value === null || !Number.isFinite(value)) continue;
    const time = point.date.getTime();
    if (current && time >= current.startMs && time < current.endMs) {
      current.last = value;
      continue;
    }
    const start = bucketStart(point.date, period);
    if (current && current.startMs === start.getTime()) {
      current.last = value;
      continue;
    }
    if (current) {
      close();
      anchor = current.last;
    } else {
      anchor = value;
    }
    const end = bucketEnd(start, period);
    current = { start, end, startMs: start.getTime(), endMs: end.getTime(), last: value };
  }
  close();
  return out;
}

/** The bucket holding `date`, by binary search over chronological buckets. */
export function bucketAt(
  buckets: readonly NumerengPeriodReturn[],
  date: Date,
): NumerengPeriodReturn | undefined {
  const time = date.getTime();
  let low = 0;
  let high = buckets.length - 1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    const bucket = buckets[middle] as NumerengPeriodReturn;
    if (time < bucket.start.getTime()) high = middle - 1;
    else if (time >= bucket.end.getTime()) low = middle + 1;
    else return bucket;
  }
  return undefined;
}

/**
 * Bars as two step-end series filled to zero: each bucket holds its return from its start
 * for BAR_FILL of its width, then drops to zero until the next bucket. Positive returns go
 * to `up`, negative to `down`; the other series sits at zero there.
 */
export function periodReturnBars(
  buckets: readonly NumerengPeriodReturn[],
): NumerengPeriodReturnBars {
  const up: NumerengPoint[] = [];
  const down: NumerengPoint[] = [];
  for (const bucket of buckets) {
    const start = bucket.start.getTime();
    const gap = new Date(start + (bucket.end.getTime() - start) * BAR_FILL);
    up.push({ date: bucket.start, value: Math.max(bucket.value, 0) }, { date: gap, value: 0 });
    down.push({ date: bucket.start, value: Math.min(bucket.value, 0) }, { date: gap, value: 0 });
  }
  return { up, down };
}
