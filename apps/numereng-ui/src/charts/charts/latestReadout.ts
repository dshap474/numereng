/**
 * The latest reading of a series and where it sits in its own recent history: the newest
 * finite value and its percentile rank among the values of the trailing lookback window.
 *
 * USAGE:
 *   const readout = latestReadout(points);          // 3-year lookback
 *   readout?.percentile;                            // 0–100
 *   formatPercentile(readout.percentile);           // "92nd pct"
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { MultiSeriesNullablePoint } from './multiSeriesModel';

// --------------------------------------------------------------------------- #
// Readout
// --------------------------------------------------------------------------- #

const DAY_MS = 86_400_000;
/** Three years: long enough to span a cycle's regimes, short enough to stay current. */
export const READOUT_LOOKBACK_DAYS = 1095;

export interface LatestReadout {
  date: Date;
  value: number;
  /** Share of the lookback window's values at or below the latest one, 0–100. */
  percentile: number;
}

/** The newest finite value and its percentile over the trailing lookback; null when empty. */
export function latestReadout(
  points: readonly MultiSeriesNullablePoint[],
  lookbackDays = READOUT_LOOKBACK_DAYS,
): LatestReadout | null {
  let last: { date: Date; value: number } | null = null;
  for (let index = points.length - 1; index >= 0; index -= 1) {
    const point = points[index] as MultiSeriesNullablePoint;
    if (point.value !== null && Number.isFinite(point.value)) {
      last = { date: point.date, value: point.value };
      break;
    }
  }
  if (!last) return null;
  const start = last.date.getTime() - lookbackDays * DAY_MS;
  let count = 0;
  let atOrBelow = 0;
  for (const point of points) {
    const value = point.value;
    if (value === null || !Number.isFinite(value) || point.date.getTime() < start) continue;
    count += 1;
    if (value <= last.value) atOrBelow += 1;
  }
  return { ...last, percentile: count > 0 ? (100 * atOrBelow) / count : 100 };
}

/** "1st pct", "92nd pct", "100th pct". */
export function formatPercentile(percentile: number): string {
  const rounded = Math.round(percentile);
  const tens = rounded % 100;
  const suffix =
    tens >= 11 && tens <= 13
      ? 'th'
      : rounded % 10 === 1
        ? 'st'
        : rounded % 10 === 2
          ? 'nd'
          : rounded % 10 === 3
            ? 'rd'
            : 'th';
  return `${rounded}${suffix} pct`;
}
