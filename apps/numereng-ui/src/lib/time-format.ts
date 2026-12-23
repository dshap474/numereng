/**
 * The one date grammar: day-month-year with short English month names
 * (`26 Mar 2021 14:05`), the order chart axes already render. Time zone is chosen
 * per surface (tables UTC, chart tooltips local), so no displayed instant moves.
 * Also the compact labels around it: ISO calendar days, short local date-times,
 * and elapsed durations.
 *
 * USAGE:
 *   import { formatTimestamp } from 'numereng-ui';
 *   formatTimestamp(Date.UTC(2021, 2, 26, 14, 5));            // '26 Mar 2021 14:05'
 *   formatTimestamp('2021-03-26', { precision: 'date' });       // '26 Mar 2021'
 *   formatTimestamp(Date.now(), { timeZone: 'local', precision: 'second' });
 *   formatIsoDay('2021-03-26T14:05:00Z');                       // '2021-03-26'
 *   formatShortDateTime('2021-03-26T14:05:00Z');                // 'Mar 26, 2:05 PM' (local)
 *   formatDuration(3660);                                       // '1h 1m'
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { EMPTY } from './number-format';

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

export const MONTH_LABELS = [
  'Jan',
  'Feb',
  'Mar',
  'Apr',
  'May',
  'Jun',
  'Jul',
  'Aug',
  'Sep',
  'Oct',
  'Nov',
  'Dec',
] as const;

export const WEEKDAY_LABELS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'] as const;

/** Rendered for a value that does not parse to a finite instant: the shared `EMPTY` glyph. */
export const INVALID_TIMESTAMP = EMPTY;

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

/** `time` is the clock alone (`HH:MM:SS`), for feeds where the day is already known. */
export type TimestampPrecision = 'date' | 'minute' | 'second' | 'time';
export type TimestampTimeZone = 'utc' | 'local';
export type TimestampInput = number | string | Date;

/** Largest unit `formatDuration` rolls up to. */
export type DurationLargestUnit = 'h' | 'm';

export interface FormatDurationOptions {
  /** Default `'h'` (`1h 1m`); `'m'` keeps minutes past the hour (`61m 0s`). */
  largestUnit?: DurationLargestUnit | undefined;
  /** Label for a duration under one second; `null` floors it to whole seconds. Default `'<1s'`. */
  belowOneSecond?: string | null | undefined;
}

export interface FormatTimestampOptions {
  /** Default `'minute'`. */
  precision?: TimestampPrecision | undefined;
  /** Default `'utc'`. */
  timeZone?: TimestampTimeZone | undefined;
}

// --------------------------------------------------------------------------- #
// Helpers
// --------------------------------------------------------------------------- #

const pad2 = (value: number) => (value >= 0 && value < 10 ? `0${value}` : `${value}`);

const LOCAL_DAY_CACHE_LIMIT = 8192;
const localDayCache = new Map<string, number>();

const SHORT_DATE_TIME = new Intl.DateTimeFormat([], {
  month: 'short',
  day: 'numeric',
  hour: 'numeric',
  minute: '2-digit',
});

function parseDigits(value: string, start: number, count: number): number {
  let result = 0;
  for (let index = 0; index < count; index += 1) {
    const code = value.charCodeAt(start + index) - 48;
    if (code < 0 || code > 9) return Number.NaN;
    result = result * 10 + code;
  }
  return result;
}

/** Parses any accepted input into a Date, or `null` when it is not a finite instant. */
export function toTimestampDate(value: TimestampInput): Date | null {
  const date = value instanceof Date ? value : new Date(value);
  return Number.isFinite(date.getTime()) ? date : null;
}

// --------------------------------------------------------------------------- #
// Formatting
// --------------------------------------------------------------------------- #

export function formatTimestamp(value: TimestampInput, opts?: FormatTimestampOptions): string {
  const date = toTimestampDate(value);
  if (!date) return INVALID_TIMESTAMP;
  const precision = opts?.precision ?? 'minute';
  const utc = (opts?.timeZone ?? 'utc') === 'utc';
  const day = utc ? date.getUTCDate() : date.getDate();
  const month = MONTH_LABELS[utc ? date.getUTCMonth() : date.getMonth()];
  const year = utc ? date.getUTCFullYear() : date.getFullYear();
  const dateText = `${pad2(day)} ${month} ${year}`;
  if (precision === 'date') return dateText;
  const hours = pad2(utc ? date.getUTCHours() : date.getHours());
  const minutes = pad2(utc ? date.getUTCMinutes() : date.getMinutes());
  if (precision === 'minute') return `${dateText} ${hours}:${minutes}`;
  const seconds = pad2(utc ? date.getUTCSeconds() : date.getSeconds());
  if (precision === 'time') return `${hours}:${minutes}:${seconds}`;
  return `${dateText} ${hours}:${minutes}:${seconds}`;
}

/** A `YYYY-MM-DD` calendar day as local midnight (`new Date('2021-03-26')` would be UTC
    midnight, a day early west of Greenwich); an invalid day is an Invalid Date. */
export function parseLocalDay(value: string): Date {
  const cached = localDayCache.get(value);
  if (cached !== undefined) return new Date(cached);
  if (value.length === 10 && value.charCodeAt(4) === 45 && value.charCodeAt(7) === 45) {
    const year = parseDigits(value, 0, 4);
    const month = parseDigits(value, 5, 2);
    const day = parseDigits(value, 8, 2);
    const date = new Date(year, month - 1, day);
    const ms = date.getTime();
    if (!Number.isNaN(ms)) {
      if (localDayCache.size >= LOCAL_DAY_CACHE_LIMIT) localDayCache.clear();
      localDayCache.set(value, ms);
    }
    return date;
  }
  const [year, month, day] = value.split('-').map(Number);
  return new Date(year ?? Number.NaN, (month ?? 0) - 1, day ?? Number.NaN);
}

/** ISO calendar day (`2021-03-26`): a string's leading ten characters, a Date's UTC day. */
export function formatIsoDay(value: string | Date | null | undefined): string {
  if (value instanceof Date) {
    return Number.isFinite(value.getTime()) ? value.toISOString().slice(0, 10) : EMPTY;
  }
  return value ? value.slice(0, 10) : EMPTY;
}

/** Short local date-time (`Mar 26, 2:05 PM`); `empty` is rendered for a missing value. */
export function formatShortDateTime(
  value: string | null | undefined,
  empty: string = EMPTY,
): string {
  if (!value) return empty;
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? 'Invalid Date' : SHORT_DATE_TIME.format(date);
}

/** Age relative to `now` (`just now`, `42s ago`, `5m ago`, `3h ago`, `2d ago`), then a
    short date past a week; `empty` for a missing or invalid value. */
export function formatRelativeTime(
  value: string | null | undefined,
  now: number = Date.now(),
  empty: string = EMPTY,
): string {
  const at = value ? Date.parse(value) : Number.NaN;
  if (!Number.isFinite(at)) return empty;
  const seconds = Math.max(0, Math.floor((now - at) / 1000));
  if (seconds < 5) return 'just now';
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86_400) return `${Math.floor(seconds / 3600)}h ago`;
  if (seconds < 7 * 86_400) return `${Math.floor(seconds / 86_400)}d ago`;
  return formatShortDateTime(value, empty);
}

/** Elapsed seconds as `45s`, `1m 1s` or `1h 1m`, or `EMPTY`. */
export function formatDuration(
  seconds: number | null | undefined,
  opts?: FormatDurationOptions,
): string {
  if (seconds == null || !Number.isFinite(seconds)) return EMPTY;
  const largestUnit = opts?.largestUnit ?? 'h';
  const belowOneSecond = opts?.belowOneSecond === undefined ? '<1s' : opts.belowOneSecond;
  if (belowOneSecond !== null && seconds < 1) return belowOneSecond;
  const total = Math.floor(seconds);
  if (total < 60) return `${total}s`;
  if (largestUnit === 'm' || total < 3600) return `${Math.floor(total / 60)}m ${total % 60}s`;
  return `${Math.floor(total / 3600)}h ${Math.floor((total % 3600) / 60)}m`;
}
