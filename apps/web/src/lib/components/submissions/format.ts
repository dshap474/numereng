/**
 * Formatting and derivation helpers shared by the Submissions page components.
 *
 * USAGE:
 *   import { formatNumber, formatDate, sortSubmissionItems } from '$lib/components/submissions/format';
 *   const label = formatDate(item.summary.pulled_at);
 *
 * Every helper is null-safe: submission snapshots written on another machine can be thin
 * (no uploads/source/hosted_pickle), so missing data must render as a dash, never "undefined".
 */

import type { SubmissionItem, SubmissionRound } from '$lib/api/client';

// --------------------------------------------------------------------------- //
// Types
// --------------------------------------------------------------------------- //

export const neutralMetrics = {
  neutral_mmc: 'Neutral MMC',
  neutral_corr: 'Neutral CORR',
  neutral_bmc: 'Neutral BMC',
} as const;

export type NeutralMetric = keyof typeof neutralMetrics;
export type SubmissionSortKey = 'live_since' | 'name' | 'mmc' | 'corr' | 'rounds';
export type ScoreFamily = 'neutral' | 'classic';
export function listMetric(family: ScoreFamily, metric: 'mmc' | 'corr') {
  return family === 'neutral' ? (`neutral_${metric}` as const) : (`${metric}20` as const);
}

export type LiveRoundMetricKey =
  | NeutralMetric
  | 'mmc20'
  | 'corr20'
  | 'mmc60'
  | 'corr60'
  | 'mmc'
  | 'corr'
  | 'bmc'
  | 'fnc';

export const DASH = '—';

// --------------------------------------------------------------------------- //
// Scalar formatting
// --------------------------------------------------------------------------- //

export function formatNumber(value: unknown, digits = 4): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return DASH;
  return value.toFixed(digits);
}

export function formatText(value: unknown): string {
  if (typeof value === 'string' && value.trim()) return value;
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  return DASH;
}

export function formatPercentile(value: unknown): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const scaled = value <= 1 && value >= 0 ? value * 100 : value;
  return `${Math.round(scaled)}%`;
}

export function formatStatusLabel(value: unknown): string {
  if (value === 'live_scores_available') return 'slot scores available';
  if (typeof value !== 'string' || !value.trim()) return 'unknown';
  return value.replaceAll('_', ' ');
}

export function signToneClass(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value) || value === 0) return 'text-foreground';
  return value > 0 ? 'text-positive' : 'text-negative';
}

// --------------------------------------------------------------------------- //
// Dates and freshness
// --------------------------------------------------------------------------- //

export function dateTime(value: unknown): number {
  if (typeof value !== 'string' || !value.trim()) return 0;
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? 0 : parsed;
}

function parseCalendarDate(value: string): Date {
  const calendarMatch = value.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  return calendarMatch
    ? new Date(Number(calendarMatch[1]), Number(calendarMatch[2]) - 1, Number(calendarMatch[3]))
    : new Date(value);
}

// toLocaleDateString builds a new Intl formatter per call; charts format thousands of dates,
// so reuse one formatter per style and memoize the few hundred distinct inputs.
const longDate = new Intl.DateTimeFormat(undefined, {
  month: 'short',
  day: 'numeric',
  year: 'numeric',
});
const shortDate = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric' });
const longDates = new Map<string, string>();
const shortDates = new Map<string, string>();

function cachedDate(cache: Map<string, string>, format: Intl.DateTimeFormat, value: string) {
  let formatted = cache.get(value);
  if (formatted === undefined) {
    const date = parseCalendarDate(value);
    formatted = Number.isNaN(date.getTime()) ? value : format.format(date);
    if (cache.size > 5000) cache.clear();
    cache.set(value, formatted);
  }
  return formatted;
}

export function formatDate(value: unknown): string {
  if (typeof value !== 'string' || !value.trim()) return DASH;
  return cachedDate(longDates, longDate, value);
}

export function formatShortDate(value: unknown): string {
  if (typeof value !== 'string' || !value.trim()) return DASH;
  return cachedDate(shortDates, shortDate, value);
}

// --------------------------------------------------------------------------- //
// Round helpers
// --------------------------------------------------------------------------- //

export function roundNumber(row: SubmissionRound | null | undefined): string {
  return formatText(row?.round ?? row?.round_number);
}

export function roundSortValue(row: SubmissionRound): number {
  const raw = row.round ?? row.round_number;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : 0;
}

export function roundState(row: SubmissionRound | null | undefined): string {
  const state = row?.state ?? row?.status;
  return typeof state === 'string' && state.trim() ? state : 'unknown';
}

export function roundWindow(row: SubmissionRound | null | undefined): string {
  const parts = [row?.open_date, row?.close_date, row?.resolve_date]
    .map((value) => formatShortDate(value))
    .filter((value) => value !== DASH);
  if (parts.length === 0) return 'dates not recorded';
  return parts.join(' → ');
}

export function roundMetric(row: SubmissionRound, key: LiveRoundMetricKey): number | null {
  const value = row[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function isScoredRound(row: SubmissionRound): boolean {
  return (
    [
      ...Object.keys(neutralMetrics),
      'mmc20',
      'corr20',
      'mmc60',
      'corr60',
      'mmc',
      'corr',
      'fnc',
      'bmc',
    ] as LiveRoundMetricKey[]
  ).some((key) => roundMetric(row, key) !== null);
}

export function mean(values: number[]): number | null {
  if (values.length === 0) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function meanMetric(rows: SubmissionRound[], key: LiveRoundMetricKey): number | null {
  return mean(
    rows.map((row) => roundMetric(row, key)).filter((value): value is number => value !== null),
  );
}

// --------------------------------------------------------------------------- //
// List sorting
// --------------------------------------------------------------------------- //

export function latestScore(item: SubmissionItem, key: LiveRoundMetricKey): number | null {
  const value = item.summary.latest_scores?.[key] ?? item.summary.latest_scored_round?.[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function sortSubmissionItems(
  items: SubmissionItem[],
  sortKey: SubmissionSortKey,
  family: ScoreFamily,
): SubmissionItem[] {
  const sorted = [...items];
  sorted.sort((a, b) => {
    switch (sortKey) {
      case 'name':
        return a.model_name.localeCompare(b.model_name);
      case 'mmc':
      case 'corr': {
        const key = listMetric(family, sortKey);
        return (latestScore(b, key) ?? -Infinity) - (latestScore(a, key) ?? -Infinity);
      }
      case 'rounds':
        return b.summary.round_count - a.summary.round_count;
      default:
        return (
          dateTime(b.summary.live_started_at) - dateTime(a.summary.live_started_at) ||
          a.model_name.localeCompare(b.model_name)
        );
    }
  });
  return sorted;
}
