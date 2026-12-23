/**
 * Round selection, chart transforms and summaries for saved submission histories.
 * USAGE: historySeries(details, { metric: 'bmc', scope: 'resolved', upload: 'all' });
 */
import type { SubmissionDetail, SubmissionRound } from '$lib/api/client';
import { dateTime, type NeutralMetric, roundSortValue, roundState } from './format';

// --------------------------------------------------------------------------- //
// Series and upload attribution
// --------------------------------------------------------------------------- //
export type HistoryMetric =
  | NeutralMetric
  | 'bmc'
  | 'mmc20'
  | 'corr20'
  | 'mmc60'
  | 'corr60'
  | 'fnc'
  | 'season_score'
  | 'cwmm'
  | 'mcwnm'
  | 'apcwnm'
  | 'payout_nmr'
  | 'at_risk_nmr';
export type HistoryMode = 'raw' | 'rolling' | 'cumulative';
export type HistoryPoint = {
  round: number;
  value: number;
  raw: number;
  resolved: boolean;
  closeDate: string | null;
  resolveDate: string | null;
  percentile: number | null;
  row: SubmissionRound;
};
export type HistorySeries = {
  name: string;
  color: string;
  detail: SubmissionDetail;
  points: HistoryPoint[];
  start: string | null;
  boundaries: { round: number; date: string; id: string }[];
};
const colors = [
  '#38bdf8',
  '#fbbf24',
  '#a78bfa',
  '#34d399',
  '#fb7185',
  '#22d3ee',
  '#fb923c',
  '#e879f9',
  '#a3e635',
  '#818cf8',
  '#f472b6',
  '#2dd4bf',
  '#facc15',
  '#c084fc',
  '#60a5fa',
  '#4ade80',
  '#f87171',
  '#67e8f9',
  '#fdba74',
];

export function finite(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function uploadStarts(detail: SubmissionDetail): { date: string; id: string }[] {
  const uploads = detail.metadata.uploads;
  const starts = Array.isArray(uploads)
    ? uploads.flatMap((item) => {
        if (!item || typeof item !== 'object') return [];
        const date = item.live_started_at;
        return typeof date === 'string' && dateTime(date) > 0
          ? [{ date, id: String(item.upload_id ?? 'Recorded upload') }]
          : [];
      })
    : [];
  if (!starts.length) {
    const date = detail.summary.live_started_at ?? detail.summary.uploaded_at;
    if (date && dateTime(date) > 0)
      starts.push({ date, id: detail.summary.upload_id ?? 'Current upload' });
  }
  return starts.sort((a, b) => dateTime(a.date) - dateTime(b.date));
}

export function historySeries(
  details: SubmissionDetail[],
  options: { metric: HistoryMetric; scope: string; upload: string; percentile?: boolean },
): HistorySeries[] {
  return [...details]
    .sort((a, b) => a.model_name.localeCompare(b.model_name))
    .map((detail, index) => {
      const starts = uploadStarts(detail);
      const start = starts.at(-1)?.date ?? null;
      const rows = [...detail.rounds].sort((a, b) => roundSortValue(a) - roundSortValue(b));
      const boundaries = starts.flatMap((entry) => {
        const row = rows.find(
          (row) => dateTime(row.open_time ?? row.open_date) >= dateTime(entry.date),
        );
        return row ? [{ ...entry, round: roundSortValue(row) }] : [];
      });
      const points = rows.flatMap((row) => {
        const round = roundSortValue(row);
        const percentile = finite(row[`${options.metric}_percentile`]);
        const value = options.percentile
          ? percentile !== null && percentile >= 0 && percentile <= 1
            ? percentile * 100
            : null
          : finite(row[options.metric]);
        const resolved = roundState(row).toLowerCase() === 'resolved';
        if (
          value === null ||
          round <= 0 ||
          (options.scope === 'resolved' && !resolved) ||
          (options.scope === 'provisional' && resolved)
        )
          return [];
        // Round opening after the recorded upload start is a conservative boundary.
        if (
          options.upload === 'current' &&
          (!start || dateTime(row.open_time ?? row.open_date) < dateTime(start))
        )
          return [];
        return [
          {
            round,
            value,
            raw: value,
            resolved,
            row,
            closeDate: row.close_date ?? row.open_date ?? null,
            resolveDate: row.resolve_date ?? null,
            percentile,
          },
        ];
      });
      return {
        name: detail.model_name,
        color: colors[index % colors.length],
        detail,
        points,
        start,
        boundaries,
      };
    });
}

// --------------------------------------------------------------------------- //
// Fair populations, missing observations and displayed transforms
// --------------------------------------------------------------------------- //
export function selectHistory(
  series: HistorySeries[],
  options: { hidden: string[]; from: number; to: number; common: boolean },
): HistorySeries[] {
  const selected = series
    .filter((s) => !options.hidden.includes(s.name))
    .map((s) => ({
      ...s,
      points: s.points.filter((p) => p.round >= options.from && p.round <= options.to),
    }));
  if (!options.common || !selected.length) return selected;
  const counts = new Map<number, number>();
  for (const model of selected)
    for (const round of new Set(model.points.map((p) => p.round)))
      counts.set(round, (counts.get(round) ?? 0) + 1);
  return selected.map((s) => ({
    ...s,
    points: s.points.filter((p) => counts.get(p.round) === selected.length),
  }));
}

export function transformHistory(
  series: HistorySeries[],
  mode: HistoryMode,
  window: number,
): HistorySeries[] {
  return series.map((s) => {
    let cumulative = 0;
    return {
      ...s,
      points: s.points.flatMap((point, index) => {
        if (mode === 'cumulative') {
          cumulative += point.raw;
          return [{ ...point, value: cumulative }];
        }
        if (mode === 'rolling') {
          const slice = s.points.slice(Math.max(0, index + 1 - window), index + 1);
          if (slice.length !== window || point.round - slice[0].round !== window - 1) return [];
          return [
            {
              ...point,
              value: slice.reduce((sum, p) => sum + p.raw, 0) / window,
              resolved: slice.every((p) => p.resolved),
            },
          ];
        }
        return [point];
      }),
    };
  });
}

export function historyStats(points: HistoryPoint[]) {
  const n = points.length;
  const mean = n ? points.reduce((sum, p) => sum + p.raw, 0) / n : null;
  return {
    n,
    mean,
    std:
      mean === null ? null : Math.sqrt(points.reduce((sum, p) => sum + (p.raw - mean) ** 2, 0) / n),
    positive: n ? points.filter((p) => p.raw > 0).length / n : null,
    total: n ? points.reduce((sum, p) => sum + p.raw, 0) : null,
    final: points.some((p) => p.resolved)
      ? points.filter((p) => p.resolved).reduce((sum, p) => sum + p.raw, 0)
      : null,
    pending: points.some((p) => !p.resolved)
      ? points.filter((p) => !p.resolved).reduce((sum, p) => sum + p.raw, 0)
      : null,
    latest: points.at(-1) ?? null,
  };
}
