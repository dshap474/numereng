/**
 * Per-date scoring series shared by every chart, kept in memory and in browser storage.
 * USAGE: const { failed } = await loadSeries({ runs, metricKeys: ['ncorr'], source, signal });
 *        const pairs = unityPerEraCache.get(seriesCacheKey(source, runId))?.ncorr;
 * Persisted series are reused only while the run's status and summary metrics are unchanged.
 * `signal` ends the caller's wait; a batch request already in flight still fills the cache.
 */
import { createApi } from '$lib/api/client';
import { readPersistedMany, revisionOf, writePersisted } from '$lib/api/persist';
import { normalizedSource, type SourceContext } from '$lib/source';

type Pairs = [string, number][];
type SeriesMap = Record<string, Pairs>;
/** Persisted per-metric columns: structured-clone friendly and smaller than pair arrays. */
type StoredSeries = { revision: string; metrics: Record<string, [string[], Float64Array]> };
type SeriesRun = { run_id: string; status?: string | null; metrics?: Record<string, unknown> };

export const unityPerEraCache = new Map<string, SeriesMap>();
const BATCH_LIMIT = 500;
/** Batch requests in flight per series key, so overlapping callers share one response. */
const inflight = new Map<string, { metricKeys: readonly string[]; done: Promise<void> }>();

export function seriesCacheKey(source: SourceContext | undefined, runId: string): string {
  const { source_kind, source_id } = normalizedSource(source);
  return `${source_kind}:${source_id}:${runId}`;
}

function hasAll(key: string, metricKeys: readonly string[]): boolean {
  const cached = unityPerEraCache.get(key);
  return cached !== undefined && metricKeys.every((metric) => metric in cached);
}

export function missingSeries(
  runs: readonly SeriesRun[],
  metricKeys: readonly string[],
  source?: SourceContext,
): SeriesRun[] {
  return runs.filter((run) => !hasAll(seriesCacheKey(source, run.run_id), metricKeys));
}

function runRevision(run: SeriesRun): string {
  return revisionOf([run.status ?? null, run.metrics ?? null]);
}

function store(key: string, run: SeriesRun, incoming: SeriesMap, metricKeys: readonly string[]) {
  const merged: SeriesMap = { ...(unityPerEraCache.get(key) ?? {}), ...incoming };
  for (const metric of metricKeys) merged[metric] ??= [];
  unityPerEraCache.set(key, merged);
  const metrics: StoredSeries['metrics'] = {};
  for (const [metric, pairs] of Object.entries(merged)) {
    metrics[metric] = [pairs.map((pair) => pair[0]), Float64Array.from(pairs, (pair) => pair[1])];
  }
  return { [`series:${key}`]: { revision: runRevision(run), metrics } satisfies StoredSeries };
}

async function hydrate(runs: SeriesRun[], source?: SourceContext): Promise<void> {
  const keys = runs.map((run) => seriesCacheKey(source, run.run_id));
  const stored = await readPersistedMany<StoredSeries>(keys.map((key) => `series:${key}`));
  stored.forEach((entry, index) => {
    if (!entry || entry.revision !== runRevision(runs[index])) return;
    const series: SeriesMap = { ...(unityPerEraCache.get(keys[index]) ?? {}) };
    for (const [metric, [dates, values]] of Object.entries(entry.metrics)) {
      series[metric] ??= dates.map((date, at) => [date, values[at]]);
    }
    unityPerEraCache.set(keys[index], series);
  });
}

function perEraFromDashboard(rows: readonly Record<string, unknown>[]): SeriesMap {
  const grouped: SeriesMap = {};
  for (const row of rows) {
    const value = row.value;
    if (row.series_type !== 'per_era' || typeof value !== 'number' || !Number.isFinite(value))
      continue;
    const metric = String(row.metric_key);
    grouped[metric] ??= [];
    grouped[metric].push([String(row.era).slice(0, 10), value]);
  }
  for (const pairs of Object.values(grouped)) pairs.sort((a, b) => a[0].localeCompare(b[0]));
  return grouped;
}

/**
 * Make `metricKeys` available for every run: memory first, then browser storage, then one
 * batch request for the rest (local stores) or per-run dashboards (remote stores, batch failure).
 * Returns the ids that could not be loaded. Aborting leaves the caches consistent.
 */
export async function loadSeries(options: {
  runs: readonly SeriesRun[];
  metricKeys: readonly string[];
  source?: SourceContext;
  signal?: AbortSignal;
}): Promise<{ failed: string[] }> {
  const { metricKeys, source, signal } = options;
  let missing = missingSeries(options.runs, metricKeys, source);
  if (!missing.length) return { failed: [] };
  await hydrate(missing, source);
  missing = missingSeries(missing, metricKeys, source);
  if (!missing.length || signal?.aborted) return { failed: [] };
  const pending = missing.flatMap((run) => {
    const entry = inflight.get(seriesCacheKey(source, run.run_id));
    return entry && metricKeys.every((metric) => entry.metricKeys.includes(metric))
      ? [entry.done]
      : [];
  });
  if (pending.length) {
    await Promise.all(pending);
    missing = missingSeries(missing, metricKeys, source);
    if (!missing.length || signal?.aborted) return { failed: [] };
  }
  const api = createApi(globalThis.fetch, signal);
  const writes: Record<string, unknown> = {};
  const failed: string[] = [];
  const isLocal = !source?.source_kind || source.source_kind === 'local';
  let viaDashboards = !isLocal;
  if (isLocal) {
    try {
      for (let start = 0; start < missing.length; start += BATCH_LIMIT) {
        const chunk = missing.slice(start, start + BATCH_LIMIT);
        const keys = chunk.map((run) => seriesCacheKey(source, run.run_id));
        // The batch is shared with overlapping callers, so it runs to completion even when this
        // caller aborts; waiters resume only after the chunk is stored (or has failed).
        let release = () => {};
        const entry = { metricKeys, done: new Promise<void>((resolve) => (release = resolve)) };
        for (const key of keys) inflight.set(key, entry);
        try {
          const response = await createApi().getRunsScoringSeries(
            chunk.map((run) => run.run_id),
            [...metricKeys],
            undefined,
            source,
          );
          chunk.forEach((run, index) => {
            const series = response?.series?.[run.run_id] ?? {};
            Object.assign(writes, store(keys[index], run, series, metricKeys));
          });
          if (signal?.aborted) {
            writePersisted(writes);
            return { failed: [] };
          }
        } finally {
          for (const key of keys) if (inflight.get(key) === entry) inflight.delete(key);
          release();
        }
      }
    } catch {
      if (signal?.aborted) return { failed: [] };
      viaDashboards = true;
    }
  }
  if (viaDashboards) {
    const pending = missingSeries(missing, metricKeys, source);
    const results = await Promise.allSettled(
      pending.map((run) =>
        api.getRunScoringDashboard(run.run_id, signal, source, JSON.stringify(run.metrics ?? {})),
      ),
    );
    if (signal?.aborted) return { failed: [] };
    results.forEach((result, index) => {
      const run = pending[index];
      if (result.status !== 'fulfilled' || !result.value) {
        failed.push(run.run_id);
        return;
      }
      const series = perEraFromDashboard(
        (result.value.series ?? []) as unknown as Record<string, unknown>[],
      );
      Object.assign(writes, store(seriesCacheKey(source, run.run_id), run, series, metricKeys));
    });
  }
  writePersisted(writes);
  return { failed };
}
