/**
 * Stale-while-revalidate snapshots shared by every Submissions view.
 *
 * USAGE:
 *   const saved = await submissionList.restore();   // memory or the copy saved by the last visit
 *   const fresh = await submissionList.refresh();   // one deduplicated request
 *   const { details } = await loadDetails(items);   // every model's rounds in one request
 *
 * The lean list paints the page. The rounds bundle (every model with its live rounds) loads at
 * idle and feeds Score History, Payouts, Portfolio and the selected model's panel, so switching
 * views or models never refetches per-model rounds. Saved copies live in IndexedDB; an unchanged
 * response keeps the same object, so views do not re-render.
 */

import {
  type AllocatorInfo,
  API_BASE,
  createApi,
  type SubmissionCalibrationResponse,
  type SubmissionDetail,
  type SubmissionItem,
  type SubmissionListResponse,
  type SubmissionPredictionCorrelations,
} from '$lib/api/client';
import { readPersisted, whenIdle, writePersisted } from '$lib/api/persist';

// --------------------------------------------------------------------------- //
// Snapshot store
// --------------------------------------------------------------------------- //

/** Reuse a response this recent instead of revalidating (rapid tab or page switches). */
const FRESH_MS = 15_000;

export interface Snapshot<T> {
  /** Last good value from this session; never fetches or reads storage. */
  peek(): T | null;
  /** Memory value, else the copy saved by an earlier visit; never fetches. */
  restore(): Promise<T | null>;
  /** Deduplicated network read; resolves to the previous object when the content is unchanged. */
  refresh(options?: { force?: boolean }): Promise<T>;
  /** Forget the in-memory value so the next refresh hits the network. */
  clear(): void;
}

/** Response text without the top-level `generated_at` pulse, which changes on every request. */
function contentSignature(text: string): string {
  const at = text.lastIndexOf('"generated_at":');
  if (at < 0 || at < text.length - 80) return text;
  const end = text.indexOf(',', at);
  return text.slice(0, at) + (end < 0 ? '' : text.slice(end + 1));
}

/**
 * `local` copies restore synchronously, so the first render can paint them; keep them small.
 * `idb` copies restore asynchronously and suit multi-megabyte payloads.
 */
type Storage = { key: string; in: 'local' | 'idb' };

function createSnapshot<T>(path: string, storage?: Storage): Snapshot<T> {
  let value: T | null = null;
  let signature: string | null = null;
  let fetchedAt = 0;
  let inflight: Promise<T> | null = null;
  let restoring: Promise<T | null> | null = null;
  let epoch = 0;

  function adopt(text: string): void {
    value = JSON.parse(text) as T;
    signature = contentSignature(text);
  }

  function adoptSaved(started: number, text: unknown): T | null {
    if (started === epoch && value === null && typeof text === 'string') {
      try {
        adopt(text);
      } catch {
        /* Corrupt copy: the network read replaces it. */
      }
    }
    return value;
  }

  function save(text: string): void {
    if (!storage) return;
    const { key } = storage;
    whenIdle(() => {
      if (storage.in === 'idb') return writePersisted({ [key]: text });
      try {
        localStorage.setItem(key, text);
      } catch {
        /* Quota or privacy mode: the in-memory copy still serves this session. */
      }
    });
  }

  function restoreLocal(): void {
    if (restoring || !storage || storage.in !== 'local') return;
    let text: string | null = null;
    try {
      text = localStorage.getItem(storage.key);
    } catch {
      /* Storage unavailable: the network read still runs. */
    }
    restoring = Promise.resolve(adoptSaved(epoch, text));
  }

  return {
    peek() {
      restoreLocal();
      return value;
    },
    restore() {
      restoreLocal();
      if (value !== null || !storage) return Promise.resolve(value);
      const started = epoch;
      // The saved text is parsed once; a network answer that lands first wins.
      restoring ??= readPersisted<string>(storage.key).then((text) => adoptSaved(started, text));
      return restoring;
    },
    refresh({ force = false } = {}) {
      if (inflight) return inflight;
      if (!force && value !== null && Date.now() - fetchedAt < FRESH_MS)
        return Promise.resolve(value);
      const started = epoch;
      const request = fetch(`${API_BASE}${path}`)
        .then(async (response) => {
          if (!response.ok) throw new Error(`API ${response.status}: ${path}`);
          const text = await response.text();
          if (started !== epoch) return JSON.parse(text) as T;
          if (value === null || contentSignature(text) !== signature) {
            adopt(text);
            save(text);
          }
          fetchedAt = Date.now();
          return value as T;
        })
        .finally(() => {
          if (inflight === request) inflight = null;
        });
      inflight = request;
      return request;
    },
    clear() {
      epoch++;
      value = null;
      signature = null;
      fetchedAt = 0;
      inflight = null;
      restoring = Promise.resolve(null);
    },
  };
}

// --------------------------------------------------------------------------- //
// Submission snapshots
// --------------------------------------------------------------------------- //

/** Model summaries for the Live table; small enough to restore before the first render. */
export const submissionList = createSnapshot<SubmissionListResponse>('/submissions', {
  key: 'numereng:submissions:list:v1',
  in: 'local',
});
/** Every model with its live rounds (~4 MB); older APIs ignore the flag and omit rounds. */
export const submissionRounds = createSnapshot<SubmissionListResponse>(
  '/submissions?include_rounds=true',
  { key: 'submissions:rounds:v1', in: 'idb' },
);
/** Calibration observations without the unused per-round rows table. */
export const submissionCalibration = createSnapshot<SubmissionCalibrationResponse>(
  '/submissions/calibration?include_rows=false',
  { key: 'submissions:calibration:v1', in: 'idb' },
);
export const submissionCorrelations = createSnapshot<SubmissionPredictionCorrelations>(
  '/submissions/correlations',
  { key: 'submissions:correlations:v1', in: 'idb' },
);
export const submissionAllocators = createSnapshot<{ allocators: AllocatorInfo[] }>(
  '/submissions/allocators',
);

/** Network value, else the saved copy (memory or an earlier visit); rejects only with neither. */
export async function refreshOrRestore<T>(
  snapshot: Snapshot<T>,
  options?: { force?: boolean },
): Promise<T> {
  try {
    return await snapshot.refresh(options);
  } catch (cause) {
    const saved = await snapshot.restore();
    if (saved !== null) return saved;
    throw cause;
  }
}

/** Items as detail payloads when they carry rounds; null for the lean list or an older API. */
export function bundledDetails(items: SubmissionItem[] | undefined): SubmissionDetail[] | null {
  if (!items) return null;
  return items.every((item) => Array.isArray(item.rounds)) ? (items as SubmissionDetail[]) : null;
}

/** Every model's rounds already in memory, or null. */
export function peekDetails(): SubmissionDetail[] | null {
  return bundledDetails(submissionRounds.peek()?.items);
}

/** Every model's rounds from memory or the copy saved by an earlier visit, or null. */
export async function restoreDetails(): Promise<SubmissionDetail[] | null> {
  return bundledDetails((await submissionRounds.restore())?.items);
}

// --------------------------------------------------------------------------- //
// Per-model fallback for APIs without include_rounds
// --------------------------------------------------------------------------- //

const detailRequests = new Map<string, { at: number; request: Promise<SubmissionDetail> }>();

/** One shared request per model, reused by every view for FRESH_MS. */
export function requestDetail(name: string): Promise<SubmissionDetail> {
  const cached = detailRequests.get(name);
  if (cached && Date.now() - cached.at < FRESH_MS) return cached.request;
  const request = createApi().getSubmission(name);
  detailRequests.set(name, { at: Date.now(), request });
  request.catch(() => {
    if (detailRequests.get(name)?.request === request) detailRequests.delete(name);
  });
  return request;
}

/**
 * Every model's rounds from one bundle request. A failed read falls back to the saved bundle;
 * an API without include_rounds falls back to one request per model.
 */
export async function loadDetails(
  items: SubmissionItem[],
  { force = false } = {},
): Promise<{ details: SubmissionDetail[]; failed: string[] }> {
  const bundle = await submissionRounds.refresh({ force }).catch(() => submissionRounds.restore());
  const bundled = bundledDetails(bundle?.items);
  if (bundled) return { details: bundled, failed: [] };
  const names = items.map((item) => item.model_name);
  const results = await Promise.allSettled(names.map(requestDetail));
  return {
    details: results.flatMap((result) => (result.status === 'fulfilled' ? [result.value] : [])),
    failed: results.flatMap((result, index) =>
      result.status === 'rejected' ? [names[index]] : [],
    ),
  };
}

/** Retry: drop every cached submission read so the next load hits the network. */
export function clearSubmissionSnapshots(): void {
  for (const snapshot of [
    submissionList,
    submissionRounds,
    submissionCalibration,
    submissionCorrelations,
    submissionAllocators,
  ])
    snapshot.clear();
  detailRequests.clear();
}

/**
 * Warm every view's data once the list has painted, so tabs and models open without a fetch.
 * Resolves to every model's rounds, or null when the bundle is unavailable.
 */
export function prefetchSubmissionViews(): Promise<SubmissionDetail[] | null> {
  return new Promise((resolve) =>
    whenIdle(() => {
      submissionRounds.refresh().then(
        (bundle) => resolve(bundledDetails(bundle.items)),
        () => resolve(null),
      );
      for (const snapshot of [submissionCalibration, submissionCorrelations, submissionAllocators])
        snapshot.refresh().catch(() => {
          /* Each view retries and reports its own failure. */
        });
    }),
  );
}
