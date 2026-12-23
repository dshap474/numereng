/**
 * Last-known Live Ops data so the page renders at once and refreshes in the background.
 * Requests are single-flight and shared by intent prefetch, the route loader and the page.
 * USAGE: installLiveOpsPrefetch(); const cached = cachedOverview(); await loadOverview();
 */
import {
  createApi,
  type ExperimentOverviewResponse,
  type RunJobListResponse,
} from '$lib/api/client';

// --------------------------------------------------------------------------- //
// Freshness policy
// --------------------------------------------------------------------------- //
export const HISTORY_PAGE_SIZE = 20;
/** Data younger than this is shown without an immediate refresh. */
export const FRESH_MS = 5_000;
/** Older data is not shown at all; the page waits for the network instead. */
const MAX_AGE_MS = 10 * 60_000;
const STORAGE_KEY = 'numereng:live-ops:v1';
const MAX_HISTORY_PAGES = 8;

export interface Cached<T> {
  value: T;
  at: number;
}

let overviewEntry: Cached<ExperimentOverviewResponse> | null = null;
let overviewRequest: Promise<ExperimentOverviewResponse> | null = null;
const historyEntries = new Map<number, Cached<RunJobListResponse>>();
const historyRequests = new Map<number, Promise<RunJobListResponse>>();
let restored = false;

function usable<T>(entry: Cached<T> | null | undefined): Cached<T> | null {
  return entry && Date.now() - entry.at < MAX_AGE_MS ? entry : null;
}

export function isFresh(entry: Cached<unknown> | null): boolean {
  return entry !== null && Date.now() - entry.at < FRESH_MS;
}

// --------------------------------------------------------------------------- //
// Browser persistence: one write on page hide keeps reloads and new tabs instant
// --------------------------------------------------------------------------- //
function restore(): void {
  if (restored || typeof localStorage === 'undefined') return;
  restored = true;
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null') as {
      overview?: Cached<ExperimentOverviewResponse>;
      history?: Cached<RunJobListResponse>;
    } | null;
    if (saved?.overview && !overviewEntry) overviewEntry = usable(saved.overview);
    const history = usable(saved?.history);
    if (history && !historyEntries.has(0)) historyEntries.set(0, history);
  } catch {
    // A corrupt or unavailable snapshot only costs the instant first paint.
  }
}

/** Snapshot version last written; page exit fires pagehide and visibilitychange. */
let savedVersion = '';

function persist(): void {
  if (typeof localStorage === 'undefined' || !overviewEntry) return;
  const history = historyEntries.get(0);
  const version = `${overviewEntry.at}:${history?.at ?? 0}`;
  if (version === savedVersion) return;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ overview: overviewEntry, history }));
    savedVersion = version;
  } catch {
    // Storage quota or privacy mode: keep the in-memory cache only.
  }
}

// --------------------------------------------------------------------------- //
// Overview
// --------------------------------------------------------------------------- //
export function cachedOverview(): Cached<ExperimentOverviewResponse> | null {
  restore();
  overviewEntry = usable(overviewEntry);
  return overviewEntry;
}

export function rememberOverview(value: ExperimentOverviewResponse): void {
  overviewEntry = { value, at: Date.now() };
}

/** Local-store overview, joined to any request already in flight. */
export function loadOverview(): Promise<ExperimentOverviewResponse> {
  overviewRequest ??= createApi(globalThis.fetch)
    .getExperimentsOverview({ include_remote: false })
    .then((value) => {
      rememberOverview(value);
      return value;
    })
    .finally(() => {
      overviewRequest = null;
    });
  return overviewRequest;
}

// --------------------------------------------------------------------------- //
// History pages
// --------------------------------------------------------------------------- //
export function cachedHistory(page: number): Cached<RunJobListResponse> | null {
  restore();
  const entry = usable(historyEntries.get(page));
  if (!entry) historyEntries.delete(page);
  return entry;
}

export function rememberHistory(page: number, value: RunJobListResponse): void {
  historyEntries.delete(page);
  historyEntries.set(page, { value, at: Date.now() });
  for (const key of historyEntries.keys()) {
    if (historyEntries.size <= MAX_HISTORY_PAGES) break;
    if (key !== 0) historyEntries.delete(key);
  }
}

/** One history page, joined to any request already in flight for that page. */
export function loadHistory(page: number, signal?: AbortSignal): Promise<RunJobListResponse> {
  let request = historyRequests.get(page);
  if (!request) {
    request = createApi((input, init) => fetch(input, { ...init, cache: 'no-cache' }))
      .listRunJobs({ limit: HISTORY_PAGE_SIZE, offset: page * HISTORY_PAGE_SIZE })
      .then((value) => {
        rememberHistory(page, value);
        return value;
      })
      .finally(() => historyRequests.delete(page));
    historyRequests.set(page, request);
  }
  if (!signal) return request;
  return new Promise((resolve, reject) => {
    const abort = () => reject(new DOMException('Aborted', 'AbortError'));
    if (signal.aborted) return abort();
    signal.addEventListener('abort', abort, { once: true });
    request.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
  });
}

// --------------------------------------------------------------------------- //
// Intent prefetch: hover, focus or touch on any Live Ops link warms the page
// --------------------------------------------------------------------------- //
export function prefetchLiveOps(): void {
  if (!isFresh(cachedOverview())) void loadOverview().catch(() => {});
  if (!isFresh(cachedHistory(0))) void loadHistory(0).catch(() => {});
}

let installed = false;
export function installLiveOpsPrefetch(): void {
  if (installed || typeof document === 'undefined') return;
  installed = true;
  const onIntent = (event: Event) => {
    const target = event.target;
    if (target instanceof Element && target.closest('a[href="/live"]')) prefetchLiveOps();
  };
  document.addEventListener('pointerover', onIntent, { passive: true });
  document.addEventListener('touchstart', onIntent, { passive: true });
  document.addEventListener('focusin', onIntent);
  window.addEventListener('pagehide', persist);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') persist();
  });
}
