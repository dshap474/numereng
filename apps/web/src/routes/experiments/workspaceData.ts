/**
 * Experiments workspace data: boot-time requests, last-known snapshots and background warm-up.
 * USAGE: await primeExperimentsPage(new URL(location.href)) (bounded) before the first render;
 *        RunsWorkspace seeds its first render from peekPrimed()/peekKnown(), then reads through
 *        takePrimed(), lastKnown() and remember().
 * Snapshots paint at once and are always replaced by the network copy when it arrives.
 */
import { createApi, type DocResponse, type NumeraiDocTree } from '$lib/api/client';
import { readPersisted, whenIdle, writePersisted } from '$lib/api/persist';

export const RUN_CONTRACTS = { v6: 'classic-unity-v1', v5: 'classic-v5-v1' } as const;

// --------------------------------------------------------------------------- //
// Requests started before React mounts, consumed once by the page
// --------------------------------------------------------------------------- //

const primed = new Map<string, Promise<unknown>>();
const primedValues = new Map<string, unknown>();

function prime(key: string, request: Promise<unknown>) {
  request.then(
    (value) => {
      if (primed.get(key) === request) primedValues.set(key, value);
    },
    () => {},
  );
  primed.set(key, request);
}

export function takePrimed<T>(key: string): Promise<T> | undefined {
  const request = primed.get(key);
  primed.delete(key);
  primedValues.delete(key);
  return request as Promise<T> | undefined;
}

/** A boot-time response that has already arrived, without consuming it. */
export function peekPrimed<T>(key: string): T | undefined {
  return primedValues.get(key) as T | undefined;
}

export function runsKey(contract: string): string {
  return `runs:${contract}`;
}

/**
 * Start the workspace requests for an /experiments URL. Resolves once the run list can paint from
 * either the network copy or a stored snapshot, whichever arrives first.
 */
export function primeExperimentsPage(url: URL): Promise<void> {
  if (url.pathname.replace(/\/+$/, '') !== '/experiments') return Promise.resolve();
  const api = createApi();
  const contract = url.searchParams.get('version') === 'v5' ? RUN_CONTRACTS.v5 : RUN_CONTRACTS.v6;
  const runs = api.listAllRuns(contract);
  prime(runsKey(contract), runs);
  prime('experiments', api.listExperiments());
  void lastKnown('experiments');
  if (url.searchParams.get('tab') === 'research') void lastKnown(TREE_KEY);
  return new Promise((resolve) => {
    const done = () => resolve();
    runs.then(done, done);
    void lastKnown(runsKey(contract)).then((snapshot) => {
      if (snapshot !== undefined) resolve();
    });
  });
}

// --------------------------------------------------------------------------- //
// Last-known values: memory first, then browser storage
// --------------------------------------------------------------------------- //

const known = new Map<string, Promise<unknown>>();
const knownValues = new Map<string, unknown>();

export function lastKnown<T>(key: string): Promise<T | undefined> {
  let value = known.get(key);
  if (!value) {
    value = readPersisted<T>(key).then((stored) => {
      if (stored !== undefined && !knownValues.has(key)) knownValues.set(key, stored);
      return stored;
    });
    known.set(key, value);
  }
  return value as Promise<T | undefined>;
}

/** The last-known value when it is already in memory. */
export function peekKnown<T>(key: string): T | undefined {
  return knownValues.get(key) as T | undefined;
}

export function remember(key: string, value: unknown): void {
  known.set(key, Promise.resolve(value));
  knownValues.set(key, value);
  whenIdle(() => writePersisted({ [key]: value }));
}

// --------------------------------------------------------------------------- //
// Research memory documents (stale-while-revalidate)
// --------------------------------------------------------------------------- //

export const TREE_KEY = 'notes:tree';

export async function loadResearchTree(signal?: AbortSignal): Promise<NumeraiDocTree> {
  const tree = await createApi(globalThis.fetch, signal).getNotesTree();
  remember(TREE_KEY, tree);
  return tree;
}

/**
 * Resolve a research document from the last-known copy when there is one, and call `onFresh`
 * if the network copy differs. Without a copy, wait for the network.
 */
export function researchDocLoader(path: string, onFresh: () => void) {
  const key = `notes:content:${path}`;
  return async (signal?: AbortSignal): Promise<DocResponse> => {
    const request = createApi(globalThis.fetch, signal)
      .getNotesContent(path)
      .then((fresh) => {
        remember(key, fresh);
        return fresh;
      });
    const cached = await lastKnown<DocResponse>(key);
    if (!cached) return request;
    request
      .then((fresh) => {
        if (!signal?.aborted && fresh.content !== cached.content) onFresh();
      })
      .catch(() => {});
    return cached;
  };
}

/** Warm a research document so opening the Research tab paints from memory. */
export function warmResearchDoc(path: string): void {
  const key = `notes:content:${path}`;
  void lastKnown<DocResponse>(key).then((cached) => {
    if (cached) return;
    createApi()
      .getNotesContent(path)
      .then((fresh) => remember(key, fresh))
      .catch(() => {});
  });
}
