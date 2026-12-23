/**
 * Last-known Research tree and notes, so the reader paints at once and refreshes in the background.
 * Requests are single-flight and shared by boot prefetch, link intent, idle warming and the page.
 * USAGE: useSyncExternalStore(subscribeResearch, researchVersion); peekTree(); peekNote(path); loadNote(path)
 */
import type { DocResponse, NumeraiDocTree } from '$lib/api/client';
import { buildResearchIndex, filterNotesTree } from './researchIndex';

// --------------------------------------------------------------------------- //
// Freshness policy
// --------------------------------------------------------------------------- //
/** Data younger than this is shown without a background refresh. */
export const FRESH_MS = 15_000;
/** Idle warming skips notes younger than this. */
export const WARM_MS = 5 * 60_000;
/** Saved data older than this is not shown; the page waits for the network instead. */
const MAX_AGE_MS = 7 * 24 * 60 * 60_000;
const MEMORY_NOTE_LIMIT = 64;
const SAVED_NOTE_LIMIT = 24;
const SAVED_CHAR_BUDGET = 800_000;
const PREFIX = 'numereng:research:v1';
const TREE_KEY = `${PREFIX}:tree`;
const INDEX_KEY = `${PREFIX}:notes`;
const noteKey = (path: string) => `${PREFIX}:note:${path}`;

export interface Cached<T> {
  value: T;
  at: number;
}
type SavedNote = { path: string; at: number; size: number };

let treeEntry: Cached<NumeraiDocTree> | null = null;
let treeRequest: Promise<NumeraiDocTree> | null = null;
let treeRestored = false;
let treeDirty = false;
const notes = new Map<string, Cached<DocResponse>>();
const noteRequests = new Map<string, Promise<DocResponse>>();
const restoredNotes = new Set<string>();
const dirtyNotes = new Set<string>();
const listeners = new Set<() => void>();
let version = 0;

export function isFresh(entry: Cached<unknown> | null, maxAgeMs = FRESH_MS): boolean {
  return entry !== null && Date.now() - entry.at < maxAgeMs;
}

// --------------------------------------------------------------------------- //
// Subscription: one version counter for useSyncExternalStore
// --------------------------------------------------------------------------- //
export function subscribeResearch(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function researchVersion(): number {
  return version;
}

function changed(): void {
  version++;
  for (const listener of listeners) listener();
}

// --------------------------------------------------------------------------- //
// Local persistence: read per key on demand, written once when the page hides
// --------------------------------------------------------------------------- //
function storage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

function readSaved<T>(key: string): Cached<T> | null {
  try {
    const raw = storage()?.getItem(key);
    if (!raw) return null;
    const saved = JSON.parse(raw) as Cached<T> | null;
    return saved && typeof saved.at === 'number' && Date.now() - saved.at < MAX_AGE_MS
      ? saved
      : null;
  } catch {
    // A corrupt or unavailable snapshot only costs the instant first paint.
    return null;
  }
}

function readIndex(store: Storage): SavedNote[] {
  try {
    const saved = JSON.parse(store.getItem(INDEX_KEY) ?? '[]') as SavedNote[];
    return Array.isArray(saved) ? saved.filter((item) => typeof item?.path === 'string') : [];
  } catch {
    return [];
  }
}

export function persistResearch(): void {
  const store = storage();
  if (!store || (!treeDirty && dirtyNotes.size === 0)) return;
  try {
    if (treeDirty && treeEntry) store.setItem(TREE_KEY, JSON.stringify(treeEntry));
    treeDirty = false;
    // Newest notes in memory first, then earlier saved notes this tab never opened.
    const keep: SavedNote[] = [];
    const seen = new Set<string>();
    let budget = SAVED_CHAR_BUDGET;
    const consider = (item: SavedNote) => {
      if (seen.has(item.path) || keep.length >= SAVED_NOTE_LIMIT || item.size > budget) return;
      seen.add(item.path);
      budget -= item.size;
      keep.push(item);
    };
    for (const [path, entry] of [...notes].reverse())
      consider({ path, at: entry.at, size: entry.value.content.length });
    for (const item of readIndex(store)) if (!notes.has(item.path)) consider(item);
    for (const item of keep) {
      const entry = notes.get(item.path);
      if (entry && dirtyNotes.has(item.path))
        store.setItem(noteKey(item.path), JSON.stringify(entry));
    }
    store.setItem(INDEX_KEY, JSON.stringify(keep));
    dirtyNotes.clear();
    const noteKeyPrefix = noteKey('');
    for (let i = store.length - 1; i >= 0; i--) {
      const key = store.key(i);
      if (key?.startsWith(noteKeyPrefix) && !seen.has(key.slice(noteKeyPrefix.length)))
        store.removeItem(key);
    }
  } catch {
    // Quota or privacy mode: keep the in-memory cache only.
  }
}

// --------------------------------------------------------------------------- //
// Tree
// --------------------------------------------------------------------------- //
async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(`/api${path}`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`API ${res.status}: ${path}`);
  return (await res.json()) as T;
}

export function peekTree(): Cached<NumeraiDocTree> | null {
  if (!treeRestored) {
    treeRestored = true;
    const saved = treeEntry ? null : readSaved<NumeraiDocTree>(TREE_KEY);
    if (saved && Array.isArray(saved.value?.sections)) treeEntry = saved;
  }
  return treeEntry;
}

/** Fetch the tree, keeping the previous object when nothing changed so views stay put. */
export function loadTree(): Promise<NumeraiDocTree> {
  treeRequest ??= getJson<NumeraiDocTree>('/notes/tree')
    .then((raw) => {
      const next = filterNotesTree(raw);
      const previous = peekTree();
      const same = previous !== null && JSON.stringify(previous.value) === JSON.stringify(next);
      treeEntry = { value: same ? previous.value : next, at: Date.now() };
      treeDirty = true;
      if (!same) changed();
      return treeEntry.value;
    })
    .finally(() => {
      treeRequest = null;
    });
  return treeRequest;
}

// --------------------------------------------------------------------------- //
// Notes
// --------------------------------------------------------------------------- //
export function peekNote(path: string): Cached<DocResponse> | null {
  const entry = notes.get(path);
  if (entry || restoredNotes.has(path)) return entry ?? null;
  restoredNotes.add(path);
  const saved = readSaved<DocResponse>(noteKey(path));
  if (!saved || typeof saved.value?.content !== 'string') return null;
  remember(path, saved);
  return saved;
}

function remember(path: string, entry: Cached<DocResponse>): void {
  notes.delete(path);
  notes.set(path, entry);
  while (notes.size > MEMORY_NOTE_LIMIT) {
    const oldest = notes.keys().next().value;
    if (oldest === undefined) break;
    notes.delete(oldest);
    dirtyNotes.delete(oldest);
  }
}

/** Fetch one note, joined to any request already in flight for it. */
export function loadNote(path: string): Promise<DocResponse> {
  let request = noteRequests.get(path);
  if (!request) {
    request = getJson<DocResponse>(`/notes/content?path=${encodeURIComponent(path)}`)
      .then((value) => {
        const previous = peekNote(path);
        const same =
          previous !== null &&
          previous.value.exists === value.exists &&
          previous.value.content === value.content;
        remember(path, { value: same ? previous.value : value, at: Date.now() });
        dirtyNotes.add(path);
        if (!same) changed();
        return same ? previous.value : value;
      })
      .finally(() => noteRequests.delete(path));
    noteRequests.set(path, request);
  }
  return request;
}

export function pendingNoteRequests(): number {
  return noteRequests.size;
}

// --------------------------------------------------------------------------- //
// Prefetch: tree and selected note start together; neither waits for React
// --------------------------------------------------------------------------- //
const ignore = () => {};

export function prefetchResearch(path: string | null): void {
  const tree = peekTree();
  if (!isFresh(tree)) {
    const request = loadTree();
    request.catch(ignore);
    if (!path && !tree) {
      void request.then((value) => {
        const fallback = buildResearchIndex(value).defaultPath;
        if (fallback && !isFresh(peekNote(fallback))) loadNote(fallback).catch(ignore);
      }, ignore);
      return;
    }
  }
  const target = path || (tree ? buildResearchIndex(tree.value).defaultPath : '');
  if (target && !isFresh(peekNote(target))) loadNote(target).catch(ignore);
}
