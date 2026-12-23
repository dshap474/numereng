/**
 * Browser-persisted snapshots that let pages paint their last data before the network answers.
 * USAGE: const cached = await readPersisted<T>('runs:v6'); writePersisted('runs:v6', next);
 * Every call degrades to a miss when IndexedDB is unavailable, blocked or full.
 */

const DATABASE = 'numereng-snapshots';
const STORE = 'kv';
let database: Promise<IDBDatabase | null> | null = null;

function open(): Promise<IDBDatabase | null> {
  database ??= new Promise((resolve) => {
    try {
      const request = indexedDB.open(DATABASE, 1);
      request.onupgradeneeded = () => request.result.createObjectStore(STORE);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      request.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return database;
}

export async function readPersisted<T>(key: string): Promise<T | undefined> {
  const [value] = await readPersistedMany<T>([key]);
  return value;
}

export async function readPersistedMany<T>(keys: string[]): Promise<(T | undefined)[]> {
  const db = await open();
  if (!db || !keys.length) return keys.map(() => undefined);
  return new Promise((resolve) => {
    try {
      const store = db.transaction(STORE, 'readonly').objectStore(STORE);
      const values: (T | undefined)[] = new Array(keys.length);
      let pending = keys.length;
      keys.forEach((key, index) => {
        const request = store.get(key);
        request.onsuccess = () => {
          values[index] = request.result as T | undefined;
          if (--pending === 0) resolve(values);
        };
        request.onerror = () => {
          if (--pending === 0) resolve(values);
        };
      });
    } catch {
      resolve(keys.map(() => undefined));
    }
  });
}

export function writePersisted(entries: Record<string, unknown>): void {
  void open().then((db) => {
    if (!db) return;
    try {
      const store = db.transaction(STORE, 'readwrite').objectStore(STORE);
      for (const [key, value] of Object.entries(entries)) store.put(value, key);
    } catch {
      // Snapshots are an accelerator; the network copy stays authoritative.
    }
  });
}

/** Run work after the page has painted and the main thread is idle. */
export function whenIdle(work: () => void, timeout = 2_000): () => void {
  const idle = globalThis as typeof globalThis & {
    requestIdleCallback?: (callback: () => void, options?: { timeout: number }) => number;
    cancelIdleCallback?: (handle: number) => void;
  };
  if (idle.requestIdleCallback && idle.cancelIdleCallback) {
    const handle = idle.requestIdleCallback(work, { timeout });
    return () => idle.cancelIdleCallback?.(handle);
  }
  const handle = setTimeout(work, 200);
  return () => clearTimeout(handle);
}

/** Short content hash for cache revisions (FNV-1a over the JSON text). */
export function revisionOf(value: unknown): string {
  const text = JSON.stringify(value) ?? '';
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193);
  }
  return `${text.length.toString(36)}.${(hash >>> 0).toString(36)}`;
}
