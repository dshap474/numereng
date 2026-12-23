/**
 * `React.lazy` for modules that export a named component instead of a default, with idle
 * preloading. A module that has already loaded renders on the spot: React never suspends for
 * it, so no fallback is shown and React's hold on revealing content after a fallback (300ms)
 * never applies. `preloadLazyComponents` loads every registered module in idle time after
 * startup, so a first visit to a route renders without waiting on its code.
 *
 * USAGE:
 *   const HomePage = lazyNamed(() => import('./pages/HomePage'), 'HomePage');
 *   const Menu = lazyNamed(() => import('./Menu'), 'Menu', { preload: false }); // on demand only
 *   useEffect(() => preloadLazyComponents(), []);  // once, in the app shell
 *   void HomePage.preload();                        // load one module ahead of its render
 */

// --------------------------------------------------------------------------- #
// Imports and types
// --------------------------------------------------------------------------- #

import { type ComponentType, type LazyExoticComponent, lazy } from 'react';

export interface LazyNamedOptions {
  /** Load in idle time after startup (default). False keeps it on demand, for code a page
   * pulls in only when a rare state needs it. */
  preload?: boolean;
}

/** A lazy component that can also be loaded ahead of its first render. */
export type PreloadableLazy<Props> = LazyExoticComponent<ComponentType<Props>> & {
  preload: () => Promise<void>;
};

// --------------------------------------------------------------------------- #
// Registry
// --------------------------------------------------------------------------- #

/** Loaders of every module marked for idle preloading, in registration order. */
const idleLoaders: (() => Promise<unknown>)[] = [];

/** A thenable that settles inside `then`, which React's lazy reads as already loaded. */
function settled<T>(value: T): Promise<T> {
  // biome-ignore lint/suspicious/noThenProperty: React's lazy must see a thenable that settles synchronously; a Promise settles a microtask later and suspends.
  const thenable = { then: (resolve: (result: T) => unknown) => resolve(value) };
  return thenable as unknown as Promise<T>;
}

// --------------------------------------------------------------------------- #
// Helper
// --------------------------------------------------------------------------- #

/**
 * Wrap a dynamic `import()` whose module exports `name`, returning the lazy component
 * `React.lazy` would produce for a default export, plus `preload()`. The props type is
 * inferred from the named export, so call sites need no casts.
 */
export function lazyNamed<Name extends string, Props>(
  load: () => Promise<Record<Name, ComponentType<Props>>>,
  name: Name,
  { preload = true }: LazyNamedOptions = {},
): PreloadableLazy<Props> {
  let loaded: ComponentType<Props> | null = null;
  let pending: Promise<ComponentType<Props>> | null = null;
  const loadModule = (): Promise<ComponentType<Props>> => {
    pending ??= load().then(
      (module) => {
        loaded = module[name];
        return loaded;
      },
      (error: unknown) => {
        pending = null; // a failed load (a stale chunk) is retried by the next render
        throw error;
      },
    );
    return pending;
  };
  const component = lazy(() =>
    loaded
      ? settled({ default: loaded })
      : loadModule().then((loadedComponent) => ({ default: loadedComponent })),
  );
  if (preload) idleLoaders.push(loadModule);
  return Object.assign(component, { preload: () => loadModule().then(() => undefined) });
}

/**
 * Loads every module registered for preloading, one per idle period, including modules that
 * register while it runs (a page's own lazy parts). Returns a stop function.
 */
export function preloadLazyComponents(): () => void {
  if (typeof window === 'undefined') return () => {};
  let stopped = false;
  let index = 0;
  const idle = (next: () => void): void => {
    if (typeof window.requestIdleCallback === 'function') {
      window.requestIdleCallback(next, { timeout: 2000 });
    } else {
      window.setTimeout(next, 50);
    }
  };
  const step = (): void => {
    const loader = idleLoaders[index];
    if (stopped || !loader) return;
    index += 1;
    void loader()
      .catch(() => {})
      .finally(() => idle(step));
  };
  idle(step);
  return () => {
    stopped = true;
  };
}
