/**
 * Lazy route components that render without a Suspense fallback once preloaded.
 * USAGE: const Page = preloadableLazy(() => import('./Page')); await Page.preload();
 */
import { type ComponentType, lazy } from 'react';

type Module<P> = { default: ComponentType<P> };

export function preloadableLazy<P>(factory: () => Promise<Module<P>>) {
  let loaded: Module<P> | undefined;
  let pending: Promise<Module<P>> | undefined;
  const preload = () => {
    pending ??= factory().then((module) => {
      loaded = module;
      return module;
    });
    return pending;
  };
  // React settles a lazy component synchronously when its thenable calls back synchronously, so a
  // preloaded module mounts directly instead of committing a fallback that React then holds for its
  // 300 ms reveal throttle.
  const settled = (module: Module<P>) => ({
    // biome-ignore lint/suspicious/noThenProperty: a synchronous thenable is the point here.
    then: (resolve: (value: Module<P>) => void) => resolve(module),
  });
  const Component = lazy(() => (loaded ? (settled(loaded) as never) : preload()));
  return Object.assign(Component, { preload });
}
