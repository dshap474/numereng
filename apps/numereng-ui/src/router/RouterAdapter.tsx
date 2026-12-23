/**
 * Router adapter: the one seam between numereng-ui navigation components and the host router.
 *
 * numereng-ui never imports a router. Components that link to in-app routes (`Link`,
 * `RouteTabs`, `IndexBar`, `DataTable` link cells, the
 * shell `Navigator` and `SidebarShell`) read the host's link component, current
 * pathname, imperative navigate and URL search params from this context. Without a
 * provider they fall back to plain anchors, `window.location` and the History API.
 * `useNavigate` and `useSearchParams` are optional: a host that omits them gets the
 * same fallbacks.
 *
 * USAGE:
 *   // Host app, inside its router:
 *   const adapter: NumerengRouterAdapter = {
 *     Link: RouterLink,
 *     usePathname: () => useLocation().pathname,
 *     useNavigate,
 *     useSearchParams,
 *   };
 *   <NumerengRouterProvider adapter={adapter}>{app}</NumerengRouterProvider>
 *
 *   // Inside numereng-ui:
 *   const { Link: RouteLink, useNavigate } = useNumerengRouter();
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  type ComponentPropsWithoutRef,
  type ComponentType,
  createContext,
  type ReactNode,
  useContext,
  useMemo,
  useSyncExternalStore,
} from 'react';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

/** Props every host link component must accept: anchor props plus a route and location state. */
export interface NumerengRouteLinkProps extends Omit<ComponentPropsWithoutRef<'a'>, 'href'> {
  to: string;
  state?: unknown;
}

export interface NumerengNavigateOptions {
  /** Replace the current history entry instead of pushing a new one. */
  replace?: boolean;
  state?: unknown;
}

/** Imperative navigation to an in-app route. */
export type NumerengNavigate = (to: string, options?: NumerengNavigateOptions) => void;

/** Next search params, or an updater from the current ones. */
export type NumerengSearchParamsUpdate =
  | URLSearchParams
  | ((current: URLSearchParams) => URLSearchParams);

export type NumerengSetSearchParams = (
  next: NumerengSearchParamsUpdate,
  options?: NumerengNavigateOptions,
) => void;

export interface NumerengRouterAdapter {
  /** Client-side link component (for example React Router's `Link`). */
  Link: ComponentType<NumerengRouteLinkProps>;
  /** Hook returning the current pathname; called unconditionally during render. */
  usePathname: () => string;
  /** Hook returning an imperative navigate function (for example React Router's `useNavigate`). */
  useNavigate?: () => NumerengNavigate;
  /** Hook returning the URL search params and their setter (for example React Router's `useSearchParams`). */
  useSearchParams?: () => [URLSearchParams, NumerengSetSearchParams];
}

/** The adapter as numereng-ui reads it: every hook present, host or fallback. */
export type NumerengResolvedRouterAdapter = Required<NumerengRouterAdapter>;

export interface NumerengRouterProviderProps {
  adapter: NumerengRouterAdapter;
  children: ReactNode;
}

// --------------------------------------------------------------------------- #
// Fallback adapter
// --------------------------------------------------------------------------- #

function AnchorRouteLink({ to, state: _state, ...rest }: NumerengRouteLinkProps) {
  return <a href={to} {...rest} />;
}

function useWindowPathname(): string {
  return typeof window === 'undefined' ? '/' : window.location.pathname;
}

function navigateWindow(to: string, options?: NumerengNavigateOptions): void {
  if (typeof window === 'undefined') return;
  if (options?.replace) window.location.replace(to);
  else window.location.assign(to);
}

function useWindowNavigate(): NumerengNavigate {
  return navigateWindow;
}

function subscribeToHistory(onChange: () => void): () => void {
  window.addEventListener('popstate', onChange);
  return () => window.removeEventListener('popstate', onChange);
}

function readWindowSearch(): string {
  return window.location.search;
}

function readServerSearch(): string {
  return '';
}

function setWindowSearchParams(
  next: NumerengSearchParamsUpdate,
  options?: NumerengNavigateOptions,
): void {
  if (typeof window === 'undefined') return;
  const current = new URLSearchParams(window.location.search);
  const params = typeof next === 'function' ? next(current) : next;
  const query = params.toString();
  const url = `${window.location.pathname}${query ? `?${query}` : ''}${window.location.hash}`;
  if (options?.replace) window.history.replaceState(options.state ?? null, '', url);
  else window.history.pushState(options?.state ?? null, '', url);
  window.dispatchEvent(new PopStateEvent('popstate'));
}

function useWindowSearchParams(): [URLSearchParams, NumerengSetSearchParams] {
  const search = useSyncExternalStore(subscribeToHistory, readWindowSearch, readServerSearch);
  const params = useMemo(() => new URLSearchParams(search), [search]);
  return [params, setWindowSearchParams];
}

const ANCHOR_ROUTER_ADAPTER: NumerengResolvedRouterAdapter = {
  Link: AnchorRouteLink,
  usePathname: useWindowPathname,
  useNavigate: useWindowNavigate,
  useSearchParams: useWindowSearchParams,
};

// --------------------------------------------------------------------------- #
// Context
// --------------------------------------------------------------------------- #

const NumerengRouterContext = createContext<NumerengResolvedRouterAdapter>(ANCHOR_ROUTER_ADAPTER);

export function NumerengRouterProvider({ adapter, children }: NumerengRouterProviderProps) {
  const resolved = useMemo<NumerengResolvedRouterAdapter>(
    () => ({
      Link: adapter.Link,
      usePathname: adapter.usePathname,
      useNavigate: adapter.useNavigate ?? ANCHOR_ROUTER_ADAPTER.useNavigate,
      useSearchParams: adapter.useSearchParams ?? ANCHOR_ROUTER_ADAPTER.useSearchParams,
    }),
    [adapter],
  );
  return (
    <NumerengRouterContext.Provider value={resolved}>{children}</NumerengRouterContext.Provider>
  );
}

export function useNumerengRouter(): NumerengResolvedRouterAdapter {
  return useContext(NumerengRouterContext);
}

/** True when `pathname` is `to` (exact) or sits below it (non-exact). */
export function isRouteActive(pathname: string, to: string, end: boolean): boolean {
  const normalize = (path: string) => (path.length > 1 ? path.replace(/\/+$/, '') : path);
  const current = normalize(pathname);
  const target = normalize(to);
  if (current === target) return true;
  if (end) return false;
  return target === '/' || current.startsWith(`${target}/`);
}
