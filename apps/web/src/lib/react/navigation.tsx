import { type ComponentProps, createContext, useContext, useMemo } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router';
export const ReloadContext = createContext<() => void>(() => {});
export const ExperimentNamesContext = createContext<ReadonlyMap<string, string>>(new Map());
export function useInvalidateAll() {
  const reload = useContext(ReloadContext);
  return async () => {
    reload();
  };
}
export function usePage() {
  const location = useLocation();
  const params = useParams();
  return useMemo(
    () => ({
      url: new URL(
        `${location.pathname}${location.search}${location.hash}`,
        window.location.origin,
      ),
      params,
    }),
    [location, params],
  );
}
export function useGoto() {
  const navigate = useNavigate();
  return (
    to: string | URL,
    options?: {
      replaceState?: boolean;
      noScroll?: boolean;
      keepFocus?: boolean;
    },
  ) => {
    const url = new URL(to, window.location.href);
    navigate(`${url.pathname}${url.search}${url.hash}`, {
      replace: options?.replaceState,
      preventScrollReset: options?.noScroll,
    });
    return Promise.resolve();
  };
}
export function AppLink({ href, children, ...props }: ComponentProps<'a'>) {
  if (!href || href.startsWith('#') || /^(?:[a-z]+:|\/\/)/i.test(href) || props.download)
    return (
      <a href={href} {...props}>
        {children}
      </a>
    );
  return (
    <Link to={href} {...props}>
      {children}
    </Link>
  );
}
export interface RouteLoadArgs {
  fetch: typeof globalThis.fetch;
  url: URL;
  params: Record<string, string>;
}
export function routeError(status: number, message: string): never {
  throw new Error(`${status}: ${message}`);
}
