/**
 * Research route entry: loads the reader chunk without suspending, so React never holds the
 * first paint behind a fallback throttle, and warms chunk + data from boot or link intent.
 * USAGE: <Route path="/notes" element={<ResearchRoute />} />
 */
import { type ComponentType, useEffect, useState } from 'react';
import LoadError from '$lib/components/ui/LoadError';
import PageSkeleton from '$lib/components/ui/PageSkeleton';
import { persistResearch, prefetchResearch } from './researchCache';

type ResearchPage = ComponentType<Record<string, never>>;

// --------------------------------------------------------------------------- //
// Reader chunk
// --------------------------------------------------------------------------- //
let pageRequest: Promise<ResearchPage> | null = null;
let loadedPage: ResearchPage | null = null;

function loadPage(): Promise<ResearchPage> {
  pageRequest ??= import('./+page.tsx').then(
    (module) => {
      loadedPage = module.default;
      return module.default;
    },
    (error: unknown) => {
      pageRequest = null;
      throw error;
    },
  );
  return pageRequest;
}

function warm(url: URL): void {
  if (url.origin !== window.location.origin || url.pathname !== '/notes') return;
  loadPage().catch(() => {});
  prefetchResearch(url.searchParams.get('path'));
}

// --------------------------------------------------------------------------- //
// Boot and intent prefetch: the module loads with the app shell
// --------------------------------------------------------------------------- //
if (typeof window !== 'undefined') {
  warm(new URL(window.location.href));
  const onIntent = (event: Event) => {
    const link = event.target instanceof Element ? event.target.closest('a[href^="/notes"]') : null;
    if (link instanceof HTMLAnchorElement) warm(new URL(link.href));
  };
  document.addEventListener('pointerover', onIntent, { passive: true });
  document.addEventListener('touchstart', onIntent, { passive: true });
  document.addEventListener('focusin', onIntent);
  window.addEventListener('pagehide', persistResearch);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') persistResearch();
  });
}

export default function ResearchRoute() {
  const [Page, setPage] = useState<ResearchPage | null>(() => loadedPage);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    void attempt;
    if (Page) return;
    let active = true;
    loadPage().then(
      (next) => active && setPage(() => next),
      () => active && setFailed(true),
    );
    return () => {
      active = false;
    };
  }, [Page, attempt]);
  if (Page) return <Page />;
  if (failed)
    return (
      <LoadError
        message="Research could not be loaded."
        onRetry={() => {
          setFailed(false);
          setAttempt((value) => value + 1);
        }}
      />
    );
  return <PageSkeleton path="/notes" />;
}
