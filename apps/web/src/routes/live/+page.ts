/** Show the last-known overview at once, otherwise start the local overview. USAGE: /live */
import { defer } from '$lib/deferred';
import {
  cachedHistory,
  cachedOverview,
  installLiveOpsPrefetch,
  isFresh,
  loadHistory,
  loadOverview,
} from './liveCache';

// The route module loads with the app shell, so Live Ops links prefetch from any page.
installLiveOpsPrefetch();

// --------------------------------------------------------------------------- //
// Cached data renders immediately; the visible page owns serial refresh polling
// --------------------------------------------------------------------------- //
export const load = () => {
  const overview = cachedOverview();
  const history = cachedHistory(0);
  return {
    overview: overview?.value ?? defer(loadOverview()),
    overviewStale: overview !== null && !isFresh(overview),
    history: history?.value ?? defer(loadHistory(0)),
  };
};
