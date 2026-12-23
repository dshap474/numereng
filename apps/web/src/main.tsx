import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router';
import LoadError from '$lib/components/ui/LoadError';
import { ViewErrorBoundary } from '$lib/react/view';
import { App } from './App';
import './app.css';
import { prefetchExperiment } from './routes/experiments/[id]/+page';
import { preloadExperimentPage, Runs } from './routes/experiments/lazyRoutes';
import { primeExperimentsPage } from './routes/experiments/workspaceData';
import { SubmissionModel, Submissions } from './routes/submissions/lazyRoutes';

const root = document.getElementById('root');
if (!root) throw new Error('Dashboard root is missing.');
const mount = root;

// Start the route code and the Experiments data requests together, then mount once both are in
// memory (bounded) so the route paints complete instead of through a Suspense fallback and a
// skeleton.
const url = new URL(window.location.href);
const dataReady = primeExperimentsPage(url);
const path = url.pathname.replace(/\/+$/, '');
const experimentId = /^\/experiments\/([^/]+)$/.exec(path)?.[1];
if (experimentId)
  prefetchExperiment(decodeURIComponent(experimentId), {
    source_kind: url.searchParams.get('source_kind'),
    source_id: url.searchParams.get('source_id'),
  });
const routeModule =
  path === '/experiments'
    ? Runs.preload()
    : experimentId
      ? preloadExperimentPage()
      : path === '/submissions'
        ? Submissions.preload()
        : /^\/submissions\/[^/]+$/.test(path)
          ? SubmissionModel.preload()
          : Promise.resolve();
const within = (work: Promise<unknown>, ms: number) =>
  Promise.race([work.catch(() => {}), new Promise((resolve) => setTimeout(resolve, ms))]);
void Promise.all([within(routeModule, 800), within(dataReady, 400)]).then(() =>
  createRoot(mount).render(
    <BrowserRouter useTransitions={false}>
      <ViewErrorBoundary
        fallback={<LoadError message="The dashboard could not render. Reload to try again." />}
      >
        <App />
      </ViewErrorBoundary>
    </BrowserRouter>,
  ),
);
