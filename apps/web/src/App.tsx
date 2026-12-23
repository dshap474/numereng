import { type NumerengRouterAdapter, NumerengRouterProvider } from 'numereng-ui';
import { Fragment, lazy, type ReactNode, Suspense, useCallback, useEffect, useState } from 'react';
import {
  Link,
  Route,
  Routes,
  useLocation,
  useNavigate,
  useParams,
  useSearchParams,
} from 'react-router';
import LoadError from '$lib/components/ui/LoadError';
import PageSkeleton from '$lib/components/ui/PageSkeleton';
import { ReloadContext, type RouteLoadArgs } from '$lib/react/navigation';
import { load as loadExperiment } from './routes/experiments/[id]/+page';
import { load as loadEnsemble } from './routes/experiments/[id]/ensembles/[ensembleId]/+page';
import { load as loadRun } from './routes/experiments/[id]/runs/[runId]/+page';
import { load as loadStudy } from './routes/experiments/[id]/studies/[studyId]/+page';
import { Experiment, Runs } from './routes/experiments/lazyRoutes';
import { load as loadLive } from './routes/live/+page';
import Live from './routes/live/+page.tsx';
import Research from './routes/notes/route';
import { load as loadSubmissions } from './routes/submissions/+page';
import { load as loadModel } from './routes/submissions/[model]/+page';
import { SubmissionModel as Model, Submissions } from './routes/submissions/lazyRoutes';
import { Shell } from './Shell';

const Home = lazy(() => import('./routes/+page.tsx'));
const Run = lazy(() => import('./routes/experiments/[id]/runs/[runId]/+page.tsx'));
const Study = lazy(() => import('./routes/experiments/[id]/studies/[studyId]/+page.tsx'));
const Ensemble = lazy(() => import('./routes/experiments/[id]/ensembles/[ensembleId]/+page.tsx'));
const Docs = lazy(() => import('$lib/components/ui/reader/DocCollectionView'));
const Settings = lazy(() => import('./routes/settings/+page.tsx'));
export const routerAdapter: NumerengRouterAdapter = {
  Link,
  usePathname: () => useLocation().pathname,
  useNavigate,
  useSearchParams,
};
function LoadedPage<T>({
  loader,
  children,
}: {
  loader: (args: RouteLoadArgs) => T;
  children: (data: T) => ReactNode;
}) {
  const location = useLocation();
  const params = useParams();
  const [revision, setRevision] = useState(0);
  const reload = useCallback(() => setRevision((value) => value + 1), []);
  const source = new URLSearchParams(location.search);
  const key = `${location.pathname}:${source.get('source_kind') ?? 'local'}:${source.get('source_id') ?? 'local'}:${revision}`;
  const [result, setResult] = useState<{
    key: string;
    data: T;
  } | null>(null);
  const [error, setError] = useState<{ key: string; message: string } | null>(null);
  // `useParams()` returns a new object on every URL change, including `?tab=` switches; keying the
  // load on its values keeps in-page navigation from refetching and remounting the whole page.
  const paramsKey = JSON.stringify(
    Object.entries(params).filter((entry): entry is [string, string] => entry[1] !== undefined),
  );
  useEffect(() => {
    const controller = new AbortController();
    const requestFetch: typeof fetch = (input, init) =>
      fetch(input, {
        ...init,
        signal: controller.signal,
      });
    setError(null);
    try {
      const data = loader({
        fetch: requestFetch,
        params: Object.fromEntries(JSON.parse(paramsKey) as [string, string][]),
        url: new URL(window.location.href),
      });
      setResult({
        key,
        data,
      });
    } catch (cause) {
      setError({
        key,
        message: cause instanceof Error ? cause.message : 'This page could not be loaded.',
      });
    }
    return () => controller.abort();
  }, [key, loader, paramsKey]);
  if (error?.key === key) return <LoadError message={error.message} onRetry={reload} />;
  if (result?.key !== key) return <PageSkeleton path={location.pathname} />;
  return <ReloadContext.Provider value={reload}>{children(result.data)}</ReloadContext.Provider>;
}
export function App() {
  const { pathname, search } = useLocation();
  return (
    <NumerengRouterProvider adapter={routerAdapter}>
      <Shell>
        <Suspense key={pathname} fallback={<PageSkeleton path={pathname} />}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/notes" element={<Research />} />
            <Route
              path="/experiments"
              element={
                <Fragment key={new URLSearchParams(search).get('version') === 'v5' ? 'v5' : 'v6'}>
                  <Runs />
                </Fragment>
              }
            />
            <Route
              path="/live"
              element={<LoadedPage loader={loadLive}>{(data) => <Live data={data} />}</LoadedPage>}
            />
            <Route
              path="/submissions"
              element={
                <LoadedPage loader={loadSubmissions}>
                  {(data) => <Submissions data={data} />}
                </LoadedPage>
              }
            />
            <Route
              path="/submissions/:model"
              element={
                <LoadedPage loader={loadModel}>{(data) => <Model data={data} />}</LoadedPage>
              }
            />
            <Route
              path="/experiments/:id"
              element={
                <LoadedPage loader={loadExperiment}>
                  {(data) => <Experiment data={data} />}
                </LoadedPage>
              }
            />
            <Route
              path="/experiments/:id/runs/:runId"
              element={<LoadedPage loader={loadRun}>{(data) => <Run data={data} />}</LoadedPage>}
            />
            <Route
              path="/experiments/:id/studies/:studyId"
              element={
                <LoadedPage loader={loadStudy}>{(data) => <Study data={data} />}</LoadedPage>
              }
            />
            <Route
              path="/experiments/:id/ensembles/:ensembleId"
              element={
                <LoadedPage loader={loadEnsemble}>{(data) => <Ensemble data={data} />}</LoadedPage>
              }
            />
            <Route path="/docs" element={<Docs variant="numereng" />} />
            <Route path="/docs/numerai" element={<Docs variant="numerai" />} />
            <Route path="/settings" element={<Settings />} />
            <Route
              path="*"
              element={
                <LoadError message="Page not found." onRetry={() => window.location.assign('/')} />
              }
            />
          </Routes>
        </Suspense>
      </Shell>
    </NumerengRouterProvider>
  );
}
