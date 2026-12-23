import { useContext } from 'react';
import { useLocation } from 'react-router';
import SubmissionLoading from '$lib/components/submissions/SubmissionLoading';
import { ExperimentNamesContext } from '$lib/react/navigation';
import LiveOpsSkeleton from './LiveOpsSkeleton';
import LoadingState from './LoadingState';
import ReaderSidebar from './reader/ReaderSidebar';
import ReaderWorkspace from './reader/ReaderWorkspace';

const workspaceTabs = ['Analysis', 'Research', 'Progress', 'Run Ops'];
const submissionTabs = ['Live Scores', 'Score History', 'Portfolio', 'Payouts', 'Calibration'];

function PendingTabs({ labels, label }: { labels: string[]; label: string }) {
  return (
    <nav aria-label={label} className="pill-tabs max-w-full overflow-x-auto">
      {labels.map((text) => (
        <span key={text} className="pill-tab whitespace-nowrap">
          {text}
        </span>
      ))}
    </nav>
  );
}

function decoded(value: string) {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
}

export default function PageSkeleton({ path, title }: { path?: string; title?: string }) {
  const location = useLocation();
  const names = useContext(ExperimentNamesContext);
  const parts = (path ?? location.pathname).split('/').filter(Boolean);
  const params = new URLSearchParams(location.search);
  const local =
    (params.get('source_kind') ?? 'local') === 'local' &&
    (params.get('source_id') ?? 'local') === 'local';
  const reader = parts[0] === 'docs' || parts[0] === 'notes';
  const experiment = parts[0] === 'experiments';
  const workspace = experiment && !parts[2];
  const submissions = parts[0] === 'submissions' && !parts[1];
  const experimentName = local ? names.get(decoded(parts[1] ?? '')) : undefined;
  const heading =
    title ||
    (experiment
      ? parts[2] === 'runs'
        ? decoded(parts[3] ?? 'Run details')
        : parts[2] === 'studies'
          ? `Study ${decoded(parts[3] ?? '')}`
          : parts[2] === 'ensembles'
            ? `Ensemble ${decoded(parts[3] ?? '')}`
            : parts[1]
              ? (experimentName ?? decoded(parts[1]))
              : 'All runs'
      : parts[0] === 'submissions'
        ? decoded(parts[1] ?? 'Submissions')
        : parts[0] === 'notes'
          ? 'Research'
          : parts[0] === 'docs'
            ? parts[1] === 'numerai'
              ? 'Numerai'
              : 'Numereng'
            : parts[0] === 'settings'
              ? 'Settings'
              : 'Numereng');

  if (parts[0] === 'live') return <LiveOpsSkeleton />;
  if (reader) {
    const documentPath = params.get('path');
    const documentTitle = documentPath
      ? documentPath.split('/').pop()?.replace(/\.md$/i, '').replace(/[-_]/g, ' ')
      : parts[0] === 'notes'
        ? 'Research'
        : `${heading} documentation`;
    return (
      <>
        <title>{`${heading} · Numereng`}</title>
        <ReaderWorkspace
          sidebar={() => (
            <ReaderSidebar
              title={heading}
              toolbar={
                parts[0] === 'docs'
                  ? () => (
                      <nav aria-label="Docs collection" className="reader-collection-switch">
                        <span className="reader-collection-link">Numereng</span>
                        <span className="reader-collection-link">Numerai</span>
                      </nav>
                    )
                  : undefined
              }
            >
              {() => <LoadingState variant="list" label="Loading navigation" rows={6} />}
            </ReaderSidebar>
          )}
        >
          {() => (
            <section aria-busy="true" data-page-skeleton={parts[0]}>
              <div className="reader-content-header">
                <h1 className="reader-content-title">{documentTitle}</h1>
              </div>
              <LoadingState variant="document" label="Loading document" rows={10} />
            </section>
          )}
        </ReaderWorkspace>
      </>
    );
  }

  return (
    <section
      aria-label={workspace && parts[1] ? 'Loading Experiment workspace' : `Loading ${heading}`}
      aria-busy="true"
      data-page-skeleton={parts[0] ?? 'home'}
      className={
        workspace || submissions
          ? '-mx-8 -mt-14 -mb-8 flex h-screen min-h-0 flex-col md:-mt-8'
          : 'space-y-6'
      }
    >
      <title>{`${heading} · Numereng`}</title>
      {workspace ? (
        <header className="flex shrink-0 flex-col gap-2 border-b border-border px-4 py-2 md:flex-row md:items-center md:justify-between md:gap-4 md:px-8">
          <div className="flex min-w-0 items-center gap-3 pl-10 md:pl-0">
            <span className="text-sm text-muted-foreground">Live</span>
            <div className="min-w-0">
              <h1 className="truncate py-1 text-sm font-semibold">{heading}</h1>
              {parts[1] ? (
                <p className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
                  {decoded(parts[1])}
                </p>
              ) : null}
            </div>
            {!parts[1] ? (
              <PendingTabs labels={['v6 · Jupiter', 'v5 · Classic']} label="Numerai data version" />
            ) : null}
          </div>
          <PendingTabs
            labels={workspaceTabs}
            label={parts[1] ? 'Experiment section' : 'Workspace section'}
          />
        </header>
      ) : submissions ? (
        <header className="flex min-h-[68px] shrink-0 flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b border-border bg-background px-5 pt-12 pb-3 md:py-3">
          <h1 className="text-xl font-semibold tracking-tight">Submissions</h1>
          <PendingTabs labels={submissionTabs} label="Submission views" />
        </header>
      ) : (
        <header className="flex min-h-10 flex-wrap items-center justify-between gap-4">
          <h1 className="text-2xl font-semibold tracking-tight">{heading}</h1>
        </header>
      )}
      {parts[0] === 'settings' ? null : submissions ? (
        <SubmissionLoading />
      ) : (
        <div className={workspace || submissions ? 'min-h-0 flex-1 overflow-y-auto p-5' : ''}>
          {parts[2] === 'runs' ? (
            <PendingTabs
              labels={['Performance', 'Diagnostics', 'Artifacts', 'Timeline']}
              label="Run sections"
            />
          ) : null}
          <div className="grid gap-5 lg:grid-cols-2">
            <div className="space-y-3">
              {workspace && !parts[1] && (params.get('tab') ?? 'analysis') === 'analysis' ? (
                <h2 className="text-xs font-medium uppercase tracking-[0.18em] text-muted-foreground">
                  Experiments
                </h2>
              ) : null}
              <LoadingState variant="table" label="Loading saved records" rows={6} />
            </div>
            <LoadingState variant="chart" label="Loading details" />
          </div>
        </div>
      )}
    </section>
  );
}
