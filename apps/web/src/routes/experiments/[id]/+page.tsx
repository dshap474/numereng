import { Button } from 'numereng-ui';
import { useEffect, useMemo, useState } from 'react';
import { AsyncContent, KeyedContent, untrack } from '$lib/react/view';

type PageData = Awaited<ReturnType<typeof import('./+page').load>>;

import { createApi } from '$lib/api/client';
import LoadError from '$lib/components/ui/LoadError';
import PageSkeleton from '$lib/components/ui/PageSkeleton';
import { defer } from '$lib/deferred';
import { startVisiblePolling } from '$lib/polling';
import { usePage } from '$lib/react/navigation';
export default function Page(props: { data: PageData }) {
  const { data } = props;
  const page = usePage();
  const component = useMemo(() => defer(import('./ExperimentWorkspace')), []);
  let [workspace, updateWorkspace] = useState<Awaited<PageData['workspace']> | null>(() => null);
  let [failed, updateFailed] = useState(() => false);
  let [refreshWarning, updateRefreshWarning] = useState(() => false);
  const ready = useMemo(
    () =>
      Boolean(
        workspace &&
          !workspace.pendingSections.some((name) => name === 'runs' || name === 'roundResults'),
      ),
    [workspace],
  );

  // --------------------------------------------------------------------------- //
  // Reveal metadata first, then resolve each independent section
  // --------------------------------------------------------------------------- //
  useEffect(() => {
    const request = data;
    let active = true;
    workspace = null;
    updateWorkspace(workspace);
    failed = false;
    updateFailed(failed);
    refreshWarning = false;
    updateRefreshWarning(refreshWarning);
    request.workspace
      .then((initial) => {
        if (!active) return;
        workspace = initial;
        updateWorkspace(workspace);
        for (const [name, section] of Object.entries(request.sections)) {
          section.then((result) => {
            if (!active || !workspace) return;
            workspace = {
              ...workspace,
              [name]: result.value,
              pendingSections: workspace.pendingSections.filter((key) => key !== name),
              loadWarnings: result.warning
                ? [...workspace.loadWarnings, result.warning]
                : workspace.loadWarnings,
            };
            updateWorkspace(workspace);
          });
        }
      })
      .catch(() => {
        if (active) {
          failed = true;
          updateFailed(failed);
        }
      });
    return () => {
      active = false;
    };
  }, [data]);

  // --------------------------------------------------------------------------- //
  // Keep saved results current without replacing the mounted workspace
  // --------------------------------------------------------------------------- //
  useEffect(() => {
    const request = data;
    if (!ready) return;
    const initial = untrack(() => workspace);
    if (!initial) return;
    const id = initial.experiment.experiment_id;
    const source = initial.source;
    let skipInitialRefresh = !initial.loadWarnings.some(
      (warning) =>
        warning.startsWith('Runs could not') || warning.startsWith('Round results could not'),
    );
    return startVisiblePolling(async (signal) => {
      if (skipInitialRefresh) {
        skipInitialRefresh = false;
        return;
      }
      const api = createApi(
        (input, init) =>
          fetch(input, {
            ...init,
            cache: 'no-cache',
          }),
        signal,
      );
      const [experiment, runs, roundResults] = await Promise.allSettled([
        api.getExperiment(id, source),
        api.getExperimentRuns(id, source),
        api.getExperimentRoundResults(id, source),
      ]);
      if (signal.aborted || request !== data || !workspace) return;
      refreshWarning = [experiment, runs, roundResults].some(
        (result) => result.status === 'rejected',
      );
      updateRefreshWarning(refreshWarning);
      const refreshedRuns = runs.status === 'fulfilled' ? runs.value : workspace.runs;
      const refreshedResults =
        roundResults.status === 'fulfilled' ? roundResults.value : workspace.roundResults;
      const next = {
        ...workspace,
        experiment: experiment.status === 'fulfilled' ? experiment.value : workspace.experiment,
        runs:
          JSON.stringify(refreshedRuns) === JSON.stringify(workspace.runs)
            ? workspace.runs
            : refreshedRuns,
        roundResults:
          JSON.stringify(refreshedResults) === JSON.stringify(workspace.roundResults)
            ? workspace.roundResults
            : refreshedResults,
        loadWarnings: workspace.loadWarnings.filter(
          (warning) =>
            !(runs.status === 'fulfilled' && warning.startsWith('Runs could not')) &&
            !(roundResults.status === 'fulfilled' && warning.startsWith('Round results could not')),
        ),
      };
      if (
        next.runs !== workspace.runs ||
        next.roundResults !== workspace.roundResults ||
        JSON.stringify([next.experiment, next.loadWarnings]) !==
          JSON.stringify([workspace.experiment, workspace.loadWarnings])
      ) {
        workspace = next;
        updateWorkspace(workspace);
      }
    }, 15_000);
  }, [data, ready]);
  return (
    <KeyedContent identity={data.workspace}>
      {failed ? (
        <section aria-label="Experiment unavailable" className="mx-auto max-w-xl py-16">
          <h1 className="text-xl font-semibold">{'Experiment could not be loaded'}</h1>
          <p role="alert" className="mt-3 text-sm text-muted-foreground">
            {
              'The connection was interrupted. Reload to reconnect to the experiment and its saved artifacts.'
            }
          </p>
          <Button
            variant="control"
            type="button"
            onClick={() => window.location.reload()}
            className="mt-5 rounded-md border border-border px-4 py-2 text-sm hover:bg-muted"
          >
            {'Reload experiment'}
          </Button>
        </section>
      ) : !workspace ? (
        <PageSkeleton path={page.url.pathname} />
      ) : (
        <>
          {refreshWarning ? (
            <p
              role="status"
              className="shrink-0 border-b border-amber-400/30 px-6 py-2 text-xs text-amber-300"
            >
              {
                'Some experiment data could not refresh. Showing the latest loaded results and retrying automatically.'
              }
            </p>
          ) : null}
          <AsyncContent
            value={component}
            pending={<PageSkeleton path={page.url.pathname} title={workspace.experiment.name} />}
            rejected={(_error) => (
              <>
                <LoadError message="Experiment view could not be loaded."></LoadError>
              </>
            )}
          >
            {({ default: ExperimentWorkspace }) => (
              <>
                <ExperimentWorkspace data={workspace!}></ExperimentWorkspace>
              </>
            )}
          </AsyncContent>
        </>
      )}
    </KeyedContent>
  );
}
