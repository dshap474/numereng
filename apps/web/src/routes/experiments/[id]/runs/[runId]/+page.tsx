import { useEffect, useState } from 'react';
import type { Experiment } from '$lib/api/client';
import RunDetailPanel from '$lib/components/ui/RunDetailPanel';
import { KeyedContent } from '$lib/react/view';
export default function Page(props: { data: Awaited<ReturnType<typeof import('./+page').load>> }) {
  const { data } = props;
  let [experiment, updateExperiment] = useState<Experiment | null>(() => null);
  let [readOnly, updateReadOnly] = useState(() => true);

  // --------------------------------------------------------------------------- //
  // Metadata lifecycle; the run panel owns its own cancellable data requests
  // --------------------------------------------------------------------------- //
  useEffect(() => {
    let active = true;
    experiment = null;
    updateExperiment(experiment);
    readOnly = true;
    updateReadOnly(readOnly);
    data.context.then(
      (context: {
        experiment: Experiment | null;
        capabilities: {
          read_only: boolean;
        };
      }) => {
        if (!active) return;
        experiment = context.experiment;
        updateExperiment(experiment);
        readOnly = context.capabilities.read_only;
        updateReadOnly(readOnly);
      },
    );
    return () => {
      active = false;
    };
  }, [data]);
  return (
    <div className="space-y-6">
      <KeyedContent identity={data.runId}>
        <RunDetailPanel
          runId={data.runId}
          experimentId={data.experimentId}
          experimentName={experiment?.name ?? null}
          source={data.source}
          readOnly={readOnly}
        ></RunDetailPanel>
      </KeyedContent>
    </div>
  );
}
