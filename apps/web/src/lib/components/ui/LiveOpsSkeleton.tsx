import type { ExperimentOverviewResponse } from '$lib/api/client';
import LiveOps from '../../../routes/live/LiveOps';

const pendingOverview: ExperimentOverviewResponse = {
  generated_at: '',
  summary: {
    total_experiments: 0,
    active_experiments: 0,
    completed_experiments: 0,
    live_experiments: 0,
    live_runs: 0,
    queued_runs: 0,
    attention_count: 0,
  },
  experiments: [],
  live_experiments: [],
  recent_activity: [],
  sources: [],
};

export default function LiveOpsSkeleton() {
  return (
    <section aria-label="Loading Live Ops" aria-busy="true">
      <LiveOps pending data={{ overview: pendingOverview, overviewPending: true }} />
    </section>
  );
}
