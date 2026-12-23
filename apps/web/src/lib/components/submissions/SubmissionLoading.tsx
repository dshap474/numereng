import LoadingState from '$lib/components/ui/LoadingState';
import SubmissionModelTable from './SubmissionModelTable';

export default function SubmissionLoading() {
  return (
    <div className="grid min-h-0 flex-1 grid-cols-1 xl:grid-cols-[minmax(0,1fr)_minmax(460px,0.92fr)]">
      <SubmissionModelTable
        loading
        items={[]}
        selected={null}
        sortKey="live_since"
        scoreFamily="neutral"
        onSelect={() => {}}
        onSortChange={() => {}}
      />
      <div className="space-y-3 p-5">
        <h2 className="text-sm font-semibold">Round snapshot</h2>
        <LoadingState variant="chart" label="Loading live scores" />
      </div>
    </div>
  );
}
