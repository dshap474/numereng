import { BarChart } from 'numereng-ui/charts/numeric';
import { useMemo } from 'react';

interface Run {
  run_id: string;
  run_name?: string;
  composite: number;
  is_champion: boolean;
}

// --------------------------------------------------------------------------- //
// Chart data
// --------------------------------------------------------------------------- //
interface Props {
  runs: Run[];
  championRunId: string | null;
}
export default function SharpeBarChart(props: Props) {
  function truncateLabel(value: string): string {
    const trimmed = value.trim();
    if (trimmed.length <= 14) return trimmed;
    return `${trimmed.slice(0, 12)}…`;
  }
  const { runs, championRunId } = props;
  const sortedRuns = useMemo(
    () =>
      [...runs]
        .sort((a, b) => b.composite - a.composite)
        .map((r) => ({
          ...r,
          label: truncateLabel(r.run_name || r.run_id),
          label_full: r.run_name || r.run_id,
          color: r.is_champion ? 'var(--color-chart-bar-champion)' : 'var(--color-chart-bar)',
        })),
    [runs],
  );
  const chartHeight = useMemo(() => Math.max(runs.length * 30, 100), [runs]);
  return (
    <section
      aria-label="Composite score bar chart"
      className="w-full overflow-visible"
      style={{
        height: `${chartHeight}px`,
      }}
    >
      {runs.length > 0 ? (
        <BarChart
          data={sortedRuns}
          x="composite"
          y="label"
          orientation="horizontal"
          axis={true}
          grid={false}
          props={{
            xAxis: {
              ticks: 5,
              tickLabelProps: {
                'font-size': 11,
              },
            },
            yAxis: {
              tickLabelProps: {
                'font-size': 11,
              },
            },
          }}
          padding={{
            top: 8,
            right: 16,
            bottom: 8,
            left: 104,
          }}
          series={[
            {
              key: 'default',
              value: 'composite',
              color: 'var(--color-chart-bar)',
            },
          ]}
        ></BarChart>
      ) : (
        <div className="flex h-full items-center justify-center text-muted-foreground text-sm">
          {'No score data'}
        </div>
      )}
    </section>
  );
}
