import { scaleLinear } from 'd3-scale';
import { LineChart } from 'numereng-ui/charts/numeric';
import { useMemo } from 'react';

// --------------------------------------------------------------------------- //
// Chart data
// --------------------------------------------------------------------------- //
interface Props {
  data: Record<string, string | number>[];
  height?: string;
}
export default function PerEraLineChart(props: Props) {
  const { data, height = '300px' } = props;
  const eraKey = useMemo(() => {
    if (data.length === 0) return 'era';
    return (
      Object.keys(data[0]).find((k) => k.toLowerCase().includes('era')) ?? Object.keys(data[0])[0]
    );
  }, [data]);
  const corrKey = useMemo(() => {
    if (data.length === 0) return 'corr';
    return Object.keys(data[0]).find((k) => k !== eraKey) ?? Object.keys(data[0])[1];
  }, [data, eraKey]);
  const chartData = useMemo(() => {
    return data.map((row, index) => ({
      ...row,
      __idx: index + 1,
      __era: String(row[eraKey] ?? index + 1),
      __corr: Number(row[corrKey]) || 0,
    }));
  }, [data, eraKey, corrKey]);
  return (
    <section aria-label="Per-era correlation chart">
      <div
        style={{
          height: height,
          minHeight: '200px',
        }}
      >
        {chartData.length > 0 ? (
          <LineChart
            data={chartData}
            x="__idx"
            xScale={scaleLinear()}
            y="__corr"
            series={[
              {
                key: 'default',
                value: '__corr',
                color: 'var(--color-chart-line)',
              },
            ]}
            props={{
              xAxis: {
                ticks: 8,
                format: 'integer',
                tickSpacing: 120,
                tickLabelProps: {
                  'font-size': 11,
                },
              },
              yAxis: {
                ticks: 6,
                tickLabelProps: {
                  'font-size': 11,
                },
              },
            }}
            axis={true}
          ></LineChart>
        ) : (
          <div className="flex h-full items-center justify-center text-muted-foreground text-sm">
            {'No per-era data'}
          </div>
        )}
      </div>
    </section>
  );
}
