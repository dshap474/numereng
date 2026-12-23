import { scaleLinear } from 'd3-scale';
import { AreaChart } from 'numereng-ui/charts/numeric';
import { useMemo } from 'react';

// --------------------------------------------------------------------------- //
// Chart data
// --------------------------------------------------------------------------- //
interface Props {
  data: Record<string, string | number>[];
  height?: string;
}
export default function CumulativeCorrChart(props: Props) {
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
  const cumulativeData = useMemo(() => {
    return data.map((d, index) => ({
      ...d,
      __idx: index + 1,
      __era: String(d[eraKey] ?? index + 1),
      cumulative: Number(d[corrKey]) || 0,
    }));
  }, [data, eraKey, corrKey]);
  return (
    <section aria-label="Cumulative correlation chart">
      <div
        style={{
          height: height,
          minHeight: '200px',
        }}
      >
        {data.length > 0 ? (
          <AreaChart
            data={cumulativeData}
            x="__idx"
            xScale={scaleLinear()}
            y="cumulative"
            series={[
              {
                key: 'default',
                value: 'cumulative',
                color: 'var(--color-chart-area)',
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
          ></AreaChart>
        ) : (
          <div className="flex h-full items-center justify-center text-muted-foreground text-sm">
            {'No cumulative data'}
          </div>
        )}
      </div>
    </section>
  );
}
