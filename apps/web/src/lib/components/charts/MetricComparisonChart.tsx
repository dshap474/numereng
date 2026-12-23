import { type ChartState, ScatterChart, Tooltip } from 'numereng-ui/charts/numeric';
import { Fragment, useMemo } from 'react';
import { KeyedContent } from '$lib/react/view';

// --------------------------------------------------------------------------- //
// Metric coordinates and chart bounds
// --------------------------------------------------------------------------- //
interface Point {
  id: string;
  name: string;
  model_type: string;
  target: string;
  x: number | null;
  y: number | null;
  is_champion: boolean;
  source_type: 'run' | 'round_result' | 'fold_result';
  benchmark_label?: string;
  color?: string;
  experiment_name?: string;
}
interface Props {
  points: Point[];
  xLabel: string;
  yLabel: string;
  chartLabel?: string;
  className?: string;
}
export default function MetricComparisonChart(props: Props) {
  function formatNumber(value: number | null | undefined, digits = 5): string {
    if (typeof value !== 'number' || !Number.isFinite(value)) return 'n/a';
    return value.toFixed(digits);
  }
  function formatTarget(value: string): string {
    const stripped = value.replace(/^target_/, '');
    const parts = stripped
      .split(/[_\s-]+/)
      .map((part) => part.trim())
      .filter(Boolean);
    if (parts.length === 0) return value;
    return parts.map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join(' ');
  }
  const { points, xLabel, yLabel, chartLabel = 'Metric comparison chart', className } = props;
  const chartPoints = useMemo(
    () =>
      points.filter(
        (
          point,
        ): point is Point & {
          x: number;
          y: number;
        } =>
          typeof point.x === 'number' &&
          Number.isFinite(point.x) &&
          typeof point.y === 'number' &&
          Number.isFinite(point.y),
      ),
    [points],
  );
  const paddedDomains = useMemo(() => {
    if (chartPoints.length === 0) return null;
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const point of chartPoints) {
      xMin = Math.min(xMin, point.x);
      xMax = Math.max(xMax, point.x);
      yMin = Math.min(yMin, point.y);
      yMax = Math.max(yMax, point.y);
    }
    if (!Number.isFinite(xMin) || !Number.isFinite(yMin)) return null;
    const xRange = xMax - xMin;
    const yRange = yMax - yMin;
    const xPad = Math.max(xRange * 0.08, 0.00035);
    const yPad = Math.max(yRange * 0.1, 0.00035);
    return {
      xDomain: [xMin - xPad, xMax + xPad] as [number, number],
      yDomain: [yMin - yPad, yMax + yPad] as [number, number],
    };
  }, [chartPoints]);
  const chartAxisProps = useMemo(
    () => ({
      xAxis: {
        label: xLabel,
        ticks: 8,
        tickSpacing: 110,
        tickLabelProps: {
          fontSize: 11,
        },
        labelProps: {
          fontSize: 12,
        },
      },
      yAxis: {
        label: yLabel,
        ticks: 7,
        tickSpacing: 70,
        tickLabelProps: {
          fontSize: 11,
        },
        labelProps: {
          fontSize: 12,
        },
      },
    }),
    [xLabel, yLabel],
  );
  return (() => {
    const pointTooltip = ({ context }: { context: ChartState }) =>
      (() => {
        const point = context.tooltip?.data as Point | undefined;
        return (
          <>
            {point ? (
              <Tooltip.Root context={context}>
                {() => (
                  <>
                    <div className="min-w-[280px] max-w-[340px] space-y-2 text-xs">
                      <div className="font-medium">{point.name}</div>
                      <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px]">
                        <span className="text-muted-foreground">{'Type'}</span>
                        <span>
                          {point.benchmark_label
                            ? 'Historical benchmark'
                            : point.source_type === 'fold_result'
                              ? 'Held-out fold'
                              : point.source_type === 'run'
                                ? 'Run'
                                : 'Round Result'}
                        </span>
                        {point.benchmark_label || point.experiment_name ? (
                          <>
                            <span className="text-muted-foreground">{'Run'}</span>
                            <span>{point.id}</span>
                            <span className="text-muted-foreground">{'Experiment'}</span>
                            <span>{point.experiment_name ?? 'Unknown'}</span>
                          </>
                        ) : null}
                        {point.source_type !== 'fold_result' ? (
                          <>
                            <span className="text-muted-foreground">{'Model'}</span>
                            <span className="truncate">{point.model_type}</span>
                          </>
                        ) : null}
                        <span className="text-muted-foreground">{'Target'}</span>
                        <span className="truncate">{formatTarget(point.target)}</span>
                        {point.source_type !== 'fold_result' ? (
                          <>
                            <span className="text-muted-foreground">{'Champion'}</span>
                            <span>{point.is_champion ? 'Yes' : 'No'}</span>
                          </>
                        ) : null}
                      </div>
                      <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px]">
                        <span className="text-muted-foreground">{xLabel}</span>
                        <span className="tabular-nums">{formatNumber(point.x)}</span>
                        <span className="text-muted-foreground">{yLabel}</span>
                        <span className="tabular-nums">{formatNumber(point.y)}</span>
                      </div>
                    </div>
                  </>
                )}
              </Tooltip.Root>
            ) : null}
          </>
        );
      })();
    return (
      <section
        aria-label={chartLabel}
        className={[`flex min-h-0 flex-col ${className ?? ''}`].filter(Boolean).join(' ')}
      >
        <div className="relative min-h-0 flex-1 min-w-0">
          {chartPoints.length > 0 ? (
            <KeyedContent identity={`${xLabel}:${yLabel}`}>
              <ScatterChart
                data={chartPoints}
                x="x"
                y="y"
                xDomain={paddedDomains?.xDomain}
                yDomain={paddedDomains?.yDomain}
                padding={{
                  top: 12,
                  right: 18,
                  bottom: 42,
                  left: 64,
                }}
                props={chartAxisProps}
                tooltip={pointTooltip}
                axis={true}
                grid={{
                  x: {
                    style: 'stroke-dasharray: 4 3',
                  },
                  y: {
                    style: 'stroke-dasharray: 4 3',
                  },
                }}
                marks={({ context }) => (
                  <>
                    {chartPoints.length
                      ? Array.from(chartPoints).map((point, __index) => (
                          <Fragment key={point.id}>
                            {(() => {
                              const cx = context.xScale(point.x);
                              const cy = context.yScale(point.y);
                              return (
                                <>
                                  {point.benchmark_label ? (
                                    <path
                                      d={`M ${cx - 6} ${cy} h 12 M ${cx} ${cy - 6} v 12`}
                                      fill="none"
                                      stroke={point.color ?? 'var(--color-primary)'}
                                      strokeWidth="1.5"
                                      strokeLinecap="round"
                                      aria-label={`${point.name}, historical benchmark: ${xLabel} ${formatNumber(point.x)}, ${yLabel} ${formatNumber(point.y)}`}
                                    >
                                      <title>
                                        {point.name}
                                        {' · historical benchmark: '}
                                        {xLabel}
                                        {formatNumber(point.x)}
                                        {', '}
                                        {yLabel}
                                        {formatNumber(point.y)}
                                      </title>
                                    </path>
                                  ) : (
                                    <circle
                                      cx={cx}
                                      cy={cy}
                                      r={point.is_champion ? 7 : 5}
                                      fill={
                                        point.color ??
                                        (point.is_champion
                                          ? 'var(--color-chart-bar-champion)'
                                          : 'var(--color-primary)')
                                      }
                                      stroke={
                                        point.color ??
                                        (point.is_champion
                                          ? 'var(--color-chart-bar-champion)'
                                          : 'var(--color-border)')
                                      }
                                      strokeWidth={point.is_champion ? 2 : 1}
                                      opacity={point.is_champion ? 1 : 0.9}
                                      aria-label={`${point.name}: ${xLabel} ${formatNumber(point.x)}, ${yLabel} ${formatNumber(point.y)}`}
                                    >
                                      <title>
                                        {point.name}
                                        {': '}
                                        {xLabel}
                                        {formatNumber(point.x)}
                                        {', '}
                                        {yLabel}
                                        {formatNumber(point.y)}
                                      </title>
                                    </circle>
                                  )}
                                </>
                              );
                            })()}
                          </Fragment>
                        ))
                      : null}
                  </>
                )}
              ></ScatterChart>
            </KeyedContent>
          ) : (
            <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
              {' No scored runs with both metrics available. '}
            </div>
          )}
        </div>
      </section>
    );
  })();
}
