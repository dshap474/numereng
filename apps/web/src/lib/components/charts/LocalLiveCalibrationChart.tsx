import { type ChartState, ScatterChart, Tooltip } from 'numereng-ui/charts/numeric';
import { Fragment, useMemo } from 'react';
import { KeyedContent, parseStyle } from '$lib/react/view';
import { formatShortDate as formatDate } from '../submissions/format';

// ----------------------------------------------------------------------- //
// Chart data and metric scales
// ----------------------------------------------------------------------- //

export interface CalibrationPoint {
  id: string;
  modelName: string;
  detailLabel?: string | null;
  target?: string | null;
  confidence?: string | null;
  liveStartedAt?: string | null;
  x: number;
  y: number;
}
interface Props {
  points: CalibrationPoint[];
  xLabel: string;
  yLabel: string;
  className?: string;
}
export default function LocalLiveCalibrationChart(props: Props) {
  function formatNumber(value: number | null | undefined, digits = 4): string {
    if (typeof value !== 'number' || !Number.isFinite(value)) return 'n/a';
    return value.toFixed(digits);
  }
  function confidenceText(value: unknown): string {
    if (typeof value !== 'string' || !value.trim()) return 'waiting';
    return value.replaceAll('_', ' ');
  }
  function targetKey(point: CalibrationPoint): string {
    return point.target ?? 'unknown';
  }
  function targetLabel(value: string): string {
    return value.replaceAll('_', ' ');
  }
  function targetColor(value: string): string {
    return TARGET_COLORS.get(value) ?? FALLBACK_COLOR;
  }
  function paddedDomain(values: number[], includeZero = false): [number, number] {
    const min = Math.min(...values);
    const max = Math.max(...values);
    const baseMin = includeZero ? Math.min(min, 0) : min;
    const baseMax = includeZero ? Math.max(max, 0) : max;
    if (baseMin === baseMax) {
      const padding = Math.max(Math.abs(baseMin) * 0.12, 0.001);
      return [baseMin - padding, baseMax + padding];
    }
    const padding = (baseMax - baseMin) * 0.12;
    return [baseMin - padding, baseMax + padding];
  }
  const { points, xLabel, yLabel, className } = props;
  const TARGET_COLORS = new Map([
    ['ender20', '#7dd3fc'],
    ['ender60', '#38bdf8'],
    ['cyrusd20', '#c4b5fd'],
    ['cyrusd60', '#a78bfa'],
    ['cross_scope', '#f0abfc'],
  ]);
  const FALLBACK_COLOR = '#e5e7eb';
  const paddedDomains = useMemo(() => {
    if (points.length === 0) return null;
    return {
      xDomain: paddedDomain(points.map((point) => point.x)),
      yDomain: paddedDomain(
        points.map((point) => point.y),
        true,
      ),
    };
  }, [points]);
  const targetLegend = useMemo(() => {
    const values = [...new Set(points.map(targetKey))].sort();
    return values.map((value) => ({
      value,
      label: targetLabel(value),
      color: targetColor(value),
    }));
  }, [points]);
  const regression = useMemo(() => {
    if (points.length < 3) return null;
    const n = points.length;
    const meanX = points.reduce((sum, point) => sum + point.x, 0) / n;
    const meanY = points.reduce((sum, point) => sum + point.y, 0) / n;
    const sxx = points.reduce((sum, point) => sum + (point.x - meanX) ** 2, 0);
    const sxy = points.reduce((sum, point) => sum + (point.x - meanX) * (point.y - meanY), 0);
    if (sxx === 0) return null;
    const slope = sxy / sxx;
    const intercept = meanY - slope * meanX;
    const xValues = points.map((point) => point.x);
    const x1 = Math.min(...xValues);
    const x2 = Math.max(...xValues);
    return {
      x1,
      y1: slope * x1 + intercept,
      x2,
      y2: slope * x2 + intercept,
    };
  }, [points]);
  const chartAxisProps = useMemo(
    () => ({
      xAxis: {
        label: xLabel,
        ticks: 7,
        tickSpacing: 96,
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
        tickSpacing: 58,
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
    const pointTooltip = ({ context }: { context: ChartState<CalibrationPoint> }) =>
      (() => {
        const point = context.tooltip?.data as CalibrationPoint | undefined;
        return (
          <>
            {point ? (
              <Tooltip.Root context={context}>
                {() => (
                  <>
                    <div className="min-w-[280px] max-w-[340px] space-y-2 text-xs">
                      <div className="font-mono font-medium">{point.modelName}</div>
                      <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px]">
                        <span className="text-muted-foreground">{xLabel}</span>
                        <span className="tabular-nums">{formatNumber(point.x)}</span>
                        <span className="text-muted-foreground">{yLabel}</span>
                        <span className="tabular-nums">{formatNumber(point.y)}</span>
                        <span className="text-muted-foreground">{'Rows'}</span>
                        <span>{point.detailLabel ?? 'n/a'}</span>
                        <span className="text-muted-foreground">{'Confidence'}</span>
                        <span>{confidenceText(point.confidence)}</span>
                        <span className="text-muted-foreground">{'Live Since'}</span>
                        <span>{formatDate(point.liveStartedAt)}</span>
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
      <div
        role="img"
        aria-label="Local vs live calibration scatter plot"
        className={[
          `flex h-[440px] min-w-0 flex-col overflow-hidden rounded-md border border-white/8 bg-white/[0.018] ${className ?? ''}`,
        ]
          .filter(Boolean)
          .join(' ')}
      >
        {points.length > 0 ? (
          <>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-white/6 px-4 py-2">
              <span className="text-[11px] uppercase tracking-[0.16em] text-muted-foreground">
                {'Target'}
              </span>
              {targetLegend.length
                ? Array.from(targetLegend).map((target, __index) => (
                    <Fragment key={target.value}>
                      <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{
                            ...parseStyle(`background:${target.color}`),
                          }}
                        ></span>
                        <span>{target.label}</span>
                      </span>
                    </Fragment>
                  ))
                : null}
              <span className="ml-auto hidden text-xs text-muted-foreground md:inline">
                {'zero line shown for live metric'}
              </span>
            </div>
            <KeyedContent identity={`${xLabel}:${yLabel}:${points.length}`}>
              <div className="min-h-0 flex-1">
                <ScatterChart
                  data={points}
                  x="x"
                  y="y"
                  xDomain={paddedDomains?.xDomain}
                  yDomain={paddedDomains?.yDomain}
                  padding={{
                    top: 18,
                    right: 24,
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
                      <line
                        x1={context.xScale(paddedDomains?.xDomain[0] ?? 0)}
                        y1={context.yScale(0)}
                        x2={context.xScale(paddedDomains?.xDomain[1] ?? 0)}
                        y2={context.yScale(0)}
                        stroke="rgba(255,255,255,0.2)"
                        strokeWidth="1"
                        strokeDasharray="3 3"
                      ></line>
                      {regression ? (
                        <line
                          x1={context.xScale(regression.x1)}
                          y1={context.yScale(regression.y1)}
                          x2={context.xScale(regression.x2)}
                          y2={context.yScale(regression.y2)}
                          stroke="rgba(56,189,248,0.52)"
                          strokeWidth="1.5"
                          strokeDasharray="6 4"
                        ></line>
                      ) : null}
                      {points.length
                        ? Array.from(points).map((point, __index) => (
                            <Fragment key={point.id}>
                              <circle
                                cx={context.xScale(point.x)}
                                cy={context.yScale(point.y)}
                                r="5.5"
                                fill={targetColor(targetKey(point))}
                                stroke="var(--color-background)"
                                strokeWidth="1.5"
                                opacity="0.92"
                              ></circle>
                            </Fragment>
                          ))
                        : null}
                    </>
                  )}
                ></ScatterChart>
              </div>
            </KeyedContent>
          </>
        ) : (
          <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
            {' No models match the current filters. '}
          </div>
        )}
      </div>
    );
  })();
}
