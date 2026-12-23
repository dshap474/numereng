/** Numeric research plots with GPU data, shared chart tokens, and SVG annotations. */
import type { SeriesConfig } from '@chartgpu/chartgpu';
import { type ReactNode, useMemo, useState } from 'react';
import { gpuPlotOption } from '../core/gpuOption';
import { NumerengGpuChart } from '../core/NumerengGpuChart';
import { useChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import { NumericChartHover } from './NumericChartHover';
import { type NumericHoverPoint, numericHoverIndex } from './numericHoverIndex';
import './NumericChart.css';

export interface NumericSeries<T> {
  key: string;
  value?: string | undefined;
  label?: string;
  color?: string | undefined;
  data?: readonly T[];
  props?: { opacity?: number; strokeWidth?: number };
}
export interface ChartState<T = object> {
  width: number;
  height: number;
  xDomain: [number, number];
  yDomain: [number, number];
  xScale: (value: number | Date) => number;
  yScale: (value: number) => number;
  tooltip?: { data: T; x: number; y: number };
  series: { visibleSeries: readonly NumericSeries<T>[] };
}
export interface NumericAxis {
  label?: string;
  ticks?: number;
  tickSpacing?: number;
  format?: string | ((value: never) => string);
  tickLabelProps?: Record<string, unknown>;
  labelProps?: Record<string, unknown>;
}
export interface NumericChartProps<T extends object> {
  data: readonly T[];
  x: string;
  y?: string;
  series?: readonly NumericSeries<T>[];
  xDomain?: [number, number] | undefined;
  yDomain?: [number, number] | undefined;
  xScale?: unknown;
  xReverse?: boolean;
  height?: number | string;
  orientation?: 'horizontal' | 'vertical';
  padding?: Partial<{ top: number; right: number; bottom: number; left: number }>;
  axis?: boolean;
  grid?: boolean | Record<string, unknown>;
  props?: { xAxis?: NumericAxis; yAxis?: NumericAxis; [key: string]: unknown };
  tooltip?: boolean | ((input: { context: ChartState<T> }) => ReactNode);
  marks?: (input: { context: ChartState<T> }) => ReactNode;
  belowMarks?: (input: { context: ChartState<T> }) => ReactNode;
  children?: ReactNode | (() => ReactNode);
}
export interface NumericTooltipProps<T> {
  context: ChartState<T>;
  children?: ReactNode | ((value: { data: T | undefined }) => ReactNode);
}
function TooltipRoot<T>({ context, children }: NumericTooltipProps<T>) {
  return (
    <>{typeof children === 'function' ? children({ data: context.tooltip?.data }) : children}</>
  );
}
export const Tooltip = { Root: TooltipRoot };
const EMPTY_SERIES: readonly NumericSeries<never>[] = [];
function valueAt<T extends object>(row: T, key: string): unknown {
  return (row as Record<string, unknown>)[key];
}
function numeric(value: unknown): number {
  return value instanceof Date ? value.getTime() : typeof value === 'number' ? value : NaN;
}
function domain(values: readonly number[], requested?: [number, number]): [number, number] {
  if (requested) return [...requested];
  let min = Infinity,
    max = -Infinity;
  for (const value of values) {
    if (Number.isFinite(value)) {
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
  }
  if (!Number.isFinite(min)) return [0, 1];
  const pad = (max - min || Math.max(Math.abs(min), 1) * 0.1) * 0.05;
  return [min - pad, max + pad];
}
function unit(value: number, range: [number, number]): number {
  return (value - range[0]) / (range[1] - range[0] || 1);
}
function formatTick(value: number, axis: NumericAxis | undefined, dates: boolean): string {
  if (typeof axis?.format === 'function')
    return axis.format((dates ? new Date(value) : value) as never);
  if (dates) return new Date(value).toISOString().slice(0, 10);
  if (axis?.format === 'integer') return Math.round(value).toLocaleString();
  return Math.abs(value) >= 100
    ? value.toLocaleString(undefined, { maximumFractionDigits: 0 })
    : Number(value.toPrecision(3)).toString();
}
export function NumericChart<T extends object>({
  data,
  x,
  y,
  series = EMPTY_SERIES,
  xDomain,
  yDomain,
  height = '100%',
  padding,
  axis = true,
  grid = true,
  props,
  tooltip,
  marks,
  belowMarks,
  xReverse = false,
  kind,
}: NumericChartProps<T> & { kind: 'line' | 'scatter' | 'area' | 'bar' }) {
  const theme = useChartTheme();
  const [size, setSize] = useState({ width: 600, height: 300 });
  const inset = { top: 12, right: 16, bottom: 36, left: 56, ...padding };
  const width = Math.max(1, size.width - inset.left - inset.right),
    plotHeight = Math.max(1, size.height - inset.top - inset.bottom);
  const model = useMemo(() => {
    const resolved: (NumericSeries<T> & { data: readonly T[] })[] = series.length
      ? series.map((item) => ({ ...item, data: item.data ?? data }))
      : [{ key: 'data', value: y, data, color: theme.palette[0] }];
    const rows = resolved.flatMap((item) => item.data);
    const xd = domain(
      rows.map((row) => numeric(valueAt(row, x))),
      xDomain,
    );
    if (xReverse) xd.reverse();
    const yd = domain(
      resolved.flatMap((item) =>
        item.data.map((row) => numeric(valueAt(row, item.value ?? y ?? 'y'))),
      ),
      yDomain,
    );
    const layers: SeriesConfig[] = marks
      ? []
      : resolved.map((item, index) => ({
          type: kind === 'scatter' ? 'scatter' : 'line',
          name: item.label ?? item.key,
          data: item.data.map(
            (row) =>
              [
                unit(numeric(valueAt(row, x)), xd),
                unit(numeric(valueAt(row, item.value ?? y ?? 'y')), yd),
              ] as const,
          ),
          color: resolveCssColor(
            item.color ?? theme.palette[index % theme.palette.length] ?? '#e6c07b',
          ),
          ...(kind === 'scatter'
            ? { symbolSize: 6 }
            : {
                lineStyle: {
                  width: item.props?.strokeWidth ?? 1.5,
                  opacity: item.props?.opacity ?? 0.9,
                },
                ...(kind === 'area' ? { areaStyle: { opacity: 0.18 } } : {}),
              }),
        }));
    return {
      resolved,
      xd,
      yd,
      layers,
      dates: data[0] != null && valueAt(data[0], x) instanceof Date,
    };
  }, [data, x, y, series, xDomain, yDomain, xReverse, kind, !!marks, theme]);
  const option = useMemo(
    () => gpuPlotOption(theme, { grid: inset, series: model.layers }),
    [theme, model.layers, inset.top, inset.right, inset.bottom, inset.left],
  );
  const context: ChartState<T> = {
    width,
    height: plotHeight,
    xDomain: model.xd,
    yDomain: model.yd,
    xScale: (value) => unit(Number(value), model.xd) * width,
    yScale: (value) => (1 - unit(value, model.yd)) * plotHeight,
    series: { visibleSeries: model.resolved },
  };
  const hoverIndex = useMemo(() => {
    const points: NumericHoverPoint<T>[] = [];
    model.resolved.forEach((item, seriesIndex) => {
      const color = item.color ?? theme.palette[seriesIndex % theme.palette.length] ?? '#e6c07b';
      for (const row of item.data) {
        const px = unit(numeric(valueAt(row, x)), model.xd) * width;
        const py = (1 - unit(numeric(valueAt(row, item.value ?? y ?? 'y')), model.yd)) * plotHeight;
        if (
          Number.isFinite(px) &&
          Number.isFinite(py) &&
          px >= 0 &&
          px <= width &&
          py >= 0 &&
          py <= plotHeight
        ) {
          points.push({
            row,
            x: px,
            y: py,
            series: seriesIndex,
            color,
            opacity: item.props?.opacity ?? 1,
          });
        }
      }
    });
    return numericHoverIndex(points, kind === 'scatter');
  }, [model, width, plotHeight, x, y, kind, theme]);
  const ticks = (range: [number, number], count = 6) =>
    Array.from(
      { length: Math.max(2, count) },
      (_, index) => range[0] + ((range[1] - range[0]) * index) / (Math.max(2, count) - 1),
    );
  return (
    <NumerengGpuChart
      option={option}
      ariaLabel={`${props?.yAxis?.label ?? 'Value'} by ${props?.xAxis?.label ?? x}`}
      height={height}
      className="nui-numeric-chart"
      interactive
      onResize={(nextWidth, nextHeight) =>
        setSize((previous) =>
          previous.width === nextWidth && previous.height === nextHeight
            ? previous
            : { width: nextWidth, height: nextHeight },
        )
      }
    >
      <svg className="nui-numeric-overlay" width="100%" height="100%" aria-hidden="true">
        <g transform={`translate(${inset.left},${inset.top})`}>
          {axis &&
            ticks(model.yd, props?.yAxis?.ticks).map((tick) => (
              <g key={tick} transform={`translate(0,${context.yScale(tick)})`}>
                {grid && (
                  <line x1={0} x2={width} stroke="var(--numereng-chart-border)" opacity={0.5} />
                )}
                <text x={-9} dy="0.32em" textAnchor="end">
                  {formatTick(tick, props?.yAxis, false)}
                </text>
              </g>
            ))}
          {axis &&
            ticks(model.xd, props?.xAxis?.ticks).map((tick) => (
              <text key={tick} x={context.xScale(tick)} y={plotHeight + 18} textAnchor="middle">
                {formatTick(tick, props?.xAxis, model.dates)}
              </text>
            ))}
          {props?.xAxis?.label && (
            <text x={width / 2} y={plotHeight + 35} textAnchor="middle">
              {props.xAxis.label}
            </text>
          )}
          {props?.yAxis?.label && (
            <text
              transform={`translate(${-inset.left + 12},${plotHeight / 2}) rotate(-90)`}
              textAnchor="middle"
            >
              {props.yAxis.label}
            </text>
          )}
        </g>
      </svg>
      <NumericChartHover
        context={context}
        index={hoverIndex}
        inset={inset}
        scatter={kind === 'scatter'}
        marks={marks}
        belowMarks={belowMarks}
        tooltip={
          tooltip === false
            ? false
            : (hoverContext, hit) =>
                typeof tooltip === 'function' ? (
                  tooltip({ context: hoverContext })
                ) : (
                  <div className="nui-numeric-default-tooltip">
                    <strong>
                      {formatTick(numeric(valueAt(hit.row, x)), props?.xAxis, model.dates)}
                    </strong>
                    {hit.points.map((point) => {
                      const item = model.resolved[point.series];
                      return (
                        <div key={point.series}>
                          <span style={{ color: point.color }}>
                            {item?.label ?? item?.key ?? y ?? 'Value'}
                          </span>
                          <span>
                            {formatTick(
                              numeric(valueAt(point.row, item?.value ?? y ?? 'y')),
                              props?.yAxis,
                              false,
                            )}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )
        }
      />
    </NumerengGpuChart>
  );
}
export function LineChart<T extends object>(props: NumericChartProps<T>) {
  return <NumericChart {...props} kind="line" />;
}
export function AreaChart<T extends object>(props: NumericChartProps<T>) {
  return <NumericChart {...props} kind="area" />;
}
export function ScatterChart<T extends object>(props: NumericChartProps<T>) {
  return <NumericChart {...props} kind="scatter" />;
}

// Category bars use the kit's established category renderer and its shared hover/legend behavior.
import { CategoryBars } from './CategoryBars';
export function BarChart<T extends object>({
  data,
  x,
  y = 'label',
  height = '100%',
}: NumericChartProps<T>) {
  const categories = useMemo(() => data.map((row) => String(valueAt(row, y) ?? '')), [data, y]);
  const series = useMemo(
    () => [
      {
        name: x,
        values: data.map((row) => {
          const value = numeric(valueAt(row, x));
          return Number.isFinite(value) ? value : null;
        }),
      },
    ],
    [data, x],
  );
  return (
    <CategoryBars
      categories={categories}
      series={series}
      height={height}
      ariaLabel="Composite score bar chart"
    />
  );
}
