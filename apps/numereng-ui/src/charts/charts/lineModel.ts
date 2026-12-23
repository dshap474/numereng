/**
 * LineChart plot model: `buildLinePlot` resolves what ECharts used to resolve internally:
 * which value axis each series reads on, each axis' nice scale and ticks, the drawn
 * (decimated) samples, colours, area fills and the time ticks. Pure; no DOM, no GPU.
 *
 * USAGE:
 *   const plot = buildLinePlot({ plotted: normalizeLineSeries(series, hidden).plotted, ... });
 *   plot.axes[0].scale.ticks;           // primary value ticks
 *   plotUnitY(plot.axes[0], 42);        // 0 at the plot bottom, 1 at the top
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  type NiceValueScale,
  type NumerengValueScaleType,
  niceValueScale,
  valueUnit,
} from '../core/axisScale';
import type { NumerengPolylineMode } from '../core/gpuGeometry';
import { type TimeTick, timeScaleTicks } from '../core/timeScale';
import type { NumerengChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import type { NumerengSeries } from '../types/contracts';
import { extremeLabelVisibility } from './axisLabelWidth';
import { type NumerengInterpolation, resolveInterpolation } from './interpolation';
import { decimateLinePoints } from './lineDecimation';
import { axisIndexForSeries, type NumerengLineMark, type NumerengLineSeries } from './lineSeries';

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

export const BENCHMARK_OPACITY = 0.72;
/** Offset of a tertiary axis drawn beside a secondary one, as ECharts placed it. */
export const TERTIARY_AXIS_OFFSET = 72;

// --------------------------------------------------------------------------- #
// Plot model
// --------------------------------------------------------------------------- #

export type LineAxisRole = 'primary' | 'secondary' | 'tertiary' | 'benchmark';

export interface LineAxis {
  role: LineAxisRole;
  scale: NiceValueScale;
  inverse: boolean;
  /** Labels are drawn (and counted by the label-containing layout). */
  labels: boolean;
  format: (value: number) => string;
  name: string | undefined;
  /** Pixels right of the plot edge the axis line sits at (the tertiary offset). */
  offset: number;
  showMinLabel: boolean | undefined;
  showMaxLabel: boolean | undefined;
}

/** A horizontal gradient resolved to premultiplied-ready RGBA stops. */
export interface LineAreaFill {
  /** One CSS colour, or gradient stops across the series' x extent. */
  color: string | readonly { offset: number; color: string }[];
  opacity: number;
  /** Value the fill reaches down (or up) to, on the series' axis. */
  origin: number;
}

export interface LinePlotSeries {
  key: string;
  label: string;
  color: string;
  opacity: number;
  benchmark: boolean;
  axis: number;
  mode: NumerengPolylineMode;
  showLine: boolean;
  area: LineAreaFill | null;
  /** Drawn samples, sorted by time when `sorted`; NaN values are gaps. */
  times: Float64Array;
  values: Float64Array;
  sorted: boolean;
  /** The series has exactly one point, drawn as a 7px dot. */
  single: boolean;
  valueFormat: NumerengSeries['valueFormat'];
  marks: readonly NumerengLineMark[] | undefined;
}

export interface LinePlot {
  series: readonly LinePlotSeries[];
  /** Value axes in ECharts' order: primary, secondary?, tertiary?, benchmark?. */
  axes: readonly LineAxis[];
  /** Time extent of the x axis in ms, or null when nothing is plotted. */
  xExtent: readonly [number, number] | null;
  timeTicks: readonly TimeTick[];
  /** The primary axis spans zero, so a solid zero line is drawn. */
  zeroLine: boolean;
}

export interface LinePlotInput {
  plotted: readonly NumerengLineSeries[];
  theme: NumerengChartTheme;
  xDomain: readonly [Date, Date] | undefined;
  yDomain: readonly [number, number] | undefined;
  ySecondaryDomain: readonly [number, number] | undefined;
  yTertiaryDomain: readonly [number, number] | undefined;
  benchmarkDomain: readonly [number, number] | undefined;
  benchmarkScale: 'own' | 'primary' | 'shared';
  yScaleType: NumerengValueScaleType;
  benchmarkScaleType: NumerengValueScaleType;
  yAxisInverse: boolean;
  ySecondaryAxisInverse: boolean;
  ySplitNumber: number | undefined;
  formats: {
    primary: (value: number) => string;
    secondary: (value: number) => string;
    tertiary: (value: number) => string;
  };
  names: {
    primary: string | undefined;
    secondary: string | undefined;
    tertiary: string | undefined;
  };
  showYAxisLabels: boolean;
  visibleSecondaryAxis: boolean | undefined;
  visibleTertiaryAxis: boolean | undefined;
  thresholdY: number | undefined;
  interpolation: NumerengInterpolation | undefined;
  timeZone: 'local' | 'utc';
}

function extentOf(
  series: readonly LinePlotSeries[],
  axis: number,
  log: boolean,
): [number, number] | null {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let s = 0; s < series.length; s += 1) {
    const item = series[s] as LinePlotSeries;
    if (item.axis !== axis) continue;
    const values = item.values;
    const len = values.length;
    if (log) {
      for (let i = 0; i < len; i += 1) {
        const value = values[i] as number;
        if (!Number.isFinite(value) || value <= 0) continue;
        if (value < min) min = value;
        if (value > max) max = value;
      }
    } else {
      for (let i = 0; i < len; i += 1) {
        const value = values[i] as number;
        if (!Number.isFinite(value)) continue;
        if (value < min) min = value;
        if (value > max) max = value;
      }
    }
  }
  return Number.isFinite(min) ? [min, max] : null;
}

function resolveArea(
  item: NumerengLineSeries,
  color: string,
  opacity: number,
): Omit<LineAreaFill, 'origin'> | null {
  if (!item.area) return null;
  const source = item.areaColor ?? color;
  return {
    color:
      typeof source === 'string'
        ? resolveCssColor(source)
        : source.stops.map((stop) => ({
            offset: stop.offset,
            color: resolveCssColor(stop.color),
          })),
    opacity: item.areaOpacity ?? Math.min(opacity, 0.3),
  };
}

export function buildLinePlot(input: LinePlotInput): LinePlot {
  const { plotted, theme, benchmarkScale } = input;
  const hasSecondary = plotted.some((item) => item.axis === 'secondary' && !item.isBenchmark);
  const hasTertiary = plotted.some((item) => item.axis === 'tertiary' && !item.isBenchmark);
  const hasBenchmarkAxis = benchmarkScale !== 'shared' && plotted.some((item) => item.isBenchmark);
  const sharesScale = benchmarkScale !== 'own';
  let primaryRawMin = Number.POSITIVE_INFINITY;
  let primaryRawMax = Number.NEGATIVE_INFINITY;
  const series: LinePlotSeries[] = plotted.map((item, index) => {
    const color = item.isBenchmark
      ? resolveCssColor(theme.benchmark)
      : resolveCssColor(item.color ?? theme.palette[index % theme.palette.length] ?? theme.axis);
    const opacity = item.isBenchmark
      ? Math.min(item.opacity ?? BENCHMARK_OPACITY, BENCHMARK_OPACITY)
      : (item.opacity ?? 1);
    const { times, values, rawMin, rawMax } = decimateLinePoints(item.points, item.defined);
    const axisIndex =
      item.isBenchmark && benchmarkScale === 'shared'
        ? 0
        : axisIndexForSeries(item, hasSecondary, hasTertiary);
    if (!item.isBenchmark && axisIndex === 0) {
      if (rawMin < primaryRawMin) primaryRawMin = rawMin;
      if (rawMax > primaryRawMax) primaryRawMax = rawMax;
    }
    let sorted = true;
    const len = times.length;
    for (let k = 1; k < len; k += 1) {
      if (!((times[k] as number) >= (times[k - 1] as number))) {
        sorted = false;
        break;
      }
    }
    const area = resolveArea(item, color, opacity);
    return {
      key: item.key,
      label: item.label,
      color,
      opacity,
      benchmark: Boolean(item.isBenchmark),
      axis: axisIndex,
      mode: resolveInterpolation(item.interpolation, input.interpolation, item.curve),
      showLine: item.showLine !== false,
      area: area ? { ...area, origin: item.areaBaseline === 'zero' ? 0 : Number.NaN } : null,
      times,
      values,
      sorted,
      single: item.points.length === 1,
      valueFormat: item.valueFormat,
      marks: item.marks,
    };
  });
  const axis = (
    role: LineAxisRole,
    index: number,
    options: {
      type: NumerengValueScaleType;
      domain: readonly [number, number] | undefined;
      splitNumber?: number | undefined;
      inverse?: boolean;
      labels: boolean;
      format: (value: number) => string;
      name?: string | undefined;
      offset?: number;
    },
  ): LineAxis => {
    const extremes =
      role === 'benchmark'
        ? {}
        : extremeLabelVisibility(
            options.domain,
            options.type,
            ...(options.splitNumber === undefined ? [] : [options.splitNumber]),
          );
    return {
      role,
      scale: niceValueScale({
        extent: extentOf(series, index, options.type === 'log'),
        min: options.domain?.[0],
        max: options.domain?.[1],
        splitNumber: options.splitNumber,
        type: options.type,
      }),
      inverse: options.inverse ?? false,
      labels: options.labels,
      format: options.format,
      name: options.name,
      offset: options.offset ?? 0,
      showMinLabel: extremes.showMinLabel,
      showMaxLabel: extremes.showMaxLabel,
    };
  };
  const axes: LineAxis[] = [
    axis('primary', 0, {
      type: input.yScaleType,
      domain: input.yDomain,
      splitNumber: input.ySplitNumber,
      inverse: input.yAxisInverse,
      labels: input.showYAxisLabels,
      format: input.formats.primary,
      name: input.names.primary,
    }),
  ];
  if (hasSecondary)
    axes.push(
      axis('secondary', axes.length, {
        type: 'linear',
        domain: input.ySecondaryDomain,
        inverse: input.ySecondaryAxisInverse,
        labels: input.visibleSecondaryAxis ?? true,
        format: input.formats.secondary,
        name: input.names.secondary,
      }),
    );
  if (hasTertiary)
    axes.push(
      axis('tertiary', axes.length, {
        type: 'linear',
        domain: input.yTertiaryDomain,
        labels: input.visibleTertiaryAxis ?? true,
        format: input.formats.tertiary,
        name: input.names.tertiary,
        offset: hasSecondary ? TERTIARY_AXIS_OFFSET : 0,
      }),
    );
  if (hasBenchmarkAxis)
    axes.push(
      axis('benchmark', axes.length, {
        type: sharesScale ? input.yScaleType : input.benchmarkScaleType,
        domain: sharesScale ? input.yDomain : input.benchmarkDomain,
        labels: false,
        format: String,
      }),
    );
  // ECharts' `auto` area origin: zero clamped into the axis extent.
  for (const item of series) {
    if (!item.area || !Number.isNaN(item.area.origin)) continue;
    const [low, high] = axes[item.axis]?.scale.domain ?? [0, 1];
    item.area.origin =
      axes[item.axis]?.scale.type === 'log' ? low : Math.max(low, Math.min(high, 0));
  }
  let xMin = input.xDomain?.[0].getTime() ?? Number.POSITIVE_INFINITY;
  let xMax = input.xDomain?.[1].getTime() ?? Number.NEGATIVE_INFINITY;
  if (!input.xDomain) {
    for (let s = 0; s < series.length; s += 1) {
      const item = series[s] as LinePlotSeries;
      const times = item.times;
      const len = times.length;
      if (len === 0) continue;
      if (item.sorted) {
        const first = times[0] as number;
        const last = times[len - 1] as number;
        if (Number.isFinite(first)) {
          if (first < xMin) xMin = first;
          if (first > xMax) xMax = first;
        }
        if (Number.isFinite(last)) {
          if (last < xMin) xMin = last;
          if (last > xMax) xMax = last;
        }
      } else {
        for (let i = 0; i < len; i += 1) {
          const time = times[i] as number;
          if (!Number.isFinite(time)) continue;
          if (time < xMin) xMin = time;
          if (time > xMax) xMax = time;
        }
      }
    }
  }
  const xExtent: [number, number] | null = Number.isFinite(xMin) ? [xMin, xMax] : null;
  const zeroMin = input.yDomain ? Math.min(input.yDomain[0], input.yDomain[1]) : primaryRawMin;
  const zeroMax = input.yDomain ? Math.max(input.yDomain[0], input.yDomain[1]) : primaryRawMax;
  return {
    series,
    axes,
    xExtent,
    timeTicks: xExtent ? timeScaleTicks(xExtent, { utc: input.timeZone === 'utc' }) : [],
    zeroLine:
      input.yScaleType === 'linear' &&
      Number.isFinite(zeroMin) &&
      Number.isFinite(zeroMax) &&
      zeroMin < 0 &&
      zeroMax > 0 &&
      input.thresholdY !== 0,
  };
}

// --------------------------------------------------------------------------- #
// Coordinates
// --------------------------------------------------------------------------- #

/** Plot height fraction of `value` on `axis`: 0 at the plot bottom, 1 at the top. */
export function plotUnitY(axis: LineAxis, value: number): number {
  const unit = valueUnit(axis.scale, value);
  return axis.inverse ? 1 - unit : unit;
}

/** Plot width fraction of `time` on the plot's x extent. */
export function plotUnitX(plot: LinePlot, time: number): number {
  if (!plot.xExtent) return 0;
  const [start, end] = plot.xExtent;
  return end === start ? 0.5 : (time - start) / (end - start);
}
