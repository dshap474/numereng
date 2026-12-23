/**
 * LineChart -> ChartGPU: per-series geometry (steps, smoothing, horizontal area gradients as
 * flat-colour slices, benchmark dashes) and the option ChartGPU renders. Geometry is built
 * once per data change; dashes once per plot resize; a focus change only rebuilds the
 * small option object around the same typed arrays.
 *
 * Coordinates: plot units, x and y in [0, 1] across the plot (y bottom to top), for every
 * axis. Gridlines are 1px row bands on the primary ticks, under the series.
 *
 * USAGE:
 *   const geometry = lineGeometry(plot, dividesBelow);
 *   const dashes = lineDashes(plot, geometry, plotWidth, plotHeight);
 *   const option = lineGpuOption({ theme, plot, geometry, dashes, insets, plotHeight, focus, xBands });
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';

import { valueUnit } from '../core/axisScale';
import { dashPolyline, linePolyline } from '../core/gpuGeometry';
import {
  gpuColor,
  gpuHorizontalRule,
  gpuPlotOption,
  gpuStrokeWidth,
  parseCssRgba,
  type Rgba,
  rgbaString,
} from '../core/gpuOption';
import type { NumerengChartTheme } from '../hooks/useChartTheme';
import type { LineInsets } from './lineLayout';
import { type LinePlot, type LinePlotSeries, plotUnitX, plotUnitY } from './lineModel';
import type { NumerengXBand, NumerengYBand } from './lineSeries';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface LineAreaSlice {
  data: Float32Array;
  color: string;
  alpha: number;
}

export interface LineSeriesGeometry {
  key: string;
  /** Plot-unit polyline (x, y in [0, 1]); dashed lines are cut from it on resize. */
  line: Float32Array;
  areas: readonly LineAreaSlice[];
  /** Area floor in plot units. */
  baseline: number;
}

export interface LineGeometry {
  /**
   * Primary-tick gridlines as plot units, drawn as 1px row bands under the series on the
   * rows ECharts snaps them to (ChartGPU's own gridlines straddle two rows at half strength).
   */
  gridRules: readonly number[];
  series: readonly LineSeriesGeometry[];
}

export interface LineGpuOptionInput {
  theme: NumerengChartTheme;
  plot: LinePlot;
  geometry: LineGeometry;
  /** Dashed benchmark polylines by series key, in ChartGPU coordinates. */
  dashes: ReadonlyMap<string, Float32Array>;
  insets: LineInsets;
  /** Plot width and height in CSS pixels, for the 1px rules. */
  plotSize: readonly [number, number];
  /** Focus-fade multiplier per series key; missing keys are fully opaque. */
  focus: ReadonlyMap<string, number>;
  xBands: readonly NumerengXBand[] | undefined;
  /** Shaded value ranges on the primary axis. */
  yBands?: readonly NumerengYBand[] | undefined;
  /** Dashed reference line on the primary axis. */
  thresholdY: number | undefined;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** ECharts' 1.5px dashed stroke ([4w, 2w]) with its round caps grown into the gaps. */
const BENCHMARK_DASH: readonly [number, number] = [7.5, 1.5];
/** Flat-colour slices a horizontal area gradient is drawn with. */
const GRADIENT_SLICES = 64;
const BAND_OPACITY = 0.08;
/** CSS pixels the GPU viewport extends past the plot (half the 1.5px stroke, rounded up). */
const CLIP_BLEED = 1;
/** The zero line reads as the axis origin: solid and brighter than the grid. */
const ZERO_LINE_OPACITY = 0.9;
const REFERENCE_LINE_OPACITY = 0.65;
/** ECharts' dashed 1px marker line. */
const REFERENCE_DASH: readonly [number, number] = [4, 2];

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

interface ParsedStop {
  offset: number;
  rgba: Rgba;
}

function parseGradientStops(stops: readonly { offset: number; color: string }[]): ParsedStop[] {
  const parsed = new Array<ParsedStop>(stops.length);
  for (let i = 0; i < stops.length; i += 1) {
    const stop = stops[i] as { offset: number; color: string };
    parsed[i] = { offset: stop.offset, rgba: parseCssRgba(stop.color) };
  }
  return parsed;
}

function gradientAtParsed(
  parsed: readonly ParsedStop[],
  t: number,
  startIdx: number,
): { rgba: Rgba; index: number } {
  const len = parsed.length;
  const first = parsed[0];
  if (!first) return { rgba: [0, 0, 0, 0], index: 0 };
  if (t <= first.offset) return { rgba: first.rgba, index: 1 };
  let index = Math.max(1, startIdx);
  while (index < len && t > (parsed[index] as ParsedStop).offset) index += 1;
  if (index >= len) return { rgba: (parsed[len - 1] as ParsedStop).rgba, index: len - 1 };
  const right = parsed[index] as ParsedStop;
  const left = parsed[index - 1] as ParsedStop;
  const span = right.offset - left.offset;
  const k = span > 0 ? (t - left.offset) / span : 1;
  // Premultiplied interpolation, as a canvas gradient blends.
  const la = left.rgba[3];
  const ra = right.rgba[3];
  const alpha = la + (ra - la) * k;
  if (!(alpha > 0)) return { rgba: [0, 0, 0, alpha], index };
  const invAlpha = 1 / alpha;
  const r0 = left.rgba[0] * la;
  const g0 = left.rgba[1] * la;
  const b0 = left.rgba[2] * la;
  return {
    rgba: [
      (r0 + (right.rgba[0] * ra - r0) * k) * invAlpha,
      (g0 + (right.rgba[1] * ra - g0) * k) * invAlpha,
      (b0 + (right.rgba[2] * ra - b0) * k) * invAlpha,
      alpha,
    ],
    index,
  };
}

/** The part of an arbitrary polyline inside [from, to], cut at the slice edges. */
function slicePolyline(line: Float32Array, from: number, to: number): Float32Array {
  const out: number[] = [];
  const len = line.length;
  for (let index = 0; index < len; index += 2) {
    const x = line[index] as number;
    const y = line[index + 1] as number;
    if (Number.isNaN(y)) {
      if (x >= from && x <= to) out.push(x, y);
      continue;
    }
    if (x >= from && x <= to) out.push(x, y);
    if (index + 3 >= len) continue;
    const nextX = line[index + 2] as number;
    const nextY = line[index + 3] as number;
    if (Number.isNaN(nextY) || nextX === x) continue;
    const invDx = 1 / (nextX - x);
    const dy = nextY - y;
    if (x < nextX) {
      if (x < from && nextX > from) out.push(from, y + dy * ((from - x) * invDx));
      if (x < to && nextX > to) out.push(to, y + dy * ((to - x) * invDx));
    } else {
      if (x > to && nextX < to) out.push(to, y + dy * ((to - x) * invDx));
      if (x > from && nextX < from) out.push(from, y + dy * ((from - x) * invDx));
    }
  }
  return Float32Array.from(out);
}

/** Single-pass O(N) partition of a monotonically non-decreasing polyline into `slices` x-bands. */
function sliceSortedPolyline(
  line: Float32Array,
  start: number,
  span: number,
  slices: number,
): Float32Array[] {
  const edges = new Float64Array(slices + 1);
  for (let s = 0; s <= slices; s += 1) edges[s] = start + (span * s) / slices;
  const bufs = new Array<number[]>(slices);
  for (let s = 0; s < slices; s += 1) bufs[s] = [];
  const invSpan = slices / span;
  const len = line.length;

  for (let index = 0; index < len; index += 2) {
    const x = line[index] as number;
    const y = line[index + 1] as number;
    const inRange = x >= start && x <= (edges[slices] as number);
    let bucket = -1;
    if (inRange) {
      bucket = Math.floor((x - start) * invSpan);
      if (bucket < 0) bucket = 0;
      else if (bucket >= slices) bucket = slices - 1;
      // Guard floating-point edge rounding so `x` lands in every slice containing it.
      while (bucket > 0 && x < (edges[bucket] as number)) bucket -= 1;
      while (bucket < slices - 1 && x > (edges[bucket + 1] as number)) bucket += 1;
      if (bucket > 0 && x === (edges[bucket] as number)) {
        (bufs[bucket - 1] as number[]).push(x, y);
      }
      (bufs[bucket] as number[]).push(x, y);
      if (bucket < slices - 1 && x === (edges[bucket + 1] as number)) {
        (bufs[bucket + 1] as number[]).push(x, y);
      }
    }
    if (Number.isNaN(y) || index + 3 >= len) continue;
    const nextX = line[index + 2] as number;
    const nextY = line[index + 3] as number;
    if (Number.isNaN(nextY) || nextX <= x) continue;
    // Emit crossings for all slice boundaries strictly between x and nextX.
    let edgeIdx = bucket >= 0 ? bucket + 1 : 0;
    while (edgeIdx <= slices && (edges[edgeIdx] as number) <= x) edgeIdx += 1;
    const invDx = 1 / (nextX - x);
    const dy = nextY - y;
    while (edgeIdx <= slices && (edges[edgeIdx] as number) < nextX) {
      const edge = edges[edgeIdx] as number;
      const cy = y + dy * ((edge - x) * invDx);
      if (edgeIdx > 0) (bufs[edgeIdx - 1] as number[]).push(edge, cy);
      if (edgeIdx < slices) (bufs[edgeIdx] as number[]).push(edge, cy);
      edgeIdx += 1;
    }
  }

  const result = new Array<Float32Array>(slices);
  for (let s = 0; s < slices; s += 1) {
    const src = bufs[s] as number[];
    const arr = new Float32Array(src.length);
    for (let i = 0; i < src.length; i += 1) arr[i] = src[i] as number;
    result[s] = arr;
  }
  return result;
}

function seriesGeometry(item: LinePlotSeries, plot: LinePlot): LineSeriesGeometry {
  const axis = plot.axes[item.axis] ?? plot.axes[0];
  const count = item.times.length;
  // The unit maps are inlined: a brush drag rebuilds every series on every frame.
  const [xStart, xEnd] = plot.xExtent ?? [0, 0];
  const xScale = xEnd === xStart ? 0 : 1 / (xEnd - xStart);
  const xOffset = xEnd === xStart ? 0.5 : -xStart * xScale;
  const log = axis?.scale.type === 'log';
  const [yLow, yHigh] = axis ? axis.scale.domain : [0, 1];
  const yStart = log ? Math.log10(yLow) : yLow;
  const ySpan = (log ? Math.log10(yHigh) : yHigh) - yStart;
  const inverse = axis?.inverse ?? false;
  const linearDirect = Boolean(axis) && !log;
  const yScale = ySpan === 0 ? 0 : inverse ? -1 / ySpan : 1 / ySpan;
  const yOffset = ySpan === 0 ? 0.5 : inverse ? 1 + yStart / ySpan : -yStart / ySpan;

  const times = item.times;
  const values = item.values;
  let line: Float32Array;
  if (item.mode === 'linear') {
    line = new Float32Array(count * 2);
    if (linearDirect) {
      for (let index = 0; index < count; index += 1) {
        const val = values[index] as number;
        line[index * 2] = (times[index] as number) * xScale + xOffset;
        line[index * 2 + 1] = Number.isFinite(val) ? val * yScale + yOffset : Number.NaN;
      }
    } else {
      for (let index = 0; index < count; index += 1) {
        const val = values[index] as number;
        line[index * 2] = (times[index] as number) * xScale + xOffset;
        if (!axis || !Number.isFinite(val)) {
          line[index * 2 + 1] = Number.NaN;
        } else {
          const unit = ySpan === 0 ? 0.5 : (Math.log10(val) - yStart) / ySpan;
          line[index * 2 + 1] = inverse ? 1 - unit : unit;
        }
      }
    }
  } else {
    const xs = new Float64Array(count);
    const ys = new Float64Array(count);
    if (linearDirect) {
      for (let index = 0; index < count; index += 1) {
        const val = values[index] as number;
        xs[index] = (times[index] as number) * xScale + xOffset;
        ys[index] = Number.isFinite(val) ? val * yScale + yOffset : Number.NaN;
      }
    } else {
      for (let index = 0; index < count; index += 1) {
        const val = values[index] as number;
        xs[index] = (times[index] as number) * xScale + xOffset;
        if (!axis || !Number.isFinite(val)) {
          ys[index] = Number.NaN;
        } else {
          const unit = ySpan === 0 ? 0.5 : (Math.log10(val) - yStart) / ySpan;
          ys[index] = inverse ? 1 - unit : unit;
        }
      }
    }
    line = linePolyline(xs, ys, item.mode);
  }
  const baseline =
    item.area && axis ? Math.max(0, Math.min(1, plotUnitY(axis, item.area.origin))) : 0;
  const areas: LineAreaSlice[] = [];
  const fill = item.area?.color;
  if (typeof fill === 'string') {
    const { color, alpha } = gpuColor(fill);
    areas.push({ data: line, color, alpha });
  } else if (fill) {
    let start = Number.POSITIVE_INFINITY;
    let end = Number.NEGATIVE_INFINITY;
    for (let index = 0; index < line.length; index += 2) {
      const y = line[index + 1] as number;
      if (Number.isNaN(y)) continue;
      const x = line[index] as number;
      if (x < start) start = x;
      if (x > end) end = x;
    }
    const span = end - start;
    if (span > 0) {
      const parsedStops = parseGradientStops(fill);
      const sliced = item.sorted ? sliceSortedPolyline(line, start, span, GRADIENT_SLICES) : null;
      let stopCursor = 1;
      for (let slice = 0; slice < GRADIENT_SLICES; slice += 1) {
        const sampled = gradientAtParsed(parsedStops, (slice + 0.5) / GRADIENT_SLICES, stopCursor);
        stopCursor = sampled.index;
        const [r, g, b, a] = sampled.rgba;
        const data = sliced
          ? (sliced[slice] as Float32Array)
          : slicePolyline(
              line,
              start + (span * slice) / GRADIENT_SLICES,
              start + (span * (slice + 1)) / GRADIENT_SLICES,
            );
        areas.push({
          data,
          color: rgbaString([r, g, b, 1]),
          alpha: a,
        });
      }
    }
  }
  return { key: item.key, line, areas, baseline };
}

/**
 * Plot units of the primary ticks on the axis' tick ladder (off-ladder fixed ends get no
 * gridline, as in ECharts). A pane above a shared axis drops its bottom gridline: the pane
 * divider draws that rule.
 */
function primaryGridRules(plot: LinePlot, dividesBelow: boolean): number[] {
  const primary = plot.axes[0];
  if (!primary) return [];
  const { domain, interval, type, ladder } = primary.scale;
  if (ladder) {
    return ladder
      .map((tick) => valueUnit(primary.scale, tick))
      .filter((unit) => !(dividesBelow && unit < 1e-9))
      .map((unit) => (primary.inverse ? 1 - unit : unit));
  }
  const scaled = (value: number) => (type === 'log' ? Math.log10(value) : value);
  const low = scaled(domain[0]) / interval;
  const high = scaled(domain[1]) / interval;
  if (!(high > low)) return [];
  const rules: number[] = [];
  const first = Math.ceil(low - 1e-9);
  for (let tick = first; tick <= high + 1e-9; tick += 1) {
    const unit = (tick - low) / (high - low);
    if (dividesBelow && unit < 1e-9) continue;
    rules.push(primary.inverse ? 1 - unit : unit);
  }
  return rules;
}

export function lineGeometry(plot: LinePlot, dividesBelow: boolean): LineGeometry {
  return {
    gridRules: primaryGridRules(plot, dividesBelow),
    series: plot.series.map((item) => seriesGeometry(item, plot)),
  };
}

/** Benchmark polylines cut into ECharts' dash rhythm for a plot of this pixel size. */
export function lineDashes(
  plot: LinePlot,
  geometry: LineGeometry,
  width: number,
  height: number,
): ReadonlyMap<string, Float32Array> {
  const dashes = new Map<string, Float32Array>();
  plot.series.forEach((item, index) => {
    const shape = geometry.series[index];
    if (!item.benchmark || !shape || width <= 0 || height <= 0) return;
    dashes.set(item.key, dashPolyline(shape.line, width, height, BENCHMARK_DASH));
  });
  return dashes;
}

// --------------------------------------------------------------------------- #
// Option
// --------------------------------------------------------------------------- #

/**
 * Everything under the data, bottom up as ECharts layers it: gridlines on the primary
 * ticks, the x-bands (hung on the first series, so drawn only while one is plotted), then
 * the solid zero line and the dashed reference line while a series sits on the primary axis.
 */
function underlay(
  theme: NumerengChartTheme,
  plot: LinePlot,
  geometry: LineGeometry,
  plotTop: number,
  [plotWidth, plotHeight]: readonly [number, number],
  xBands: readonly NumerengXBand[] | undefined,
  thresholdY: number | undefined,
  yBands: readonly NumerengYBand[] | undefined,
): SeriesConfig[] {
  const frame = { plotTop, plotHeight, plotWidth };
  const rules: SeriesConfig[] = geometry.gridRules.map((unit) =>
    gpuHorizontalRule({ ...frame, unit, color: theme.grid, opacity: theme.gridOpacity }),
  );
  if (plot.series.length > 0) {
    for (const band of xBands ?? []) {
      const { color, alpha } = gpuColor(band.color);
      // Clamped to the plot: the GPU viewport bleeds a pixel past it for line strokes.
      const edges = [band.from.getTime(), band.to.getTime()].map((time) =>
        Math.max(0, Math.min(1, plotUnitX(plot, time))),
      ) as [number, number];
      if (edges[0] === edges[1]) continue;
      rules.push({
        type: 'area',
        sampling: 'none',
        data: new Float32Array([Math.min(...edges), 1, Math.max(...edges), 1]),
        baseline: 0,
        color,
        areaStyle: { color, opacity: (band.opacity ?? BAND_OPACITY) * alpha },
      });
    }
  }
  const primary = plot.axes[0];
  if (!primary || !plot.series.some((item) => item.axis === 0)) return rules;
  for (const band of yBands ?? []) {
    const { color, alpha } = gpuColor(band.color);
    const edges = [band.from, band.to].map((value) =>
      Math.max(0, Math.min(1, plotUnitY(primary, value))),
    ) as [number, number];
    if (edges[0] === edges[1]) continue;
    const top = Math.max(...edges);
    rules.push({
      type: 'area',
      sampling: 'none',
      data: new Float32Array([0, top, 1, top]),
      baseline: Math.min(...edges),
      color,
      areaStyle: { color, opacity: (band.opacity ?? BAND_OPACITY) * alpha },
    });
  }
  if (plot.zeroLine) {
    rules.push(
      gpuHorizontalRule({
        ...frame,
        unit: plotUnitY(primary, 0),
        color: theme.frame,
        opacity: ZERO_LINE_OPACITY,
      }),
    );
  }
  if (thresholdY != null) {
    rules.push(
      gpuHorizontalRule({
        ...frame,
        unit: plotUnitY(primary, thresholdY),
        color: theme.frame,
        opacity: REFERENCE_LINE_OPACITY,
        dash: REFERENCE_DASH,
      }),
    );
  }
  return rules;
}

export function lineGpuOption({
  theme,
  plot,
  geometry,
  dashes,
  insets,
  plotSize,
  focus,
  xBands,
  yBands,
  thresholdY,
}: LineGpuOptionInput): ChartGPUOptions {
  const width = gpuStrokeWidth(theme.lineWidth);
  const series = underlay(theme, plot, geometry, insets.top, plotSize, xBands, thresholdY, yBands);
  plot.series.forEach((item, index) => {
    const shape = geometry.series[index];
    if (!shape) return;
    const level = focus.get(item.key) ?? 1;
    for (const area of shape.areas) {
      series.push({
        type: 'area',
        sampling: 'none',
        data: area.data,
        baseline: shape.baseline,
        color: area.color,
        areaStyle: { color: area.color, opacity: (item.area?.opacity ?? 0) * area.alpha * level },
      });
    }
    if (!item.showLine || item.single) return;
    const stroke = gpuColor(item.color);
    series.push({
      type: 'line',
      sampling: 'none',
      data: item.benchmark ? (dashes.get(item.key) ?? shape.line) : shape.line,
      color: stroke.color,
      lineStyle: { width, color: stroke.color, opacity: item.opacity * stroke.alpha * level },
    });
  });
  // ECharts clips a line series to the grid widened by half its stroke, so a segment on the
  // plot edge draws whole: the GPU viewport bleeds a pixel past the plot on every side.
  const [plotWidth, plotHeight] = plotSize;
  const bleedX = plotWidth > 0 ? CLIP_BLEED / plotWidth : 0;
  const bleedY = plotHeight > 0 ? CLIP_BLEED / plotHeight : 0;
  return gpuPlotOption(theme, {
    grid: {
      left: insets.left - CLIP_BLEED,
      right: insets.right - CLIP_BLEED,
      top: insets.top - CLIP_BLEED,
      bottom: insets.bottom - CLIP_BLEED,
    },
    xDomain: [-bleedX, 1 + bleedX],
    yDomain: [-bleedY, 1 + bleedY],
    series,
  });
}
