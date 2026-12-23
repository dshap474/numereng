/**
 * Model and WebGPU option for StackedTimeChart: ECharts' same-sign stacking, the category
 * date axis (positions, auto label interval, hideOverlap), the value scale and the
 * ChartGPU series (gridlines, stacked area bands, bars, lines).
 *
 * USAGE:
 *   const model = stackedModel(dates, series, colors);
 *   const paths = stackedPaths(model);
 *   const option = stackedOption({ theme, model, paths, frame, lifted });
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';

import {
  hideOverlappingLabels,
  isNiceTick,
  type LabelSpan,
  type NiceValueScale,
  niceValueScale,
  valueUnit,
} from '../core/axisScale';
import { NUMERENG_CHART_LABEL_GAP } from '../core/geometry';
import { linePolyline } from '../core/gpuGeometry';
import { gpuColor, gpuPlotOption, gpuStrokeWidth } from '../core/gpuOption';
import type { NumerengChartTheme } from '../hooks/useChartTheme';
import { measureLabelWidth, measureSingleLabelWidth } from './axisLabelWidth';
import {
  horizontalRuleRect,
  liftColor,
  type PlotFrame,
  type PlotRect,
  rectBandSeries,
} from './barGpu';
import type { ChartTick } from './barOverlay';
import type { StackedTimeSeries } from './StackedTimeChart';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

/** One series' stacked extent per date in value space; NaN where it draws nothing. */
export interface StackedShape {
  kind: StackedTimeSeries['kind'];
  color: string;
  step: boolean;
  /** The stacked value (the drawn top). */
  top: Float64Array;
  /** What it stacks on (the area floor or bar base); 0 when it stacks on nothing. */
  over: Float64Array;
}

export interface StackedModel {
  count: number;
  /** Bars put dates at band centres; otherwise the first and last dates sit on the edges. */
  boundaryGap: boolean;
  /** Each date's x in plot units. */
  xs: Float64Array;
  shapes: StackedShape[];
  scale: NiceValueScale;
}

/** Plot-unit polylines for areas (interleaved `[x, floor, top]`) and strokes. */
export interface StackedPaths {
  bands: (Float32Array | null)[];
  lines: (Float32Array | null)[];
}

/** The plot in chart pixels plus its right and bottom insets. */
export interface StackedFrame extends PlotFrame {
  right: number;
  bottom: number;
}

export interface StackedOptionInput {
  theme: NumerengChartTheme;
  model: StackedModel;
  paths: StackedPaths;
  frame: StackedFrame;
  /** Series drawn in ECharts' hover emphasis (lifted colour, raised over the bars). */
  lifted: readonly boolean[];
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

export const AREA_OPACITY = 0.55;
/** ECharts' bar category gap here: the bar fills 70% of its date's band. */
const BAR_FILL = 0.7;
/** CSS pixels the GPU viewport extends past the plot, so edge strokes draw whole. */
const CLIP_BLEED = 1;

// --------------------------------------------------------------------------- #
// Model
// --------------------------------------------------------------------------- #

function finite(value: number | null | undefined): value is number {
  return value !== null && value !== undefined && Number.isFinite(value);
}

interface StackState {
  pos: Float64Array;
  neg: Float64Array;
  lastNonZero: Float64Array;
}

/**
 * ECharts' `dataStack` with the default `samesign` strategy: each value stacks on the latest
 * earlier series in its stack whose stacked value has the same sign.
 */
function stackShapes(
  count: number,
  series: readonly StackedTimeSeries[],
  colors: readonly string[],
): StackedShape[] {
  const byStack = new Map<string, StackState>();
  const shapes = new Array<StackedShape>(series.length);
  for (let index = 0; index < series.length; index += 1) {
    const item = series[index] as StackedTimeSeries;
    const top = new Float64Array(count).fill(Number.NaN);
    const over = new Float64Array(count).fill(Number.NaN);
    const values = item.values;
    if (item.stack === undefined) {
      for (let at = 0; at < count; at += 1) {
        const value = values[at];
        if (!finite(value)) continue;
        top[at] = value;
        over[at] = 0;
      }
    } else {
      let state = byStack.get(item.stack);
      if (!state) {
        state = {
          pos: new Float64Array(count),
          neg: new Float64Array(count),
          lastNonZero: new Float64Array(count),
        };
        byStack.set(item.stack, state);
      }
      const { pos, neg, lastNonZero } = state;
      for (let at = 0; at < count; at += 1) {
        const value = values[at];
        if (!finite(value)) continue;
        if (value > 0) {
          const base = pos[at] as number;
          const sum = value + base;
          top[at] = sum;
          over[at] = base;
          pos[at] = sum;
          lastNonZero[at] = sum;
        } else if (value < 0) {
          const base = neg[at] as number;
          const sum = value + base;
          top[at] = sum;
          over[at] = base;
          neg[at] = sum;
          lastNonZero[at] = sum;
        } else {
          const base = lastNonZero[at] as number;
          top[at] = base;
          over[at] = base;
        }
      }
    }
    shapes[index] = {
      kind: item.kind,
      color: colors[index] ?? '',
      step: Boolean(item.step),
      top,
      over,
    };
  }
  return shapes;
}

export function stackedModel(
  dates: readonly Date[],
  series: readonly StackedTimeSeries[],
  colors: readonly string[],
): StackedModel {
  const count = dates.length;
  const boundaryGap = series.some((item) => item.kind === 'bar');
  const xs = new Float64Array(count);
  if (boundaryGap) {
    const invCount = count > 0 ? 1 / count : 0;
    for (let index = 0; index < count; index += 1) xs[index] = (index + 0.5) * invCount;
  } else if (count > 1) {
    const invSpan = 1 / (count - 1);
    for (let index = 0; index < count; index += 1) xs[index] = index * invSpan;
  } else if (count === 1) {
    xs[0] = 0.5;
  }
  const shapes = stackShapes(count, series, colors);
  // A value axis without `scale` always holds zero.
  let low = 0;
  let high = 0;
  for (let s = 0; s < shapes.length; s += 1) {
    const topArr = (shapes[s] as StackedShape).top;
    for (let index = 0; index < count; index += 1) {
      const value = topArr[index] as number;
      if (Number.isNaN(value)) continue;
      if (value < low) low = value;
      if (value > high) high = value;
    }
  }
  return { count, boundaryGap, xs, shapes, scale: niceValueScale({ extent: [low, high] }) };
}

export function stackedPaths(model: StackedModel): StackedPaths {
  const { scale, shapes, xs, count } = model;
  const [yLow, yHigh] = scale.domain;
  const ySpan = yHigh - yLow;
  const yScale = ySpan === 0 ? 0 : 1 / ySpan;
  const yOffset = ySpan === 0 ? 0.5 : -yLow * yScale;
  const scratchTop = new Float64Array(count);
  const scratchOver = new Float64Array(count);
  const bands: (Float32Array | null)[] = new Array(shapes.length);
  const lines: (Float32Array | null)[] = new Array(shapes.length);
  for (let s = 0; s < shapes.length; s += 1) {
    const shape = shapes[s] as StackedShape;
    if (shape.kind === 'bar') {
      bands[s] = null;
      lines[s] = null;
      continue;
    }
    const mode = shape.step ? 'step-end' : 'linear';
    const rawTop = shape.top;
    for (let i = 0; i < count; i += 1) {
      const v = rawTop[i] as number;
      scratchTop[i] = Number.isNaN(v) ? Number.NaN : v * yScale + yOffset;
    }
    const top = linePolyline(xs, scratchTop, mode);
    lines[s] = top;
    if (shape.kind !== 'area') {
      bands[s] = null;
      continue;
    }
    const rawOver = shape.over;
    for (let i = 0; i < count; i += 1) {
      const v = rawOver[i] as number;
      scratchOver[i] = Number.isNaN(v) ? Number.NaN : v * yScale + yOffset;
    }
    const floor = linePolyline(xs, scratchOver, mode);
    const pointCount = top.length >>> 1;
    const band = new Float32Array(pointCount * 3);
    for (let point = 0; point < pointCount; point += 1) {
      const p2 = point * 2;
      const p3 = point * 3;
      band[p3] = top[p2] as number;
      band[p3 + 1] = floor[p2 + 1] as number;
      band[p3 + 2] = top[p2 + 1] as number;
    }
    bands[s] = band;
  }
  return { bands, lines };
}

/** The date column under chart x `x`: the band holding it, or the nearest point. */
export function stackedIndexAt(model: StackedModel, frame: PlotFrame, x: number): number {
  const { count } = model;
  const unit = (x - frame.left) / frame.width;
  const index = model.boundaryGap ? Math.floor(unit * count) : Math.round(unit * (count - 1));
  return Math.max(0, Math.min(count - 1, index));
}

// --------------------------------------------------------------------------- #
// Axis labels
// --------------------------------------------------------------------------- #

/**
 * Date labels as ECharts' category axis lays them out: the auto interval from the widest
 * sampled label (x1.3, at least 7px) over the date spacing, then hideOverlap.
 */
export function dateAxisTicks(
  labels: readonly string[],
  model: StackedModel,
  frame: PlotFrame,
  fontSize: number,
): ChartTick[] {
  const { count, xs } = model;
  if (count === 0 || frame.width <= 0) return [];
  const sampleStep = Math.max(1, Math.floor(count / 40));
  const samples: string[] = [];
  for (let index = 0; index < count; index += sampleStep) samples.push(labels[index] ?? '');
  const widest = Math.max(measureLabelWidth(samples, fontSize) * 1.3, 7);
  const spacing = count > 1 ? ((xs[1] as number) - (xs[0] as number)) * frame.width : frame.width;
  const interval = spacing > 0 ? Math.max(0, Math.floor(widest / spacing)) : 0;
  const shown: number[] = [];
  for (let index = 0; index < count; index += interval + 1) shown.push(index);
  const spans: LabelSpan[] = shown.map((index) => ({
    center: frame.left + (xs[index] as number) * frame.width,
    size: measureSingleLabelWidth(labels[index] ?? '', fontSize),
  }));
  const visible = shown.map(() => true);
  hideOverlappingLabels(spans, visible);
  const bottom = frame.top + frame.height;
  return shown.flatMap((index, at) =>
    visible[at]
      ? [
          {
            key: `d${index}`,
            text: labels[index] ?? '',
            x: (spans[at] as LabelSpan).center,
            y: bottom + NUMERENG_CHART_LABEL_GAP,
            align: 'below' as const,
          },
        ]
      : [],
  );
}

// --------------------------------------------------------------------------- #
// GPU option
// --------------------------------------------------------------------------- #

function barRects(model: StackedModel, shape: StackedShape, frame: PlotFrame): PlotRect[] {
  const count = model.count;
  const band = count > 0 ? frame.width / count : 0;
  const width = Math.max(1, band * BAR_FILL);
  const halfWidth = width * 0.5;
  const [yLow, yHigh] = model.scale.domain;
  const ySpan = yHigh - yLow;
  const yScale = ySpan === 0 ? 0 : -frame.height / ySpan;
  const yOffset = ySpan === 0 ? frame.height * 0.5 : frame.height + (yLow * frame.height) / ySpan;
  const xs = model.xs;
  const tops = shape.top;
  const overs = shape.over;
  const frameWidth = frame.width;
  const rects: PlotRect[] = [];
  for (let index = 0; index < count; index += 1) {
    const top = tops[index] as number;
    if (Number.isNaN(top)) continue;
    const base = (overs[index] as number) * yScale + yOffset;
    rects.push({
      left: (xs[index] as number) * frameWidth - halfWidth,
      top: base,
      width,
      height: top * yScale + yOffset - base,
    });
  }
  return rects;
}

export function stackedOption({
  theme,
  model,
  paths,
  frame,
  lifted,
}: StackedOptionInput): ChartGPUOptions {
  const series: SeriesConfig[] = [];
  const { width, height } = frame;
  if (width > 0 && height > 0) {
    // Rules are band rectangles: ChartGPU draws every band before any area series.
    const y = (tick: number) => frame.top + (1 - valueUnit(model.scale, tick)) * height;
    const gridRects = model.scale.ticks
      .filter((tick) => isNiceTick(model.scale, tick))
      .map((tick) => horizontalRuleRect(frame, y(tick)));
    const grid = rectBandSeries(gridRects, theme.grid, width, height, theme.gridOpacity);
    if (grid) series.push(grid);
    const axis = rectBandSeries(
      [horizontalRuleRect(frame, frame.top + height)],
      theme.frame,
      width,
      height,
    );
    if (axis) series.push(axis);
    const stroke = gpuStrokeWidth(theme.lineWidth);
    const color = (index: number) => {
      const base = model.shapes[index]?.color ?? theme.axis;
      return lifted[index] ? liftColor(base) : base;
    };
    const drawArea = (index: number) => {
      const band = paths.bands[index];
      const line = paths.lines[index];
      const fill = gpuColor(color(index));
      if (band && band.length > 0) {
        series.push({
          type: 'band',
          sampling: 'none',
          data: band,
          color: fill.color,
          areaStyle: { color: fill.color, opacity: AREA_OPACITY * fill.alpha },
        } as SeriesConfig);
      }
      if (line && line.length > 0) {
        series.push({
          type: 'line',
          sampling: 'none',
          data: line,
          color: fill.color,
          lineStyle: { width: stroke, color: fill.color, opacity: fill.alpha },
        });
      }
    };
    const drawBar = (index: number) => {
      const shape = model.shapes[index] as StackedShape;
      const bars = rectBandSeries(barRects(model, shape, frame), color(index), width, height);
      if (bars) series.push(bars);
    };
    // ECharts draws areas and bars (z 2) in series order, then lines (z 3); a hovered area
    // is raised over the bars by its emphasis.
    const order = model.shapes.map((_, index) => index);
    const raised = (index: number) => model.shapes[index]?.kind === 'area' && lifted[index];
    for (const index of order) {
      const kind = model.shapes[index]?.kind;
      if (kind === 'bar') drawBar(index);
      else if (kind === 'area' && !raised(index)) drawArea(index);
    }
    for (const index of order) if (raised(index)) drawArea(index);
    for (const index of order) if (model.shapes[index]?.kind === 'line') drawArea(index);
  }
  const bleedX = width > 0 ? CLIP_BLEED / width : 0;
  const bleedY = height > 0 ? CLIP_BLEED / height : 0;
  return gpuPlotOption(theme, {
    grid: {
      left: frame.left - CLIP_BLEED,
      top: frame.top - CLIP_BLEED,
      right: frame.right - CLIP_BLEED,
      bottom: frame.bottom - CLIP_BLEED,
    },
    xDomain: [-bleedX, 1 + bleedX],
    yDomain: [-bleedY, 1 + bleedY],
    series,
  });
}
