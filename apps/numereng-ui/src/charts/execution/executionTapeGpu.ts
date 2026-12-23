/**
 * ExecutionTapeChart -> ChartGPU: the tape's plot (time and price domains, merged trades,
 * depth rectangles, right-edge tags) built once per data change, its two-pane pixel layout
 * built per resize, and the ChartGPU option. One GPU grid spans both panes; every series is
 * in its plot units (x and y in [0, 1], y bottom to top), so each pane maps into its band.
 *
 * Layers, bottom up as ECharts drew them: gridlines, resting depth (one band series per
 * shade), the bid-ask band, buy and sell bubbles, the arrival and average rules, our order
 * line, then the fill-progress area and line. Fill diamonds, labels and tags are DOM.
 *
 * USAGE:
 *   const plot = tapePlot(input, theme);
 *   const layout = tapeLayout(plot, [width, height], theme.axisFontSize);
 *   const option = tapeGpuOption(plot, layout, theme);
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';
import { axisLabelWidth, measureLabelWidth } from '../charts/axisLabelWidth';
import {
  hideCollidingExtremes,
  hideOverlappingLabels,
  type LabelSpan,
  type NiceValueScale,
  niceValueScale,
  valueUnit,
} from '../core/axisScale';
import {
  NUMERENG_CHART_LABEL_GAP,
  NUMERENG_CHART_TIME_AXIS_HEIGHT,
  valueGutterWidth,
} from '../core/geometry';
import { linePolyline } from '../core/gpuGeometry';
import {
  gpuColor,
  gpuHorizontalRule,
  gpuPlotOption,
  gpuStrokeWidth,
  parseCssRgba,
  rgbaString,
} from '../core/gpuOption';
import { timeScaleTicks } from '../core/timeScale';
import type { NumerengChartTheme } from '../hooks/useChartTheme';
import { chartColor } from '../theme/chartColor';
import { resolveCssColor } from '../theme/tokens';
import {
  DEPTH_SHADES,
  type DepthCell,
  depthCells,
  type ExecutionTapeBook,
  type ExecutionTapeQuote,
  type ExecutionTapeTrade,
  type MergedTrade,
  markDiameter,
  mergeTrades,
  placeTags,
  sizeCeiling,
  type TapeTag,
  tapeGrainMs,
} from './executionTapeModel';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface TapeOrderPoint {
  time: number;
  price: number | null;
}

export interface TapeFill {
  time: number;
  price: number;
  size: number;
}

export interface TapeProgressPoint {
  time: number;
  value: number;
}

export interface TapePlotInput {
  trades: readonly ExecutionTapeTrade[];
  quotes: readonly ExecutionTapeQuote[];
  depth: readonly ExecutionTapeBook[];
  order: readonly TapeOrderPoint[];
  fills: readonly TapeFill[];
  progress: readonly TapeProgressPoint[];
  arrivalPrice: number | null | undefined;
  averagePrice: number | null | undefined;
  formatPrice: (value: number) => string;
}

/** One hoverable mark: a trade bubble or one of our fills. */
export interface TapeMark {
  kind: 'buy' | 'sell' | 'fill';
  time: number;
  price: number;
  size: number;
  count: number;
  /** Symbol size in CSS pixels (ECharts `symbolSize`). */
  diameter: number;
}

export interface TapePlot {
  axisMin: number;
  axisMax: number;
  price: NiceValueScale;
  /** Left inset: the price gutter. */
  left: number;
  cells: readonly DepthCell[];
  quotes: readonly ExecutionTapeQuote[];
  order: readonly TapeOrderPoint[];
  progress: readonly TapeProgressPoint[];
  /** Bubbles in draw order (buys, then sells), then fills. */
  marks: readonly TapeMark[];
  startTime: number;
  firstFill: number | undefined;
  lastProgress: number;
  arrivalPrice: number | null;
  averagePrice: number | null;
  priceTags: readonly Omit<TapeTag, 'y'>[];
  progressTag: Omit<TapeTag, 'y'>;
  formatPrice: (value: number) => string;
}

export interface TapeRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface TapeLabel {
  key: string;
  text: string;
  x: number;
  y: number;
}

export interface TapeLayout {
  main: TapeRect;
  study: TapeRect;
  /** The GPU grid: from the main pane's top to the study pane's bottom. */
  grid: TapeRect;
  priceLabels: readonly TapeLabel[];
  studyLabels: readonly TapeLabel[];
  timeLabels: readonly TapeLabel[];
  /** Right-edge tags with their spread-out centres. */
  tags: readonly TapeTag[];
  /** Mark centres in CSS pixels, parallel to `plot.marks`. */
  markX: Float32Array;
  markY: Float32Array;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

export const TAPE_GRID_TOP = 28;
export const TAPE_TAG_GUTTER = 112;
export const TAPE_MAIN_SHARE = 0.62;
export const TAPE_STUDY_SHARE = 0.18;
const TAG_GAP = 16;
const TIME_PADDING = 0.015;
const TRADE_DIAMETER = [3, 24] as const;
export const FILL_DIAMETER = [12, 26] as const;
export const DEPTH_MAX_ALPHA = 0.62;
/** ECharts scatter's default item opacity. */
export const SCATTER_OPACITY = 0.8;
const BAND_ALPHA = 0.22;
const PROGRESS_AREA_OPACITY = 0.22;
/** ECharts' 1px `dashed` and `dotted` line patterns. */
const DASHED: readonly [number, number] = [4, 2];
const DOTTED: readonly [number, number] = [1, 1];
/**
 * CSS pixels the GPU viewport extends past the grid: ECharts clips a bubble by its centre,
 * so a bubble on the plot edge draws whole (half the largest bubble). Every other series
 * stays inside the plot by construction.
 */
const CLIP_BLEED = TRADE_DIAMETER[1] / 2;

// --------------------------------------------------------------------------- #
// Plot (per data change)
// --------------------------------------------------------------------------- #

function extentOf(values: Iterable<number>, into: [number, number]): void {
  for (const value of values) {
    if (value < into[0]) into[0] = value;
    if (value > into[1]) into[1] = value;
  }
}

export function tapePlot(input: TapePlotInput, theme: NumerengChartTheme): TapePlot {
  const { trades, quotes, depth, order, fills, progress, formatPrice } = input;
  const times = [trades[0]?.time, quotes[0]?.time, quotes.at(-1)?.time].filter(
    (value): value is number => value !== undefined,
  );
  const first = Math.min(...times);
  const last = Math.max(...times, trades.at(-1)?.time ?? 0);
  const span = Math.max(1000, last - first);
  const axisMin = first;
  const axisMax = last + span * TIME_PADDING;
  const grain = tapeGrainMs(span);
  const bubbles = mergeTrades(trades, grain);
  const cells = depthCells(depth, grain, last);
  const tradeCeiling = sizeCeiling(bubbles.map((bubble) => bubble.size));
  let fillCeiling = 1e-12;
  for (const fill of fills) fillCeiling = Math.max(fillCeiling, fill.size);

  // Loops, not Math.min(...): spreading a long tape overflows the call stack.
  const range: [number, number] = [Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY];
  for (const quote of quotes) extentOf([quote.bid, quote.ask], range);
  for (const trade of trades) extentOf([trade.price], range);
  for (const cell of cells) extentOf([cell.low, cell.high], range);
  for (const fill of fills) extentOf([fill.price], range);
  if (input.arrivalPrice != null) extentOf([input.arrivalPrice], range);
  const [low, high] = range;
  const pad = (high - low || Math.abs(low) * 0.0005 || 1) * 0.06;
  const domain: [number, number] = [low - pad, high + pad];
  const labelWidth = axisLabelWidth({
    domain,
    scale: 'linear',
    splitNumber: 5,
    format: formatPrice,
    fontSize: theme.axisFontSize,
  });
  const gold = theme.palette[0] ?? theme.axis;
  const latestQuote = quotes.at(-1);
  const lastProgress = progress.at(-1)?.value ?? 0;
  const arrivalPrice = input.arrivalPrice ?? null;
  const averagePrice = input.averagePrice ?? null;
  const bubbleMark = (bubble: MergedTrade): TapeMark => ({
    kind: bubble.side,
    time: bubble.time,
    price: bubble.price,
    size: bubble.size,
    count: bubble.count,
    diameter: markDiameter(bubble.size, tradeCeiling, TRADE_DIAMETER[0], TRADE_DIAMETER[1]),
  });
  return {
    axisMin,
    axisMax,
    price: niceValueScale({ extent: null, min: domain[0], max: domain[1], splitNumber: 5 }),
    left: valueGutterWidth(labelWidth),
    cells,
    quotes,
    order,
    progress,
    marks: [
      ...bubbles.filter((bubble) => bubble.side === 'buy').map(bubbleMark),
      ...bubbles.filter((bubble) => bubble.side === 'sell').map(bubbleMark),
      ...fills.map(
        (fill): TapeMark => ({
          kind: 'fill',
          time: fill.time,
          price: fill.price,
          size: fill.size,
          count: 1,
          diameter: markDiameter(fill.size, fillCeiling, FILL_DIAMETER[0], FILL_DIAMETER[1]),
        }),
      ),
    ],
    startTime: quotes[0]?.time ?? first,
    firstFill: fills[0]?.time,
    lastProgress,
    arrivalPrice,
    averagePrice,
    priceTags: [
      ...(latestQuote
        ? [
            {
              value: latestQuote.ask,
              text: `Ask ${formatPrice(latestQuote.ask)}`,
              color: theme.axis,
            },
            {
              value: latestQuote.bid,
              text: `Bid ${formatPrice(latestQuote.bid)}`,
              color: theme.axis,
            },
          ]
        : []),
      ...(arrivalPrice != null
        ? [{ value: arrivalPrice, text: `Arrival ${formatPrice(arrivalPrice)}`, color: theme.axis }]
        : []),
      ...(averagePrice != null
        ? [{ value: averagePrice, text: `Avg ${formatPrice(averagePrice)}`, color: gold }]
        : []),
    ],
    progressTag: {
      value: lastProgress,
      text: `Filled ${Math.round(lastProgress * 100)}%`,
      color: theme.axis,
    },
    formatPrice,
  };
}

// --------------------------------------------------------------------------- #
// Layout (per resize)
// --------------------------------------------------------------------------- #

/** Ticks can be seconds apart on any run length, so minutes alone would repeat. */
export function tapeClock(time: number): string {
  return new Date(time).toLocaleTimeString(undefined, { hour12: false });
}

/** CSS-pixel x of a time. */
export function tapeX(plot: TapePlot, rect: TapeRect, time: number): number {
  return rect.left + ((time - plot.axisMin) / (plot.axisMax - plot.axisMin)) * rect.width;
}

/** CSS-pixel y of a price in the main pane. */
export function tapePriceY(plot: TapePlot, main: TapeRect, price: number): number {
  return main.top + (1 - valueUnit(plot.price, price)) * main.height;
}

function valueLabels(
  ticks: readonly number[],
  ys: readonly number[],
  texts: readonly string[],
  x: number,
  fontSize: number,
  hideEnds: boolean,
  key: string,
): TapeLabel[] {
  const visible = ticks.map(() => true);
  if (hideEnds) {
    visible[0] = false;
    visible[ticks.length - 1] = false;
  } else {
    hideCollidingExtremes(
      ys.map((center): LabelSpan => ({ center, size: fontSize })),
      visible,
    );
  }
  return ticks.flatMap((_, index) =>
    visible[index]
      ? [{ key: `${key}${index}`, text: texts[index] ?? '', x, y: ys[index] as number }]
      : [],
  );
}

export function tapeLayout(
  plot: TapePlot,
  [width, height]: readonly [number, number],
  fontSize: number,
): TapeLayout {
  const plotWidth = Math.max(1, width - plot.left - TAPE_TAG_GUTTER);
  const main: TapeRect = {
    left: plot.left,
    top: TAPE_GRID_TOP,
    width: plotWidth,
    height: height * TAPE_MAIN_SHARE,
  };
  const studyHeight = height * TAPE_STUDY_SHARE;
  const study: TapeRect = {
    left: plot.left,
    top: height - NUMERENG_CHART_TIME_AXIS_HEIGHT - studyHeight,
    width: plotWidth,
    height: studyHeight,
  };
  const grid: TapeRect = {
    left: plot.left,
    top: TAPE_GRID_TOP,
    width: plotWidth,
    height: Math.max(1, study.top + study.height - TAPE_GRID_TOP),
  };
  const labelX = plot.left - NUMERENG_CHART_LABEL_GAP;
  const priceTicks = plot.price.ticks;
  const priceLabels = valueLabels(
    priceTicks,
    priceTicks.map((tick) => tapePriceY(plot, main, tick)),
    priceTicks.map(plot.formatPrice),
    labelX,
    fontSize,
    true,
    'p',
  );
  const studyTicks = [0, 0.5, 1];
  const studyLabels = valueLabels(
    studyTicks,
    studyTicks.map((tick) => study.top + (1 - tick) * study.height),
    studyTicks.map((tick) => `${Math.round(tick * 100)}%`),
    labelX,
    fontSize,
    false,
    's',
  );
  // ECharts hides the extent ticks' labels, then drops labels that collide.
  const entries = timeScaleTicks([plot.axisMin, plot.axisMax])
    .slice(1, -1)
    .map((tick) => ({ tick, text: tapeClock(tick.value), x: tapeX(plot, study, tick.value) }));
  const timeVisible = entries.map(() => true);
  hideOverlappingLabels(
    entries.map((entry) => ({
      center: entry.x,
      size: measureLabelWidth([entry.text], fontSize),
      priority: 10 + entry.tick.level,
    })),
    timeVisible,
  );
  const timeY = study.top + study.height + NUMERENG_CHART_LABEL_GAP;
  const timeLabels = entries.flatMap((entry, index) =>
    timeVisible[index]
      ? [{ key: `t${entry.tick.value}`, text: entry.text, x: entry.x, y: timeY }]
      : [],
  );
  const tags = [
    ...placeTags(
      plot.priceTags.map((tag) => ({ ...tag, y: tapePriceY(plot, main, tag.value) })),
      TAG_GAP,
      main.top + 6,
      main.top + main.height - 6,
    ),
    ...placeTags(
      [{ ...plot.progressTag, y: study.top + (1 - plot.progressTag.value) * study.height }],
      TAG_GAP,
      study.top + 6,
      study.top + study.height - 6,
    ),
  ];
  const markX = new Float32Array(plot.marks.length);
  const markY = new Float32Array(plot.marks.length);
  plot.marks.forEach((mark, index) => {
    markX[index] = tapeX(plot, main, mark.time);
    markY[index] = tapePriceY(plot, main, mark.price);
  });
  return { main, study, grid, priceLabels, studyLabels, timeLabels, tags, markX, markY };
}

// --------------------------------------------------------------------------- #
// Option
// --------------------------------------------------------------------------- #

/** Grid units of a CSS-pixel y. */
function gridUnit(grid: TapeRect, y: number): number {
  return 1 - (y - grid.top) / grid.height;
}

/**
 * A 1px horizontal rule from `x0` to `x1` (CSS px), as an area one pixel row tall on the row
 * the line's centre falls in, cut into `dash` runs.
 */
function horizontalRule(
  grid: TapeRect,
  y: number,
  [x0, x1]: readonly [number, number],
  color: string,
  dash: readonly [number, number],
): SeriesConfig {
  const row = Math.floor(y);
  const top = gridUnit(grid, row);
  const [on, off] = dash;
  const runs = Math.max(0, Math.ceil((x1 - x0) / (on + off)));
  const data = new Float32Array(runs * 6);
  for (let run = 0; run < runs; run += 1) {
    const start = x0 + run * (on + off);
    const end = Math.min(x1, start + on);
    data.set(
      [
        (start - grid.left) / grid.width,
        top,
        (end - grid.left) / grid.width,
        top,
        Number.NaN,
        Number.NaN,
      ],
      run * 6,
    );
  }
  const fill = gpuColor(color);
  return {
    type: 'area',
    sampling: 'none',
    data,
    baseline: gridUnit(grid, row + 1),
    color: fill.color,
    areaStyle: { color: fill.color, opacity: fill.alpha },
  };
}

/** Keep a plot-unit polyline inside [low, high] in y, breaking it where it leaves. */
function clipPolylineY(line: Float32Array, low: number, high: number): Float32Array {
  const out: number[] = [];
  let previous: [number, number] | null = null;
  const inside = (y: number) => y >= low && y <= high;
  for (let index = 0; index < line.length; index += 2) {
    const x = line[index] as number;
    const y = line[index + 1] as number;
    if (Number.isNaN(x) || Number.isNaN(y)) {
      out.push(Number.NaN, Number.NaN);
      previous = null;
      continue;
    }
    if (previous) {
      const [px, py] = previous;
      const edge = (bound: number): [number, number] => [
        px + ((x - px) * (bound - py)) / (y - py),
        bound,
      ];
      if (inside(py) && !inside(y)) {
        out.push(...edge(y > high ? high : low), Number.NaN, Number.NaN);
      } else if (!inside(py) && inside(y)) {
        out.push(...edge(py > high ? high : low));
      } else if (!inside(py) && !inside(y) && (py - high) * (y - high) < 0) {
        // Crosses the whole pane between two outside points.
        out.push(...edge(py > high ? high : low), ...edge(py > high ? low : high));
        out.push(Number.NaN, Number.NaN);
      }
    }
    if (inside(y)) out.push(x, y);
    previous = [x, y];
  }
  return Float32Array.from(out);
}

function depthBands(plot: TapePlot, layout: TapeLayout): SeriesConfig[] {
  const { grid, main } = layout;
  const shades = Array.from({ length: DEPTH_SHADES }, () => [] as number[]);
  // ECharts drew each rectangle half a pixel wider and taller so neighbours never seam.
  const halfX = 0.5 / grid.width;
  const halfY = 0.5 / grid.height;
  for (const cell of plot.cells) {
    const target = shades[cell.shade - 1];
    if (!target) continue;
    const x0 = (tapeX(plot, grid, cell.start) - grid.left) / grid.width;
    const x1 = (tapeX(plot, grid, cell.end) - grid.left) / grid.width + halfX;
    const bottom = gridUnit(grid, tapePriceY(plot, main, cell.low)) - halfY;
    const top = gridUnit(grid, tapePriceY(plot, main, cell.high));
    target.push(x0, bottom, top, x1, bottom, top, Number.NaN, Number.NaN, Number.NaN);
  }
  return shades.flatMap((data, index) => {
    if (data.length === 0) return [];
    const fill = gpuColor(
      resolveCssColor(chartColor('info', (DEPTH_MAX_ALPHA * (index + 1)) / DEPTH_SHADES)),
    );
    return [
      {
        type: 'band',
        sampling: 'none',
        data: Float32Array.from(data),
        color: fill.color,
        areaStyle: { color: fill.color, opacity: fill.alpha },
      } satisfies SeriesConfig,
    ];
  });
}

function quoteBand(plot: TapePlot, layout: TapeLayout): SeriesConfig | null {
  const { grid, main } = layout;
  const { quotes } = plot;
  if (quotes.length === 0) return null;
  const data = new Float32Array(quotes.length * 6);
  quotes.forEach((quote, index) => {
    const end = quotes[index + 1]?.time ?? quote.time;
    const bid = gridUnit(grid, tapePriceY(plot, main, quote.bid));
    const ask = gridUnit(grid, tapePriceY(plot, main, quote.ask));
    const x0 = (tapeX(plot, grid, quote.time) - grid.left) / grid.width;
    const x1 = (tapeX(plot, grid, end) - grid.left) / grid.width;
    data.set([x0, bid, ask, x1, bid, ask], index * 6);
  });
  const fill = gpuColor(resolveCssColor(chartColor('foreground', BAND_ALPHA)));
  return {
    type: 'band',
    sampling: 'none',
    data,
    color: fill.color,
    areaStyle: { color: fill.color, opacity: fill.alpha },
  };
}

function bubbles(
  plot: TapePlot,
  layout: TapeLayout,
  kind: 'buy' | 'sell',
  color: string,
): SeriesConfig {
  const { grid } = layout;
  const x: number[] = [];
  const y: number[] = [];
  const size: number[] = [];
  plot.marks.forEach((mark, index) => {
    if (mark.kind !== kind) return;
    x.push(((layout.markX[index] as number) - grid.left) / grid.width);
    y.push(gridUnit(grid, layout.markY[index] as number));
    // ChartGPU sizes a scatter symbol by its radius; ECharts by its diameter.
    size.push(mark.diameter / 2);
  });
  const [r, g, b, a] = parseCssRgba(color);
  return {
    type: 'scatter',
    sampling: 'none',
    data: { x: Float32Array.from(x), y: Float32Array.from(y), size: Float32Array.from(size) },
    color: rgbaString([r, g, b, a * SCATTER_OPACITY]),
    symbol: 'circle',
    symbolSize: (value) => value[2] ?? 1,
  };
}

export function tapeGpuOption(
  plot: TapePlot,
  layout: TapeLayout,
  theme: NumerengChartTheme,
): ChartGPUOptions {
  const { grid, main, study } = layout;
  const frame = { plotTop: grid.top, plotHeight: grid.height, plotWidth: grid.width };
  const rule = (y: number) =>
    gpuHorizontalRule({
      ...frame,
      unit: gridUnit(grid, y),
      color: theme.grid,
      opacity: theme.gridOpacity,
    });
  const series: SeriesConfig[] = [
    ...plot.price.ticks.map((tick) => rule(tapePriceY(plot, main, tick))),
    ...[0, 0.5, 1].map((tick) => rule(study.top + (1 - tick) * study.height)),
    ...depthBands(plot, layout),
  ];
  const band = quoteBand(plot, layout);
  if (band) series.push(band);
  series.push(
    bubbles(plot, layout, 'buy', resolveCssColor(chartColor('positive', 0.62))),
    bubbles(plot, layout, 'sell', resolveCssColor(chartColor('negative', 0.62))),
  );
  const gold = theme.palette[0] ?? theme.axis;
  const right = main.left + main.width;
  if (plot.arrivalPrice != null) {
    series.push(
      horizontalRule(
        grid,
        tapePriceY(plot, main, plot.arrivalPrice),
        [tapeX(plot, main, plot.startTime), right],
        theme.axis,
        DASHED,
      ),
    );
  }
  if (plot.averagePrice != null && plot.firstFill !== undefined) {
    series.push(
      horizontalRule(
        grid,
        tapePriceY(plot, main, plot.averagePrice),
        [tapeX(plot, main, plot.firstFill), right],
        gold,
        DOTTED,
      ),
    );
  }
  const width = gpuStrokeWidth(theme.lineWidth);
  const stroke = gpuColor(gold);
  const toX = (time: number) => (tapeX(plot, grid, time) - grid.left) / grid.width;
  if (plot.order.length > 0) {
    const xs = Float64Array.from(plot.order, (point) => toX(point.time));
    const ys = Float64Array.from(plot.order, (point) =>
      point.price == null ? Number.NaN : gridUnit(grid, tapePriceY(plot, main, point.price)),
    );
    // ECharts clips the line to the main grid; one GPU grid spans both panes.
    const line = clipPolylineY(
      linePolyline(xs, ys, 'step-end'),
      gridUnit(grid, main.top + main.height),
      gridUnit(grid, main.top),
    );
    series.push({
      type: 'line',
      sampling: 'none',
      data: line,
      color: stroke.color,
      lineStyle: { width, color: stroke.color, opacity: stroke.alpha },
    });
  }
  if (plot.progress.length > 0) {
    const points = [...plot.progress, { time: plot.axisMax, value: plot.lastProgress }];
    const xs = Float64Array.from(points, (point) => toX(point.time));
    const ys = Float64Array.from(points, (point) =>
      gridUnit(grid, study.top + (1 - point.value) * study.height),
    );
    const line = linePolyline(xs, ys, 'step-end');
    series.push(
      {
        type: 'area',
        sampling: 'none',
        data: line,
        baseline: gridUnit(grid, study.top + study.height),
        color: stroke.color,
        areaStyle: { color: stroke.color, opacity: PROGRESS_AREA_OPACITY * stroke.alpha },
      },
      {
        type: 'line',
        sampling: 'none',
        data: line,
        color: stroke.color,
        lineStyle: { width, color: stroke.color, opacity: stroke.alpha },
      },
    );
  }
  const bleedX = CLIP_BLEED / grid.width;
  const bleedY = CLIP_BLEED / grid.height;
  return gpuPlotOption(theme, {
    grid: {
      left: grid.left - CLIP_BLEED,
      right: TAPE_TAG_GUTTER - CLIP_BLEED,
      top: grid.top - CLIP_BLEED,
      bottom: NUMERENG_CHART_TIME_AXIS_HEIGHT - CLIP_BLEED,
    },
    xDomain: [-bleedX, 1 + bleedX],
    yDomain: [-bleedY, 1 + bleedY],
    series,
  });
}
