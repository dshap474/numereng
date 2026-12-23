/**
 * OrderbookDepthChart model: bid and ask step series (per band or cumulative from the
 * touch), the ECharts value scales they were drawn on (nice price axis, zero-based size
 * axis), the inside-zoom window that filters them, the pixel layout of the DOM labels and
 * the ChartGPU option. Pure; the component owns hover, zoom and legend state.
 *
 * Coordinates: plot units, x and y in [0, 1] across the plot (y bottom to top).
 *
 * USAGE:
 *   const series = depthSeries(levels, cumulative);
 *   const view = depthView(series, visible, { start: 0, end: 100 });
 *   const layout = depthLayout(view, [width, height], fontSize);
 *   const option = depthGpuOption({ theme, view, layout });
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';

import {
  hideCollidingExtremes,
  type LabelSpan,
  type NiceValueScale,
  niceValueScale,
  valueUnit,
} from '../../core/axisScale';
import { linePolyline } from '../../core/gpuGeometry';
import { gpuColor, gpuHorizontalRule, gpuPlotOption, gpuStrokeWidth } from '../../core/gpuOption';
import type { NumerengChartTheme } from '../../hooks/useChartTheme';
import { measureLabelWidth } from '../axisLabelWidth';
import type { OrderbookLevel } from './orderbookTypes';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type DepthSide = 'bid' | 'ask';

export interface DepthSeries {
  side: DepthSide;
  label: string;
  /** Prices, low to high, and the size drawn at each. */
  prices: Float64Array;
  values: Float64Array;
}

/** Inside-zoom window as percentages of the visible series' price extent. */
export interface DepthWindow {
  start: number;
  end: number;
}

export interface DepthViewSeries {
  side: DepthSide;
  /** Index into `depthSeries`, which fixes the palette slot. */
  index: number;
  /** Points inside the zoom window, in price and size. */
  prices: Float64Array;
  values: Float64Array;
}

export interface DepthView {
  x: NiceValueScale;
  y: NiceValueScale;
  series: readonly DepthViewSeries[];
  /** Price extent of the visible series before zoom; null when nothing is plotted. */
  extent: readonly [number, number] | null;
}

export interface DepthRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface DepthLabel {
  key: string;
  text: string;
  x: number;
  y: number;
}

export interface DepthLayout {
  plot: DepthRect;
  xLabels: readonly DepthLabel[];
  yLabels: readonly DepthLabel[];
  /** Tick positions in CSS pixels (x along the bottom axis, y along the left one). */
  xTicks: readonly number[];
  yTicks: readonly number[];
}

export interface DepthGpuOptionInput {
  theme: NumerengChartTheme;
  view: DepthView;
  layout: DepthLayout;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** The ECharts grid: the right inset is the legend rail. */
export const DEPTH_INSETS = { left: 88, right: 110, top: 24, bottom: 60 } as const;
/** ECharts' axis label margin. */
export const DEPTH_LABEL_MARGIN = 8;
const AREA_OPACITY = 0.18;
/** CSS pixels the GPU viewport extends past the plot, so edge strokes draw whole. */
const CLIP_BLEED = 1;

// --------------------------------------------------------------------------- #
// Series
// --------------------------------------------------------------------------- #

const DEPTH_PRICE_FMT = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const DEPTH_Y_FMT = new Intl.NumberFormat();

export function formatDepthPrice(value: number): string {
  return DEPTH_PRICE_FMT.format(value);
}

/**
 * Bids then asks, each low to high in price. Cumulative sizes run outward from the touch:
 * bids sum from the highest bid down, asks from the lowest ask up.
 */
export function depthSeries(
  levels: readonly OrderbookLevel[],
  cumulative: boolean,
): readonly DepthSeries[] {
  const bids: OrderbookLevel[] = [];
  const asks: OrderbookLevel[] = [];
  for (let i = 0; i < levels.length; i += 1) {
    const level = levels[i] as OrderbookLevel;
    if (level.side === 'bid') bids.push(level);
    else asks.push(level);
  }
  bids.sort((a, b) => a.price - b.price);
  asks.sort((a, b) => a.price - b.price);

  const buildSide = (side: DepthSide, rows: readonly OrderbookLevel[]): DepthSeries => {
    const len = rows.length;
    const prices = new Float64Array(len);
    const values = new Float64Array(len);
    if (side === 'bid') {
      let total = 0;
      for (let i = len - 1; i >= 0; i -= 1) {
        const row = rows[i] as OrderbookLevel;
        prices[i] = row.price;
        total += row.size;
        values[i] = cumulative ? total : row.size;
      }
      // Match original Map overwrite semantics if duplicate prices ever appear.
      for (let i = 0; i < len - 1; i += 1) {
        if (prices[i] === prices[i + 1]) {
          let j = i + 1;
          while (j < len && prices[j] === prices[i]) j += 1;
          const kept = values[i] as number;
          for (let k = i + 1; k < j; k += 1) values[k] = kept;
          i = j - 1;
        }
      }
    } else {
      let total = 0;
      for (let i = 0; i < len; i += 1) {
        const row = rows[i] as OrderbookLevel;
        prices[i] = row.price;
        total += row.size;
        values[i] = cumulative ? total : row.size;
      }
      for (let i = 0; i < len - 1; i += 1) {
        if (prices[i] === prices[i + 1]) {
          let j = i + 1;
          while (j < len && prices[j] === prices[i]) j += 1;
          const kept = values[j - 1] as number;
          for (let k = i; k < j - 1; k += 1) values[k] = kept;
          i = j - 1;
        }
      }
    }
    return {
      side,
      label: side === 'bid' ? 'Bids' : 'Asks',
      prices,
      values,
    };
  };

  return [buildSide('bid', bids), buildSide('ask', asks)];
}

// --------------------------------------------------------------------------- #
// Scales and zoom
// --------------------------------------------------------------------------- #

export const FULL_DEPTH_WINDOW: DepthWindow = { start: 0, end: 100 };

export function isFullWindow(window: DepthWindow): boolean {
  return window.start <= 0 && window.end >= 100;
}

function lowerBoundFloat64(arr: Float64Array, target: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if ((arr[mid] as number) < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function upperBoundFloat64(arr: Float64Array, target: number): number {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if ((arr[mid] as number) <= target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * The axes as ECharts drew them: a nice price axis over the visible series (`scale: true`),
 * or the exact zoom window once zoomed, with points outside it filtered out; a size axis
 * from zero over the points that remain.
 */
export function depthView(
  series: readonly DepthSeries[],
  visible: readonly boolean[],
  window: DepthWindow,
): DepthView {
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < series.length; index += 1) {
    if (!visible[index]) continue;
    const prices = (series[index] as DepthSeries).prices;
    const len = prices.length;
    if (len === 0) continue;
    const first = prices[0] as number;
    const last = prices[len - 1] as number;
    if (first <= last) {
      if (first < low) low = first;
      if (last > high) high = last;
    } else {
      for (let i = 0; i < len; i += 1) {
        const price = prices[i] as number;
        if (price < low) low = price;
        if (price > high) high = price;
      }
    }
  }
  const extent: [number, number] | null = low <= high ? [low, high] : null;
  const full = isFullWindow(window) || !extent;
  const span = extent ? extent[1] - extent[0] : 0;
  const from = extent ? extent[0] + (span * window.start) / 100 : 0;
  const to = extent ? extent[0] + (span * window.end) / 100 : 1;
  const x = full
    ? niceValueScale({ extent })
    : niceValueScale({ extent: null, min: from, max: to });
  let top = 0;
  let bottom = 0;
  const kept: DepthViewSeries[] = [];
  for (let index = 0; index < series.length; index += 1) {
    if (!visible[index]) continue;
    const item = series[index] as DepthSeries;
    let slicePrices: Float64Array;
    let sliceValues: Float64Array;
    if (full) {
      slicePrices = item.prices;
      sliceValues = item.values;
    } else {
      const start = lowerBoundFloat64(item.prices, from);
      const end = upperBoundFloat64(item.prices, to);
      slicePrices = item.prices.subarray(start, end);
      sliceValues = item.values.subarray(start, end);
    }
    for (let i = 0; i < sliceValues.length; i += 1) {
      const value = sliceValues[i] as number;
      if (value > top) top = value;
      if (value < bottom) bottom = value;
    }
    kept.push({
      side: item.side,
      index,
      prices: slicePrices,
      values: sliceValues,
    });
  }
  const y = niceValueScale({ extent: [bottom, top] });
  return { x, y, series: kept, extent };
}

/** Zoom `window` by `scale` around `anchor` (a percentage), kept inside 0..100. */
export function zoomDepthWindow(window: DepthWindow, anchor: number, scale: number): DepthWindow {
  let start = anchor - (anchor - window.start) * scale;
  let end = anchor + (window.end - anchor) * scale;
  if (end - start >= 100) return FULL_DEPTH_WINDOW;
  if (end - start < 0.5) return window;
  if (start < 0) [start, end] = [0, end - start];
  if (end > 100) [start, end] = [start - (end - 100), 100];
  return { start, end };
}

/** Shift `window` by `delta` percentage points, kept inside 0..100. */
export function panDepthWindow(window: DepthWindow, delta: number): DepthWindow {
  const span = window.end - window.start;
  const start = Math.max(0, Math.min(100 - span, window.start + delta));
  return { start, end: start + span };
}

// --------------------------------------------------------------------------- #
// Layout
// --------------------------------------------------------------------------- #

export function depthLayout(
  view: DepthView,
  [width, height]: readonly [number, number],
  fontSize: number,
): DepthLayout {
  const plot: DepthRect = {
    left: DEPTH_INSETS.left,
    top: DEPTH_INSETS.top,
    width: Math.max(1, width - DEPTH_INSETS.left - DEPTH_INSETS.right),
    height: Math.max(1, height - DEPTH_INSETS.top - DEPTH_INSETS.bottom),
  };
  const xTicks = view.x.ticks.map((tick) => plot.left + valueUnit(view.x, tick) * plot.width);
  const yTicks = view.y.ticks.map((tick) => plot.top + (1 - valueUnit(view.y, tick)) * plot.height);
  const xTexts = view.x.ticks.map(formatDepthPrice);
  const xVisible = xTexts.map(() => true);
  hideCollidingExtremes(
    xTicks.map(
      (center, index): LabelSpan => ({
        center,
        size: measureLabelWidth([xTexts[index] ?? ''], fontSize),
      }),
    ),
    xVisible,
  );
  const yTexts = view.y.ticks.map((tick) => DEPTH_Y_FMT.format(tick));
  const yVisible = yTexts.map(() => true);
  hideCollidingExtremes(
    yTicks.map((center): LabelSpan => ({ center, size: fontSize })),
    yVisible,
  );
  const labelY = plot.top + plot.height + DEPTH_LABEL_MARGIN;
  return {
    plot,
    xTicks,
    yTicks,
    xLabels: xTicks.flatMap((x, index) =>
      xVisible[index] ? [{ key: `x${index}`, text: xTexts[index] ?? '', x, y: labelY }] : [],
    ),
    yLabels: yTicks.flatMap((y, index) =>
      yVisible[index]
        ? [
            {
              key: `y${index}`,
              text: yTexts[index] ?? '',
              x: plot.left - DEPTH_LABEL_MARGIN,
              y,
            },
          ]
        : [],
    ),
  };
}

// --------------------------------------------------------------------------- #
// Option
// --------------------------------------------------------------------------- #

/** Gridlines under the data, then each visible side's area and step line, bids first. */
export function depthGpuOption({ theme, view, layout }: DepthGpuOptionInput): ChartGPUOptions {
  const { plot } = layout;
  const frame = { plotTop: plot.top, plotHeight: plot.height, plotWidth: plot.width };
  const series: SeriesConfig[] = view.y.ticks.map((tick) =>
    gpuHorizontalRule({
      ...frame,
      unit: valueUnit(view.y, tick),
      color: theme.grid,
      opacity: 1,
    }),
  );
  const baseline = Math.max(0, Math.min(1, valueUnit(view.y, 0)));
  const width = gpuStrokeWidth(theme.lineWidth);
  const [xLow, xHigh] = view.x.domain;
  const xSpan = xHigh - xLow;
  const xScale = xSpan === 0 ? 0 : 1 / xSpan;
  const xOffset = xSpan === 0 ? 0.5 : -xLow * xScale;
  const [yLow, yHigh] = view.y.domain;
  const ySpan = yHigh - yLow;
  const yScale = ySpan === 0 ? 0 : 1 / ySpan;
  const yOffset = ySpan === 0 ? 0.5 : -yLow * yScale;
  for (const item of view.series) {
    const len = item.prices.length;
    const xs = new Float64Array(len);
    const ys = new Float64Array(len);
    for (let i = 0; i < len; i += 1) {
      xs[i] = (item.prices[i] as number) * xScale + xOffset;
      ys[i] = (item.values[i] as number) * yScale + yOffset;
    }
    // ECharts `step: 'start'` for bids (rise first), `'end'` for asks (run first).
    const line = linePolyline(xs, ys, item.side === 'bid' ? 'step-start' : 'step-end');
    const color = gpuColor(theme.palette[item.index] ?? theme.axis);
    series.push(
      {
        type: 'area',
        sampling: 'none',
        data: line,
        baseline,
        color: color.color,
        areaStyle: { color: color.color, opacity: AREA_OPACITY * color.alpha },
      },
      {
        type: 'line',
        sampling: 'none',
        data: line,
        color: color.color,
        lineStyle: { width, color: color.color, opacity: color.alpha },
      },
    );
  }
  const bleedX = CLIP_BLEED / plot.width;
  const bleedY = CLIP_BLEED / plot.height;
  return gpuPlotOption(theme, {
    grid: {
      left: DEPTH_INSETS.left - CLIP_BLEED,
      right: DEPTH_INSETS.right - CLIP_BLEED,
      top: DEPTH_INSETS.top - CLIP_BLEED,
      bottom: DEPTH_INSETS.bottom - CLIP_BLEED,
    },
    xDomain: [-bleedX, 1 + bleedX],
    yDomain: [-bleedY, 1 + bleedY],
    series,
  });
}
