/**
 * Shared bar and cell geometry for the WebGPU bar, grid and stacked charts: ECharts' category
 * band and bar column layout (`barGap`, `barCategoryGap`, `barMaxWidth`), rounded rectangles
 * drawn as ChartGPU `band` fills, crisp 1px vertical rules, and ECharts' hover colour lift.
 *
 * Rectangles are given in plot pixels (origin at the plot's top-left, y down) and turned into
 * plot units (x and y in [0, 1], y up) here. Every rectangle of one colour shares one band
 * series: each is a run of `[x, lower, upper]` samples (rounded corners sampled along x), and
 * a NaN row breaks the fill between runs.
 *
 * USAGE:
 *   const columns = barColumns(bandWidth, [{ key: 'a' }, { key: 'b', maxWidth: 14 }], {});
 *   const series = rectBandSeries(rects, color, plotWidth, plotHeight);
 *   const rule = verticalRuleRect(plotLeft, x, plotHeight);   // 1px column at ECharts' pixel
 *   const hover = liftColor('rgb(255, 213, 151)');            // 'rgba(255, 234, 166, 1)'
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { SeriesConfig } from '@chartgpu/chartgpu';

import { type GpuPlotInsets, gpuColor, parseCssRgba, rgbaString } from '../core/gpuOption';
import { resolveCssColor } from '../theme/tokens';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

/** A rectangle in plot pixels; corner radii in pixels (top-left, top-right, bottom-right, bottom-left). */
export interface PlotRect {
  left: number;
  top: number;
  width: number;
  height: number;
  radius?: number | readonly [number, number, number, number] | undefined;
}

/** The plot rectangle in chart pixels. */
export interface PlotFrame {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface BarColumnInput {
  /** Stack id: series sharing one id share a column. */
  key: string;
  maxWidth?: number | undefined;
}

export interface BarColumn {
  /** Offset of the column's left (or top) edge from the band centre, in pixels. */
  offset: number;
  width: number;
}

export interface BarColumnOptions {
  /** ECharts `barGap` as a fraction of the bar width (default 0.2; -1 overlaps). */
  barGap?: number | undefined;
  /** ECharts `barCategoryGap` as a fraction of the band (default by column count). */
  barCategoryGap?: number | undefined;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** Samples along each rounded corner. */
const CORNER_STEPS = 6;
/** ECharts `barMinWidth` outside large mode. */
const BAR_MIN_WIDTH = 1;
/**
 * CSS pixels the GPU viewport reaches past the plot on every side, so marks ECharts draws on
 * the plot edge (the last gridline, a rule at the domain end) are not clipped.
 */
export const GPU_BLEED = 1;
/** ECharts' emphasis lift: `lift(color, -0.1)` brightens each channel by 10 %. */
const LIFT = 0.1;

// --------------------------------------------------------------------------- #
// Category bands and bar columns
// --------------------------------------------------------------------------- #

/** Centre of category `index` along an axis `length` pixels long holding `count` bands. */
export function bandCenter(index: number, count: number, length: number): number {
  return count > 0 ? ((index + 0.5) * length) / count : 0;
}

/**
 * ECharts' `doCalBarWidthAndOffset` for one category axis: one column per stack key, in the
 * order first seen; the gap and category gap come from the last series that sets them.
 */
export function barColumns(
  bandWidth: number,
  inputs: readonly BarColumnInput[],
  { barGap = 0.2, barCategoryGap }: BarColumnOptions,
): Map<string, BarColumn> {
  const stacks = new Map<string, { width: number; maxWidth: number }>();
  for (const input of inputs) {
    const stack = stacks.get(input.key) ?? { width: 0, maxWidth: 0 };
    if (input.maxWidth) stack.maxWidth = input.maxWidth;
    stacks.set(input.key, stack);
  }
  const categoryGap = (barCategoryGap ?? Math.max(35 - stacks.size * 4, 15) / 100) * bandWidth;
  let remained = bandWidth;
  let autoCount = stacks.size;
  const auto = () => Math.max(0, (remained - categoryGap) / (autoCount + (autoCount - 1) * barGap));
  let autoWidth = auto();
  for (const stack of stacks.values()) {
    let width = autoWidth;
    if (stack.maxWidth && stack.maxWidth < width) width = Math.min(stack.maxWidth, remained);
    if (BAR_MIN_WIDTH > width) width = BAR_MIN_WIDTH;
    if (width !== autoWidth) {
      stack.width = width;
      remained -= width + barGap * width;
      autoCount -= 1;
    }
  }
  autoWidth = auto();
  let sum = 0;
  let last = 0;
  for (const stack of stacks.values()) {
    if (!stack.width) stack.width = autoWidth;
    last = stack.width;
    sum += stack.width * (1 + barGap);
  }
  sum -= last * barGap;
  const columns = new Map<string, BarColumn>();
  let offset = -sum / 2;
  for (const [key, stack] of stacks) {
    columns.set(key, { offset, width: stack.width });
    offset += stack.width * (1 + barGap);
  }
  return columns;
}

// --------------------------------------------------------------------------- #
// Rectangles as band fills
// --------------------------------------------------------------------------- #

const CORNER_X_FACTOR = new Float64Array(CORNER_STEPS + 1);
const CORNER_Y_INSET = new Float64Array(CORNER_STEPS + 1);
for (let step = 0; step <= CORNER_STEPS; step += 1) {
  const angle = (step / CORNER_STEPS) * (Math.PI / 2);
  CORNER_X_FACTOR[step] = 1 - Math.cos(angle);
  CORNER_Y_INSET[step] = 1 - Math.sin(angle);
}

/** How far a corner of radius `r` cuts in at distance `d` from the rectangle's side. */
function cornerInset(r: number, d: number): number {
  if (r <= 0 || d >= r) return 0;
  const from = r - d;
  const sq = r * r - from * from;
  return r - (sq > 0 ? Math.sqrt(sq) : 0);
}

// Scratch buffer for non-uniform 4-corner x coordinates (max 2 + 4 * (CORNER_STEPS + 1) = 30).
const CORNER_XS_SCRATCH = new Float64Array(2 + 4 * (CORNER_STEPS + 1));

/** Rectangles as one interleaved `[x, y, y1]` band array in plot units, NaN-broken. */
export function rectBandData(
  rects: readonly PlotRect[],
  plotWidth: number,
  plotHeight: number,
  bleed = 0,
): Float32Array {
  const count = rects.length;
  if (count === 0) return new Float32Array(0);
  const invWidth = 1 / Math.max(1, plotWidth + 2 * bleed);
  const invHeight = 1 / Math.max(1, plotHeight + 2 * bleed);
  const firstRadius = rects[0]?.radius;
  const perRectFloats =
    firstRadius === undefined || firstRadius === 0 ? 9 : (CORNER_STEPS * 2 + 3) * 3;
  let out = new Float32Array(Math.max(24, count * perRectFloats));
  let cursor = 0;

  const ensure = (needed: number) => {
    if (cursor + needed <= out.length) return;
    let nextCap = out.length * 2;
    while (nextCap < cursor + needed) nextCap *= 2;
    const grown = new Float32Array(nextCap);
    grown.set(out.subarray(0, cursor));
    out = grown;
  };

  for (let rIdx = 0; rIdx < count; rIdx += 1) {
    const rect = rects[rIdx] as PlotRect;
    const x1 = rect.left + rect.width;
    const left = rect.left < x1 ? rect.left : x1;
    const right = rect.left < x1 ? x1 : rect.left;
    const y1 = rect.top + rect.height;
    const top = rect.top < y1 ? rect.top : y1;
    const bottom = rect.top < y1 ? y1 : rect.top;
    if (!(right > left) || !(bottom > top)) continue;

    const raw = rect.radius;
    // Fast path 1: sharp rectangle (no rounded corners).
    if (raw === undefined || raw === 0) {
      ensure(9);
      if (cursor > 0) {
        out[cursor] = out[cursor - 3] as number;
        out[cursor + 1] = Number.NaN;
        out[cursor + 2] = Number.NaN;
        cursor += 3;
      }
      const uBottom = 1 - (bottom + bleed) * invHeight;
      const uTop = 1 - (top + bleed) * invHeight;
      out[cursor] = (left + bleed) * invWidth;
      out[cursor + 1] = uBottom;
      out[cursor + 2] = uTop;
      out[cursor + 3] = (right + bleed) * invWidth;
      out[cursor + 4] = uBottom;
      out[cursor + 5] = uTop;
      cursor += 6;
      continue;
    }

    const w = right - left;
    const h = bottom - top;

    // Fast path 2: uniform radius across all 4 corners (heatmaps, uniform rounded bars).
    if (typeof raw === 'number') {
      const r = Math.max(0, Math.min(raw, w * 0.5, h * 0.5));
      if (r <= 0) {
        ensure(9);
        if (cursor > 0) {
          out[cursor] = out[cursor - 3] as number;
          out[cursor + 1] = Number.NaN;
          out[cursor + 2] = Number.NaN;
          cursor += 3;
        }
        const uBottom = 1 - (bottom + bleed) * invHeight;
        const uTop = 1 - (top + bleed) * invHeight;
        out[cursor] = (left + bleed) * invWidth;
        out[cursor + 1] = uBottom;
        out[cursor + 2] = uTop;
        out[cursor + 3] = (right + bleed) * invWidth;
        out[cursor + 4] = uBottom;
        out[cursor + 5] = uTop;
        cursor += 6;
        continue;
      }
      ensure((CORNER_STEPS * 2 + 3) * 3);
      if (cursor > 0) {
        out[cursor] = out[cursor - 3] as number;
        out[cursor + 1] = Number.NaN;
        out[cursor + 2] = Number.NaN;
        cursor += 3;
      }
      for (let step = 0; step <= CORNER_STEPS; step += 1) {
        const x = left + r * (CORNER_X_FACTOR[step] as number);
        const ins = r * (CORNER_Y_INSET[step] as number);
        out[cursor] = (x + bleed) * invWidth;
        out[cursor + 1] = 1 - (bottom - ins + bleed) * invHeight;
        out[cursor + 2] = 1 - (top + ins + bleed) * invHeight;
        cursor += 3;
      }
      const skipMid = left + r >= right - r;
      for (let step = skipMid ? CORNER_STEPS - 1 : CORNER_STEPS; step >= 0; step -= 1) {
        const x = right - r * (CORNER_X_FACTOR[step] as number);
        const ins = r * (CORNER_Y_INSET[step] as number);
        out[cursor] = (x + bleed) * invWidth;
        out[cursor + 1] = 1 - (bottom - ins + bleed) * invHeight;
        out[cursor + 2] = 1 - (top + ins + bleed) * invHeight;
        cursor += 3;
      }
      continue;
    }

    // General path: 4-corner tuple radii [tl, tr, br, bl].
    let scale = 1;
    let sum = raw[0] + raw[1];
    if (sum > w && sum > 0) scale = Math.min(scale, w / sum);
    sum = raw[3] + raw[2];
    if (sum > w && sum > 0) scale = Math.min(scale, w / sum);
    sum = raw[0] + raw[3];
    if (sum > h && sum > 0) scale = Math.min(scale, h / sum);
    sum = raw[1] + raw[2];
    if (sum > h && sum > 0) scale = Math.min(scale, h / sum);
    const tl = Math.max(0, raw[0] * scale);
    const tr = Math.max(0, raw[1] * scale);
    const br = Math.max(0, raw[2] * scale);
    const bl = Math.max(0, raw[3] * scale);
    const leftReach = tl > bl ? tl : bl;
    const rightReach = tr > br ? tr : br;

    let xCount = 0;
    CORNER_XS_SCRATCH[xCount++] = left;
    CORNER_XS_SCRATCH[xCount++] = right;
    for (let step = 0; step <= CORNER_STEPS; step += 1) {
      const f = CORNER_X_FACTOR[step] as number;
      if (tl > 0) CORNER_XS_SCRATCH[xCount++] = left + tl * f;
      if (bl > 0 && bl !== tl) CORNER_XS_SCRATCH[xCount++] = left + bl * f;
      if (tr > 0) CORNER_XS_SCRATCH[xCount++] = right - tr * f;
      if (br > 0 && br !== tr) CORNER_XS_SCRATCH[xCount++] = right - br * f;
    }
    const xs = CORNER_XS_SCRATCH.subarray(0, xCount);
    xs.sort();

    ensure((xCount + 1) * 3);
    if (cursor > 0) {
      out[cursor] = out[cursor - 3] as number;
      out[cursor + 1] = Number.NaN;
      out[cursor + 2] = Number.NaN;
      cursor += 3;
    }
    let prevX = Number.NaN;
    for (let i = 0; i < xCount; i += 1) {
      const x = xs[i] as number;
      if (x === prevX || x < left || x > right) continue;
      prevX = x;
      const fromLeft = x - left;
      const fromRight = right - x;
      let topInset = 0;
      let bottomInset = 0;
      if (fromLeft < leftReach || fromRight < rightReach) {
        const tiL = cornerInset(tl, fromLeft);
        const tiR = cornerInset(tr, fromRight);
        topInset = tiL > tiR ? tiL : tiR;
        const biL = cornerInset(bl, fromLeft);
        const biR = cornerInset(br, fromRight);
        bottomInset = biL > biR ? biL : biR;
      }
      out[cursor] = (x + bleed) * invWidth;
      out[cursor + 1] = 1 - (bottom - bottomInset + bleed) * invHeight;
      out[cursor + 2] = 1 - (top + topInset + bleed) * invHeight;
      cursor += 3;
    }
  }

  return out.slice(0, cursor);
}

/** A ChartGPU band series filling `rects` in one CSS colour (its alpha times `opacity`). */
export function rectBandSeries(
  rects: readonly PlotRect[],
  color: string,
  plotWidth: number,
  plotHeight: number,
  opacity = 1,
  bleed = 0,
): SeriesConfig | null {
  const data = rectBandData(rects, plotWidth, plotHeight, bleed);
  if (data.length === 0) return null;
  const fill = gpuColor(color);
  return {
    type: 'band',
    sampling: 'none',
    data,
    color: fill.color,
    areaStyle: { color: fill.color, opacity: opacity * fill.alpha },
  } as SeriesConfig;
}

/**
 * Rectangles grouped by colour (first-seen order) into band series, so a grid of a few
 * colours costs a few draws however many cells it has.
 */
export function rectSeriesByColor(
  rects: readonly (PlotRect & { color: string; opacity?: number | undefined })[],
  plotWidth: number,
  plotHeight: number,
  bleed = 0,
): SeriesConfig[] {
  const groups = new Map<string, { color: string; opacity: number; rects: PlotRect[] }>();
  for (let i = 0; i < rects.length; i += 1) {
    const rect = rects[i] as PlotRect & { color: string; opacity?: number | undefined };
    const opacity = rect.opacity ?? 1;
    const key = opacity === 1 ? rect.color : `${rect.color}|${opacity}`;
    let group = groups.get(key);
    if (!group) {
      group = { color: rect.color, opacity, rects: [] };
      groups.set(key, group);
    }
    group.rects.push(rect);
  }
  const series: SeriesConfig[] = [];
  for (const group of groups.values()) {
    const made = rectBandSeries(
      group.rects,
      group.color,
      plotWidth,
      plotHeight,
      group.opacity,
      bleed,
    );
    if (made) series.push(made);
  }
  return series;
}

// --------------------------------------------------------------------------- #
// Rules and colour
// --------------------------------------------------------------------------- #

/** The pixel column (or row) ECharts snaps a 1px line at `position` to. */
export function crispLine(position: number): number {
  return Math.floor(Math.round(position * 2) / 2);
}

/** A 1px vertical rule at chart x `x`, as a plot rectangle on the column ECharts uses. */
export function verticalRuleRect(plotLeft: number, x: number, plotHeight: number): PlotRect {
  return { left: crispLine(x) - plotLeft, top: 0, width: 1, height: plotHeight };
}

/** ChartGPU grid insets for `frame` in a chart of `size`, widened by `bleed` on every side. */
export function frameInsets(
  frame: PlotFrame,
  size: readonly [number, number],
  bleed = 0,
): GpuPlotInsets {
  return {
    left: frame.left - bleed,
    top: frame.top - bleed,
    right: size[0] - frame.left - frame.width - bleed,
    bottom: size[1] - frame.top - frame.height - bleed,
  };
}

/** A 1px horizontal rule at chart y `y`, on the row ECharts snaps it to, across the plot. */
export function horizontalRuleRect(frame: PlotFrame, y: number): PlotRect {
  return { left: 0, top: crispLine(y) - frame.top, width: frame.width, height: 1 };
}

/** ECharts' default hover emphasis: each RGB channel times 1.1, alpha kept. */
export function liftColor(color: string): string {
  const [r, g, b, a] = parseCssRgba(resolveCssColor(color));
  const lift = (channel: number) => Math.min(255, Math.floor(channel * (1 + LIFT)));
  return rgbaString([lift(r), lift(g), lift(b), a]);
}
