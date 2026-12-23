/**
 * LineChart pixel layout, reproducing ECharts' grid: the label-containing insets
 * (`containLabel`), value labels with extreme-label hiding, time labels with `hideOverlap`,
 * rotated axis names, and the crisp pixel rows ECharts snaps 1px rules to. Pure; the
 * overlay renders it and the GPU option reads its plot rectangle.
 *
 * USAGE:
 *   const insets = lineInsets(plot, { mode: 'contain', nameBand, drawsTimeAxis, fontSize });
 *   const layout = lineLayout(plot, insets, { width, height, ... });
 *   layout.plot;       // { left, top, width, height } in CSS pixels
 *   layout.yLabels;    // visible value labels with their positions
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { hideCollidingExtremes, hideOverlappingLabels, type LabelSpan } from '../core/axisScale';
import { NUMERENG_CHART_INSET, NUMERENG_CHART_LABEL_GAP } from '../core/geometry';
import { measureLabelWidth, measureSingleLabelWidth } from './axisLabelWidth';
import type { LineAxis, LinePlot } from './lineModel';
import { plotUnitX, plotUnitY } from './lineModel';
import { formatTimeTick } from './timeAxisFormat';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface LineInsets {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export interface LinePlotRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface LineTickLabel {
  key: string;
  text: string;
  x: number;
  y: number;
  /** Which side of `x` the text runs to: `end` right-aligns it (left axis). */
  align: 'start' | 'center' | 'end';
}

export interface LineAxisName {
  key: string;
  text: string;
  /** Centre of the rotated name. */
  x: number;
  y: number;
}

export interface LineLayout {
  plot: LinePlotRect;
  yLabels: readonly LineTickLabel[];
  xLabels: readonly LineTickLabel[];
  names: readonly LineAxisName[];
}

export type LineInsetMode =
  | { mode: 'contain'; nameBand: number }
  | { mode: 'fixed'; insets: LineInsets };

export interface LineLayoutOptions {
  width: number;
  height: number;
  fontSize: number;
  drawsTimeAxis: boolean;
  timeZone: 'local' | 'utc';
  /** Gap between the plot's left edge and the primary axis name (ECharts `nameGap`). */
  primaryNameGap: number;
  /** Margin between a value label and the plot edge. */
  labelMargin: number;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** Height ECharts measures a single text line at: the width of a full-width glyph. */
const textHeight = (fontSize: number) => fontSize;
/** Clearance ECharts keeps around a time label (its `padding: [0, 6]`). */
const TIME_LABEL_PADDING = 12;
/** ECharts' `nameGap` for the right-hand axes. */
const RIGHT_NAME_GAP = 50;
/**
 * ECharts sizes containLabel from label rects measured in its default `sans-serif`, not the
 * face the labels are drawn in, so the plot edge is measured the same way.
 */
const CONTAIN_LABEL_FONT = 'sans-serif';

// --------------------------------------------------------------------------- #
// Insets
// --------------------------------------------------------------------------- #

function widestLabel(axis: LineAxis, fontSize: number): number {
  return measureLabelWidth(
    axis.scale.ticks.map((tick) => axis.format(tick)),
    fontSize,
    CONTAIN_LABEL_FONT,
  );
}

/**
 * Plot insets. `contain` mirrors ECharts' containLabel: the card inset plus the widest
 * label of every tick (hidden extremes included) and the label margin on each labelled
 * side. The tertiary axis' 72px offset is not counted, as ECharts does not count it.
 */
export function lineInsets(
  plot: LinePlot,
  inset: LineInsetMode,
  fontSize: number,
  drawsTimeAxis: boolean,
): LineInsets {
  if (inset.mode === 'fixed') return inset.insets;
  let left = NUMERENG_CHART_INSET + inset.nameBand;
  let right = NUMERENG_CHART_INSET;
  for (const axis of plot.axes) {
    if (!axis.labels || axis.role === 'benchmark') continue;
    const room = widestLabel(axis, fontSize) + NUMERENG_CHART_LABEL_GAP;
    if (axis.role === 'primary') left += room;
    else right += room;
  }
  const bottom =
    NUMERENG_CHART_INSET +
    (drawsTimeAxis && plot.timeTicks.length > 0
      ? textHeight(fontSize) + NUMERENG_CHART_LABEL_GAP
      : 0);
  return { left, right, top: NUMERENG_CHART_INSET, bottom };
}

// --------------------------------------------------------------------------- #
// Labels
// --------------------------------------------------------------------------- #

function valueLabels(
  axis: LineAxis,
  index: number,
  rect: LinePlotRect,
  options: LineLayoutOptions,
): LineTickLabel[] {
  if (!axis.labels || axis.role === 'benchmark') return [];
  const ticks = axis.scale.ticks;
  const len = ticks.length;
  if (len === 0) return [];
  const ys = new Array<number>(len);
  const visible = new Array<boolean>(len);
  const spans = new Array<LabelSpan>(len);
  const labelH = textHeight(options.fontSize);
  for (let i = 0; i < len; i += 1) {
    const y = rect.top + (1 - plotUnitY(axis, ticks[i] as number)) * rect.height;
    ys[i] = y;
    visible[i] = true;
    spans[i] = { center: y, size: labelH };
  }
  if (axis.showMinLabel === false) visible[0] = false;
  if (axis.showMaxLabel === false) visible[len - 1] = false;
  // Only an extreme left to ECharts' default (not explicitly hidden) is tested for overlap.
  const check = visible.slice();
  hideCollidingExtremes(spans, check);
  if (axis.showMinLabel === undefined) visible[0] = check[0] ?? true;
  if (axis.showMaxLabel === undefined) visible[len - 1] = check[len - 1] ?? true;
  const right = axis.role !== 'primary';
  const x = right
    ? rect.left + rect.width + axis.offset + options.labelMargin
    : rect.left - options.labelMargin;
  const align = right ? ('start' as const) : ('end' as const);
  const out: LineTickLabel[] = [];
  for (let tickIndex = 0; tickIndex < len; tickIndex += 1) {
    if (!visible[tickIndex]) continue;
    const tick = ticks[tickIndex] as number;
    out.push({
      key: `${index}:${tick}`,
      text: axis.format(tick),
      x,
      y: ys[tickIndex] as number,
      align,
    });
  }
  return out;
}

const TICK_DATE = new Date(0);

function timeLabels(
  plot: LinePlot,
  rect: LinePlotRect,
  options: LineLayoutOptions,
): LineTickLabel[] {
  if (!options.drawsTimeAxis || !plot.xExtent) return [];
  const ticks = plot.timeTicks;
  const innerCount = ticks.length - 2;
  if (innerCount <= 0) return [];
  const domain: readonly [Date, Date] = [new Date(plot.xExtent[0]), new Date(plot.xExtent[1])];
  const texts = new Array<string>(innerCount);
  const xs = new Array<number>(innerCount);
  const spans = new Array<LabelSpan>(innerCount);
  const visible = new Array<boolean>(innerCount);
  // ECharts hides the extent ticks' labels; the formatter sees each tick's full-list index.
  for (let offset = 0; offset < innerCount; offset += 1) {
    const tick = ticks[offset + 1] as (typeof ticks)[number];
    TICK_DATE.setTime(tick.value);
    const text = formatTimeTick(TICK_DATE, domain, offset + 1, options.timeZone);
    const x = rect.left + plotUnitX(plot, tick.value) * rect.width;
    texts[offset] = text;
    xs[offset] = x;
    spans[offset] = {
      center: x,
      size: measureSingleLabelWidth(text, options.fontSize) + TIME_LABEL_PADDING,
      priority: 10 + tick.level,
    };
    visible[offset] = text !== '';
  }
  hideOverlappingLabels(spans, visible);
  const y = rect.top + rect.height + NUMERENG_CHART_LABEL_GAP;
  const out: LineTickLabel[] = [];
  for (let index = 0; index < innerCount; index += 1) {
    if (!visible[index]) continue;
    const tick = ticks[index + 1] as (typeof ticks)[number];
    out.push({
      key: `t${tick.value}`,
      text: texts[index] as string,
      x: xs[index] as number,
      y,
      align: 'center' as const,
    });
  }
  return out;
}

function axisNames(plot: LinePlot, rect: LinePlotRect, options: LineLayoutOptions): LineAxisName[] {
  const half = textHeight(options.fontSize) / 2;
  const y = rect.top + rect.height / 2;
  return plot.axes.flatMap((axis) => {
    if (!axis.name || axis.role === 'benchmark') return [];
    // A primary name ends nameGap left of the plot; right-hand names start nameGap right
    // of their axis line. Both read bottom to top.
    const x =
      axis.role === 'primary'
        ? rect.left - options.primaryNameGap - half
        : rect.left + rect.width + axis.offset + RIGHT_NAME_GAP + half;
    return [{ key: axis.role, text: axis.name, x, y }];
  });
}

export function lineLayout(
  plot: LinePlot,
  insets: LineInsets,
  options: LineLayoutOptions,
): LineLayout {
  const rect: LinePlotRect = {
    left: insets.left,
    top: insets.top,
    width: Math.max(0, options.width - insets.left - insets.right),
    height: Math.max(0, options.height - insets.top - insets.bottom),
  };
  return {
    plot: rect,
    yLabels: plot.axes.flatMap((axis, index) => valueLabels(axis, index, rect, options)),
    xLabels: timeLabels(plot, rect, options),
    names: axisNames(plot, rect, options),
  };
}

// --------------------------------------------------------------------------- #
// Pixel snapping
// --------------------------------------------------------------------------- #

/**
 * The pixel row (or column) ECharts' subpixel optimisation puts a 1px split line or marker
 * line at `position` in.
 */
export function crispPixel(position: number): number {
  return Math.floor(Math.round(position * 2) / 2);
}

/** The same for an axis line, which ECharts snaps towards the plot instead (a row up). */
export function crispAxisPixel(position: number): number {
  return Math.ceil(Math.round(position * 2) / 2) - 1;
}
