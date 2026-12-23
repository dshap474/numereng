/**
 * Declarative multi-pane market scene for the WebGPU price charts (PriceProfileChart,
 * MarketContextChart): panes placed the way ECharts grids were (px or `%` of the chart),
 * each with a time or value x axis, a nice value y axis and ordered drawing layers. This
 * module owns the types and the pixel layout (pane rectangles, ticks, labels, rules);
 * `marketSceneGpu.ts` paints the layers and `MarketSceneChart.tsx` hosts it.
 *
 * USAGE:
 *   const scene: MarketScene = { panes: [{ id: 'price', grid, x, y, layers, hover }], link: ['price'] };
 *   const layout = layoutMarketScene(scene, { width, height, fontSize });
 *   layout.panes[0].rect;      // { left, top, width, height } in CSS pixels
 *   layout.panes[0].yAt(101);  // pixel row of a value
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  hideCollidingExtremes,
  hideOverlappingLabels,
  type LabelSpan,
  type NiceValueScale,
  niceValueScale,
  valueUnit,
} from '../core/axisScale';
import type { NumerengPolylineMode } from '../core/gpuGeometry';
import { timeScaleTicks } from '../core/timeScale';
import { measureLabelWidth } from './axisLabelWidth';
import { crispAxisPixel, crispPixel } from './lineLayout';
import type { MarketCandle } from './marketPriceLayers';

// --------------------------------------------------------------------------- #
// Scene types
// --------------------------------------------------------------------------- #

/** CSS pixels, or a percentage of the chart's width (horizontal) or height (vertical). */
export type SceneLength = number | `${number}%`;

/** An ECharts grid box: any two of left/right/width and top/bottom/height. */
export interface SceneGrid {
  left?: SceneLength;
  right?: SceneLength;
  top?: SceneLength;
  bottom?: SceneLength;
  width?: SceneLength;
  height?: SceneLength;
}

/** One observation in pane value space; a null value breaks a line. */
export type ScenePoint = readonly [number, number | null];

interface LayerBase {
  /** Paint order: lower first (ECharts z). Rectangles always paint under strokes. */
  z?: number;
}

export interface SceneLineLayer extends LayerBase {
  kind: 'line';
  points: readonly ScenePoint[];
  color: string;
  /** Stroke width in CSS pixels. */
  width: number;
  /** Dash and gap in CSS pixels; solid when omitted. */
  dash?: readonly [number, number] | undefined;
  mode?: NumerengPolylineMode | undefined;
  /** Text at the last drawn point (ECharts `endLabel`). */
  endLabel?: { text: string; color: string } | undefined;
}

/** Small crosses every 8px along the study, preserving gaps. */
export interface SceneCrossLayer extends LayerBase {
  kind: 'crosses';
  points: readonly ScenePoint[];
  color: string;
}

export interface SceneCandleLayer extends LayerBase {
  kind: 'candles';
  bars: readonly MarketCandle[];
  up: string;
  down: string;
}

/** Interval columns from zero (volume), 80% of their interval wide. */
export interface SceneColumnLayer extends LayerBase {
  kind: 'columns';
  bars: readonly { time: number; value: number; duration: number }[];
  color: string;
}

/** ECharts bars on a time axis, coloured by sign, at most `maxWidth` wide. */
export interface SceneBarLayer extends LayerBase {
  kind: 'bars';
  points: readonly ScenePoint[];
  up: string;
  down: string;
  maxWidth: number;
}

/** Horizontal distribution rows: x is mass from zero, y the row's price span. */
export interface SceneProfileLayer extends LayerBase {
  kind: 'profile';
  rows: readonly (readonly [number, number])[];
  rowSize: number;
  fill: string;
  /** Fill of rows inside `band`. */
  bandFill: string;
  band?: readonly [number, number] | undefined;
  /** 1px outline colour of every row; null for filled rows. */
  outline: string | null;
}

/** Resting liquidity marks: one thin bar per cell, alpha by size. */
export interface SceneLiquidityLayer extends LayerBase {
  kind: 'liquidity';
  cells: readonly (readonly [number, number, number])[];
  duration: number;
  priceStep: number;
  maximum: number;
  color: string;
}

/** A full-height time band (ECharts markArea). */
export interface SceneXBandLayer extends LayerBase {
  kind: 'xband';
  from: number;
  to: number;
  color: string;
}

export type SceneLabelPosition = 'start' | 'end' | 'insideStartTop' | 'insideEndTop';

/** A horizontal reference segment (ECharts markLine between two coords). */
export interface SceneSegmentLayer extends LayerBase {
  kind: 'segment';
  from: number;
  to: number;
  value: number;
  color: string;
  width: number;
  dash: readonly [number, number];
  label?: { text: string; position: SceneLabelPosition; color: string } | undefined;
}

/** A dotted full-height time guide with an optional label at its top. */
export interface SceneGuideLayer extends LayerBase {
  kind: 'guide';
  at: number;
  color: string;
  label?: { text: string; color: string } | undefined;
}

export type SceneMarkerSymbol = 'circle' | 'diamond' | 'arrow';
export type SceneMarkerLabelPosition = 'top' | 'bottom' | 'left' | 'right';

export interface SceneMarker {
  key: string;
  time: number;
  value: number;
  symbol: SceneMarkerSymbol;
  /** Symbol size in CSS pixels. */
  size: number;
  /** Points down (rotated 180 degrees). */
  down: boolean;
  /** Symbol offset from the point, CSS pixels (y down). */
  offset: readonly [number, number];
  color: string;
  label?:
    | {
        text: string;
        position: SceneMarkerLabelPosition;
        color: string;
        background?: string | undefined;
      }
    | undefined;
  /** Item tooltip HTML shown while the pointer is on the symbol. */
  tooltip: string;
}

export interface SceneMarkerLayer extends LayerBase {
  kind: 'markers';
  markers: readonly SceneMarker[];
}

/** Execution dots: `size` is the diameter in CSS pixels. */
export interface SceneFillLayer extends LayerBase {
  kind: 'fills';
  points: readonly { time: number; price: number; size: number; solid: boolean }[];
  color: string;
  /** Ring stroke width of hollow dots. */
  ringWidth: number;
}

export type SceneLayer =
  | SceneLineLayer
  | SceneCrossLayer
  | SceneCandleLayer
  | SceneColumnLayer
  | SceneBarLayer
  | SceneProfileLayer
  | SceneLiquidityLayer
  | SceneXBandLayer
  | SceneSegmentLayer
  | SceneGuideLayer
  | SceneMarkerLayer
  | SceneFillLayer;

export interface SceneXAxis {
  type: 'time' | 'value';
  min: number;
  max: number;
  /** Tick label text; no labels when omitted. */
  labels?: ((value: number) => string) | undefined;
  /** Axis rule colour; no rule when omitted. */
  line?: string | undefined;
  /** Follows the pointer (and links to the other linked panes). */
  pointer: boolean;
}

export interface SceneYAxis {
  /** Data extent; ends the caller fixes with min / max override it. */
  extent: readonly [number, number] | null;
  min?: number | undefined;
  max?: number | undefined;
  splitNumber: number;
  labels?:
    | {
        format: (value: number) => string;
        /** Gap between the label and the plot edge. */
        margin: number;
        showMinLabel?: boolean | undefined;
        showMaxLabel?: boolean | undefined;
      }
    | undefined;
  /** Gridlines on every tick. */
  split?: { color: string; opacity: number } | undefined;
  /** The horizontal crosshair in this pane: none, a line, or a line with the value pinned. */
  pointer: 'none' | 'line' | 'label';
  pointerFormat?: ((value: number) => string) | undefined;
}

/** One series as the axis tooltip sees it: `data[i][0]` is the x value. */
export interface SceneHoverSeries {
  id: string;
  name: string;
  color: string;
  data: readonly (readonly unknown[])[];
}

export interface ScenePane {
  id: string;
  grid: SceneGrid;
  x: SceneXAxis;
  y: SceneYAxis;
  layers: readonly SceneLayer[];
  /** Series the axis trigger reads, in series order. */
  hover: readonly SceneHoverSeries[];
}

export interface SceneTitle {
  text: string;
  left: SceneLength;
  top: SceneLength;
}

export interface SceneLegend {
  items: readonly { label: string; color: string }[];
  right: SceneLength;
  top: SceneLength;
}

export interface MarketScene {
  panes: readonly ScenePane[];
  /** Pane ids whose time axes share the pointer, in axis order. */
  link: readonly string[];
  /** Time ticks in UTC rather than local time. */
  utc: boolean;
  titles?: readonly SceneTitle[] | undefined;
  legend?: SceneLegend | undefined;
}

// --------------------------------------------------------------------------- #
// Layout types
// --------------------------------------------------------------------------- #

export interface SceneRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface SceneText {
  key: string;
  text: string;
  x: number;
  y: number;
  /** Which side of `x` the text runs to. */
  align: 'start' | 'center' | 'end';
  /** Which part of the text sits on `y`. */
  baseline: 'top' | 'middle' | 'bottom';
  color: string;
  background?: string | undefined;
}

export interface SceneRule {
  key: string;
  left: number;
  top: number;
  width: number;
  height: number;
  color: string;
  opacity?: number | undefined;
  pattern: 'solid' | 'dotted';
}

export interface ScenePaneLayout {
  pane: ScenePane;
  rect: SceneRect;
  yScale: NiceValueScale;
  xAt: (value: number) => number;
  yAt: (value: number) => number;
  xValue: (pixel: number) => number;
  yValue: (pixel: number) => number;
  /** Pixel rows of the gridlines. */
  splitRows: readonly number[];
}

export interface MarketSceneLayout {
  width: number;
  height: number;
  panes: readonly ScenePaneLayout[];
  texts: readonly SceneText[];
  rules: readonly SceneRule[];
}

export interface MarketSceneLayoutOptions {
  width: number;
  height: number;
  fontSize: number;
  /** Axis label colour. */
  axisColor: string;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** ECharts' time-axis label margin. */
const X_LABEL_MARGIN = 8;
/** Clearance ECharts keeps around a time label (its `padding: [0, 6]`). */
const TIME_LABEL_PADDING = 12;

// --------------------------------------------------------------------------- #
// Grid placement
// --------------------------------------------------------------------------- #

export function sceneLength(value: SceneLength | undefined, total: number): number | undefined {
  if (value == null) return undefined;
  if (typeof value === 'number') return value;
  return (Number.parseFloat(value) / 100) * total;
}

/** ECharts' getLayoutRect for a grid inside a `width` x `height` chart. */
export function sceneGridRect(grid: SceneGrid, width: number, height: number): SceneRect {
  const axis = (
    start: SceneLength | undefined,
    end: SceneLength | undefined,
    size: SceneLength | undefined,
    total: number,
  ): [number, number] => {
    const a = sceneLength(start, total);
    const b = sceneLength(end, total);
    const s = sceneLength(size, total);
    if (s != null && a != null) return [a, s];
    if (s != null && b != null) return [total - b - s, s];
    const from = a ?? 0;
    return [from, total - from - (b ?? 0)];
  };
  const [left, w] = axis(grid.left, grid.right, grid.width, width);
  const [top, h] = axis(grid.top, grid.bottom, grid.height, height);
  return { left, top, width: Math.max(0, w), height: Math.max(0, h) };
}

// --------------------------------------------------------------------------- #
// Axes
// --------------------------------------------------------------------------- #

function yScaleOf(axis: SceneYAxis): NiceValueScale {
  return niceValueScale({
    extent: axis.extent,
    min: axis.min,
    max: axis.max,
    splitNumber: axis.splitNumber,
  });
}

function yLabels(layout: ScenePaneLayout, fontSize: number, color: string): SceneText[] {
  const labels = layout.pane.y.labels;
  if (!labels) return [];
  const ticks = layout.yScale.ticks;
  const rows = ticks.map((tick) => layout.yAt(tick));
  const visible = ticks.map(() => true);
  if (labels.showMinLabel === false) visible[0] = false;
  if (labels.showMaxLabel === false) visible[ticks.length - 1] = false;
  const check = visible.slice();
  hideCollidingExtremes(
    rows.map((row) => ({ center: row, size: fontSize })),
    check,
  );
  if (labels.showMinLabel === undefined) visible[0] = check[0] ?? true;
  if (labels.showMaxLabel === undefined)
    visible[ticks.length - 1] = check[ticks.length - 1] ?? true;
  const x = layout.rect.left - labels.margin;
  return ticks.flatMap((tick, index) =>
    visible[index]
      ? [
          {
            key: `y:${layout.pane.id}:${tick}`,
            text: labels.format(tick),
            x,
            y: rows[index] as number,
            align: 'end' as const,
            baseline: 'middle' as const,
            color,
          },
        ]
      : [],
  );
}

function xLabels(
  layout: ScenePaneLayout,
  utc: boolean,
  fontSize: number,
  color: string,
): SceneText[] {
  const { x } = layout.pane;
  if (!x.labels || x.type !== 'time') return [];
  const format = x.labels;
  // ECharts hides the extent ticks' labels.
  const entries = timeScaleTicks([x.min, x.max], { utc })
    .slice(1, -1)
    .map((tick) => ({ tick, text: format(tick.value), px: layout.xAt(tick.value) }));
  const spans: LabelSpan[] = entries.map((entry) => ({
    center: entry.px,
    size: measureLabelWidth([entry.text], fontSize) + TIME_LABEL_PADDING,
    priority: 10 + entry.tick.level,
  }));
  const visible = entries.map((entry) => entry.text !== '');
  hideOverlappingLabels(spans, visible);
  const y = layout.rect.top + layout.rect.height + X_LABEL_MARGIN;
  return entries.flatMap((entry, index) =>
    visible[index]
      ? [
          {
            key: `x:${layout.pane.id}:${entry.tick.value}`,
            text: entry.text,
            x: entry.px,
            y,
            align: 'center' as const,
            baseline: 'top' as const,
            color,
          },
        ]
      : [],
  );
}

// --------------------------------------------------------------------------- #
// Layout
// --------------------------------------------------------------------------- #

export function layoutScenePane(pane: ScenePane, width: number, height: number): ScenePaneLayout {
  const rect = sceneGridRect(pane.grid, width, height);
  const yScale = yScaleOf(pane.y);
  const xSpan = pane.x.max - pane.x.min;
  const xAt = (value: number) =>
    rect.left + (xSpan === 0 ? 0.5 : (value - pane.x.min) / xSpan) * rect.width;
  const yAt = (value: number) => rect.top + (1 - valueUnit(yScale, value)) * rect.height;
  const xValue = (pixel: number) =>
    pane.x.min + ((pixel - rect.left) / Math.max(1, rect.width)) * xSpan;
  const [low, high] = yScale.domain;
  const yValue = (pixel: number) =>
    low + (1 - (pixel - rect.top) / Math.max(1, rect.height)) * (high - low);
  const splitRows = pane.y.split ? yScale.ticks.map((tick) => crispPixel(yAt(tick))) : [];
  return { pane, rect, yScale, xAt, yAt, xValue, yValue, splitRows };
}

export function layoutMarketScene(
  scene: MarketScene,
  { width, height, fontSize, axisColor }: MarketSceneLayoutOptions,
): MarketSceneLayout {
  const panes = scene.panes.map((pane) => layoutScenePane(pane, width, height));
  const texts: SceneText[] = [];
  const rules: SceneRule[] = [];
  for (const layout of panes) {
    texts.push(...yLabels(layout, fontSize, axisColor));
    texts.push(...xLabels(layout, scene.utc, fontSize, axisColor));
    const { rect, pane } = layout;
    if (pane.x.line)
      rules.push({
        key: `axis:${pane.id}`,
        left: rect.left,
        top: crispAxisPixel(rect.top + rect.height),
        width: rect.width,
        height: 1,
        color: pane.x.line,
        pattern: 'solid',
      });
  }
  for (const [index, title] of (scene.titles ?? []).entries()) {
    texts.push({
      key: `title:${index}`,
      text: title.text,
      x: sceneLength(title.left, width) ?? 0,
      y: sceneLength(title.top, height) ?? 0,
      align: 'start',
      baseline: 'top',
      color: axisColor,
    });
  }
  return { width, height, panes, texts, rules };
}
