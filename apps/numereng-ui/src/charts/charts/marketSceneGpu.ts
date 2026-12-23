/**
 * Paints a laid-out MarketScene on the GPU: one ChartGPU plot covering the whole chart in
 * CSS-pixel units (y up), every filled shape (candles, columns, bars, profile rows,
 * liquidity marks, gridlines, bands, 1px rules) as NaN-separated `band` rectangles and
 * every stroke as a NaN-broken `line`, each clipped on the CPU to its pane the way ECharts
 * clipped it to its grid. ChartGPU paints all bands before all lines, so z orders within
 * each kind. Rebuilt on data change and resize only, never on hover.
 *
 * USAGE:
 *   const option = marketSceneGpuOption(theme, layout);
 *   <NumerengGpuChart option={option} ... />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';

import { dashPolyline, linePolyline } from '../core/gpuGeometry';
import { gpuColor, gpuPlotOption, gpuStrokeWidth } from '../core/gpuOption';
import type { NumerengChartTheme } from '../hooks/useChartTheme';
import { crispPixel } from './lineLayout';
import type { MarketCandle } from './marketPriceLayers';
import type {
  MarketSceneLayout,
  SceneBarLayer,
  SceneCandleLayer,
  SceneColumnLayer,
  SceneCrossLayer,
  SceneLayer,
  SceneLineLayer,
  SceneLiquidityLayer,
  ScenePaneLayout,
  SceneProfileLayer,
  SceneRect,
  SceneSegmentLayer,
} from './marketScene';

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** ECharts clips a line series to its grid widened by half the stroke, rounded up here. */
const CLIP_BLEED = 1;
const CROSS_SPACING = 8;
const CROSS_RADIUS = 1.5;
const CANDLE_MAX_WIDTH = 18;
/** Alpha steps the liquidity marks are bucketed into (one band series per step). */
const LIQUIDITY_ALPHA_STEPS = 64;
/** Default series z (ECharts). */
const SERIES_Z = 2;

// --------------------------------------------------------------------------- #
// Batches
// --------------------------------------------------------------------------- #

interface Batch {
  z: number;
  order: number;
  color: string;
  alpha: number;
  width: number;
  buf: Float32Array;
  len: number;
}

function ensureBatchCapacity(batch: Batch, needed: number): Float32Array {
  const req = batch.len + needed;
  if (req <= batch.buf.length) return batch.buf;
  let cap = batch.buf.length * 2;
  while (cap < req) cap *= 2;
  const grown = new Float32Array(cap);
  grown.set(batch.buf.subarray(0, batch.len));
  batch.buf = grown;
  return grown;
}

function pushBandRect(
  batch: Batch,
  h: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  clip?: SceneRect,
): void {
  let left = x0 < x1 ? x0 : x1;
  let right = x0 < x1 ? x1 : x0;
  let top = y0 < y1 ? y0 : y1;
  let bottom = y0 < y1 ? y1 : y0;
  if (clip) {
    if (clip.left > left) left = clip.left;
    const clipRight = clip.left + clip.width;
    if (clipRight < right) right = clipRight;
    if (clip.top > top) top = clip.top;
    const clipBottom = clip.top + clip.height;
    if (clipBottom < bottom) bottom = clipBottom;
  }
  if (!(right > left && bottom > top)) return;
  const buf = ensureBatchCapacity(batch, 9);
  const o = batch.len;
  const low = h - bottom;
  const high = h - top;
  buf[o] = left;
  buf[o + 1] = low;
  buf[o + 2] = high;
  buf[o + 3] = right;
  buf[o + 4] = low;
  buf[o + 5] = high;
  buf[o + 6] = Number.NaN;
  buf[o + 7] = Number.NaN;
  buf[o + 8] = Number.NaN;
  batch.len = o + 9;
}

/** Rectangles and strokes in chart pixels (y down), grouped by layer and colour. */
export class GpuSceneBatch {
  private readonly bands = new Map<string, Batch>();
  private readonly lines = new Map<string, Batch>();
  private order = 0;
  private lastBandZ = Number.NaN;
  private lastBandLayer = Number.NaN;
  private lastBandColor = '';
  private lastBandOpacity = Number.NaN;
  private lastBand: Batch | undefined;

  constructor(private readonly height: number) {}

  private batch(
    store: Map<string, Batch>,
    z: number,
    layer: number,
    color: string,
    opacity: number,
    width = 0,
  ): Batch {
    const key = `${z}|${layer}|${color}|${opacity}|${width}`;
    let batch = store.get(key);
    if (!batch) {
      const parsed = gpuColor(color);
      batch = {
        z,
        order: this.order++,
        color: parsed.color,
        alpha: parsed.alpha * opacity,
        width,
        buf: new Float32Array(256),
        len: 0,
      };
      store.set(key, batch);
    }
    return batch;
  }

  /** Resolves a band batch once for tight painter loops (candles, liquidity, crosses). */
  bandBatch(z: number, layer: number, color: string, opacity = 1): Batch {
    if (
      this.lastBand !== undefined &&
      this.lastBandZ === z &&
      this.lastBandLayer === layer &&
      this.lastBandColor === color &&
      this.lastBandOpacity === opacity
    ) {
      return this.lastBand;
    }
    const batch = this.batch(this.bands, z, layer, color, opacity);
    this.lastBandZ = z;
    this.lastBandLayer = layer;
    this.lastBandColor = color;
    this.lastBandOpacity = opacity;
    this.lastBand = batch;
    return batch;
  }

  /** Appends a clipped filled rectangle directly to a pre-resolved band batch. */
  rectTo(batch: Batch, x0: number, y0: number, x1: number, y1: number, clip?: SceneRect): void {
    pushBandRect(batch, this.height, x0, y0, x1, y1, clip);
  }

  /** A filled rectangle, clipped to `clip` when given. */
  rect(
    z: number,
    layer: number,
    color: string,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    clip?: SceneRect,
    opacity = 1,
  ): void {
    const batch = this.bandBatch(z, layer, color, opacity);
    pushBandRect(batch, this.height, x0, y0, x1, y1, clip);
  }

  /** A NaN-broken pixel polyline, already clipped. */
  line(
    z: number,
    layer: number,
    color: string,
    width: number,
    points: ArrayLike<number>,
    opacity = 1,
  ): void {
    const count = points.length;
    if (count < 4) return;
    const batch = this.batch(this.lines, z, layer, color, opacity, width);
    const sep = batch.len > 0 ? 2 : 0;
    const buf = ensureBatchCapacity(batch, sep + count);
    let o = batch.len;
    if (sep > 0) {
      buf[o] = Number.NaN;
      buf[o + 1] = Number.NaN;
      o += 2;
    }
    const h = this.height;
    for (let index = 0; index < count; index += 2) {
      const y = points[index + 1] as number;
      buf[o] = points[index] as number;
      buf[o + 1] = Number.isNaN(y) ? Number.NaN : h - y;
      o += 2;
    }
    batch.len = o;
  }

  series(): SeriesConfig[] {
    const sorted = (store: Map<string, Batch>) =>
      [...store.values()].sort((a, b) => a.z - b.z || a.order - b.order);
    const out: SeriesConfig[] = [];
    for (const batch of sorted(this.bands)) {
      if (batch.len === 0 || batch.alpha <= 0) continue;
      out.push({
        type: 'band',
        sampling: 'none',
        data: batch.buf.slice(0, batch.len),
        color: batch.color,
        areaStyle: { color: batch.color, opacity: batch.alpha },
        lineStyle: { width: 0, opacity: 0 },
      });
    }
    for (const batch of sorted(this.lines)) {
      if (batch.len === 0 || batch.alpha <= 0) continue;
      out.push({
        type: 'line',
        sampling: 'none',
        data: batch.buf.slice(0, batch.len),
        color: batch.color,
        lineStyle: {
          width: gpuStrokeWidth(batch.width),
          color: batch.color,
          opacity: batch.alpha,
        },
      });
    }
    return out;
  }
}

// --------------------------------------------------------------------------- #
// Clipping
// --------------------------------------------------------------------------- #

/** Liang-Barsky clip of a NaN-broken polyline to a rectangle; runs split where they leave it. */
export function clipPolyline(line: ArrayLike<number>, rect: SceneRect, bleed = 0): number[] {
  const minX = rect.left - bleed;
  const maxX = rect.left + rect.width + bleed;
  const minY = rect.top - bleed;
  const maxY = rect.top + rect.height + bleed;
  const out: number[] = [];
  let open = false;
  let has = false;
  let px = 0;
  let py = 0;
  const len = line.length;
  for (let index = 0; index < len; index += 2) {
    const x = line[index] as number;
    const y = line[index + 1] as number;
    if (Number.isNaN(x) || Number.isNaN(y)) {
      open = false;
      has = false;
      continue;
    }
    if (!has) {
      has = true;
      px = x;
      py = y;
      continue;
    }
    const dx = x - px;
    const dy = y - py;
    let t0 = 0;
    let t1 = 1;
    let visible = true;

    // Edge 1: -dx, px - minX
    if (dx === 0) {
      if (px < minX || px > maxX) visible = false;
    } else {
      const rLeft = (px - minX) / -dx;
      const rRight = (maxX - px) / dx;
      if (dx > 0) {
        if (rLeft > t1 || rRight < t0) visible = false;
        else {
          if (rLeft > t0) t0 = rLeft;
          if (rRight < t1) t1 = rRight;
        }
      } else if (rRight > t1 || rLeft < t0) {
        visible = false;
      } else {
        if (rRight > t0) t0 = rRight;
        if (rLeft < t1) t1 = rLeft;
      }
    }

    // Edge 2: -dy, py - minY & dy, maxY - py
    if (visible) {
      if (dy === 0) {
        if (py < minY || py > maxY) visible = false;
      } else {
        const rTop = (py - minY) / -dy;
        const rBottom = (maxY - py) / dy;
        if (dy > 0) {
          if (rTop > t1 || rBottom < t0) visible = false;
          else {
            if (rTop > t0) t0 = rTop;
            if (rBottom < t1) t1 = rBottom;
          }
        } else if (rBottom > t1 || rTop < t0) {
          visible = false;
        } else {
          if (rBottom > t0) t0 = rBottom;
          if (rTop < t1) t1 = rTop;
        }
      }
    }

    if (visible && t0 <= t1) {
      if (!open || t0 > 0) {
        const outLen = out.length;
        if (outLen > 0) {
          const last = out[outLen - 1] as number;
          if (!Number.isNaN(last)) out.push(Number.NaN, Number.NaN);
        }
        out.push(px + t0 * dx, py + t0 * dy);
      }
      out.push(px + t1 * dx, py + t1 * dy);
      open = t1 === 1;
    } else {
      open = false;
    }
    px = x;
    py = y;
  }
  return out;
}

// --------------------------------------------------------------------------- #
// Linear coordinate helpers
// --------------------------------------------------------------------------- #

function paneLinearTransform(pane: ScenePaneLayout) {
  const { rect, yScale } = pane;
  const xMin = pane.pane.x.min;
  const xSpan = pane.pane.x.max - xMin;
  const xScale = xSpan === 0 ? 0 : rect.width / xSpan;
  const xOffset = xSpan === 0 ? rect.left + rect.width * 0.5 : rect.left - xMin * xScale;
  const [yLow, yHigh] = yScale.domain;
  const ySpan = yHigh - yLow;
  const yLog = yScale.type === 'log';
  const yScaleLin = ySpan === 0 ? 0 : -rect.height / ySpan;
  const yOffsetLin =
    ySpan === 0
      ? rect.top + rect.height * 0.5
      : rect.top + rect.height + (yLow * rect.height) / ySpan;
  return { xScale, xOffset, yLog, yScaleLin, yOffsetLin };
}

// --------------------------------------------------------------------------- #
// Layer painters
// --------------------------------------------------------------------------- #

function pixelLine(layer: SceneLineLayer | SceneCrossLayer, pane: ScenePaneLayout): Float32Array {
  const points = layer.points;
  const count = points.length;
  const xs = new Float64Array(count);
  const ys = new Float64Array(count);
  const { xScale, xOffset, yLog, yScaleLin, yOffsetLin } = paneLinearTransform(pane);
  if (!yLog) {
    for (let index = 0; index < count; index += 1) {
      const pt = points[index] as readonly [number, number | null];
      const value = pt[1];
      xs[index] = pt[0] * xScale + xOffset;
      ys[index] =
        value == null || !Number.isFinite(value) ? Number.NaN : value * yScaleLin + yOffsetLin;
    }
  } else {
    for (let index = 0; index < count; index += 1) {
      const pt = points[index] as readonly [number, number | null];
      const value = pt[1];
      xs[index] = pt[0] * xScale + xOffset;
      ys[index] = value == null || !Number.isFinite(value) ? Number.NaN : pane.yAt(value);
    }
  }
  return linePolyline(xs, ys, layer.kind === 'line' ? (layer.mode ?? 'linear') : 'linear');
}

function paintLine(batch: GpuSceneBatch, layer: SceneLineLayer, pane: ScenePaneLayout, id: number) {
  const line = pixelLine(layer, pane);
  const dashed = layer.dash ? dashPolyline(line, 1, 1, layer.dash) : line;
  batch.line(
    layer.z ?? SERIES_Z,
    id,
    layer.color,
    layer.width,
    clipPolyline(dashed, pane.rect, CLIP_BLEED),
  );
}

function paintCrosses(
  batch: GpuSceneBatch,
  layer: SceneCrossLayer,
  pane: ScenePaneLayout,
  id: number,
) {
  const line = pixelLine(layer, pane);
  const { rect } = pane;
  const target = batch.bandBatch(layer.z ?? SERIES_Z, id, layer.color);
  // Anchored to plot pixels, so crosses keep their spacing on every zoom.
  const origin = rect.left + CROSS_SPACING / 2;
  const maxX = rect.left + rect.width - CROSS_RADIUS;
  for (let index = 2; index < line.length; index += 2) {
    const fromX = line[index - 2] as number;
    const fromY = line[index - 1] as number;
    const toX = line[index] as number;
    const toY = line[index + 1] as number;
    if (
      Number.isNaN(fromX) ||
      Number.isNaN(fromY) ||
      Number.isNaN(toX) ||
      Number.isNaN(toY) ||
      toX <= fromX
    ) {
      continue;
    }
    const first =
      origin + Math.max(0, Math.floor((fromX - origin) / CROSS_SPACING) + 1) * CROSS_SPACING;
    const last = toX < maxX ? toX : maxX;
    const slope = (toY - fromY) / (toX - fromX);
    for (let x = first; x <= last; x += CROSS_SPACING) {
      const y = fromY + (x - fromX) * slope;
      batch.rectTo(target, x - CROSS_RADIUS, y - 0.5, x + CROSS_RADIUS, y + 0.5, rect);
      batch.rectTo(target, x - 0.5, y - CROSS_RADIUS, x + 0.5, y - 0.5, rect);
      batch.rectTo(target, x - 0.5, y + 0.5, x + 0.5, y + CROSS_RADIUS, rect);
    }
  }
}

function paintCandles(
  batch: GpuSceneBatch,
  layer: SceneCandleLayer,
  pane: ScenePaneLayout,
  id: number,
) {
  const z = layer.z ?? SERIES_Z;
  const { rect } = pane;
  const { xScale, xOffset, yLog, yScaleLin, yOffsetLin } = paneLinearTransform(pane);
  const upBatch = batch.bandBatch(z, id, layer.up);
  const downBatch = batch.bandBatch(z, id, layer.down);
  const bars = layer.bars;
  for (let i = 0; i < bars.length; i += 1) {
    const bar = bars[i] as MarketCandle;
    const x = bar.availableTime * xScale + xOffset;
    const dx = Math.abs(bar.duration * xScale);
    const target = bar.close >= bar.open ? upBatch : downBatch;
    const width = Math.max(1, Math.min(CANDLE_MAX_WIDTH, dx * 0.75));
    const bodyHi = bar.open > bar.close ? bar.open : bar.close;
    const bodyLo = bar.open < bar.close ? bar.open : bar.close;
    const yHigh = yLog ? pane.yAt(bar.high) : bar.high * yScaleLin + yOffsetLin;
    const yLow = yLog ? pane.yAt(bar.low) : bar.low * yScaleLin + yOffsetLin;
    const top = yLog ? pane.yAt(bodyHi) : bodyHi * yScaleLin + yOffsetLin;
    const bottom = yLog ? pane.yAt(bodyLo) : bodyLo * yScaleLin + yOffsetLin;
    batch.rectTo(target, x - 0.5, yHigh, x + 0.5, yLow, rect);
    // A filled body stroked 1px in its own colour: half a pixel wider on every side.
    const halfW = width * 0.5 + 0.5;
    batch.rectTo(
      target,
      x - halfW,
      top - 0.5,
      x + halfW,
      top + Math.max(1, bottom - top) + 0.5,
      rect,
    );
  }
}

function paintColumns(
  batch: GpuSceneBatch,
  layer: SceneColumnLayer,
  pane: ScenePaneLayout,
  id: number,
) {
  const { rect } = pane;
  const { xScale, xOffset, yLog, yScaleLin, yOffsetLin } = paneLinearTransform(pane);
  const target = batch.bandBatch(layer.z ?? SERIES_Z, id, layer.color);
  const base = pane.yAt(0);
  const bars = layer.bars;
  for (let i = 0; i < bars.length; i += 1) {
    const bar = bars[i] as (typeof bars)[number];
    const x = bar.time * xScale + xOffset;
    const halfW = Math.max(1, Math.abs(bar.duration * xScale) * 0.8) * 0.5;
    const y = yLog ? pane.yAt(bar.value) : bar.value * yScaleLin + yOffsetLin;
    batch.rectTo(target, x - halfW, y, x + halfW, base, rect);
  }
}

/** ECharts' bar width on a time axis: 80% of the smallest gap between bars, capped. */
function barWidth(layer: SceneBarLayer, pane: ScenePaneLayout): number {
  const points = layer.points;
  const len = points.length;
  let sorted = true;
  let prev = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < len; i += 1) {
    const t = (points[i] as readonly [number, number | null])[0];
    if (t < prev) {
      sorted = false;
      break;
    }
    prev = t;
  }
  let gap = Number.POSITIVE_INFINITY;
  if (sorted) {
    for (let i = 1; i < len; i += 1) {
      const step =
        (points[i] as readonly [number, number | null])[0] -
        (points[i - 1] as readonly [number, number | null])[0];
      if (step > 0 && step < gap) gap = step;
    }
  } else {
    const times = new Float64Array(len);
    for (let i = 0; i < len; i += 1) times[i] = (points[i] as readonly [number, number | null])[0];
    times.sort();
    for (let i = 1; i < len; i += 1) {
      const step = (times[i] as number) - (times[i - 1] as number);
      if (step > 0 && step < gap) gap = step;
    }
  }
  const span = pane.pane.x.max - pane.pane.x.min;
  const band = Number.isFinite(gap) && span > 0 ? (gap / span) * pane.rect.width : pane.rect.width;
  return Math.min(layer.maxWidth, band * 0.8);
}

function paintBars(batch: GpuSceneBatch, layer: SceneBarLayer, pane: ScenePaneLayout, id: number) {
  const z = layer.z ?? SERIES_Z;
  const halfW = barWidth(layer, pane) * 0.5;
  const base = pane.yAt(0);
  const { rect } = pane;
  const { xScale, xOffset, yLog, yScaleLin, yOffsetLin } = paneLinearTransform(pane);
  const upBatch = batch.bandBatch(z, id, layer.up);
  const downBatch = batch.bandBatch(z, id, layer.down);
  const points = layer.points;
  for (let i = 0; i < points.length; i += 1) {
    const pt = points[i] as readonly [number, number | null];
    const value = pt[1];
    if (value == null || !Number.isFinite(value)) continue;
    const x = pt[0] * xScale + xOffset;
    const y = yLog ? pane.yAt(value) : value * yScaleLin + yOffsetLin;
    batch.rectTo(value >= 0 ? upBatch : downBatch, x - halfW, y, x + halfW, base, rect);
  }
}

function paintProfile(
  batch: GpuSceneBatch,
  layer: SceneProfileLayer,
  pane: ScenePaneLayout,
  id: number,
) {
  const z = layer.z ?? SERIES_Z;
  const { rect } = pane;
  const { xScale, xOffset, yLog, yScaleLin, yOffsetLin } = paneLinearTransform(pane);
  const start = pane.xAt(0);
  const halfRow = layer.rowSize * 0.5;
  const fillBatch = batch.bandBatch(z, id, layer.fill);
  const bandBatch = layer.outline ? fillBatch : batch.bandBatch(z, id, layer.bandFill);
  const outlineBatch = layer.outline ? batch.bandBatch(z, id + 0.5, layer.outline) : null;
  const bandLow = layer.band ? layer.band[0] : Number.POSITIVE_INFINITY;
  const bandHigh = layer.band ? layer.band[1] : Number.NEGATIVE_INFINITY;
  const rows = layer.rows;
  for (let i = 0; i < rows.length; i += 1) {
    const row = rows[i] as readonly [number, number];
    const price = row[0];
    const mass = row[1];
    const top = yLog ? pane.yAt(price + halfRow) : (price + halfRow) * yScaleLin + yOffsetLin;
    const bottom = yLog ? pane.yAt(price - halfRow) : (price - halfRow) * yScaleLin + yOffsetLin;
    const x0 = start;
    const width = Math.max(1, mass * xScale + xOffset - start);
    const y0 = top < bottom ? top : bottom;
    const height = Math.max(1, Math.abs(bottom - top));
    const inBand = price >= bandLow && price <= bandHigh;
    batch.rectTo(inBand ? bandBatch : fillBatch, x0, y0, x0 + width, y0 + height, rect);
    if (!outlineBatch) continue;
    // A 1px stroke centred on the row's edges.
    batch.rectTo(outlineBatch, x0 - 0.5, y0 - 0.5, x0 + width + 0.5, y0 + 0.5, rect);
    batch.rectTo(
      outlineBatch,
      x0 - 0.5,
      y0 + height - 0.5,
      x0 + width + 0.5,
      y0 + height + 0.5,
      rect,
    );
    batch.rectTo(outlineBatch, x0 - 0.5, y0 + 0.5, x0 + 0.5, y0 + height - 0.5, rect);
    batch.rectTo(
      outlineBatch,
      x0 + width - 0.5,
      y0 + 0.5,
      x0 + width + 0.5,
      y0 + height - 0.5,
      rect,
    );
  }
}

function paintLiquidity(
  batch: GpuSceneBatch,
  layer: SceneLiquidityLayer,
  pane: ScenePaneLayout,
  id: number,
) {
  const z = layer.z ?? SERIES_Z;
  const { rect } = pane;
  const { xScale, xOffset, yLog, yScaleLin, yOffsetLin } = paneLinearTransform(pane);
  const invMax = 1 / layer.maximum;
  const halfStep = layer.priceStep * 0.5;
  const durPx = layer.duration * xScale;
  // Lazily resolve each of the 64 alpha-step batches once across all cells.
  const stepBatches = new Array<Batch | undefined>(LIQUIDITY_ALPHA_STEPS + 1);
  const cells = layer.cells;
  for (let i = 0; i < cells.length; i += 1) {
    const cell = cells[i] as readonly [number, number, number];
    const size = cell[2];
    if (!(size > 0)) continue;
    const step = Math.round((size * invMax) ** 1.8 * LIQUIDITY_ALPHA_STEPS);
    if (step <= 0) continue;
    const clampedStep = step <= LIQUIDITY_ALPHA_STEPS ? step : LIQUIDITY_ALPHA_STEPS;
    let target = stepBatches[clampedStep];
    if (!target) {
      target = batch.bandBatch(z, id, layer.color, (clampedStep / LIQUIDITY_ALPHA_STEPS) * 0.75);
      stepBatches[clampedStep] = target;
    }
    const price = cell[1];
    const lowerY = yLog ? pane.yAt(price - halfStep) : (price - halfStep) * yScaleLin + yOffsetLin;
    const upperY = yLog ? pane.yAt(price + halfStep) : (price + halfStep) * yScaleLin + yOffsetLin;
    const diff = lowerY - upperY;
    const halfH = (diff > 3 ? 3 : diff < 1 ? 1 : diff) * 0.5;
    const middle = (lowerY + upperY) * 0.5;
    const x0 = cell[0] * xScale + xOffset;
    batch.rectTo(target, x0, middle - halfH, x0 + durPx, middle + halfH, rect);
  }
}

function paintSegment(
  batch: GpuSceneBatch,
  layer: SceneSegmentLayer,
  pane: ScenePaneLayout,
  id: number,
) {
  const z = layer.z ?? SERIES_Z;
  const y = pane.yAt(layer.value);
  const x0 = pane.xAt(layer.from);
  const x1 = pane.xAt(layer.to);
  if (layer.width > 1) {
    const dashed = dashPolyline(Float32Array.from([x0, y, x1, y]), 1, 1, layer.dash);
    batch.line(z, id, layer.color, layer.width, clipPolyline(dashed, pane.rect, CLIP_BLEED));
    return;
  }
  // A 1px rule on the row ECharts' subpixel snapping puts it on, cut into its dashes.
  const row = crispPixel(y);
  const [on, off] = layer.dash;
  for (let start = x0; start < x1; start += on + off)
    batch.rect(z, id, layer.color, start, row, Math.min(x1, start + on), row + 1, pane.rect);
}

function paintLayer(
  batch: GpuSceneBatch,
  layer: SceneLayer,
  pane: ScenePaneLayout,
  id: number,
): void {
  switch (layer.kind) {
    case 'line':
      paintLine(batch, layer, pane, id);
      return;
    case 'crosses':
      paintCrosses(batch, layer, pane, id);
      return;
    case 'candles':
      paintCandles(batch, layer, pane, id);
      return;
    case 'columns':
      paintColumns(batch, layer, pane, id);
      return;
    case 'bars':
      paintBars(batch, layer, pane, id);
      return;
    case 'profile':
      paintProfile(batch, layer, pane, id);
      return;
    case 'liquidity':
      paintLiquidity(batch, layer, pane, id);
      return;
    case 'xband':
      batch.rect(
        layer.z ?? SERIES_Z,
        id,
        layer.color,
        pane.xAt(layer.from),
        pane.rect.top,
        pane.xAt(layer.to),
        pane.rect.top + pane.rect.height,
        pane.rect,
      );
      return;
    case 'segment':
      paintSegment(batch, layer, pane, id);
      return;
    default:
      // Guides, markers and fills are DOM marks (marketSceneMarks.ts).
      return;
  }
}

// --------------------------------------------------------------------------- #
// Option
// --------------------------------------------------------------------------- #

/** Gridlines (z 0) and every pane's layers as one ChartGPU option in chart pixels. */
export function marketSceneGpuOption(
  theme: NumerengChartTheme,
  layout: MarketSceneLayout | null,
): ChartGPUOptions {
  if (!layout)
    return gpuPlotOption(theme, { grid: { left: 0, right: 0, top: 0, bottom: 0 }, series: [] });
  const batch = new GpuSceneBatch(layout.height);
  let id = 0;
  for (const pane of layout.panes) {
    const split = pane.pane.y.split;
    if (split) {
      const { rect } = pane;
      for (const row of pane.splitRows)
        batch.rect(
          0,
          -1,
          split.color,
          rect.left,
          row,
          rect.left + rect.width,
          row + 1,
          undefined,
          split.opacity,
        );
    }
  }
  for (const pane of layout.panes) {
    for (const layer of pane.pane.layers) {
      paintLayer(batch, layer, pane, id);
      id += 1;
    }
  }
  return gpuPlotOption(theme, {
    grid: { left: 0, right: 0, top: 0, bottom: 0 },
    xDomain: [0, Math.max(1, layout.width)],
    yDomain: [0, Math.max(1, layout.height)],
    series: batch.series(),
  });
}
