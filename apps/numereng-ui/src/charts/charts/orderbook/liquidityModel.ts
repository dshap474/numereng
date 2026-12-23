/**
 * Order-book liquidity model for the WebGPU heatmap: sparse cells to a dense uniform grid,
 * the colour stops that reproduce the ECharts visualMap, hit lookup, and tooltip text
 * identical to the ECharts renderer's formatter.
 *
 * X is milliseconds since `origin`, a UTC midnight before the window. Epoch milliseconds
 * (~1.7e12) lose minutes of precision in the f32 GPU path; offsets of at most a few days
 * stay below 20 ms, and a day-aligned origin keeps the time axis on whole-clock ticks.
 *
 * USAGE:
 *   const grid = buildLiquidityGrid(data, candles);
 *   const z = liquidityColorValues(grid, 'historical', scale);
 *   const stops = liquidityColorStops(theme, 'relative');
 *   const html = cellTooltipHtml(grid, data, hit, { scaleMode, sizeLabel });
 */

// --------------------------------------------------------------------------- #
// Imports and types
// --------------------------------------------------------------------------- #

import { parseCssRgba } from '../../core/gpuOption';
import type { NumerengChartTheme } from '../../hooks/useChartTheme';
import { resolveCssColor } from '../../theme/tokens';
import { escapeHtml } from '../../utils/escapeHtml';
import type {
  OrderbookCandle,
  OrderbookHeatmapData,
  OrderbookHistoricalScale,
  OrderbookScaleMode,
} from './orderbookTypes';

export type LiquidityAxisMode = 'time' | 'candles';

/** One filled 1-second candle slot, as the ECharts renderer derives it. */
export interface LiquidityCandle {
  /** Column (second) index. */
  index: number;
  open: number;
  close: number;
  low: number;
  high: number;
  volume: number;
  observed: boolean;
}

export interface LiquidityGrid {
  mode: LiquidityAxisMode;
  /** UTC midnight (epoch ms) every x value is measured from. */
  origin: number;
  columns: number;
  rows: number;
  /** Left edge of column 0, ms since origin. */
  xStart: number;
  /** Column width in ms: the median snapshot gap, or one second with candles. */
  xStep: number;
  yStart: number;
  yStep: number;
  /** Visible x domain, ms since origin. */
  xMin: number;
  xMax: number;
  /** Row-major `[row * columns + column]` sizes; NaN where no cell exists. */
  size: Float32Array;
  /** Row-major index into `data.cells`; -1 where no cell exists. */
  cellIndex: Int32Array;
  /** Snapshot index drawn in each column; -1 for feed gaps. */
  columnSnapshot: Int32Array;
  /** Largest cell size, or 1 for an empty window (the reference's relative maximum). */
  maximum: number;
  /** Median snapshot gap in ms. */
  interval: number;
  /** Candle windows under two minutes label seconds. */
  shortWindow: boolean;
  /** First candle second (epoch seconds); 0 in time mode. */
  firstSecond: number;
  /** Midpoint polyline, ms since origin; null breaks the line at a feed gap. */
  midpoint: readonly ([number, number] | null)[];
  /** Filled candles, one per second from the first observed close. */
  candles: readonly LiquidityCandle[];
}

export interface LiquidityHit {
  column: number;
  row: number;
  /** Index into `data.snapshots`. */
  snapshot: number;
}

/** WebGPU's default maxTextureDimension2D; a larger grid cannot upload. */
export const LIQUIDITY_MAX_GRID_SIDE = 8192;

const DAY_MS = 86_400_000;

// --------------------------------------------------------------------------- #
// Formatting (identical to the ECharts renderer)
// --------------------------------------------------------------------------- #

const PRICE_FMT = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const EXACT_SIZE_FMT = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 15 });
const VOLUME_FMT = new Intl.NumberFormat(undefined, { maximumFractionDigits: 8 });
const cellsHasSplitCache = new WeakMap<OrderbookHeatmapData['cells'], boolean>();

function hasBidAskSplit(cells: OrderbookHeatmapData['cells']): boolean {
  const cached = cellsHasSplitCache.get(cells);
  if (cached !== undefined) return cached;
  let found = false;
  for (let i = 0; i < cells.length; i += 1) {
    const entry = cells[i] as (typeof cells)[number];
    if (entry[3] !== undefined && entry[4] !== undefined) {
      found = true;
      break;
    }
  }
  cellsHasSplitCache.set(cells, found);
  return found;
}

export function formatPrice(value: number): string {
  return PRICE_FMT.format(value);
}

export function formatTime(timestamp: number, seconds = false): string {
  return new Date(timestamp * 1000).toISOString().slice(11, seconds ? 19 : 16);
}

function exactSize(amount: number): string {
  return EXACT_SIZE_FMT.format(amount);
}

// --------------------------------------------------------------------------- #
// Grid construction
// --------------------------------------------------------------------------- #

function medianGapSeconds(data: OrderbookHeatmapData): number | undefined {
  const snapshots = data.snapshots;
  const count = snapshots.length;
  if (count < 2) return undefined;
  const buf = new Float64Array(count - 1);
  let found = 0;
  for (let i = 1; i < count; i += 1) {
    const gap =
      (snapshots[i] as (typeof snapshots)[number]).timestamp -
      (snapshots[i - 1] as (typeof snapshots)[number]).timestamp;
    if (gap > 0) buf[found++] = gap;
  }
  if (found === 0) return undefined;
  const gaps = buf.subarray(0, found);
  gaps.sort();
  return gaps[found >>> 1];
}

function buildCandles(
  candles: readonly OrderbookCandle[],
  firstSecond: number,
  columns: number,
): LiquidityCandle[] {
  const observed = new Map(candles.map((candle) => [Math.floor(candle.timestamp / 1000), candle]));
  const out: LiquidityCandle[] = [];
  let previousClose: number | undefined;
  for (let index = 0; index < columns; index += 1) {
    const candle = observed.get(firstSecond + index);
    if (candle) previousClose = candle.close;
    if (previousClose === undefined) continue;
    out.push({
      index,
      open: candle?.open ?? previousClose,
      close: candle?.close ?? previousClose,
      low: candle?.low ?? previousClose,
      high: candle?.high ?? previousClose,
      volume: candle?.volume ?? 0,
      observed: Boolean(candle),
    });
  }
  return out;
}

export function buildLiquidityGrid(
  data: OrderbookHeatmapData,
  candles?: readonly OrderbookCandle[],
): LiquidityGrid {
  const snapshots = data.snapshots;
  const firstTs = snapshots[0]?.timestamp ?? 0;
  const lastTs = snapshots.at(-1)?.timestamp ?? 0;
  const interval = (medianGapSeconds(data) ?? (candles ? 1 : 60)) * 1000;
  const shortWindow = Boolean(candles) && lastTs - firstTs < 120;
  const rows = Math.max(1, data.price_bins);

  let columns: number;
  let firstSecond = 0;
  let xStartEpoch: number;
  let xStep: number;
  let xMaxEpoch: number;
  const columnOf = new Int32Array(snapshots.length);
  if (candles) {
    firstSecond = Math.floor(
      Math.min(
        snapshots[0]?.timestamp ?? Number.POSITIVE_INFINITY,
        (candles[0]?.timestamp ?? Number.POSITIVE_INFINITY) / 1000,
      ),
    );
    const lastSecond = Math.floor(Math.max(lastTs, (candles.at(-1)?.timestamp ?? 0) / 1000));
    columns = Math.max(1, lastSecond - firstSecond + 1);
    snapshots.forEach((book, index) => {
      columnOf[index] = Math.floor(book.timestamp) - firstSecond;
    });
    xStep = 1000;
    xStartEpoch = firstSecond * 1000 - 500;
    xMaxEpoch = xStartEpoch + columns * 1000;
  } else {
    // One slot per median gap; a snapshot lands in the slot nearest its timestamp.
    snapshots.forEach((book, index) => {
      columnOf[index] = Math.round(((book.timestamp - firstTs) * 1000) / interval);
    });
    columns = Math.max(1, (columnOf[snapshots.length - 1] ?? 0) + 1);
    xStep = interval;
    xStartEpoch = firstTs * 1000 - interval / 2;
    xMaxEpoch = lastTs * 1000 + interval / 2;
  }
  const origin = Math.floor(xStartEpoch / DAY_MS) * DAY_MS;

  const columnSnapshot = new Int32Array(columns).fill(-1);
  snapshots.forEach((_, index) => {
    const column = columnOf[index] ?? -1;
    if (column >= 0 && column < columns) columnSnapshot[column] = index;
  });

  // A grid too large for one texture is reported by the chart, not uploaded.
  const fits = columns <= LIQUIDITY_MAX_GRID_SIDE && rows <= LIQUIDITY_MAX_GRID_SIDE;
  const cellCount = fits ? columns * rows : 0;
  const size = new Float32Array(cellCount).fill(Number.NaN);
  const cellIndex = new Int32Array(cellCount).fill(-1);
  let maximum = 0;
  let split = false;
  const cells = data.cells;
  const cellsLen = cells.length;
  for (let index = 0; index < cellsLen; index += 1) {
    const cell = cells[index] as (typeof cells)[number];
    const amount = cell[2];
    if (amount > maximum) maximum = amount;
    if (!split && cell[3] !== undefined && cell[4] !== undefined) split = true;
    if (!fits) continue;
    const column = columnOf[cell[0]];
    const bin = cell[1];
    if (column === undefined || column < 0 || column >= columns || bin < 0 || bin >= rows) continue;
    // Same-slot books overwrite in order, as later rectangles paint over earlier ones.
    const slot = bin * columns + column;
    size[slot] = amount;
    cellIndex[slot] = index;
  }
  cellsHasSplitCache.set(cells, split);

  const midpoint: ([number, number] | null)[] = [];
  if (!candles) {
    snapshots.forEach((book, index) => {
      const previous = snapshots[index - 1];
      if (previous && (book.timestamp - previous.timestamp) * 1000 > interval * 1.5)
        midpoint.push(null);
      midpoint.push([book.timestamp * 1000 - origin, book.midprice]);
    });
  }

  return {
    mode: candles ? 'candles' : 'time',
    origin,
    columns,
    rows,
    xStart: xStartEpoch - origin,
    xStep,
    yStart: data.price_min,
    yStep: data.price_step,
    xMin: xStartEpoch - origin,
    xMax: xMaxEpoch - origin,
    size,
    cellIndex,
    columnSnapshot,
    maximum: maximum || 1,
    interval,
    shortWindow,
    firstSecond,
    midpoint,
    candles: candles ? buildCandles(candles, firstSecond, columns) : [],
  };
}

export function liquidityGridFits(grid: LiquidityGrid): boolean {
  return grid.size.length === grid.columns * grid.rows && grid.size.length > 0;
}

// --------------------------------------------------------------------------- #
// Colour scale
// --------------------------------------------------------------------------- #

const HISTORICAL_LABELS = ['≤ P50', 'P50–90', 'P90–95', 'P95–99', '> P99'] as const;

/** Historical band index, 0 (≤ P50) to 4 (> P99), on the reference's open-closed bounds. */
export function historicalBandIndex(size: number, scale: OrderbookHistoricalScale): number {
  if (size > scale.p99) return 4;
  if (size > scale.p95) return 3;
  if (size > scale.p90) return 2;
  if (size > scale.p50) return 1;
  return 0;
}

export function historicalBandLabel(size: number, scale: OrderbookHistoricalScale): string {
  return HISTORICAL_LABELS[historicalBandIndex(size, scale)] ?? '≤ P50';
}

/** Reference piecewise colours, lowest band first. */
export function historicalBandColors(theme: NumerengChartTheme): readonly string[] {
  const mix = (percent: number) =>
    resolveCssColor(`color-mix(in srgb, ${theme.palette[2]} ${percent}%, ${theme.background})`);
  return [
    mix(5),
    mix(15),
    mix(40),
    resolveCssColor(theme.palette[2] ?? theme.axis),
    resolveCssColor(theme.palette[0] ?? theme.axis),
  ];
}

export interface LiquidityLegendBand {
  label: string;
  color: string;
}

/** Legend entries, highest band first, as the ECharts piecewise legend lists them. */
export function historicalLegendBands(theme: NumerengChartTheme): readonly LiquidityLegendBand[] {
  const colors = historicalBandColors(theme);
  return HISTORICAL_LABELS.map((label, index) => ({ label, color: colors[index] ?? theme.axis }))
    .slice()
    .reverse();
}

/** The continuous ramp, low to high: surface, 15% tint, palette 3, palette 1. */
export function relativeRampColors(theme: NumerengChartTheme): readonly string[] {
  return [
    resolveCssColor(theme.background),
    resolveCssColor(`color-mix(in srgb, ${theme.palette[2]} 15%, ${theme.background})`),
    resolveCssColor(theme.palette[2] ?? theme.axis),
    resolveCssColor(theme.palette[0] ?? theme.axis),
  ];
}

/**
 * Colormap for the heatmap series as exactly 256 stops, so ChartGPU's 256-entry LUT copies
 * them one to one. Entry 0 is transparent and marks empty cells: WebGPU shader compilers
 * may fold away the NaN self-comparison ChartGPU's `nullHandling` relies on, so empty
 * cells carry an in-range value instead. Relative spreads the ramp over entries 1..255;
 * historical gives each band 51 flat entries.
 */
export function liquidityColorStops(theme: NumerengChartTheme, mode: OrderbookScaleMode): string[] {
  const stops = ['rgba(0, 0, 0, 0)'];
  if (mode === 'historical') {
    for (const color of historicalBandColors(theme)) {
      for (let entry = 0; entry < HISTORICAL_LUT_SPAN; entry += 1) stops.push(color);
    }
    return stops;
  }
  const ramp = relativeRampColors(theme).map(parseCssRgba);
  const segments = ramp.length - 1;
  const invSpan = segments / (LUT_SIZE - 2);
  for (let entry = 1; entry < LUT_SIZE; entry += 1) {
    const position = (entry - 1) * invSpan;
    const segment = Math.min(segments - 1, Math.floor(position));
    const from = ramp[segment] ?? [0, 0, 0, 1];
    const to = ramp[segment + 1] ?? from;
    const local = position - segment;
    const r = Math.round(from[0] + (to[0] - from[0]) * local);
    const g = Math.round(from[1] + (to[1] - from[1]) * local);
    const b = Math.round(from[2] + (to[2] - from[2]) * local);
    const a = from[3] + (to[3] - from[3]) * local;
    stops.push(`rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`);
  }
  return stops;
}

export interface LiquidityColorField {
  z: Float32Array;
  zMin: number;
  zMax: number;
}

/**
 * LUT positions the colormap reads, over 0..1: 0 (transparent) for empty cells, the
 * relative size over entries 1..255, or the centre of the cell's historical band.
 */
export function liquidityColorField(
  grid: LiquidityGrid,
  mode: OrderbookScaleMode,
  scale: OrderbookHistoricalScale | undefined,
): LiquidityColorField {
  const sizes = grid.size;
  const len = sizes.length;
  const z = new Float32Array(len);
  const last = LUT_SIZE - 1;
  const invLast = 1 / last;
  if (mode === 'historical' && scale) {
    const { p50, p90, p95, p99 } = scale;
    const b0 = (1 + (HISTORICAL_LUT_SPAN >> 1)) * invLast;
    const b1 = (1 + HISTORICAL_LUT_SPAN + (HISTORICAL_LUT_SPAN >> 1)) * invLast;
    const b2 = (1 + 2 * HISTORICAL_LUT_SPAN + (HISTORICAL_LUT_SPAN >> 1)) * invLast;
    const b3 = (1 + 3 * HISTORICAL_LUT_SPAN + (HISTORICAL_LUT_SPAN >> 1)) * invLast;
    const b4 = (1 + 4 * HISTORICAL_LUT_SPAN + (HISTORICAL_LUT_SPAN >> 1)) * invLast;
    for (let index = 0; index < len; index += 1) {
      const value = sizes[index] as number;
      if (Number.isNaN(value)) continue;
      z[index] = value > p99 ? b4 : value > p95 ? b3 : value > p90 ? b2 : value > p50 ? b1 : b0;
    }
    return { z, zMin: 0, zMax: 1 };
  }
  const invMax = grid.maximum > 0 ? 1 / grid.maximum : 1;
  const span = last - 1;
  for (let index = 0; index < len; index += 1) {
    const value = sizes[index] as number;
    if (Number.isNaN(value)) continue;
    const clamped = value <= 0 ? 0 : value * invMax >= 1 ? 1 : value * invMax;
    z[index] = (1 + Math.round(clamped * span)) * invLast;
  }
  return { z, zMin: 0, zMax: 1 };
}

const LUT_SIZE = 256;
/** LUT entries per historical band: 5 x 51 fills entries 1..255. */
const HISTORICAL_LUT_SPAN = 51;

// --------------------------------------------------------------------------- #
// Hit lookup
// --------------------------------------------------------------------------- #

/** The grid cell under a data-space point, or null outside the grid or in a feed gap. */
export function liquidityHitAt(grid: LiquidityGrid, x: number, y: number): LiquidityHit | null {
  const column = Math.floor((x - grid.xStart) / grid.xStep);
  const row = Math.floor((y - grid.yStart) / grid.yStep);
  if (column < 0 || column >= grid.columns || row < 0 || row >= grid.rows) return null;
  const snapshot = grid.columnSnapshot[column] ?? -1;
  if (snapshot < 0) return null;
  return { column, row, snapshot };
}

/** The column nearest a data-space x, clamped to the grid. */
export function liquidityColumnAt(grid: LiquidityGrid, x: number): number {
  return Math.max(0, Math.min(grid.columns - 1, Math.floor((x - grid.xStart) / grid.xStep)));
}

// --------------------------------------------------------------------------- #
// Time axis ticks (ECharts' time-scale intervals)
// --------------------------------------------------------------------------- #

export interface LiquidityAxisTick {
  /** Fraction of the plot width from its left edge. */
  at: number;
  label: string;
}

const MINUTE_MS = 60_000;
const HOUR_MS = 3_600_000;

function minuteOrSecondStep(units: number): number {
  if (units > 30) return 30;
  if (units > 20) return 20;
  if (units > 15) return 15;
  if (units > 10) return 10;
  if (units > 5) return 5;
  if (units > 2) return 2;
  return 1;
}

function hourStep(hours: number): number {
  if (hours > 12) return 12;
  if (hours > 6) return 6;
  if (hours > 3.5) return 4;
  if (hours > 2) return 2;
  return 1;
}

/** ECharts aims for five intervals and rounds down to its clock interval at that unit. */
function timeStepMs(span: number): number {
  const approx = span / 5;
  if (approx < MINUTE_MS) return minuteOrSecondStep(approx / 1000) * 1000;
  if (approx < HOUR_MS) return minuteOrSecondStep(approx / MINUTE_MS) * MINUTE_MS;
  if (approx < DAY_MS) return hourStep(approx / HOUR_MS) * HOUR_MS;
  return Math.max(1, Math.round(approx / DAY_MS)) * DAY_MS;
}

/**
 * X-axis labels as the ECharts renderer places them: clock-aligned time ticks, or every
 * ceil(n / 6)-th second slot on the candle category axis.
 */
export function liquidityAxisTicks(grid: LiquidityGrid): LiquidityAxisTick[] {
  const span = grid.xMax - grid.xMin;
  if (!(span > 0)) return [];
  if (grid.mode === 'candles') {
    const every = Math.max(1, Math.ceil(grid.columns / 6));
    const ticks: LiquidityAxisTick[] = [];
    for (let index = 0; index < grid.columns; index += every)
      ticks.push({
        at: (index + 0.5) / grid.columns,
        label: formatTime(grid.firstSecond + index, grid.shortWindow),
      });
    return ticks;
  }
  const step = timeStepMs(span);
  const ticks: LiquidityAxisTick[] = [];
  // x is measured from a UTC midnight, so multiples of a clock step are clock-aligned.
  for (let x = Math.ceil(grid.xMin / step) * step; x <= grid.xMax; x += step)
    ticks.push({ at: (x - grid.xMin) / span, label: formatTime((x + grid.origin) / 1000) });
  return ticks;
}

// --------------------------------------------------------------------------- #
// Price axis ticks (ECharts' value-axis intervals)
// --------------------------------------------------------------------------- #

export interface LiquidityPriceTicks {
  /** Labels; `at` is the fraction of the plot height from its bottom edge. */
  ticks: LiquidityAxisTick[];
  /** ChartGPU `tickCount` whose grid lines fall on the same prices. */
  tickCount: number;
}

/** ECharts' `nice(value, true)`: 1, 2, 3, 5 or 10 times a power of ten. */
function niceStep(value: number): number {
  const power = 10 ** Math.floor(Math.log10(value));
  const fraction = value / power;
  const nice = fraction < 1.5 ? 1 : fraction < 2.5 ? 2 : fraction < 4 ? 3 : fraction < 7 ? 5 : 10;
  return nice * power;
}

/** ChartGPU's `niceNum(value, true)`, which has no 3 step. */
function chartGpuNiceStep(value: number): number {
  const power = 10 ** Math.floor(Math.log10(value));
  const fraction = value / power;
  const nice = fraction < 1.5 ? 1 : fraction < 3 ? 2 : fraction < 7 ? 5 : 10;
  return nice * power;
}

/**
 * Price labels as the ECharts value axis places them: the bounds plus every multiple of
 * nice(span / 5). ChartGPU draws the grid lines under the heatmap, so the tick count is
 * the one whose step matches; when none does (a 3 step), both use ChartGPU's step.
 */
export function liquidityPriceTicks(min: number, max: number): LiquidityPriceTicks {
  const span = max - min;
  if (!(span > 0)) return { ticks: [], tickCount: 6 };
  const target = niceStep(span / 5);
  let tickCount = 6;
  let step = chartGpuNiceStep(span / 5);
  for (let count = 2; count <= 20; count += 1) {
    if (Math.abs(chartGpuNiceStep(span / (count - 1)) - target) <= target * 1e-9) {
      tickCount = count;
      step = target;
      break;
    }
  }
  const values = [min];
  for (let value = Math.ceil(min / step) * step; value < max; value += step)
    if (value > min) values.push(value);
  values.push(max);
  return {
    ticks: values.map((value) => ({ at: (value - min) / span, label: formatPrice(value) })),
    tickCount,
  };
}

// --------------------------------------------------------------------------- #
// Tooltip text (content and order match the ECharts formatter)
// --------------------------------------------------------------------------- #

function bookStamp(timestamp: number, shortWindow: boolean): string {
  return new Date(timestamp * 1000)
    .toISOString()
    .slice(0, shortWindow ? 19 : 16)
    .replace('T', ' ');
}

export interface CellTooltipOptions {
  scaleMode: OrderbookScaleMode;
  sizeLabel: string;
  historicalScale?: OrderbookHistoricalScale | undefined;
}

/** HTML for a liquidity cell; null when the slot under the pointer has no cell. */
export function cellTooltipHtml(
  grid: LiquidityGrid,
  data: OrderbookHeatmapData,
  hit: LiquidityHit,
  { scaleMode, sizeLabel, historicalScale }: CellTooltipOptions,
): string | null {
  const cell = data.cells[grid.cellIndex[hit.row * grid.columns + hit.column] ?? -1];
  const book = cell ? data.snapshots[cell[0]] : undefined;
  if (!cell || !book) return null;
  const level = data.price_min + cell[1] * data.price_step;
  const size = cell[2];
  const reference =
    scaleMode === 'historical' && historicalScale
      ? historicalBandLabel(size, historicalScale)
      : `${((100 * size) / grid.maximum).toFixed(1)}% of window maximum`;
  return [
    `<strong>${escapeHtml(bookStamp(book.timestamp, grid.shortWindow))} UTC</strong>`,
    `Price band: ${formatPrice(level)}–${formatPrice(level + data.price_step)}`,
    `${escapeHtml(sizeLabel)}: ${exactSize(size)}`,
    ...(cell[3] !== undefined && cell[4] !== undefined
      ? [`Bids: ${exactSize(cell[3])} · Asks: ${exactSize(cell[4])}`]
      : []),
    `${scaleMode === 'historical' ? 'Historical band' : 'Relative size'}: ${escapeHtml(reference)}`,
  ].join('<br/>');
}

/**
 * Time-mode readout with a fixed set of rows wherever the pointer is: the snapshot's time
 * and midpoint, then the price band under the pointer and its cell's size, bid/ask split
 * and scale reference ("—" for an empty band). The bid/ask row appears only when the data
 * carries the split, so its presence never depends on the pointer either.
 */
export function snapshotTooltipHtml(
  grid: LiquidityGrid,
  data: OrderbookHeatmapData,
  column: number,
  row: number,
  { scaleMode, sizeLabel, historicalScale }: CellTooltipOptions,
): string | null {
  const book = data.snapshots[grid.columnSnapshot[column] ?? -1];
  if (!book) return null;
  const clampedRow = Math.max(0, Math.min(grid.rows - 1, row));
  const cell = data.cells[grid.cellIndex[clampedRow * grid.columns + column] ?? -1];
  const level = data.price_min + clampedRow * data.price_step;
  const hasSplit = hasBidAskSplit(data.cells);
  const size = cell?.[2];
  const reference =
    size === undefined
      ? '—'
      : scaleMode === 'historical' && historicalScale
        ? historicalBandLabel(size, historicalScale)
        : `${((100 * size) / grid.maximum).toFixed(1)}% of window maximum`;
  return [
    `<strong>${escapeHtml(bookStamp(book.timestamp, grid.shortWindow))} UTC</strong>`,
    `Midpoint: ${formatPrice(book.midprice)}`,
    `Price band: ${formatPrice(level)}–${formatPrice(level + data.price_step)}`,
    `${escapeHtml(sizeLabel)}: ${size === undefined ? '—' : exactSize(size)}`,
    ...(hasSplit
      ? [
          cell?.[3] !== undefined && cell[4] !== undefined
            ? `Bids: ${exactSize(cell[3])} · Asks: ${exactSize(cell[4])}`
            : 'Bids: — · Asks: —',
        ]
      : []),
    `${scaleMode === 'historical' ? 'Historical band' : 'Relative size'}: ${escapeHtml(reference)}`,
  ].join('<br/>');
}

export function candleTooltipHtml(
  grid: LiquidityGrid,
  candle: LiquidityCandle,
  sizeLabel: string,
): string {
  return (
    `${escapeHtml(formatTime(grid.firstSecond + candle.index, true))} UTC<br/>` +
    `O ${formatPrice(candle.open)} · H ${formatPrice(candle.high)} · L ${formatPrice(candle.low)} · C ${formatPrice(candle.close)}<br/>` +
    `Volume ${VOLUME_FMT.format(candle.volume)} ${escapeHtml(sizeLabel)} · ${candle.observed ? 'provisional' : 'no observed trades; last close'}`
  );
}
