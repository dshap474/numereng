/**
 * Portable market observations and time-aligned OHLC / volume rendering layers.
 * USAGE: aggregateMarketBars(minuteBars, 60_000, 300_000); marketCandleLayer(bars).
 */
// --------------------------------------------------------------------------- #
// Imports and contracts
// --------------------------------------------------------------------------- #
import { resolveCssColor } from '../theme/tokens';
import type { SceneCandleLayer, SceneColumnLayer, SceneHoverSeries } from './marketScene';

/** Input bars are located at interval start; rendered observations at interval completion. */
export interface MarketBar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface MarketCandle extends MarketBar {
  /** Completion/availability time, never the opening time. */
  availableTime: number;
  duration: number;
}

export interface MarketVolume {
  label: string;
  bars: readonly MarketCandle[];
  color?: string;
}

export interface MarketPriceBand {
  lower: number | null;
  upper: number | null;
}

// --------------------------------------------------------------------------- #
// Complete interval aggregation
// --------------------------------------------------------------------------- #

/** Only contiguous, complete buckets survive; missing minutes never become fabricated candles. */
export function aggregateMarketBars(
  bars: readonly MarketBar[],
  sourceInterval: number,
  interval: number,
): MarketCandle[] {
  if (!(sourceInterval > 0) || interval < sourceInterval || interval % sourceInterval !== 0)
    return [];
  const buckets = new Map<number, MarketBar[]>();
  for (const bar of bars) {
    const start = Math.floor(bar.time / interval) * interval;
    const bucket = buckets.get(start) ?? [];
    bucket.push(bar);
    buckets.set(start, bucket);
  }
  const result: MarketCandle[] = [];
  for (const [time, bucket] of [...buckets].sort(([a], [b]) => a - b)) {
    bucket.sort((a, b) => a.time - b.time);
    if (
      bucket.length !== interval / sourceInterval ||
      bucket.some((bar, index) => bar.time !== time + index * sourceInterval)
    )
      continue;
    const first = bucket[0];
    const last = bucket.at(-1);
    if (!first || !last) continue;
    result.push({
      time,
      availableTime: time + interval,
      duration: interval,
      open: first.open,
      high: Math.max(...bucket.map((bar) => bar.high)),
      low: Math.min(...bucket.map((bar) => bar.low)),
      close: last.close,
      volume: bucket.reduce((sum, bar) => sum + bar.volume, 0),
    });
  }
  return result;
}

/** First completed candle reaching either boundary, including wicks and gaps beyond it.
 * This is a chart endpoint, not an execution price or an inferred order within the candle.
 */
export function firstMarketBandTouch(
  bars: readonly MarketCandle[],
  band: MarketPriceBand,
  window: readonly [number, number],
): number | null {
  let first: number | null = null;
  for (const bar of bars) {
    if (bar.time < window[0] || bar.availableTime > window[1]) continue;
    if (
      (band.lower != null && bar.low <= band.lower) ||
      (band.upper != null && bar.high >= band.upper)
    )
      first = Math.min(first ?? bar.availableTime, bar.availableTime);
  }
  return first;
}

// --------------------------------------------------------------------------- #
// Shared rendering layers
// --------------------------------------------------------------------------- #

/** Candles drawn at their completion time, plus the `price` series the tooltip reads. */
export function marketCandleLayer(bars: readonly MarketCandle[]): {
  layer: SceneCandleLayer;
  hover: SceneHoverSeries;
} {
  const up = resolveCssColor('var(--numereng-chart-candle-up)');
  const down = resolveCssColor('var(--numereng-chart-candle-down)');
  return {
    layer: { kind: 'candles', bars, up, down },
    hover: {
      id: 'price',
      name: 'OHLC',
      color: up,
      data: bars.map((bar) => [
        bar.availableTime,
        bar.close,
        bar.open,
        bar.high,
        bar.low,
        bar.duration,
      ]),
    },
  };
}

/** Volume columns from zero at each bar's completion time, plus the `volume` series. */
export function marketVolumeLayer(
  volume: MarketVolume,
  color: string,
): { layer: SceneColumnLayer; hover: SceneHoverSeries } {
  const fill = resolveCssColor(volume.color ?? color);
  return {
    layer: {
      kind: 'columns',
      color: fill,
      bars: volume.bars.map((bar) => ({
        time: bar.availableTime,
        value: bar.volume,
        duration: bar.duration,
      })),
    },
    hover: {
      id: 'volume',
      name: volume.label,
      color: fill,
      data: volume.bars.map((bar) => [bar.availableTime, bar.volume, bar.duration]),
    },
  };
}

/** Close observations occur when each supplied bar is complete. */
export function marketClosePoints(
  bars: readonly MarketBar[],
  sourceInterval: number,
): Array<readonly [number, number]> {
  return bars.map((bar) => [bar.time + sourceInterval, bar.close] as const);
}
