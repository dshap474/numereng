/**
 * Public data contracts of the order-book charts: the sampled liquidity heatmap, the
 * historical percentile scale, 1-second candles and one book's price levels. Timestamps on
 * snapshots are epoch seconds; candle timestamps are epoch milliseconds.
 *
 * USAGE:
 *   import type { OrderbookHeatmapData, OrderbookLevel } from './orderbookTypes';
 */

// --------------------------------------------------------------------------- #
// Heatmap
// --------------------------------------------------------------------------- #

export interface OrderbookSnapshot {
  timestamp: number;
  midprice: number;
}
export interface OrderbookHeatmapData {
  snapshots: readonly OrderbookSnapshot[];
  /** `[snapshot index, price bin, size, bid size?, ask size?]`. */
  cells: readonly (readonly [number, number, number, number?, number?])[];
  price_min: number;
  price_step: number;
  price_bins: number;
}
export type OrderbookScaleMode = 'relative' | 'historical';
export interface OrderbookHistoricalScale {
  p50: number;
  p90: number;
  p95: number;
  p99: number;
  priceStep: number;
}
export interface OrderbookCandle {
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}
export interface OrderbookLiquidityChartProps {
  data: OrderbookHeatmapData;
  selectedIndex: number;
  onSelect?: (index: number) => void;
  /** Optional trade-derived candles, with millisecond UTC bucket timestamps. */
  candles?: readonly OrderbookCandle[];
  /** Host-provided asset or instrument name for accessible descriptions. */
  ariaLabel?: string;
  /** Unit label shown in liquidity tooltips; the renderer never infers units. */
  sizeLabel?: string;
  scaleMode?: OrderbookScaleMode;
  historicalScale?: OrderbookHistoricalScale;
}

// --------------------------------------------------------------------------- #
// Depth
// --------------------------------------------------------------------------- #

export interface OrderbookLevel {
  price: number;
  size: number;
  side: 'bid' | 'ask';
}
export interface OrderbookDepthChartProps {
  levels: readonly OrderbookLevel[];
  midprice: number;
  cumulative: boolean;
}
