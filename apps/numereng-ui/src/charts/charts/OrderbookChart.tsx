/**
 * Portable liquidity heatmap and selected-book depth renderers, both on WebGPU (ChartGPU).
 * The charts and their model live in `./orderbook`; this module keeps the public names.
 *
 * USAGE: <OrderbookLiquidityChart data={heatmap} selectedIndex={0} onSelect={select} />
 *        <OrderbookDepthChart levels={levels} midprice={midprice} cumulative />
 */

// --------------------------------------------------------------------------- #
// Public API
// --------------------------------------------------------------------------- #

export { OrderbookDepthChart } from './orderbook/OrderbookDepthChart';
export { OrderbookLiquidityChart } from './orderbook/OrderbookLiquidityChart';
export type {
  OrderbookCandle,
  OrderbookDepthChartProps,
  OrderbookHeatmapData,
  OrderbookHistoricalScale,
  OrderbookLevel,
  OrderbookLiquidityChartProps,
  OrderbookScaleMode,
  OrderbookSnapshot,
} from './orderbook/orderbookTypes';
