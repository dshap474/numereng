/**
 * Full-resolution resting liquidity as a MarketScene layer: every cell a thin mark at most
 * 3px tall, its alpha rising with size, painted on the GPU under the price (z -1).
 * USAGE: marketLiquidityLayer({ cells, duration, priceStep, maximum, color, domain, priceDomain }).
 */

// --------------------------------------------------------------------------- #
// Imports and contracts
// --------------------------------------------------------------------------- #

import type { SceneLiquidityLayer } from './marketScene';

export interface MarketLiquidityLayer {
  cells: readonly (readonly [number, number, number])[];
  duration: number;
  priceStep: number;
  maximum: number;
  color: string;
  domain: readonly [number, number];
  priceDomain: readonly [number, number];
}

// --------------------------------------------------------------------------- #
// Layer
// --------------------------------------------------------------------------- #

/** Liquidity paints under the gridlines, as the ECharts image layer did. */
const LIQUIDITY_Z = -1;

/** Retain every cell, its bounds and its size; cells outside the window are dropped. */
export function marketLiquidityLayer(layer: MarketLiquidityLayer): SceneLiquidityLayer {
  const [start, end] = layer.domain;
  const [low, high] = layer.priceDomain;
  return {
    kind: 'liquidity',
    cells: layer.cells.filter(
      ([time, level, size]) =>
        size > 0 && time < end && time + layer.duration > start && level >= low && level <= high,
    ),
    duration: layer.duration,
    priceStep: layer.priceStep,
    maximum: layer.maximum,
    color: layer.color,
    z: LIQUIDITY_Z,
  };
}
