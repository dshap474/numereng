/**
 * DOM legend for the WebGPU liquidity heatmap, drawn in the plot's 110px right rail where
 * the ECharts renderer draws its visualMap: a vertical gradient bar for the relative
 * scale, five flat swatches for the historical bands.
 *
 * USAGE:
 *   <LiquidityLegend theme={theme} scaleMode="relative" maximum={grid.maximum} />
 */

// --------------------------------------------------------------------------- #
// Imports and types
// --------------------------------------------------------------------------- #

import type { Ref } from 'react';
import type { NumerengChartTheme } from '../../hooks/useChartTheme';
import { historicalLegendBands, relativeRampColors } from './liquidityModel';
import type { OrderbookScaleMode } from './orderbookTypes';

export interface LiquidityLegendProps {
  theme: NumerengChartTheme;
  scaleMode: OrderbookScaleMode;
  /** Top of the relative ramp. */
  maximum: number;
  /**
   * Hover marker on the relative ramp; the chart positions it (`top` as a percentage from
   * the top of the bar) and writes its value, as ECharts' visualMap hover link does.
   */
  indicatorRef?: Ref<HTMLSpanElement> | undefined;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function LiquidityLegend({ theme, scaleMode, maximum, indicatorRef }: LiquidityLegendProps) {
  const style = { color: theme.axis, fontFamily: theme.fontFamily, fontSize: theme.axisFontSize };
  if (scaleMode === 'historical') {
    return (
      <ul
        className="numereng-ob-legend numereng-ob-legend-bands"
        style={style}
        aria-label="Historical bands"
      >
        {historicalLegendBands(theme).map((band) => (
          <li key={band.label}>
            <span
              className="numereng-ob-legend-swatch"
              style={{ background: band.color }}
              aria-hidden="true"
            />
            {band.label}
          </li>
        ))}
      </ul>
    );
  }
  const ramp = relativeRampColors(theme);
  return (
    <div
      className="numereng-ob-legend numereng-ob-legend-ramp"
      style={style}
      role="img"
      aria-label={`Relative size, 0 to ${maximum.toLocaleString(undefined, { maximumFractionDigits: 2 })}`}
    >
      <span>High size</span>
      <span
        className="numereng-ob-legend-bar"
        style={{ background: `linear-gradient(to top, ${ramp.join(', ')})` }}
        aria-hidden="true"
      >
        <span ref={indicatorRef} className="numereng-ob-legend-indicator" />
      </span>
      <span>Low size</span>
    </div>
  );
}
