/**
 * Public numereng-charts theme exports.
 *
 * USAGE:
 *   import { chartColor, useChartTheme } from 'numereng-ui/charts/theme';
 */

// --------------------------------------------------------------------------- #
// Exports
// --------------------------------------------------------------------------- #

export { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
export {
  CHART_PALETTE_SIZE,
  chartColor,
  chartPaletteColor,
  chartStatusColor,
  // >>> private-only
  marketChartColor,
  // <<< private-only
  type NumerengChartColorName,
  type NumerengChartPaletteSlot,
  type NumerengChartTone,
  // >>> private-only
  type NumerengMarketChartRole,
  // <<< private-only
  withOpacity,
} from './chartColor';
export { NUMERENG_DARK_THEME, NUMERENG_LIGHT_THEME, type NumerengThemeDefaults } from './defaults';
export { readChartToken, resolveChartColor, resolveCssColor } from './tokens';
