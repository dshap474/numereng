/**
 * Lightweight root entrypoint for common numereng-charts contracts and components.
 *
 * USAGE:
 *   import { LineChart, type NumerengSeries } from 'numereng-ui/charts';
 */

// --------------------------------------------------------------------------- #
// Exports
// --------------------------------------------------------------------------- #

export { displaySeries } from './charts/displaySeries';
export {
  LineChart,
  type LineChartProps,
  type NumerengLineMark,
  type NumerengLinePoint,
  type NumerengLineSeries,
  type NumerengXBand,
} from './charts/LineChart';
export {
  MultiSeriesTimeChart,
  type MultiSeriesTimeChartProps,
} from './charts/MultiSeriesTimeChart';
export {
  OrderbookDepthChart,
  type OrderbookDepthChartProps,
  type OrderbookHeatmapData,
  type OrderbookHistoricalScale,
  type OrderbookLevel,
  OrderbookLiquidityChart,
  type OrderbookLiquidityChartProps,
  type OrderbookScaleMode,
  type OrderbookSnapshot,
} from './charts/OrderbookChart';
export type {
  ChartTransformControls,
  ChartTransformState,
  ChartTransformWindow,
} from './charts/timeSeriesTransforms';
export { ChartFrame, type ChartFrameProps } from './components/ChartFrame';
export {
  ChartToggleGroup,
  type ChartToggleGroupProps,
  type ChartToggleOption,
  type ChartToolbarVariant,
} from './components/ChartToggleGroup';
export {
  ChartTransformGroupProvider,
  type ChartTransformGroupProviderProps,
  ChartTransformMasterToolbar,
  type ChartTransformMasterToolbarProps,
} from './components/ChartTransformGroup';
export {
  ChartTransformToolbar,
  type ChartTransformToolbarProps,
} from './components/ChartTransformToolbar';
export type {
  NumerengPadding,
  NumerengPoint,
  NumerengSeries,
  NumerengValueFormat,
} from './types/contracts';
