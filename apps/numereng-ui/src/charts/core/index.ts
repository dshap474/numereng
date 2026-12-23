/**
 * Public chart core exports: the ChartGPU (WebGPU) host and shared geometry.
 *
 * USAGE:
 *   import { NumerengGpuChart } from 'numereng-ui/charts/core';
 */

// --------------------------------------------------------------------------- #
// Exports
// --------------------------------------------------------------------------- #

export {
  type NumerengLifecycleEvent,
  type NumerengLifecycleRecorder,
  recordLifecycle,
  setLifecycleRecorder,
} from './diagnostics/lifecycle';
export {
  type MultiPaneSize,
  multiPaneAspectRatio,
  NUMERENG_CHART_ASPECT_RATIO,
  NUMERENG_CHART_INSET,
  NUMERENG_CHART_LABEL_GAP,
  NUMERENG_CHART_TIME_AXIS_HEIGHT,
  NUMERENG_PANE_HEIGHT,
  valueGutterWidth,
} from './geometry';
export {
  acquireNumerengGpuContext,
  hasWebGpuApi,
  type NumerengGpuContext,
  releaseNumerengGpuContext,
  warmNumerengGpu,
} from './gpu';
export {
  NUMERENG_GPU_UNAVAILABLE_MESSAGE,
  NumerengGpuChart,
  type NumerengGpuChartOption,
  type NumerengGpuChartProps,
  type NumerengGpuChartStatus,
  useNumerengFontGeneration,
} from './NumerengGpuChart';
