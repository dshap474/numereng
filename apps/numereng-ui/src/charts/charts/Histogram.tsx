/**
 * Caller-sized compact histogram, drawn with WebGPU (ChartGPU) and a DOM layer for the value
 * labels, hover highlight and tooltip.
 *
 * Axis-free by default so it can sit inline as a sparkline-sized glyph; pass
 * `axes` when the histogram is rendered large inside a framed chart and the
 * reader expects a real value scale.
 *
 * USAGE:
 *   <Histogram values={[2, 4]} labels={['A', 'B']} height={80} />
 *   <Histogram values={[2, 4]} labels={['A', 'B']} height={160} axes />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';
import { type PointerEvent, useMemo, useRef, useState } from 'react';

import { chartTooltipHtml } from '../components/ChartTooltip';
import { isNiceTick, type NiceValueScale, niceValueScale, valueUnit } from '../core/axisScale';
import { gpuPlotOption } from '../core/gpuOption';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart } from '../core/NumerengGpuChart';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { barColumns, horizontalRuleRect, liftColor, type PlotRect, rectBandSeries } from './barGpu';
import {
  ChartTicks,
  COMPACT_TOOLTIP_STYLE,
  defaultValueLabel,
  paintHighlights,
  valueAxisTicks,
} from './barOverlay';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface HistogramProps {
  values: readonly number[];
  labels: readonly string[];
  height: number | string;
  ariaLabel?: string;
  /** Show a gridlined y value scale. Off by default (compact glyph shape). */
  axes?: boolean;
}

interface HistogramPlot {
  left: number;
  top: number;
  width: number;
  height: number;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const AXES_GRID = { top: 8, right: 6, bottom: 6, left: 36 } as const;
const GLYPH_GRID = { top: 3, right: 2, bottom: 3, left: 2 } as const;
const BAR_CATEGORY_GAP = 0.08;
const BAR_RADIUS: readonly [number, number, number, number] = [2, 2, 0, 0];
const BAR_RADIUS_CSS = '2px 2px 0 0';
const SHADOW_OPACITY = 0.5;

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

/** ECharts' value axis with `scale: false`: the extent always includes zero. */
function histogramScale(values: readonly number[], axes: boolean): NiceValueScale {
  let low = 0;
  let high = 0;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  return niceValueScale({ extent: [low, high], splitNumber: axes ? 3 : undefined });
}

function plotRect(axes: boolean, size: readonly [number, number]): HistogramPlot {
  const grid = axes ? AXES_GRID : GLYPH_GRID;
  return {
    left: grid.left,
    top: grid.top,
    width: Math.max(0, size[0] - grid.left - grid.right),
    height: Math.max(0, size[1] - grid.top - grid.bottom),
  };
}

/** Each bin's bar in plot pixels; a non-finite count draws nothing. */
function histogramRects(
  values: readonly number[],
  scale: NiceValueScale,
  plot: HistogramPlot,
): (PlotRect | null)[] {
  const band = values.length > 0 ? plot.width / values.length : 0;
  const column = barColumns(band, [{ key: 'bins' }], { barCategoryGap: BAR_CATEGORY_GAP }).get(
    'bins',
  ) ?? { offset: 0, width: 0 };
  const zero = (1 - valueUnit(scale, 0)) * plot.height;
  return values.map((value, index) => {
    if (!Number.isFinite(value)) return null;
    const top = (1 - valueUnit(scale, value)) * plot.height;
    return {
      left: (index + 0.5) * band + column.offset,
      top: zero,
      width: column.width,
      height: top - zero,
      radius: BAR_RADIUS,
    };
  });
}

function histogramOption(
  theme: NumerengChartTheme,
  axes: boolean,
  scale: NiceValueScale,
  rects: readonly (PlotRect | null)[],
  plot: HistogramPlot,
): ChartGPUOptions {
  const grid = axes ? AXES_GRID : GLYPH_GRID;
  const series: SeriesConfig[] = [];
  if (plot.width > 0 && plot.height > 0) {
    if (axes) {
      // Band rectangles, not area rules: ChartGPU draws every band before any area series.
      const rules = scale.ticks
        .filter((tick) => isNiceTick(scale, tick))
        .map((tick) =>
          horizontalRuleRect(plot, plot.top + (1 - valueUnit(scale, tick)) * plot.height),
        );
      const grid = rectBandSeries(rules, theme.grid, plot.width, plot.height, theme.gridOpacity);
      if (grid) series.push(grid);
    }
    const bars = rectBandSeries(
      rects.filter((rect): rect is PlotRect => rect !== null),
      theme.palette[0] ?? theme.axis,
      plot.width,
      plot.height,
    );
    if (bars) series.push(bars);
  }
  return gpuPlotOption(theme, { grid: { ...grid }, series });
}

// --------------------------------------------------------------------------- #
// Tooltip
// --------------------------------------------------------------------------- #

/** The bin label heads the tooltip the way a date heads a time-series tooltip. */
function histogramTooltipHtml(label: string, value: number): string {
  if (!Number.isFinite(value)) return '';
  return chartTooltipHtml({
    date: label,
    items: [{ label: 'Count', value: value.toLocaleString() }],
  });
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function Histogram({
  values,
  labels,
  height,
  ariaLabel = 'Value histogram',
  axes = false,
}: HistogramProps) {
  const theme = useChartTheme();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const highlightRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const scale = useMemo(() => histogramScale(values, axes), [axes, values]);
  const plot = useMemo(() => plotRect(axes, size), [axes, size]);
  const rects = useMemo(() => histogramRects(values, scale, plot), [plot, scale, values]);
  const option = useMemo(
    () => histogramOption(theme, axes, scale, rects, plot),
    [axes, plot, rects, scale, theme],
  );
  const ticks = useMemo(
    () =>
      axes && plot.height > 0
        ? valueAxisTicks({
            scale,
            format: defaultValueLabel,
            at: (unit) => plot.top + (1 - unit) * plot.height,
            side: 'left',
            edge: plot.left,
            fontSize: theme.axisFontSize,
          })
        : [],
    [axes, plot, scale, theme.axisFontSize],
  );
  const state = useRef({ values, labels, rects, plot, theme });
  state.current = { values, labels, rects, plot, theme };

  const leave = () => {
    paintHighlights(highlightRef.current, []);
    hideGpuTooltip(tooltipRef.current);
  };
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const current = state.current;
    const { plot: rect } = current;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const count = current.values.length;
    // ECharts' axis trigger only fires inside the grid.
    if (
      count === 0 ||
      x < rect.left ||
      x > rect.left + rect.width ||
      y < rect.top ||
      y > rect.top + rect.height
    ) {
      leave();
      return;
    }
    const band = rect.width / count;
    const index = Math.min(count - 1, Math.floor((x - rect.left) / band));
    const bar = current.rects[index];
    const lifted = liftColor(current.theme.palette[0] ?? current.theme.axis);
    paintHighlights(highlightRef.current, [
      ...(bar
        ? [
            {
              left: rect.left + Math.min(bar.left, bar.left + bar.width),
              top: rect.top + Math.min(bar.top, bar.top + bar.height),
              width: Math.abs(bar.width),
              height: Math.abs(bar.height),
              color: lifted,
              radius: BAR_RADIUS_CSS,
            },
          ]
        : []),
      // The axis-pointer shadow sits over the bars, as ECharts layers it.
      {
        left: rect.left + index * band,
        top: rect.top,
        width: band,
        height: rect.height,
        color: current.theme.grid,
        opacity: SHADOW_OPACITY,
      },
    ]);
    showGpuTooltip(
      tooltipRef.current,
      histogramTooltipHtml(current.labels[index] ?? '', current.values[index] ?? Number.NaN),
      [x, y],
      [bounds.width, bounds.height],
    );
  };

  return (
    <NumerengGpuChart
      option={option}
      height={height}
      ariaLabel={ariaLabel}
      onPointerMove={move}
      onPointerLeave={leave}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      <div className="numereng-gpu-overlay" aria-hidden="true">
        <div ref={highlightRef} />
        <ChartTicks ticks={ticks} theme={theme} />
      </div>
      <div
        ref={tooltipRef}
        className="numereng-gpu-tooltip-box"
        role="tooltip"
        style={COMPACT_TOOLTIP_STYLE}
      />
    </NumerengGpuChart>
  );
}
