/**
 * Caller-sized axis-free stacked columns: a sparkline for counts by category (runs per
 * day by outcome, say), drawn with WebGPU (ChartGPU). Hover shows each column's label and
 * values.
 *
 * USAGE:
 *   <MiniStackedBars
 *     ariaLabel="Runs per day, 14 days"
 *     labels={days}
 *     series={[
 *       { key: 'ok', label: 'Succeeded', values: ok },
 *       { key: 'bad', label: 'Failed', values: bad },
 *     ]}
 *     height={24}
 *     width={112}
 *   />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';
import { type PointerEvent, useMemo, useRef, useState } from 'react';

import { chartTooltipHtml } from '../components/ChartTooltip';
import { gpuPlotOption } from '../core/gpuOption';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart } from '../core/NumerengGpuChart';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import { barColumns, liftColor, type PlotRect, rectBandSeries } from './barGpu';
import { COMPACT_TOOLTIP_STYLE, paintHighlights } from './barOverlay';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface MiniStackedBarsSeries {
  key: string;
  label: string;
  /** CSS colour; defaults to the palette slot of the series' position. */
  color?: string | undefined;
  /** One value per label. */
  values: readonly number[];
}

export interface MiniStackedBarsProps {
  labels: readonly string[];
  series: readonly MiniStackedBarsSeries[];
  ariaLabel: string;
  height: number | string;
  /** Defaults to the container width. */
  width?: number | string | undefined;
  className?: string | undefined;
}

interface MiniPlot {
  width: number;
  height: number;
}

/** Each series' segment per column in plot pixels (null where it draws nothing). */
interface MiniColumns {
  colors: readonly string[];
  segments: readonly (readonly (PlotRect | null)[])[];
  /** The faint stub drawn under an empty column. */
  stubs: readonly PlotRect[];
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const GRID = { top: 1, right: 0, bottom: 1, left: 0 } as const;
const BAR_CATEGORY_GAP = 0.25;
/** A fixed floor keeps a one-run day from filling the whole height. */
const MIN_AXIS_MAX = 4;
/** An empty day still shows a faint stub this tall (in value units) so the strip reads as a timeline. */
const STUB_VALUE = 0.25;
const STUB_OPACITY = 0.6;

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

function seriesColors(
  series: readonly MiniStackedBarsSeries[],
  theme: NumerengChartTheme,
): string[] {
  return series.map((item, index) =>
    item.color
      ? resolveCssColor(item.color)
      : (theme.palette[index % theme.palette.length] ?? theme.axis),
  );
}

function miniColumns(
  labels: readonly string[],
  series: readonly MiniStackedBarsSeries[],
  colors: readonly string[],
  plot: MiniPlot,
): MiniColumns {
  const totals = labels.map((_, index) =>
    series.reduce((sum, item) => sum + (item.values[index] ?? 0), 0),
  );
  const max = Math.max(MIN_AXIS_MAX, ...totals);
  const band = labels.length > 0 ? plot.width / labels.length : 0;
  const column = barColumns(band, [{ key: 'all' }], { barCategoryGap: BAR_CATEGORY_GAP }).get(
    'all',
  ) ?? { offset: 0, width: 0 };
  const y = (value: number) => (1 - value / max) * plot.height;
  const rect = (index: number, from: number, to: number): PlotRect => ({
    left: (index + 0.5) * band + column.offset,
    top: y(from),
    width: column.width,
    height: y(to) - y(from),
  });
  const stubs: PlotRect[] = [];
  const base = labels.map((_, index) => {
    const stub: number = totals[index] === 0 ? STUB_VALUE : 0;
    if (stub > 0) stubs.push(rect(index, 0, stub));
    return stub;
  });
  // Every series stacks on the columns below it, the stub first.
  const running = base.slice();
  const segments = series.map((item) =>
    labels.map((_, index) => {
      const value = item.values[index] ?? 0;
      if (!Number.isFinite(value) || value === 0) return null;
      const from = running[index] ?? 0;
      running[index] = from + value;
      return rect(index, from, from + value);
    }),
  );
  return { colors, segments, stubs };
}

function miniOption(
  theme: NumerengChartTheme,
  columns: MiniColumns,
  plot: MiniPlot,
): ChartGPUOptions {
  const series: SeriesConfig[] = [];
  if (plot.width > 0 && plot.height > 0) {
    const stub = rectBandSeries(columns.stubs, theme.frame, plot.width, plot.height, STUB_OPACITY);
    if (stub) series.push(stub);
    columns.segments.forEach((rects, index) => {
      const made = rectBandSeries(
        rects.filter((rect): rect is PlotRect => rect !== null),
        columns.colors[index] ?? theme.axis,
        plot.width,
        plot.height,
      );
      if (made) series.push(made);
    });
  }
  return gpuPlotOption(theme, { grid: { ...GRID }, series });
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function MiniStackedBars({
  labels,
  series,
  ariaLabel,
  height,
  width,
  className,
}: MiniStackedBarsProps) {
  const theme = useChartTheme();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const highlightRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const plot = useMemo<MiniPlot>(
    () => ({
      width: Math.max(0, size[0] - GRID.left - GRID.right),
      height: Math.max(0, size[1] - GRID.top - GRID.bottom),
    }),
    [size],
  );
  const colors = useMemo(() => seriesColors(series, theme), [series, theme]);
  const columns = useMemo(
    () => miniColumns(labels, series, colors, plot),
    [colors, labels, plot, series],
  );
  const option = useMemo(() => miniOption(theme, columns, plot), [columns, plot, theme]);
  const state = useRef({ labels, series, columns, plot });
  state.current = { labels, series, columns, plot };

  const leave = () => {
    paintHighlights(highlightRef.current, []);
    hideGpuTooltip(tooltipRef.current);
  };
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const current = state.current;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const count = current.labels.length;
    const { plot: rect } = current;
    if (
      count === 0 ||
      x < GRID.left ||
      x > GRID.left + rect.width ||
      y < GRID.top ||
      y > GRID.top + rect.height
    ) {
      leave();
      return;
    }
    const index = Math.min(count - 1, Math.floor(((x - GRID.left) / rect.width) * count));
    paintHighlights(
      highlightRef.current,
      current.columns.segments.flatMap((rects, at) => {
        const segment = rects[index];
        if (!segment) return [];
        return [
          {
            left: GRID.left + segment.left,
            top: GRID.top + Math.min(segment.top, segment.top + segment.height),
            width: segment.width,
            height: Math.abs(segment.height),
            color: liftColor(current.columns.colors[at] ?? ''),
          },
        ];
      }),
    );
    showGpuTooltip(
      tooltipRef.current,
      chartTooltipHtml({
        date: current.labels[index] ?? '',
        items: current.series.map((item, at) => ({
          label: item.label,
          value: (item.values[index] ?? 0).toLocaleString('en-US'),
          swatch: current.columns.colors[at] ?? '',
        })),
      }),
      [x, y],
      [bounds.width, bounds.height],
    );
  };

  return (
    <NumerengGpuChart
      option={option}
      ariaLabel={ariaLabel}
      height={height}
      width={width}
      className={className}
      onPointerMove={move}
      onPointerLeave={leave}
      onResize={(nextWidth, nextHeight) =>
        setSize((current) =>
          current[0] === nextWidth && current[1] === nextHeight ? current : [nextWidth, nextHeight],
        )
      }
    >
      <div className="numereng-gpu-overlay" aria-hidden="true">
        <div ref={highlightRef} />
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
