/**
 * Horizontal bars comparing named categories, one or more series per category, drawn with
 * WebGPU (ChartGPU) and a DOM layer for labels, legend, hover highlight and tooltip.
 *
 * USAGE:
 *   <CategoryBars
 *     categories={['Market', 'Maker']}
 *     series={[{ name: 'Saving', values: [0, 1.7] }]}
 *     unit=" bps"
 *     height={240}
 *   />
 *
 * Categories read top to bottom in the order given. A null value draws no bar. With more
 * than one series a legend tops the chart; clicking an entry hides or shows its series.
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';
import { type PointerEvent, useMemo, useRef, useState } from 'react';

import { chartTooltipHtml } from '../components/ChartTooltip';
import { type NiceValueScale, niceValueScale, valueUnit } from '../core/axisScale';
import { NUMERENG_CHART_LABEL_GAP } from '../core/geometry';
import { gpuPlotOption } from '../core/gpuOption';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart } from '../core/NumerengGpuChart';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { measureLabelWidth, measureSingleLabelWidth } from './axisLabelWidth';
import {
  barColumns,
  frameInsets,
  GPU_BLEED,
  liftColor,
  type PlotFrame,
  type PlotRect,
  rectBandSeries,
  verticalRuleRect,
} from './barGpu';
import {
  type ChartTick,
  ChartTicks,
  COMPACT_TOOLTIP_STYLE,
  defaultValueLabel,
  type HighlightRect,
  paintHighlights,
  valueAxisTicks,
} from './barOverlay';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface CategoryBarsSeries {
  name: string;
  values: readonly (number | null)[];
}

export interface CategoryBarsProps {
  categories: readonly string[];
  series: readonly CategoryBarsSeries[];
  height: number | string;
  /** Appended to every value in labels and tooltips, for example ` bps`. */
  unit?: string;
  digits?: number;
  ariaLabel?: string;
}

interface CategoryBarsModel {
  frame: PlotFrame;
  scale: NiceValueScale;
  /** Index into `series` of each drawn series, in order. */
  shown: readonly number[];
  /** Bars per series index (null where the value is null), in plot pixels. */
  bars: ReadonlyMap<number, readonly (PlotRect | null)[]>;
  xTicks: readonly ChartTick[];
  yTicks: readonly ChartTick[];
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const GRID = { right: 16, bottom: 4, left: 8 } as const;
const TOP_WITH_LEGEND = 28;
const TOP_PLAIN = 8;
const SPLIT_NUMBER = 4;
const BAR_MAX_WIDTH = 14;
const BAR_RADIUS = 2;
const SHADOW_OPACITY = 0.5;
/** ECharts measures containLabel in its default face, not the face labels are drawn in. */
const CONTAIN_LABEL_FONT = 'sans-serif';
/** ECharts' legend: 5px padding, 25 x 14 icons, 5px to the text, 10px between items. */
const LEGEND_PADDING = 5;
const LEGEND_ICON = { width: 25, height: 14 } as const;
const LEGEND_INACTIVE = '#ccc';

// --------------------------------------------------------------------------- #
// Model
// --------------------------------------------------------------------------- #

function categoryModel(
  categories: readonly string[],
  series: readonly CategoryBarsSeries[],
  hidden: ReadonlySet<number>,
  size: readonly [number, number],
  fontSize: number,
): CategoryBarsModel {
  const shown = series.flatMap((_, index) => (hidden.has(index) ? [] : [index]));
  let low = 0;
  let high = 0;
  for (const index of shown) {
    for (const value of series[index]?.values ?? []) {
      if (value === null || !Number.isFinite(value)) continue;
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  // A value axis without `scale` always spans zero.
  const scale = niceValueScale({ extent: [low, high], splitNumber: SPLIT_NUMBER });
  // containLabel: the category labels and the value labels' row fit inside the grid.
  const labelWidth = measureLabelWidth(categories, fontSize, CONTAIN_LABEL_FONT);
  const top = series.length > 1 ? TOP_WITH_LEGEND : TOP_PLAIN;
  const left = GRID.left + labelWidth + NUMERENG_CHART_LABEL_GAP;
  const bottom = GRID.bottom + fontSize + NUMERENG_CHART_LABEL_GAP;
  const frame: PlotFrame = {
    left,
    top,
    width: Math.max(0, size[0] - left - GRID.right),
    height: Math.max(0, size[1] - top - bottom),
  };
  const count = categories.length;
  const band = count > 0 ? frame.height / count : 0;
  const columns = barColumns(
    band,
    shown.map((index) => ({ key: String(index), maxWidth: BAR_MAX_WIDTH })),
    {},
  );
  const x = (value: number) => valueUnit(scale, value) * frame.width;
  const bars = new Map<number, (PlotRect | null)[]>();
  for (const index of shown) {
    const column = columns.get(String(index));
    bars.set(
      index,
      categories.map((_, at) => {
        const value = series[index]?.values[at];
        if (!column || value == null || !Number.isFinite(value)) return null;
        return {
          left: x(0),
          top: (at + 0.5) * band + column.offset,
          width: x(value) - x(0),
          height: column.width,
          radius: BAR_RADIUS,
        };
      }),
    );
  }
  const xTicks =
    frame.width > 0
      ? valueAxisTicks({
          scale,
          format: defaultValueLabel,
          at: (unit) => frame.left + unit * frame.width,
          side: 'bottom',
          edge: frame.top + frame.height,
          fontSize,
          measure: (text) => measureSingleLabelWidth(text, fontSize),
        })
      : [];
  const yTicks = categories.map((label, at) => ({
    key: `c${at}`,
    text: label,
    x: frame.left - NUMERENG_CHART_LABEL_GAP,
    y: frame.top + (at + 0.5) * band,
    align: 'end' as const,
  }));
  return { frame, scale, shown, bars, xTicks, yTicks };
}

function categoryOption(
  theme: NumerengChartTheme,
  model: CategoryBarsModel,
  size: readonly [number, number],
): ChartGPUOptions {
  const { frame, scale } = model;
  const series: SeriesConfig[] = [];
  if (frame.width > 0 && frame.height > 0) {
    const rules = scale.ticks.map((tick) =>
      verticalRuleRect(frame.left, frame.left + valueUnit(scale, tick) * frame.width, frame.height),
    );
    const grid = rectBandSeries(
      rules,
      theme.grid,
      frame.width,
      frame.height,
      theme.gridOpacity,
      GPU_BLEED,
    );
    if (grid) series.push(grid);
    for (const index of model.shown) {
      const rects = (model.bars.get(index) ?? []).filter((rect): rect is PlotRect => rect !== null);
      const made = rectBandSeries(
        rects,
        theme.palette[index % theme.palette.length] ?? theme.axis,
        frame.width,
        frame.height,
        1,
        GPU_BLEED,
      );
      if (made) series.push(made);
    }
  }
  return gpuPlotOption(theme, {
    grid: frameInsets(frame, size, GPU_BLEED),
    series,
  });
}

/** A bar in chart pixels, its colour lifted the way ECharts emphasises a hovered bar. */
function liftedBar(frame: PlotFrame, bar: PlotRect, color: string): HighlightRect {
  return {
    left: frame.left + Math.min(bar.left, bar.left + bar.width),
    top: frame.top + bar.top,
    width: Math.abs(bar.width),
    height: bar.height,
    color: liftColor(color),
    radius: 'var(--numereng-chart-radius-swatch)',
  };
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function CategoryBars({
  categories,
  series,
  height,
  unit = '',
  digits = 2,
  ariaLabel = 'Category comparison',
}: CategoryBarsProps) {
  const theme = useChartTheme();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const [hidden, setHidden] = useState<ReadonlySet<number>>(() => new Set());
  const highlightRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const model = useMemo(
    () => categoryModel(categories, series, hidden, size, theme.axisFontSize),
    [categories, hidden, series, size, theme.axisFontSize],
  );
  const option = useMemo(() => categoryOption(theme, model, size), [model, size, theme]);
  const state = useRef({ categories, series, model, theme, unit, digits });
  state.current = { categories, series, model, theme, unit, digits };
  const colorOf = (index: number) => theme.palette[index % theme.palette.length] ?? theme.axis;

  const leave = () => {
    paintHighlights(highlightRef.current, []);
    hideGpuTooltip(tooltipRef.current);
  };
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const current = state.current;
    const { frame } = current.model;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const count = current.categories.length;
    if (
      count === 0 ||
      x < frame.left ||
      x > frame.left + frame.width ||
      y < frame.top ||
      y > frame.top + frame.height
    ) {
      leave();
      return;
    }
    const band = frame.height / count;
    const index = Math.min(count - 1, Math.floor((y - frame.top) / band));
    const palette = current.theme.palette;
    paintHighlights(highlightRef.current, [
      ...current.model.shown.flatMap((at) => {
        const bar = current.model.bars.get(at)?.[index];
        return bar ? [liftedBar(frame, bar, palette[at % palette.length] ?? '')] : [];
      }),
      // The axis-pointer shadow sits over the bars, as ECharts layers it.
      {
        left: frame.left,
        top: frame.top + index * band,
        width: frame.width,
        height: band,
        color: current.theme.grid,
        opacity: SHADOW_OPACITY,
      },
    ]);
    const format = (value: number) => `${value.toFixed(current.digits)}${current.unit}`;
    showGpuTooltip(
      tooltipRef.current,
      chartTooltipHtml({
        date: current.categories[index] ?? '',
        items: current.model.shown.flatMap((at) => {
          const row = current.series[at];
          const value = row?.values[index];
          return row && typeof value === 'number'
            ? [{ label: row.name, value: format(value) }]
            : [];
        }),
      }),
      [x, y],
      [bounds.width, bounds.height],
    );
  };
  // Hovering a legend entry emphasises that series' bars, as ECharts' legend does.
  const emphasize = (index: number | null) => {
    if (index === null || hidden.has(index)) {
      paintHighlights(highlightRef.current, []);
      return;
    }
    const bars = (model.bars.get(index) ?? []).filter((bar): bar is PlotRect => bar !== null);
    paintHighlights(
      highlightRef.current,
      bars.map((bar) => liftedBar(model.frame, bar, colorOf(index))),
    );
  };
  const textStyle = {
    fontSize: theme.axisFontSize,
    fontFamily: theme.fontFamily,
    color: theme.axis,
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
        <ChartTicks ticks={model.yTicks} theme={theme} />
        <ChartTicks ticks={model.xTicks} theme={theme} />
      </div>
      {series.length > 1 ? (
        <div
          style={{
            position: 'absolute',
            top: LEGEND_PADDING,
            left: 0,
            right: 0,
            display: 'flex',
            justifyContent: 'center',
            gap: 10,
          }}
        >
          {series.map((row, index) => {
            const active = !hidden.has(index);
            return (
              <button
                key={row.name}
                type="button"
                aria-pressed={active}
                onClick={() =>
                  setHidden((current) => {
                    const next = new Set(current);
                    if (next.has(index)) next.delete(index);
                    else next.add(index);
                    return next;
                  })
                }
                onPointerEnter={() => emphasize(index)}
                onPointerLeave={() => emphasize(null)}
                style={{
                  ...textStyle,
                  color: active ? theme.axis : LEGEND_INACTIVE,
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 5,
                  height: LEGEND_ICON.height,
                  padding: 0,
                  border: 0,
                  background: 'transparent',
                  lineHeight: 1,
                  cursor: 'pointer',
                }}
              >
                <span
                  aria-hidden="true"
                  style={{
                    width: LEGEND_ICON.width,
                    height: LEGEND_ICON.height,
                    borderRadius: 'var(--numereng-chart-radius-badge)',
                    background: active ? colorOf(index) : LEGEND_INACTIVE,
                  }}
                />
                {row.name}
              </button>
            );
          })}
        </div>
      ) : null}
      <div
        ref={tooltipRef}
        className="numereng-gpu-tooltip-box"
        role="tooltip"
        style={COMPACT_TOOLTIP_STYLE}
      />
    </NumerengGpuChart>
  );
}
