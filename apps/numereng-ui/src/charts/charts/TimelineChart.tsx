/**
 * Horizontal timeline (Gantt) of bars on a shared clock: one row per item, placed by
 * start and sized by duration, colored by tone. Rows keep the given order, top first.
 * Clicking a bar reports its id; the selected bar gets a focus outline. Bars and gridlines
 * are drawn with WebGPU; labels, the outline and the tooltip are DOM.
 *
 * USAGE:
 *   <TimelineChart
 *     ariaLabel="Step timeline"
 *     rows={steps.map((s) => ({ id: s.id, label: s.name, start, end }))}
 *     selected={stepId}
 *     onSelect={setStepId}
 *   />
 *
 * Without `height` the chart grows by row (22px each) so labels never overlap.
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type MouseEvent, type PointerEvent, useCallback, useMemo, useRef, useState } from 'react';

import { chartTooltipHtml } from '../components/ChartTooltip';
import { hideOverlappingLabels, niceValueScale, valueUnit } from '../core/axisScale';
import { gpuPlotOption } from '../core/gpuOption';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart, useNumerengFontGeneration } from '../core/NumerengGpuChart';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import { measureLabelWidth } from './axisLabelWidth';
import { crispPixel } from './lineLayout';
import { GpuSceneBatch } from './marketSceneGpu';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface TimelineRow {
  id: string;
  label: string;
  /** Epoch ms. */
  start: number;
  /** Epoch ms; at or before `start` draws a minimum-width tick. */
  end: number;
  /** CSS colour; defaults to the first palette slot. */
  color?: string | undefined;
  /** Extra tooltip line. */
  detail?: string | undefined;
}

export interface TimelineChartProps {
  rows: readonly TimelineRow[];
  ariaLabel: string;
  selected?: string | null | undefined;
  onSelect?: ((id: string) => void) | undefined;
  /** Tooltip duration text for a row; defaults to seconds. */
  formatDuration?: ((seconds: number) => string) | undefined;
  height?: number | string | undefined;
  className?: string | undefined;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const ROW_HEIGHT = 22;
const AXIS_ROOM = 36;
const FONT_SIZE = 11;
/** ECharts grid box before containLabel: top, right, bottom, left. */
const GRID = { top: 4, right: 12, bottom: 24, left: 8 } as const;
const LABEL_MARGIN = 8;
const LABEL_MAX_WIDTH = 160;
/** Clearance ECharts keeps around a horizontal axis label under hideOverlap. */
const X_LABEL_PADDING = 12;
/** ECharts measures containLabel in its default sans-serif. */
const CONTAIN_LABEL_FONT = 'sans-serif';

// --------------------------------------------------------------------------- #
// Layout
// --------------------------------------------------------------------------- #

/** Clock time; with seconds when the whole span is under 15 minutes. */
function clockLabel(ms: number, seconds = true): string {
  return new Date(ms).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    ...(seconds ? { second: '2-digit' } : {}),
  });
}

/** ECharts' `overflow: 'truncate'`: cut to `width` with a trailing ellipsis. */
function truncateLabel(text: string, width: number): string {
  if (measureLabelWidth([text], FONT_SIZE) <= width) return text;
  let low = 0;
  let high = text.length;
  while (low < high) {
    const mid = (low + high + 1) >>> 1;
    if (measureLabelWidth([`${text.slice(0, mid)}...`], FONT_SIZE) <= width) low = mid;
    else high = mid - 1;
  }
  return `${text.slice(0, low)}...`;
}

interface TimelineBar {
  row: TimelineRow;
  index: number;
  left: number;
  top: number;
  width: number;
  height: number;
  color: string;
}

export interface TimelineLayout {
  plot: { left: number; top: number; width: number; height: number };
  bars: readonly TimelineBar[];
  yLabels: readonly { key: string; text: string; y: number }[];
  xLabels: readonly { key: string; text: string; x: number }[];
  /** Pixel columns of the vertical gridlines. */
  columns: readonly number[];
}

export function timelineLayout(
  rows: readonly TimelineRow[],
  theme: NumerengChartTheme,
  width: number,
  height: number,
): TimelineLayout | null {
  if (rows.length === 0 || width <= 0 || height <= 0) return null;
  const start = Math.min(...rows.map((row) => row.start));
  const end = Math.max(...rows.map((row) => Math.max(row.end, row.start)));
  const span = Math.max(1, end - start);
  const scale = niceValueScale({ extent: null, min: start, max: end + span * 0.01 });
  const format = (value: number) => clockLabel(value, span < 15 * 60_000);
  const texts = rows.map((row) => truncateLabel(row.label, LABEL_MAX_WIDTH));
  const labelWidth = Math.min(
    LABEL_MAX_WIDTH,
    measureLabelWidth(texts, FONT_SIZE, CONTAIN_LABEL_FONT),
  );
  const left = GRID.left + labelWidth + LABEL_MARGIN;
  const top = GRID.top;
  const plot = {
    left,
    top,
    width: Math.max(0, width - left - GRID.right),
    height: Math.max(0, height - top - GRID.bottom - FONT_SIZE - LABEL_MARGIN),
  };
  const xAt = (value: number) => plot.left + valueUnit(scale, value) * plot.width;
  const band = plot.height / rows.length;
  const barHeight = Math.max(4, Math.min(14, band * 0.6));
  const colors = rows.map((row) =>
    resolveCssColor(row.color ? row.color : (theme.palette[0] ?? theme.axis)),
  );
  const bars = rows.map((row, index) => {
    const x0 = xAt(row.start);
    const x1 = xAt(Math.max(row.end, row.start));
    const center = plot.top + (index + 0.5) * band;
    return {
      row,
      index,
      left: x0,
      top: center - barHeight / 2,
      width: Math.max(3, x1 - x0),
      height: barHeight,
      color: colors[index] as string,
    };
  });
  const entries = scale.ticks.map((tick) => ({ tick, text: format(tick), x: xAt(tick) }));
  const visible = entries.map(() => true);
  hideOverlappingLabels(
    entries.map((entry) => ({
      center: entry.x,
      size: measureLabelWidth([entry.text], FONT_SIZE) + X_LABEL_PADDING,
    })),
    visible,
  );
  return {
    plot,
    bars,
    yLabels: rows.map((row, index) => ({
      key: `${index}:${row.id}`,
      text: texts[index] as string,
      y: plot.top + (index + 0.5) * band,
    })),
    xLabels: entries.flatMap((entry, index) =>
      visible[index] ? [{ key: String(entry.tick), text: entry.text, x: entry.x }] : [],
    ),
    columns: scale.ticks.map((tick) => crispPixel(xAt(tick))),
  };
}

/** Bars with 2px-radius corners approximated by a 1px chamfer, over the gridlines. */
function timelineOption(
  theme: NumerengChartTheme,
  layout: TimelineLayout | null,
  size: readonly [number, number],
) {
  const [width, height] = size;
  const batch = new GpuSceneBatch(height);
  if (layout) {
    const { plot } = layout;
    const grid = resolveCssColor(theme.grid);
    for (const column of layout.columns)
      batch.rect(
        0,
        -1,
        grid,
        column,
        plot.top,
        column + 1,
        plot.top + plot.height,
        undefined,
        theme.gridOpacity,
      );
    for (const bar of layout.bars) {
      const right = bar.left + bar.width;
      const bottom = bar.top + bar.height;
      batch.rect(2, 0, bar.color, bar.left, bar.top + 1, right, bottom - 1);
      batch.rect(2, 0, bar.color, bar.left + 1, bar.top, right - 1, bar.top + 1);
      batch.rect(2, 0, bar.color, bar.left + 1, bottom - 1, right - 1, bottom);
    }
  }
  return gpuPlotOption(theme, {
    grid: { left: 0, right: 0, top: 0, bottom: 0 },
    xDomain: [0, Math.max(1, width)],
    yDomain: [0, Math.max(1, height)],
    series: batch.series(),
  });
}

function barAt(layout: TimelineLayout | null, x: number, y: number): TimelineBar | undefined {
  return layout?.bars.find(
    (bar) =>
      x >= bar.left && x <= bar.left + bar.width && y >= bar.top && y <= bar.top + bar.height,
  );
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function TimelineChart({
  rows,
  ariaLabel,
  selected = null,
  onSelect,
  formatDuration = (seconds) => `${Math.round(seconds)}s`,
  height,
  className,
}: TimelineChartProps) {
  const theme = useChartTheme();
  const fontGeneration = useNumerengFontGeneration();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: fontGeneration re-measures label widths after web fonts load.
  const layout = useMemo(
    () => timelineLayout(rows, theme, size[0], size[1]),
    [fontGeneration, rows, size, theme],
  );
  const option = useMemo(() => timelineOption(theme, layout, size), [layout, size, theme]);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const state = useRef({ layout, formatDuration, onSelect });
  state.current = { layout, formatDuration, onSelect };

  const move = useCallback((event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const { layout: current, formatDuration: duration, onSelect: select } = state.current;
    const bar = barAt(current, x, y);
    event.currentTarget.style.cursor = bar && select ? 'pointer' : '';
    showGpuTooltip(
      tooltipRef.current,
      bar
        ? chartTooltipHtml({
            date: bar.row.label,
            items: [
              { label: 'Started', value: clockLabel(bar.row.start), swatch: bar.color },
              {
                label: 'Duration',
                value: duration(Math.max(0, (bar.row.end - bar.row.start) / 1000)),
              },
            ],
            ...(bar.row.detail ? { detail: bar.row.detail } : {}),
          })
        : '',
      [x, y],
      [bounds.width, bounds.height],
    );
  }, []);
  const leave = useCallback((event: PointerEvent<HTMLDivElement>) => {
    event.currentTarget.style.cursor = '';
    hideGpuTooltip(tooltipRef.current);
  }, []);
  const click = useCallback((event: MouseEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const bar = barAt(
      state.current.layout,
      event.clientX - bounds.left,
      event.clientY - bounds.top,
    );
    if (bar && state.current.onSelect) state.current.onSelect(bar.row.id);
  }, []);

  const axisColor = resolveCssColor(theme.axis);
  const fontStyle = { fontSize: FONT_SIZE, fontFamily: theme.fontFamily, color: axisColor };
  const chosen = layout?.bars.find((bar) => bar.row.id === selected);
  return (
    <NumerengGpuChart
      option={option}
      ariaLabel={ariaLabel}
      height={height ?? rows.length * ROW_HEIGHT + AXIS_ROOM}
      className={className}
      onPointerMove={move}
      onPointerLeave={leave}
      onClick={click}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      {layout ? (
        <div className="numereng-gpu-overlay" aria-hidden="true">
          {chosen ? (
            <div
              style={{
                left: chosen.left - 1,
                top: chosen.top - 1,
                width: chosen.width + 2,
                height: chosen.height + 2,
                boxSizing: 'border-box',
                border: `2px solid ${resolveCssColor(theme.focus)}`,
                borderRadius: 'var(--numereng-chart-radius-swatch)',
              }}
            />
          ) : null}
          {layout.yLabels.map((label) => (
            <span
              key={label.key}
              className="numereng-gpu-tick numereng-gpu-tick-end"
              style={{ ...fontStyle, left: layout.plot.left - LABEL_MARGIN, top: label.y }}
            >
              {label.text}
            </span>
          ))}
          {layout.xLabels.map((label) => (
            <span
              key={label.key}
              className="numereng-gpu-tick numereng-gpu-tick-below"
              style={{
                ...fontStyle,
                left: label.x,
                top: layout.plot.top + layout.plot.height + LABEL_MARGIN,
              }}
            >
              {label.text}
            </span>
          ))}
        </div>
      ) : null}
      <div ref={tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
    </NumerengGpuChart>
  );
}
