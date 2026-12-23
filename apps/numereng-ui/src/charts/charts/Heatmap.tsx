/**
 * Accessible categorical heatmap drawn with WebGPU (ChartGPU): rounded cells on surface
 * gutters, with a DOM layer for axis and cell labels, the active and hovered cell rings and
 * the tooltip.
 *
 * USAGE:
 *   <Heatmap xLabels={x} yLabels={y} cells={cells} ariaLabel="Correlation" />
 *   <Heatmap xLabels={x} yLabels={y} cells={cells} ariaLabel="Grid" onCellClick={select} />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';
import {
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { hideOverlappingLabels, type LabelSpan } from '../core/axisScale';
import { NUMERENG_CHART_ASPECT_RATIO, NUMERENG_CHART_LABEL_GAP } from '../core/geometry';
import { gpuPlotOption } from '../core/gpuOption';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart, useNumerengFontGeneration } from '../core/NumerengGpuChart';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import { escapeHtml } from '../utils/escapeHtml';
import { measureSingleLabelWidth } from './axisLabelWidth';
import {
  horizontalRuleRect,
  type PlotFrame,
  type PlotRect,
  rectBandSeries,
  verticalRuleRect,
} from './barGpu';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface HeatmapCell {
  x: number;
  y: number;
  value: number;
  display: string;
  tooltip: string;
  color: string;
  selected?: boolean;
}

export interface HeatmapProps {
  xLabels: readonly string[];
  yLabels: readonly string[];
  cells: readonly HeatmapCell[];
  ariaLabel: string;
  height?: number | string | undefined;
  className?: string | undefined;
  onCellClick?: ((cell: HeatmapCell) => void) | undefined;
  showAxisLabels?: boolean | undefined;
  showCellLabels?: boolean | undefined;
  /** Width of the y-axis label column in px; longer labels truncate. Default 92. */
  yLabelWidth?: number | undefined;
}

interface HeatmapFrame extends PlotFrame {
  right: number;
  bottom: number;
}

/** A cell's rectangle in chart pixels, where ECharts' heatmap puts it. */
interface CellBox {
  left: number;
  top: number;
  width: number;
  height: number;
  /** A later-drawn neighbour covers the outer half of this side's stroke. */
  trimRight: boolean;
  trimBottom: boolean;
}

interface HeatmapLayout {
  frame: HeatmapFrame;
  columns: number;
  rows: number;
  /** Per cell (by index), null when it sits outside the labelled grid. */
  boxes: (CellBox | null)[];
  /** Row-major cell index by `y * columns + x`, -1 when empty. */
  lookup: Int32Array;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const LABEL_FONT_SIZE = 11;
const CELL_RADIUS = 4;
/** The surface-coloured stroke around every cell that draws the gutters. */
const GUTTER = 1;
const ACTIVE_BORDER = 3;
const HOVER_BORDER = 1;
/** CSS pixels the GPU viewport extends past the plot: cell strokes and the axis line. */
const CLIP_BLEED = 2;

// --------------------------------------------------------------------------- #
// Layout
// --------------------------------------------------------------------------- #

function heatmapFrame(
  size: readonly [number, number],
  showAxisLabels: boolean,
  yLabelWidth: number,
): HeatmapFrame {
  const insets = showAxisLabels
    ? { top: 16, right: 18, bottom: 54, left: yLabelWidth + 12 }
    : { top: 4, right: 4, bottom: 4, left: 4 };
  return {
    ...insets,
    width: Math.max(0, size[0] - insets.left - insets.right),
    height: Math.max(0, size[1] - insets.top - insets.bottom),
  };
}

/**
 * ECharts' heatmap cell: the band around the rounded category centre, floored and ceiled, so
 * neighbours overlap by under a pixel. The cell drawn later wins the overlap, so a cell ends
 * where a later neighbour starts; `trimRight` / `trimBottom` mark those shared edges.
 */
function heatmapLayout(
  cells: readonly HeatmapCell[],
  columns: number,
  rows: number,
  frame: HeatmapFrame,
): HeatmapLayout {
  const bandX = columns > 0 ? frame.width / columns : 0;
  const bandY = rows > 0 ? frame.height / rows : 0;
  const lookup = new Int32Array(Math.max(0, columns * rows)).fill(-1);
  const halfBandX = bandX * 0.5;
  const halfBandY = bandY * 0.5;
  const ceilBandX = Math.ceil(bandX);
  const ceilBandY = Math.ceil(bandY);
  const cellCount = cells.length;
  for (let index = 0; index < cellCount; index += 1) {
    const cell = cells[index] as HeatmapCell;
    if (cell.x >= 0 && cell.x < columns && cell.y >= 0 && cell.y < rows) {
      lookup[cell.y * columns + cell.x] = index;
    }
  }
  const boxes = new Array<CellBox | null>(cellCount);
  for (let index = 0; index < cellCount; index += 1) {
    const cell = cells[index] as HeatmapCell;
    if (
      cell.x < 0 ||
      cell.x >= columns ||
      cell.y < 0 ||
      cell.y >= rows ||
      lookup[cell.y * columns + cell.x] !== index
    ) {
      boxes[index] = null;
      continue;
    }
    const left = Math.floor(Math.round(frame.left + (cell.x + 0.5) * bandX) - halfBandX);
    const top = Math.floor(Math.round(frame.top + (cell.y + 0.5) * bandY) - halfBandY);
    const right = cell.x + 1 < columns ? (lookup[cell.y * columns + cell.x + 1] as number) : -1;
    const below = cell.y + 1 < rows ? (lookup[(cell.y + 1) * columns + cell.x] as number) : -1;
    const trimRight = right > index;
    const trimBottom = below > index;
    boxes[index] = {
      left,
      top,
      width: trimRight
        ? Math.floor(Math.round(frame.left + (cell.x + 1.5) * bandX) - halfBandX) - left
        : ceilBandX,
      height: trimBottom
        ? Math.floor(Math.round(frame.top + (cell.y + 1.5) * bandY) - halfBandY) - top
        : ceilBandY,
      trimRight,
      trimBottom,
    };
  }
  return { frame, columns, rows, boxes, lookup };
}

// --------------------------------------------------------------------------- #
// GPU option
// --------------------------------------------------------------------------- #

function heatmapOption(
  theme: NumerengChartTheme,
  layout: HeatmapLayout,
  colors: readonly string[],
  showAxisLabels: boolean,
): ChartGPUOptions {
  const { frame, boxes } = layout;
  const series: SeriesConfig[] = [];
  if (frame.width > 0 && frame.height > 0) {
    if (showAxisLabels) {
      const axes = rectBandSeries(
        [
          horizontalRuleRect(frame, frame.top + frame.height),
          verticalRuleRect(frame.left, frame.left, frame.height),
        ],
        theme.frame,
        frame.width,
        frame.height,
      );
      if (axes) series.push(axes);
    }
    // ECharts strokes each cell's rounded path 1px wide in the surface colour: the stroke's
    // outer half is the gutter, its inner half trims the fill.
    const half = GUTTER / 2;
    const gutters: PlotRect[] = [];
    const byColor = new Map<string, PlotRect[]>();
    const boxCount = boxes.length;
    const fLeft = frame.left;
    const fTop = frame.top;
    const gutterRadius = CELL_RADIUS + half;
    const fillRadius = CELL_RADIUS - half;
    for (let index = 0; index < boxCount; index += 1) {
      const box = boxes[index];
      if (!box) continue;
      const baseLeft = box.left - fLeft;
      const baseTop = box.top - fTop;
      gutters.push({
        left: baseLeft - half,
        top: baseTop - half,
        width: Math.max(0, box.width + GUTTER),
        height: Math.max(0, box.height + GUTTER),
        radius: gutterRadius,
      });
      const color = colors[index] ?? '';
      let list = byColor.get(color);
      if (!list) {
        list = [];
        byColor.set(color, list);
      }
      list.push({
        left: baseLeft + half,
        top: baseTop + half,
        width: Math.max(0, box.width - GUTTER),
        height: Math.max(0, box.height - GUTTER),
        radius: fillRadius,
      });
    }
    const gutter = rectBandSeries(gutters, theme.background, frame.width, frame.height);
    if (gutter) series.push(gutter);
    for (const [color, rects] of byColor) {
      const made = rectBandSeries(rects, color, frame.width, frame.height);
      if (made) series.push(made);
    }
  }
  const bleedX = frame.width > 0 ? CLIP_BLEED / frame.width : 0;
  const bleedY = frame.height > 0 ? CLIP_BLEED / frame.height : 0;
  return gpuPlotOption(theme, {
    grid: {
      left: frame.left - CLIP_BLEED,
      top: frame.top - CLIP_BLEED,
      right: frame.right - CLIP_BLEED,
      bottom: frame.bottom - CLIP_BLEED,
    },
    xDomain: [-bleedX, 1 + bleedX],
    yDomain: [-bleedY, 1 + bleedY],
    series,
  });
}

// --------------------------------------------------------------------------- #
// Labels and rings
// --------------------------------------------------------------------------- #

/** X labels at every column (ECharts `interval: 0`), then hideOverlap. */
function xLabelVisibility(labels: readonly string[], frame: PlotFrame): boolean[] {
  const len = labels.length;
  const band = len > 0 ? frame.width / len : 0;
  const spans = new Array<LabelSpan>(len);
  const visible = new Array<boolean>(len);
  for (let index = 0; index < len; index += 1) {
    spans[index] = {
      center: frame.left + (index + 0.5) * band,
      size: measureSingleLabelWidth(labels[index] as string, LABEL_FONT_SIZE),
    };
    visible[index] = true;
  }
  hideOverlappingLabels(spans, visible);
  return visible;
}

/**
 * A ring `border` px wide centred on the cell's edge, as ECharts strokes it; on a side a
 * later-drawn neighbour paints over, only the inner half shows, less that neighbour's gutter.
 */
function ringStyle(box: CellBox, border: number, color: string) {
  const half = border / 2;
  const trimmed = Math.max(0, half - GUTTER / 2);
  const right = box.trimRight ? trimmed : border;
  const bottom = box.trimBottom ? trimmed : border;
  return {
    left: box.left - half,
    top: box.top - half,
    width: box.width + half + (box.trimRight ? -GUTTER / 2 : half),
    height: box.height + half + (box.trimBottom ? -GUTTER / 2 : half),
    borderStyle: 'solid',
    borderColor: color,
    borderWidth: `${border}px ${right}px ${bottom}px ${border}px`,
    borderRadius: `${CELL_RADIUS + half}px`,
    boxSizing: 'border-box' as const,
  };
}

function paintRing(element: HTMLElement | null, box: CellBox | null, color: string): void {
  if (!element) return;
  if (!box) {
    element.style.display = 'none';
    return;
  }
  // The hovered cell is drawn on ECharts' hover layer, above every neighbour: a full ring.
  const style = ringStyle({ ...box, trimRight: false, trimBottom: false }, HOVER_BORDER, color);
  element.style.display = 'block';
  element.style.left = `${style.left}px`;
  element.style.top = `${style.top}px`;
  element.style.width = `${style.width}px`;
  element.style.height = `${style.height}px`;
  element.style.borderStyle = style.borderStyle;
  element.style.borderColor = style.borderColor;
  element.style.borderWidth = style.borderWidth;
  element.style.borderRadius = style.borderRadius;
  element.style.boxSizing = style.boxSizing;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function Heatmap({
  xLabels,
  yLabels,
  cells,
  ariaLabel,
  height,
  className,
  onCellClick,
  showAxisLabels = true,
  showCellLabels = true,
  yLabelWidth = 92,
}: HeatmapProps) {
  const theme = useChartTheme();
  const fonts = useNumerengFontGeneration();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const selectedIndex = useMemo(() => cells.findIndex((cell) => cell.selected), [cells]);
  const [activeIndex, setActiveIndex] = useState(() => Math.max(0, selectedIndex));
  useEffect(() => {
    if (selectedIndex >= 0) setActiveIndex(selectedIndex);
    else if (activeIndex >= cells.length) setActiveIndex(Math.max(0, cells.length - 1));
  }, [activeIndex, cells.length, selectedIndex]);
  const activeCell = cells[activeIndex];
  const hoverRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);

  const frame = useMemo(
    () => heatmapFrame(size, showAxisLabels, yLabelWidth),
    [showAxisLabels, size, yLabelWidth],
  );
  const layout = useMemo(
    () => heatmapLayout(cells, xLabels.length, yLabels.length, frame),
    [cells, frame, xLabels.length, yLabels.length],
  );
  // Keyed on the whole theme: cell colours are caller tokens whose resolved values change
  // with `data-theme` even when the neutrals stay the same.
  // biome-ignore lint/correctness/useExhaustiveDependencies: theme re-resolves the cell tokens.
  const colors = useMemo(() => cells.map((cell) => resolveCssColor(cell.color)), [cells, theme]);
  const option = useMemo(
    () => heatmapOption(theme, layout, colors, showAxisLabels),
    [colors, layout, showAxisLabels, theme],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: fonts re-measures once web fonts load.
  const xVisible = useMemo(
    () => (showAxisLabels ? xLabelVisibility(xLabels, frame) : []),
    [fonts, frame, showAxisLabels, xLabels],
  );
  const state = useRef({ cells, layout, xLabels, yLabels, activeIndex, onCellClick });
  state.current = { cells, layout, xLabels, yLabels, activeIndex, onCellClick };

  const cellAt = (x: number, y: number): number | null => {
    const current = state.current;
    const { frame: plot, lookup } = current.layout;
    const columns = current.xLabels.length;
    const rows = current.yLabels.length;
    if (columns === 0 || rows === 0) return null;
    if (x < plot.left || x >= plot.left + plot.width || y < plot.top || y >= plot.top + plot.height)
      return null;
    const column = Math.floor(((x - plot.left) / plot.width) * columns);
    const row = Math.floor(((y - plot.top) / plot.height) * rows);
    const hit = lookup[row * columns + column];
    return hit !== undefined && hit >= 0 ? hit : null;
  };
  const leave = () => {
    paintRing(hoverRef.current, null, '');
    hideGpuTooltip(tooltipRef.current);
  };
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const index = cellAt(x, y);
    const cell = index === null ? undefined : state.current.cells[index];
    if (index === null || !cell) {
      leave();
      return;
    }
    const current = state.current;
    const active = cell.selected || Boolean(current.onCellClick && index === current.activeIndex);
    // The active cell keeps its 3px ring on hover; any other cell gets a 1px axis ring.
    paintRing(hoverRef.current, active ? null : (current.layout.boxes[index] ?? null), theme.axis);
    showGpuTooltip(
      tooltipRef.current,
      escapeHtml(cell.tooltip),
      [x, y],
      [bounds.width, bounds.height],
    );
  };
  const click = (event: MouseEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const index = cellAt(event.clientX - bounds.left, event.clientY - bounds.top);
    const cell = index === null ? undefined : cells[index];
    if (index === null || !cell) return;
    setActiveIndex(index);
    onCellClick?.(cell);
  };
  const keyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!onCellClick || cells.length === 0) return;
    const columns = Math.max(1, xLabels.length);
    let next = activeIndex;
    if (event.key === 'ArrowLeft') next -= 1;
    else if (event.key === 'ArrowRight') next += 1;
    else if (event.key === 'ArrowUp') next -= columns;
    else if (event.key === 'ArrowDown') next += columns;
    else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      if (activeCell) onCellClick(activeCell);
      return;
    } else return;
    event.preventDefault();
    setActiveIndex(Math.min(cells.length - 1, Math.max(0, next)));
  };

  const labelFont = useMemo(
    () => ({ fontSize: LABEL_FONT_SIZE, fontFamily: theme.fontFamily }),
    [theme.fontFamily],
  );
  const bandX = xLabels.length > 0 ? frame.width / xLabels.length : 0;
  const bandY = yLabels.length > 0 ? frame.height / yLabels.length : 0;
  const rings = useMemo(() => {
    const out: { index: number; box: CellBox }[] = [];
    for (let index = 0; index < layout.boxes.length; index += 1) {
      const box = layout.boxes[index];
      if (!box) continue;
      const cell = cells[index];
      if (cell?.selected || (onCellClick && index === activeIndex)) {
        out.push({ index, box });
      }
    }
    return out;
  }, [activeIndex, cells, layout.boxes, onCellClick]);
  const cellLabels = useMemo(() => {
    if (!showCellLabels || frame.width <= 0) return null;
    const boxes = layout.boxes;
    const out = [];
    for (let index = 0; index < boxes.length; index += 1) {
      const box = boxes[index];
      if (!box) continue;
      out.push(
        <span
          key={index}
          style={{
            fontSize: LABEL_FONT_SIZE,
            fontFamily: theme.fontFamily,
            left: box.left + box.width * 0.5,
            top: box.top + box.height * 0.5,
            color: theme.tooltipText,
            lineHeight: 1,
            textAlign: 'center',
            whiteSpace: 'pre',
            transform: 'translate(-50%, -50%)',
          }}
        >
          {cells[index]?.display}
        </span>,
      );
    }
    return out;
  }, [cells, frame.width, layout.boxes, showCellLabels, theme.fontFamily, theme.tooltipText]);
  const interactiveLabel = activeCell
    ? `${ariaLabel}. ${activeCell.tooltip}. Use arrow keys to move and Enter to select.`
    : ariaLabel;
  const chart = (
    <NumerengGpuChart
      option={option}
      ariaLabel={interactiveLabel}
      height={height ?? '100%'}
      className={className}
      interactive={Boolean(onCellClick)}
      onPointerMove={move}
      onPointerLeave={leave}
      onClick={click}
      onKeyDown={keyDown}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      <div className="numereng-gpu-overlay" aria-hidden="true">
        {cellLabels}
        {showAxisLabels && frame.width > 0
          ? xLabels.map((label, index) =>
              xVisible[index] ? (
                <span
                  key={`x${label}-${index}`}
                  className="numereng-gpu-tick numereng-gpu-tick-below"
                  style={{
                    ...labelFont,
                    color: theme.axis,
                    left: frame.left + (index + 0.5) * bandX,
                    top: frame.top + frame.height + NUMERENG_CHART_LABEL_GAP,
                  }}
                >
                  {label}
                </span>
              ) : null,
            )
          : null}
        {showAxisLabels && frame.height > 0
          ? yLabels.map((label, index) => (
              <span
                key={`y${label}-${index}`}
                className="numereng-gpu-tick numereng-gpu-tick-end"
                style={{
                  ...labelFont,
                  color: theme.axis,
                  left: frame.left - NUMERENG_CHART_LABEL_GAP,
                  top: frame.top + (index + 0.5) * bandY,
                  maxWidth: yLabelWidth,
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                }}
              >
                {label}
              </span>
            ))
          : null}
        {rings.map(({ index, box }) => (
          <div key={`ring${index}`} style={ringStyle(box, ACTIVE_BORDER, theme.tooltipText)} />
        ))}
        <div ref={hoverRef} style={{ display: 'none' }} />
      </div>
      <div ref={tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
    </NumerengGpuChart>
  );
  if (height != null) return chart;
  return <div style={{ aspectRatio: `${NUMERENG_CHART_ASPECT_RATIO} / 1` }}>{chart}</div>;
}
