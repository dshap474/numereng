/**
 * Execution tape: how one order worked against the market. Sampled depth sits behind a
 * bid-ask band, trades are bubbles sized by volume, our order is the one bold line, and a
 * study pane below shows how much has filled. Rendered on WebGPU (ChartGPU): the GPU draws
 * the depth, band, bubbles, rules and lines; fill diamonds, axes, right-edge tags, the
 * linked crosshair and the mark readout are DOM overlays.
 *
 * USAGE:
 *   <ExecutionTapeChart title="Buying $1,000 of BTC" trades={trades} quotes={quotes}
 *     depth={books} order={order} fills={fills} progress={progress}
 *     arrivalPrice={arrival} averagePrice={average} formatPrice={format} />
 */

// --------------------------------------------------------------------------- #
// Imports and contracts
// --------------------------------------------------------------------------- #

import { type PointerEvent, useMemo, useRef, useState } from 'react';
import { ChartKey, type ChartKeyItem } from '../components/ChartKey';
import { TimeSeriesChart } from '../components/TimeSeriesChart';
import { multiPaneAspectRatio, NUMERENG_CHART_TIME_AXIS_HEIGHT } from '../core/geometry';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart } from '../core/NumerengGpuChart';
import { useChartTheme } from '../hooks/useChartTheme';
import { chartColor, chartPaletteColor } from '../theme/chartColor';
import { escapeHtml } from '../utils/escapeHtml';
import {
  DEPTH_MAX_ALPHA,
  SCATTER_OPACITY,
  type TapeLayout,
  type TapePlot,
  type TapeRect,
  tapeClock,
  tapeGpuOption,
  tapeLayout,
  tapePlot,
} from './executionTapeGpu';
import type {
  ExecutionTapeBook,
  ExecutionTapeQuote,
  ExecutionTapeTrade,
} from './executionTapeModel';

import '../components/MultiPaneTimeSeriesChart.css';
import './executionTape.css';

export interface ExecutionTapeOrderPoint {
  time: number;
  /** Null while nothing is resting. */
  price: number | null;
}

export interface ExecutionTapeFill {
  time: number;
  price: number;
  size: number;
}

export interface ExecutionTapeProgressPoint {
  time: number;
  /** Share filled, 0 to 1. */
  value: number;
}

export interface ExecutionTapeChartProps {
  title: string;
  trades: readonly ExecutionTapeTrade[];
  quotes: readonly ExecutionTapeQuote[];
  depth: readonly ExecutionTapeBook[];
  order: readonly ExecutionTapeOrderPoint[];
  fills: readonly ExecutionTapeFill[];
  progress: readonly ExecutionTapeProgressPoint[];
  arrivalPrice?: number | null | undefined;
  averagePrice?: number | null | undefined;
  formatPrice?: ((value: number) => string) | undefined;
  formatSize?: ((value: number) => string) | undefined;
}

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

const ASPECT_RATIO = multiPaneAspectRatio(['main', 'study']);
const PANE_TITLE_TOP = 6;
/** Room a study pane's title takes above its plot. */
const PANE_TITLE_BAND = 22;
const STUDY_HEIGHT = '18%';
const TAG_OFFSET = 8;
/** The fill diamond's ring of chart surface, as ECharts' 1.5px border drew it. */
const FILL_BORDER = 1.5;

function defaultFormat(value: number): string {
  return value.toLocaleString(undefined, { maximumFractionDigits: 6 });
}

function insideRect(rect: TapeRect, x: number, y: number): boolean {
  return (
    x >= rect.left && x <= rect.left + rect.width && y >= rect.top && y <= rect.top + rect.height
  );
}

// --------------------------------------------------------------------------- #
// Pane titles
// --------------------------------------------------------------------------- #

/** Same label as a stacked chart's panes, placed over this chart's two plots. */
function PaneTitle({ left, top, children }: { left: number; top: string; children: string }) {
  return (
    <div
      className="numereng-multi-pane-chart-pane-label"
      style={{ position: 'absolute', left, top, padding: 0, pointerEvents: 'none' }}
    >
      {children}
    </div>
  );
}

// --------------------------------------------------------------------------- #
// Hover
// --------------------------------------------------------------------------- #

/** The topmost mark under the pointer: fills over sells over buys, later over earlier. */
function markAt(plot: TapePlot, layout: TapeLayout, x: number, y: number): number {
  for (let index = plot.marks.length - 1; index >= 0; index -= 1) {
    const mark = plot.marks[index];
    if (!mark) continue;
    const half = mark.diameter / 2;
    const dx = Math.abs(x - (layout.markX[index] as number));
    const dy = Math.abs(y - (layout.markY[index] as number));
    const hit = mark.kind === 'fill' ? dx + dy <= half : dx * dx + dy * dy <= half * half;
    if (hit) return index;
  }
  return -1;
}

function markHtml(
  plot: TapePlot,
  index: number,
  formatPrice: (value: number) => string,
  formatSize: (value: number) => string,
): string {
  const mark = plot.marks[index];
  if (!mark) return '';
  const name =
    mark.kind === 'fill' ? 'Our fill' : mark.kind === 'buy' ? 'Aggressive buy' : 'Aggressive sell';
  const merged = mark.count > 1 ? ` · ${mark.count} trades` : '';
  return [
    `<strong>${escapeHtml(name)}</strong>`,
    escapeHtml(tapeClock(mark.time)),
    `${escapeHtml(formatPrice(mark.price))} · ${escapeHtml(formatSize(mark.size))}${merged}`,
  ].join('<br/>');
}

// --------------------------------------------------------------------------- #
// Fill diamonds
// --------------------------------------------------------------------------- #

function fillPath(plot: TapePlot, layout: TapeLayout): string {
  let path = '';
  plot.marks.forEach((mark, index) => {
    if (mark.kind !== 'fill') return;
    const x = layout.markX[index] as number;
    const y = layout.markY[index] as number;
    const half = mark.diameter / 2;
    path += `M${x} ${y - half}L${x + half} ${y}L${x} ${y + half}L${x - half} ${y}Z`;
  });
  return path;
}

// --------------------------------------------------------------------------- #
// Chart
// --------------------------------------------------------------------------- #

export function ExecutionTapeChart({
  title,
  trades,
  quotes,
  depth,
  order,
  fills,
  progress,
  arrivalPrice,
  averagePrice,
  formatPrice = defaultFormat,
  formatSize = defaultFormat,
}: ExecutionTapeChartProps) {
  const theme = useChartTheme();
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const crosshairRefs = useRef<(HTMLDivElement | null)[]>([null, null]);
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const plot = useMemo(
    () =>
      tapePlot(
        { trades, quotes, depth, order, fills, progress, arrivalPrice, averagePrice, formatPrice },
        theme,
      ),
    [trades, quotes, depth, order, fills, progress, arrivalPrice, averagePrice, formatPrice, theme],
  );
  const measured = size[0] > 0 && size[1] > 0;
  const layout = useMemo(
    () => tapeLayout(plot, size, theme.axisFontSize),
    [plot, size, theme.axisFontSize],
  );
  const option = useMemo(
    () =>
      tapeGpuOption(measured ? plot : { ...plot, marks: [], cells: [], quotes: [] }, layout, theme),
    [plot, layout, theme, measured],
  );

  const legend = useMemo<ChartKeyItem[]>(
    () => [
      { id: 'buys', label: 'Aggressive buy', color: chartColor('positive') },
      { id: 'sells', label: 'Aggressive sell', color: chartColor('negative') },
      { id: 'band', label: 'Bid-ask spread', color: chartColor('foreground', 0.45) },
      { id: 'depth', label: 'Resting depth', color: chartColor('info', DEPTH_MAX_ALPHA) },
      { id: 'order', label: 'Our order and fills', color: chartPaletteColor(0) },
    ],
    [],
  );

  const leave = () => {
    for (const line of crosshairRefs.current) if (line) line.style.visibility = 'hidden';
    hideGpuTooltip(tooltipRef.current);
  };

  const move = (event: PointerEvent<HTMLDivElement>) => {
    if (!measured) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    // The axis pointer is linked across both panes and shows while either holds the pointer.
    if (!insideRect(layout.main, x, y) && !insideRect(layout.study, x, y)) {
      leave();
      return;
    }
    for (const line of crosshairRefs.current) {
      if (!line) continue;
      line.style.visibility = 'visible';
      line.style.transform = `translateX(${Math.floor(x)}px)`;
    }
    // The readout describes one mark, so the crosshair alone never opens it.
    const index = markAt(plot, layout, x, y);
    showGpuTooltip(
      tooltipRef.current,
      index < 0 ? '' : markHtml(plot, index, formatPrice, formatSize),
      [x, y],
      [bounds.width, bounds.height],
    );
  };

  const fontStyle = {
    fontSize: theme.axisFontSize,
    fontFamily: theme.fontFamily,
    color: theme.axis,
  };
  const gold = theme.palette[0] ?? theme.axis;
  const { main, study } = layout;
  const tagX = main.left + main.width + TAG_OFFSET;

  return (
    <TimeSeriesChart title={title} aspectRatio={ASPECT_RATIO} legend={<ChartKey items={legend} />}>
      <div style={{ position: 'relative', height: '100%' }}>
        <NumerengGpuChart
          option={option}
          height="100%"
          ariaLabel={`${title}: trades, bid-ask spread and resting depth, with our order, fills and fill progress`}
          onPointerMove={move}
          onPointerLeave={leave}
          onResize={(width, height) => setSize([width, height])}
        >
          <div className="numereng-gpu-overlay" aria-hidden="true">
            {measured ? (
              <>
                {[main, study].map((rect) => (
                  <div
                    key={`axis${rect.top}`}
                    className="numereng-gpu-rule"
                    style={{
                      left: rect.left,
                      width: rect.width,
                      top: Math.floor(rect.top + rect.height),
                      background: theme.frame,
                    }}
                  />
                ))}
                <svg className="numereng-gpu-marks" width="100%" height="100%">
                  <path
                    d={fillPath(plot, layout)}
                    fill={gold}
                    stroke={theme.background}
                    strokeWidth={FILL_BORDER}
                    strokeLinejoin="miter"
                    opacity={SCATTER_OPACITY}
                  />
                </svg>
                {[...layout.priceLabels, ...layout.studyLabels].map((label) => (
                  <span
                    key={label.key}
                    className="numereng-gpu-tick numereng-gpu-tick-end"
                    style={{ ...fontStyle, left: label.x, top: label.y }}
                  >
                    {label.text}
                  </span>
                ))}
                {layout.timeLabels.map((label) => (
                  <span
                    key={label.key}
                    className="numereng-gpu-tick numereng-gpu-tick-below"
                    style={{ ...fontStyle, left: label.x, top: label.y }}
                  >
                    {label.text}
                  </span>
                ))}
                {layout.tags.map((tag) => (
                  <span
                    key={tag.text}
                    className="numereng-gpu-tick numereng-gpu-tick-start"
                    style={{ ...fontStyle, color: tag.color, left: tagX, top: tag.y }}
                  >
                    {tag.text}
                  </span>
                ))}
                {[main, study].map((rect, index) => (
                  <div
                    key={`crosshair${rect.top}`}
                    ref={(element) => {
                      crosshairRefs.current[index] = element;
                    }}
                    className="numereng-tape-crosshair"
                    style={{ top: rect.top, height: rect.height, color: theme.crosshair }}
                  />
                ))}
              </>
            ) : null}
          </div>
          <div ref={tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
        </NumerengGpuChart>
        <PaneTitle left={plot.left} top={`${PANE_TITLE_TOP}px`}>
          Price and liquidity
        </PaneTitle>
        <PaneTitle
          left={plot.left}
          top={`calc(100% - ${NUMERENG_CHART_TIME_AXIS_HEIGHT + PANE_TITLE_BAND}px - ${STUDY_HEIGHT})`}
        >
          Filled
        </PaneTitle>
      </div>
    </TimeSeriesChart>
  );
}
