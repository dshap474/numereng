/**
 * DOM layer over LineChart's WebGPU canvas: value and time labels, axis names, the x-axis
 * rule, the vertical reference line, single-point dots, trade marks, and the hover set
 * (dashed crosshair, ringed point dots, tooltip). Hover is resolved the way ECharts' axis
 * trigger resolves it and is written straight to the DOM, so pointer moves never render.
 *
 * USAGE:
 *   const hover = useLineHover({ plot, layout, ... });
 *   <NumerengGpuChart onPointerMove={hover.move} onPointerLeave={hover.leave}>
 *     <LineChartOverlay plot={plot} layout={layout} hover={hover} ... />
 *   </NumerengGpuChart>
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type PointerEvent, type RefObject, useCallback, useRef } from 'react';

import { chartTooltipHtml } from '../components/ChartTooltip';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import type { NumerengChartTheme } from '../hooks/useChartTheme';
import { chartColor } from '../theme/chartColor';
import { resolveCssColor } from '../theme/tokens';
import { crispAxisPixel, crispPixel, type LineLayout } from './lineLayout';
import { type LinePlot, type LinePlotSeries, plotUnitX, plotUnitY } from './lineModel';
import { formatNumerengValue } from './qfValueFormat';
import { formatTooltipDate } from './timeAxisFormat';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface LineHoverOptions {
  plot: LinePlot;
  layout: LineLayout | null;
  /** Hover draws anything at all (the chart's own tooltip is on). */
  enabled: boolean;
  /** Draw the dashed crosshair (off in a linked stack, whose shell draws one). */
  crosshair: boolean;
  timeZone: 'local' | 'utc';
  tooltipHtml: ((date: Date) => string) | undefined;
  focus: ReadonlyMap<string, number>;
}

export interface LineHover {
  move: (event: PointerEvent<HTMLDivElement>) => void;
  leave: () => void;
  crosshairRef: RefObject<HTMLDivElement | null>;
  tooltipRef: RefObject<HTMLDivElement | null>;
  dotRefs: RefObject<Map<string, HTMLDivElement>>;
}

export interface LineChartOverlayProps {
  plot: LinePlot;
  layout: LineLayout;
  theme: NumerengChartTheme;
  hover: LineHover;
  focus: ReadonlyMap<string, number>;
  drawsTimeAxis: boolean;
  thresholdX: Date | undefined;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** 12px hover dot: an 8px coloured centre in a 2px surface ring. */
const DOT_SIZE = 12;
/** A one-point series' resting dot, and its hover size with the ring. */
const SINGLE_DOT_SIZE = 7;
const MARK_SIZE = 8;
/** Clear of the line: half the arrow plus a pixel of air. */
const MARK_OFFSET = MARK_SIZE / 2 + 1;
const REFERENCE_LINE_OPACITY = 0.65;

// --------------------------------------------------------------------------- #
// Hover resolution (ECharts axis trigger)
// --------------------------------------------------------------------------- #

interface HoverHit {
  item: LinePlotSeries;
  index: number;
}

/** ECharts' buildPayloadsBySeries: only series whose nearest sample is the nearest overall. */
export function lineHoverHits(plot: LinePlot, time: number): HoverHit[] {
  let minDist = Number.MAX_VALUE;
  let minDiff = -1;
  let hits: HoverHit[] = [];
  const series = plot.series;
  for (let s = 0; s < series.length; s += 1) {
    const item = series[s] as LinePlotSeries;
    const times = item.times;
    const count = times.length;
    if (count === 0) continue;
    if (item.sorted) {
      let low = 0;
      let high = count;
      while (low < high) {
        const mid = (low + high) >>> 1;
        if ((times[mid] as number) < time) low = mid + 1;
        else high = mid;
      }
      const after = low < count ? low : count - 1;
      const before = low > 0 ? low - 1 : 0;
      const distAfter = Math.abs((times[after] as number) - time);
      const distBefore = Math.abs(time - (times[before] as number));
      const best = distBefore <= distAfter ? before : after;
      const nearest = times[best] as number;
      if (!Number.isFinite(nearest)) continue;
      const diff = time - nearest;
      const dist = Math.abs(diff);
      if (dist > minDist) continue;
      if (dist < minDist || (diff >= 0 && minDiff < 0)) {
        minDist = dist;
        minDiff = diff;
        hits = [];
      }
      let first = best;
      while (first > 0 && times[first - 1] === nearest) first -= 1;
      for (let index = first; index < count && times[index] === nearest; index += 1) {
        hits.push({ item, index });
      }
      continue;
    }
    let itemMinDist = Number.POSITIVE_INFINITY;
    let itemMinDiff = -1;
    let firstIdx = -1;
    for (let index = 0; index < count; index += 1) {
      const diff = time - (times[index] as number);
      const dist = Math.abs(diff);
      if (dist < itemMinDist || (dist === itemMinDist && diff >= 0 && itemMinDiff < 0)) {
        itemMinDist = dist;
        itemMinDiff = diff;
        firstIdx = index;
      }
    }
    if (firstIdx < 0) continue;
    const nearest = times[firstIdx] as number;
    if (!Number.isFinite(nearest)) continue;
    if (itemMinDist > minDist) continue;
    if (itemMinDist < minDist || (itemMinDiff >= 0 && minDiff < 0)) {
      minDist = itemMinDist;
      minDiff = itemMinDiff;
      hits = [];
    }
    for (let index = firstIdx; index < count; index += 1) {
      if (time - (times[index] as number) === itemMinDiff) hits.push({ item, index });
    }
  }
  return hits;
}

function hoverHtml(
  hits: readonly HoverHit[],
  timeZone: 'local' | 'utc',
  tooltipHtml: ((date: Date) => string) | undefined,
): string {
  const head = hits[0];
  if (!head) return '';
  const date = new Date(head.item.times[head.index] as number);
  if (tooltipHtml) return tooltipHtml(date);
  const items = hits.flatMap(({ item, index }) => {
    const value = item.values[index] as number;
    if (!Number.isFinite(value)) return [];
    return [
      {
        label: item.label,
        value: formatNumerengValue(value, item.valueFormat),
        swatch: item.color,
      },
    ];
  });
  if (items.length === 0) return '';
  return chartTooltipHtml({ date: formatTooltipDate(date, timeZone), items });
}

export function useLineHover({
  plot,
  layout,
  enabled,
  crosshair,
  timeZone,
  tooltipHtml,
  focus,
}: LineHoverOptions): LineHover {
  const crosshairRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const dotRefs = useRef(new Map<string, HTMLDivElement>());
  const state = useRef({ plot, layout, enabled, crosshair, timeZone, tooltipHtml, focus });
  state.current = { plot, layout, enabled, crosshair, timeZone, tooltipHtml, focus };

  const leave = useCallback(() => {
    if (crosshairRef.current) crosshairRef.current.style.visibility = 'hidden';
    for (const dot of dotRefs.current.values()) dot.style.visibility = 'hidden';
    hideGpuTooltip(tooltipRef.current);
  }, []);

  const move = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const current = state.current;
      const rect = current.layout?.plot;
      if (!current.enabled || !rect || !current.plot.xExtent) return;
      const bounds = event.currentTarget.getBoundingClientRect();
      const x = event.clientX - bounds.left;
      const y = event.clientY - bounds.top;
      // ECharts' axis trigger only fires inside the grid.
      if (
        x < rect.left ||
        x > rect.left + rect.width ||
        y < rect.top ||
        y > rect.top + rect.height
      ) {
        leave();
        return;
      }
      const [start, end] = current.plot.xExtent;
      const time = start + ((x - rect.left) / Math.max(1, rect.width)) * (end - start);
      const hits = lineHoverHits(current.plot, time);
      const crosshairElement = crosshairRef.current;
      if (crosshairElement && current.crosshair) {
        crosshairElement.style.visibility = 'visible';
        crosshairElement.style.transform = `translateX(${Math.floor(x)}px)`;
      }
      const shown = new Set<string>();
      for (const { item, index } of hits) {
        const dot = dotRefs.current.get(item.key);
        const value = item.values[index] as number;
        const axis = current.plot.axes[item.axis];
        if (!dot || !axis || !Number.isFinite(value) || shown.has(item.key)) continue;
        shown.add(item.key);
        const px = rect.left + plotUnitX(current.plot, item.times[index] as number) * rect.width;
        const py = rect.top + (1 - plotUnitY(axis, value)) * rect.height;
        dot.style.visibility = 'visible';
        dot.style.opacity = String(item.opacity * (current.focus.get(item.key) ?? 1));
        dot.style.transform = `translate(${px}px, ${py}px)`;
      }
      for (const [key, dot] of dotRefs.current)
        if (!shown.has(key)) dot.style.visibility = 'hidden';
      showGpuTooltip(
        tooltipRef.current,
        hoverHtml(hits, current.timeZone, current.tooltipHtml),
        [x, y],
        [bounds.width, bounds.height],
      );
    },
    [leave],
  );

  return { move, leave, crosshairRef, tooltipRef, dotRefs };
}

// --------------------------------------------------------------------------- #
// Static marks
// --------------------------------------------------------------------------- #

function markPaths(plot: LinePlot, layout: LineLayout, item: LinePlotSeries, side: 'buy' | 'sell') {
  const axis = plot.axes[item.axis];
  if (!axis || !item.marks) return '';
  const { plot: rect } = layout;
  const half = MARK_SIZE / 2;
  return item.marks
    .filter((mark) => mark.side === side)
    .map((mark) => {
      const x = rect.left + plotUnitX(plot, mark.date.getTime()) * rect.width;
      const y = rect.top + (1 - plotUnitY(axis, mark.value)) * rect.height;
      // Buys sit below the value pointing up; sells above it pointing down.
      const cy = side === 'buy' ? y + MARK_OFFSET : y - MARK_OFFSET;
      const tip = side === 'buy' ? cy - half : cy + half;
      const base = side === 'buy' ? cy + half : cy - half;
      return `M${x} ${tip}L${x + half} ${base}L${x - half} ${base}Z`;
    })
    .join('');
}

// --------------------------------------------------------------------------- #
// Overlay
// --------------------------------------------------------------------------- #

export function LineChartOverlay({
  plot,
  layout,
  theme,
  hover,
  focus,
  drawsTimeAxis,
  thresholdX,
}: LineChartOverlayProps) {
  const { plot: rect } = layout;
  const hasPrimarySeries = plot.series.some((item) => item.axis === 0);
  const fontStyle = {
    fontSize: theme.axisFontSize,
    fontFamily: theme.fontFamily,
    color: theme.axis,
  };
  const hasMarks = plot.series.some((item) => item.marks?.length);
  const markColors = hasMarks
    ? {
        buy: resolveCssColor(chartColor('positive')),
        sell: resolveCssColor(chartColor('negative')),
      }
    : null;
  return (
    <>
      <div className="numereng-gpu-overlay" aria-hidden="true">
        {thresholdX != null && hasPrimarySeries ? (
          <div
            className="numereng-gpu-rule numereng-gpu-rule-dashed-vertical"
            style={{
              left: crispPixel(rect.left + plotUnitX(plot, thresholdX.getTime()) * rect.width),
              top: rect.top,
              height: rect.height,
              color: theme.frame,
              opacity: REFERENCE_LINE_OPACITY,
            }}
          />
        ) : null}
        {drawsTimeAxis ? (
          <div
            className="numereng-gpu-rule"
            style={{
              left: rect.left,
              width: rect.width,
              top: crispAxisPixel(rect.top + rect.height),
              background: theme.frame,
            }}
          />
        ) : null}
        {plot.series.map((item) =>
          item.single && Number.isFinite(item.values[0]) && plot.axes[item.axis] ? (
            <div
              key={`single-${item.key}`}
              className="numereng-gpu-dot"
              style={{
                width: SINGLE_DOT_SIZE,
                height: SINGLE_DOT_SIZE,
                margin: -SINGLE_DOT_SIZE / 2,
                background: item.color,
                opacity: item.opacity * (focus.get(item.key) ?? 1),
                transform: `translate(${rect.left + plotUnitX(plot, item.times[0] as number) * rect.width}px, ${
                  rect.top +
                  (
                    1 -
                      plotUnitY(
                        plot.axes[item.axis] as NonNullable<(typeof plot.axes)[number]>,
                        item.values[0] as number,
                      )
                  ) *
                    rect.height
                }px)`,
              }}
            />
          ) : null,
        )}
        {markColors ? (
          <svg className="numereng-gpu-marks" width="100%" height="100%">
            {plot.series.flatMap((item) =>
              (['buy', 'sell'] as const).map((side) => {
                const path = markPaths(plot, layout, item, side);
                return path ? (
                  <path
                    key={`${item.key}-${side}`}
                    d={path}
                    fill={markColors[side]}
                    opacity={item.opacity}
                  />
                ) : null;
              }),
            )}
          </svg>
        ) : null}
        {layout.yLabels.map((label) => (
          <span
            key={label.key}
            className={`numereng-gpu-tick numereng-gpu-tick-${label.align}`}
            style={{ ...fontStyle, left: label.x, top: label.y }}
          >
            {label.text}
          </span>
        ))}
        {layout.xLabels.map((label) => (
          <span
            key={label.key}
            className="numereng-gpu-tick numereng-gpu-tick-below"
            style={{ ...fontStyle, left: label.x, top: label.y }}
          >
            {label.text}
          </span>
        ))}
        {layout.names.map((name) => (
          <span
            key={name.key}
            className="numereng-gpu-axis-name"
            style={{ ...fontStyle, left: name.x, top: name.y }}
          >
            {name.text}
          </span>
        ))}
        <div
          ref={hover.crosshairRef}
          className="numereng-gpu-crosshair-x"
          style={{ top: rect.top, height: rect.height, color: theme.crosshair }}
        />
        {plot.series.map((item) =>
          item.benchmark ? null : (
            <div
              key={`dot-${item.key}`}
              ref={(element) => {
                if (element) hover.dotRefs.current.set(item.key, element);
                else hover.dotRefs.current.delete(item.key);
              }}
              className="numereng-gpu-dot numereng-gpu-hover-dot"
              style={{
                width: item.single ? SINGLE_DOT_SIZE + 2 : DOT_SIZE,
                height: item.single ? SINGLE_DOT_SIZE + 2 : DOT_SIZE,
                margin: item.single ? -(SINGLE_DOT_SIZE + 2) / 2 : -DOT_SIZE / 2,
                background: item.color,
                borderColor: theme.background,
              }}
            />
          ),
        )}
      </div>
      <div ref={hover.tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
    </>
  );
}
