/**
 * Selected-book depth on WebGPU (ChartGPU): bid and ask step lines with 18% areas, per band
 * or cumulative from the touch, a dashed midpoint marker, a toggleable right-rail legend,
 * a point readout and inside zoom (wheel to zoom around the pointer, drag to pan), as the
 * ECharts renderer drew it. ChartGPU draws gridlines and series; axes, labels, legend,
 * marker and tooltip are DOM overlays.
 *
 * USAGE:
 *   <OrderbookDepthChart levels={levels} midprice={midprice} cumulative />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type PointerEvent, useEffect, useMemo, useRef, useState } from 'react';

import { valueUnit } from '../../core/axisScale';
import { hideGpuTooltip, showGpuTooltip } from '../../core/gpuTooltip';
import { NumerengGpuChart } from '../../core/NumerengGpuChart';
import { useChartTheme } from '../../hooks/useChartTheme';
import { escapeHtml } from '../../utils/escapeHtml';
import {
  type DepthLayout,
  type DepthView,
  type DepthWindow,
  depthGpuOption,
  depthLayout,
  depthSeries,
  depthView,
  FULL_DEPTH_WINDOW,
  formatDepthPrice,
  panDepthWindow,
  zoomDepthWindow,
} from './depthModel';
import type { OrderbookDepthChartProps } from './orderbookTypes';

import './orderbook.css';

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** ECharts' default axis line and tick colour; the reference never themed them. */
const AXIS_COLOR = '#6E7079';
/** ECharts' legend colour for a hidden series. */
const INACTIVE_COLOR = '#ccc';
const TICK_LENGTH = 5;
/** ECharts' `nameGap`, and the markLine label's distance from the line end. */
const NAME_GAP = 15;
const MARK_LABEL_GAP = 5;
/** Pointer reach, in CSS pixels, of a depth point's readout. */
const HIT_RADIUS = 8;
/** ECharts' inside-zoom step per wheel notch. */
const WHEEL_ZOOM = 1.1;

// --------------------------------------------------------------------------- #
// Hover
// --------------------------------------------------------------------------- #

/** The depth point nearest the pointer within HIT_RADIUS, as [series, point]. */
function nearestPoint(
  view: DepthView,
  layout: DepthLayout,
  px: number,
  py: number,
): [number, number] | null {
  const { plot } = layout;
  let best: [number, number] | null = null;
  let bestDistance = HIT_RADIUS * HIT_RADIUS;
  view.series.forEach((item, seriesIndex) => {
    for (let point = 0; point < item.prices.length; point += 1) {
      const x = plot.left + valueUnit(view.x, item.prices[point] as number) * plot.width;
      const y = plot.top + (1 - valueUnit(view.y, item.values[point] as number)) * plot.height;
      const distance = (x - px) ** 2 + (y - py) ** 2;
      if (distance <= bestDistance) {
        bestDistance = distance;
        best = [seriesIndex, point];
      }
    }
  });
  return best;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function OrderbookDepthChart({ levels, midprice, cumulative }: OrderbookDepthChartProps) {
  const theme = useChartTheme();
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const [visible, setVisible] = useState<readonly boolean[]>([true, true]);
  const [zoom, setZoom] = useState<DepthWindow>(FULL_DEPTH_WINDOW);
  const series = useMemo(() => depthSeries(levels, cumulative), [levels, cumulative]);
  const view = useMemo(() => depthView(series, visible, zoom), [series, visible, zoom]);
  const layout = useMemo(
    () => depthLayout(view, size, theme.axisFontSize),
    [view, size, theme.axisFontSize],
  );
  const measured = size[0] > 0 && size[1] > 0;
  const option = useMemo(
    () =>
      depthGpuOption({
        theme,
        view: measured ? view : { ...view, series: [] },
        layout,
      }),
    [theme, view, layout, measured],
  );
  const state = useRef({ layout, zoom });
  state.current = { layout, zoom };

  // Wheel zoom and drag pan need a non-passive wheel listener on the chart wrapper.
  useEffect(() => {
    const host = overlayRef.current?.parentElement;
    if (!host) return;
    let drag: { x: number; window: DepthWindow } | null = null;
    const anchorOf = (clientX: number) => {
      const { layout: current, zoom: span } = state.current;
      const rect = host.getBoundingClientRect();
      const fraction = (clientX - rect.left - current.plot.left) / current.plot.width;
      return span.start + (span.end - span.start) * Math.max(0, Math.min(1, fraction));
    };
    const inside = (event: MouseEvent) => {
      const { plot } = state.current.layout;
      const rect = host.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      return (
        x >= plot.left &&
        x <= plot.left + plot.width &&
        y >= plot.top &&
        y <= plot.top + plot.height
      );
    };
    const wheel = (event: WheelEvent) => {
      if (!inside(event) || event.deltaY === 0) return;
      event.preventDefault();
      const scale = event.deltaY > 0 ? WHEEL_ZOOM : 1 / WHEEL_ZOOM;
      setZoom((current) => zoomDepthWindow(current, anchorOf(event.clientX), scale));
    };
    const down = (event: globalThis.PointerEvent) => {
      if (event.button !== 0 || !inside(event)) return;
      drag = { x: event.clientX, window: state.current.zoom };
      host.setPointerCapture(event.pointerId);
    };
    const move = (event: globalThis.PointerEvent) => {
      if (!drag) return;
      const { plot } = state.current.layout;
      const span = drag.window.end - drag.window.start;
      setZoom(panDepthWindow(drag.window, (-(event.clientX - drag.x) / plot.width) * span));
    };
    const up = (event: globalThis.PointerEvent) => {
      if (!drag) return;
      drag = null;
      if (host.hasPointerCapture(event.pointerId)) host.releasePointerCapture(event.pointerId);
    };
    host.addEventListener('wheel', wheel, { passive: false });
    host.addEventListener('pointerdown', down);
    host.addEventListener('pointermove', move);
    host.addEventListener('pointerup', up);
    host.addEventListener('pointercancel', up);
    return () => {
      host.removeEventListener('wheel', wheel);
      host.removeEventListener('pointerdown', down);
      host.removeEventListener('pointermove', move);
      host.removeEventListener('pointerup', up);
      host.removeEventListener('pointercancel', up);
    };
  }, []);

  const handleMove = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - bounds.left;
    const py = event.clientY - bounds.top;
    const hit = measured ? nearestPoint(view, layout, px, py) : null;
    const item = hit ? view.series[hit[0]] : undefined;
    if (!hit || !item) {
      hideGpuTooltip(tooltipRef.current);
      return;
    }
    const price = item.prices[hit[1]] ?? 0;
    const value = item.values[hit[1]] ?? 0;
    showGpuTooltip(
      tooltipRef.current,
      escapeHtml(
        `Price ${formatDepthPrice(price)} · ${cumulative ? 'Cumulative size' : 'Band size'} ${formatDepthPrice(value)}`,
      ),
      [px, py],
      [bounds.width, bounds.height],
    );
  };

  const { plot } = layout;
  const fontStyle = {
    fontSize: theme.axisFontSize,
    fontFamily: theme.fontFamily,
    color: theme.axis,
  };
  const axisBottom = plot.top + plot.height;
  // The marker belongs to the bid series, as the ECharts markLine did.
  const midUnit = valueUnit(view.x, midprice);
  const showMid = visible[0] && midUnit >= 0 && midUnit <= 1;
  const midX = Math.floor(plot.left + midUnit * plot.width);
  const yName = cumulative ? 'Cumulative size' : 'Band size';

  return (
    <NumerengGpuChart
      option={option}
      ariaLabel={`${cumulative ? 'Cumulative' : 'Per-band'} bid and ask depth. Midpoint ${formatDepthPrice(midprice)}. ${levels.length} stored levels.`}
      onPointerMove={handleMove}
      onPointerLeave={() => hideGpuTooltip(tooltipRef.current)}
      onResize={(width, height) => setSize([width, height])}
    >
      <div ref={overlayRef} className="numereng-gpu-overlay" aria-hidden="true">
        {measured ? (
          <>
            {showMid ? (
              <div
                className="numereng-gpu-rule numereng-gpu-rule-dashed-vertical"
                style={{ left: midX, top: plot.top, height: plot.height, color: theme.axis }}
              />
            ) : null}
            <div
              className="numereng-gpu-rule"
              style={{
                left: plot.left,
                width: plot.width,
                top: Math.floor(axisBottom),
                background: AXIS_COLOR,
              }}
            />
            <div
              className="numereng-gpu-rule"
              style={{
                left: plot.left,
                top: plot.top,
                width: 1,
                height: plot.height,
                background: AXIS_COLOR,
              }}
            />
            {layout.xTicks.map((x) => (
              <div
                key={`xt${x}`}
                className="numereng-gpu-rule"
                style={{
                  left: Math.floor(x),
                  top: Math.floor(axisBottom),
                  width: 1,
                  height: TICK_LENGTH,
                  background: AXIS_COLOR,
                }}
              />
            ))}
            {layout.yTicks.map((y) => (
              <div
                key={`yt${y}`}
                className="numereng-gpu-rule"
                style={{
                  left: plot.left - TICK_LENGTH,
                  top: Math.floor(y),
                  width: TICK_LENGTH,
                  background: AXIS_COLOR,
                }}
              />
            ))}
            {layout.yLabels.map((label) => (
              <span
                key={label.key}
                className="numereng-gpu-tick numereng-gpu-tick-end"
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
            <span
              className="numereng-gpu-tick numereng-ob-name-above"
              style={{ ...fontStyle, left: plot.left, top: plot.top - NAME_GAP }}
            >
              {yName}
            </span>
            <span
              className="numereng-gpu-tick numereng-gpu-tick-start"
              style={{ ...fontStyle, left: plot.left + plot.width + NAME_GAP, top: axisBottom }}
            >
              Price
            </span>
            {showMid ? (
              <span
                className="numereng-gpu-tick numereng-ob-name-above"
                style={{ ...fontStyle, left: midX + 0.5, top: plot.top - MARK_LABEL_GAP }}
              >
                Mid {formatDepthPrice(midprice)}
              </span>
            ) : null}
          </>
        ) : null}
      </div>
      <ul
        className="numereng-ob-depth-legend"
        style={{ fontSize: theme.axisFontSize, fontFamily: theme.fontFamily }}
      >
        {series.map((item, index) => {
          const on = visible[index] ?? true;
          const color = on ? (theme.palette[index] ?? theme.axis) : INACTIVE_COLOR;
          return (
            <li key={item.side}>
              <button
                type="button"
                aria-pressed={on}
                style={{ color: on ? theme.axis : INACTIVE_COLOR }}
                onClick={(event) => {
                  event.stopPropagation();
                  setVisible((current) => current.map((flag, at) => (at === index ? !flag : flag)));
                }}
              >
                <svg width="25" height="14" aria-hidden="true">
                  <line x1="0" y1="7" x2="25" y2="7" stroke={color} strokeWidth={theme.lineWidth} />
                  <circle cx="12.5" cy="7" r="5.5" fill="#fff" stroke={color} strokeWidth="2" />
                </svg>
                {item.label}
              </button>
            </li>
          );
        })}
      </ul>
      <div ref={tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
    </NumerengGpuChart>
  );
}
