/**
 * DOM layer shared by the WebGPU bar, grid and stacked charts: axis tick labels placed the
 * way ECharts places them, the hover highlight (lifted copies of the hovered marks and the
 * axis-pointer shadow) painted imperatively so pointer moves never render React, and the
 * tooltip box.
 *
 * USAGE:
 *   const ticks = valueAxisTicks({ scale, format, at: (unit) => y, side: 'left', ... });
 *   <ChartTicks ticks={ticks} theme={theme} />
 *   paintHighlights(highlightRef.current, [{ left, top, width, height, color }]);
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  hideCollidingExtremes,
  type LabelSpan,
  type NiceValueScale,
  valueUnit,
} from '../core/axisScale';
import { NUMERENG_CHART_LABEL_GAP } from '../core/geometry';
import type { NumerengChartTheme } from '../hooks/useChartTheme';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface ChartTick {
  key: string;
  text: string;
  x: number;
  y: number;
  /** `end` right-aligns left of x, `start` left-aligns right of x, `below` centres under y. */
  align: 'start' | 'end' | 'below';
}

export interface ValueAxisTicksInput {
  scale: NiceValueScale;
  format: (value: number) => string;
  /** Chart pixel of a tick along the axis from its plot unit (0 at the domain start). */
  at: (unit: number) => number;
  /** Left: labels right-aligned before x; bottom: labels centred below y. */
  side: 'left' | 'bottom';
  /** The axis line position across the axis: the plot's left x or bottom y. */
  edge: number;
  fontSize: number;
  /** Label extent along a horizontal axis, for extreme-label collision. */
  measure?: ((text: string) => number) | undefined;
}

/** A highlight rectangle in chart pixels; `radius` is any CSS border-radius. */
export interface HighlightRect {
  left: number;
  top: number;
  width: number;
  height: number;
  color: string;
  opacity?: number | undefined;
  radius?: string | undefined;
}

export interface ChartTicksProps {
  ticks: readonly ChartTick[];
  theme: NumerengChartTheme;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** Tooltip text size for the compact charts. */
export const COMPACT_TOOLTIP_STYLE = { fontSize: 11 } as const;

// --------------------------------------------------------------------------- #
// Tick placement
// --------------------------------------------------------------------------- #

/** ECharts' default value-axis label: the tick with thousands separators (`1,200`). */
export function defaultValueLabel(value: number): string {
  const text = String(Number(value.toPrecision(12)));
  const [whole = '', fraction] = text.split('.');
  const grouped = whole.replace(/(\d{1,3})(?=(?:\d{3})+(?!\d))/g, '$1,');
  return fraction === undefined ? grouped : `${grouped}.${fraction}`;
}

/**
 * Value-axis labels at every tick, ECharts' extreme-label collision applied: a left axis
 * label sits `NUMERENG_CHART_LABEL_GAP` left of the plot, a bottom one the same gap below it.
 */
export function valueAxisTicks({
  scale,
  format,
  at,
  side,
  edge,
  fontSize,
  measure,
}: ValueAxisTicksInput): ChartTick[] {
  const ticks = scale.ticks;
  const positions = ticks.map((tick) => at(valueUnit(scale, tick)));
  const texts = ticks.map((tick) => format(tick));
  const spans: LabelSpan[] = positions.map((center, index) => ({
    center,
    size: side === 'left' ? fontSize : (measure?.(texts[index] ?? '') ?? fontSize),
  }));
  const visible = ticks.map(() => true);
  hideCollidingExtremes(spans, visible);
  return ticks.flatMap((tick, index) =>
    visible[index]
      ? [
          side === 'left'
            ? {
                key: `v${tick}`,
                text: texts[index] ?? '',
                x: edge - NUMERENG_CHART_LABEL_GAP,
                y: positions[index] as number,
                align: 'end' as const,
              }
            : {
                key: `v${tick}`,
                text: texts[index] ?? '',
                x: positions[index] as number,
                y: edge + NUMERENG_CHART_LABEL_GAP,
                align: 'below' as const,
              },
        ]
      : [],
  );
}

// --------------------------------------------------------------------------- #
// Imperative highlight
// --------------------------------------------------------------------------- #

/** Paint `rects` into `container`, reusing its children; an empty list hides them all. */
export function paintHighlights(
  container: HTMLElement | null,
  rects: readonly HighlightRect[],
): void {
  if (!container) return;
  while (container.childElementCount < rects.length) {
    const element = document.createElement('div');
    element.className = 'numereng-gpu-highlight';
    container.appendChild(element);
  }
  const children = container.children;
  for (let index = 0; index < children.length; index += 1) {
    const element = children[index] as HTMLElement;
    const rect = rects[index];
    if (!rect) {
      element.style.display = 'none';
      continue;
    }
    const style = element.style;
    style.display = 'block';
    style.position = 'absolute';
    style.left = `${rect.left}px`;
    style.top = `${rect.top}px`;
    style.width = `${rect.width}px`;
    style.height = `${rect.height}px`;
    style.background = rect.color;
    style.opacity = String(rect.opacity ?? 1);
    style.borderRadius = rect.radius ?? '0';
  }
}

// --------------------------------------------------------------------------- #
// Components
// --------------------------------------------------------------------------- #

const TICK_CLASS: Record<ChartTick['align'], string> = {
  start: 'numereng-gpu-tick numereng-gpu-tick-start',
  end: 'numereng-gpu-tick numereng-gpu-tick-end',
  below: 'numereng-gpu-tick numereng-gpu-tick-below',
};

export function ChartTicks({ ticks, theme }: ChartTicksProps) {
  const style = { fontSize: theme.axisFontSize, fontFamily: theme.fontFamily, color: theme.axis };
  return (
    <>
      {ticks.map((tick) => (
        <span
          key={tick.key}
          className={TICK_CLASS[tick.align]}
          style={{ ...style, left: tick.x, top: tick.y }}
        >
          {tick.text}
        </span>
      ))}
    </>
  );
}
