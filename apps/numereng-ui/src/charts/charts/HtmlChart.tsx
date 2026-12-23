/**
 * Labelled, sized host for the charts drawn as plain HTML (Treemap, Funnel): the same
 * wrapper contract as NumerengGpuChart (role, aria label, focus, aspect-ratio sizing, overlay and
 * tooltip CSS) without a canvas, reporting its size on mount and resize.
 *
 * USAGE:
 *   <HtmlChart ariaLabel="Allocation" height={300} onResize={(w, h) => setSize([w, h])}>
 *     <div className="numereng-gpu-overlay">{tiles}</div>
 *     <div ref={tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
 *   </HtmlChart>
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  type CSSProperties,
  type KeyboardEventHandler,
  type MouseEventHandler,
  type PointerEventHandler,
  type ReactNode,
  useLayoutEffect,
  useRef,
} from 'react';

import { NUMERENG_CHART_ASPECT_RATIO } from '../core/geometry';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface HtmlChartProps {
  ariaLabel: string;
  height?: number | string | undefined;
  className?: string | undefined;
  interactive?: boolean | undefined;
  onKeyDown?: KeyboardEventHandler<HTMLDivElement> | undefined;
  onPointerMove?: PointerEventHandler<HTMLDivElement> | undefined;
  onPointerLeave?: PointerEventHandler<HTMLDivElement> | undefined;
  onClick?: MouseEventHandler<HTMLDivElement> | undefined;
  /** Called with the host's CSS size on mount and after every resize. */
  onResize: (width: number, height: number) => void;
  children?: ReactNode;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function HtmlChart({
  ariaLabel,
  height,
  className = '',
  interactive = false,
  onKeyDown,
  onPointerMove,
  onPointerLeave,
  onClick,
  onResize,
  children,
}: HtmlChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const onResizeRef = useRef(onResize);
  onResizeRef.current = onResize;
  // Measured before the first paint, so the chart never shows a frame laid out at zero size.
  useLayoutEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    onResizeRef.current(host.clientWidth, host.clientHeight);
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      onResizeRef.current(host.clientWidth, host.clientHeight);
    });
    observer.observe(host);
    return () => observer.disconnect();
  }, []);

  const sizing: CSSProperties =
    height == null ? { aspectRatio: `${NUMERENG_CHART_ASPECT_RATIO} / 1` } : { height };
  return (
    // biome-ignore lint/a11y/useAriaPropsSupportedByRole: runtime roles are img or button and both support an accessible name.
    <div
      ref={hostRef}
      className={`numereng-chart numereng-gpu-chart ${className}`.trim()}
      style={sizing}
      role={interactive ? 'button' : 'img'}
      aria-label={ariaLabel}
      tabIndex={interactive ? 0 : undefined}
      onKeyDown={interactive ? onKeyDown : undefined}
      onPointerMove={onPointerMove}
      onPointerLeave={onPointerLeave}
      onClick={onClick}
      data-chart-engine="numereng-charts-html"
    >
      {children}
    </div>
  );
}
