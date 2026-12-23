/**
 * Responsive chart shell with package-owned header and collapsible legend rail.
 *
 * Single charts keep the 16:9 frame; multi-pane stacks pass the package's stack ratio so
 * every pane stays plot height.
 *
 * USAGE:
 *   <TimeSeriesChart title="Equity" legend={<Legend />}>…</TimeSeriesChart>
 *   <TimeSeriesChart aspectRatio={multiPaneAspectRatio(['main', 'study'])}>…</TimeSeriesChart>
 *   <TimeSeriesChart controls={<BrushBar … />}>{plot}</TimeSeriesChart>
 *
 * A collapsible legend's toggle is pinned to the chart body's top-right corner: on the
 * legend's first row while it is open, floating over the plot once collapsed, so it never
 * moves. Collapsing shrinks the rail to nothing so the plot takes the full width. The rail
 * moves like a drawer on the primary nav's clock: it slides in from the right edge as the
 * plot redraws narrower, and a copy of it slides out as the plot redraws wider, its text
 * readable the whole way.
 *
 * The frame reacts to its own width, not the viewport's, so a chart squeezed by docked
 * navigators behaves like one on a phone: under 640px (`data-frame-width="narrow"`) the
 * plot keeps the aspect ratio and the header and stacked legend add their own height;
 * between 640px and 960px the legend rail slims from 11.5rem to 9rem in step with the frame,
 * so a window resize moves the legend smoothly instead of jumping at a breakpoint. A
 * ChartGrid cell is narrow only under 420px; its cell container query slims the rail instead.
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  type CSSProperties,
  type ReactNode,
  type RefObject,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';
import { flushSync } from 'react-dom';

import { slideAnimate, startLayoutSlide } from '../../lib/use-width-slide';
import { NUMERENG_CHART_ASPECT_RATIO } from '../core/geometry';
import { ChartFrame } from './ChartFrame';
import { LegendCollapseButton } from './LegendCollapseButton';

import './TimeSeriesChart.css';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface TimeSeriesChartProps {
  title?: string;
  /** Heading element for the chart title; forwarded to ChartFrame (default 3). */
  headingLevel?: 2 | 3 | 4;
  titleAccessory?: ReactNode;
  className?: string;
  children: ReactNode;
  headerRight?: ReactNode;
  legend?: ReactNode;
  collapsibleLegend?: boolean;
  footer?: ReactNode;
  /** Controls stacked under the plot (e.g. BrushBar); the package owns the stack geometry. */
  controls?: ReactNode;
  /** Frame width over height; package geometry only, never a page-local override. */
  aspectRatio?: number;
}

/** The frame's width band, which the stylesheet keys its responsive geometry on. */
export type ChartFrameWidth = 'narrow' | 'medium' | 'wide';

// --------------------------------------------------------------------------- #
// Frame width
// --------------------------------------------------------------------------- #

const NARROW_FRAME_PX = 640;
const MEDIUM_FRAME_PX = 960;
const NARROW_CELL_PX = 420;
/** The legend rail's width at a 640px frame and its growth per frame pixel up to 960px. */
const LEGEND_SLIM_REM = 9;
const LEGEND_FULL_REM = 11.5;
const LEGEND_GROWTH =
  (16 * (LEGEND_FULL_REM - LEGEND_SLIM_REM)) / (MEDIUM_FRAME_PX - NARROW_FRAME_PX);

/** The rail width for a frame width: slim at 640px, full from 960px, linear between. */
function legendWidth(frameWidth: number): string {
  const grown = Math.max(0, frameWidth - NARROW_FRAME_PX) * LEGEND_GROWTH;
  return `clamp(${LEGEND_SLIM_REM}rem, calc(${LEGEND_SLIM_REM}rem + ${grown}px), ${LEGEND_FULL_REM}rem)`;
}

function frameWidthBand(width: number, inGridCell: boolean): ChartFrameWidth {
  if (width <= 0) return 'wide';
  if (inGridCell) return width < NARROW_CELL_PX ? 'narrow' : 'wide';
  if (width < NARROW_FRAME_PX) return 'narrow';
  return width < MEDIUM_FRAME_PX ? 'medium' : 'wide';
}

/** Observe the frame's own width; the band only changes height, so it cannot feed back. */
function useFrameWidth() {
  const ref = useRef<HTMLDivElement | null>(null);
  const [band, setBand] = useState<ChartFrameWidth>('wide');
  useLayoutEffect(() => {
    const host = ref.current;
    if (!host) return;
    const inGridCell = host.parentElement?.classList.contains('ui-chart-grid-cell') ?? false;
    // A grid cell's container query sizes its rail; a page chart's rail tracks its width.
    const sizeLegend = (width: number): void => {
      if (!inGridCell) host.style.setProperty('--numereng-chart-legend-width', legendWidth(width));
    };
    const initial = host.getBoundingClientRect().width;
    sizeLegend(initial);
    setBand(frameWidthBand(initial, inGridCell));
    if (typeof ResizeObserver === 'undefined') return;
    let current: ChartFrameWidth | null = null;
    // Committed inside the frame that resized the shell, so the legend rail and the plot
    // settle in one layout pass instead of resizing again a frame later.
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      sizeLegend(entry.contentRect.width);
      const next = frameWidthBand(entry.contentRect.width, inGridCell);
      if (next === current) return;
      current = next;
      flushSync(() => setBand(next));
    });
    observer.observe(host);
    return () => observer.disconnect();
  }, []);
  return { ref, band };
}

// --------------------------------------------------------------------------- #
// Legend drawer
// --------------------------------------------------------------------------- #

/**
 * Slides the legend rail in and out at the chart body's right edge. The layout snaps (the
 * plot redraws live across the slide); the rail, or on close a copy of it taken before it
 * shrank, moves with the plot's edge while a clip keeps it inside the body. Call
 * `capture` before the state change that closes the rail.
 */
function useLegendDrawer(
  legendRef: RefObject<HTMLElement | null>,
  hidden: boolean,
  enabled: boolean,
): { capture: () => void } {
  const copy = useRef<{ node: HTMLElement; box: DOMRect; scrollTop: number } | null>(null);
  const previous = useRef(hidden);

  useLayoutEffect(() => {
    const was = previous.current;
    previous.current = hidden;
    const captured = copy.current;
    copy.current = null;
    const legend = legendRef.current;
    if (was === hidden || !enabled || !legend || typeof legend.animate !== 'function') return;
    const timing = startLayoutSlide();
    if (!timing) return;
    const options: KeyframeAnimationOptions = { ...timing, fill: 'forwards' };

    if (!hidden) {
      const width = legend.getBoundingClientRect().width;
      slideAnimate(
        legend,
        [
          { transform: `translateX(${width}px)`, clipPath: `inset(0 ${width}px 0 0)` },
          { transform: 'translateX(0)', clipPath: 'inset(0)' },
        ],
        timing,
      );
      return;
    }
    const body = legend.parentElement;
    if (!captured || !body) return;
    const { node, box, scrollTop } = captured;
    const origin = body.getBoundingClientRect();
    // Spanning the whole grid makes the body's box the copy's containing block.
    Object.assign(node.style, {
      position: 'absolute',
      gridArea: '1 / 1 / -1 / -1',
      left: `${box.left - origin.left}px`,
      top: `${box.top - origin.top}px`,
      width: `${box.width}px`,
      height: `${box.height}px`,
      margin: '0',
      pointerEvents: 'none',
    });
    node.setAttribute('aria-hidden', 'true');
    node.inert = true;
    body.append(node);
    const content = node.querySelector('.legend-content');
    if (content) content.scrollTop = scrollTop;
    const out = slideAnimate(
      node,
      [
        { transform: 'translateX(0)', clipPath: 'inset(0)' },
        { transform: `translateX(${box.width}px)`, clipPath: `inset(0 ${box.width}px 0 0)` },
      ],
      options,
    );
    const remove = () => node.remove();
    out.onfinish = remove;
    out.oncancel = remove;
  }, [hidden, enabled, legendRef]);

  return {
    capture: () => {
      const legend = legendRef.current;
      if (!enabled || !legend || hidden) return;
      copy.current = {
        node: legend.cloneNode(true) as HTMLElement,
        box: legend.getBoundingClientRect(),
        scrollTop: legend.querySelector('.legend-content')?.scrollTop ?? 0,
      };
    },
  };
}

/** How long a relocated legend takes to fade in at its new place. */
const LEGEND_RELOCATE_MS = 120;

/**
 * Crossing the narrow width moves the legend between the rail and the plot's foot, the one
 * place a resize changes layout rather than size. Sliding it there would be motion the
 * user did not ask for, so it lands at its new place and fades in quickly instead.
 */
function useLegendRelocateFade(legendRef: RefObject<HTMLElement | null>, stacked: boolean): void {
  const previous = useRef(stacked);
  useLayoutEffect(() => {
    const was = previous.current;
    previous.current = stacked;
    const legend = legendRef.current;
    if (was === stacked || !legend || typeof legend.animate !== 'function') return;
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
    legend.animate([{ opacity: 0 }, { opacity: 1 }], {
      duration: LEGEND_RELOCATE_MS,
      easing: 'ease-out',
    });
  }, [stacked, legendRef]);
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function TimeSeriesChart({
  title,
  headingLevel = 3,
  titleAccessory,
  className = '',
  children,
  headerRight,
  legend,
  collapsibleLegend = true,
  footer,
  controls,
  aspectRatio = NUMERENG_CHART_ASPECT_RATIO,
}: TimeSeriesChartProps) {
  const [legendCollapsed, setLegendCollapsed] = useState(false);
  const frame = useFrameWidth();
  const canCollapse = Boolean(legend) && collapsibleLegend;
  const legendHidden = canCollapse && legendCollapsed;
  const legendRef = useRef<HTMLElement>(null);
  // A stacked (narrow) legend opens downward, so only the rail beside the plot slides.
  const drawer = useLegendDrawer(legendRef, legendHidden, frame.band !== 'narrow');
  useLegendRelocateFade(legendRef, frame.band === 'narrow');
  const legendToggle = canCollapse ? (
    <LegendCollapseButton
      inline
      className="is-corner"
      collapsed={legendCollapsed}
      onToggle={() => {
        drawer.capture();
        setLegendCollapsed((value) => !value);
      }}
    />
  ) : null;
  return (
    <div
      ref={frame.ref}
      className={`chart-container-shell ${className}`.trim()}
      data-frame-width={frame.band}
      style={{ '--numereng-chart-aspect': `${aspectRatio} / 1` } as CSSProperties}
    >
      <ChartFrame
        headingLevel={headingLevel}
        title={title ? <span className="chart-title">{title}</span> : undefined}
        titleAccessory={titleAccessory}
        actions={headerRight ? <div className="header-right">{headerRight}</div> : undefined}
        footer={footer}
        className="chart-container"
        bodyClassName="chart-panel-body"
      >
        <div className="chart-body" data-legend-collapsed={canCollapse && legendCollapsed}>
          <div className="chart-wrapper">
            {controls ? (
              <div className="chart-stack">
                <div className="chart-stack-main">{children}</div>
                {controls}
              </div>
            ) : (
              children
            )}
          </div>
          {legend ? (
            <aside
              ref={legendRef}
              className={legendHidden ? 'chart-legend is-collapsed' : 'chart-legend'}
              aria-hidden={legendHidden || undefined}
              inert={legendHidden || undefined}
            >
              <div className="legend-content">{legend}</div>
            </aside>
          ) : null}
          {legendToggle}
        </div>
      </ChartFrame>
    </div>
  );
}
