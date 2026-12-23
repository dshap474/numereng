/**
 * Sole ChartGPU lifecycle owner for the WebGPU charts: create on mount against the shared GPU
 * device, setOption on change, resize through a ResizeObserver (redrawn every frame while a
 * layout slide runs, on a canvas sized once per slide, so the chart resizes with the slide
 * without flashing), recreate after a device loss, dispose on unmount. Sizing matches
 * NumerengChart: the qf aspect ratio when `height` is undefined, else `height`. DOM overlays (legend, tooltip, crosshair) are children.
 *
 * USAGE:
 *   <NumerengGpuChart option={option} ariaLabel="Liquidity" onPointerMove={hover}>
 *     <Legend />
 *   </NumerengGpuChart>
 */

// --------------------------------------------------------------------------- #
// Imports and types
// --------------------------------------------------------------------------- #

import { ChartGPU, type ChartGPUInstance, type ChartGPUOptions } from '@chartgpu/chartgpu';
import {
  type CSSProperties,
  type KeyboardEventHandler,
  type MouseEventHandler,
  type PointerEventHandler,
  type ReactNode,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';
import { flushSync } from 'react-dom';

import { layoutSlideProgress, layoutSlideReflowSpan } from '../../lib/use-width-slide';
import { ChartState } from '../components/ChartState';
import { NUMERENG_CHART_ASPECT_RATIO } from './geometry';
import {
  acquireNumerengGpuContext,
  type NumerengGpuContext,
  queueNumerengGpuCreate,
  releaseNumerengGpuContext,
} from './gpu';

import '../theme/numereng-charts.css';

export type NumerengGpuChartOption = ChartGPUOptions;
/** `data-numereng-gpu-state` also reads `created` between instance creation and the first frame. */
export type NumerengGpuChartStatus = 'pending' | 'ready' | 'unsupported' | 'failed';

export interface NumerengGpuChartProps {
  option: NumerengGpuChartOption;
  ariaLabel: string;
  height?: number | string | undefined;
  width?: number | string | undefined;
  className?: string | undefined;
  style?: CSSProperties | undefined;
  interactive?: boolean | undefined;
  onKeyDown?: KeyboardEventHandler<HTMLDivElement> | undefined;
  onPointerMove?: PointerEventHandler<HTMLDivElement> | undefined;
  onPointerLeave?: PointerEventHandler<HTMLDivElement> | undefined;
  onClick?: MouseEventHandler<HTMLDivElement> | undefined;
  /** Called with the canvas host's CSS size on mount and after every resize. */
  onResize?: ((width: number, height: number) => void) | undefined;
  /** DOM overlays drawn above the canvas: legend, tooltip, crosshair. */
  children?: ReactNode;
}

export const NUMERENG_GPU_UNAVAILABLE_MESSAGE = 'WebGPU is unavailable in this browser.';

/** Device-loss recreations before the chart stays on its error state. */
const MAX_DEVICE_RECOVERIES = 3;

// --------------------------------------------------------------------------- #
// Resize
// --------------------------------------------------------------------------- #

/**
 * Applies a change and redraws in the same task. ChartGPU otherwise draws on the next
 * animation frame, so a resize (which clears the canvas) would paint one blank frame.
 */
function drawNow(instance: ChartGPUInstance, change: () => void): void {
  withExternalRender(instance, change);
  withExternalRender(instance, () => instance.renderFrame());
}

/** Runs `change` with ChartGPU's own frame loop paused, so nothing draws behind it. */
function withExternalRender(instance: ChartGPUInstance, change: () => void): void {
  const mode = instance.getRenderMode();
  if (mode !== 'external') instance.setRenderMode('external');
  change();
  if (mode !== 'external') instance.setRenderMode(mode);
}

/** Canvas pixels to the right of and below the plot's drawn size, kept empty during a slide. */
interface CanvasSlack {
  readonly x: number;
  readonly y: number;
}

const NO_SLACK: CanvasSlack = { x: 0, y: 0 };

/** Spare canvas beyond a reflowing slide's span, for the legend rail narrowing as it goes. */
const SLIDE_ROOM_PX = 16;

/** Whether an option pins its plot to the canvas edges with numeric insets. */
function hasPixelGrid(option: ChartGPUOptions): boolean {
  const grid = option.grid;
  return typeof grid?.right === 'number' && typeof grid.bottom === 'number';
}

/**
 * The option drawn on a canvas larger than the chart's current size: the plot's right and
 * bottom insets grow by the slack, so the plot keeps the size the chart has reached.
 */
function withSlack(option: ChartGPUOptions, slack: CanvasSlack): ChartGPUOptions {
  const grid = option.grid;
  if ((slack.x === 0 && slack.y === 0) || !grid || !hasPixelGrid(option)) return option;
  return {
    ...option,
    grid: { ...grid, right: (grid.right ?? 0) + slack.x, bottom: (grid.bottom ?? 0) + slack.y },
  };
}

// --------------------------------------------------------------------------- #
// Font readiness
// --------------------------------------------------------------------------- #

/**
 * Bumps once the page's web fonts finish loading, for memos that measure label text: text
 * measured while a face is loading gets the fallback face's widths.
 */
export function useNumerengFontGeneration(): number {
  const [generation, setGeneration] = useState(0);
  useEffect(() => {
    const fonts = typeof document === 'undefined' ? undefined : document.fonts;
    if (fonts?.status !== 'loading') return;
    let cancelled = false;
    void fonts.ready.then(() => {
      if (!cancelled) setGeneration((value) => value + 1);
    });
    return () => {
      cancelled = true;
    };
  }, []);
  return generation;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function NumerengGpuChart({
  option,
  ariaLabel,
  height,
  width = '100%',
  className = '',
  style,
  interactive = false,
  onKeyDown,
  onPointerMove,
  onPointerLeave,
  onClick,
  onResize,
  children,
}: NumerengGpuChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<ChartGPUInstance | null>(null);
  /** Set by every option draw, so a resize knows whether its new option already drew. */
  const optionDrawsRef = useRef(0);
  const optionRef = useRef(option);
  /** The slack a slide leaves on the canvas, and the option and slack last drawn. */
  const slackRef = useRef<CanvasSlack>(NO_SLACK);
  const appliedRef = useRef<{ option: ChartGPUOptions; slack: CanvasSlack } | null>(null);
  const onResizeRef = useRef(onResize);
  const recoveriesRef = useRef(0);
  const [status, setStatus] = useState<NumerengGpuChartStatus>('pending');
  const [generation, setGeneration] = useState(0);

  optionRef.current = option;
  onResizeRef.current = onResize;

  // biome-ignore lint/correctness/useExhaustiveDependencies: the generation recreates the instance after a retry or a device loss.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let cancelled = false;
    let instance: ChartGPUInstance | null = null;
    setStatus('pending');
    void (async () => {
      const context = await acquireNumerengGpuContext();
      if (cancelled) return;
      if (!context) {
        setStatus('unsupported');
        return;
      }
      // Charts mounting together create in turn, a task's budget at a time.
      await queueNumerengGpuCreate(async () => {
        if (!cancelled) await create(context);
      });
    })();
    async function create(context: NumerengGpuContext): Promise<void> {
      if (!host) return;
      try {
        const created = await ChartGPU.create(host, optionRef.current, context);
        if (cancelled) {
          created.dispose();
          return;
        }
        instance = created;
        instanceRef.current = created;
        // Apply anything that changed while the instance was being created.
        const slack = slackRef.current;
        if (created.options !== optionRef.current || slack !== NO_SLACK) {
          created.setOption(withSlack(optionRef.current, slack));
        }
        appliedRef.current = { option: optionRef.current, slack };
        // Draw the first frame now rather than on ChartGPU's next frame.
        drawNow(created, () => {});
        created.on('deviceLost', () => {
          releaseNumerengGpuContext(context);
          instanceRef.current = null;
          if (cancelled) return;
          recoveriesRef.current += 1;
          if (recoveriesRef.current > MAX_DEVICE_RECOVERIES) setStatus('failed');
          else setGeneration((value) => value + 1);
        });
        // `created` marks the instance for measurement before React re-renders; `ready`
        // follows once the first frame ChartGPU scheduled has been painted.
        if (wrapperRef.current) wrapperRef.current.dataset.qfGpuState = 'created';
        requestAnimationFrame(() => {
          if (!cancelled) setStatus('ready');
        });
      } catch {
        if (!cancelled) setStatus('failed');
      }
    }
    return () => {
      cancelled = true;
      if (instance && !instance.disposed) instance.dispose();
      if (instanceRef.current === instance) instanceRef.current = null;
    };
  }, [generation]);

  useEffect(() => {
    const instance = instanceRef.current;
    const applied = appliedRef.current;
    const slack = slackRef.current;
    if (!instance || instance.disposed) return;
    if (applied?.option === option && applied.slack === slack) return;
    optionDrawsRef.current += 1;
    appliedRef.current = { option, slack };
    drawNow(instance, () => instance.setOption(withSlack(option, slack)));
  }, [option]);

  useLayoutEffect(() => {
    const wrapper = wrapperRef.current;
    const host = hostRef.current;
    if (!wrapper || !host) return;
    let shown: readonly [number, number] | null = null;
    let frame = 0;

    // Draws the chart at one size: overlays and the option follow from `onResize` (whose
    // option draw is the frame's only draw). `resize` reallocates the canvas first; a slide
    // leaves the canvas alone and moves the plot's far edges inside it instead.
    const draw = (width: number, height: number, slack: CanvasSlack | null): void => {
      shown = [width, height];
      slackRef.current = slack ?? NO_SLACK;
      const instance = instanceRef.current;
      const live = instance && !instance.disposed ? instance : null;
      if (live && !slack) withExternalRender(live, () => live.resize());
      const before = optionDrawsRef.current;
      const onResize = onResizeRef.current;
      if (onResize) flushSync(() => onResize(width, height));
      if (!live || optionDrawsRef.current !== before) return;
      const applied = appliedRef.current;
      const option = optionRef.current;
      const current = slackRef.current;
      if (applied?.option === option && applied.slack === current) {
        drawNow(live, () => {});
        return;
      }
      appliedRef.current = { option, slack: current };
      drawNow(live, () => live.setOption(withSlack(option, current)));
    };
    /** The canvas size a slide holds (the host's inline size), or null when it fits the box. */
    let held: readonly [number, number] | null = null;
    const settle = (): void => {
      cancelAnimationFrame(frame);
      frame = 0;
      held = null;
      host.style.width = '';
      host.style.height = '';
      host.style.clipPath = '';
    };
    /** Holds the canvas at a size (reallocating only to grow it) and returns it. */
    const hold = (width: number, height: number): readonly [number, number] => {
      if (held && held[0] >= width && held[1] >= height) return held;
      held = [Math.max(width, held?.[0] ?? 0), Math.max(height, held?.[1] ?? 0)];
      host.style.width = `${held[0]}px`;
      host.style.height = `${held[1]}px`;
      const instance = instanceRef.current;
      if (instance && !instance.disposed) withExternalRender(instance, () => instance.resize());
      return held;
    };
    /** Draws at a size inside the held canvas, clipped to it. */
    const drawHeld = (width: number, height: number, canvas: readonly [number, number]): void => {
      const slack = { x: canvas[0] - width, y: canvas[1] - height };
      host.style.clipPath = `inset(0 ${slack.x}px ${slack.y}px 0)`;
      draw(width, height, slack);
    };

    // The wrapper holds the layout's size. ResizeObserver runs after layout and before paint,
    // so the chart is redrawn inside the frame that changed it and never shows a blank frame.
    // During a layout slide the chart is redrawn every frame at the size the slide has
    // reached: lines stay crisp, labels true size. Resizing a WebGPU canvas every frame can
    // composite a frame of the old drawing stretched into the new box, which flashes the
    // series, so a slide sizes the canvas once, with room for the whole slide, and moves the
    // plot's right and bottom edges inside it, clipped to the drawn size. A chart that shrank
    // keeps the larger canvas until it outgrows it, so no shrink ever reallocates it.
    const observer = new ResizeObserver(() => {
      const width = wrapper.clientWidth;
      const height = wrapper.clientHeight;
      const from = shown;
      cancelAnimationFrame(frame);
      frame = 0;
      const pixelGrid = hasPixelGrid(optionRef.current);
      const sliding = from !== null && layoutSlideProgress() !== null && pixelGrid;

      // The page reflows every frame of this slide: draw at the size it has reached, on a
      // canvas grown once, at the slide's first frame, by the whole distance it can move.
      // A canvas already as large as the new size is kept: the chart draws inside it.
      const kept = held ?? (pixelGrid ? from : null);
      const fits = kept !== null && kept[0] >= width && kept[1] >= height;
      const span = sliding ? layoutSlideReflowSpan() : null;
      if (span !== null) {
        const room = span + SLIDE_ROOM_PX;
        const canvas =
          fits && kept
            ? hold(kept[0], kept[1])
            : hold(width + room, Math.ceil(height * (1 + room / width)));
        drawHeld(width, height, canvas);
        return;
      }
      if (!sliding || !from) {
        if (held && fits) {
          drawHeld(width, height, held);
          return;
        }
        settle();
        draw(width, height, null);
        return;
      }

      // The layout snapped: draw the in-between sizes on the slide's clock, so the redrawn
      // chart and the motion beside it show the same point of the slide on every frame.
      const canvas = hold(Math.max(from[0], width), Math.max(from[1], height));
      const step = (now?: number): void => {
        const eased = layoutSlideProgress(now);
        if (eased === null) {
          frame = 0;
          drawHeld(width, height, canvas);
          return;
        }
        const w = Math.round(from[0] + (width - from[0]) * eased);
        const h = Math.round(from[1] + (height - from[1]) * eased);
        drawHeld(w, h, canvas);
        frame = requestAnimationFrame(step);
      };
      step();
    });
    // Overlays (axis labels, ticks) learn the size before the first paint, so a new chart
    // never shows a frame of them laid out for a zero-size plot; the observer's first
    // delivery then draws the chart at that same size.
    const width = wrapper.clientWidth;
    const height = wrapper.clientHeight;
    if (width > 0 && height > 0) onResizeRef.current?.(width, height);
    observer.observe(wrapper);
    return () => {
      observer.disconnect();
      settle();
    };
  }, []);

  const sizing: CSSProperties = {
    width,
    ...(height == null ? { aspectRatio: `${NUMERENG_CHART_ASPECT_RATIO} / 1` } : { height }),
    ...style,
  };
  if (status === 'unsupported') {
    return (
      <div className={`numereng-chart ${className}`.trim()} style={sizing}>
        <ChartState status="error" message={NUMERENG_GPU_UNAVAILABLE_MESSAGE} />
      </div>
    );
  }
  return (
    // biome-ignore lint/a11y/useAriaPropsSupportedByRole: runtime roles are img or button and both support an accessible name.
    <div
      ref={wrapperRef}
      className={`numereng-chart numereng-gpu-chart ${className}`.trim()}
      style={sizing}
      role={interactive ? 'button' : 'img'}
      aria-label={ariaLabel}
      tabIndex={interactive ? 0 : undefined}
      onKeyDown={interactive ? onKeyDown : undefined}
      onPointerMove={onPointerMove}
      onPointerLeave={onPointerLeave}
      onClick={onClick}
      data-chart-engine="numereng-charts-gpu"
      data-numereng-gpu-state={status}
    >
      <div ref={hostRef} className="numereng-chart-canvas" aria-hidden="true" />
      {children}
      {status === 'failed' ? (
        <div className="numereng-chart-error" role="alert">
          <span>Chart failed to render</span>
          <button
            type="button"
            onClick={(event) => {
              event.stopPropagation();
              recoveriesRef.current = 0;
              setGeneration((value) => value + 1);
            }}
          >
            Retry
          </button>
        </div>
      ) : null}
    </div>
  );
}
