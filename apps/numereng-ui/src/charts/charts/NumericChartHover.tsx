/** Small DOM/SVG interaction layer; cursor motion never rebuilds the GPU data or axes. */
import {
  type PointerEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import { containTooltipAtCursor } from '../core/tooltip';
import type { ChartState, NumericChartProps } from './NumericChart';
import type { NumericHoverHit, NumericHoverIndex } from './numericHoverIndex';
import { numericHoverMotion } from './numericHoverMotion';

export interface NumericChartHoverProps<T extends object> {
  context: ChartState<T>;
  index: NumericHoverIndex<T>;
  inset: { top: number; left: number };
  scatter: boolean;
  tooltip: false | ((context: ChartState<T>, hit: NumericHoverHit<T>) => ReactNode);
  marks: NumericChartProps<T>['marks'];
  belowMarks: NumericChartProps<T>['belowMarks'];
}

export function NumericChartHover<T extends object>({
  context,
  index,
  inset,
  scatter,
  tooltip,
  marks,
  belowMarks,
}: NumericChartHoverProps<T>) {
  const [selection, setSelection] = useState<NumericHoverHit<T> | null>(null);
  const [visible, setVisible] = useState(false);
  const selected = useRef<NumericHoverHit<T> | null>(null);
  const layer = useRef<HTMLDivElement>(null);
  const guides = useRef<SVGGElement>(null);
  const vertical = useRef<SVGLineElement>(null);
  const horizontal = useRef<SVGLineElement>(null);
  const dots = useRef(new Map<number, SVGGElement>());
  const box = useRef<HTMLDivElement>(null);
  const boxSize = useRef<[number, number]>([0, 0]);
  const pointer = useRef({ x: 0, y: 0, localX: 0, localY: 0 });
  const active = useRef(false);
  const appearing = useRef(true);
  const pending = useRef(0);
  const motion = useMemo(numericHoverMotion, []);

  const hide = useCallback(() => {
    if (active.current) setVisible(false);
    active.current = false;
    appearing.current = true;
    cancelAnimationFrame(pending.current);
    pending.current = 0;
    if (guides.current) guides.current.dataset.visible = 'false';
    if (box.current) box.current.dataset.visible = 'false';
    motion.reset();
  }, [motion]);

  const placeTooltip = useCallback(
    (instant: boolean, measure = false) => {
      const element = box.current;
      if (!element || !active.current) return;
      if (measure) boxSize.current = [element.offsetWidth, element.offsetHeight];
      const viewport = window.visualViewport;
      const offsetX = viewport?.offsetLeft ?? 0,
        offsetY = viewport?.offsetTop ?? 0;
      const [x, y] = containTooltipAtCursor(
        [pointer.current.x - offsetX, pointer.current.y - offsetY],
        boxSize.current,
        [viewport?.width ?? window.innerWidth, viewport?.height ?? window.innerHeight],
      );
      motion.move(element, x + offsetX, y + offsetY, instant);
      element.dataset.visible = 'true';
    },
    [motion],
  );

  const paintSelection = useCallback(
    (hit: NumericHoverHit<T>, instant: boolean) => {
      if (!active.current) return;
      motion.move(vertical.current, hit.x, 0, instant);
      if (scatter) motion.move(horizontal.current, 0, hit.y, instant);
      for (const point of hit.points)
        motion.move(dots.current.get(point.series) ?? null, point.x, point.y, instant);
      if (guides.current) guides.current.dataset.visible = 'true';
    },
    [motion, scatter],
  );

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    pointer.current.x = event.clientX;
    pointer.current.y = event.clientY;
    if (pending.current) return;
    pending.current = requestAnimationFrame(() => {
      pending.current = 0;
      const rect = layer.current?.getBoundingClientRect();
      if (!rect) return;
      const mx = pointer.current.x - rect.left - inset.left;
      const my = pointer.current.y - rect.top - inset.top;
      if (mx < 0 || my < 0 || mx > context.width || my > context.height) {
        hide();
        return;
      }
      const hit = index.find(mx, my);
      if (!hit) {
        hide();
        return;
      }
      pointer.current.localX = mx + inset.left;
      pointer.current.localY = my + inset.top;
      const first = !active.current;
      active.current = true;
      if (first) setVisible(true);
      appearing.current = first;
      if (hit !== selected.current) {
        selected.current = hit;
        setSelection(hit);
      } else {
        paintSelection(hit, first);
        placeTooltip(first);
        appearing.current = false;
      }
    });
  };

  useLayoutEffect(() => {
    hide();
    selected.current = null;
    setSelection(null);
    return hide;
  }, [index, hide]);

  useLayoutEffect(() => {
    if (!selection) return;
    paintSelection(selection, appearing.current);
    placeTooltip(appearing.current, true);
    appearing.current = false;
  }, [selection, paintSelection, placeTooltip]);

  const hasTooltip = selection !== null && tooltip !== false;
  useLayoutEffect(() => {
    if (!hasTooltip || !box.current) return;
    const observer = new ResizeObserver(() => placeTooltip(false, true));
    observer.observe(box.current);
    return () => observer.disconnect();
  }, [hasTooltip, placeTooltip]);

  useEffect(() => {
    // Never leave a detached tooltip behind when its chart scrolls or resizes.
    window.addEventListener('scroll', hide, true);
    window.addEventListener('resize', hide);
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    preference.addEventListener('change', hide);
    return () => {
      window.removeEventListener('scroll', hide, true);
      window.removeEventListener('resize', hide);
      preference.removeEventListener('change', hide);
      hide();
    };
  }, [hide]);

  const hoverContext: ChartState<T> = {
    ...context,
    ...(selection
      ? { tooltip: { data: selection.row, x: pointer.current.localX, y: pointer.current.localY } }
      : {}),
  };
  return (
    <div
      ref={layer}
      className="nui-numeric-interaction"
      onPointerMove={onPointerMove}
      onPointerLeave={hide}
      onPointerCancel={hide}
    >
      <svg className="nui-numeric-overlay" width="100%" height="100%" aria-hidden="true">
        <g transform={`translate(${inset.left},${inset.top})`}>
          {belowMarks?.({ context: visible ? hoverContext : context })}
          {marks?.({ context: visible ? hoverContext : context })}
          <g ref={guides} className="nui-numeric-highlights" data-visible="false">
            <line
              ref={vertical}
              className="nui-numeric-crosshair"
              x1={0}
              y1={0}
              x2={0}
              y2={context.height}
            />
            {scatter && (
              <line
                ref={horizontal}
                className="nui-numeric-crosshair"
                x1={0}
                y1={0}
                x2={context.width}
                y2={0}
              />
            )}
            {selection?.points.map((point) => (
              <g
                key={point.series}
                ref={(element) => {
                  if (element) dots.current.set(point.series, element);
                  else dots.current.delete(point.series);
                }}
                className="nui-numeric-hover-dot"
                style={{ color: point.color, opacity: point.opacity }}
              >
                <circle r={7} fill="currentColor" opacity={0.2} />
                <circle
                  r={4}
                  fill="currentColor"
                  stroke="var(--numereng-chart-surface)"
                  strokeWidth={1.5}
                />
              </g>
            ))}
          </g>
        </g>
      </svg>
      {selection &&
        tooltip !== false &&
        createPortal(
          <div ref={box} className="nui-numeric-tooltip" role="tooltip" data-visible="false">
            {tooltip(hoverContext, selection)}
          </div>,
          document.body,
        )}
    </div>
  );
}
