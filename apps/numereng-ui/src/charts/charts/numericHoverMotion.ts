/** LayerChart-like spring following, applied only to overlay transforms. */
interface Position {
  x: number;
  y: number;
  vx: number;
  vy: number;
  tx: number;
  ty: number;
}

export interface NumericHoverMotion {
  move: (element: HTMLElement | SVGElement | null, x: number, y: number, instant?: boolean) => void;
  reset: () => void;
}

export function numericHoverMotion(): NumericHoverMotion {
  const positions = new Map<HTMLElement | SVGElement, Position>();
  const preference =
    typeof window === 'undefined' ? null : window.matchMedia('(prefers-reduced-motion: reduce)');
  let frame = 0,
    previous = 0;
  const reduced = () => preference?.matches ?? false;
  const paint = (element: HTMLElement | SVGElement, p: Position) => {
    element.style.transform = `translate3d(${p.x}px, ${p.y}px, 0)`;
  };
  const tick = (time: number) => {
    frame = 0;
    const dt = Math.min(2, Math.max(0.01, (time - previous) / (1000 / 60)));
    previous = time;
    const steps = Math.ceil(dt),
      step = dt / steps;
    let moving = false;
    const instant = reduced();
    for (const [element, p] of positions) {
      if (!element.isConnected) {
        positions.delete(element);
        continue;
      }
      if (p.x === p.tx && p.y === p.ty && p.vx === 0 && p.vy === 0) continue;
      // Svelte Spring's default stiffness/damping, subdivided for long frames.
      for (let i = 0; i < steps; i++) {
        p.vx += (0.15 * (p.tx - p.x) - 0.8 * p.vx) * step;
        p.vy += (0.15 * (p.ty - p.y) - 0.8 * p.vy) * step;
        p.x += p.vx * step;
        p.y += p.vy * step;
      }
      if (
        instant ||
        Math.abs(p.tx - p.x) + Math.abs(p.ty - p.y) + Math.abs(p.vx) + Math.abs(p.vy) < 0.02
      ) {
        p.x = p.tx;
        p.y = p.ty;
        p.vx = 0;
        p.vy = 0;
      } else moving = true;
      paint(element, p);
    }
    if (moving) frame = requestAnimationFrame(tick);
  };
  return {
    move(element, x, y, instant = false) {
      if (!element) return;
      let p = positions.get(element);
      if (!p) {
        p = { x, y, tx: x, ty: y, vx: 0, vy: 0 };
        positions.set(element, p);
        paint(element, p);
      }
      if (p.tx === x && p.ty === y && p.x === x && p.y === y && p.vx === 0 && p.vy === 0) return;
      p.tx = x;
      p.ty = y;
      if (instant || reduced()) {
        p.x = x;
        p.y = y;
        p.vx = 0;
        p.vy = 0;
        paint(element, p);
      }
      if (!frame) {
        previous = performance.now();
        frame = requestAnimationFrame(tick);
      }
    },
    reset() {
      cancelAnimationFrame(frame);
      frame = 0;
      positions.clear();
    },
  };
}
