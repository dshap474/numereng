/**
 * Slides a panel's open, close and resize. The panel's own width snaps to its final state
 * and the panel glides home on a transform; the page it pushes starts where it was drawn and
 * its edge facing the panel slides home, the page reflowing each frame so content anchored
 * to its far edge stays put while charts redraw live at the width reached. Panels on either
 * edge of their row slide the same way. Off under prefers-reduced-motion.
 *
 * USAGE:
 *   const ref = useRef<HTMLElement>(null);
 *   useWidthSlide(ref, `${collapsed}:${narrow}`);                 // panel slides in from its edge
 *   useWidthSlide(ref, collapsed, { side: 'start', reveal: 'clip' }); // panel stays put, unclips
 *   const eased = layoutSlideProgress(frameTime); // eased 0..1 while a slide runs, else null
 *   const timing = startLayoutSlide();             // drive your own slide on the shared clock
 *   const span = layoutSlideReflowSpan();          // px the page reflows by in this slide, or null
 *   slideAnimate(element, keyframes, timing);      // an animation that starts with the slide
 */

// --------------------------------------------------------------------------- #
// Imports and types
// --------------------------------------------------------------------------- #

import { type RefObject, useLayoutEffect, useRef } from 'react';

export interface WidthSlideOptions {
  /** Which edge of its row the panel sits on; it pushes the siblings on its page side. */
  side?: 'start' | 'end';
  /** How an opening panel appears: sliding out from its edge, or unclipping in place. */
  reveal?: 'slide' | 'clip';
}

/** Matches the chart toggles and --duration-slide. */
const DURATION_MS = 160;
/** --ease-out. */
const EASING = 'cubic-bezier(0.16, 1, 0.3, 1)';
/** --ease-out control points, for motion drawn frame by frame in step with the slide. */
const EASE_POINTS = [0.16, 1, 0.3, 1] as const;

// --------------------------------------------------------------------------- #
// Slide clock
// --------------------------------------------------------------------------- #

/**
 * When the running slide started, on the clock rAF timestamps and Web Animations share
 * (the document timeline itself only advances on frames, so it can be stale after idling);
 * every part of a slide counts from it.
 */
let slideStartedAt = Number.NEGATIVE_INFINITY;

/** The current frame's time, on the clock rAF timestamps and Web Animations share. */
function frameTime(): number {
  const time = typeof document === 'undefined' ? null : document.timeline?.currentTime;
  return typeof time === 'number' ? time : performance.now();
}

/** How far the running slide moves the page's layout, when it reflows the page each frame. */
let slideReflowSpan: number | null = null;

/**
 * Starts the shared slide clock for motion a caller animates itself (so charts beside it
 * redraw live) and returns the slide's timing, or null under prefers-reduced-motion. A slide
 * that reflows the page each frame passes how far it moves an edge (`reflowSpan`); without
 * it the layout snaps and charts draw the in-between widths themselves.
 */
export function startLayoutSlide(reflowSpan?: number): KeyframeAnimationOptions | null {
  if (prefersReducedMotion()) return null;
  slideStartedAt = performance.now();
  slideReflowSpan = reflowSpan ?? null;
  return { duration: DURATION_MS, easing: EASING };
}

/** While a slide reflows the page each frame, how far it moves an edge in all; else null. */
export function layoutSlideReflowSpan(): number | null {
  return layoutSlideProgress() === null ? null : slideReflowSpan;
}

/**
 * The running slide's eased progress (0..1) at a frame time (a rAF timestamp), or null
 * once it has ended. Motion drawn frame by frame reads this to stay on the slide's frames.
 */
export function layoutSlideProgress(time: number = frameTime()): number | null {
  const elapsed = (time - slideStartedAt) / DURATION_MS;
  return elapsed >= 1 ? null : layoutSlideEase(elapsed);
}

/**
 * Starts an animation at the slide's start time rather than the next frame, so compositor
 * motion and canvases redrawn per frame show the same progress on every frame.
 */
export function slideAnimate(
  element: Element,
  keyframes: Keyframe[],
  options: KeyframeAnimationOptions,
): Animation {
  // A frame can be timed just before the click that started the slide; holding the first
  // keyframe until the start keeps that frame on the starting pose rather than the end.
  const fill = options.fill === 'forwards' || options.fill === 'both' ? 'both' : 'backwards';
  const animation = element.animate(keyframes, { ...options, fill });
  if (Number.isFinite(slideStartedAt)) animation.startTime = slideStartedAt;
  return animation;
}

/** One coordinate of the easing curve at curve parameter `s`. */
function bezier(s: number, a: number, b: number): number {
  return 3 * (1 - s) ** 2 * s * a + 3 * (1 - s) * s ** 2 * b + s ** 3;
}

/** The slide's eased progress (0..1) once `time` (0..1) of its duration has passed. */
function layoutSlideEase(time: number): number {
  const [x1, y1, x2, y2] = EASE_POINTS;
  if (time <= 0) return 0;
  if (time >= 1) return 1;
  let low = 0;
  let high = 1;
  for (let step = 0; step < 24; step += 1) {
    const middle = (low + high) / 2;
    if (bezier(middle, x1, x2) < time) low = middle;
    else high = middle;
  }
  return bezier((low + high) / 2, y1, y2);
}

// --------------------------------------------------------------------------- #
// Closing fill
// --------------------------------------------------------------------------- #

/**
 * A closing panel has already shrunk when the slide starts, and the page beside it starts
 * where it was drawn, so the space between would show bare. A plain copy of the panel's
 * surface fills that space, and its outer edge, carrying the panel's border, slides home
 * with the page. A panel with a z-index keeps the strip just beneath it, so the strip slides
 * under the panel and can never cover the icons the panel keeps; otherwise a clip trims the
 * part of the strip that has passed the panel's new edge.
 */
function fillClosingSpace(
  panel: HTMLElement,
  previous: number,
  width: number,
  side: 'start' | 'end',
  timing: KeyframeAnimationOptions,
): void {
  const box = panel.getBoundingClientRect();
  const style = getComputedStyle(panel);
  const closed = previous - width;
  const left = side === 'start' ? box.right : box.left - closed;
  const zIndex = Number.parseInt(style.zIndex, 10);
  const under = !Number.isNaN(zIndex);
  const border = side === 'start' ? 'borderRight' : 'borderLeft';
  const fill = document.createElement('div');
  Object.assign(fill.style, {
    position: 'fixed',
    boxSizing: 'border-box',
    top: `${box.top}px`,
    left: `${left}px`,
    width: `${closed}px`,
    height: `${box.height}px`,
    background: style.backgroundColor,
    [border]: style[border],
    pointerEvents: 'none',
    zIndex: String(under ? zIndex - 1 : 1),
  });
  // Beside the panel it shares the panel's stacking context, so the z-index orders the two.
  if (under) panel.before(fill);
  else document.body.append(fill);
  // A transformed ancestor would anchor `fixed` to itself; correct for any offset.
  const placed = fill.getBoundingClientRect();
  fill.style.top = `${2 * box.top - placed.top}px`;
  fill.style.left = `${2 * left - placed.left}px`;

  const toward = side === 'start' ? -closed : closed;
  const options: KeyframeAnimationOptions = { ...timing, fill: 'forwards' };
  const slide = slideAnimate(
    fill,
    [{ transform: 'translateX(0)' }, { transform: `translateX(${toward}px)` }],
    options,
  );
  if (!under) {
    const trimmed = side === 'start' ? `inset(0 0 0 ${closed}px)` : `inset(0 ${closed}px 0 0)`;
    slideAnimate(fill, [{ clipPath: 'inset(0)' }, { clipPath: trimmed }], options);
  }
  const remove = () => fill.remove();
  slide.onfinish = remove;
  slide.oncancel = remove;
}

// --------------------------------------------------------------------------- #
// Hook
// --------------------------------------------------------------------------- #

/** How fast a word fades in once the edge has passed it. */
const WORD_FADE_MS = 60;

/** Milliseconds into the slide when the eased edge has covered `fraction` of its travel. */
function timeToReach(fraction: number): number {
  const [x1, y1, x2, y2] = EASE_POINTS;
  for (let step = 0; step <= 100; step += 1) {
    const s = step / 100;
    if (bezier(s, y1, y2) >= fraction) return bezier(s, x1, x2) * DURATION_MS;
  }
  return DURATION_MS;
}

/**
 * Text the clip uncovers stays hidden until the sweeping edge has passed all of it, then
 * shows at once, so each word lands whole in step with the edge instead of being wiped in
 * ("Strate…" then "Strategies"). Elements inside the old edge (the icon column) never fade.
 */
function revealWordsWithEdge(
  panel: HTMLElement,
  from: number,
  to: number,
  side: 'start' | 'end',
): void {
  const box = panel.getBoundingClientRect();
  const travel = Math.abs(to - from);
  // How far past the old edge an element reaches, measured in the direction the edge moves.
  const reach = (rect: DOMRect): number =>
    side === 'start' ? rect.right - (box.left + from) : box.right - from - rect.left;
  const inset = (rect: DOMRect): number =>
    side === 'start' ? rect.left - (box.left + from) : box.right - from - rect.right;

  const walk = (parent: Element): void => {
    for (const child of parent.children) {
      const rect = child.getBoundingClientRect();
      // A box inside the old edge can still hold overflowing text (the brand's suffix).
      if (rect.width === 0 || reach(rect) <= 1) {
        walk(child);
        continue;
      }
      // A leaf straddling the old edge (the brand's "-quant") is one word: it fades too.
      const leaf = child.children.length === 0;
      if (child instanceof HTMLElement && (inset(rect) >= -1 || leaf)) {
        const delay = timeToReach(Math.min(1, reach(rect) / travel));
        slideAnimate(child, [{ opacity: 0 }, { opacity: 1 }], {
          duration: WORD_FADE_MS,
          delay,
          easing: 'ease-out',
          fill: 'backwards',
        });
      } else {
        walk(child);
      }
    }
  };
  walk(panel);
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

/** The shown siblings on the page side of the panel: after a start panel, before an end one. */
function pushedSiblings(panel: HTMLElement, side: 'start' | 'end'): HTMLElement[] {
  const toward =
    side === 'start' ? Node.DOCUMENT_POSITION_FOLLOWING : Node.DOCUMENT_POSITION_PRECEDING;
  return [...(panel.parentElement?.children ?? [])].filter(
    (sibling): sibling is HTMLElement =>
      sibling !== panel &&
      sibling instanceof HTMLElement &&
      sibling.offsetWidth > 0 &&
      (panel.compareDocumentPosition(sibling) & toward) !== 0,
  );
}

/** Animates the width change `key` causes; the first render and unchanged widths never move. */
export function useWidthSlide(
  ref: RefObject<HTMLElement | null>,
  key: unknown,
  { side = 'start', reveal = 'slide' }: WidthSlideOptions = {},
): void {
  const previousWidth = useRef<number | null>(null);

  // biome-ignore lint/correctness/useExhaustiveDependencies: `key` is the state whose change moved the panel; the ref and options are read fresh.
  useLayoutEffect(() => {
    const panel = ref.current;
    if (!panel) return;
    const width = panel.getBoundingClientRect().width;
    const previous = previousWidth.current;
    previousWidth.current = width;
    if (previous === null || Math.abs(width - previous) < 1) return;
    if (typeof panel.animate !== 'function') return;
    const delta = width - previous;
    const pushed = pushedSiblings(panel, side);
    const timing = startLayoutSlide(pushed.length > 0 ? Math.abs(delta) : undefined);
    if (!timing) return;

    // The page beside the panel moved its facing edge by `delta`; that edge begins where it
    // was drawn. Only that edge moves: the page reflows each frame (a translate would carry
    // content anchored to its far edge, a chart's legend or a header's actions, off and back).
    const edge = side === 'start' ? 'marginLeft' : 'marginRight';
    for (const sibling of pushed) {
      const margin = Number.parseFloat(getComputedStyle(sibling)[edge]) || 0;
      slideAnimate(sibling, [{ [edge]: `${margin - delta}px` }, { [edge]: `${margin}px` }], timing);
    }

    // An opening panel comes out from its edge; a closing one has already handed its space
    // to the siblings above, and a fill covers that space until they arrive.
    if (delta <= 0) {
      fillClosingSpace(panel, previous, width, side, timing);
      return;
    }
    if (reveal === 'clip') {
      const inset = side === 'start' ? `0 ${delta}px 0 0` : `0 0 0 ${delta}px`;
      slideAnimate(panel, [{ clipPath: `inset(${inset})` }, { clipPath: 'inset(0)' }], timing);
      revealWordsWithEdge(panel, previous, width, side);
    } else {
      const from = side === 'start' ? -delta : delta;
      slideAnimate(
        panel,
        [{ transform: `translateX(${from}px)` }, { transform: 'translateX(0)' }],
        timing,
      );
    }
  }, [key]);
}
