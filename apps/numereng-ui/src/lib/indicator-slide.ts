/**
 * Slides a selection indicator (a segmented pill, a tab underline, a toolbar thumb) to its
 * new place on the compositor. The indicator's box snaps to the new item at once; it is then
 * drawn from its old box to the new one with `translate` and `scale` only, so the motion keeps
 * full frame rate even while the click's re-render holds the main thread. A slide begun
 * mid-slide starts from where the indicator is drawn, not where it was headed.
 *
 * Scaling a rounded box stretches its corners, so the slide draws three copies of the
 * indicator instead, each clipped to one slice: the two end caps only translate, keeping
 * their corners true, and the straight middle stretches between them. The slices meet at the
 * same point every frame, so they read as one pill whose width eases between items.
 *
 * USAGE:
 *   slideIndicator(pill, () => place(next), 220); // move the box inside `place`, then glide
 *   slideIndicator(pill, () => place(next), 220, false); // re-place without motion (resizes)
 */

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** --ease-out. */
const EASING = 'cubic-bezier(0.16, 1, 0.3, 1)';
/** How far a cap's clip reaches past the box, so an outer shadow or ring is not cut. */
const OUTSET_PX = 8;
/** The middle slice reaches under each cap so antialiased joins never show a hairline. */
const JOIN_OVERLAP_PX = 1;

// --------------------------------------------------------------------------- #
// Slices
// --------------------------------------------------------------------------- #

interface Slices {
  left: HTMLElement;
  right: HTMLElement;
  parts: HTMLElement[];
  hide: Animation;
}

/** The slide each indicator is drawing, so an interrupting slide starts where it is drawn. */
const running = new WeakMap<HTMLElement, Slices>();

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

/** Where the indicator is drawn now: its own box, or the caps of a slide in flight. */
function drawnBox(indicator: HTMLElement): { left: number; right: number; width: number } {
  const slices = running.get(indicator);
  if (slices) {
    const left = slices.left.getBoundingClientRect().left;
    const right = slices.right.getBoundingClientRect().right;
    return { left, right, width: right - left };
  }
  const box = indicator.getBoundingClientRect();
  return { left: box.left, right: box.right, width: box.width };
}

function stopSlide(indicator: HTMLElement): void {
  const slices = running.get(indicator);
  running.delete(indicator);
  if (slices) {
    slices.hide.cancel();
    for (const part of slices.parts) part.remove();
  }
  for (const animation of indicator.getAnimations?.() ?? []) animation.cancel();
}

/** A copy of the indicator laid over it and clipped to one horizontal slice. */
function slice(indicator: HTMLElement, clip: string, origin: string): HTMLElement {
  const part = indicator.cloneNode(false) as HTMLElement;
  part.removeAttribute('id');
  part.setAttribute('aria-hidden', 'true');
  part.dataset.indicatorSlice = '';
  part.style.clipPath = clip;
  part.style.transformOrigin = origin;
  indicator.after(part);
  return part;
}

/** The corner radius a cap must keep whole, capped at half the box so the caps never meet. */
function capWidth(indicator: HTMLElement, width: number, height: number): number {
  const style = getComputedStyle(indicator);
  const radius = Math.max(
    Number.parseFloat(style.borderTopLeftRadius) || 0,
    Number.parseFloat(style.borderTopRightRadius) || 0,
  );
  return Math.ceil(Math.min(radius, height / 2, width / 2));
}

// --------------------------------------------------------------------------- #
// Slide
// --------------------------------------------------------------------------- #

/**
 * Runs `place` (which moves the indicator's box through layout properties such as `left` and
 * `width`) and, when `animate`, draws the indicator gliding there from where it was drawn.
 * The indicator needs no `translate` or `scale` of its own.
 */
export function slideIndicator(
  indicator: HTMLElement,
  place: () => void,
  durationMs: number,
  animate = true,
): void {
  const canAnimate = animate && typeof indicator.animate === 'function' && !prefersReducedMotion();
  const from = canAnimate ? drawnBox(indicator) : null;
  stopSlide(indicator);
  place();
  if (!from || from.width === 0) return;
  const to = indicator.getBoundingClientRect();
  if (
    to.width === 0 ||
    (Math.abs(from.left - to.left) < 0.5 && Math.abs(from.width - to.width) < 0.5)
  )
    return;

  const timing: KeyframeAnimationOptions = { duration: durationMs, easing: EASING };
  const cap = capWidth(indicator, Math.min(from.width, to.width), to.height);
  const middle = to.width - 2 * cap;
  const leftShift = from.left - to.left;
  if (cap === 0 || middle <= 0) {
    // Square or too narrow to slice: one box glides and stretches from its left edge.
    indicator.animate(
      [
        {
          translate: `${leftShift}px 0`,
          scale: `${from.width / to.width} 1`,
          transformOrigin: 'left center',
        },
        { translate: '0 0', scale: '1 1', transformOrigin: 'left center' },
      ],
      timing,
    );
    return;
  }

  const out = `-${OUTSET_PX}px`;
  const join = cap - JOIN_OVERLAP_PX;
  const left = slice(indicator, `inset(${out} calc(100% - ${cap}px) ${out} ${out})`, 'left center');
  const right = slice(
    indicator,
    `inset(${out} ${out} ${out} calc(100% - ${cap}px))`,
    'left center',
  );
  const mid = slice(indicator, `inset(${out} ${join}px ${out} ${join}px)`, `${cap}px center`);
  const parts = [left, right, mid];
  // The real indicator stays put for measurement and is drawn by the slices meanwhile.
  const hide = indicator.animate([{ opacity: 0 }, { opacity: 0 }], { duration: durationMs });
  const slices: Slices = { left, right, parts, hide };
  running.set(indicator, slices);

  const glide = (part: HTMLElement, keyframe: Keyframe): Animation =>
    part.animate([keyframe, { translate: '0 0', scale: '1 1' }], { ...timing, fill: 'both' });
  glide(left, { translate: `${leftShift}px 0` });
  glide(right, { translate: `${from.right - to.right}px 0` });
  const stretch = glide(mid, {
    translate: `${leftShift}px 0`,
    scale: `${(from.width - 2 * cap) / middle} 1`,
  });
  stretch.onfinish = () => {
    if (running.get(indicator) === slices) stopSlide(indicator);
  };
}
