/**
 * Cursor-following DOM tooltip for the WebGPU charts (frosted surface, 8px radius, 8/12
 * padding, 12px text), confined to the chart with `containTooltipAtCursor`, gliding between
 * spots unless motion is reduced.
 * Written imperatively on pointer moves, so hovering never re-renders React.
 *
 * USAGE:
 *   <div ref={tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
 *   showGpuTooltip(tooltipRef.current, html, [x, y], [width, height]);
 *   hideGpuTooltip(tooltipRef.current);
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { containTooltipAtCursor } from './tooltip';

// --------------------------------------------------------------------------- #
// Placement
// --------------------------------------------------------------------------- #

interface TooltipState {
  visible: boolean;
  html: string;
  width: number;
  height: number;
  left: number;
  top: number;
}

const tooltipStates = new WeakMap<HTMLElement, TooltipState>();

function getTooltipState(element: HTMLElement): TooltipState {
  let state = tooltipStates.get(element);
  if (!state) {
    state = {
      visible: element.dataset.visible === 'true',
      html: '',
      width: 0,
      height: 0,
      left: Number.NaN,
      top: Number.NaN,
    };
    tooltipStates.set(element, state);
  }
  return state;
}

/** Fill and place the tooltip at the cursor; an empty `html` hides it. */
export function showGpuTooltip(
  element: HTMLElement | null,
  html: string,
  cursor: readonly [number, number],
  view: readonly [number, number],
): void {
  if (!element) return;
  if (!html) {
    hideGpuTooltip(element);
    return;
  }
  const state = getTooltipState(element);
  const appearing = !state.visible;
  const htmlChanged = state.html !== html;
  if (htmlChanged) {
    element.innerHTML = html;
    state.html = html;
  }
  // A box that is just appearing jumps to the cursor; afterwards it glides.
  if (appearing) {
    element.style.transition = 'none';
    state.visible = true;
    element.dataset.visible = 'true';
    element.style.visibility = 'visible';
  }
  // Only force layout measurement when content changed or the box first appeared.
  if (htmlChanged || appearing || state.width === 0) {
    state.width = element.offsetWidth;
    state.height = element.offsetHeight;
  }
  const [left, top] = containTooltipAtCursor(cursor, [state.width, state.height], view);
  const rx = Math.round(left);
  const ry = Math.round(top);
  if (rx !== state.left || ry !== state.top) {
    state.left = rx;
    state.top = ry;
    element.style.transform = `translate3d(${rx}px, ${ry}px, 0)`;
  }
  if (appearing) {
    void element.offsetWidth;
    element.style.transition = '';
  }
}

export function hideGpuTooltip(element: HTMLElement | null): void {
  if (!element) return;
  const state = getTooltipState(element);
  if (!state.visible) return;
  state.visible = false;
  element.dataset.visible = 'false';
  element.style.visibility = 'hidden';
}
