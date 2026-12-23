/**
 * Shared cursor-following tooltip placement for the chart renderers.
 *
 * USAGE:
 *   const [x, y] = containTooltipAtCursor([cursorX, cursorY], [width, height], [viewW, viewH]);
 */

// --------------------------------------------------------------------------- #
// Positioning
// --------------------------------------------------------------------------- #

const TOOLTIP_GAP = 14;
const TOOLTIP_INSET = 12;

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(Math.max(value, minimum), maximum);
}

export function containTooltipAtCursor(
  point: readonly [number, number],
  contentSize: readonly [number, number],
  viewSize: readonly [number, number],
): [number, number] {
  const [cursorX, cursorY] = point;
  const [contentWidth, contentHeight] = contentSize;
  const [viewWidth, viewHeight] = viewSize;
  const maxX = Math.max(TOOLTIP_INSET, viewWidth - contentWidth - TOOLTIP_INSET);
  const maxY = Math.max(TOOLTIP_INSET, viewHeight - contentHeight - TOOLTIP_INSET);
  const right = cursorX + TOOLTIP_GAP;
  const below = cursorY + TOOLTIP_GAP;
  const preferredX =
    right + contentWidth <= viewWidth - TOOLTIP_INSET
      ? right
      : cursorX - contentWidth - TOOLTIP_GAP;
  const preferredY =
    below + contentHeight <= viewHeight - TOOLTIP_INSET
      ? below
      : cursorY - contentHeight - TOOLTIP_GAP;

  return [clamp(preferredX, TOOLTIP_INSET, maxX), clamp(preferredY, TOOLTIP_INSET, maxY)];
}
