/**
 * Cursor-following tooltip positioning tests.
 *
 * USAGE:
 *   pnpm test -- tooltip.test.ts
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { describe, expect, it } from 'vitest';

import { containTooltipAtCursor } from '../../src/charts/core/tooltip';

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('numereng-charts tooltips', () => {
  it('follows the cursor when there is room', () => {
    expect(containTooltipAtCursor([100, 80], [160, 90], [640, 360])).toEqual([114, 94]);
  });

  it('flips and clamps before leaving the chart container', () => {
    expect(containTooltipAtCursor([620, 345], [160, 90], [640, 360])).toEqual([446, 241]);
    expect(containTooltipAtCursor([2, 2], [160, 90], [640, 360])).toEqual([16, 16]);
  });
});
