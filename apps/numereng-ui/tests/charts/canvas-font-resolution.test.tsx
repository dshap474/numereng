/**
 * Canvas text must use a concrete font family, never a CSS custom property.
 *
 * USAGE:
 *   pnpm exec vitest run canvas-font-resolution.test.tsx
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { describe, expect, it } from 'vitest';

import { NUMERENG_CHART_FONT_SANS_FALLBACK, resolveChartFont } from '../../src/charts/theme/tokens';

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('canvas font resolution', () => {
  it('resolves the chart sans font to a concrete family list', () => {
    const font = resolveChartFont();
    expect(font).not.toContain('var(');
    expect(font.length).toBeGreaterThan(0);
    expect(font).toContain('sans-serif');
  });

  it('falls back to a literal family list when the host token is undefined', () => {
    expect(NUMERENG_CHART_FONT_SANS_FALLBACK).not.toContain('var(');
    expect(resolveChartFont()).toBe(NUMERENG_CHART_FONT_SANS_FALLBACK);
  });
});
