/**
 * Interpolation vocabulary and precedence.
 *
 * USAGE:
 *   pnpm exec vitest run tests/charts/interpolation.test.ts
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { describe, expect, it } from 'vitest';

import { resolveInterpolation } from '../../src/charts/charts/interpolation';

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('resolveInterpolation', () => {
  it('is linear when nothing is declared', () => {
    expect(resolveInterpolation()).toBe('linear');
  });

  it('prefers the series, then the component, then the legacy curve', () => {
    expect(resolveInterpolation('step-start', 'smooth', 'stepAfter')).toBe('step-start');
    expect(resolveInterpolation(undefined, 'smooth', 'stepAfter')).toBe('smooth');
    expect(resolveInterpolation(undefined, undefined, 'monotone')).toBe('smooth');
  });

  it("keeps the legacy curve 'stepAfter' drawing a step at the end", () => {
    expect(resolveInterpolation(undefined, undefined, 'stepAfter')).toBe('step-end');
  });
});
