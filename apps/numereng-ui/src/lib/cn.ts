/**
 * Minimal class-name combiner used by numereng-ui components.
 *
 * USAGE:
 *   cn('base', active && 'active');
 */

// --------------------------------------------------------------------------- #
// Utility
// --------------------------------------------------------------------------- #

export function cn(...values: Array<false | null | string | undefined>): string {
  let out = '';
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    if (!value) continue;
    out = out.length === 0 ? value : `${out} ${value}`;
  }
  return out;
}
