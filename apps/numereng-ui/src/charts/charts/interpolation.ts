/**
 * How a line joins its observations.
 *
 * Lines are linear by default. Held, position, count and regime data declare
 * `'step-end'` (the value holds until the next point). Smoothing is opt-in and the
 * shared frames label it "Smoothed".
 *
 * USAGE:
 *   const mode = resolveInterpolation(item.interpolation, props.interpolation, item.curve);
 */

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type NumerengInterpolation = 'linear' | 'step-end' | 'step-start' | 'smooth';

/** @deprecated use interpolation (`NumerengInterpolation`); kept until `curve` is retired. */
export type NumerengLegacyCurve = 'monotone' | 'stepAfter';

// --------------------------------------------------------------------------- #
// Resolution
// --------------------------------------------------------------------------- #

/**
 * Precedence: the series' interpolation, then the component's, then the legacy curve
 * (`stepAfter` is step-end, `monotone` is smooth), then linear.
 */
export function resolveInterpolation(
  series?: NumerengInterpolation,
  component?: NumerengInterpolation,
  curve?: NumerengLegacyCurve,
): NumerengInterpolation {
  if (series) return series;
  if (component) return component;
  if (curve === 'stepAfter') return 'step-end';
  if (curve === 'monotone') return 'smooth';
  return 'linear';
}
