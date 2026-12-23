/** Horizontal distributions sharing the main chart price axis, as MarketScene profile layers.
 * USAGE: internal PriceProfileChart profileLayer(profile, hidden, overlay).
 */
// --------------------------------------------------------------------------- #
// Imports and constants
// --------------------------------------------------------------------------- #
import { chartColor, withOpacity } from '../theme/chartColor';
import { resolveCssColor } from '../theme/tokens';
import type { SceneProfileLayer } from './marketScene';
import type { PriceProfileDistribution } from './priceProfileTypes';

/** Filled profile: value-band rows in the profile colour, the rest in the neutral tone. */
const PROFILE_BAND_OPACITY = 0.55;
const PROFILE_NEUTRAL_OPACITY = 0.35;
/** Outlined comparison profile: faint stroke over a near-transparent fill. */
const PROFILE_OUTLINE_OPACITY = 0.58;
const PROFILE_OUTLINE_FILL_OPACITY = 0.05;
/** An overlay profile sits behind price (ECharts z 0); a side panel at series z. */
const OVERLAY_Z = 0;
const PANEL_Z = 2;
// --------------------------------------------------------------------------- #
// Distribution layer
// --------------------------------------------------------------------------- #

/** Legend and outline colour of a profile: outlined profiles recede to a faint stroke. */
export function profileLegendColor(profile: PriceProfileDistribution): string {
  return profile.variant === 'outline'
    ? withOpacity(profile.color, PROFILE_OUTLINE_OPACITY)
    : profile.color;
}

export function profileLayer(
  profile: PriceProfileDistribution,
  hidden: boolean,
  overlay = false,
): SceneProfileLayer {
  const outlined = profile.variant === 'outline';
  const band = profile.band;
  const opacity = (overlay ? 0.4 : 1) * Math.max(0, Math.min(1, profile.opacity ?? 1));
  const fill = resolveCssColor(
    outlined
      ? withOpacity(profile.color, PROFILE_OUTLINE_FILL_OPACITY * opacity)
      : withOpacity(
          band ? chartColor('label') : profile.color,
          (band ? PROFILE_NEUTRAL_OPACITY : PROFILE_BAND_OPACITY) * opacity,
        ),
  );
  const bandFill = outlined
    ? fill
    : resolveCssColor(withOpacity(profile.color, PROFILE_BAND_OPACITY * opacity));
  const outline = outlined
    ? resolveCssColor(withOpacity(profileLegendColor(profile), profile.opacity))
    : null;
  return {
    kind: 'profile',
    rows: hidden ? [] : profile.rows,
    rowSize: profile.rowSize,
    fill,
    bandFill,
    band,
    outline,
    z: overlay ? OVERLAY_Z : PANEL_Z,
  };
}
