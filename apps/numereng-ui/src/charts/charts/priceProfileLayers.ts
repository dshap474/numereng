/** Supplied time-series studies and explicit lifetime/event annotation layers, as MarketScene
 * layers plus the series the axis tooltip reads.
 * USAGE: internal PriceProfileChart levelLayers / segmentLayer / markerLayer builders.
 */
// --------------------------------------------------------------------------- #
// Imports and constants
// --------------------------------------------------------------------------- #
import { chartTooltipHtml } from '../components/ChartTooltip';
import { NUMERENG_CHART_LINE_WIDTH, NUMERENG_CHART_RULE_WIDTH } from '../core/geometry';
import type { NumerengChartTheme } from '../hooks/useChartTheme';
import { withOpacity } from '../theme/chartColor';
import { resolveCssColor } from '../theme/tokens';
import type {
  SceneFillLayer,
  SceneGuideLayer,
  SceneHoverSeries,
  SceneLayer,
  SceneLineLayer,
  SceneMarker,
  SceneMarkerLayer,
  SceneSegmentLayer,
} from './marketScene';
import { breakLineGaps, formatPriceProfileTime } from './priceProfileModel';
import type {
  PriceProfileFills,
  PriceProfileLevel,
  PriceProfileMarker,
  PriceProfilePoint,
  PriceProfileSegment,
  PriceProfileTimeGuide,
} from './priceProfileTypes';

export const LEVEL_ID = 'level:';
export const FILL_ID = 'fills';
const DASH: readonly [number, number] = [4, 4];
const MARKER_SIZE = 10;
const ARROW_SIZE = 16;
const ARROW_OFFSET = 18;
const MUTED_SEGMENT_OPACITY = 0.72;
const FILL_MIN_SIZE = 4;
const FILL_MAX_SIZE = 16;
/** Annotations sit over the price; fills over everything (ECharts z 4). */
const ANNOTATION_Z = 3;
const FILL_Z = 4;

// --------------------------------------------------------------------------- #
// Strokes
// --------------------------------------------------------------------------- #

/** ECharts' stroke pattern for a line type at `width`: dashed [4w, 2w], dotted [w, w]. */
export function strokeDash(
  style: 'solid' | 'dashed' | 'dotted' | undefined,
  width: number,
): readonly [number, number] | undefined {
  if (style === 'dashed') return [4 * width, 2 * width];
  if (style === 'dotted') return [width, width];
  return undefined;
}

/** A solid data line at the one data line width. */
export function lineLayer(
  points: readonly PriceProfilePoint[],
  color: string,
  extra: Partial<SceneLineLayer> = {},
): SceneLineLayer {
  return { kind: 'line', points, color, width: NUMERENG_CHART_LINE_WIDTH, ...extra };
}

// --------------------------------------------------------------------------- #
// Levels
// --------------------------------------------------------------------------- #

export interface LevelLayers {
  layers: SceneLayer[];
  /** The dashed and solid halves, as ECharts' `level:<key>:dashed|solid` series. */
  hover: SceneHoverSeries[];
}

export function levelLayers(
  level: PriceProfileLevel,
  color: string,
  maxGap: number | undefined,
  hidden: boolean,
): LevelLayers {
  const points = hidden ? [] : breakLineGaps(level.points, maxGap);
  const cross = level.style === 'cross';
  const until = level.dashedUntil;
  const dashed = until == null || cross ? [] : points.filter(([time]) => time <= until);
  const solid = until == null ? points : points.filter(([time]) => time >= until);
  // Older profile callers declare held levels through dashedUntil/endLabel.
  const interpolation =
    level.interpolation ??
    (level.dashedUntil != null || level.endLabel != null ? 'step-end' : 'linear');
  const width = level.weight === 'guide' ? NUMERENG_CHART_RULE_WIDTH : NUMERENG_CHART_LINE_WIDTH;
  const mode = interpolation;
  const layers: SceneLayer[] = [];
  if (dashed.length > 0)
    layers.push({ kind: 'line', points: dashed, color, width, dash: DASH, mode });
  if (cross) layers.push({ kind: 'crosses', points, color });
  else if (solid.length > 0) {
    const style = level.style === 'cross' ? undefined : level.style;
    layers.push({
      kind: 'line',
      points: solid,
      color,
      width,
      dash: strokeDash(style, width),
      mode,
      ...(level.endLabel != null ? { endLabel: { text: level.endLabel, color } } : {}),
    });
  }
  const id = `${LEVEL_ID}${level.key}`;
  return {
    layers,
    hover: [
      { id: `${id}:dashed`, name: level.label, color, data: dashed },
      { id: `${id}:solid`, name: level.label, color, data: cross ? points : solid },
    ],
  };
}

// --------------------------------------------------------------------------- #
// Annotations
// --------------------------------------------------------------------------- #

export function segmentLayer(segment: PriceProfileSegment): SceneSegmentLayer {
  const color = resolveCssColor(
    segment.muted ? withOpacity(segment.color, MUTED_SEGMENT_OPACITY) : segment.color,
  );
  const width = segment.weight === 'level' ? NUMERENG_CHART_LINE_WIDTH : NUMERENG_CHART_RULE_WIDTH;
  return {
    kind: 'segment',
    from: segment.from,
    to: segment.to,
    value: segment.value,
    color,
    width,
    dash: segment.style === 'dotted' ? [width, width] : DASH,
    z: ANNOTATION_Z,
    ...(segment.text
      ? { label: { text: segment.text, position: segment.textPosition ?? 'end', color } }
      : {}),
  };
}

export function guideLayer(
  guide: PriceProfileTimeGuide,
  theme: NumerengChartTheme,
): SceneGuideLayer {
  return {
    kind: 'guide',
    at: guide.at,
    color: resolveCssColor(guide.color ?? theme.crosshair),
    ...(guide.label ? { label: { text: guide.label, color: resolveCssColor(theme.axis) } } : {}),
  };
}

export function markerLayer(
  markers: readonly PriceProfileMarker[],
  theme: NumerengChartTheme,
  timeZone: 'local' | 'utc',
  format: (value: number) => string,
): SceneMarkerLayer {
  return {
    kind: 'markers',
    z: ANNOTATION_Z,
    markers: markers.map((marker): SceneMarker => {
      const color = resolveCssColor(marker.color);
      const fill = marker.role === 'entry' || marker.role === 'exit';
      const exit = marker.role === 'exit';
      const down = marker.side ? marker.side === 'sell' : exit || marker.role === 'exit_trigger';
      const showLabel = marker.role == null || fill;
      return {
        key: marker.key,
        time: marker.time,
        value: marker.value,
        symbol:
          marker.role === 'signal' || marker.role === 'exit_trigger'
            ? 'diamond'
            : fill
              ? 'arrow'
              : 'circle',
        size: fill ? ARROW_SIZE : MARKER_SIZE,
        down,
        offset: fill ? [0, down ? -ARROW_OFFSET : ARROW_OFFSET] : [0, 0],
        color,
        ...(showLabel
          ? {
              label: {
                text: marker.label,
                position: marker.labelPosition ?? (fill ? (exit ? 'top' : 'bottom') : 'right'),
                color: marker.labelColor ? resolveCssColor(marker.labelColor) : color,
                background: marker.labelBackdrop ? resolveCssColor(theme.background) : undefined,
              },
            }
          : {}),
        tooltip: chartTooltipHtml({
          date: formatPriceProfileTime(marker.time, timeZone, true),
          items: [{ label: marker.label, value: format(marker.value) }],
        }),
      };
    }),
  };
}

/** Fill dots: area proportional to size, solid or hollow, on the price axes. */
export function fillLayer(
  fills: PriceProfileFills,
  color: string,
  hidden: boolean,
): SceneFillLayer {
  const largest = fills.points.reduce((max, point) => Math.max(max, point.size), 0) || 1;
  return {
    kind: 'fills',
    color,
    ringWidth: NUMERENG_CHART_LINE_WIDTH,
    z: FILL_Z,
    points: hidden
      ? []
      : fills.points.map((point) => ({
          time: point.time,
          price: point.price,
          solid: point.solid,
          size:
            FILL_MIN_SIZE +
            (FILL_MAX_SIZE - FILL_MIN_SIZE) * Math.sqrt(Math.max(point.size, 0) / largest),
        })),
  };
}

/** The fills as the axis tooltip sees them: one [time, price] per fill. */
export function fillHover(
  fills: PriceProfileFills,
  color: string,
  hidden: boolean,
): SceneHoverSeries {
  return {
    id: FILL_ID,
    name: fills.label,
    color,
    data: hidden ? [] : fills.points.map((point) => [point.time, point.price] as const),
  };
}
