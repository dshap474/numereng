/**
 * Builds one continuous area with hard color stops at segment transitions.
 *
 * USAGE:
 *   const series = buildSegmentedAreaSeries({ points, segments });
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { NumerengInterpolation } from './interpolation';
import type { NumerengAreaGradientStop } from './LineChart';
import type { MultiSeriesPoint } from './multiSeriesModel';
import type { TimeSeriesSeries } from './TimeSeriesPlot';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface SegmentedAreaPoint<TSegment extends string = string> extends MultiSeriesPoint {
  segment: TSegment | null;
}

export interface SegmentedAreaSegment<TSegment extends string = string> {
  id: TSegment;
  color: string;
}

export interface SegmentedAreaSeriesOptions<TSegment extends string = string> {
  points: readonly SegmentedAreaPoint<TSegment>[];
  segments: readonly SegmentedAreaSegment<TSegment>[];
  opacity?: number;
  /**
   * How the area joins its points. With `'step-end'` the colour changes where the step
   * happens (at the new segment's first point); otherwise midway between the two points.
   */
  interpolation?: NumerengInterpolation;
}

// --------------------------------------------------------------------------- #
// Series construction
// --------------------------------------------------------------------------- #

export function buildSegmentedAreaSeries<TSegment extends string>({
  points,
  segments,
  opacity = 0.88,
  interpolation,
}: SegmentedAreaSeriesOptions<TSegment>): TimeSeriesSeries[] {
  const segmentStyles = new Map(segments.map((segment) => [segment.id, segment]));
  const firstPoint = points[0];
  const lastPoint = points.at(-1);
  const firstKnownPoint = points.find(
    (point) => point.segment != null && segmentStyles.has(point.segment),
  );
  let lastKnownPoint: SegmentedAreaPoint<TSegment> | undefined;
  for (let index = points.length - 1; index >= 0; index -= 1) {
    const point = points[index];
    if (point?.segment != null && segmentStyles.has(point.segment)) {
      lastKnownPoint = point;
      break;
    }
  }
  if (
    !firstPoint ||
    !lastPoint ||
    firstKnownPoint?.segment == null ||
    lastKnownPoint?.segment == null
  )
    return [];

  const firstStyle = segmentStyles.get(firstKnownPoint.segment);
  const lastStyle = segmentStyles.get(lastKnownPoint.segment);
  if (!firstStyle || !lastStyle) return [];

  const start = firstPoint.date.getTime();
  const end = lastPoint.date.getTime();
  const span = end - start;
  const invSpan = span > 0 ? 1 / span : 0;
  const stepEnd = interpolation === 'step-end';
  const len = points.length;
  const stops: NumerengAreaGradientStop[] = [{ offset: 0, color: firstStyle.color }];
  const data = new Array<MultiSeriesPoint>(len);

  let prevPoint = firstPoint;
  let prevStyle = prevPoint.segment != null ? segmentStyles.get(prevPoint.segment) : undefined;
  data[0] = { date: prevPoint.date, value: prevPoint.value, active: prevStyle !== undefined };

  for (let index = 1; index < len; index += 1) {
    const point = points[index] as SegmentedAreaPoint<TSegment>;
    const currentStyle =
      point.segment === prevPoint.segment
        ? prevStyle
        : point.segment != null
          ? segmentStyles.get(point.segment)
          : undefined;
    data[index] = {
      date: point.date,
      value: point.value,
      active: currentStyle !== undefined,
    };

    if (prevPoint.segment !== point.segment && currentStyle !== undefined) {
      if (prevStyle !== undefined) {
        const boundary = stepEnd
          ? point.date.getTime()
          : (prevPoint.date.getTime() + point.date.getTime()) * 0.5;
        const offset = invSpan > 0 ? Math.min(Math.max((boundary - start) * invSpan, 0), 1) : 0;
        stops.push({ offset, color: prevStyle.color }, { offset, color: currentStyle.color });
      } else {
        const offset =
          invSpan > 0 ? Math.min(Math.max((point.date.getTime() - start) * invSpan, 0), 1) : 0;
        stops.push({ offset, color: currentStyle.color });
      }
    }
    prevPoint = point;
    prevStyle = currentStyle;
  }
  stops.push({ offset: 1, color: lastStyle.color });
  return [
    {
      id: 'segmented-area',
      data,
      color: firstStyle.color,
      showLine: false,
      area: true,
      areaBaseline: 'zero',
      areaFill: { stops },
      opacity,
      ...(interpolation === undefined ? {} : { interpolation }),
      defined: (point) => point.active === true,
    },
  ];
}
