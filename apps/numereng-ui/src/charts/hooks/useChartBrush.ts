/**
 * Controlled date-domain brush state that preserves the full source domain. Inside a
 * ChartTimeGroupProvider the brush follows the page's range until the chart's own brush is
 * dragged, and the next range pick resets it.
 *
 * USAGE:
 *   const brush = useChartBrush(points);
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { chartTimeRangeDomain, useChartTimeGroup } from '../components/ChartTimeGroup';

// --------------------------------------------------------------------------- #
// Helpers
// --------------------------------------------------------------------------- #

/** First index whose date is at or after `time` (dates ascending), else the length. */
function firstAtOrAfter(data: readonly { date: Date }[], time: number): number {
  let low = 0;
  let high = data.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if ((data[middle] as { date: Date }).date.getTime() < time) low = middle + 1;
    else high = middle;
  }
  return low;
}

/** The points inside `domain` plus one either side, so lines run to the plot edges. */
function filterWithPadding<T extends { date: Date }>(
  data: readonly T[],
  domain: readonly [Date, Date],
): T[] {
  if (data.length === 0) return [];
  const [low, high] = domain;
  // Binary searches: a brush drag filters every series on every frame.
  const first = firstAtOrAfter(data, low.getTime());
  const start = first < data.length ? Math.max(0, first - 1) : 0;
  const afterHigh = firstAtOrAfter(data, high.getTime() + 1);
  const end = afterHigh > 0 ? Math.min(data.length - 1, afterHigh) : data.length - 1;
  return data.slice(start, end + 1);
}

function extentKey(data: readonly { date: Date }[]): string {
  if (data.length === 0) return '';
  return `${data.length}:${data[0]?.date.getTime() ?? 0}:${data.at(-1)?.date.getTime() ?? 0}`;
}

// --------------------------------------------------------------------------- #
// Hook
// --------------------------------------------------------------------------- #

interface BrushOverride {
  domain: [Date, Date] | undefined;
  /** The group range pick this override was made under; a later pick discards it. */
  revision: number;
}

export function useChartBrush<T extends { date: Date }>(data: readonly T[]) {
  const group = useChartTimeGroup();
  const range = group?.range ?? 'all';
  const revision = group?.revision ?? 0;
  const [override, setOverride] = useState<BrushOverride | undefined>();
  const key = extentKey(data);
  const previousKey = useRef(key);
  useEffect(() => {
    if (previousKey.current === key) return;
    previousKey.current = key;
    setOverride(undefined);
  }, [key]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the extent key stands in for data.
  const rangeDomain = useMemo(() => chartTimeRangeDomain(range, data), [range, key]);
  const xDomain =
    override !== undefined && override.revision === revision ? override.domain : rangeDomain;
  const setDomain = useCallback(
    (domain: [Date, Date] | undefined) => setOverride({ domain, revision }),
    [revision],
  );
  const visibleData = useMemo(
    () => (xDomain ? filterWithPadding(data, xDomain) : [...data]),
    [data, xDomain],
  );
  const filterToRange = useCallback(
    <U extends { date: Date }>(values: readonly U[]) =>
      xDomain ? filterWithPadding(values, xDomain) : [...values],
    [xDomain],
  );
  return {
    fullDomain: data.length > 0 ? ([data[0]?.date, data.at(-1)?.date] as const) : undefined,
    xDomain,
    visibleData,
    filterToRange,
    setDomain,
  };
}
