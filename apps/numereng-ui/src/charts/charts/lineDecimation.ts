/**
 * Width-independent thinning for dense line series (M4: first, min, max, last per bucket).
 *
 * ECharts' own `sampling` reduces a series to the grid's pixel width before it computes
 * the value-axis extent, so a resize (collapsing the legend) keeps different extremes and
 * moves every y label. This reduction uses a fixed bucket count instead, keeps each
 * bucket's minimum and maximum (so the extent is exactly the full data's), and keeps a
 * gap marker wherever a bucket holds a gap, so broken lines stay broken.
 *
 * USAGE:
 *   const data = decimateLineData(points.map((p) => [p.date.getTime(), p.value ?? '-']));
 */

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

/** One ECharts line datum: timestamp and value, or '-' for a gap. */
export type NumerengLineDatum = [number, number | '-'];

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** Series at or below this many points render untouched. */
export const LINE_DECIMATION_THRESHOLD = 4000;
/** Buckets a thinned series is reduced to; each keeps at most four points and a gap. */
const LINE_DECIMATION_BUCKETS = 1000;

// --------------------------------------------------------------------------- #
// Decimation
// --------------------------------------------------------------------------- #

/** Inserts `idx` (>= 0) into a tiny sorted deduplicated buffer of up to 5 indices. */
function insertUniqueIndex(buf: Int32Array, length: number, idx: number): number {
  if (idx < 0) return length;
  let pos = length;
  for (let i = 0; i < length; i += 1) {
    const existing = buf[i] as number;
    if (existing === idx) return length;
    if (existing > idx) {
      pos = i;
      break;
    }
  }
  for (let i = length; i > pos; i -= 1) buf[i] = buf[i - 1] as number;
  buf[pos] = idx;
  return length + 1;
}

const BUCKET_INDICES = new Int32Array(5);

export function decimateLineData(
  data: readonly NumerengLineDatum[],
  threshold: number = LINE_DECIMATION_THRESHOLD,
): NumerengLineDatum[] {
  const length = data.length;
  if (length <= threshold) return data as NumerengLineDatum[];
  const bucketSize = Math.ceil(length / LINE_DECIMATION_BUCKETS);
  const kept: NumerengLineDatum[] = [];
  for (let start = 0; start < length; start += bucketSize) {
    const end = start + bucketSize < length ? start + bucketSize : length;
    let first = -1;
    let last = -1;
    let min = -1;
    let max = -1;
    let minVal = Number.POSITIVE_INFINITY;
    let maxVal = Number.NEGATIVE_INFINITY;
    let gap = -1;
    for (let index = start; index < end; index += 1) {
      const datum = data[index];
      const value = datum?.[1];
      if (value === '-' || value === undefined || !Number.isFinite(value)) {
        if (gap < 0) gap = index;
        continue;
      }
      if (first < 0) first = index;
      last = index;
      if (value < minVal) {
        minVal = value;
        min = index;
      }
      if (value > maxVal) {
        maxVal = value;
        max = index;
      }
    }
    let count = 0;
    count = insertUniqueIndex(BUCKET_INDICES, count, first);
    count = insertUniqueIndex(BUCKET_INDICES, count, min);
    count = insertUniqueIndex(BUCKET_INDICES, count, max);
    count = insertUniqueIndex(BUCKET_INDICES, count, last);
    count = insertUniqueIndex(BUCKET_INDICES, count, gap);
    for (let i = 0; i < count; i += 1) {
      const datum = data[BUCKET_INDICES[i] as number];
      if (datum) kept.push(datum);
    }
  }
  return kept;
}

/**
 * Direct M4 thinning from point objects into typed arrays (times, values) without
 * allocating intermediate `[time, value]` tuples. Also returns the finite raw value
 * extent across all points (ignoring `defined`/`active`) so callers need not rescan.
 */
export function decimateLinePoints<
  T extends { readonly date: Date; readonly value: number | null; readonly active?: boolean },
>(
  points: readonly T[],
  defined: ((point: T) => boolean) | undefined,
  threshold: number = LINE_DECIMATION_THRESHOLD,
): { times: Float64Array; values: Float64Array; rawMin: number; rawMax: number } {
  const length = points.length;
  let rawMin = Number.POSITIVE_INFINITY;
  let rawMax = Number.NEGATIVE_INFINITY;

  if (length <= threshold) {
    const times = new Float64Array(length);
    const values = new Float64Array(length);
    if (defined === undefined) {
      for (let index = 0; index < length; index += 1) {
        const point = points[index] as T;
        const val = point.value;
        times[index] = point.date.getTime();
        if (val != null && Number.isFinite(val)) {
          if (val < rawMin) rawMin = val;
          if (val > rawMax) rawMax = val;
          values[index] = point.active === false ? Number.NaN : val;
        } else {
          values[index] = Number.NaN;
        }
      }
    } else {
      for (let index = 0; index < length; index += 1) {
        const point = points[index] as T;
        const val = point.value;
        times[index] = point.date.getTime();
        if (val != null && Number.isFinite(val)) {
          if (val < rawMin) rawMin = val;
          if (val > rawMax) rawMax = val;
          values[index] = defined(point) ? val : Number.NaN;
        } else {
          values[index] = Number.NaN;
        }
      }
    }
    return { times, values, rawMin, rawMax };
  }

  const bucketSize = Math.ceil(length / LINE_DECIMATION_BUCKETS);
  const bucketCount = Math.ceil(length / bucketSize);
  const maxOut = bucketCount * 5;
  const outTimes = new Float64Array(maxOut);
  const outValues = new Float64Array(maxOut);
  let cursor = 0;

  for (let start = 0; start < length; start += bucketSize) {
    const end = start + bucketSize < length ? start + bucketSize : length;
    let first = -1;
    let last = -1;
    let min = -1;
    let max = -1;
    let minVal = Number.POSITIVE_INFINITY;
    let maxVal = Number.NEGATIVE_INFINITY;
    let gap = -1;

    if (defined === undefined) {
      for (let index = start; index < end; index += 1) {
        const point = points[index] as T;
        const val = point.value;
        if (val != null && Number.isFinite(val)) {
          if (val < rawMin) rawMin = val;
          if (val > rawMax) rawMax = val;
          if (point.active !== false) {
            if (first < 0) first = index;
            last = index;
            if (val < minVal) {
              minVal = val;
              min = index;
            }
            if (val > maxVal) {
              maxVal = val;
              max = index;
            }
            continue;
          }
        }
        if (gap < 0) gap = index;
      }
    } else {
      for (let index = start; index < end; index += 1) {
        const point = points[index] as T;
        const val = point.value;
        if (val != null && Number.isFinite(val)) {
          if (val < rawMin) rawMin = val;
          if (val > rawMax) rawMax = val;
          if (defined(point)) {
            if (first < 0) first = index;
            last = index;
            if (val < minVal) {
              minVal = val;
              min = index;
            }
            if (val > maxVal) {
              maxVal = val;
              max = index;
            }
            continue;
          }
        }
        if (gap < 0) gap = index;
      }
    }

    let count = 0;
    count = insertUniqueIndex(BUCKET_INDICES, count, first);
    count = insertUniqueIndex(BUCKET_INDICES, count, min);
    count = insertUniqueIndex(BUCKET_INDICES, count, max);
    count = insertUniqueIndex(BUCKET_INDICES, count, last);
    count = insertUniqueIndex(BUCKET_INDICES, count, gap);
    for (let i = 0; i < count; i += 1) {
      const idx = BUCKET_INDICES[i] as number;
      const point = points[idx] as T;
      outTimes[cursor] = point.date.getTime();
      outValues[cursor] = idx === gap ? Number.NaN : (point.value as number);
      cursor += 1;
    }
  }

  return {
    times: outTimes.slice(0, cursor),
    values: outValues.slice(0, cursor),
    rawMin,
    rawMax,
  };
}
