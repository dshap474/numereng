/**
 * Axis scales for the WebGPU charts, ported from ECharts so ticks, extents and labels land
 * exactly where the ECharts renderer put them: the linear and log value scales (nice
 * interval, extent rounding, extreme ticks) and the label overlap rules (extreme-label
 * hiding and `hideOverlap`). The leveled time scale lives in `timeScale.ts`.
 *
 * USAGE:
 *   const scale = niceValueScale({ extent: [0.3, 9.7], splitNumber: 5 });
 *   scale.domain;   // [0, 10]
 *   scale.ticks;    // [0, 2, 4, 6, 8, 10]
 *   valueUnit(scale, 5);               // 0.5 along the axis
 *  *   const shown = hideOverlappingLabels(boxes);   // boolean per label
 */

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type NumerengValueScaleType = 'linear' | 'log';

export interface NiceValueScaleOptions {
  /** Data extent [min, max]; ignored on a side the caller fixes. */
  extent: readonly [number, number] | null;
  /** Caller-fixed axis ends (ECharts `min` / `max`). */
  min?: number | undefined;
  max?: number | undefined;
  splitNumber?: number | undefined;
  type?: NumerengValueScaleType | undefined;
}

export interface NiceValueScale {
  type: NumerengValueScaleType;
  /** Axis ends in value space. */
  domain: readonly [number, number];
  /** Tick values in value space, low to high; the first and last may be the off-ladder ends. */
  ticks: readonly number[];
  /** Tick interval in scale space (value units, or powers of ten on a log scale). */
  interval: number;
  /**
   * A log axis too narrow for three powers of ten ticks a denser 1-2-5 style ladder instead,
   * not evenly spaced in scale space; these are its ticks, and `interval` no longer applies.
   */
  ladder?: readonly number[];
  fixMin: boolean;
  fixMax: boolean;
}

/** A label's box along one axis, for overlap checks. */
export interface LabelSpan {
  /** Centre of the label along the axis, in pixels. */
  center: number;
  /** Extent of the label along the axis, in pixels. */
  size: number;
  /** Higher wins when two labels collide. */
  priority?: number;
}

// --------------------------------------------------------------------------- #
// Number helpers (ECharts util/number)
// --------------------------------------------------------------------------- #

function roundTo(value: number, precision: number): number {
  return +(+value).toFixed(Math.min(Math.max(0, precision), 20));
}

function precisionOf(value: number): number {
  if (!Number.isFinite(value)) return 0;
  const text = value.toString();
  const exponent = text.indexOf('e');
  if (exponent > 0) {
    const power = +text.slice(exponent + 1);
    const dot = text.indexOf('.');
    const mantissa = dot < 0 ? 0 : exponent - dot - 1;
    return Math.max(0, mantissa - power);
  }
  const dot = text.indexOf('.');
  return dot < 0 ? 0 : text.length - 1 - dot;
}

function quantityExponent(value: number): number {
  if (value === 0) return 0;
  let exponent = Math.floor(Math.log(value) / Math.LN10);
  if (value / 10 ** exponent >= 10) exponent += 1;
  return exponent;
}

/** ECharts `nice(value, true)`: the 1 / 2 / 3 / 5 / 10 ladder. */
export function niceInterval(value: number): number {
  const exponent = quantityExponent(value);
  const base = 10 ** exponent;
  const fraction = value / base;
  const nice = fraction < 1.5 ? 1 : fraction < 2.5 ? 2 : fraction < 4 ? 3 : fraction < 7 ? 5 : 10;
  const result = nice * base;
  return exponent >= -20 ? +result.toFixed(exponent < 0 ? -exponent : 0) : result;
}

// --------------------------------------------------------------------------- #
// Value scale
// --------------------------------------------------------------------------- #

/** ECharts' default number of value-axis intervals. */
export const DEFAULT_VALUE_SPLIT_NUMBER = 5;

function intervalTicks(
  extent: readonly [number, number],
  splitNumber: number,
): { interval: number; niceExtent: [number, number]; precision: number } {
  const span = extent[1] - extent[0];
  const interval = niceInterval(span / splitNumber);
  const precision = precisionOf(interval) + 2;
  const niceExtent: [number, number] = [
    roundTo(Math.ceil(extent[0] / interval) * interval, precision),
    roundTo(Math.floor(extent[1] / interval) * interval, precision),
  ];
  if (!Number.isFinite(niceExtent[0])) niceExtent[0] = extent[0];
  if (!Number.isFinite(niceExtent[1])) niceExtent[1] = extent[1];
  for (const index of [0, 1] as const)
    niceExtent[index] = Math.max(Math.min(niceExtent[index], extent[1]), extent[0]);
  if (niceExtent[0] > niceExtent[1]) niceExtent[0] = niceExtent[1];
  return { interval, niceExtent, precision };
}

/** Mantissas within a decade, sparsest first; a narrow log axis takes the first that ticks enough. */
const LOG_MANTISSAS: readonly (readonly number[])[] = [
  [1],
  [1, 2, 5],
  [1, 2, 3, 5],
  [1, 2, 3, 4, 5, 6, 7, 8, 9],
];
/** The fewest ticks a log axis should carry before the ladder densifies. */
const MIN_LOG_TICKS = 3;

/**
 * Tick values for a log axis over [low, high]: powers of ten when at least three fit, else the
 * first of 1-2-5, 1-2-3-5 and 1-9 per decade that fits three (or the densest when none does).
 */
export function logTickLadder(low: number, high: number): number[] {
  if (!(low > 0) || !(high > low) || !Number.isFinite(high)) return [];
  const first = Math.floor(Math.log10(low));
  const last = Math.ceil(Math.log10(high));
  let ticks: number[] = [];
  for (const mantissas of LOG_MANTISSAS) {
    ticks = [];
    for (let power = first; power <= last; power += 1) {
      for (const mantissa of mantissas) {
        const value = Number((mantissa * 10 ** power).toPrecision(12));
        if (value >= low * (1 - 1e-9) && value <= high * (1 + 1e-9)) ticks.push(value);
      }
    }
    if (ticks.length >= MIN_LOG_TICKS) break;
  }
  return ticks;
}

function logTicks(extent: readonly [number, number], splitNumber: number) {
  const span = extent[1] - extent[0];
  let interval = 10 ** quantityExponent(span);
  if ((splitNumber / span) * interval <= 0.5) interval *= 10;
  while (Math.abs(interval) < 1 && Math.abs(interval) > 0) interval *= 10;
  const niceExtent: [number, number] = [
    roundTo(Math.ceil(extent[0] / interval) * interval, 10),
    roundTo(Math.floor(extent[1] / interval) * interval, 10),
  ];
  return { interval, niceExtent, precision: precisionOf(interval) + 2 };
}

/**
 * ECharts' value scale with `scale: true`: the data extent (or the caller's ends), a nice
 * interval of span / splitNumber, free ends rounded out to that interval, and ticks on
 * every interval multiple plus any off-ladder end.
 */
export function niceValueScale({
  extent,
  min,
  max,
  splitNumber = DEFAULT_VALUE_SPLIT_NUMBER,
  type = 'linear',
}: NiceValueScaleOptions): NiceValueScale {
  const log = type === 'log';
  const fixMin = min != null && Number.isFinite(min);
  const fixMax = max != null && Number.isFinite(max);
  const toScale = (value: number) => (log ? Math.log10(value) : value);
  let low = fixMin ? (min as number) : (extent?.[0] ?? Number.POSITIVE_INFINITY);
  let high = fixMax ? (max as number) : (extent?.[1] ?? Number.NEGATIVE_INFINITY);
  if (log && !(low > 0)) low = high > 0 ? high / 10 : 1;
  if (log && !(high > 0)) high = low * 10;
  const scaled: [number, number] = [toScale(low), toScale(high)];
  if (!Number.isFinite(scaled[0]) || !Number.isFinite(scaled[1])) {
    scaled[0] = 0;
    scaled[1] = 1;
  }
  if (scaled[0] > scaled[1]) scaled.reverse();
  // A flat extent expands by half its magnitude (only downwards when the max is fixed).
  if (scaled[0] === scaled[1]) {
    if (scaled[0] !== 0) {
      const expand = Math.abs(scaled[0]);
      if (!fixMax) {
        scaled[1] += expand / 2;
        scaled[0] -= expand / 2;
      } else scaled[0] -= expand / 2;
    } else scaled[1] = 1;
  }
  const splits = Math.max(1, splitNumber);
  // ECharts picks the interval and the tick ladder on the data extent, then rounds the free
  // ends out to that interval without recomputing either.
  const nice = log ? logTicks(scaled, splits) : intervalTicks(scaled, splits);
  const { interval } = nice;
  if (!fixMin) scaled[0] = roundTo(Math.floor(scaled[0] / interval) * interval, 10);
  if (!fixMax) scaled[1] = roundTo(Math.ceil(scaled[1] / interval) * interval, 10);
  const values: number[] = [];
  let onLadder = 0;
  if (scaled[0] < nice.niceExtent[0]) values.push(scaled[0]);
  for (let tick = nice.niceExtent[0]; tick <= nice.niceExtent[1]; ) {
    values.push(tick);
    onLadder += 1;
    const next = roundTo(tick + interval, nice.precision);
    if (next === tick || values.length > 1000) break;
    tick = next;
  }
  const lastNice = values.at(-1) ?? nice.niceExtent[1];
  if (scaled[1] > lastNice) values.push(scaled[1]);
  const fromScale = (value: number) => {
    if (!log) return value;
    if (value === scaled[0] && fixMin) return low;
    if (value === scaled[1] && fixMax) return high;
    return roundTo(10 ** value, 10);
  };
  const domain = [fromScale(scaled[0]), fromScale(scaled[1])] as const;
  const ticks = values.map((value) => fromScale(value));
  const scale: NiceValueScale = { type, domain, ticks, interval, fixMin, fixMax };
  if (!log || onLadder >= MIN_LOG_TICKS) return scale;
  // Too few powers of ten to read the axis (a price within one decade gets one gridline).
  const ladder = logTickLadder(domain[0], domain[1]);
  if (ladder.length <= onLadder) return scale;
  const lowEnd = ladder[0] === domain[0] ? [] : [domain[0]];
  const highEnd = ladder.at(-1) === domain[1] ? [] : [domain[1]];
  return { ...scale, ticks: [...lowEnd, ...ladder, ...highEnd], ladder };
}

/** Position of `value` along the axis: 0 at the domain start, 1 at its end. */
export function valueUnit(scale: Pick<NiceValueScale, 'type' | 'domain'>, value: number): number {
  const [low, high] = scale.domain;
  if (scale.type === 'log') {
    const start = Math.log10(low);
    const span = Math.log10(high) - start;
    return span === 0 ? 0.5 : (Math.log10(value) - start) / span;
  }
  const span = high - low;
  return span === 0 ? 0.5 : (value - low) / span;
}

/** True when `tick` is an interval multiple rather than an off-ladder axis end. */
export function isNiceTick(scale: NiceValueScale, tick: number): boolean {
  if (scale.ladder) return scale.ladder.some((value) => Math.abs(value - tick) <= 1e-9 * value);
  const scaled = scale.type === 'log' ? Math.log10(tick) : tick;
  const ratio = scaled / scale.interval;
  return Math.abs(ratio - Math.round(ratio)) < 1e-6;
}

// --------------------------------------------------------------------------- #
// Label overlap
// --------------------------------------------------------------------------- #

function overlaps(a: LabelSpan, b: LabelSpan): boolean {
  // ECharts counts touching boxes as overlapping.
  return Math.abs(a.center - b.center) <= (a.size + b.size) / 2;
}

/**
 * ECharts' `fixMinMaxLabelShow` for a value axis whose labels are `spans` (low to high):
 * an extreme label that collides with its neighbour is dropped. `visible` is updated in place.
 */
export function hideCollidingExtremes(spans: readonly LabelSpan[], visible: boolean[]): void {
  const count = spans.length;
  if (count < 2) return;
  const first = spans[0] as LabelSpan;
  const second = spans[1] as LabelSpan;
  if (visible[0] && overlaps(first, second)) visible[0] = false;
  const last = spans[count - 1] as LabelSpan;
  const previous = spans[count - 2] as LabelSpan;
  if (visible[count - 1] && overlaps(previous, last)) visible[count - 1] = false;
}

/**
 * ECharts' `hideOverlap`: labels are placed by descending priority (ties keep their order)
 * and any label that touches an already placed one is hidden. `visible` marks the labels
 * still in play and is updated in place.
 */
export function hideOverlappingLabels(spans: readonly LabelSpan[], visible: boolean[]): void {
  const len = spans.length;
  if (len <= 1) return;
  let uniformPriority = true;
  let firstPriority: number | undefined;
  let activeCount = 0;
  for (let i = 0; i < len; i += 1) {
    if (!visible[i]) continue;
    activeCount += 1;
    const p = (spans[i] as LabelSpan).priority ?? 0;
    if (firstPriority === undefined) firstPriority = p;
    else if (p !== firstPriority) uniformPriority = false;
  }
  if (activeCount <= 1) return;

  const placed: LabelSpan[] = [];
  if (uniformPriority) {
    for (let index = 0; index < len; index += 1) {
      if (!visible[index]) continue;
      const span = spans[index] as LabelSpan;
      let collides = false;
      for (let j = 0; j < placed.length; j += 1) {
        if (overlaps(span, placed[j] as LabelSpan)) {
          collides = true;
          break;
        }
      }
      if (collides) visible[index] = false;
      else placed.push(span);
    }
    return;
  }

  const order = new Array<number>(activeCount);
  let cursor = 0;
  for (let i = 0; i < len; i += 1) {
    if (visible[i]) order[cursor++] = i;
  }
  order.sort(
    (a, b) => ((spans[b] as LabelSpan).priority ?? 0) - ((spans[a] as LabelSpan).priority ?? 0),
  );
  for (let k = 0; k < activeCount; k += 1) {
    const index = order[k] as number;
    const span = spans[index] as LabelSpan;
    let collides = false;
    for (let j = 0; j < placed.length; j += 1) {
      if (overlaps(span, placed[j] as LabelSpan)) {
        collides = true;
        break;
      }
    }
    if (collides) visible[index] = false;
    else placed.push(span);
  }
}
