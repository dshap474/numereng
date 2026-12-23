/**
 * Leveled time-axis ticks for the WebGPU charts, ported from ECharts' time scale so tick
 * positions and landmark levels (year over month over day ...) match what ECharts drew.
 *
 * USAGE:
 *   const ticks = timeScaleTicks([start, end], { utc: true });  // [{ value, level }]
 *   ticks.filter((tick) => tick.level > 0);                     // landmark ticks only
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { niceInterval } from './axisScale';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface TimeTick {
  value: number;
  /** Landmark level: higher is a coarser unit (a year outranks a month). */
  level: number;
}

// --------------------------------------------------------------------------- #
// Time scale (ECharts scale/Time)
// --------------------------------------------------------------------------- #

const SECOND = 1000;
const MINUTE = 60 * SECOND;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
const YEAR = 365 * DAY;

type TimeUnit =
  | 'year'
  | 'half-year'
  | 'quarter'
  | 'month'
  | 'week'
  | 'half-week'
  | 'day'
  | 'half-day'
  | 'quarter-day'
  | 'hour'
  | 'minute'
  | 'second'
  | 'millisecond';
type PrimaryUnit = 'year' | 'month' | 'day' | 'hour' | 'minute' | 'second' | 'millisecond';

const TIME_UNITS: readonly TimeUnit[] = [
  'year',
  'half-year',
  'quarter',
  'month',
  'week',
  'half-week',
  'day',
  'half-day',
  'quarter-day',
  'hour',
  'minute',
  'second',
  'millisecond',
];

const SCALE_INTERVALS: readonly (readonly [TimeUnit, number])[] = [
  ['second', SECOND],
  ['minute', MINUTE],
  ['hour', HOUR],
  ['quarter-day', HOUR * 6],
  ['half-day', HOUR * 12],
  ['day', DAY * 1.2],
  ['half-week', DAY * 3.5],
  ['week', DAY * 7],
  ['month', DAY * 31],
  ['quarter', DAY * 95],
  ['half-year', YEAR / 2],
  ['year', YEAR],
];

function primaryUnit(unit: TimeUnit): PrimaryUnit {
  switch (unit) {
    case 'half-year':
    case 'quarter':
      return 'month';
    case 'week':
    case 'half-week':
      return 'day';
    case 'half-day':
    case 'quarter-day':
      return 'hour';
    default:
      return unit;
  }
}

interface DateParts {
  get(date: Date, unit: PrimaryUnit): number;
  set(date: Date, unit: PrimaryUnit, value: number): void;
}

const LOCAL_PARTS: DateParts = {
  get: (date, unit) =>
    unit === 'year'
      ? date.getFullYear()
      : unit === 'month'
        ? date.getMonth()
        : unit === 'day'
          ? date.getDate()
          : unit === 'hour'
            ? date.getHours()
            : unit === 'minute'
              ? date.getMinutes()
              : unit === 'second'
                ? date.getSeconds()
                : date.getMilliseconds(),
  set: (date, unit, value) => {
    if (unit === 'year') date.setFullYear(value);
    else if (unit === 'month') date.setMonth(value);
    else if (unit === 'day') date.setDate(value);
    else if (unit === 'hour') date.setHours(value);
    else if (unit === 'minute') date.setMinutes(value);
    else if (unit === 'second') date.setSeconds(value);
    else date.setMilliseconds(value);
  },
};

const UTC_PARTS: DateParts = {
  get: (date, unit) =>
    unit === 'year'
      ? date.getUTCFullYear()
      : unit === 'month'
        ? date.getUTCMonth()
        : unit === 'day'
          ? date.getUTCDate()
          : unit === 'hour'
            ? date.getUTCHours()
            : unit === 'minute'
              ? date.getUTCMinutes()
              : unit === 'second'
                ? date.getUTCSeconds()
                : date.getUTCMilliseconds(),
  set: (date, unit, value) => {
    if (unit === 'year') date.setUTCFullYear(value);
    else if (unit === 'month') date.setUTCMonth(value);
    else if (unit === 'day') date.setUTCDate(value);
    else if (unit === 'hour') date.setUTCHours(value);
    else if (unit === 'minute') date.setUTCMinutes(value);
    else if (unit === 'second') date.setUTCSeconds(value);
    else date.setUTCMilliseconds(value);
  },
};

const UNIT_CHAIN: readonly PrimaryUnit[] = [
  'year',
  'month',
  'day',
  'hour',
  'minute',
  'second',
  'millisecond',
];

const SAME_LEFT = new Date(0);
const SAME_RIGHT = new Date(0);
const SCRATCH_DATE = new Date(0);

function sameUnit(
  unit: PrimaryUnit,
  a: number,
  b: number,
  parts: DateParts,
  utc: boolean,
): boolean {
  if (utc) {
    if (unit === 'day') return Math.floor(a / DAY) === Math.floor(b / DAY);
    if (unit === 'hour') return Math.floor(a / HOUR) === Math.floor(b / HOUR);
    if (unit === 'minute') return Math.floor(a / MINUTE) === Math.floor(b / MINUTE);
    if (unit === 'second') return Math.floor(a / SECOND) === Math.floor(b / SECOND);
    if (unit === 'millisecond') return a === b;
    SAME_LEFT.setTime(a);
    SAME_RIGHT.setTime(b);
    if (SAME_LEFT.getUTCFullYear() !== SAME_RIGHT.getUTCFullYear()) return false;
    return unit === 'year' || SAME_LEFT.getUTCMonth() === SAME_RIGHT.getUTCMonth();
  }
  SAME_LEFT.setTime(a);
  SAME_RIGHT.setTime(b);
  for (let i = 0; i < UNIT_CHAIN.length; i += 1) {
    const step = UNIT_CHAIN[i] as PrimaryUnit;
    if (parts.get(SAME_LEFT, step) !== parts.get(SAME_RIGHT, step)) return false;
    if (step === unit) return true;
  }
  return true;
}

function firstOfUnit(timestamp: number, unit: TimeUnit, parts: DateParts, utc: boolean): number {
  const primary = primaryUnit(unit);
  if (utc) {
    if (primary === 'hour') return Math.floor(timestamp / DAY) * DAY;
    if (primary === 'minute') return Math.floor(timestamp / HOUR) * HOUR;
    if (primary === 'second' || primary === 'millisecond')
      return Math.floor(timestamp / MINUTE) * MINUTE;
    SCRATCH_DATE.setTime(timestamp);
    if (primary === 'day') {
      return Date.UTC(SCRATCH_DATE.getUTCFullYear(), SCRATCH_DATE.getUTCMonth(), 1);
    }
    return Date.UTC(SCRATCH_DATE.getUTCFullYear(), 0, 1);
  }
  SCRATCH_DATE.setTime(timestamp);
  const start = UNIT_CHAIN.indexOf(primary === 'year' ? 'month' : primary);
  for (let i = start; i < UNIT_CHAIN.length; i += 1) {
    const step = UNIT_CHAIN[i] as PrimaryUnit;
    if (step === 'millisecond' || step === 'second') {
      parts.set(SCRATCH_DATE, 'second', 0);
      parts.set(SCRATCH_DATE, 'millisecond', 0);
      break;
    }
    parts.set(SCRATCH_DATE, step, step === 'day' ? 1 : 0);
  }
  return SCRATCH_DATE.getTime();
}

function unitInterval(unit: TimeUnit, approx: number): number {
  switch (primaryUnit(unit)) {
    case 'year':
      return Math.max(1, Math.round(approx / DAY / 365));
    case 'month': {
      const months = approx / (30 * DAY);
      return months > 6 ? 6 : months > 3 ? 3 : months > 2 ? 2 : 1;
    }
    case 'day': {
      const days = approx / DAY;
      return days > 16 ? 16 : days > 7.5 ? 7 : days > 3.5 ? 4 : days > 1.5 ? 2 : 1;
    }
    case 'hour': {
      const hours = approx / HOUR;
      return hours > 12 ? 12 : hours > 6 ? 6 : hours > 3.5 ? 4 : hours > 2 ? 2 : 1;
    }
    case 'minute':
    case 'second': {
      const count = approx / (unit === 'minute' ? MINUTE : SECOND);
      return count > 30
        ? 30
        : count > 20
          ? 20
          : count > 15
            ? 15
            : count > 10
              ? 10
              : count > 5
                ? 5
                : count > 2
                  ? 2
                  : 1;
    }
    default:
      return niceInterval(approx);
  }
}

interface RawTick {
  value: number;
  notAdd?: boolean;
}

function utcFixedStepMs(unit: PrimaryUnit): number {
  switch (unit) {
    case 'day':
      return DAY;
    case 'hour':
      return HOUR;
    case 'minute':
      return MINUTE;
    case 'second':
      return SECOND;
    case 'millisecond':
      return 1;
    default:
      return 0;
  }
}

function intervalTimeTicks(
  bottomUnit: TimeUnit,
  approx: number,
  parts: DateParts,
  utc: boolean,
  extent: readonly [number, number],
): TimeTick[] {
  const extentStart = extent[0];
  const extentEnd = extent[1];
  const addTicksInSpan = (
    interval: number,
    start: number,
    end: number,
    unit: PrimaryUnit,
    out: RawTick[],
  ) => {
    const limit = end < extentEnd ? end : extentEnd;
    if (utc) {
      const fixedStep = utcFixedStepMs(unit);
      if (fixedStep > 0) {
        const delta = interval * fixedStep;
        let time = start;
        while (time < end && time <= extentEnd) {
          out.push({ value: time });
          time += delta;
        }
        out.push({ value: time, notAdd: true });
        return;
      }
      SCRATCH_DATE.setTime(start);
      let time = start;
      if (unit === 'year') {
        let val = SCRATCH_DATE.getUTCFullYear();
        while (time < end && time <= extentEnd) {
          out.push({ value: time });
          val += interval;
          SCRATCH_DATE.setUTCFullYear(val);
          time = SCRATCH_DATE.getTime();
        }
      } else {
        let val = SCRATCH_DATE.getUTCMonth();
        while (time < end && time <= extentEnd) {
          out.push({ value: time });
          val += interval;
          SCRATCH_DATE.setUTCMonth(val);
          time = SCRATCH_DATE.getTime();
        }
      }
      out.push({ value: time, notAdd: true });
      return;
    }
    SCRATCH_DATE.setTime(start);
    let time = start;
    let value = parts.get(SCRATCH_DATE, unit);
    while (time < end && time <= limit) {
      out.push({ value: time });
      value += interval;
      parts.set(SCRATCH_DATE, unit, value);
      time = SCRATCH_DATE.getTime();
    }
    out.push({ value: time, notAdd: true });
  };
  const addLevelTicks = (unit: TimeUnit, lastLevel: RawTick[], levelTicks: RawTick[]) => {
    const pUnit = primaryUnit(unit);
    if (sameUnit(pUnit, extentStart, extentEnd, parts, utc)) return;
    const added: RawTick[] = [];
    const bounds = lastLevel.length
      ? lastLevel
      : [{ value: firstOfUnit(extentStart, unit, parts, utc) }, { value: extentEnd }];
    const interval = unitInterval(unit, approx);
    for (let index = 0; index < bounds.length - 1; index += 1) {
      const start = bounds[index]?.value ?? 0;
      const end = bounds[index + 1]?.value ?? 0;
      if (start === end) continue;
      addTicksInSpan(interval, start, end, pUnit, added);
      if (unit === 'year' && levelTicks.length > 1 && index === 0)
        levelTicks.unshift({ value: (levelTicks[0]?.value ?? 0) - interval });
    }
    for (let i = 0; i < added.length; i += 1) levelTicks.push(added[i] as RawTick);
  };
  const levels: RawTick[][] = [];
  let current: RawTick[] = [];
  let tickCount = 0;
  let lastLevelTickCount = 0;
  for (let index = 0; index < TIME_UNITS.length; index += 1) {
    const unit = TIME_UNITS[index] as TimeUnit;
    if (primaryUnit(unit) !== unit) continue;
    addLevelTicks(unit, levels.length > 0 ? (levels[levels.length - 1] as RawTick[]) : [], current);
    const next = TIME_UNITS[index + 1];
    if (next && primaryUnit(next) === primaryUnit(unit)) continue;
    if (current.length) {
      lastLevelTickCount = tickCount;
      current.sort((a, b) => a.value - b.value);
      const unique: RawTick[] = [];
      for (let k = 0; k < current.length; k += 1) {
        const tick = current[k] as RawTick;
        if (k === 0 || (current[k - 1] as RawTick).value !== tick.value) {
          unique.push(tick);
          if (tick.value >= extentStart && tick.value <= extentEnd) tickCount += 1;
        }
      }
      const target = (extentEnd - extentStart) / approx;
      if (tickCount > target * 1.5 && lastLevelTickCount > target / 1.5) break;
      levels.push(unique);
      if (tickCount > target || bottomUnit === unit) break;
    }
    current = [];
  }
  const inExtent: RawTick[][] = [];
  for (let i = 0; i < levels.length; i += 1) {
    const level = levels[i] as RawTick[];
    const kept: RawTick[] = [];
    for (let k = 0; k < level.length; k += 1) {
      const tick = level[k] as RawTick;
      if (!tick.notAdd && tick.value >= extentStart && tick.value <= extentEnd) kept.push(tick);
    }
    if (kept.length > 0) inExtent.push(kept);
  }
  const maxLevel = inExtent.length - 1;
  const ticks: TimeTick[] = [];
  for (let i = 0; i < inExtent.length; i += 1) {
    const level = inExtent[i] as RawTick[];
    const lvl = maxLevel - i;
    for (let k = 0; k < level.length; k += 1) {
      ticks.push({ value: (level[k] as RawTick).value, level: lvl });
    }
  }
  ticks.sort((a, b) => a.value - b.value);
  const deduped: TimeTick[] = [];
  for (let i = 0; i < ticks.length; i += 1) {
    const tick = ticks[i] as TimeTick;
    if (i === 0 || (ticks[i - 1] as TimeTick).value !== tick.value) deduped.push(tick);
  }
  return deduped;
}

/** ECharts' default number of time-axis intervals. */
export const DEFAULT_TIME_SPLIT_NUMBER = 6;

/**
 * ECharts' time-scale ticks over `extent`: the extent start (level 0), the leveled landmark
 * ticks, then the extent end (level 0). ECharts hides the first and last labels, and passes
 * each label's index in this full list to the formatter.
 */
export function timeScaleTicks(
  extent: readonly [number, number],
  { utc = false, splitNumber = DEFAULT_TIME_SPLIT_NUMBER } = {},
): TimeTick[] {
  let [start, end] = extent;
  if (!Number.isFinite(start) || !Number.isFinite(end)) return [];
  if (start === end) {
    start -= DAY;
    end += DAY;
  }
  const approx = (end - start) / splitNumber;
  let index = 0;
  while (index < SCALE_INTERVALS.length && (SCALE_INTERVALS[index]?.[1] ?? 0) < approx) index += 1;
  index = Math.min(index, SCALE_INTERVALS.length - 1);
  const bottomUnit = SCALE_INTERVALS[Math.max(index - 1, 0)]?.[0] ?? 'second';
  const inner = intervalTimeTicks(bottomUnit, approx, utc ? UTC_PARTS : LOCAL_PARTS, utc, [
    start,
    end,
  ]);
  const out = new Array<TimeTick>(inner.length + 2);
  out[0] = { value: start, level: 0 };
  for (let i = 0; i < inner.length; i += 1) out[i + 1] = inner[i] as TimeTick;
  out[inner.length + 1] = { value: end, level: 0 };
  return out;
}
