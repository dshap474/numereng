/**
 * Pure display transforms for the execution tape: one time grain per window, trades merged
 * into that grain, sampled depth merged into rectangles, and right-edge label placement.
 *
 * USAGE:
 *   const grain = tapeGrainMs(spanMs);
 *   const bubbles = mergeTrades(trades, grain);
 *   const cells = depthCells(books, grain, endTime);
 */

// --------------------------------------------------------------------------- #
// Contracts: every time is epoch milliseconds
// --------------------------------------------------------------------------- #

export interface ExecutionTapeTrade {
  time: number;
  price: number;
  /** Notional or quantity; bubbles compare trades with each other, so any one unit works. */
  size: number;
  /** The side that crossed the spread. */
  side: 'buy' | 'sell';
}

export interface ExecutionTapeQuote {
  time: number;
  bid: number;
  ask: number;
}

export interface ExecutionTapeBook {
  time: number;
  bids: readonly (readonly [number, number])[];
  asks: readonly (readonly [number, number])[];
}

export interface MergedTrade extends ExecutionTapeTrade {
  count: number;
}

export interface DepthCell {
  start: number;
  end: number;
  low: number;
  high: number;
  /** 1..DEPTH_SHADES; quantized so a level that barely changes stays one rectangle. */
  shade: number;
}

export interface TapeTag {
  value: number;
  y: number;
  text: string;
  color: string;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

export const DEPTH_SHADES = 6;
/** Bubbles and depth columns across the plot, so a long run stays light and readable. */
const TARGET_COLUMNS = 320;
const GRAINS_MS = [50, 100, 250, 500, 1000, 2000, 5000, 10_000, 30_000, 60_000];
const SIZE_QUANTILE = 0.98;

// --------------------------------------------------------------------------- #
// Grain and scale
// --------------------------------------------------------------------------- #

/** Grains come from a fixed ladder, so bubbles do not reshuffle on every update. */
export function tapeGrainMs(spanMs: number): number {
  const wanted = spanMs / TARGET_COLUMNS;
  return GRAINS_MS.find((grain) => grain >= wanted) ?? GRAINS_MS.at(-1) ?? 1000;
}

/** Iterative quickselect returning the k-th smallest element in `arr` (mutates `arr`). */
function quickselect(arr: Float64Array, k: number): number {
  let left = 0;
  let right = arr.length - 1;
  while (left < right) {
    const mid = (left + right) >>> 1;
    // Median-of-three pivot avoids quadratic worst case on sorted/nearly-sorted sizes.
    let a = arr[left] as number;
    let b = arr[mid] as number;
    const c = arr[right] as number;
    if (a > b) {
      arr[left] = b;
      arr[mid] = a;
      const tmp = a;
      a = b;
      b = tmp;
    }
    if (b > c) {
      arr[mid] = c;
      arr[right] = b;
      b = c;
      if (a > b) {
        arr[left] = b;
        arr[mid] = a;
      }
    }
    const pivot = arr[mid] as number;
    let i = left;
    let j = right;
    while (i <= j) {
      while ((arr[i] as number) < pivot) i += 1;
      while ((arr[j] as number) > pivot) j -= 1;
      if (i <= j) {
        const tmp = arr[i] as number;
        arr[i] = arr[j] as number;
        arr[j] = tmp;
        i += 1;
        j -= 1;
      }
    }
    if (k <= j) right = j;
    else if (k >= i) left = i;
    else return arr[k] as number;
  }
  return arr[k] as number;
}

/** A high quantile rather than the maximum, so one whale does not shrink every other mark. */
export function sizeCeiling(sizes: readonly number[] | Float64Array): number {
  const len = sizes.length;
  if (len === 0) return 1;
  const copy = new Float64Array(len);
  for (let i = 0; i < len; i += 1) copy[i] = sizes[i] as number;
  const k = Math.floor((len - 1) * SIZE_QUANTILE);
  return quickselect(copy, k) || 1;
}

/** Marks are compared by area, so diameter follows the square root of size. */
export function markDiameter(size: number, ceiling: number, min: number, max: number): number {
  return min + (max - min) * Math.sqrt(Math.min(1, Math.max(0, size) / ceiling));
}

// --------------------------------------------------------------------------- #
// Trades
// --------------------------------------------------------------------------- #

/** Trades in one grain at one price on one side are one bubble. */
export function mergeTrades(
  trades: readonly ExecutionTapeTrade[],
  grainMs: number,
): readonly MergedTrade[] {
  const len = trades.length;
  if (len === 0) return [];
  const invGrain = 1 / grainMs;
  const out: MergedTrade[] = [];

  // Fast path: trades arrive in non-decreasing bucket order -> reuse just two small price maps
  // instead of allocating a new Map per time bucket.
  let sorted = true;
  let prevBucket = Math.floor((trades[0] as ExecutionTapeTrade).time * invGrain);
  const curBuy = new Map<number, MergedTrade>();
  const curSell = new Map<number, MergedTrade>();
  let i = 0;

  for (; i < len; i += 1) {
    const trade = trades[i] as ExecutionTapeTrade;
    const bucket = Math.floor(trade.time * invGrain);
    if (bucket < prevBucket) {
      sorted = false;
      break;
    }
    if (bucket !== prevBucket) {
      curBuy.clear();
      curSell.clear();
      prevBucket = bucket;
    }
    const priceMap = trade.side === 'buy' ? curBuy : curSell;
    const existing = priceMap.get(trade.price);
    if (existing) {
      existing.size += trade.size;
      existing.count += 1;
    } else {
      const entry: MergedTrade = {
        time: trade.time,
        price: trade.price,
        size: trade.size,
        side: trade.side,
        count: 1,
      };
      priceMap.set(trade.price, entry);
      out.push(entry);
    }
  }
  if (sorted) return out;

  // Fallback for out-of-order trades: rebuild into per-bucket numeric maps preserving order.
  out.length = 0;
  const buyBuckets = new Map<number, Map<number, MergedTrade>>();
  const sellBuckets = new Map<number, Map<number, MergedTrade>>();
  for (let k = 0; k < len; k += 1) {
    const trade = trades[k] as ExecutionTapeTrade;
    const bucket = Math.floor(trade.time * invGrain);
    const buckets = trade.side === 'buy' ? buyBuckets : sellBuckets;
    let priceMap = buckets.get(bucket);
    if (!priceMap) {
      priceMap = new Map<number, MergedTrade>();
      buckets.set(bucket, priceMap);
    }
    const existing = priceMap.get(trade.price);
    if (existing) {
      existing.size += trade.size;
      existing.count += 1;
    } else {
      const entry: MergedTrade = {
        time: trade.time,
        price: trade.price,
        size: trade.size,
        side: trade.side,
        count: 1,
      };
      priceMap.set(trade.price, entry);
      out.push(entry);
    }
  }
  return out;
}

// --------------------------------------------------------------------------- #
// Depth
// --------------------------------------------------------------------------- #

function minSideStep(side: readonly (readonly [number, number])[], current: number): number {
  let step = current;
  for (let index = 1; index < side.length; index += 1) {
    const gap = Math.abs((side[index]?.[0] ?? 0) - (side[index - 1]?.[0] ?? 0));
    if (gap > 0 && gap < step) step = gap;
  }
  return step;
}

/** The smallest gap between neighbouring levels: the height of one price level on screen. */
export function levelStep(books: readonly ExecutionTapeBook[]): number | null {
  let step = Number.POSITIVE_INFINITY;
  for (let i = 0; i < books.length; i += 1) {
    const book = books[i] as ExecutionTapeBook;
    step = minSideStep(book.bids, step);
    step = minSideStep(book.asks, step);
  }
  return Number.isFinite(step) ? step : null;
}

export function depthCells(
  books: readonly ExecutionTapeBook[],
  grainMs: number,
  endTime: number,
): readonly DepthCell[] {
  const step = levelStep(books);
  if (step === null) return [];
  const invGrain = 1 / grainMs;
  const columns = new Map<number, ExecutionTapeBook>();
  for (let i = 0; i < books.length; i += 1) {
    const book = books[i] as ExecutionTapeBook;
    columns.set(Math.floor(book.time * invGrain), book);
  }
  const sampled = [...columns.values()];
  let totalLevels = 0;
  for (let i = 0; i < sampled.length; i += 1) {
    const book = sampled[i] as ExecutionTapeBook;
    totalLevels += book.bids.length + book.asks.length;
  }
  const allSizes = new Float64Array(totalLevels);
  let sizeCursor = 0;
  for (let i = 0; i < sampled.length; i += 1) {
    const book = sampled[i] as ExecutionTapeBook;
    for (let j = 0; j < book.bids.length; j += 1) {
      allSizes[sizeCursor++] = (book.bids[j] as readonly [number, number])[1];
    }
    for (let j = 0; j < book.asks.length; j += 1) {
      allSizes[sizeCursor++] = (book.asks[j] as readonly [number, number])[1];
    }
  }
  const ceiling =
    totalLevels === 0
      ? 1
      : quickselect(allSizes, Math.floor((totalLevels - 1) * SIZE_QUANTILE)) || 1;
  const invCeiling = 1 / ceiling;
  const halfStep = step * 0.5;
  const cells: DepthCell[] = [];
  let open = new Map<number, DepthCell>();
  let next = new Map<number, DepthCell>();

  const processLevels = (
    levels: readonly (readonly [number, number])[],
    start: number,
    end: number,
  ) => {
    for (let j = 0; j < levels.length; j += 1) {
      const level = levels[j] as readonly [number, number];
      const price = level[0];
      const ratio = level[1] * invCeiling;
      const shade = Math.max(1, Math.round(Math.sqrt(ratio < 1 ? ratio : 1) * DEPTH_SHADES));
      const running = open.get(price);
      if (running !== undefined && running.shade === shade) {
        running.end = end;
        next.set(price, running);
      } else {
        const cell: DepthCell = {
          start,
          end,
          low: price - halfStep,
          high: price + halfStep,
          shade,
        };
        cells.push(cell);
        next.set(price, cell);
      }
    }
  };

  for (let index = 0; index < sampled.length; index += 1) {
    const book = sampled[index] as ExecutionTapeBook;
    const end = sampled[index + 1]?.time ?? endTime;
    next.clear();
    processLevels(book.bids, book.time, end);
    processLevels(book.asks, book.time, end);
    const swap = open;
    open = next;
    next = swap;
  }
  return cells;
}

// --------------------------------------------------------------------------- #
// Right-edge tags
// --------------------------------------------------------------------------- #

/** Spread labels apart top-down so close prices stay legible, then keep them inside the plot. */
export function placeTags(
  tags: readonly TapeTag[],
  gap: number,
  top: number,
  bottom: number,
): readonly TapeTag[] {
  const placed = [...tags].sort((a, b) => a.y - b.y).map((tag) => ({ ...tag }));
  placed.forEach((tag, index) => {
    const previous = placed[index - 1];
    tag.y = Math.max(previous ? previous.y + gap : top, tag.y);
  });
  for (let index = placed.length - 1; index >= 0; index -= 1) {
    const tag = placed[index];
    if (!tag) continue;
    const below = placed[index + 1];
    tag.y = Math.min(below ? below.y - gap : bottom, tag.y);
  }
  return placed;
}
