/**
 * Deterministic synthetic data for the chart gallery: seeded random walks, regimes,
 * order books and execution tapes. Every value is a pure function of its seed, so the
 * gallery renders the same pixels on every load (the long-term visual check).
 *
 * USAGE:
 *   const values = walk(7, 240, 100, 0.03);
 *   const points = dailyPoints(values);           // NumerengPoint[] from 2026-01-01 UTC
 *   const book = syntheticBook('time');           // orderbook heatmap fixture
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { NumerengPoint } from 'numereng-ui/charts';
import type { ExecutionTapeBook, ExecutionTapeTrade } from 'numereng-ui/charts/execution';
import type {
  OrderbookCandle,
  OrderbookHeatmapData,
  OrderbookHistoricalScale,
  OrderbookLevel,
} from 'numereng-ui/charts/orderbook';

// --------------------------------------------------------------------------- #
// Primitives
// --------------------------------------------------------------------------- #

export const DAY_MS = 86_400_000;
export const MINUTE_MS = 60_000;
export const GALLERY_START = Date.UTC(2026, 0, 1);

/** Park-Miller generator: uniform values in (0, 1), fully determined by the seed. */
export function rng(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state * 16807) % 2147483647;
    return state / 2147483647;
  };
}

/** Multiplicative random walk with a small upward drift. */
export function walk(seed: number, length: number, start: number, step: number): number[] {
  const random = rng(seed);
  let value = start;
  const out: number[] = [];
  for (let i = 0; i < length; i += 1) {
    value *= 1 + (random() - 0.48) * step;
    out.push(value);
  }
  return out;
}

/** One point per day from `start`; `null` values stay gaps. */
export function dailyPoints(
  values: readonly (number | null)[],
  start = GALLERY_START,
  stepMs = DAY_MS,
): NumerengPoint[] {
  return values.map((value, index) => ({ date: new Date(start + index * stepMs), value }));
}

/** Running return of a walk: value / first - 1. */
export function toReturns(values: readonly number[]): number[] {
  const first = values[0] ?? 1;
  return values.map((value) => value / first - 1);
}

// --------------------------------------------------------------------------- #
// Order book
// --------------------------------------------------------------------------- #

export interface GalleryBook {
  data: OrderbookHeatmapData;
  candles: OrderbookCandle[] | undefined;
  historical: OrderbookHistoricalScale;
  levels: OrderbookLevel[];
}

const PRICE_STEP = 100;
const BOOK_START = Date.UTC(2026, 9, 5, 0) / 1000;

/** A 24h book (180 snapshots x 120 bins), or 10 minutes of 1-second candles. */
export function syntheticBook(mode: 'time' | 'candles'): GalleryBook {
  const random = rng(mode === 'time' ? 41 : 43);
  const snapshots = mode === 'time' ? 180 : 120;
  const gap = mode === 'time' ? 480 : 5;
  const bins = 120;
  const band = 20;
  let mid = 62_000;
  const book: { timestamp: number; midprice: number }[] = [];
  for (let i = 0; i < snapshots; i += 1) {
    mid += (random() - 0.5) * PRICE_STEP * 1.5;
    book.push({ timestamp: BOOK_START + i * gap, midprice: mid });
  }
  const priceMin = Math.round(62_000 - (bins / 2) * PRICE_STEP);
  const cells: [number, number, number, number, number][] = [];
  const sizes: number[] = [];
  book.forEach((snapshot, index) => {
    const midBin = Math.floor((snapshot.midprice - priceMin) / PRICE_STEP);
    for (let bin = Math.max(0, midBin - band); bin <= Math.min(bins - 1, midBin + band); bin += 1) {
      const distance = Math.abs(bin - midBin);
      const wall = (bin * 7 + index) % 37 === 0 ? 6 : 1;
      const size = Math.round((random() * 4 + 1) * wall * (1 + distance / 6) * 100) / 100;
      const bids = bin < midBin ? size : 0;
      cells.push([index, bin, size, bids, size - bids]);
      sizes.push(size);
    }
  });
  sizes.sort((a, b) => a - b);
  const quantile = (q: number) => sizes[Math.floor(q * (sizes.length - 1))] ?? 0;
  const candles =
    mode === 'candles'
      ? book.map((snapshot, index) => {
          const open = book[index - 1]?.midprice ?? snapshot.midprice;
          const close = snapshot.midprice;
          const wick = random() * PRICE_STEP * 0.6;
          return {
            timestamp: snapshot.timestamp * 1000,
            open,
            close,
            low: Math.min(open, close) - wick,
            high: Math.max(open, close) + wick,
            volume: Math.round(random() * 5000) / 1000,
          };
        })
      : undefined;
  const last = book.at(-1)?.midprice ?? mid;
  const levels: OrderbookLevel[] = Array.from({ length: 40 }, (_, i) => {
    const side = i < 20 ? ('bid' as const) : ('ask' as const);
    const offset = (i % 20) + 1;
    return {
      side,
      price: side === 'bid' ? last - offset * 25 : last + offset * 25,
      size: Math.round((1 + random() * 6 + offset / 4) * 100) / 100,
    };
  });
  return {
    data: { snapshots: book, cells, price_min: priceMin, price_step: PRICE_STEP, price_bins: bins },
    candles,
    historical: {
      p50: quantile(0.5),
      p90: quantile(0.9),
      p95: quantile(0.95),
      p99: quantile(0.99),
      priceStep: PRICE_STEP,
    },
    levels,
  };
}

// --------------------------------------------------------------------------- #
// Execution tape
// --------------------------------------------------------------------------- #

export interface GalleryTape {
  trades: ExecutionTapeTrade[];
  quotes: { time: number; bid: number; ask: number }[];
  depth: ExecutionTapeBook[];
  order: { time: number; price: number | null }[];
  fills: { time: number; price: number; size: number }[];
  progress: { time: number; value: number }[];
}

const TAPE_START = Date.UTC(2026, 9, 5, 14, 30);

/** Ten minutes of trades, quotes and a resting buy order filling in four clips. */
export function syntheticTape(): GalleryTape {
  const random = rng(97);
  const trades: ExecutionTapeTrade[] = [];
  const quotes: GalleryTape['quotes'] = [];
  const depth: ExecutionTapeBook[] = [];
  let mid = 62_400;
  for (let i = 0; i < 600; i += 2) {
    const time = TAPE_START + i * 1000;
    mid += (random() - 0.5) * 6;
    quotes.push({ time, bid: mid - 0.5, ask: mid + 0.5 });
    if (i % 6 === 0) {
      trades.push({
        time,
        price: mid + (random() - 0.5),
        size: Math.round(random() * 2000) / 100,
        side: random() > 0.5 ? 'buy' : 'sell',
      });
    }
    if (i % 20 === 0) {
      depth.push({
        time,
        bids: Array.from({ length: 6 }, (_, k) => [mid - 0.5 - k * 2, 1 + random() * 8] as const),
        asks: Array.from({ length: 6 }, (_, k) => [mid + 0.5 + k * 2, 1 + random() * 8] as const),
      });
    }
  }
  const order = quotes
    .filter((_, index) => index % 10 === 0)
    .map((quote, index) => ({ time: quote.time, price: index < 25 ? quote.bid : null }));
  const fills = [60, 150, 260, 420].map((second, index) => ({
    time: TAPE_START + second * 1000,
    price: (quotes[second / 2]?.bid ?? mid) - index * 0.2,
    size: 0.25 + index * 0.1,
  }));
  let filled = 0;
  const progress = fills.map((fill) => {
    filled += fill.size;
    return { time: fill.time, value: filled / 1.6 };
  });
  return { trades, quotes, depth, order, fills, progress };
}
