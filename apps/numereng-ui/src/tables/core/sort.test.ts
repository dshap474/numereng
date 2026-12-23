/**
 * Unit tests for the shared table sort helpers.
 *
 * USAGE:
 *   pnpm exec vitest run src/tables/core/sort.test.ts
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { describe, expect, it } from 'vitest';

import { ariaSort, compareValues, nextSort, sortRows } from './sort';

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('nextSort', () => {
  it('starts a new column at the initial direction', () => {
    expect(nextSort(null, 'close')).toEqual({ column: 'close', direction: 'asc' });
    expect(nextSort({ column: 'asset', direction: 'asc' }, 'close', 'desc')).toEqual({
      column: 'close',
      direction: 'desc',
    });
  });

  it('flips the active column', () => {
    expect(nextSort({ column: 'close', direction: 'desc' }, 'close')).toEqual({
      column: 'close',
      direction: 'asc',
    });
    expect(nextSort({ column: 'close', direction: 'asc' }, 'close')).toEqual({
      column: 'close',
      direction: 'desc',
    });
  });
});

describe('ariaSort', () => {
  it('maps the active column direction and none otherwise', () => {
    expect(ariaSort(null, 'close')).toBe('none');
    expect(ariaSort({ column: 'close', direction: 'asc' }, 'close')).toBe('ascending');
    expect(ariaSort({ column: 'close', direction: 'desc' }, 'close')).toBe('descending');
    expect(ariaSort({ column: 'close', direction: 'desc' }, 'asset')).toBe('none');
  });
});

describe('compareValues', () => {
  it('orders numbers numerically and text with numeric collation', () => {
    expect(compareValues(2, 10)).toBeLessThan(0);
    expect(compareValues('item2', 'item10')).toBeLessThan(0);
    expect(compareValues('b', 'A')).toBeGreaterThan(0);
  });
});

describe('sortRows', () => {
  const rows = [
    { asset: 'ETH', close: 3 },
    { asset: 'BTC', close: null },
    { asset: 'SOL', close: 1 },
    { asset: 'ADA', close: 3 },
  ];

  it('returns a copy in source order without a sort', () => {
    const out = sortRows(rows, null);
    expect(out).toEqual(rows);
    expect(out).not.toBe(rows);
  });

  it('sorts descending with missing values last and stable ties', () => {
    expect(sortRows(rows, { column: 'close', direction: 'desc' }).map((r) => r.asset)).toEqual([
      'ETH',
      'ADA',
      'SOL',
      'BTC',
    ]);
  });

  it('sorts ascending with missing values still last', () => {
    expect(sortRows(rows, { column: 'close', direction: 'asc' }).map((r) => r.asset)).toEqual([
      'SOL',
      'ETH',
      'ADA',
      'BTC',
    ]);
    expect(sortRows(rows, { column: 'asset', direction: 'asc' }).map((r) => r.asset)).toEqual([
      'ADA',
      'BTC',
      'ETH',
      'SOL',
    ]);
  });

  it('sorts large numeric columns stably across negatives, signed zeros, infinities, and missing values', () => {
    const special: Array<{ id: number; v: number | null | undefined }> = [
      { id: 0, v: Number.POSITIVE_INFINITY },
      { id: 1, v: -0 },
      { id: 2, v: null },
      { id: 3, v: 0 },
      { id: 4, v: Number.NEGATIVE_INFINITY },
      { id: 5, v: Number.NaN },
      { id: 6, v: -0 },
      { id: 7, v: undefined },
      { id: 8, v: -123.456 },
      { id: 9, v: 123.456 },
    ];
    for (let i = 10; i < 400; i += 1) {
      special.push({ id: i, v: ((i * 73) % 97) - 48 + ((i % 3) - 1) * 0.25 });
    }

    const asc = sortRows(special, { column: 'v', direction: 'asc' });
    const desc = sortRows(special, { column: 'v', direction: 'desc' });

    // Missing values (null, NaN, undefined) always land last in original order.
    expect(asc.slice(-3).map((r) => r.id)).toEqual([2, 5, 7]);
    expect(desc.slice(-3).map((r) => r.id)).toEqual([2, 5, 7]);

    // Check monotonic numeric order and tie stability (including -0 vs +0).
    const ascPresent = asc.slice(0, -3);
    expect(ascPresent[0]?.v).toBe(Number.NEGATIVE_INFINITY);
    expect(ascPresent.at(-1)?.v).toBe(Number.POSITIVE_INFINITY);
    for (let i = 1; i < ascPresent.length; i += 1) {
      const prev = ascPresent[i - 1];
      const curr = ascPresent[i];
      if (!prev || !curr) throw new Error('missing row');
      expect((prev.v as number) <= (curr.v as number)).toBe(true);
      if (prev.v === curr.v) expect(prev.id).toBeLessThan(curr.id);
    }
    const zeroOrderAsc = ascPresent.filter((r) => r.v === 0).map((r) => r.id);
    expect(zeroOrderAsc.slice(0, 3)).toEqual([1, 3, 6]);

    const descPresent = desc.slice(0, -3);
    expect(descPresent[0]?.v).toBe(Number.POSITIVE_INFINITY);
    expect(descPresent.at(-1)?.v).toBe(Number.NEGATIVE_INFINITY);
    for (let i = 1; i < descPresent.length; i += 1) {
      const prev = descPresent[i - 1];
      const curr = descPresent[i];
      if (!prev || !curr) throw new Error('missing row');
      expect((prev.v as number) >= (curr.v as number)).toBe(true);
      if (prev.v === curr.v) expect(prev.id).toBeLessThan(curr.id);
    }
    const zeroOrderDesc = descPresent.filter((r) => r.v === 0).map((r) => r.id);
    expect(zeroOrderDesc.slice(0, 3)).toEqual([1, 3, 6]);
  });

  it('preserves tie stability across case variants and numeric collation on large string columns', () => {
    const lowCard = Array.from({ length: 400 }, (_, i) => ({
      id: i,
      key: i % 4 === 0 ? 'item10' : i % 4 === 1 ? 'ITEM2' : i % 4 === 2 ? 'item2' : 'Item10',
    }));
    const sortedLow = sortRows(lowCard, { column: 'key', direction: 'asc' });
    const item2Ids = sortedLow.slice(0, 200).map((r) => r.id);
    const item10Ids = sortedLow.slice(200).map((r) => r.id);
    // 'ITEM2' and 'item2' collate equal under base sensitivity, so row ids stay strictly increasing.
    for (let i = 1; i < item2Ids.length; i += 1) {
      expect(item2Ids[i - 1] ?? -1).toBeLessThan(item2Ids[i] ?? -1);
    }
    for (let i = 1; i < item10Ids.length; i += 1) {
      expect(item10Ids[i - 1] ?? -1).toBeLessThan(item10Ids[i] ?? -1);
    }

    const highCard = Array.from({ length: 400 }, (_, i) => ({
      id: i,
      key: `sym-${399 - i}`,
    }));
    const sortedHigh = sortRows(highCard, { column: 'key', direction: 'asc' });
    expect(sortedHigh[0]?.key).toBe('sym-0');
    expect(sortedHigh[2]?.key).toBe('sym-2');
    expect(sortedHigh[10]?.key).toBe('sym-10');
    expect(sortedHigh.at(-1)?.key).toBe('sym-399');
  });
});
