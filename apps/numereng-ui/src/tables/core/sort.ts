/**
 * Column sort state and ordering helpers shared by DataTable and SortHeader.
 *
 * USAGE:
 *   const [sort, setSort] = useState<SortState | null>(null);
 *   <SortHeader column="close" sort={sort} onSortChange={setSort}>close</SortHeader>
 *   const ordered = sortRows(rows, sort);
 */

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type SortDirection = 'asc' | 'desc';

export interface SortState {
  column: string;
  direction: SortDirection;
}

export type AriaSort = 'ascending' | 'descending' | 'none';

// --------------------------------------------------------------------------- #
// Helpers
// --------------------------------------------------------------------------- #

const COLLATOR = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

/** Clicking the active column flips it; clicking another column starts at `initial`. */
export function nextSort(
  current: SortState | null,
  column: string,
  initial: SortDirection = 'asc',
): SortState {
  if (!current || current.column !== column) return { column, direction: initial };
  return { column, direction: current.direction === 'asc' ? 'desc' : 'asc' };
}

export function ariaSort(sort: SortState | null, column: string): AriaSort {
  if (!sort || sort.column !== column) return 'none';
  return sort.direction === 'asc' ? 'ascending' : 'descending';
}

/** Ascending comparison: numbers numerically, everything else as text with numeric collation. */
export function compareValues(left: unknown, right: unknown): number {
  if (typeof left === 'number' && typeof right === 'number') return left - right;
  if (typeof left === 'boolean' && typeof right === 'boolean') return Number(left) - Number(right);
  return COLLATOR.compare(String(left), String(right));
}

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const RADIX_THRESHOLD = 256;
const RADIX_COUNTS = new Int32Array(256);

/**
 * Stable O(N) LSD radix sort of row indices by Float64 values (ascending or descending).
 * Canonicalizes `-0` to `+0` so signed zeros remain equal ties in original row order.
 */
function radixSortFloatIndices(
  nums: Float64Array,
  presentIndices: readonly number[],
  descending: boolean,
): Int32Array {
  const n = nums.length;
  const keyBuf = new ArrayBuffer(n * 8);
  const f64 = new Float64Array(keyBuf);
  const u32 = new Uint32Array(keyBuf);
  const u8 = new Uint8Array(keyBuf);
  const loOff = IS_LITTLE_ENDIAN ? 0 : 1;
  const hiOff = IS_LITTLE_ENDIAN ? 1 : 0;

  for (let i = 0; i < n; i += 1) {
    // `+ 0` maps `-0` to `+0` so both compare equal.
    f64[i] = (nums[i] as number) + 0;
  }
  for (let i = 0; i < n; i += 1) {
    const base = i * 2;
    const hi = u32[base + hiOff] as number;
    const lo = u32[base + loOff] as number;
    const mask = (hi & 0x80000000) !== 0 ? 0xffffffff : 0x80000000;
    let kHi = (hi ^ mask) >>> 0;
    let kLo = (lo ^ ((hi & 0x80000000) !== 0 ? 0xffffffff : 0)) >>> 0;
    if (descending) {
      kHi = ~kHi >>> 0;
      kLo = ~kLo >>> 0;
    }
    u32[base + hiOff] = kHi;
    u32[base + loOff] = kLo;
  }

  let src = new Int32Array(n);
  let dst = new Int32Array(n);
  for (let i = 0; i < n; i += 1) src[i] = i;

  for (let pass = 0; pass < 8; pass += 1) {
    const byteOffset = IS_LITTLE_ENDIAN ? pass : 7 - pass;
    RADIX_COUNTS.fill(0);
    let uniform = true;
    const firstByte = u8[(src[0] as number) * 8 + byteOffset] as number;
    for (let i = 0; i < n; i += 1) {
      const b = u8[(src[i] as number) * 8 + byteOffset] as number;
      if (b !== firstByte) uniform = false;
      RADIX_COUNTS[b] = (RADIX_COUNTS[b] as number) + 1;
    }
    if (uniform) continue;
    let sum = 0;
    for (let b = 0; b < 256; b += 1) {
      const c = RADIX_COUNTS[b] as number;
      RADIX_COUNTS[b] = sum;
      sum += c;
    }
    for (let i = 0; i < n; i += 1) {
      const idx = src[i] as number;
      const b = u8[idx * 8 + byteOffset] as number;
      const pos = RADIX_COUNTS[b] as number;
      RADIX_COUNTS[b] = pos + 1;
      dst[pos] = idx;
    }
    const tmp = src;
    src = dst;
    dst = tmp;
  }

  // Map compacted present positions back to original row indices.
  for (let i = 0; i < n; i += 1) {
    src[i] = presentIndices[src[i] as number] as number;
  }
  return src;
}

/**
 * Stable copy of `rows` ordered by `getValue` (or `row[sort.column]`); missing values
 * (null/undefined/NaN) sort last either way.
 */
export function sortRowsBy<T>(
  rows: readonly T[],
  direction: SortDirection,
  getValue: (row: T) => unknown,
): T[] {
  const len = rows.length;
  if (len <= 1) return [...rows];
  const sign = direction === 'asc' ? 1 : -1;

  // Partition present vs missing in one pass and detect homogeneous number/string columns.
  const presentIndices: number[] = [];
  const presentValues: unknown[] = [];
  const missingIndices: number[] = [];
  let allNumbers = true;
  let allStrings = true;

  for (let i = 0; i < len; i += 1) {
    const val = getValue(rows[i] as T);
    if (val === null || val === undefined || (typeof val === 'number' && Number.isNaN(val))) {
      missingIndices.push(i);
      continue;
    }
    if (allNumbers && typeof val !== 'number') allNumbers = false;
    if (allStrings && typeof val !== 'string') allStrings = false;
    presentIndices.push(i);
    presentValues.push(val);
  }

  const pCount = presentIndices.length;
  const out = new Array<T>(len);

  if (pCount > 1) {
    if (allNumbers) {
      const nums = new Float64Array(pCount);
      for (let i = 0; i < pCount; i += 1) nums[i] = presentValues[i] as number;
      if (pCount >= RADIX_THRESHOLD) {
        const sortedRowIndices = radixSortFloatIndices(nums, presentIndices, sign < 0);
        for (let i = 0; i < pCount; i += 1) {
          out[i] = rows[sortedRowIndices[i] as number] as T;
        }
      } else {
        const order = new Array<number>(pCount);
        for (let i = 0; i < pCount; i += 1) order[i] = i;
        if (sign === 1) {
          order.sort((a, b) => (nums[a] as number) - (nums[b] as number));
        } else {
          order.sort((a, b) => (nums[b] as number) - (nums[a] as number));
        }
        for (let i = 0; i < pCount; i += 1) {
          out[i] = rows[presentIndices[order[i] as number] as number] as T;
        }
      }
    } else if (allStrings) {
      // Deduplicate unique strings so ICU numeric collation runs only on unique keys,
      // then scatter rows stably via O(N) counting sort.
      const uniqueMap = new Map<string, number>();
      const uniqueStrings: string[] = [];
      const rowKeyIds = new Int32Array(pCount);
      let hitCardinalityCap = false;
      const cap = Math.floor(pCount * 0.75);

      for (let i = 0; i < pCount; i += 1) {
        const str = presentValues[i] as string;
        let id = uniqueMap.get(str);
        if (id === undefined) {
          id = uniqueStrings.length;
          if (id >= cap) {
            hitCardinalityCap = true;
            break;
          }
          uniqueMap.set(str, id);
          uniqueStrings.push(str);
        }
        rowKeyIds[i] = id;
      }

      if (!hitCardinalityCap) {
        const uCount = uniqueStrings.length;
        const uniqueOrder = new Array<number>(uCount);
        for (let i = 0; i < uCount; i += 1) uniqueOrder[i] = i;
        uniqueOrder.sort(
          (a, b) => COLLATOR.compare(uniqueStrings[a] as string, uniqueStrings[b] as string) * sign,
        );
        // Merge collation-equivalent strings (e.g. 'a' and 'A' under sensitivity: 'base') into one
        // bucket so ties keep original row order rather than grouping by exact spelling!
        const rankOf = new Int32Array(uCount);
        let bucketCount = 0;
        for (let r = 0; r < uCount; r += 1) {
          const curId = uniqueOrder[r] as number;
          if (r > 0) {
            const prevId = uniqueOrder[r - 1] as number;
            if (
              COLLATOR.compare(uniqueStrings[prevId] as string, uniqueStrings[curId] as string) !==
              0
            ) {
              bucketCount += 1;
            }
          }
          rankOf[curId] = bucketCount;
        }
        bucketCount += 1;
        const counts = new Int32Array(bucketCount);
        for (let i = 0; i < pCount; i += 1) {
          const b = rankOf[rowKeyIds[i] as number] as number;
          counts[b] = (counts[b] as number) + 1;
        }
        const offsets = new Int32Array(bucketCount);
        let acc = 0;
        for (let b = 0; b < bucketCount; b += 1) {
          offsets[b] = acc;
          acc += counts[b] as number;
        }
        for (let i = 0; i < pCount; i += 1) {
          const b = rankOf[rowKeyIds[i] as number] as number;
          const pos = offsets[b] as number;
          offsets[b] = pos + 1;
          out[pos] = rows[presentIndices[i] as number] as T;
        }
      } else {
        const order = new Array<number>(pCount);
        for (let i = 0; i < pCount; i += 1) order[i] = i;
        order.sort((a, b) => {
          const sa = presentValues[a] as string;
          const sb = presentValues[b] as string;
          if (sa === sb) return 0;
          return COLLATOR.compare(sa, sb) * sign;
        });
        for (let i = 0; i < pCount; i += 1) {
          out[i] = rows[presentIndices[order[i] as number] as number] as T;
        }
      }
    } else {
      const order = new Array<number>(pCount);
      for (let i = 0; i < pCount; i += 1) order[i] = i;
      order.sort((a, b) => compareValues(presentValues[a], presentValues[b]) * sign);
      for (let i = 0; i < pCount; i += 1) {
        out[i] = rows[presentIndices[order[i] as number] as number] as T;
      }
    }
  } else if (pCount === 1) {
    out[0] = rows[presentIndices[0] as number] as T;
  }

  for (let i = 0; i < missingIndices.length; i += 1) {
    out[pCount + i] = rows[missingIndices[i] as number] as T;
  }
  return out;
}

/** Stable copy of `rows` ordered by `sort`; missing values (null/undefined/NaN) sort last either way. */
export function sortRows<T extends Record<string, unknown>>(
  rows: readonly T[],
  sort: SortState | null,
): T[] {
  if (!sort) return [...rows];
  const column = sort.column;
  return sortRowsBy(rows, sort.direction, (row) => row[column]);
}
