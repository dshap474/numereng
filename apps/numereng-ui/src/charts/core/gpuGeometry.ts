/**
 * Polyline geometry for the WebGPU charts: ChartGPU strokes straight segments only, so
 * steps, ECharts' monotone smoothing and dash patterns are built here on the CPU into
 * interleaved `[x0, y0, x1, y1, ...]` Float32Arrays, with NaN y marking a break.
 *
 * Inputs are plot units (x and y in [0, 1] across the plot); smoothing and steps are
 * affine-invariant, so they are computed once per data change. Dashes depend on the plot's
 * pixel size and are recomputed on resize.
 *
 * USAGE:
 *   const line = linePolyline(xs, ys, 'smooth');           // Float32Array, NaN breaks
 *   const dashed = dashPolyline(line, width, height, [6, 3]);
 *   const capped = extendPolylineEnds(line, width, height, 1.5);   // round-cap reach
 */

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type NumerengPolylineMode = 'linear' | 'step-end' | 'step-start' | 'smooth';

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** ECharts' default smoothing strength (a boolean smooth). */
const SMOOTHNESS = 0.5;
/** Bezier pieces per segment on sparse data; dense data is visually straight already. */
const MAX_CURVE_PIECES = 16;
const CURVE_BUDGET = 24_000;

// --------------------------------------------------------------------------- #
// Builders
// --------------------------------------------------------------------------- #

function isBreak(x: number, y: number): boolean {
  return Number.isNaN(x) || Number.isNaN(y);
}

/** Steps as ECharts' turnPointsIntoStep inserts them, including its gap handling. */
function stepPolyline(xs: ArrayLike<number>, ys: ArrayLike<number>, end: boolean): Float32Array {
  const count = xs.length;
  if (count === 0) return new Float32Array(0);
  const out = new Float32Array(Math.max(0, count * 4 - 2));
  let cursor = 0;
  for (let index = 0; index < count - 1; index += 1) {
    const x = xs[index] as number;
    const y = ys[index] as number;
    out[cursor++] = x;
    out[cursor++] = y;
    out[cursor++] = end ? (xs[index + 1] as number) : x;
    out[cursor++] = end ? y : (ys[index + 1] as number);
  }
  out[cursor++] = xs[count - 1] as number;
  out[cursor++] = ys[count - 1] as number;
  return out;
}

function straightPolyline(xs: ArrayLike<number>, ys: ArrayLike<number>): Float32Array {
  const out = new Float32Array(xs.length * 2);
  for (let index = 0; index < xs.length; index += 1) {
    out[index * 2] = xs[index] as number;
    out[index * 2 + 1] = ys[index] as number;
  }
  return out;
}

/**
 * ECharts' monotone-x smoothing (`smoothMonotone: 'x'`): each segment is a cubic Bezier whose control
 * points sit level with its ends, half the neighbouring x gaps away, so a curve never
 * overshoots a local extreme. Sampled into straight pieces.
 */
function smoothPolyline(xs: ArrayLike<number>, ys: ArrayLike<number>): Float32Array {
  const count = xs.length;
  if (count === 0) return new Float32Array(0);
  const pieces = Math.max(
    1,
    Math.min(MAX_CURVE_PIECES, Math.floor(CURVE_BUDGET / Math.max(1, count))),
  );
  // Precompute Bernstein cubic basis weights once for this `pieces` count.
  const basisA = new Float64Array(pieces);
  const basisB = new Float64Array(pieces);
  const basisC = new Float64Array(pieces);
  const basisD = new Float64Array(pieces);
  const basisCD = new Float64Array(pieces);
  const invPieces = 1 / pieces;
  for (let piece = 0; piece < pieces; piece += 1) {
    const t = (piece + 1) * invPieces;
    const u = 1 - t;
    const uu = u * u;
    const tt = t * t;
    basisA[piece] = uu * u;
    basisB[piece] = 3 * uu * t;
    const c = 3 * u * tt;
    const d = tt * t;
    basisC[piece] = c;
    basisD[piece] = d;
    basisCD[piece] = c + d;
  }

  const out = new Float32Array((count * pieces + count) * 2);
  let cursor = 0;
  let previousBreak = true;
  let cp0x = 0;
  let cp0y = 0;
  for (let index = 0; index < count; index += 1) {
    const x = xs[index] as number;
    const y = ys[index] as number;
    if (Number.isNaN(x) || Number.isNaN(y)) {
      if (!previousBreak) {
        out[cursor] = Number.NaN;
        out[cursor + 1] = Number.NaN;
        cursor += 2;
      }
      previousBreak = true;
      continue;
    }
    const nextIndex = index + 1;
    const nextX = nextIndex < count ? (xs[nextIndex] as number) : Number.NaN;
    const nextY = nextIndex < count ? (ys[nextIndex] as number) : Number.NaN;
    const last = nextIndex >= count || Number.isNaN(nextX) || Number.isNaN(nextY);
    if (previousBreak) {
      // A run's first control point is its first point, as ECharts' moveTo leaves it.
      out[cursor] = x;
      out[cursor + 1] = y;
      cursor += 2;
      cp0x = x;
      cp0y = y;
      previousBreak = false;
      continue;
    }
    const prevX = xs[index - 1] as number;
    const prevY = ys[index - 1] as number;
    let cp1x = x;
    let nextCp0x = x;
    if (!last) {
      const direction = nextX - prevX > 0 ? 1 : -1;
      cp1x = x - direction * Math.abs(x - prevX) * SMOOTHNESS;
      nextCp0x = x + direction * Math.abs(nextX - x) * SMOOTHNESS;
    }
    for (let piece = 0; piece < pieces; piece += 1) {
      const a = basisA[piece] as number;
      const b = basisB[piece] as number;
      out[cursor] =
        a * prevX + b * cp0x + (basisC[piece] as number) * cp1x + (basisD[piece] as number) * x;
      out[cursor + 1] = a * prevY + b * cp0y + (basisCD[piece] as number) * y;
      cursor += 2;
    }
    cp0x = nextCp0x;
    cp0y = y;
  }
  return out.slice(0, cursor);
}

/** The drawn polyline for one series in plot units; NaN y entries break it. */
export function linePolyline(
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  mode: NumerengPolylineMode,
): Float32Array {
  switch (mode) {
    case 'step-end':
      return stepPolyline(xs, ys, true);
    case 'step-start':
      return stepPolyline(xs, ys, false);
    case 'smooth':
      return smoothPolyline(xs, ys);
    default:
      return straightPolyline(xs, ys);
  }
}

/**
 * Cut a plot-unit polyline into dashes `pattern` CSS pixels long on a `width` x `height`
 * plot. Each dash is its own run between NaN breaks; the phase restarts after each gap,
 * as a canvas dash restarts on each subpath.
 */
export function dashPolyline(
  line: Float32Array,
  width: number,
  height: number,
  pattern: readonly [number, number],
): Float32Array {
  const [on, off] = pattern;
  const lineLen = line.length;
  if (!(width > 0 && height > 0 && on > 0) || lineLen === 0) return line;
  let out = new Float32Array(Math.max(32, lineLen * 2));
  let cursor = 0;
  const ensure = (needed: number) => {
    if (cursor + needed <= out.length) return;
    let nextCap = out.length * 2;
    while (nextCap < cursor + needed) nextCap *= 2;
    const grown = new Float32Array(nextCap);
    grown.set(out.subarray(0, cursor));
    out = grown;
  };

  let drawing = true;
  let left = on;
  let hasPrevious = false;
  let px = 0;
  let py = 0;
  for (let index = 0; index < lineLen; index += 2) {
    const x = line[index] as number;
    const y = line[index + 1] as number;
    if (Number.isNaN(x) || Number.isNaN(y)) {
      if (hasPrevious && drawing) {
        ensure(2);
        out[cursor] = Number.NaN;
        out[cursor + 1] = Number.NaN;
        cursor += 2;
      }
      hasPrevious = false;
      continue;
    }
    if (!hasPrevious) {
      drawing = true;
      left = on;
      ensure(2);
      out[cursor] = x;
      out[cursor + 1] = y;
      cursor += 2;
      hasPrevious = true;
      px = x;
      py = y;
      continue;
    }
    const dx = (x - px) * width;
    const dy = (y - py) * height;
    let length = Math.sqrt(dx * dx + dy * dy);
    let sx = px;
    let sy = py;
    while (length > left) {
      const t = left / length;
      sx += (x - sx) * t;
      sy += (y - sy) * t;
      length -= left;
      if (drawing) {
        ensure(4);
        out[cursor] = sx;
        out[cursor + 1] = sy;
        out[cursor + 2] = Number.NaN;
        out[cursor + 3] = Number.NaN;
        cursor += 4;
      } else {
        ensure(2);
        out[cursor] = sx;
        out[cursor + 1] = sy;
        cursor += 2;
      }
      drawing = !drawing;
      left = drawing ? on : off;
    }
    left -= length;
    if (drawing) {
      ensure(2);
      out[cursor] = x;
      out[cursor + 1] = y;
      cursor += 2;
    }
    px = x;
    py = y;
  }
  return out.slice(0, cursor);
}

/**
 * Lengthen every run's first and last segment by `pixels` CSS pixels on a `width` x `height`
 * plot: a canvas round cap reaches half the stroke past each end, and ChartGPU's
 * anti-aliased ends fall short, so ends that meet a marker are extended to touch it.
 */
export function extendPolylineEnds(
  line: Float32Array,
  width: number,
  height: number,
  pixels: number,
): Float32Array {
  if (!(width > 0 && height > 0 && pixels > 0)) return line;
  const out = line.slice();
  const push = (end: number, inner: number) => {
    const dx = ((out[end] as number) - (out[inner] as number)) * width;
    const dy = ((out[end + 1] as number) - (out[inner + 1] as number)) * height;
    const length = Math.hypot(dx, dy);
    if (!(length > 0)) return;
    out[end] = (out[end] as number) + (dx / length) * (pixels / width);
    out[end + 1] = (out[end + 1] as number) + (dy / length) * (pixels / height);
  };
  let start = -1;
  for (let index = 0; index <= out.length; index += 2) {
    const broken = index >= out.length || isBreak(out[index] as number, out[index + 1] as number);
    if (!broken) {
      if (start < 0) start = index;
      continue;
    }
    if (start >= 0 && index - start >= 4) {
      push(start, start + 2);
      push(index - 2, index - 4);
    }
    start = -1;
  }
  return out;
}
