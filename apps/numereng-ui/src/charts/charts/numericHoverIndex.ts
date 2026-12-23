/** Indexed numeric-chart picking. Coordinates are plot pixels, including reversed axes. */
export interface NumericHoverPoint<T> {
  row: T;
  x: number;
  y: number;
  series: number;
  color: string;
  opacity: number;
}

export interface NumericHoverHit<T> {
  row: T;
  x: number;
  y: number;
  points: readonly NumericHoverPoint<T>[];
}

export interface NumericHoverIndex<T> {
  find: (x: number, y: number) => NumericHoverHit<T> | null;
}

interface Quad<T> {
  left: number;
  top: number;
  right: number;
  bottom: number;
  hits: NumericHoverHit<T>[];
  children: Quad<T>[];
}

function quad<T>(hits: NumericHoverHit<T>[], depth = 0): Quad<T> {
  let left = Infinity,
    top = Infinity,
    right = -Infinity,
    bottom = -Infinity;
  for (const hit of hits) {
    left = Math.min(left, hit.x);
    top = Math.min(top, hit.y);
    right = Math.max(right, hit.x);
    bottom = Math.max(bottom, hit.y);
  }
  const node: Quad<T> = { left, top, right, bottom, hits, children: [] };
  // Coincident points are the same hover target; avoid a linear scan of a large stack.
  if (right === left && bottom === top) {
    node.hits = hits.slice(0, 1);
    return node;
  }
  if (hits.length <= 16 || depth >= 24) return node;
  const mx = (left + right) / 2,
    my = (top + bottom) / 2;
  const buckets: NumericHoverHit<T>[][] = [[], [], [], []];
  for (const hit of hits) buckets[(hit.x >= mx ? 1 : 0) + (hit.y >= my ? 2 : 0)]?.push(hit);
  node.children = buckets
    .filter((bucket) => bucket.length)
    .map((bucket) => quad(bucket, depth + 1));
  node.hits = [];
  return node;
}

function distanceTo<T>(node: Quad<T>, x: number, y: number): number {
  const dx = Math.max(node.left - x, 0, x - node.right);
  const dy = Math.max(node.top - y, 0, y - node.bottom);
  return dx * dx + dy * dy;
}

export function numericHoverIndex<T>(
  points: NumericHoverPoint<T>[],
  scatter: boolean,
): NumericHoverIndex<T> {
  if (scatter) {
    const tree = quad(points.map((point) => ({ ...point, points: [point] })));
    return {
      find(x, y) {
        let best: NumericHoverHit<T> | null = null,
          distance = Infinity;
        const visit = (node: Quad<T>) => {
          if (distanceTo(node, x, y) > distance) return;
          for (const hit of node.hits) {
            const d = (hit.x - x) ** 2 + (hit.y - y) ** 2;
            if (d < distance) {
              best = hit;
              distance = d;
            }
          }
          // Visit the closest quadrant first so the remaining quadrants can be pruned.
          const children = node.children.map((child) => ({
            child,
            distance: distanceTo(child, x, y),
          }));
          children.sort((a, b) => a.distance - b.distance);
          for (const entry of children) if (entry.distance <= distance) visit(entry.child);
        };
        visit(tree);
        return best;
      },
    };
  }
  const byX = new Map<number, NumericHoverPoint<T>[]>();
  for (const point of points) {
    const group = byX.get(point.x);
    if (group) group.push(point);
    else byX.set(point.x, [point]);
  }
  const hits: NumericHoverHit<T>[] = [];
  for (const group of byX.values()) {
    const first = group[0];
    if (!first) continue;
    // Repeated samples at one date still have one marker per series.
    const series = new Set<number>();
    const unique = group.filter((point) => {
      if (series.has(point.series)) return false;
      series.add(point.series);
      return true;
    });
    hits.push({ row: first.row, x: first.x, y: first.y, points: unique });
  }
  hits.sort((a, b) => a.x - b.x);
  return {
    find(x) {
      let low = 0,
        high = hits.length;
      while (low < high) {
        const mid = (low + high) >>> 1;
        if ((hits[mid]?.x ?? Infinity) < x) low = mid + 1;
        else high = mid;
      }
      const before = hits[low - 1],
        after = hits[low];
      if (!before) return after ?? null;
      if (!after) return before;
      return x - before.x <= after.x - x ? before : after;
    },
  };
}
