/**
 * ECharts' axis trigger for a MarketScene: the pane under the pointer snaps to the nearest
 * data time of its series (keeping only the series nearest overall), the linked panes read
 * the same time unsnapped, and the tooltip receives one param per series in that order,
 * hovered pane first. Pure; the chart writes the result to the DOM.
 *
 * USAGE:
 *   const hit = resolveSceneHover(layout, scene.link, x, y);
 *   hit?.params;      // [{ seriesId, seriesName, color, axisValue, value }]
 *   hit?.pointers;    // pane index -> crosshair x
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { MarketSceneLayout, SceneHoverSeries, ScenePaneLayout } from './marketScene';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

/** One series' row as an ECharts axis tooltip formatter received it. */
export interface SceneTooltipParam {
  seriesId: string;
  seriesName: string;
  color: string;
  axisValue: number;
  value: unknown;
}

export interface SceneHover {
  params: SceneTooltipParam[];
  /** Crosshair x in chart pixels by pane index. */
  pointers: ReadonlyMap<number, number>;
  /** The horizontal crosshair in the hovered pane. */
  cross: { pane: number; y: number; value: number } | null;
}

// --------------------------------------------------------------------------- #
// Nearest data
// --------------------------------------------------------------------------- #

const sortedCache = new WeakMap<object, boolean>();

function xOf(datum: readonly unknown[] | undefined): number {
  return Number(datum?.[0]);
}

function isSorted(data: readonly (readonly unknown[])[]): boolean {
  const cached = sortedCache.get(data);
  if (cached !== undefined) return cached;
  let sorted = true;
  for (let index = 1; index < data.length && sorted; index += 1)
    if (xOf(data[index]) < xOf(data[index - 1])) sorted = false;
  sortedCache.set(data, sorted);
  return sorted;
}

/** ECharts' indicesOfNearest: every index at the nearest x; ties prefer the earlier side. */
export function nearestSceneIndices(
  data: readonly (readonly unknown[])[],
  value: number,
): number[] {
  const count = data.length;
  if (count === 0) return [];
  if (isSorted(data)) {
    let low = 0;
    let high = count;
    while (low < high) {
      const mid = (low + high) >>> 1;
      if (xOf(data[mid]) < value) low = mid + 1;
      else high = mid;
    }
    const after = Math.min(low, count - 1);
    const before = Math.max(0, low - 1);
    const best =
      Math.abs(value - xOf(data[before])) <= Math.abs(xOf(data[after]) - value) ? before : after;
    const nearest = xOf(data[best]);
    let first = best;
    while (first > 0 && xOf(data[first - 1]) === nearest) first -= 1;
    const out: number[] = [];
    for (let index = first; index < count && xOf(data[index]) === nearest; index += 1)
      out.push(index);
    return out;
  }
  let minDist = Number.POSITIVE_INFINITY;
  let minDiff = -1;
  let out: number[] = [];
  for (let index = 0; index < count; index += 1) {
    const diff = value - xOf(data[index]);
    const dist = Math.abs(diff);
    if (dist < minDist || (dist === minDist && diff >= 0 && minDiff < 0)) {
      minDist = dist;
      minDiff = diff;
      out = [];
    }
    if (diff === minDiff) out.push(index);
  }
  return out;
}

/** ECharts' buildPayloadsBySeries: only series whose nearest x is the nearest overall. */
function payloads(
  series: readonly SceneHoverSeries[],
  value: number,
): { batch: { series: SceneHoverSeries; index: number }[]; snap: number } {
  let minDist = Number.MAX_VALUE;
  let minDiff = -1;
  let snap = value;
  let batch: { series: SceneHoverSeries; index: number }[] = [];
  for (const item of series) {
    const indices = nearestSceneIndices(item.data, value);
    const first = indices[0];
    if (first === undefined) continue;
    const nearest = xOf(item.data[first]);
    if (!Number.isFinite(nearest)) continue;
    const diff = value - nearest;
    const dist = Math.abs(diff);
    if (dist > minDist) continue;
    if (dist < minDist || (diff >= 0 && minDiff < 0)) {
      minDist = dist;
      minDiff = diff;
      snap = nearest;
      batch = [];
    }
    for (const index of indices) batch.push({ series: item, index });
  }
  return { batch, snap };
}

// --------------------------------------------------------------------------- #
// Hover
// --------------------------------------------------------------------------- #

function contains(pane: ScenePaneLayout, x: number, y: number): boolean {
  const { rect } = pane;
  return (
    x >= rect.left && x <= rect.left + rect.width && y >= rect.top && y <= rect.top + rect.height
  );
}

function toParams(
  batch: readonly { series: SceneHoverSeries; index: number }[],
  axisValue: number,
): SceneTooltipParam[] {
  return batch.map(({ series, index }) => ({
    seriesId: series.id,
    seriesName: series.name,
    color: series.color,
    axisValue,
    value: series.data[index],
  }));
}

/** The pointer at chart pixel (x, y); null outside every pane that follows the pointer. */
export function resolveSceneHover(
  layout: MarketSceneLayout,
  link: readonly string[],
  x: number,
  y: number,
): SceneHover | null {
  const params: SceneTooltipParam[] = [];
  const pointers = new Map<number, number>();
  let cross: SceneHover['cross'] = null;
  let source: number | null = null;
  let sourceId = '';
  for (const [index, pane] of layout.panes.entries()) {
    if (!pane.pane.x.pointer || !contains(pane, x, y)) continue;
    const value = pane.xValue(x);
    const { batch, snap } = payloads(pane.pane.hover, value);
    const shown = pane.pane.x.min <= snap && snap <= pane.pane.x.max ? snap : value;
    pointers.set(index, pane.xAt(shown));
    params.push(...toParams(batch, snap));
    if (source == null) {
      source = shown;
      sourceId = pane.pane.id;
    }
    if (!cross && pane.pane.y.pointer !== 'none') cross = { pane: index, y, value: pane.yValue(y) };
  }
  if (source == null) return null;
  if (link.includes(sourceId)) {
    for (const [index, pane] of layout.panes.entries()) {
      if (pointers.has(index) || !pane.pane.x.pointer || !link.includes(pane.pane.id)) continue;
      if (source < pane.pane.x.min || source > pane.pane.x.max) continue;
      pointers.set(index, pane.xAt(source));
      params.push(...toParams(payloads(pane.pane.hover, source).batch, source));
    }
  }
  return { params, pointers, cross };
}
