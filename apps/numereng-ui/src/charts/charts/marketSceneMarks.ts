/**
 * The DOM half of a MarketScene: what ECharts drew as text and symbols and the GPU does not
 * (reference-segment labels, level end labels, dotted time guides, event markers with their
 * labels and hover spots, execution fill dots as one SVG path per style). Pure geometry in
 * chart pixels; `MarketSceneOverlay` renders it.
 *
 * USAGE:
 *   const marks = marketSceneMarks(layout, fontSize);
 *   marks.paths;     // [{ key, d, fill, stroke }]
 *   marks.hotspots;  // marker boxes with their item tooltip
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { measureLabelWidth } from './axisLabelWidth';
import { crispPixel } from './lineLayout';
import type {
  MarketSceneLayout,
  SceneFillLayer,
  SceneGuideLayer,
  SceneLineLayer,
  SceneMarker,
  ScenePaneLayout,
  SceneRule,
  SceneSegmentLayer,
  SceneText,
} from './marketScene';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface ScenePath {
  key: string;
  d: string;
  fill: string;
  stroke?: string | undefined;
  strokeWidth?: number | undefined;
}

export interface SceneHotspot {
  left: number;
  top: number;
  right: number;
  bottom: number;
  html: string;
}

export interface MarketSceneMarks {
  texts: readonly SceneText[];
  rules: readonly SceneRule[];
  paths: readonly ScenePath[];
  hotspots: readonly SceneHotspot[];
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** ECharts' markLine and markPoint label distance. */
const LABEL_DISTANCE = 5;
const END_LABEL_DISTANCE = 4;
/** Guide labels: ECharts' `insideEndTop` plus the configured [4, 4] offset. */
const GUIDE_LABEL_SHIFT = LABEL_DISTANCE - 4;

// --------------------------------------------------------------------------- #
// Labels
// --------------------------------------------------------------------------- #

function inside(pane: ScenePaneLayout, x: number): boolean {
  return x >= pane.rect.left - 0.5 && x <= pane.rect.left + pane.rect.width + 0.5;
}

function segmentLabel(layer: SceneSegmentLayer, pane: ScenePaneLayout, key: string): SceneText[] {
  const label = layer.label;
  if (!label) return [];
  const y = pane.yAt(layer.value);
  if (y < pane.rect.top - 0.5 || y > pane.rect.top + pane.rect.height + 0.5) return [];
  const x0 = Math.max(pane.rect.left, pane.xAt(layer.from));
  const x1 = Math.min(pane.rect.left + pane.rect.width, pane.xAt(layer.to));
  if (x1 < x0) return [];
  const base = { key, text: label.text, color: label.color };
  switch (label.position) {
    case 'start':
      return [{ ...base, x: x0 - LABEL_DISTANCE, y, align: 'end', baseline: 'middle' }];
    case 'insideStartTop':
      return [
        {
          ...base,
          x: x0 + LABEL_DISTANCE,
          y: y - LABEL_DISTANCE,
          align: 'start',
          baseline: 'bottom',
        },
      ];
    case 'insideEndTop':
      return [
        {
          ...base,
          x: x1 - LABEL_DISTANCE,
          y: y - LABEL_DISTANCE,
          align: 'end',
          baseline: 'bottom',
        },
      ];
    default:
      return [{ ...base, x: x1 + LABEL_DISTANCE, y, align: 'start', baseline: 'middle' }];
  }
}

/** The last drawn point of a line inside its pane, for its end label. */
function lineEnd(layer: SceneLineLayer, pane: ScenePaneLayout): [number, number] | null {
  for (let index = layer.points.length - 1; index >= 0; index -= 1) {
    const [time, value] = layer.points[index] as readonly [number, number | null];
    if (value == null || !Number.isFinite(value)) continue;
    const x = pane.xAt(time);
    if (!inside(pane, x)) continue;
    return [x, pane.yAt(value)];
  }
  return null;
}

/** ECharts' `moveOverlap: 'shiftY'`: labels that collide are pushed apart vertically. */
function shiftOverlaps(labels: SceneText[], fontSize: number): void {
  const sorted = [...labels].sort((a, b) => a.y - b.y);
  for (let index = 1; index < sorted.length; index += 1) {
    const previous = sorted[index - 1] as SceneText;
    const current = sorted[index] as SceneText;
    const minY = previous.y + fontSize + 2;
    if (current.y < minY) current.y = minY;
  }
}

function guideMarks(layer: SceneGuideLayer, pane: ScenePaneLayout, key: string) {
  const x = pane.xAt(layer.at);
  if (!inside(pane, x)) return { rules: [], texts: [] };
  const column = crispPixel(x);
  const rules: SceneRule[] = [
    {
      key,
      left: column,
      top: pane.rect.top,
      width: 1,
      height: pane.rect.height,
      color: layer.color,
      pattern: 'dotted',
    },
  ];
  const texts: SceneText[] = layer.label
    ? [
        {
          key: `${key}:label`,
          text: layer.label.text,
          x: x - GUIDE_LABEL_SHIFT,
          y: pane.rect.top - GUIDE_LABEL_SHIFT,
          align: 'start',
          baseline: 'bottom',
          color: layer.label.color,
        },
      ]
    : [];
  return { rules, texts };
}

// --------------------------------------------------------------------------- #
// Symbols
// --------------------------------------------------------------------------- #

function symbolPath(marker: SceneMarker, cx: number, cy: number): string {
  const half = marker.size / 2;
  const flip = (y: number) => (marker.down ? 2 * cy - y : y);
  if (marker.symbol === 'circle')
    return `M${cx - half} ${cy}a${half} ${half} 0 1 0 ${marker.size} 0a${half} ${half} 0 1 0 ${-marker.size} 0Z`;
  if (marker.symbol === 'diamond')
    return `M${cx} ${cy - half}L${cx + half} ${cy}L${cx} ${cy + half}L${cx - half} ${cy}Z`;
  // ECharts' arrow: tip on top, base corners two thirds of the size out, notch at 3/4.
  const top = cy - half;
  const dx = (marker.size / 3) * 2;
  const points = [
    [cx, top],
    [cx + dx, top + marker.size],
    [cx, top + (marker.size / 4) * 3],
    [cx - dx, top + marker.size],
  ] as const;
  return `${points.map(([x, y], index) => `${index === 0 ? 'M' : 'L'}${x} ${flip(y)}`).join('')}Z`;
}

function markerMarks(
  marker: SceneMarker,
  pane: ScenePaneLayout,
  key: string,
): { path: ScenePath; text: SceneText | null; hotspot: SceneHotspot } | null {
  const px = pane.xAt(marker.time);
  const py = pane.yAt(marker.value);
  if (!inside(pane, px) || py < pane.rect.top - 0.5 || py > pane.rect.top + pane.rect.height + 0.5)
    return null;
  const cx = px + marker.offset[0];
  const cy = py + marker.offset[1];
  const halfWidth = marker.symbol === 'arrow' ? (marker.size / 3) * 2 : marker.size / 2;
  const half = marker.size / 2;
  const box = { left: cx - halfWidth, right: cx + halfWidth, top: cy - half, bottom: cy + half };
  const label = marker.label;
  let text: SceneText | null = null;
  if (label) {
    const base = {
      key: `${key}:label`,
      text: label.text,
      color: label.color,
      background: label.background,
    };
    // A backdrop's 2px padding sits outside the text box.
    const pad = label.background ? 2 : 0;
    text =
      label.position === 'top'
        ? { ...base, x: cx, y: box.top - LABEL_DISTANCE - pad, align: 'center', baseline: 'bottom' }
        : label.position === 'bottom'
          ? {
              ...base,
              x: cx,
              y: box.bottom + LABEL_DISTANCE + pad,
              align: 'center',
              baseline: 'top',
            }
          : label.position === 'left'
            ? {
                ...base,
                x: box.left - LABEL_DISTANCE - pad * 2,
                y: cy,
                align: 'end',
                baseline: 'middle',
              }
            : {
                ...base,
                x: box.right + LABEL_DISTANCE + pad * 2,
                y: cy,
                align: 'start',
                baseline: 'middle',
              };
  }
  return {
    path: { key, d: symbolPath(marker, cx, cy), fill: marker.color },
    text,
    hotspot: { ...box, html: marker.tooltip },
  };
}

function fillPaths(layer: SceneFillLayer, pane: ScenePaneLayout, key: string): ScenePath[] {
  let solid = '';
  let rings = '';
  for (const point of layer.points) {
    const x = pane.xAt(point.time);
    const y = pane.yAt(point.price);
    if (!inside(pane, x)) continue;
    const r = point.size / 2;
    const circle = `M${x - r} ${y}a${r} ${r} 0 1 0 ${point.size} 0a${r} ${r} 0 1 0 ${-point.size} 0Z`;
    if (point.solid) solid += circle;
    else rings += circle;
  }
  return [
    ...(solid ? [{ key: `${key}:solid`, d: solid, fill: layer.color }] : []),
    ...(rings
      ? [
          {
            key: `${key}:rings`,
            d: rings,
            fill: 'none',
            stroke: layer.color,
            strokeWidth: layer.ringWidth,
          },
        ]
      : []),
  ];
}

// --------------------------------------------------------------------------- #
// Marks
// --------------------------------------------------------------------------- #

export function marketSceneMarks(layout: MarketSceneLayout, fontSize: number): MarketSceneMarks {
  const texts: SceneText[] = [];
  const rules: SceneRule[] = [];
  const paths: ScenePath[] = [];
  const hotspots: SceneHotspot[] = [];
  for (const pane of layout.panes) {
    const endLabels: SceneText[] = [];
    pane.pane.layers.forEach((layer, index) => {
      const key = `${pane.pane.id}:${index}`;
      if (layer.kind === 'segment') texts.push(...segmentLabel(layer, pane, key));
      else if (layer.kind === 'guide') {
        const marks = guideMarks(layer, pane, key);
        rules.push(...marks.rules);
        texts.push(...marks.texts);
      } else if (layer.kind === 'line' && layer.endLabel) {
        const end = lineEnd(layer, pane);
        if (end)
          endLabels.push({
            key,
            text: layer.endLabel.text,
            x: end[0] + END_LABEL_DISTANCE,
            y: end[1],
            align: 'start',
            baseline: 'middle',
            color: layer.endLabel.color,
          });
      } else if (layer.kind === 'fills') paths.push(...fillPaths(layer, pane, key));
      else if (layer.kind === 'markers') {
        layer.markers.forEach((marker, markerIndex) => {
          const marks = markerMarks(marker, pane, `${key}:${markerIndex}`);
          if (!marks) return;
          paths.push(marks.path);
          if (marks.text) texts.push(marks.text);
          hotspots.push(marks.hotspot);
        });
      }
    });
    shiftOverlaps(endLabels, fontSize);
    texts.push(...endLabels);
  }
  return { texts, rules, paths, hotspots };
}

/** Width of a legend entry's text, for right-aligned legends. */
export function sceneTextWidth(text: string, fontSize: number): number {
  return measureLabelWidth([text], fontSize);
}
