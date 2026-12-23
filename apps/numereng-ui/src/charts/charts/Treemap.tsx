/**
 * Nested area map: each rectangle's area is its value, children tile inside their parent.
 * Plain HTML tiles laid out with ECharts' squarified treemap (sorted, gaps, borders and
 * 22px parent label bands), with lifted hover, a path tooltip and optional node clicks.
 *
 * USAGE:
 *   <Treemap
 *     ariaLabel="Lake size"
 *     nodes={[{ id: 'raw', name: 'raw', value: 53, color: chartColor(2), children: [...] }]}
 *     formatValue={(value) => `${value.toFixed(1)} GB`}
 *   />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type MouseEvent, type PointerEvent, useMemo, useRef, useState } from 'react';

import { NUMERENG_CHART_ASPECT_RATIO } from '../core/geometry';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import { escapeHtml } from '../utils/escapeHtml';
import { liftColor } from './barGpu';
import { HtmlChart } from './HtmlChart';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface TreemapNode {
  id: string;
  name: string;
  /** Area weight. A parent's area is the sum of its children's values. */
  value: number;
  /** CSS colour; children without one inherit their parent's. Labels are light, so pass a muted fill. */
  color?: string | undefined;
  /** Extra tooltip line under the path and formatted value. */
  detail?: string | undefined;
  children?: readonly TreemapNode[] | undefined;
}

export interface TreemapProps {
  nodes: readonly TreemapNode[];
  ariaLabel: string;
  formatValue?: ((value: number) => string) | undefined;
  height?: number | string | undefined;
  className?: string | undefined;
  onNodeClick?: ((node: TreemapNode) => void) | undefined;
}

/** One laid-out node in chart pixels, in draw order (parents before children). */
interface TreemapTile {
  node: TreemapNode;
  path: string;
  color: string;
  left: number;
  top: number;
  width: number;
  height: number;
  border: number;
  /** The parent's label band height; 0 on leaves. */
  upper: number;
  leaf: boolean;
}

interface LevelStyle {
  border: number;
  gap: number;
  upperLabel: number;
}

/** A node mid-layout: its box relative to the chart and its children's areas. */
interface LayoutBox {
  x: number;
  y: number;
  width: number;
  height: number;
  area: number;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** `levels[depth]`, depth 0 being ECharts' virtual root. Deeper nodes use the series style. */
const LEVELS: readonly LevelStyle[] = [
  { border: 0, gap: 4, upperLabel: 0 },
  { border: 2, gap: 2, upperLabel: 22 },
  { border: 2, gap: 1, upperLabel: 22 },
  { border: 1, gap: 1, upperLabel: 0 },
];
const SERIES_LEVEL: LevelStyle = { border: 0, gap: 1, upperLabel: 0 };
const SQUARE_RATIO = 0.5 * (1 + Math.sqrt(5));
/** Squarified tiles below this many square pixels are not drawn. */
const VISIBLE_MIN = 1;
const LABEL_FONT_SIZE = 11;
const LABEL_PADDING = 5;
const DEFAULT_FORMATTER = new Intl.NumberFormat('en-US');
const DEFAULT_FORMAT = (value: number) => DEFAULT_FORMATTER.format(value);

// --------------------------------------------------------------------------- #
// Squarified layout (ECharts treemapLayout)
// --------------------------------------------------------------------------- #

function levelAt(depth: number): LevelStyle {
  return LEVELS[depth] ?? SERIES_LEVEL;
}

/** Because `row` is filled from descending-sorted areas, `row[0]` is max and `row.at(-1)` is min. */
function worstSorted(maxArea: number, minArea: number, rowArea: number, fixed: number): number {
  const square = rowArea * rowArea;
  const f = fixed * fixed * SQUARE_RATIO;
  return square && minArea > 0
    ? Math.max((f * maxArea) / square, square / (f * minArea))
    : Number.POSITIVE_INFINITY;
}

/** Lay `row` along the fixed side of `rect`, then shrink `rect` past it. */
function position(
  row: readonly LayoutBox[],
  rowArea: number,
  fixed: number,
  rect: { x: number; y: number; width: number; height: number },
  halfGap: number,
  flush: boolean,
): void {
  const horizontal = fixed === rect.width;
  const along = horizontal ? rect.x : rect.y;
  const alongLength = horizontal ? rect.width : rect.height;
  const across = horizontal ? rect.height : rect.width;
  let last = along;
  let other = fixed ? rowArea / fixed : 0;
  if (flush || other > across) other = across;
  row.forEach((item, index) => {
    const step = other ? item.area / other : 0;
    const size1 = Math.max(other - 2 * halfGap, 0);
    const remain = along + alongLength - last;
    const mod = index === row.length - 1 || remain < step ? remain : step;
    const size0 = Math.max(mod - 2 * halfGap, 0);
    const offset1 = (horizontal ? rect.y : rect.x) + Math.min(halfGap, size1 / 2);
    const offset0 = last + Math.min(halfGap, size0 / 2);
    if (horizontal) {
      item.x = offset0;
      item.y = offset1;
      item.width = size0;
      item.height = size1;
    } else {
      item.x = offset1;
      item.y = offset0;
      item.width = size1;
      item.height = size0;
    }
    last += mod;
  });
  if (horizontal) {
    rect.y += other;
    rect.height -= other;
  } else {
    rect.x += other;
    rect.width -= other;
  }
}

function squarify(
  node: TreemapNode | null,
  children: readonly TreemapNode[],
  box: LayoutBox,
  depth: number,
  color: string,
  path: string,
  context: { theme: NumerengChartTheme; tiles: TreemapTile[] },
): void {
  const level = levelAt(depth);
  if (children.length === 0) {
    if (node) {
      context.tiles.push({
        node,
        path,
        color,
        left: box.x,
        top: box.y,
        width: box.width,
        height: box.height,
        border: level.border,
        upper: 0,
        leaf: true,
      });
    }
    return;
  }
  const halfGap = level.gap / 2;
  const upper = Math.max(level.border, level.upperLabel);
  const offset = level.border - halfGap;
  const offsetUpper = upper - halfGap;
  const width = Math.max(box.width - 2 * offset, 0);
  const height = Math.max(box.height - offset - offsetUpper, 0);
  const total = width * height;
  // Sorted largest first (keeping source index for O(1) root palette lookup); tiles under VISIBLE_MIN px² drop out.
  const entries: { child: TreemapNode; sourceIndex: number }[] = [];
  let sum = 0;
  for (let i = 0; i < children.length; i += 1) {
    const child = children[i] as TreemapNode;
    if (child.value > 0) {
      entries.push({ child, sourceIndex: i });
      sum += child.value;
    }
  }
  entries.sort((a, b) => b.child.value - a.child.value);
  let keep = entries.length;
  if (sum > 0) {
    for (let index = entries.length - 1; index >= 0; index -= 1) {
      const value = (entries[index] as (typeof entries)[number]).child.value;
      if ((value / sum) * total < VISIBLE_MIN) {
        keep = index;
        sum -= value;
      }
    }
  }
  const leaf = node !== null && (keep === 0 || sum <= 0);
  if (node) {
    context.tiles.push({
      node,
      path,
      color,
      left: box.x,
      top: box.y,
      width: box.width,
      height: box.height,
      border: level.border,
      upper: leaf ? 0 : upper,
      leaf,
    });
  }
  if (keep === 0 || sum <= 0) return;
  const boxes = new Array<LayoutBox>(keep);
  const scaleArea = total / sum;
  for (let i = 0; i < keep; i += 1) {
    boxes[i] = {
      x: 0,
      y: 0,
      width: 0,
      height: 0,
      area: (entries[i] as (typeof entries)[number]).child.value * scaleArea,
    };
  }
  const rect = { x: box.x + offset, y: box.y + offsetUpper, width, height };
  let fixed = Math.min(width, height);
  let best = Number.POSITIVE_INFINITY;
  let row: LayoutBox[] = [];
  let rowArea = 0;
  for (let index = 0; index < keep; ) {
    const item = boxes[index] as LayoutBox;
    row.push(item);
    rowArea += item.area;
    const score = worstSorted((row[0] as LayoutBox).area, item.area, rowArea, fixed);
    if (score <= best) {
      index += 1;
      best = score;
    } else {
      row.pop();
      rowArea -= item.area;
      position(row, rowArea, fixed, rect, halfGap, false);
      fixed = Math.min(rect.width, rect.height);
      row = [];
      rowArea = 0;
      best = Number.POSITIVE_INFINITY;
    }
  }
  if (row.length) position(row, rowArea, fixed, rect, halfGap, true);
  const palette = context.theme.palette;
  for (let index = 0; index < keep; index += 1) {
    const { child, sourceIndex } = entries[index] as (typeof entries)[number];
    const childColor = child.color
      ? resolveCssColor(child.color)
      : node
        ? color
        : (palette[sourceIndex % palette.length] ?? context.theme.axis);
    const childPath = path ? `${path} / ${child.name}` : child.name;
    squarify(
      child,
      child.children ?? [],
      boxes[index] as LayoutBox,
      depth + 1,
      childColor,
      childPath,
      context,
    );
  }
}

function treemapTiles(
  nodes: readonly TreemapNode[],
  size: readonly [number, number],
  theme: NumerengChartTheme,
): TreemapTile[] {
  const tiles: TreemapTile[] = [];
  if (size[0] <= 0 || size[1] <= 0) return tiles;
  const root = { x: 0, y: 0, width: size[0], height: size[1], area: size[0] * size[1] };
  squarify(null, nodes, root, 0, theme.axis, '', { theme, tiles });
  return tiles;
}

/** The deepest tile under the point: children are drawn after their parents. */
function tileAt(tiles: readonly TreemapTile[], x: number, y: number): number | null {
  for (let index = tiles.length - 1; index >= 0; index -= 1) {
    const tile = tiles[index] as TreemapTile;
    if (x >= tile.left && x < tile.left + tile.width && y >= tile.top && y < tile.top + tile.height)
      return index;
  }
  return null;
}

function tooltipHtml(tile: TreemapTile, formatValue: (value: number) => string): string {
  return [tile.path, formatValue(tile.node.value), tile.node.detail ?? '']
    .filter(Boolean)
    .map((line) => escapeHtml(line))
    .join('<br/>');
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function Treemap({
  nodes,
  ariaLabel,
  formatValue = DEFAULT_FORMAT,
  height,
  className,
  onNodeClick,
}: TreemapProps) {
  const theme = useChartTheme();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const tilesRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const hovered = useRef<HTMLElement | null>(null);
  const tiles = useMemo(() => treemapTiles(nodes, size, theme), [nodes, size, theme]);
  const state = useRef({ tiles, formatValue });
  state.current = { tiles, formatValue };

  const unlift = () => {
    const element = hovered.current;
    if (element) element.style.background = element.dataset.color ?? '';
    hovered.current = null;
  };
  const leave = () => {
    unlift();
    hideGpuTooltip(tooltipRef.current);
  };
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const index = tileAt(state.current.tiles, x, y);
    const tile = index === null ? undefined : state.current.tiles[index];
    // ECharts shows the pointer over any tile.
    event.currentTarget.style.cursor = tile ? 'pointer' : '';
    if (index === null || !tile) {
      leave();
      return;
    }
    const content = tilesRef.current?.querySelector<HTMLElement>(`[data-tile="${index}"]`) ?? null;
    if (content !== hovered.current) {
      unlift();
      if (content) content.style.background = liftColor(content.dataset.color ?? '');
      hovered.current = content;
    }
    showGpuTooltip(
      tooltipRef.current,
      tooltipHtml(tile, state.current.formatValue),
      [x, y],
      [bounds.width, bounds.height],
    );
  };
  const click = (event: MouseEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const index = tileAt(tiles, event.clientX - bounds.left, event.clientY - bounds.top);
    const tile = index === null ? undefined : tiles[index];
    if (tile) onNodeClick?.(tile.node);
  };

  const text = {
    color: theme.tooltipText,
    fontFamily: theme.fontFamily,
    fontSize: LABEL_FONT_SIZE,
    lineHeight: 1,
  };
  const chart = (
    <HtmlChart
      ariaLabel={ariaLabel}
      height={height ?? '100%'}
      className={className}
      interactive={Boolean(onNodeClick)}
      onPointerMove={move}
      onPointerLeave={leave}
      onClick={click}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      <div ref={tilesRef} className="numereng-gpu-overlay" aria-hidden="true">
        {tiles.map((tile, index) => {
          const inner = Math.max(0, tile.width - 2 * tile.border);
          return (
            <div
              key={tile.node.id}
              style={{
                left: tile.left,
                top: tile.top,
                width: tile.width,
                height: tile.height,
                background: theme.background,
              }}
            >
              {tile.leaf ? (
                <div
                  data-tile={index}
                  data-color={tile.color}
                  style={{
                    position: 'absolute',
                    left: tile.border,
                    top: tile.border,
                    width: inner,
                    height: Math.max(0, tile.height - 2 * tile.border),
                    background: tile.color,
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    overflow: 'hidden',
                    ...text,
                  }}
                >
                  <span
                    style={{
                      maxWidth: Math.max(0, inner - 2 * LABEL_PADDING),
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'pre',
                    }}
                  >
                    {tile.node.name}
                  </span>
                  <span
                    style={{
                      maxWidth: Math.max(0, inner - 2 * LABEL_PADDING),
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'pre',
                    }}
                  >
                    {formatValue(tile.node.value)}
                  </span>
                </div>
              ) : tile.upper > 0 ? (
                <span
                  style={{
                    position: 'absolute',
                    left: tile.border,
                    top: 0,
                    width: inner,
                    height: tile.upper,
                    display: 'flex',
                    alignItems: 'center',
                    overflow: 'hidden',
                    whiteSpace: 'pre',
                    ...text,
                  }}
                >
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {`${tile.node.name}  ${formatValue(tile.node.value)}`}
                  </span>
                </span>
              ) : null}
            </div>
          );
        })}
      </div>
      <div ref={tooltipRef} className="numereng-gpu-tooltip-box" role="tooltip" />
    </HtmlChart>
  );
  if (height != null) return chart;
  return <div style={{ aspectRatio: `${NUMERENG_CHART_ASPECT_RATIO} / 1` }}>{chart}</div>;
}
