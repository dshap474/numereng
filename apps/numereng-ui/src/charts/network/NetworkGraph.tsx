/**
 * Network graph: nodes and undirected links laid out by a deterministic force simulation
 * (same input, same picture), drawn as SVG. Primary nodes are toned circles, secondary nodes
 * small diamonds; both grow with `weight`. A `series` colours a node from the categorical
 * palette instead of its tone. Hovering or selecting a node focuses it: its neighbors stay lit
 * and, for a primary node with `peers` on, so do its peers (primary nodes that share a
 * neighbor); everything else dims and the focus's links paint on top. Marks and type keep their
 * pixel size at any width: the layout is fitted into the measured drawing, not scaled with it.
 * The focused node and `labeled` nodes carry labels, and so does a focus set of up to ten.
 * A `legend` sits in a rail on the right that collapses so the drawing takes the full width.
 *
 * USAGE:
 *   import { NetworkGraph } from 'numereng-ui/charts/network';
 *   <NetworkGraph
 *     label="Design space"
 *     nodes={[
 *       { id: 'lookback', label: 'Lookback', tone: 'success' },
 *       { id: 'v002', label: 'v002', kind: 'secondary', weight: 2, labeled: true },
 *     ]}
 *     links={[{ source: 'lookback', target: 'v002' }]}
 *     selectedId={selected}
 *     onSelect={setSelected}   // receives null when the selected node is clicked again or Escape is pressed
 *   />
 *   <NetworkGraph label="Wiki" nodes={[{ id, label, weight: degree, series: 3 }]} links={links}
 *     peers={false} height="100%" onSelect={open} />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  type CSSProperties,
  type KeyboardEvent,
  type RefObject,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import { cn } from '../../lib/cn';
import type { Tone } from '../../lib/tone';
import { LegendCollapseButton } from '../components/LegendCollapseButton';

import './NetworkGraph.css';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type NetworkGraphNodeKind = 'primary' | 'secondary';

export interface NetworkGraphNode {
  id: string;
  label: string;
  /** Default 'primary'. */
  kind?: NetworkGraphNodeKind;
  /** Default 'neutral' for primary nodes, 'info' for secondary nodes. */
  tone?: Tone;
  /** Grows the node's mark, e.g. how many nodes it links. Default 1. */
  weight?: number;
  /** Categorical palette slot (1-20); overrides the tone, e.g. one colour per group. */
  series?: number;
  /** Always show the label, not only when focused or hovered. */
  labeled?: boolean;
  /** Accessible name and hover text; defaults to the label. */
  title?: string;
}

export interface NetworkGraphLink {
  source: string;
  target: string;
}

export interface NetworkGraphLegendItem {
  label: string;
  /** Palette slot the swatch shows; omitted for the secondary (diamond) mark. */
  series?: number;
  /** Swatch tone when there is no `series`; match the nodes it names. */
  tone?: Tone;
}

export interface NetworkGraphProps {
  nodes: readonly NetworkGraphNode[];
  links: readonly NetworkGraphLink[];
  /** Accessible name for the graph. */
  label: string;
  selectedId?: string | null;
  /** Called with a node id, or null when the selected node is clicked again or Escape is pressed. */
  onSelect: (id: string | null) => void;
  /** Focus also lights primary nodes that share a neighbor. Default true. */
  peers?: boolean;
  /** CSS height of the drawing. Default 34rem. */
  height?: string;
  /** Key in a collapsible right rail: a swatch per palette slot (`series`), or the secondary diamond. */
  legend?: readonly NetworkGraphLegendItem[];
  className?: string;
}

interface Point {
  x: number;
  y: number;
}

interface Size {
  width: number;
  height: number;
}

// --------------------------------------------------------------------------- #
// Layout
// --------------------------------------------------------------------------- #

const ITERATIONS = 300;
const LINK_LENGTH = 30;
const MAX_REACH = 120; // px beyond which nodes stop repelling, so unlinked nodes do not drift off
const GRAVITY = 0.004; // pull toward the center
const FIT_PAD = 28; // px kept clear around the marks
const MAX_SCALE = 4; // a small graph spreads out at most this far
const MAX_FOCUS_LABELS = 10; // a focus set this small names every node in it
const LABEL_GAP = 6; // px between a mark and its label
const PRIMARY_RADIUS = 5;
// SVG has no <fieldset> or <button>: these roles (with tabIndex and Enter/Space on nodes) stand in.
const GROUP = { role: 'group' } as const;
const BUTTON_PRESSED = { role: 'button', 'aria-pressed': true } as const;
const BUTTON_UNPRESSED = { role: 'button', 'aria-pressed': false } as const;

function diamondSize(weight: number): number {
  return 7 + Math.min(weight, 8) * 0.9;
}

/** Weight 1 keeps the base circle; heavier nodes grow with the root of their weight, capped. */
function circleRadius(weight: number): number {
  return PRIMARY_RADIUS + Math.min(Math.sqrt(Math.max(weight, 1)) - 1, 4) * 1.5;
}

const MAX_REACH_SQ = MAX_REACH * MAX_REACH;
const TONE_STYLE_CACHE = new Map<number, CSSProperties>();

/** Force layout: short-range repulsion, degree-scaled spring links and a pull to the center; seeded on a sunflower spiral. */
function layoutNetwork(
  nodes: readonly NetworkGraphNode[],
  links: readonly NetworkGraphLink[],
): Point[] {
  const count = nodes.length;
  if (count === 0) return [];
  const index = new Map<string, number>();
  const sqrtCharge = new Float64Array(count);
  const px = new Float64Array(count);
  const py = new Float64Array(count);
  const vx = new Float64Array(count);
  const vy = new Float64Array(count);
  const degree = new Int32Array(count);

  const sqSecondary = Math.sqrt(40);
  const sqPrimary = Math.sqrt(90);
  for (let i = 0; i < count; i += 1) {
    const node = nodes[i] as NetworkGraphNode;
    index.set(node.id, i);
    sqrtCharge[i] = node.kind === 'secondary' ? sqSecondary : sqPrimary;
    const r = 10 * Math.sqrt(i + 0.5);
    const angle = i * 2.399963229728653; // golden angle
    px[i] = r * Math.cos(angle);
    py[i] = r * Math.sin(angle);
  }

  const maxPairs = links.length;
  const edgeA = new Int32Array(maxPairs);
  const edgeB = new Int32Array(maxPairs);
  let pairCount = 0;
  for (let i = 0; i < maxPairs; i += 1) {
    const link = links[i] as NetworkGraphLink;
    const a = index.get(link.source);
    const b = index.get(link.target);
    if (a === undefined || b === undefined || a === b) continue;
    edgeA[pairCount] = a;
    edgeB[pairCount] = b;
    pairCount += 1;
    degree[a] = (degree[a] as number) + 1;
    degree[b] = (degree[b] as number) + 1;
  }
  // A spring pulls less on a well-linked node (d3's link strength), so hubs stay stable.
  const edgeStrength = new Float64Array(pairCount);
  for (let e = 0; e < pairCount; e += 1) {
    const da = degree[edgeA[e] as number] as number;
    const db = degree[edgeB[e] as number] as number;
    edgeStrength[e] = 0.3 / (da < db ? da : db);
  }

  // For sparse/wide graphs (> 3 * MAX_REACH wide), 1D sweep-and-prune on x breaks early;
  // for compact clusters where most pairs are within reach, a tight direct scan avoids sort/gather overhead.
  const order = count >= 64 ? new Int32Array(count) : new Int32Array(0);
  for (let i = 0; i < order.length; i += 1) order[i] = i;
  const spx = count >= 64 ? new Float64Array(count) : new Float64Array(0);
  const spy = count >= 64 ? new Float64Array(count) : new Float64Array(0);
  const ssc = count >= 64 ? new Float64Array(count) : new Float64Array(0);
  const svx = count >= 64 ? new Float64Array(count) : new Float64Array(0);
  const svy = count >= 64 ? new Float64Array(count) : new Float64Array(0);

  for (let step = 0; step < ITERATIONS; step += 1) {
    const alpha = 1 - step / ITERATIONS;

    let useSweep = false;
    if (count >= 64) {
      let minX = px[0] as number;
      let maxX = minX;
      for (let i = 1; i < count; i += 1) {
        const x = px[i] as number;
        if (x < minX) minX = x;
        else if (x > maxX) maxX = x;
      }
      useSweep = maxX - minX > MAX_REACH * 3;
    }

    if (useSweep) {
      for (let k = 1; k < count; k += 1) {
        const id = order[k] as number;
        const x = px[id] as number;
        let m = k - 1;
        while (m >= 0 && (px[order[m] as number] as number) > x) {
          order[m + 1] = order[m] as number;
          m -= 1;
        }
        order[m + 1] = id;
      }

      for (let k = 0; k < count; k += 1) {
        const id = order[k] as number;
        spx[k] = px[id] as number;
        spy[k] = py[id] as number;
        ssc[k] = sqrtCharge[id] as number;
        svx[k] = 0;
        svy[k] = 0;
      }

      for (let k = 0; k < count; k += 1) {
        const ax = spx[k] as number;
        const ay = spy[k] as number;
        const limitX = ax + MAX_REACH;
        const scA = alpha * (ssc[k] as number);
        let fxSum = svx[k] as number;
        let fySum = svy[k] as number;
        for (let m = k + 1; m < count; m += 1) {
          const bx = spx[m] as number;
          if (bx > limitX) break;
          const rawDx = ax - bx;
          const rawDy = ay - (spy[m] as number);
          const rawSq = rawDx * rawDx + rawDy * rawDy;
          if (rawSq > MAX_REACH_SQ) continue;
          const dx =
            rawDx !== 0 ? rawDx : (order[k] as number) < (order[m] as number) ? 0.01 : -0.01;
          const dy =
            rawDy !== 0 ? rawDy : (order[k] as number) < (order[m] as number) ? 0.01 : -0.01;
          const sq = rawDx !== 0 && rawDy !== 0 ? rawSq : dx * dx + dy * dy;
          const d2 = sq > 25 ? sq : 25;
          const f = (scA * (ssc[m] as number)) / d2;
          const fx = dx * f;
          const fy = dy * f;
          fxSum += fx;
          fySum += fy;
          svx[m] = (svx[m] as number) - fx;
          svy[m] = (svy[m] as number) - fy;
        }
        svx[k] = fxSum;
        svy[k] = fySum;
      }

      for (let k = 0; k < count; k += 1) {
        const id = order[k] as number;
        vx[id] = (vx[id] as number) + (svx[k] as number);
        vy[id] = (vy[id] as number) + (svy[k] as number);
      }
    } else {
      for (let i = 0; i < count; i += 1) {
        const ax = px[i] as number;
        const ay = py[i] as number;
        const scA = alpha * (sqrtCharge[i] as number);
        let vxi = vx[i] as number;
        let vyi = vy[i] as number;
        for (let j = i + 1; j < count; j += 1) {
          const rawDx = ax - (px[j] as number);
          const rawDy = ay - (py[j] as number);
          const rawSq = rawDx * rawDx + rawDy * rawDy;
          if (rawSq > MAX_REACH_SQ) continue;
          const dx = rawDx || 0.01;
          const dy = rawDy || 0.01;
          const sq = rawDx !== 0 && rawDy !== 0 ? rawSq : dx * dx + dy * dy;
          const d2 = sq > 25 ? sq : 25;
          const f = (scA * (sqrtCharge[j] as number)) / d2;
          const fx = dx * f;
          const fy = dy * f;
          vxi += fx;
          vyi += fy;
          vx[j] = (vx[j] as number) - fx;
          vy[j] = (vy[j] as number) - fy;
        }
        vx[i] = vxi;
        vy[i] = vyi;
      }
    }

    for (let e = 0; e < pairCount; e += 1) {
      const i = edgeA[e] as number;
      const j = edgeB[e] as number;
      const dx = (px[j] as number) - (px[i] as number);
      const dy = (py[j] as number) - (py[i] as number);
      const d = Math.sqrt(dx * dx + dy * dy) || 1;
      const f = (alpha * (edgeStrength[e] as number) * (d - LINK_LENGTH)) / d;
      const fx = dx * f;
      const fy = dy * f;
      vx[i] = (vx[i] as number) + fx;
      vy[i] = (vy[i] as number) + fy;
      vx[j] = (vx[j] as number) - fx;
      vy[j] = (vy[j] as number) - fy;
    }

    for (let i = 0; i < count; i += 1) {
      const nVx = ((vx[i] as number) - (px[i] as number) * GRAVITY) * 0.6;
      const nVy = ((vy[i] as number) - (py[i] as number) * GRAVITY) * 0.6;
      vx[i] = nVx;
      vy[i] = nVy;
      px[i] = (px[i] as number) + nVx;
      py[i] = (py[i] as number) + nVy;
    }
  }

  const pos = new Array<Point>(count);
  for (let i = 0; i < count; i += 1) pos[i] = { x: px[i] as number, y: py[i] as number };
  return pos;
}

/** Each node's neighbors, built once per link set. */
function adjacency(links: readonly NetworkGraphLink[]): Map<string, string[]> {
  const neighbors = new Map<string, string[]>();
  for (const { source, target } of links) {
    const a = neighbors.get(source);
    if (a) a.push(target);
    else neighbors.set(source, [target]);
    const b = neighbors.get(target);
    if (b) b.push(source);
    else neighbors.set(target, [source]);
  }
  return neighbors;
}

/** The focused node, its neighbors and, for a primary node with `peers`, primary nodes sharing a neighbor. */
function focusSet(
  kinds: ReadonlyMap<string, NetworkGraphNodeKind>,
  neighbors: ReadonlyMap<string, readonly string[]>,
  focusId: string | null,
  peers: boolean,
): Set<string> {
  const lit = new Set<string>();
  const kind = focusId === null ? undefined : kinds.get(focusId);
  if (focusId === null || !kind) return lit;
  lit.add(focusId);
  for (const near of neighbors.get(focusId) ?? []) {
    lit.add(near);
    if (!peers || kind !== 'primary') continue;
    for (const peer of neighbors.get(near) ?? []) if (kinds.get(peer) === 'primary') lit.add(peer);
  }
  return lit;
}

/** Fit the layout into the drawing at a 1:1 pixel scale, centered, so marks and type keep their size. */
function fitToBox(points: readonly Point[], box: Size): Point[] {
  const len = points.length;
  if (len === 0) return [];
  let minX = (points[0] as Point).x;
  let maxX = minX;
  let minY = (points[0] as Point).y;
  let maxY = minY;
  for (let i = 1; i < len; i += 1) {
    const p = points[i] as Point;
    if (p.x < minX) minX = p.x;
    else if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    else if (p.y > maxY) maxY = p.y;
  }
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const scale = Math.min(
    (box.width - 2 * FIT_PAD) / spanX,
    (box.height - 2 * FIT_PAD) / spanY,
    MAX_SCALE,
  );
  const offsetX = (box.width - spanX * scale) / 2;
  const offsetY = (box.height - spanY * scale) / 2;
  const out = new Array<Point>(len);
  for (let i = 0; i < len; i += 1) {
    const p = points[i] as Point;
    out[i] = {
      x: offsetX + (p.x - minX) * scale,
      y: offsetY + (p.y - minY) * scale,
    };
  }
  return out;
}

/** The drawing's rendered pixel size, tracked through resizes. */
function useBoxSize(ref: RefObject<Element | null>): Size | null {
  const [size, setSize] = useState<Size | null>(null);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const measure = () => {
      const { width, height } = element.getBoundingClientRect();
      setSize((previous) =>
        previous && previous.width === width && previous.height === height
          ? previous
          : { width, height },
      );
    };
    measure();
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(measure) : undefined;
    observer?.observe(element);
    return () => observer?.disconnect();
  }, [ref]);
  return size;
}

function toneStyle(series: number | undefined): CSSProperties | undefined {
  if (series === undefined) return undefined;
  let style = TONE_STYLE_CACHE.get(series);
  if (!style) {
    style = { '--node-tone': `var(--numereng-chart-${series})` } as CSSProperties;
    TONE_STYLE_CACHE.set(series, style);
  }
  return style;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function NetworkGraph({
  nodes,
  links,
  label,
  selectedId = null,
  onSelect,
  peers = true,
  height,
  legend,
  className,
}: NetworkGraphProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const box = useBoxSize(svgRef);
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [legendOpen, setLegendOpen] = useState(true);
  const focusId = hoverId ?? selectedId;

  const layout = useMemo(() => layoutNetwork(nodes, links), [nodes, links]);
  const points = useMemo(() => (box ? fitToBox(layout, box) : []), [layout, box]);
  const kinds = useMemo(
    () => new Map(nodes.map((node) => [node.id, node.kind ?? 'primary'] as const)),
    [nodes],
  );
  const neighbors = useMemo(() => adjacency(links), [links]);
  const lit = useMemo(
    () => focusSet(kinds, neighbors, focusId, peers),
    [kinds, neighbors, focusId, peers],
  );
  const at = useMemo(
    () => new Map(nodes.map((node, i) => [node.id, points[i]] as const)),
    [nodes, points],
  );
  const focused = lit.size > 0;
  // A small focus set reads with every label; a hub's would pile up, so it names only itself.
  const labelLit = lit.size <= MAX_FOCUS_LABELS;

  const onKey = (event: KeyboardEvent, id: string) => {
    if (event.key === 'Escape') onSelect(null);
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    onSelect(id === selectedId ? null : id);
  };

  // Collapse links into 1-2 SVG <path> elements instead of N <line> nodes:
  // links carry no event handlers or titles, so batching cuts SVG DOM nodes by ~75%
  // on dense graphs while keeping identical stroke styling and paint order (lit on top).
  const linkPaths = useMemo(() => {
    if (!box || points.length === 0) return { all: '', off: '', on: '' };
    if (!focused) {
      const parts: string[] = [];
      for (let i = 0; i < links.length; i += 1) {
        const link = links[i] as NetworkGraphLink;
        const a = at.get(link.source);
        const b = at.get(link.target);
        if (!a || !b) continue;
        parts.push(`M${a.x.toFixed(1)},${a.y.toFixed(1)}L${b.x.toFixed(1)},${b.y.toFixed(1)}`);
      }
      return { all: parts.join(''), off: '', on: '' };
    }
    const offParts: string[] = [];
    const onParts: string[] = [];
    for (let i = 0; i < links.length; i += 1) {
      const link = links[i] as NetworkGraphLink;
      const a = at.get(link.source);
      const b = at.get(link.target);
      if (!a || !b) continue;
      const seg = `M${a.x.toFixed(1)},${a.y.toFixed(1)}L${b.x.toFixed(1)},${b.y.toFixed(1)}`;
      if (link.source === focusId || link.target === focusId) onParts.push(seg);
      else offParts.push(seg);
    }
    return { all: '', off: offParts.join(''), on: onParts.join('') };
  }, [at, box, focused, focusId, links, points.length]);
  const labeled = useMemo(
    () =>
      nodes.filter(
        (node) =>
          node.labeled ||
          node.id === focusId ||
          node.id === selectedId ||
          (labelLit && lit.has(node.id)),
      ),
    [focusId, labelLit, lit, nodes, selectedId],
  );

  return (
    <div
      className={cn('numereng-network', className)}
      data-legend={legend?.length ? (legendOpen ? 'open' : 'closed') : undefined}
    >
      <svg
        ref={svgRef}
        className="numereng-network-svg"
        viewBox={box ? `0 0 ${box.width} ${box.height}` : undefined}
        style={height ? { height } : undefined}
        {...GROUP}
        aria-label={label}
      >
        {box ? (
          <>
            <g className="numereng-network-links">
              {focused ? (
                <>
                  {linkPaths.off ? (
                    <path className="numereng-network-link is-off" fill="none" d={linkPaths.off} />
                  ) : null}
                  {linkPaths.on ? (
                    <path className="numereng-network-link is-on" fill="none" d={linkPaths.on} />
                  ) : null}
                </>
              ) : linkPaths.all ? (
                <path className="numereng-network-link" fill="none" d={linkPaths.all} />
              ) : null}
            </g>
            <g className="numereng-network-nodes">
              {nodes.map((node, i) => {
                const p = points[i];
                if (!p) return null;
                const secondary = node.kind === 'secondary';
                const selected = node.id === selectedId;
                const size = diamondSize(node.weight ?? 1);
                return (
                  <g
                    key={node.id}
                    className={cn(
                      'numereng-network-node',
                      `tone-${node.tone ?? (secondary ? 'info' : 'neutral')}`,
                      secondary && 'is-secondary',
                      selected && 'is-selected',
                      focused && !lit.has(node.id) && 'is-off',
                    )}
                    transform={`translate(${p.x} ${p.y})`}
                    style={toneStyle(node.series)}
                    {...(selected ? BUTTON_PRESSED : BUTTON_UNPRESSED)}
                    tabIndex={0}
                    aria-label={node.title ?? node.label}
                    onKeyDown={(event) => onKey(event, node.id)}
                    onClick={() => onSelect(selected ? null : node.id)}
                    onPointerEnter={() => setHoverId(node.id)}
                    onPointerLeave={() => setHoverId(null)}
                    onFocus={() => setHoverId(node.id)}
                    onBlur={() => setHoverId(null)}
                  >
                    {secondary ? (
                      <rect
                        className="numereng-network-mark"
                        x={-size / 2}
                        y={-size / 2}
                        width={size}
                        height={size}
                        transform="rotate(45)"
                      />
                    ) : (
                      <circle
                        className="numereng-network-mark"
                        r={circleRadius(node.weight ?? 1)}
                      />
                    )}
                  </g>
                );
              })}
            </g>
            <g className="numereng-network-labels">
              {labeled.map((node) => {
                const p = at.get(node.id);
                if (!p) return null;
                const reach =
                  node.kind === 'secondary'
                    ? diamondSize(node.weight ?? 1) / 2
                    : circleRadius(node.weight ?? 1);
                // Labels on the right third of the drawing read leftward, so they stay inside it.
                const flip = p.x > box.width * (2 / 3);
                return (
                  <text
                    key={node.id}
                    className={cn(
                      'numereng-network-label',
                      (node.id === focusId || node.id === selectedId) && 'is-focus',
                    )}
                    x={p.x + (flip ? -(reach + LABEL_GAP) : reach + LABEL_GAP)}
                    y={p.y}
                    textAnchor={flip ? 'end' : 'start'}
                    dominantBaseline="central"
                  >
                    {node.label}
                  </text>
                );
              })}
            </g>
          </>
        ) : null}
      </svg>
      {legend?.length && legendOpen ? (
        <ul className="numereng-network-legend">
          {legend.map((item) => (
            <li key={item.label}>
              <span
                className={cn(
                  'numereng-network-swatch',
                  `tone-${item.tone ?? (item.series === undefined ? 'info' : 'neutral')}`,
                  item.series === undefined && 'is-secondary',
                )}
                style={toneStyle(item.series)}
                aria-hidden="true"
              />
              {item.label}
            </li>
          ))}
        </ul>
      ) : null}
      {legend?.length ? (
        <LegendCollapseButton
          inline
          className="numereng-network-legend-toggle"
          collapsed={!legendOpen}
          onToggle={() => setLegendOpen((open) => !open)}
        />
      ) : null}
    </div>
  );
}
