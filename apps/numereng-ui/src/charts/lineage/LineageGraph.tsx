/**
 * Lineage graph: an ordered history drawn as a subway map. The trunk (the ancestry of
 * `trunkId`) runs as one bold line; every other node hangs off its parent on a side lane,
 * so branches, dead ends and fan-outs read at a glance. Selecting a node highlights its
 * ancestry and dims the rest. Horizontal (default) runs oldest → newest left to right;
 * vertical runs newest first top to bottom with a text row beside each node. A V/H toggle
 * sits top right; pass `orientation` + `onOrientationChange` to control it (e.g. from the URL).
 *
 * USAGE:
 *   import { LineageGraph } from 'numereng-ui/charts/lineage';
 *   <LineageGraph
 *     label="Versions"
 *     items={[
 *       { id: 'v000', label: 'v000', tone: 'info', description: 'Baseline' },
 *       { id: 'v001', parentId: 'v000', label: 'v001', tone: 'success', marked: true },
 *     ]}
 *     selectedId="v001"
 *     onSelect={(id) => setSelected(id)}
 *   />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  type CSSProperties,
  type KeyboardEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import { cn } from '../../lib/cn';
import type { Tone } from '../../lib/tone';
import { ChartToggleGroup } from '../components/ChartToggleGroup';

import './LineageGraph.css';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type LineageGraphOrientation = 'horizontal' | 'vertical';

export interface LineageGraphItem {
  id: string;
  /** Parent id; a missing or unknown parent makes the node a root. */
  parentId?: string | null;
  /** Short node text, e.g. the version name. */
  label: string;
  tone: Tone;
  /** Ring the node, e.g. a version the operator selected as baseline. */
  marked?: boolean;
  /** Row text beside the node in the vertical layout, e.g. the version's question. */
  description?: string;
  /** Accessible name and hover text. */
  title?: string;
}

export interface LineageGraphProps {
  /** Oldest first. */
  items: readonly LineageGraphItem[];
  /** Accessible name for the graph. */
  label: string;
  /** Tip of the trunk; defaults to the last marked item, else the last item. */
  trunkId?: string | null;
  selectedId?: string | null;
  onSelect: (id: string) => void;
  /** Controlled layout; omit to let the built-in V/H toggle own it. */
  orientation?: LineageGraphOrientation;
  /** Uncontrolled starting layout. Default 'horizontal'. */
  defaultOrientation?: LineageGraphOrientation;
  onOrientationChange?: (orientation: LineageGraphOrientation) => void;
  className?: string;
}

interface PlacedNode {
  item: LineageGraphItem;
  index: number;
  lane: number;
  parentIndex: number | null;
  trunk: boolean;
}

// --------------------------------------------------------------------------- #
// Layout
// --------------------------------------------------------------------------- #

const STEP = 24; // px between consecutive nodes along the time axis (and vertical row height)
const LANE = 20; // px between lanes
const PAD = 12; // px around the drawing
const LABEL_ROOM = 16; // px above the trunk for marked labels in the horizontal layout
const LABEL_SIDE = 14; // px at each end so the first and last labels are not clipped
const RADIUS = 6; // px elbow radius where a branch leaves its parent

const ORIENTATION_OPTIONS: readonly {
  value: LineageGraphOrientation;
  label: string;
  ariaLabel: string;
}[] = [
  { value: 'vertical', label: 'V', ariaLabel: 'Vertical' },
  { value: 'horizontal', label: 'H', ariaLabel: 'Horizontal' },
];
const LINEAGE_GRAPH_STYLE = { '--lineage-step': `${STEP}px` } as CSSProperties;
const EMPTY_PROPS = {} as const;
const NODE_BUTTON_PRESSED = { role: 'button', tabIndex: 0, 'aria-pressed': true } as const;
const NODE_BUTTON_UNPRESSED = { role: 'button', tabIndex: 0, 'aria-pressed': false } as const;

/** Trunk on lane 0; each branch takes the first lane free over its span, first children continue in their parent's lane. */
function layoutLineage(
  items: readonly LineageGraphItem[],
  trunkId: string | null | undefined,
): PlacedNode[] {
  const len = items.length;
  if (len === 0) return [];
  const index = new Map<string, number>();
  let lastMarkedIndex = -1;
  for (let i = 0; i < len; i += 1) {
    const item = items[i] as LineageGraphItem;
    index.set(item.id, i);
    if (item.marked) lastMarkedIndex = i;
  }

  const parentIdx = new Int32Array(len).fill(-1);
  const children: (number[] | undefined)[] = new Array(len);
  for (let i = 0; i < len; i += 1) {
    const item = items[i] as LineageGraphItem;
    if (item.parentId != null && item.parentId !== item.id) {
      const p = index.get(item.parentId);
      if (p !== undefined) {
        parentIdx[i] = p;
        let list = children[p];
        if (!list) {
          list = [];
          children[p] = list;
        }
        list.push(i);
      }
    }
  }

  const isTrunk = new Uint8Array(len);
  let tipIdx =
    (trunkId ? index.get(trunkId) : undefined) ??
    (lastMarkedIndex >= 0 ? lastMarkedIndex : len - 1);
  while (tipIdx !== undefined && tipIdx >= 0 && isTrunk[tipIdx] === 0) {
    isTrunk[tipIdx] = 1;
    tipIdx = parentIdx[tipIdx] as number;
  }

  const laneOf = new Int32Array(len).fill(-1);
  for (let i = 0; i < len; i += 1) {
    if (isTrunk[i] === 1) laneOf[i] = 0;
  }

  const spans: Array<Array<[number, number]>> = [];
  const lastIdxCache = new Int32Array(len).fill(-1);
  const inStack = new Uint8Array(len);
  const lastIndex = (nodeIdx: number): number => {
    const cached = lastIdxCache[nodeIdx] as number;
    if (cached >= 0) return cached;
    inStack[nodeIdx] = 1;
    let last = nodeIdx;
    const kids = children[nodeIdx];
    if (kids) {
      for (let i = 0; i < kids.length; i += 1) {
        const child = kids[i] as number;
        if (isTrunk[child] === 1 || inStack[child] === 1) continue;
        const childLast = lastIndex(child);
        if (childLast > last) last = childLast;
      }
    }
    inStack[nodeIdx] = 0;
    lastIdxCache[nodeIdx] = last;
    return last;
  };

  const place = (nodeIdx: number, at: number) => {
    laneOf[nodeIdx] = at;
    const kids = children[nodeIdx];
    if (!kids) return;
    let branchRank = 0;
    for (let i = 0; i < kids.length; i += 1) {
      const child = kids[i] as number;
      if (isTrunk[child] === 1) continue;
      const isFirst = branchRank === 0;
      branchRank += 1;
      if ((laneOf[child] as number) >= 0) continue;
      if (isFirst) place(child, at);
      else branch(child);
    }
  };

  const branch = (nodeIdx: number) => {
    const p = parentIdx[nodeIdx] as number;
    const start = p >= 0 ? p : nodeIdx;
    const end = lastIndex(nodeIdx);
    let at = 1;
    for (;;) {
      const laneSpans = spans[at];
      if (!laneSpans) break;
      let collision = false;
      for (let i = 0; i < laneSpans.length; i += 1) {
        const span = laneSpans[i] as [number, number];
        if (start < span[1] && span[0] < end) {
          collision = true;
          break;
        }
      }
      if (!collision) break;
      at += 1;
    }
    let laneSpans = spans[at];
    if (!laneSpans) {
      laneSpans = [];
      spans[at] = laneSpans;
    }
    laneSpans.push([start, end]);
    place(nodeIdx, at);
  };

  for (let i = 0; i < len; i += 1) {
    if ((laneOf[i] as number) < 0) {
      const p = parentIdx[i] as number;
      if (p < 0 || (laneOf[p] as number) >= 0) branch(i);
    }
  }
  for (let i = 0; i < len; i += 1) {
    if ((laneOf[i] as number) < 0) branch(i); // cycles
  }

  const placed = new Array<PlacedNode>(len);
  for (let i = 0; i < len; i += 1) {
    const p = parentIdx[i] as number;
    const l = laneOf[i] as number;
    placed[i] = {
      item: items[i] as LineageGraphItem,
      index: i,
      lane: l >= 0 ? l : 0,
      parentIndex: p >= 0 ? p : null,
      trunk: isTrunk[i] === 1,
    };
  }
  return placed;
}

function ancestry(
  nodes: readonly PlacedNode[],
  selectedId: string | null | undefined,
): Set<string> {
  const path = new Set<string>();
  if (selectedId == null) return path;
  let node: PlacedNode | undefined;
  for (let i = 0; i < nodes.length; i += 1) {
    const candidate = nodes[i] as PlacedNode;
    if (candidate.item.id === selectedId) {
      node = candidate;
      break;
    }
  }
  while (node && !path.has(node.item.id)) {
    path.add(node.item.id);
    node = node.parentIndex === null ? undefined : nodes[node.parentIndex];
  }
  return path;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function LineageGraph({
  items,
  label,
  trunkId,
  selectedId = null,
  onSelect,
  orientation: orientationProp,
  defaultOrientation = 'horizontal',
  onOrientationChange,
  className,
}: LineageGraphProps) {
  const [ownOrientation, setOwnOrientation] = useState(defaultOrientation);
  const orientation = orientationProp ?? ownOrientation;
  const setOrientation = (next: LineageGraphOrientation) => {
    setOwnOrientation(next);
    onOrientationChange?.(next);
  };
  const nodes = useMemo(() => layoutLineage(items, trunkId), [items, trunkId]);
  const path = useMemo(() => ancestry(nodes, selectedId), [nodes, selectedId]);
  const scrollRef = useRef<HTMLDivElement>(null);
  const vertical = orientation === 'vertical';
  const count = nodes.length;
  let maxLane = 0;
  for (let i = 0; i < count; i += 1) {
    const l = (nodes[i] as PlacedNode).lane;
    if (l > maxLane) maxLane = l;
  }
  const lanes = maxLane + 1;

  // Time and lane coordinates, then mapped to x/y per orientation.
  const time = (i: number) =>
    vertical ? (count - 1 - i) * STEP + STEP / 2 : PAD + LABEL_SIDE + i * STEP;
  const across = (l: number) => PAD + l * LANE + (vertical ? 0 : LABEL_ROOM);
  const xy = (t: number, a: number) => (vertical ? `${a} ${t}` : `${t} ${a}`);
  const graphSize = 2 * PAD + (lanes - 1) * LANE;
  const width = vertical ? graphSize : 2 * (PAD + LABEL_SIDE) + (count - 1) * STEP;
  const height = vertical ? count * STEP : graphSize + LABEL_ROOM;

  // Keep the selected node in view inside the scroller only (never scrolls the page).
  useEffect(() => {
    const scroller = scrollRef.current;
    const target = scroller?.querySelector<HTMLElement | SVGElement>(
      `[data-node-id="${CSS.escape(selectedId ?? '')}"]`,
    );
    if (!scroller || !target) return;
    const box = scroller.getBoundingClientRect();
    const node = target.getBoundingClientRect();
    if (vertical && (node.top < box.top || node.bottom > box.bottom))
      scroller.scrollTop += node.top - box.top - box.height / 2;
    if (!vertical && (node.left < box.left || node.right > box.right))
      scroller.scrollLeft += node.left - box.left - box.width / 2;
  }, [selectedId, vertical]);

  const onKey = (event: KeyboardEvent, id: string) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    onSelect(id);
  };

  const graph = (
    <svg
      className="numereng-lineage-graph-svg"
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      aria-hidden={vertical || undefined}
      role={vertical ? undefined : 'group'}
      aria-label={vertical ? undefined : label}
    >
      {nodes.map((node) => {
        if (node.parentIndex === null) return null;
        const parent = nodes[node.parentIndex];
        if (!parent) return null;
        const pt = time(parent.index);
        const pa = across(parent.lane);
        const ct = time(node.index);
        const ca = across(node.lane);
        const sa = ca > pa ? 1 : ca < pa ? -1 : 0;
        const st = ct > pt ? 1 : ct < pt ? -1 : 0;
        const d =
          pa === ca
            ? `M${xy(pt, pa)}L${xy(ct, ca)}`
            : `M${xy(pt, pa)}L${xy(pt, ca - sa * RADIUS)}Q${xy(pt, ca)} ${xy(pt + st * RADIUS, ca)}L${xy(ct, ca)}`;
        return (
          <path
            key={`edge-${node.item.id}`}
            className={cn(
              'numereng-lineage-edge',
              node.trunk && parent.trunk && 'is-trunk',
              path.size > 0 && !path.has(node.item.id) && 'is-off',
            )}
            d={d}
          />
        );
      })}
      {nodes.map((node) => {
        const t = time(node.index);
        const a = across(node.lane);
        const x = vertical ? a : t;
        const y = vertical ? t : a;
        const selected = node.item.id === selectedId;
        const labelText = node.item.title ?? node.item.label;
        return (
          <g
            key={node.item.id}
            className={cn(
              'numereng-lineage-node',
              `tone-${node.item.tone}`,
              node.trunk && 'is-trunk',
              selected && 'is-selected',
              path.size > 0 && !path.has(node.item.id) && 'is-off',
            )}
            data-node-id={vertical ? undefined : node.item.id}
            {...(vertical ? EMPTY_PROPS : selected ? NODE_BUTTON_PRESSED : NODE_BUTTON_UNPRESSED)}
            aria-label={vertical ? undefined : labelText}
            onKeyDown={vertical ? undefined : (event: KeyboardEvent) => onKey(event, node.item.id)}
            onClick={() => onSelect(node.item.id)}
          >
            <title>{labelText}</title>
            {node.item.marked ? (
              <circle className="numereng-lineage-mark" cx={x} cy={y} r={9} />
            ) : null}
            <circle className="numereng-lineage-dot" cx={x} cy={y} r={node.trunk ? 5 : 4} />
            {!vertical && (node.item.marked || selected) ? (
              <text
                className="numereng-lineage-label"
                x={x}
                y={node.lane === 0 ? y - 13 : y + 19}
                textAnchor="middle"
              >
                {node.item.label}
              </text>
            ) : null}
          </g>
        );
      })}
    </svg>
  );

  return (
    <div className={cn('numereng-lineage', className)}>
      <div className="numereng-lineage-toolbar">
        <ChartToggleGroup
          ariaLabel="Graph layout"
          options={ORIENTATION_OPTIONS}
          value={orientation}
          onChange={setOrientation}
        />
      </div>
      <div
        ref={scrollRef}
        className={cn('numereng-lineage-graph', vertical ? 'is-vertical' : 'is-horizontal')}
        style={LINEAGE_GRAPH_STYLE}
      >
        {vertical ? (
          <div className="numereng-lineage-columns">
            {graph}
            <ol className="numereng-lineage-rows" aria-label={label}>
              {[...nodes].reverse().map((node) => {
                const selected = node.item.id === selectedId;
                return (
                  <li key={node.item.id}>
                    <button
                      type="button"
                      className={cn(
                        'numereng-lineage-row',
                        selected && 'is-selected',
                        path.size > 0 && !path.has(node.item.id) && 'is-off',
                      )}
                      data-node-id={node.item.id}
                      aria-pressed={selected}
                      title={node.item.title}
                      onClick={() => onSelect(node.item.id)}
                    >
                      <span className="numereng-lineage-row-label">
                        {node.item.label}
                        {node.item.marked ? ' ★' : ''}
                      </span>
                      <span className="numereng-lineage-row-text">{node.item.description}</span>
                    </button>
                  </li>
                );
              })}
            </ol>
          </div>
        ) : (
          graph
        )}
      </div>
    </div>
  );
}
