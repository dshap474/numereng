/**
 * Horizontal step funnel: one bar per stage with its count and the drop from the stage above,
 * drawn as plain HTML.
 *
 * USAGE:
 *   <Funnel
 *     ariaLabel="Pipeline funnel"
 *     stages={[{ id: 'listed', label: 'Listed', count: 100 }, { id: 'complete', label: 'Complete', count: 80, detail: [{ label: 'missing data', value: 20 }] }]}
 *     selected={selected}
 *     onSelect={setSelected}       // the clicked id, or null when the selected bar is clicked again
 *   />
 *
 * Bars keep the order given, first on top. `detail` rows (drop-off reasons and their counts)
 * follow the count and drop in the tooltip. While a stage is selected the other bars dim.
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type MouseEvent, type PointerEvent, useMemo, useRef, useState } from 'react';

import { chartTooltipHtml } from '../components/ChartTooltip';
import { NUMERENG_CHART_INSET } from '../core/geometry';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { useChartTheme } from '../hooks/useChartTheme';
import { liftColor } from './barGpu';
import { COMPACT_TOOLTIP_STYLE } from './barOverlay';
import { HtmlChart } from './HtmlChart';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface FunnelDetail {
  label: string;
  value: number;
}

export interface FunnelStage {
  id: string;
  label: string;
  count: number;
  /** Extra tooltip rows, such as drop-off reasons and their counts. */
  detail?: readonly FunnelDetail[] | undefined;
}

export interface FunnelProps {
  stages: readonly FunnelStage[];
  ariaLabel: string;
  /** Selected stage id; the other bars dim. */
  selected?: string | null | undefined;
  /** Clicked stage id, or null when the selected stage is clicked again. */
  onSelect?: ((id: string | null) => void) | undefined;
  formatValue?: ((value: number) => string) | undefined;
  /** Defaults to a package row height per stage. */
  height?: number | string | undefined;
  className?: string | undefined;
}

/** One stage's bar in chart pixels. */
interface FunnelBar {
  top: number;
  height: number;
  width: number;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const ROW_HEIGHT = 34;
const LABEL_WIDTH = 112;
const DIM_OPACITY = 0.35;
const GRID = { top: 4, right: NUMERENG_CHART_INSET + 96, bottom: 4, left: LABEL_WIDTH } as const;
/** ECharts' bar category gap here: a bar fills 72% of its stage's band. */
const BAR_FILL = 0.72;
/** Stage labels start this far in from the chart's left edge (ECharts' label margin). */
const STAGE_LABEL_LEFT = NUMERENG_CHART_INSET / 2;
/** The count label sits this far right of its bar. */
const VALUE_LABEL_DISTANCE = 5;
const DEFAULT_FORMAT = (value: number) => value.toLocaleString('en-US');

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

function funnelBars(stages: readonly FunnelStage[], size: readonly [number, number]): FunnelBar[] {
  const plotWidth = Math.max(0, size[0] - GRID.left - GRID.right);
  const plotHeight = Math.max(0, size[1] - GRID.top - GRID.bottom);
  const band = stages.length > 0 ? plotHeight / stages.length : 0;
  const max = Math.max(1, ...stages.map((stage) => stage.count));
  const thickness = band * BAR_FILL;
  return stages.map((stage, index) => ({
    top: GRID.top + (index + 0.5) * band - thickness / 2,
    height: thickness,
    width: (Math.max(0, stage.count) / max) * plotWidth,
  }));
}

/** The stage whose bar is under the point (ECharts' item trigger), or null. */
function barAt(bars: readonly FunnelBar[], x: number, y: number): number | null {
  const index = bars.findIndex(
    (bar) =>
      x >= GRID.left && x <= GRID.left + bar.width && y >= bar.top && y <= bar.top + bar.height,
  );
  return index < 0 ? null : index;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function Funnel({
  stages,
  ariaLabel,
  selected = null,
  onSelect,
  formatValue = DEFAULT_FORMAT,
  height,
  className,
}: FunnelProps) {
  const theme = useChartTheme();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const barsRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const hovered = useRef<HTMLElement | null>(null);
  const bars = useMemo(() => funnelBars(stages, size), [size, stages]);
  const drops = useMemo(
    () =>
      stages.map((stage, index) =>
        index === 0 ? null : (stages[index - 1]?.count ?? 0) - stage.count,
      ),
    [stages],
  );
  const state = useRef({ bars, stages, drops, formatValue });
  state.current = { bars, stages, drops, formatValue };
  const color = theme.palette[0] ?? theme.axis;
  const plotWidth = Math.max(0, size[0] - GRID.left - GRID.right);

  const unlift = () => {
    if (hovered.current) hovered.current.style.background = color;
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
    const current = state.current;
    const index = barAt(current.bars, x, y);
    const stage = index === null ? undefined : current.stages[index];
    // ECharts shows the pointer over any bar.
    event.currentTarget.style.cursor = stage ? 'pointer' : '';
    if (index === null || !stage) {
      leave();
      return;
    }
    const element = barsRef.current?.querySelector<HTMLElement>(`[data-stage="${index}"]`) ?? null;
    if (element !== hovered.current) {
      unlift();
      if (element) element.style.background = liftColor(color);
      hovered.current = element;
    }
    const drop = current.drops[index];
    showGpuTooltip(
      tooltipRef.current,
      chartTooltipHtml({
        date: stage.label,
        items: [
          { label: 'Count', value: current.formatValue(stage.count) },
          ...(typeof drop === 'number'
            ? [{ label: 'Drop', value: `−${current.formatValue(drop)}` }]
            : []),
          ...(stage.detail ?? []).map((row) => ({
            label: row.label,
            value: current.formatValue(row.value),
          })),
        ],
      }),
      [x, y],
      [bounds.width, bounds.height],
    );
  };
  const click = (event: MouseEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const index = barAt(bars, event.clientX - bounds.left, event.clientY - bounds.top);
    const stage = index === null ? undefined : stages[index];
    if (stage) onSelect?.(stage.id === selected ? null : stage.id);
  };

  const text = { fontFamily: theme.fontFamily, fontSize: theme.axisFontSize, color: theme.axis };
  return (
    <HtmlChart
      ariaLabel={ariaLabel}
      height={height ?? stages.length * ROW_HEIGHT + 8}
      className={className}
      interactive={Boolean(onSelect)}
      onPointerMove={move}
      onPointerLeave={leave}
      onClick={click}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      <div ref={barsRef} className="numereng-gpu-overlay" aria-hidden="true">
        {size[0] > 0
          ? stages.map((stage, index) => {
              const bar = bars[index] as FunnelBar;
              const opacity = selected === null || selected === stage.id ? 1 : DIM_OPACITY;
              const drop = drops[index];
              const count = formatValue(stage.count);
              const center = bar.top + bar.height / 2;
              return [
                <div
                  key={`${stage.id}-track`}
                  style={{
                    left: GRID.left,
                    top: bar.top,
                    width: plotWidth,
                    height: bar.height,
                    background: theme.grid,
                    opacity: theme.gridOpacity,
                  }}
                />,
                <div
                  key={`${stage.id}-bar`}
                  data-stage={index}
                  style={{
                    left: GRID.left,
                    top: bar.top,
                    width: bar.width,
                    height: bar.height,
                    background: color,
                    opacity,
                    borderRadius:
                      '0 var(--numereng-chart-radius-swatch) var(--numereng-chart-radius-swatch) 0',
                  }}
                />,
                <span
                  key={`${stage.id}-label`}
                  className="numereng-gpu-tick numereng-gpu-tick-start"
                  style={{
                    ...text,
                    left: STAGE_LABEL_LEFT,
                    top: center,
                    maxWidth: LABEL_WIDTH - NUMERENG_CHART_INSET,
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                  }}
                >
                  {stage.label}
                </span>,
                <span
                  key={`${stage.id}-value`}
                  className="numereng-gpu-tick numereng-gpu-tick-start"
                  style={{
                    ...text,
                    left: GRID.left + bar.width + VALUE_LABEL_DISTANCE,
                    top: center,
                    opacity,
                    whiteSpace: 'pre',
                  }}
                >
                  {drop ? `${count}  −${formatValue(drop)}` : count}
                </span>,
              ];
            })
          : null}
      </div>
      <div
        ref={tooltipRef}
        className="numereng-gpu-tooltip-box"
        role="tooltip"
        style={COMPACT_TOOLTIP_STYLE}
      />
    </HtmlChart>
  );
}
