/**
 * WebGPU host for a MarketScene: the panes' layers on one ChartGPU plot, and a DOM layer
 * for axis labels and rules, titles, legend, event marks, the linked dashed crosshair with
 * the price pinned to its axis, and the tooltip. Hover is resolved like ECharts' axis
 * trigger and written straight to the DOM, so pointer moves never re-render React.
 *
 * USAGE:
 *   <MarketSceneChart scene={scene} ariaLabel="Session" tooltip={(params) => html} />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type PointerEvent, useCallback, useMemo, useRef, useState } from 'react';

import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart, useNumerengFontGeneration } from '../core/NumerengGpuChart';
import { useChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import { layoutMarketScene, type MarketScene, type SceneText, sceneLength } from './marketScene';
import { marketSceneGpuOption } from './marketSceneGpu';
import { resolveSceneHover, type SceneTooltipParam } from './marketSceneHover';
import { marketSceneMarks, sceneTextWidth } from './marketSceneMarks';

import './marketScene.css';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface MarketSceneChartProps {
  scene: MarketScene;
  ariaLabel: string;
  /** Axis tooltip HTML for the hovered params; empty hides the tooltip. */
  tooltip: (params: SceneTooltipParam[]) => string;
  /** Extra class on the tooltip box. */
  tooltipClassName?: string | undefined;
  height?: number | string | undefined;
  className?: string | undefined;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const TEXT_SHIFT = {
  start: '0',
  center: '-50%',
  end: '-100%',
  top: '0',
  middle: '-50%',
  bottom: '-100%',
} as const;
/** ECharts' axis-pointer label margin from the axis. */
const POINTER_LABEL_MARGIN = 3;
/** Legend icon width and the gap before its text (ECharts defaults here). */
const LEGEND_ICON = 12;
const LEGEND_ICON_GAP = 5;
const LEGEND_ITEM_GAP = 2;

// --------------------------------------------------------------------------- #
// Overlay pieces
// --------------------------------------------------------------------------- #

function textStyle(text: SceneText) {
  return {
    left: text.x,
    top: text.y,
    color: text.color,
    transform: `translate(${TEXT_SHIFT[text.align]}, ${TEXT_SHIFT[text.baseline]})`,
    ...(text.background
      ? { background: text.background, padding: '2px 4px', borderRadius: 2 }
      : {}),
  };
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function MarketSceneChart({
  scene,
  ariaLabel,
  tooltip,
  tooltipClassName,
  height = '100%',
  className,
}: MarketSceneChartProps) {
  const theme = useChartTheme();
  const fontGeneration = useNumerengFontGeneration();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const axisColor = useMemo(() => resolveCssColor(theme.axis), [theme.axis]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: fontGeneration re-measures label widths after web fonts load.
  const layout = useMemo(
    () =>
      size[0] > 0 && size[1] > 0
        ? layoutMarketScene(scene, {
            width: size[0],
            height: size[1],
            fontSize: theme.axisFontSize,
            axisColor,
          })
        : null,
    [axisColor, fontGeneration, scene, size, theme.axisFontSize],
  );
  const option = useMemo(() => marketSceneGpuOption(theme, layout), [layout, theme]);
  const marks = useMemo(
    () => (layout ? marketSceneMarks(layout, theme.axisFontSize) : null),
    [layout, theme.axisFontSize],
  );

  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const crossRef = useRef<HTMLDivElement | null>(null);
  const labelRef = useRef<HTMLDivElement | null>(null);
  const pointerRefs = useRef(new Map<number, HTMLDivElement>());
  const state = useRef({ layout, marks, scene, tooltip });
  state.current = { layout, marks, scene, tooltip };

  const leave = useCallback((event?: PointerEvent<HTMLDivElement>) => {
    for (const element of pointerRefs.current.values()) element.style.visibility = 'hidden';
    if (crossRef.current) crossRef.current.style.visibility = 'hidden';
    if (labelRef.current) labelRef.current.style.visibility = 'hidden';
    hideGpuTooltip(tooltipRef.current);
    if (event) event.currentTarget.style.cursor = '';
  }, []);

  const move = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const current = state.current;
      if (!current.layout) return;
      const bounds = event.currentTarget.getBoundingClientRect();
      const x = event.clientX - bounds.left;
      const y = event.clientY - bounds.top;
      const hover = resolveSceneHover(current.layout, current.scene.link, x, y);
      const spot = current.marks?.hotspots.find(
        (item) => x >= item.left && x <= item.right && y >= item.top && y <= item.bottom,
      );
      event.currentTarget.style.cursor = spot ? 'pointer' : '';
      if (!hover && !spot) {
        leave();
        return;
      }
      for (const [index, element] of pointerRefs.current) {
        const at = hover?.pointers.get(index);
        if (at == null) element.style.visibility = 'hidden';
        else {
          element.style.visibility = 'visible';
          element.style.transform = `translateX(${Math.floor(at)}px)`;
        }
      }
      const cross = hover?.cross;
      const crossPane = cross ? current.layout.panes[cross.pane] : undefined;
      if (crossRef.current) {
        if (cross && crossPane) {
          crossRef.current.style.visibility = 'visible';
          crossRef.current.style.left = `${crossPane.rect.left}px`;
          crossRef.current.style.width = `${crossPane.rect.width}px`;
          crossRef.current.style.transform = `translateY(${Math.floor(cross.y)}px)`;
        } else crossRef.current.style.visibility = 'hidden';
      }
      const label = labelRef.current;
      if (label) {
        const format = crossPane?.pane.y.pointerFormat;
        if (cross && crossPane && crossPane.pane.y.pointer === 'label' && format) {
          label.textContent = format(cross.value);
          label.style.visibility = 'visible';
          label.style.transform = `translate(calc(${crossPane.rect.left - POINTER_LABEL_MARGIN}px - 100%), calc(${cross.y}px - 50%))`;
        } else label.style.visibility = 'hidden';
      }
      showGpuTooltip(
        tooltipRef.current,
        spot ? spot.html : hover ? current.tooltip(hover.params) : '',
        [x, y],
        [bounds.width, bounds.height],
      );
    },
    [leave],
  );

  const fontStyle = {
    fontSize: theme.axisFontSize,
    fontFamily: theme.fontFamily,
  };
  const legend = scene.legend;
  return (
    <NumerengGpuChart
      option={option}
      ariaLabel={ariaLabel}
      height={height}
      className={className}
      interactive
      onPointerMove={move}
      onPointerLeave={leave}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      {layout && marks ? (
        <div className="numereng-gpu-overlay" aria-hidden="true">
          {[...layout.rules, ...marks.rules].map((rule) => (
            <div
              key={rule.key}
              className={
                rule.pattern === 'dotted'
                  ? 'numereng-market-rule numereng-market-rule-dotted'
                  : 'numereng-market-rule'
              }
              style={{
                left: rule.left,
                top: rule.top,
                width: rule.width,
                height: rule.height,
                color: rule.color,
                ...(rule.pattern === 'solid' ? { background: rule.color } : {}),
                ...(rule.opacity == null ? {} : { opacity: rule.opacity }),
              }}
            />
          ))}
          {marks.paths.length > 0 ? (
            <svg className="numereng-gpu-marks" width="100%" height="100%">
              {marks.paths.map((path) => (
                <path
                  key={path.key}
                  d={path.d}
                  fill={path.fill}
                  {...(path.stroke ? { stroke: path.stroke, strokeWidth: path.strokeWidth } : {})}
                />
              ))}
            </svg>
          ) : null}
          {[...layout.texts, ...marks.texts].map((text) => (
            <span
              key={text.key}
              className="numereng-market-text"
              style={{ ...fontStyle, ...textStyle(text) }}
            >
              {text.text}
            </span>
          ))}
          {legend ? (
            <div
              className="numereng-market-legend"
              style={{
                ...fontStyle,
                color: axisColor,
                right: sceneLength(legend.right, layout.width),
                top: sceneLength(legend.top, layout.height),
                left: 'auto',
                gap: LEGEND_ITEM_GAP,
                width:
                  LEGEND_ICON +
                  LEGEND_ICON_GAP +
                  Math.max(
                    0,
                    ...legend.items.map((item) => sceneTextWidth(item.label, theme.axisFontSize)),
                  ),
              }}
            >
              {legend.items.map((item) => (
                <span key={item.label} className="numereng-market-legend-item">
                  <svg width={LEGEND_ICON} height={8} aria-hidden="true">
                    <line
                      x1={0}
                      x2={LEGEND_ICON}
                      y1={4}
                      y2={4}
                      stroke={item.color}
                      strokeWidth={2}
                    />
                    <circle cx={6} cy={4} r={2.5} fill={theme.background} stroke={item.color} />
                  </svg>
                  {item.label}
                </span>
              ))}
            </div>
          ) : null}
          {layout.panes.map((pane, index) =>
            pane.pane.x.pointer ? (
              <div
                key={pane.pane.id}
                ref={(element) => {
                  if (element) pointerRefs.current.set(index, element);
                  else pointerRefs.current.delete(index);
                }}
                className="numereng-gpu-crosshair-x"
                style={{ top: pane.rect.top, height: pane.rect.height, color: theme.crosshair }}
              />
            ) : null,
          )}
          <div
            ref={crossRef}
            className="numereng-market-crosshair-y"
            style={{ color: theme.crosshair }}
          />
          <div
            ref={labelRef}
            className="numereng-market-pointer-label"
            style={{
              ...fontStyle,
              background: theme.tooltipBackground,
              borderColor: theme.tooltipBorder,
              color: theme.tooltipText,
            }}
          />
        </div>
      ) : null}
      <div
        ref={tooltipRef}
        className={`numereng-gpu-tooltip-box ${tooltipClassName ?? ''}`.trim()}
        role="tooltip"
      />
    </NumerengGpuChart>
  );
}
