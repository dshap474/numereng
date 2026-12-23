/**
 * Dated stacked areas, bars and overlay lines on one shared, evenly spaced date axis, drawn
 * with WebGPU (ChartGPU) and a DOM layer for labels, rules, crosshair, hover dots and tooltip.
 *
 * USAGE:
 *   <StackedTimeChart
 *     ariaLabel="Counts over time"
 *     dates={dates}
 *     series={[
 *       { key: 'a', label: 'Group A', kind: 'area', stack: 'total', values: groupA, step: true },
 *       { key: 'b', label: 'Group B', kind: 'area', stack: 'total', values: groupB, step: true },
 *       { key: 'target', label: 'Target', kind: 'line', values: target, step: true },
 *     ]}
 *     markers={[{ date: dates[40], label: 'change' }]}  // dashed vertical rules
 *     selected={dates.at(-1)}                            // solid vertical rule
 *     onDateClick={(date) => setDay(date)}               // a click anywhere in a date's column
 *   />
 *
 * `dates` and every series' `values` align by index (null is a gap). Series sharing a `stack`
 * id stack; bars of opposite sign stack away from zero. Colours default to the palette in
 * order (series 1 gold). `step` draws held counts as steps. Without `height` the chart takes
 * the package aspect ratio; inside a TimeSeriesChart shell pass `height="100%"`.
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type MouseEvent, type PointerEvent, useMemo, useRef, useState } from 'react';

import { chartTooltipHtml } from '../components/ChartTooltip';
import { valueUnit } from '../core/axisScale';
import { NUMERENG_CHART_ASPECT_RATIO, NUMERENG_CHART_INSET } from '../core/geometry';
import { hideGpuTooltip, showGpuTooltip } from '../core/gpuTooltip';
import { NumerengGpuChart, useNumerengFontGeneration } from '../core/NumerengGpuChart';
import { useChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';
import { crispLine } from './barGpu';
import { ChartTicks, COMPACT_TOOLTIP_STYLE, valueAxisTicks } from './barOverlay';
import {
  dateAxisTicks,
  type StackedFrame,
  type StackedModel,
  stackedIndexAt,
  stackedModel,
  stackedOption,
  stackedPaths,
} from './stackedTimeModel';
import { formatTooltipDate } from './timeAxisFormat';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface StackedTimeSeries {
  key: string;
  label: string;
  kind: 'area' | 'bar' | 'line';
  /** One value per date; null is a gap. */
  values: readonly (number | null)[];
  /** Series with the same id stack. */
  stack?: string | undefined;
  /** CSS colour; defaults to the palette slot of the series' position. */
  color?: string | undefined;
  /** Step-end joins for held counts (areas and lines). */
  step?: boolean | undefined;
}

export interface StackedTimeMarker {
  date: Date;
  label?: string | undefined;
}

export interface StackedTimeChartProps {
  dates: readonly Date[];
  series: readonly StackedTimeSeries[];
  ariaLabel: string;
  yFormat?: ((value: number) => string) | undefined;
  /** Dashed vertical rules at these dates. */
  markers?: readonly StackedTimeMarker[] | undefined;
  /** Solid vertical rule at this date. */
  selected?: Date | null | undefined;
  /** The clicked date's column, anywhere between the plot's top and bottom. */
  onDateClick?: ((date: Date, index: number) => void) | undefined;
  height?: number | string | undefined;
  className?: string | undefined;
}

interface DateRule {
  key: string;
  x: number;
  label?: string | undefined;
  selected: boolean;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const DEFAULT_FORMAT = (value: number) => value.toLocaleString('en-US');
const INSETS = {
  top: NUMERENG_CHART_INSET,
  right: NUMERENG_CHART_INSET,
  bottom: 28,
  left: 56,
} as const;
const MARKER_OPACITY = 0.7;
/** ECharts' markLine label sits this far above the line's top end. */
const MARKER_LABEL_DISTANCE = 5;
/** ECharts' hover symbol: a 7px empty circle with a 2px ring in the series colour. */
const DOT_SIZE = 7;
const DOT_FILL = '#fff';

// --------------------------------------------------------------------------- #
// Helpers
// --------------------------------------------------------------------------- #

function dayKey(date: Date): string {
  return date.toISOString().slice(0, 10);
}

function plotFrame([width, height]: readonly [number, number]): StackedFrame {
  return {
    left: INSETS.left,
    top: INSETS.top,
    right: INSETS.right,
    bottom: INSETS.bottom,
    width: Math.max(0, width - INSETS.left - INSETS.right),
    height: Math.max(0, height - INSETS.top - INSETS.bottom),
  };
}

function dateRules(
  labels: readonly string[],
  model: StackedModel,
  frame: StackedFrame,
  markers: readonly StackedTimeMarker[],
  selected: Date | null,
): DateRule[] {
  const index = new Map(labels.map((label, at) => [label, at]));
  const at = (date: Date) => {
    const found = index.get(dayKey(date));
    return found === undefined ? null : frame.left + (model.xs[found] as number) * frame.width;
  };
  const rules: DateRule[] = [];
  markers.forEach((marker, order) => {
    const x = at(marker.date);
    if (x !== null) rules.push({ key: `m${order}`, x, label: marker.label, selected: false });
  });
  const x = selected ? at(selected) : null;
  if (x !== null) rules.push({ key: 'selected', x, selected: true });
  return rules;
}

/** Place the hover dots in `container`, reusing its children; an empty list hides them. */
function paintDots(
  container: HTMLElement | null,
  dots: readonly { x: number; y: number; color: string }[],
): void {
  if (!container) return;
  while (container.childElementCount < dots.length) {
    const element = document.createElement('div');
    element.className = 'numereng-gpu-dot';
    const style = element.style;
    style.position = 'absolute';
    style.width = `${DOT_SIZE}px`;
    style.height = `${DOT_SIZE}px`;
    style.borderWidth = '2px';
    style.borderStyle = 'solid';
    style.background = DOT_FILL;
    style.borderRadius = '50%';
    style.boxSizing = 'border-box';
    container.appendChild(element);
  }
  for (let index = 0; index < container.children.length; index += 1) {
    const element = container.children[index] as HTMLElement;
    const dot = dots[index];
    if (!dot) {
      element.style.display = 'none';
      continue;
    }
    element.style.display = 'block';
    element.style.borderColor = dot.color;
    element.style.transform = `translate(${dot.x - DOT_SIZE / 2}px, ${dot.y - DOT_SIZE / 2}px)`;
  }
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function StackedTimeChart({
  dates,
  series,
  ariaLabel,
  yFormat = DEFAULT_FORMAT,
  markers = [],
  selected = null,
  onDateClick,
  height,
  className,
}: StackedTimeChartProps) {
  const theme = useChartTheme();
  const fonts = useNumerengFontGeneration();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  // Series in hover emphasis, as a flag string so a pointer move only renders on a change.
  const [liftKey, setLiftKey] = useState('');
  const crosshairRef = useRef<HTMLDivElement | null>(null);
  const dotsRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);

  const labels = useMemo(() => dates.map(dayKey), [dates]);
  const colors = useMemo(
    () =>
      series.map((item, index) =>
        item.color
          ? resolveCssColor(item.color)
          : (theme.palette[index % theme.palette.length] ?? theme.axis),
      ),
    [series, theme],
  );
  const model = useMemo(() => stackedModel(dates, series, colors), [colors, dates, series]);
  const paths = useMemo(() => stackedPaths(model), [model]);
  const frame = useMemo(() => plotFrame(size), [size]);
  const lifted = useMemo(() => [...liftKey].map((flag) => flag === '1'), [liftKey]);
  const option = useMemo(
    () => stackedOption({ theme, model, paths, frame, lifted }),
    [frame, lifted, model, paths, theme],
  );
  const yTicks = useMemo(
    () =>
      frame.height > 0
        ? valueAxisTicks({
            scale: model.scale,
            format: yFormat,
            at: (unit) => frame.top + (1 - unit) * frame.height,
            side: 'left',
            edge: frame.left,
            fontSize: theme.axisFontSize,
          })
        : [],
    [frame, model.scale, theme.axisFontSize, yFormat],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: fonts re-measures once web fonts load.
  const xTicks = useMemo(
    () => dateAxisTicks(labels, model, frame, theme.axisFontSize),
    [fonts, frame, labels, model, theme.axisFontSize],
  );
  const rules = useMemo(
    () => dateRules(labels, model, frame, markers, selected),
    [frame, labels, markers, model, selected],
  );
  const state = useRef({ dates, series, model, frame, colors, yFormat, liftKey });
  state.current = { dates, series, model, frame, colors, yFormat, liftKey };

  const inPlot = (x: number, y: number) => {
    const { frame: plot, model: current } = state.current;
    return (
      current.count > 0 &&
      x >= plot.left &&
      x <= plot.left + plot.width &&
      y >= plot.top &&
      y <= plot.top + plot.height
    );
  };
  const leave = () => {
    const crosshair = crosshairRef.current;
    if (crosshair) crosshair.style.visibility = 'hidden';
    paintDots(dotsRef.current, []);
    hideGpuTooltip(tooltipRef.current);
    if (state.current.liftKey !== '') setLiftKey('');
  };
  const move = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    if (!inPlot(x, y)) {
      leave();
      return;
    }
    const current = state.current;
    const { frame: plot, model: shapes } = current;
    const index = stackedIndexAt(shapes, plot, x);
    const pointX = plot.left + (shapes.xs[index] as number) * plot.width;
    const crosshair = crosshairRef.current;
    if (crosshair) {
      crosshair.style.transform = `translateX(${crispLine(pointX)}px)`;
      crosshair.style.visibility = 'visible';
    }
    // ECharts' axis trigger emphasises every non-bar series with a value at the date.
    const flags = shapes.shapes.map(
      (shape) => shape.kind !== 'bar' && !Number.isNaN(shape.top[index] as number),
    );
    const key = flags.map((flag) => (flag ? '1' : '0')).join('');
    if (key !== current.liftKey) setLiftKey(key);
    paintDots(
      dotsRef.current,
      shapes.shapes.flatMap((shape, at) =>
        flags[at]
          ? [
              {
                x: pointX,
                y:
                  plot.top +
                  (1 - valueUnit(shapes.scale, shape.top[index] as number)) * plot.height,
                color: shape.color,
              },
            ]
          : [],
      ),
    );
    const date = current.dates[index];
    showGpuTooltip(
      tooltipRef.current,
      date
        ? chartTooltipHtml({
            date: formatTooltipDate(date),
            items: current.series.flatMap((item, at) => {
              const value = item.values[index];
              if (value === null || value === undefined || !Number.isFinite(value)) return [];
              return [
                {
                  label: item.label,
                  value: current.yFormat(value),
                  swatch: current.colors[at] ?? '',
                },
              ];
            }),
          })
        : '',
      [x, y],
      [bounds.width, bounds.height],
    );
  };
  const click = (event: MouseEvent<HTMLDivElement>) => {
    if (!onDateClick) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    if (!inPlot(x, y)) return;
    const index = stackedIndexAt(state.current.model, state.current.frame, x);
    const date = state.current.dates[index];
    if (date) onDateClick(date, index);
  };

  const labelStyle = {
    fontSize: theme.axisFontSize,
    fontFamily: theme.fontFamily,
    color: theme.axis,
  };
  const chart = (
    <NumerengGpuChart
      option={option}
      ariaLabel={ariaLabel}
      height={height ?? '100%'}
      className={className}
      interactive={Boolean(onDateClick)}
      onPointerMove={move}
      onPointerLeave={leave}
      onClick={click}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      <div className="numereng-gpu-overlay" aria-hidden="true">
        <ChartTicks ticks={yTicks} theme={theme} />
        <ChartTicks ticks={xTicks} theme={theme} />
        {rules.map((rule) =>
          rule.selected ? (
            <div
              key={rule.key}
              style={{
                left: crispLine(rule.x),
                top: frame.top,
                width: 1,
                height: frame.height,
                background: theme.focus,
              }}
            />
          ) : (
            <div
              key={rule.key}
              className="numereng-gpu-rule-dashed-vertical"
              style={{
                left: crispLine(rule.x),
                top: frame.top,
                height: frame.height,
                color: theme.axis,
                opacity: MARKER_OPACITY,
              }}
            />
          ),
        )}
        {rules.map((rule) =>
          rule.label ? (
            <span
              key={`${rule.key}-label`}
              className="numereng-gpu-tick"
              style={{
                ...labelStyle,
                left: rule.x,
                top: frame.top - MARKER_LABEL_DISTANCE,
                transform: 'translate(-50%, -100%)',
              }}
            >
              {rule.label}
            </span>
          ) : null,
        )}
        <div
          ref={crosshairRef}
          className="numereng-gpu-crosshair-x"
          style={{ top: frame.top, height: frame.height, color: theme.crosshair }}
        />
        <div ref={dotsRef} />
      </div>
      <div
        ref={tooltipRef}
        className="numereng-gpu-tooltip-box"
        role="tooltip"
        style={COMPACT_TOOLTIP_STYLE}
      />
    </NumerengGpuChart>
  );
  if (height != null) return chart;
  return <div style={{ aspectRatio: `${NUMERENG_CHART_ASPECT_RATIO} / 1` }}>{chart}</div>;
}
