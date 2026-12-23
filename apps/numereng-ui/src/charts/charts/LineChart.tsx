/**
 * Package-owned time-series line renderer with benchmark and visibility semantics, drawn
 * with WebGPU (ChartGPU) and DOM overlays for labels, rules, crosshair and tooltip.
 *
 * USAGE:
 *   <LineChart series={series} hiddenSeries={hidden} height={320} />
 *
 * Hovering a legend row (emphasizedSeries) eases the other series down; pointing at the
 * plot never focuses a series. Without WebGPU the chart shows its error state.
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { useEffect, useMemo, useRef, useState } from 'react';

import {
  linkedPaneGrid,
  PANE_LABEL_MARGIN,
  showsSharedAxis,
  useMultiPaneLink,
} from '../components/MultiPaneContext';
import {
  axisNameBand,
  axisNameThickness,
  NUMERENG_CHART_INSET,
  NUMERENG_CHART_LABEL_GAP,
} from '../core/geometry';
import { NumerengGpuChart, useNumerengFontGeneration } from '../core/NumerengGpuChart';
import { useChartTheme } from '../hooks/useChartTheme';
import type { NumerengPadding } from '../types/contracts';
import { axisLabelWidth } from './axisLabelWidth';
import type { NumerengInterpolation } from './interpolation';
import { LineChartOverlay, useLineHover } from './LineChartOverlay';
import { lineDashes, lineGeometry, lineGpuOption } from './lineGpu';
import { type LineInsetMode, lineInsets, lineLayout } from './lineLayout';
import { buildLinePlot } from './lineModel';
import {
  indexBenchmarksToPrimary,
  type NumerengLineSeries,
  type NumerengXBand,
  type NumerengYBand,
  normalizeLineSeries,
  paddedDomain,
  primaryValueDomain,
  sharedValueDomain,
} from './lineSeries';
import { formatNumerengValue } from './qfValueFormat';

export {
  axisIndexForSeries,
  indexBenchmarksToPrimary,
  type NumerengAreaGradient,
  type NumerengAreaGradientStop,
  type NumerengLineMark,
  type NumerengLineModel,
  type NumerengLinePoint,
  type NumerengLineSeries,
  type NumerengXBand,
  type NumerengYBand,
  normalizeLineSeries,
  primaryValueDomain,
} from './lineSeries';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface LineChartProps {
  series: readonly NumerengLineSeries[];
  /** Explicit height; omit to let the package apply its default chart aspect ratio. */
  height?: number | string;
  ariaLabel?: string;
  className?: string;
  hiddenSeries?: ReadonlySet<string>;
  xDomain?: readonly [Date, Date];
  /** Time-axis ticks and built-in tooltip clock; local preserves the existing default. */
  timeZone?: 'local' | 'utc';
  yDomain?: readonly [number, number];
  ySecondaryDomain?: readonly [number, number];
  yTertiaryDomain?: readonly [number, number];
  benchmarkDomain?: readonly [number, number];
  /**
   * `own` (default) autoscales benchmarks on their hidden axis. `primary` indexes each
   * benchmark to the first primary series at the first visible time and gives both axes
   * one domain spanning the primary series and the indexed benchmark, so the benchmark's
   * returns read on the primary scale and it is never clipped. `shared` keeps already
   * comparable values unchanged on the primary axis (portfolio NAV and drawdown).
   */
  benchmarkScale?: 'own' | 'primary' | 'shared';
  yScaleType?: 'linear' | 'log';
  benchmarkScaleType?: 'linear' | 'log';
  yAxisInverse?: boolean;
  ySecondaryAxisInverse?: boolean;
  ySplitNumber?: number;
  yFormat?: (value: number) => string;
  ySecondaryFormat?: (value: number) => string;
  yTertiaryFormat?: (value: number) => string;
  yAxisName?: string;
  ySecondaryAxisName?: string;
  yTertiaryAxisName?: string;
  thresholdY?: number;
  /** Dashed vertical reference line at this time (where a backtest ends and paper begins). */
  thresholdX?: Date;
  /** Background bands; memoize the array so series data is not re-mapped on every render. */
  xBands?: readonly NumerengXBand[];
  /** Shaded value ranges on the primary axis; memoize the array. */
  yBands?: readonly NumerengYBand[];
  padding?: NumerengPadding;
  tooltipHtml?: (date: Date) => string;
  tooltip?: boolean;
  preservePlotGeometry?: boolean;
  showXAxis?: boolean;
  showYAxis?: boolean;
  showYAxisLabels?: boolean;
  emphasizedSeries?: string | null;
  visibleSecondaryAxis?: boolean;
  visibleTertiaryAxis?: boolean;
  /** How every line joins its points unless a series sets its own; linear by default. */
  interpolation?: NumerengInterpolation;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const EMPTY_HIDDEN = new Set<string>();
const DEFAULT_PADDING = { top: 20, right: 20, bottom: 40, left: 70 };
const DEFAULT_FORMAT = (value: number) => String(value);
const DIM_OPACITY = 0.25;
/** Focus changes fade the other lines over this many milliseconds. */
const FOCUS_FADE_MS = 160;
// Past this many drawn points a fade frame costs more than a frame budget, so focus then
// snaps in one restyle instead.
const FOCUS_FADE_MAX_POINTS = 20_000;
/** Linked panes are short, so three value ticks keep the labels from crowding. */
const LINKED_Y_SPLIT_NUMBER = 3;

// --------------------------------------------------------------------------- #
// Focus fade
// --------------------------------------------------------------------------- #

// Each series' opacity multiplier eases from where it is toward 1 (focused, or no focus)
// or DIM_OPACITY. Without matchMedia (jsdom), under reduced motion, or when `fade` is off
// (a heavy chart) it jumps instead.
function useFocusFade(
  ids: readonly string[],
  target: string | null,
  fade: boolean,
): ReadonlyMap<string, number> {
  const [levels, setLevels] = useState<ReadonlyMap<string, number>>(() => new Map());
  const levelsRef = useRef(levels);
  const idsKey = ids.join('\u0000');
  useEffect(() => {
    const ids = idsKey ? idsKey.split('\u0000') : [];
    const goal = new Map(ids.map((id) => [id, target == null || id === target ? 1 : DIM_OPACITY]));
    const from = new Map(ids.map((id) => [id, levelsRef.current.get(id) ?? 1]));
    const commit = (next: ReadonlyMap<string, number>) => {
      levelsRef.current = next;
      setLevels(next);
    };
    const animates =
      fade &&
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!animates) {
      commit(goal);
      return;
    }
    if (ids.every((id) => from.get(id) === goal.get(id))) return;
    const start = performance.now();
    let frame = 0;
    let scheduling = false;
    // A frame that fires synchronously (test shims) jumps straight to the goal.
    const schedule = () => {
      scheduling = true;
      frame = window.requestAnimationFrame(step);
      scheduling = false;
    };
    const step = (now: number) => {
      if (scheduling) {
        commit(goal);
        return;
      }
      const progress = Math.min(1, (now - start) / FOCUS_FADE_MS);
      const eased = 1 - (1 - progress) ** 3;
      commit(
        new Map(
          ids.map((id) => {
            const a = from.get(id) ?? 1;
            const b = goal.get(id) ?? 1;
            return [id, a + (b - a) * eased];
          }),
        ),
      );
      if (progress < 1) schedule();
    };
    schedule();
    return () => window.cancelAnimationFrame(frame);
  }, [idsKey, target, fade]);
  return levels;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function LineChart({
  series,
  height,
  ariaLabel = 'Time series chart',
  className,
  hiddenSeries = EMPTY_HIDDEN,
  xDomain,
  timeZone = 'local',
  yDomain: callerYDomain,
  ySecondaryDomain,
  yTertiaryDomain,
  benchmarkDomain,
  benchmarkScale = 'own',
  yScaleType = 'linear',
  benchmarkScaleType = 'linear',
  yAxisInverse = false,
  ySecondaryAxisInverse = false,
  ySplitNumber,
  yFormat,
  ySecondaryFormat,
  yTertiaryFormat,
  yAxisName,
  ySecondaryAxisName,
  yTertiaryAxisName,
  thresholdY,
  thresholdX,
  xBands,
  yBands,
  padding = DEFAULT_PADDING,
  tooltipHtml,
  tooltip = true,
  preservePlotGeometry = false,
  showXAxis = true,
  showYAxis = true,
  showYAxisLabels = showYAxis,
  emphasizedSeries = null,
  visibleSecondaryAxis,
  visibleTertiaryAxis,
  interpolation,
}: LineChartProps) {
  const theme = useChartTheme();
  // Label widths are measured text: re-measure once the web fonts arrive.
  const fontGeneration = useNumerengFontGeneration();
  // Inside a linked multi-pane stack the shell owns the geometry: fixed gutters, one
  // shared time axis on the bottom pane, and a domain every pane plots against.
  const link = useMultiPaneLink();
  const linkedGrid = useMemo(() => (link ? linkedPaneGrid(link) : null), [link]);
  const drawsTimeAxis = showXAxis && (link ? showsSharedAxis(link.position) : true);
  const dividesBelow = Boolean(link) && !drawsTimeAxis;
  const resolvedXDomain = xDomain ?? link?.xDomain ?? undefined;
  const resolvedYSplitNumber = ySplitNumber ?? (link ? LINKED_Y_SPLIT_NUMBER : undefined);
  // A stack that renders one tooltip for every pane turns the per-pane tooltip off.
  const drawsTooltip = tooltip && !link?.shellTooltip;
  const sharesScale = benchmarkScale !== 'own';
  const model = useMemo(() => {
    const normalized = normalizeLineSeries(series, hiddenSeries);
    return benchmarkScale === 'primary'
      ? {
          ...normalized,
          plotted: indexBenchmarksToPrimary(normalized.plotted, resolvedXDomain?.[0]),
        }
      : normalized;
  }, [hiddenSeries, resolvedXDomain, series, benchmarkScale]);
  // Screen readers hear which series the chart draws, as the canvas carries no text.
  const plottedLabels = model.plotted.map((item) => item.label ?? item.key).filter(Boolean);
  const accessibleLabel = plottedLabels.length
    ? `${ariaLabel} representing ${plottedLabels.join(', ')}`
    : ariaLabel;
  // A shared benchmark scale needs one explicit domain on both value axes.
  const yDomain = useMemo(
    () =>
      callerYDomain ??
      (sharesScale && model.plotted.some((item) => item.isBenchmark)
        ? paddedDomain(sharedValueDomain(model.plotted), yScaleType)
        : undefined),
    [callerYDomain, model.plotted, sharesScale, yScaleType],
  );
  // `NumerengSeries.valueFormat` is the series' own value-to-text rule: it renders that
  // series' tooltip row and, when the caller supplied no axis formatter, the value
  // labels of the axis the series is plotted against.
  const axisFormatters = useMemo(() => {
    const formatterFor = (axis: 'primary' | 'secondary' | 'tertiary') => {
      const owner = model.plotted.find(
        (item) =>
          !item.isBenchmark && (item.axis ?? 'primary') === axis && item.valueFormat !== undefined,
      );
      const format = owner?.valueFormat;
      if (format === undefined) return null;
      return (value: number) => formatNumerengValue(value, format);
    };
    return {
      primary: formatterFor('primary'),
      secondary: formatterFor('secondary'),
      tertiary: formatterFor('tertiary'),
    };
  }, [model.plotted]);
  const resolvedYFormat = yFormat ?? axisFormatters.primary ?? DEFAULT_FORMAT;
  const resolvedYSecondaryFormat = ySecondaryFormat ?? axisFormatters.secondary ?? DEFAULT_FORMAT;
  const resolvedYTertiaryFormat = yTertiaryFormat ?? axisFormatters.tertiary ?? DEFAULT_FORMAT;
  // Linked panes report how wide their value labels run so the stack can size one gutter
  // that fits every pane; the widest pane wins and the axes line up. A rotated value-axis
  // name adds its own band to that gutter and is placed from the same measurement.
  const requestLeftInset = link?.requestLeftInset;
  // biome-ignore lint/correctness/useExhaustiveDependencies: fontGeneration re-measures after web fonts load.
  const labelWidth = useMemo(() => {
    if ((!requestLeftInset && !yAxisName) || !showYAxisLabels) return 0;
    return axisLabelWidth({
      domain: primaryValueDomain(model.plotted, yDomain),
      scale: yScaleType,
      splitNumber: resolvedYSplitNumber ?? LINKED_Y_SPLIT_NUMBER,
      format: resolvedYFormat,
      fontSize: theme.axisFontSize,
    });
  }, [
    fontGeneration,
    model.plotted,
    requestLeftInset,
    yAxisName,
    resolvedYSplitNumber,
    showYAxisLabels,
    resolvedYFormat,
    theme.axisFontSize,
    yDomain,
    yScaleType,
  ]);
  const nameBand = yAxisName ? axisNameBand(theme.axisFontSize) : 0;
  useEffect(() => {
    requestLeftInset?.(labelWidth + nameBand);
  }, [labelWidth, nameBand, requestLeftInset]);
  // The name's outer edge sits on the card inset: in a stack at the shared gutter's edge,
  // otherwise one label gap beyond the measured value labels.
  const yAxisNameGap = linkedGrid
    ? linkedGrid.left - NUMERENG_CHART_INSET - axisNameThickness(theme.axisFontSize)
    : Math.ceil(labelWidth) + NUMERENG_CHART_LABEL_GAP * 2;

  const plot = useMemo(
    () =>
      buildLinePlot({
        plotted: model.plotted,
        theme,
        xDomain: resolvedXDomain,
        yDomain,
        ySecondaryDomain,
        yTertiaryDomain,
        benchmarkDomain,
        benchmarkScale,
        yScaleType,
        benchmarkScaleType,
        yAxisInverse,
        ySecondaryAxisInverse,
        ySplitNumber: resolvedYSplitNumber,
        formats: {
          primary: resolvedYFormat,
          secondary: resolvedYSecondaryFormat,
          tertiary: resolvedYTertiaryFormat,
        },
        names: { primary: yAxisName, secondary: ySecondaryAxisName, tertiary: yTertiaryAxisName },
        showYAxisLabels,
        visibleSecondaryAxis,
        visibleTertiaryAxis,
        thresholdY,
        interpolation,
        timeZone,
      }),
    [
      benchmarkDomain,
      benchmarkScale,
      benchmarkScaleType,
      interpolation,
      model.plotted,
      resolvedXDomain,
      resolvedYFormat,
      resolvedYSecondaryFormat,
      resolvedYSplitNumber,
      resolvedYTertiaryFormat,
      showYAxisLabels,
      theme,
      thresholdY,
      timeZone,
      visibleSecondaryAxis,
      visibleTertiaryAxis,
      yAxisInverse,
      yAxisName,
      yDomain,
      yScaleType,
      ySecondaryAxisInverse,
      ySecondaryAxisName,
      ySecondaryDomain,
      yTertiaryAxisName,
      yTertiaryDomain,
    ],
  );
  const insetMode = useMemo<LineInsetMode>(() => {
    if (linkedGrid) return { mode: 'fixed', insets: linkedGrid };
    if (preservePlotGeometry) return { mode: 'fixed', insets: { ...padding } };
    return { mode: 'contain', nameBand };
  }, [linkedGrid, nameBand, padding, preservePlotGeometry]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: fontGeneration re-measures after web fonts load.
  const insets = useMemo(
    () => lineInsets(plot, insetMode, theme.axisFontSize, drawsTimeAxis),
    [drawsTimeAxis, fontGeneration, insetMode, plot, theme.axisFontSize],
  );
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: fontGeneration re-measures after web fonts load.
  const layout = useMemo(
    () =>
      size[0] > 0 && size[1] > 0
        ? lineLayout(plot, insets, {
            width: size[0],
            height: size[1],
            fontSize: theme.axisFontSize,
            drawsTimeAxis,
            timeZone,
            primaryNameGap: yAxisNameGap,
            labelMargin: linkedGrid ? PANE_LABEL_MARGIN : NUMERENG_CHART_LABEL_GAP,
          })
        : null,
    [
      drawsTimeAxis,
      fontGeneration,
      insets,
      linkedGrid,
      plot,
      size,
      theme.axisFontSize,
      timeZone,
      yAxisNameGap,
    ],
  );
  const geometry = useMemo(() => lineGeometry(plot, dividesBelow), [dividesBelow, plot]);
  const plotWidth = layout?.plot.width ?? 0;
  const plotHeight = layout?.plot.height ?? 0;
  const dashes = useMemo(
    () => lineDashes(plot, geometry, plotWidth, plotHeight),
    [geometry, plot, plotHeight, plotWidth],
  );
  // Only a hovered legend row (emphasizedSeries) focuses a series; the plot never does.
  const seriesIds = useMemo(() => plot.series.map((item) => item.key), [plot]);
  const focusTarget =
    emphasizedSeries != null && seriesIds.includes(emphasizedSeries) ? emphasizedSeries : null;
  const drawnPoints = useMemo(
    () => plot.series.reduce((total, item) => total + item.times.length, 0),
    [plot],
  );
  const focus = useFocusFade(seriesIds, focusTarget, drawnPoints <= FOCUS_FADE_MAX_POINTS);
  // Series swaps and legend toggles repaint instantly; a focus change only rebuilds this
  // small option around the same typed arrays.
  const option = useMemo(
    () =>
      lineGpuOption({
        theme,
        plot,
        geometry,
        dashes,
        insets,
        plotSize: [plotWidth, plotHeight],
        focus,
        xBands,
        yBands,
        thresholdY,
      }),
    [
      dashes,
      focus,
      geometry,
      insets,
      plot,
      plotHeight,
      plotWidth,
      theme,
      thresholdY,
      xBands,
      yBands,
    ],
  );
  const hover = useLineHover({
    plot,
    layout,
    enabled: drawsTooltip,
    crosshair: !linkedGrid,
    timeZone,
    tooltipHtml,
    focus,
  });

  return (
    <NumerengGpuChart
      option={option}
      height={height}
      ariaLabel={accessibleLabel}
      className={className}
      onPointerMove={hover.move}
      onPointerLeave={hover.leave}
      onResize={(width, height) =>
        setSize((current) =>
          current[0] === width && current[1] === height ? current : [width, height],
        )
      }
    >
      {layout ? (
        <LineChartOverlay
          plot={plot}
          layout={layout}
          theme={theme}
          hover={hover}
          focus={focus}
          drawsTimeAxis={drawsTimeAxis}
          thresholdX={thresholdX}
        />
      ) : null}
    </NumerengGpuChart>
  );
}
