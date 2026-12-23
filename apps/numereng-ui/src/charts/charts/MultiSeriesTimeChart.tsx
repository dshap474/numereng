/**
 * Complete multi-series time-chart experience with up to three axes, brush, legend,
 * benchmark overlay, downsampling, and responsive geometry.
 *
 * USAGE:
 *   <MultiSeriesTimeChart series={series} metricColors={colors} />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { type ReactNode, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { flushSync } from 'react-dom';

import { BrushBar } from '../components/BrushBar';
import { ChartLegend } from '../components/ChartLegend';
import { ChartNote } from '../components/ChartNote';
import type { ChartToolbarVariant } from '../components/ChartToggleGroup';
import { useChartTransformGroupMember } from '../components/ChartTransformGroup';
import { ChartTransformToolbar } from '../components/ChartTransformToolbar';
import { type MultiSeriesHoverAxes, MultiSeriesPlotHost } from '../components/MultiSeriesPlotHost';
import { TimeSeriesChart } from '../components/TimeSeriesChart';
import {
  NUMERENG_CHART_INSET,
  NUMERENG_CHART_TIME_AXIS_HEIGHT,
  valueGutterWidth,
} from '../core/geometry';
import { useChartBrush } from '../hooks/useChartBrush';
import { useChartTheme } from '../hooks/useChartTheme';
import { chartColor } from '../theme/chartColor';
import { visibleAxisLabelWidth } from './axisLabelWidth';
import { barDomain, buildBarSeries, type MultiSeriesMark } from './barSeries';
import { type NumerengInterpolation, resolveInterpolation } from './interpolation';
import { formatPercentile, latestReadout, READOUT_LOOKBACK_DAYS } from './latestReadout';
import type { NumerengYBand } from './lineSeries';
import { MultiSeriesLinePlot } from './MultiSeriesLinePlot';
import {
  axisDomain,
  collectDomainPoints,
  dateDomain,
  formatTooltipValue,
  formatYAxis,
  logAxisDomain,
  lttb,
  type MultiSeriesNullableSourceSeries,
  type MultiSeriesOverlay,
  type MultiSeriesPlotSeries,
  type MultiSeriesSourceSeries,
  type MultiSeriesValueFormat,
  paddedDomain,
  paletteMetricColors,
  parseMultiSeries,
} from './multiSeriesModel';
import {
  applyTimeSeriesTransforms,
  CHART_EMA_WINDOWS,
  CHART_Z_SCORE_WINDOWS,
  type ChartTransformControls,
  type ChartTransformState,
  DEFAULT_CHART_TRANSFORM_STATE,
  resolveChartTransformWindows,
  transformedValueFormat,
} from './timeSeriesTransforms';

import './MultiSeriesTimeChart.css';

// --------------------------------------------------------------------------- #
// Public contract
// --------------------------------------------------------------------------- #

export interface MultiSeriesTimeChartProps {
  title?: string;
  /** Heading element for the chart title; forwarded to ChartFrame (default 3). */
  headingLevel?: 2 | 3 | 4;
  /** Omit redundant legend chrome when controls already identify a single series. */
  showLegend?: boolean;
  titleAccessory?: ReactNode;
  series: readonly (MultiSeriesSourceSeries | MultiSeriesNullableSourceSeries)[];
  /** Colour per metric; omit it and series take palette slots in order (series 1 gold). */
  metricColors?: Readonly<Record<string, string>>;
  /** Disable width-dependent sampling for bounded series whose every extreme must remain visible. */
  downsample?: boolean;
  headerRight?: ReactNode;
  benchmark?: MultiSeriesOverlay | null;
  valueFormat?: MultiSeriesValueFormat;
  transformControls?: ChartTransformControls;
  transformState?: ChartTransformState;
  onTransformStateChange?: (value: ChartTransformState) => void;
  /** Transform toolbar style; defaults to the enclosing group's, else 'rail'. */
  transformToolbarVariant?: ChartToolbarVariant;
  tooltipMaxDistanceMs?: number;
  axisLabels?: { left?: string; right?: string; tertiary?: string };
  benchmarkValueFormat?: MultiSeriesValueFormat;
  /** Scale of the left (primary) value axis. Default 'linear'. */
  yScaleType?: 'linear' | 'log';
  /** How every line joins its points unless a series sets its own; linear by default. */
  interpolation?: NumerengInterpolation;
  /**
   * Lines (default), or bars for per-period quantities such as flows and volumes: 'bars'
   * stacks the series in their colours, 'signed-bars' colours one series by sign. Under an
   * EMA or z-score the bars stay, each one the transformed value on its day.
   */
  mark?: MultiSeriesMark;
  /**
   * Fixed left-axis range for a bounded series, such as a 0–1 share; the axis otherwise fits
   * the data. Ignored under a z-score, which changes the units.
   */
  yDomain?: readonly [number, number];
  /**
   * Header readout of a series' latest value and its percentile over the last 3 years, in the
   * displayed (transformed) units: `true` reads out every series when there are at most two,
   * or name the metrics to read out.
   */
  readout?: boolean | readonly string[];
  /**
   * Shaded reference zones on the left axis, in the series' own units (extreme fear below
   * 25). Hidden under a z-score, which changes the units; memoize the array.
   */
  yBands?: readonly NumerengYBand[];
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

const PRIMARY_COLOR = 'var(--numereng-chart-series-primary)';
/** Legend and tooltip swatch for a series drawn green above zero and red below. */
const SIGNED_SWATCH = `linear-gradient(90deg, ${chartColor('positive')} 50%, ${chartColor('negative')} 50%)`;
const EMPTY_TRANSFORM_CONTROLS: ChartTransformControls = {};
// Resize ticks land per pixel; quantizing the downsample width up to the next step
// keeps the memoized LTTB pass warm while never yielding fewer points than the
// unbucketed target for the same width.
const DOWNSAMPLE_WIDTH_STEP = 50;
/** ECharts' default value-axis interval count, which the plot leaves unset. */
const VALUE_AXIS_SPLIT_NUMBER = 5;
/** Gutter a named value axis keeps: the rotated name sits 50px off the plot edge. */
const NAMED_AXIS_GUTTER = 72;
/** Offset the tertiary axis keeps past the secondary one. */
const TERTIARY_AXIS_GUTTER = 72;

export function MultiSeriesTimeChart({
  title,
  headingLevel = 3,
  showLegend = true,
  titleAccessory,
  series,
  metricColors,
  downsample = true,
  headerRight,
  benchmark = null,
  valueFormat = 'number',
  transformControls,
  transformState,
  onTransformStateChange,
  transformToolbarVariant,
  tooltipMaxDistanceMs,
  axisLabels,
  benchmarkValueFormat = 'number',
  yScaleType = 'linear',
  interpolation,
  mark = 'line',
  yDomain,
  readout = false,
  yBands,
}: MultiSeriesTimeChartProps) {
  // Benchmark appearance has one source: the semantic theme. The swatch in the
  // tooltip and the line in the plot read the same value.
  const theme = useChartTheme();
  const plotHostRef = useRef<HTMLDivElement | null>(null);
  const [plotWidth, setPlotWidth] = useState(0);
  const [plotHeight, setPlotHeight] = useState(0);
  const [hiddenMetrics, setHiddenMetrics] = useState<Set<string>>(() => new Set());
  const [emphasizedMetric, setEmphasizedMetric] = useState<string | null>(null);
  const [internalTransformState, setInternalTransformState] = useState<ChartTransformState>(
    DEFAULT_CHART_TRANSFORM_STATE,
  );
  const enabledTransformControls = transformControls ?? EMPTY_TRANSFORM_CONTROLS;
  // Explicit props win, then an enclosing ChartTransformGroupProvider, then local state.
  const transformGroup = useChartTransformGroupMember(
    transformState === undefined ? transformControls : undefined,
  );
  const currentTransformState = transformState ?? transformGroup?.state ?? internalTransformState;
  const zScoreWindows = resolveChartTransformWindows(
    enabledTransformControls.zScore,
    CHART_Z_SCORE_WINDOWS,
  );
  const emaWindows = resolveChartTransformWindows(enabledTransformControls.ema, CHART_EMA_WINDOWS);
  const activeZScore =
    currentTransformState.zScore != null && zScoreWindows.includes(currentTransformState.zScore)
      ? currentTransformState.zScore
      : null;
  const activeEma =
    currentTransformState.ema != null && emaWindows.includes(currentTransformState.ema)
      ? currentTransformState.ema
      : null;
  const changeTransformState = (next: ChartTransformState) => {
    if (transformState === undefined) {
      if (transformGroup) transformGroup.onChange(next);
      else setInternalTransformState(next);
    }
    onTransformStateChange?.(next);
  };

  const parsedSeries = useMemo(() => {
    const parsed = parseMultiSeries(
      series,
      metricColors ?? paletteMetricColors(series, PRIMARY_COLOR),
      PRIMARY_COLOR,
    );
    // Signed bars take their colour from the sign, so the swatch shows both.
    return mark === 'signed-bars'
      ? parsed.map((item) => (item.isBenchmark ? item : { ...item, color: SIGNED_SWATCH }))
      : parsed;
  }, [mark, metricColors, series]);
  const transformedSeries = useMemo(
    () => applyTimeSeriesTransforms(parsedSeries, { zScore: activeZScore, ema: activeEma }),
    [activeEma, activeZScore, parsedSeries],
  );
  const displayValueFormat = transformedValueFormat(valueFormat, {
    zScore: activeZScore,
    ema: activeEma,
  });
  // The reading now, whatever window the brush shows.
  const readouts = useMemo(() => {
    if (readout === false) return [];
    const shown = transformedSeries.filter(
      (item) => !item.isBenchmark && !hiddenMetrics.has(item.metric),
    );
    const chosen =
      readout === true
        ? shown.length <= 2
          ? shown
          : []
        : shown.filter((item) => readout.includes(item.metric));
    return chosen.flatMap((item) => {
      const latest = latestReadout(item.points);
      return latest ? [{ item, latest }] : [];
    });
  }, [hiddenMetrics, readout, transformedSeries]);
  const brushSource = useMemo(() => collectDomainPoints(parsedSeries), [parsedSeries]);
  const brush = useChartBrush(brushSource);
  const bucketedPlotWidth = Math.ceil(plotWidth / DOWNSAMPLE_WIDTH_STEP) * DOWNSAMPLE_WIDTH_STEP;
  const downsampleTarget = Math.max(Math.round(bucketedPlotWidth / 2), 400);
  // Hover values stay full resolution and aligned even when geometry is reduced with LTTB.
  const rangedHoverSeries = useMemo<MultiSeriesPlotSeries[]>(
    () =>
      transformedSeries.map((item) => ({
        ...item,
        points: brush.filterToRange(item.points),
      })),
    [brush.filterToRange, transformedSeries],
  );
  const rangedSeries = useMemo<MultiSeriesPlotSeries[]>(
    () =>
      downsample
        ? rangedHoverSeries.map((item) => ({
            ...item,
            points: lttb(item.points, downsampleTarget),
          }))
        : rangedHoverSeries,
    [downsample, downsampleTarget, rangedHoverSeries],
  );
  const hoverPoints = useMemo(
    () => brush.filterToRange(brushSource),
    [brush.filterToRange, brushSource],
  );
  const visibleSeries = useMemo(
    () => rangedSeries.filter((item) => !hiddenMetrics.has(item.metric)),
    [hiddenMetrics, rangedSeries],
  );
  const visibleHoverSeries = useMemo(
    () => rangedHoverSeries.filter((item) => !hiddenMetrics.has(item.metric)),
    [hiddenMetrics, rangedHoverSeries],
  );
  const barMark = mark === 'line' ? null : mark;
  // Bars draw every sample at full resolution: LTTB would drop bars, not smooth a line.
  const barSeries = useMemo(
    () =>
      barMark
        ? [
            ...buildBarSeries(visibleHoverSeries, barMark),
            ...visibleHoverSeries.filter((item) => item.isBenchmark),
          ]
        : null,
    [barMark, visibleHoverSeries],
  );
  const activeEmphasizedMetric = visibleSeries.some((item) => item.metric === emphasizedMetric)
    ? emphasizedMetric
    : null;

  const hasRightAxis = visibleSeries.some((item) => item.axis === 'right' && !item.isBenchmark);
  const hasTertiaryAxis = visibleSeries.some(
    (item) => item.axis === 'tertiary' && !item.isBenchmark,
  );
  const visibleDomain = useMemo(
    () => dateDomain(brushSource, brush.xDomain ?? undefined),
    [brush.xDomain, brushSource],
  );
  const visibleBenchmark = useMemo(
    () =>
      benchmark && hiddenMetrics.has(benchmark.id)
        ? null
        : filterBenchmark(benchmark, visibleDomain),
    [benchmark, hiddenMetrics, visibleDomain],
  );
  const benchmarkDomain = useMemo(() => {
    const values: number[] = [];
    for (let s = 0; s < visibleHoverSeries.length; s += 1) {
      const item = visibleHoverSeries[s] as MultiSeriesPlotSeries;
      if (!item.isBenchmark) continue;
      for (let i = 0; i < item.points.length; i += 1) {
        const v = item.points[i]?.value;
        if (v !== null && v !== undefined) values.push(v);
      }
    }
    if (visibleBenchmark) {
      for (let i = 0; i < visibleBenchmark.points.length; i += 1) {
        const v = visibleBenchmark.points[i]?.value;
        if (v !== null && v !== undefined) values.push(v);
      }
    }
    return paddedDomain(values);
  }, [visibleBenchmark, visibleHoverSeries]);
  // Axis domains read the full-resolution points: LTTB keeps a width-dependent subset, so
  // domains from the reduced geometry would move every y label when the plot resizes.
  const leftDomain = useMemo(
    () =>
      barSeries
        ? barDomain(barSeries)
        : yDomain && activeZScore === null
          ? ([yDomain[0], yDomain[1]] as [number, number])
          : yScaleType === 'log'
            ? logAxisDomain(visibleHoverSeries, 'left')
            : axisDomain(visibleHoverSeries, 'left', displayValueFormat),
    [activeZScore, barSeries, displayValueFormat, visibleHoverSeries, yDomain, yScaleType],
  );
  const rightDomain = useMemo(
    () => axisDomain(visibleHoverSeries, 'right', displayValueFormat),
    [displayValueFormat, visibleHoverSeries],
  );
  const tertiaryDomain = useMemo(
    () => axisDomain(visibleHoverSeries, 'tertiary', displayValueFormat),
    [displayValueFormat, visibleHoverSeries],
  );
  // Mirrors the axes MultiSeriesLinePlot hands the renderer, so hover dots sit on the lines.
  const hoverAxes = useMemo<MultiSeriesHoverAxes>(() => {
    const inverse = displayValueFormat === 'rank';
    return {
      left: { domain: leftDomain, scale: yScaleType, inverse },
      right: { domain: rightDomain, scale: 'linear', inverse },
      tertiary: { domain: tertiaryDomain, scale: 'linear', inverse: false },
      overlay: {
        domain: benchmarkDomain,
        scale: visibleBenchmark ? 'log' : 'linear',
        inverse: false,
      },
    };
  }, [
    benchmarkDomain,
    displayValueFormat,
    leftDomain,
    rightDomain,
    tertiaryDomain,
    visibleBenchmark,
    yScaleType,
  ]);
  const leftValueFormat =
    visibleSeries.find((item) => item.axis === 'left' && !item.isBenchmark)?.valueFormat ??
    displayValueFormat;
  const rightValueFormat =
    visibleSeries.find((item) => item.axis === 'right' && !item.isBenchmark)?.valueFormat ??
    displayValueFormat;
  const tertiaryValueFormat =
    visibleSeries.find((item) => item.axis === 'tertiary' && !item.isBenchmark)?.valueFormat ??
    displayValueFormat;
  // Gutters fit the labels the axes draw, so the widest label starts on the card inset.
  const leftLabelWidth = useMemo(
    () =>
      visibleAxisLabelWidth({
        domain: leftDomain,
        scale: yScaleType,
        splitNumber: VALUE_AXIS_SPLIT_NUMBER,
        format: (value) => formatYAxis(value, leftValueFormat),
        fontSize: theme.axisFontSize,
      }),
    [leftDomain, leftValueFormat, theme.axisFontSize, yScaleType],
  );
  const rightLabelWidth = useMemo(
    () =>
      hasRightAxis
        ? visibleAxisLabelWidth({
            domain: rightDomain,
            scale: 'linear',
            splitNumber: VALUE_AXIS_SPLIT_NUMBER,
            format: (value) => formatYAxis(value, rightValueFormat),
            fontSize: theme.axisFontSize,
          })
        : 0,
    [hasRightAxis, rightDomain, rightValueFormat, theme.axisFontSize],
  );
  const leftGutter = valueGutterWidth(leftLabelWidth);
  const marginLeft =
    axisLabels?.left === undefined ? leftGutter : Math.max(leftGutter, NAMED_AXIS_GUTTER);
  const rightGutter = hasRightAxis
    ? axisLabels?.right === undefined
      ? valueGutterWidth(rightLabelWidth)
      : Math.max(valueGutterWidth(rightLabelWidth), NAMED_AXIS_GUTTER)
    : NUMERENG_CHART_INSET;
  const marginRight = hasTertiaryAxis
    ? (hasRightAxis ? NAMED_AXIS_GUTTER : 0) + TERTIARY_AXIS_GUTTER
    : rightGutter;
  const marginTop = NUMERENG_CHART_INSET;
  const marginBottom = NUMERENG_CHART_TIME_AXIS_HEIGHT;
  const innerWidth = Math.max(plotWidth - marginLeft - marginRight, 1);
  const innerHeight = Math.max(plotHeight - marginTop - marginBottom, 1);
  const hasData = parsedSeries.length > 0;
  const hasTransformToolbar = zScoreWindows.length > 0 || emaWindows.length > 0;
  // Smoothing invents values between observations, so a smoothed line is always labelled.
  const isSmoothed = visibleSeries.some(
    (item) => resolveInterpolation(item.interpolation, interpolation) === 'smooth',
  );
  const chartHeaderRight =
    headerRight || hasTransformToolbar || isSmoothed ? (
      <>
        {isSmoothed ? <ChartNote>Smoothed</ChartNote> : null}
        {headerRight}
        {hasTransformToolbar ? (
          <ChartTransformToolbar
            controls={enabledTransformControls}
            value={currentTransformState}
            onChange={changeTransformState}
            variant={transformToolbarVariant ?? transformGroup?.toolbarVariant ?? 'rail'}
          />
        ) : null}
      </>
    ) : undefined;

  // biome-ignore lint/correctness/useExhaustiveDependencies: hasData re-attaches when the conditional plot host mounts.
  useLayoutEffect(() => {
    const host = plotHostRef.current;
    if (!host) return;
    // Measured before the first paint, so axes and overlays never show a zero-size frame.
    const style = getComputedStyle(host);
    const pad = (a: string, b: string) => Number.parseFloat(a) + Number.parseFloat(b) || 0;
    setPlotWidth(host.clientWidth - pad(style.paddingLeft, style.paddingRight));
    setPlotHeight(host.clientHeight - pad(style.paddingTop, style.paddingBottom));
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      // Same frame as the resize, so axes and overlays never trail the canvas by a frame.
      flushSync(() => {
        setPlotWidth(entry.contentRect.width);
        setPlotHeight(entry.contentRect.height);
      });
    });
    observer.observe(host);
    return () => observer.disconnect();
  }, [hasData]);

  const plotStack = (
    <div className="chart-stack">
      <MultiSeriesPlotHost
        plotHostRef={plotHostRef}
        plotWidth={plotWidth}
        plotHeight={plotHeight}
        marginLeft={marginLeft}
        marginTop={marginTop}
        innerWidth={innerWidth}
        innerHeight={innerHeight}
        xDomain={visibleDomain}
        hoverPoints={hoverPoints}
        series={visibleHoverSeries}
        {...(tooltipMaxDistanceMs === undefined ? {} : { tooltipMaxDistanceMs })}
        valueFormat={displayValueFormat}
        overlayValueFormat={benchmarkValueFormat}
        priceOverlay={visibleBenchmark}
        overlayColor={theme.benchmark}
        // Stacked bars sit at running totals, not at the values the tooltip lists.
        {...(barSeries ? {} : { valueAxes: hoverAxes })}
        geometry={
          plotWidth > 0 && plotHeight > 0 ? (
            <MultiSeriesLinePlot
              plotWidth={plotWidth}
              plotHeight={plotHeight}
              marginLeft={marginLeft}
              marginTop={marginTop}
              innerWidth={innerWidth}
              innerHeight={innerHeight}
              xDomain={visibleDomain}
              leftDomain={leftDomain}
              rightDomain={rightDomain}
              tertiaryDomain={tertiaryDomain}
              overlayDomain={benchmarkDomain}
              series={barSeries ?? rangedSeries}
              hiddenSeries={hiddenMetrics}
              emphasizedSeries={activeEmphasizedMetric}
              visibleSeries={visibleSeries}
              visiblePriceOverlay={visibleBenchmark}
              valueFormat={displayValueFormat}
              leftValueFormat={leftValueFormat}
              rightValueFormat={rightValueFormat}
              tertiaryValueFormat={tertiaryValueFormat}
              yScaleType={yScaleType}
              {...(axisLabels === undefined ? {} : { axisLabels })}
              {...(interpolation === undefined ? {} : { interpolation })}
              {...(yBands === undefined || activeZScore !== null ? {} : { yBands })}
            />
          ) : null
        }
      />
      <BrushBar
        data={brushSource}
        insetLeft={marginLeft}
        insetRight={marginRight}
        {...(brush.xDomain === undefined ? {} : { domain: brush.xDomain })}
        onDomainChange={brush.setDomain}
      />
    </div>
  );

  const readoutNote =
    readouts.length > 0 ? (
      <span className="numereng-chart-readouts">
        {readouts.map(({ item, latest }) => (
          <span
            key={item.metric}
            title={`${item.label} on ${latest.date.toISOString().slice(0, 10)}; percentile within the last ${READOUT_LOOKBACK_DAYS / 365} years`}
          >
            <ChartNote>
              {readouts.length > 1 ? `${item.label} ` : ''}
              {formatTooltipValue(latest.value, item.valueFormat ?? displayValueFormat)} ·{' '}
              {formatPercentile(latest.percentile)}
            </ChartNote>
          </span>
        ))}
      </span>
    ) : null;
  const headingAccessory =
    readoutNote && titleAccessory !== undefined ? (
      <>
        {titleAccessory}
        {readoutNote}
      </>
    ) : (
      (readoutNote ?? titleAccessory)
    );

  const chart = (
    <TimeSeriesChart
      headingLevel={headingLevel}
      {...(title === undefined ? {} : { title })}
      {...(headingAccessory === undefined ? {} : { titleAccessory: headingAccessory })}
      {...(chartHeaderRight === undefined ? {} : { headerRight: chartHeaderRight })}
      {...(hasData && showLegend
        ? {
            legend: (
              <ChartLegend
                series={[
                  ...parsedSeries
                    .filter((item) => !item.hideFromLegend)
                    .map((item) => ({
                      key: item.metric,
                      label: item.label,
                      color: item.color,
                      axis: item.axis === 'left' ? ('primary' as const) : ('secondary' as const),
                      ...(item.isBenchmark === undefined ? {} : { isBenchmark: item.isBenchmark }),
                      points: [],
                    })),
                  // The price overlay draws on its own log axis; list it so it can be named and hidden.
                  ...(benchmark
                    ? [
                        {
                          key: benchmark.id,
                          label: benchmark.label,
                          color: theme.benchmark,
                          axis: 'secondary' as const,
                          points: [],
                        },
                      ]
                    : []),
                ]}
                hiddenSeries={hiddenMetrics}
                onHiddenSeriesChange={(next) => setHiddenMetrics(new Set(next))}
                emphasizedSeries={activeEmphasizedMetric}
                onEmphasizedSeriesChange={setEmphasizedMetric}
              />
            ),
          }
        : {})}
    >
      {!hasData ? <div className="chart-no-data">No data</div> : plotStack}
    </TimeSeriesChart>
  );
  return !parsedSeries.some((item) => item.axis === 'tertiary') ? (
    chart
  ) : (
    <div className="multi-series-frame-scroll">
      <div style={{ minWidth: 720 }}>{chart}</div>
    </div>
  );
}

function filterBenchmark(
  benchmark: MultiSeriesOverlay | null,
  domain: readonly [Date, Date],
): MultiSeriesOverlay | null {
  if (!benchmark) return null;
  const startMs = domain[0].getTime();
  const endMs = domain[1].getTime();
  const points: MultiSeriesOverlay['points'] = [];
  let prev = Number.NEGATIVE_INFINITY;
  let sorted = true;
  for (let i = 0; i < benchmark.points.length; i += 1) {
    const pt = benchmark.points[i] as MultiSeriesOverlay['points'][number];
    const t = pt.date.getTime();
    if (t < startMs || t > endMs) continue;
    if (t < prev) sorted = false;
    prev = t;
    points.push(pt);
  }
  if (points.length < 2) return null;
  if (!sorted) points.sort((left, right) => left.date.getTime() - right.date.getTime());
  return { ...benchmark, points };
}
