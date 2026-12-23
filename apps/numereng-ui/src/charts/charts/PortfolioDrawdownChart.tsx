/**
 * Linked portfolio values and full-history drawdowns with shared visibility and brush.
 * With `returnPeriod`, a third pane draws calendar-bucketed returns (day to year) of one
 * portfolio as green/red bars: the legend-emphasized one, else `returnMetric` while it is
 * visible, else the first visible one. Its
 * tooltip lists every visible portfolio's return for the hovered bucket.
 * USAGE: <PortfolioDrawdownChart series={portfolios} metricColors={colors} />
 *        <PortfolioDrawdownChart series={portfolios} returnPeriod="month" />  // + returns pane
 *        <PortfolioDrawdownChart series={portfolios} returnPeriod={period}
 *          onReturnPeriodChange={setPeriod} />  // + D W M Q Y picker in the chart header
 *        <PortfolioDrawdownChart series={portfolios} cursor={replayDate} />  // vertical rule in both panes
 *        <PortfolioDrawdownChart series={sampled} drawdowns={{ strategy: fullHistoryDrawdown }} />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { useMemo, useState } from 'react';
import { BrushBar } from '../components/BrushBar';
import { ChartLegend } from '../components/ChartLegend';
import { ChartNote } from '../components/ChartNote';
import { ChartToggleGroup, type ChartToggleOption } from '../components/ChartToggleGroup';
import { MultiPaneTimeSeriesChart } from '../components/MultiPaneTimeSeriesChart';
import { useChartBrush } from '../hooks/useChartBrush';
import { useChartTheme } from '../hooks/useChartTheme';
import { chartColor } from '../theme/chartColor';
import type { NumerengPoint } from '../types/contracts';
import { type NumerengInterpolation, resolveInterpolation } from './interpolation';
import { LineChart, type NumerengLineSeries } from './LineChart';
import {
  collectDomainPoints,
  dateDomain,
  findNearestPoint,
  formatTooltipValue,
  formatYAxis,
  type MultiSeriesNullableSourcePoint,
  type MultiSeriesNullableSourceSeries,
  paletteMetricColors,
  parseMultiSeries,
  parseSourcePoints,
} from './multiSeriesModel';
import {
  bucketAt,
  NUMERENG_RETURN_PERIOD_LABELS,
  type NumerengPeriodReturn,
  type NumerengReturnPeriod,
  periodReturnBars,
  periodReturns,
} from './periodReturns';

// --------------------------------------------------------------------------- #
// Drawdown model
// --------------------------------------------------------------------------- #

/** Chronological equity / running positive peak - 1; gaps never reset the peak. */
export function portfolioDrawdown(points: readonly NumerengPoint[]): NumerengPoint[] {
  let peak = 0;
  return points.map((point) => {
    if (point.value === null || !Number.isFinite(point.value)) return { ...point, value: null };
    peak = Math.max(peak, point.value);
    return { ...point, value: peak > 0 ? point.value / peak - 1 : null };
  });
}

const PRIMARY_SERIES_COLOR = 'var(--numereng-chart-series-primary)';
const formatValue = (value: number) => formatYAxis(value, 'number');
const formatDrawdown = (value: number) => formatYAxis(value, 'percent');
const RETURN_BAR_OPACITY = 0.85;
const RETURN_PERIOD_OPTIONS: readonly ChartToggleOption<NumerengReturnPeriod>[] = (
  ['day', 'week', 'month', 'quarter', 'year'] as const
).map((value) => ({
  value,
  label: value.slice(0, 1).toUpperCase(),
  ariaLabel: `${NUMERENG_RETURN_PERIOD_LABELS[value]} returns`,
  title: `${NUMERENG_RETURN_PERIOD_LABELS[value]} returns`,
}));
const BUCKET_DATE = new Intl.DateTimeFormat('en-US', {
  month: 'short',
  day: 'numeric',
  year: 'numeric',
});

function returnBarSeries(
  key: string,
  color: string,
  points: NumerengLineSeries['points'],
): NumerengLineSeries {
  return {
    key,
    label: key,
    color,
    points,
    area: true,
    areaBaseline: 'zero',
    areaOpacity: RETURN_BAR_OPACITY,
    showLine: false,
    interpolation: 'step-end',
    valueFormat: 'percent',
  };
}

export interface PortfolioDrawdownChartProps {
  title?: string;
  series: readonly MultiSeriesNullableSourceSeries[];
  /** Colour per metric; omit it and series take palette slots in order (series 1 gold). */
  metricColors?: Readonly<Record<string, string>>;
  /** How every line joins its points unless a series sets its own; linear by default. */
  interpolation?: NumerengInterpolation;
  /** Dashed vertical rule at this time in both panes (a replay or selection cursor). */
  cursor?: Date | undefined;
  /**
   * Drawdown per metric computed upstream (e.g. on full history before display sampling, which
   * can drop a peak); metrics without one derive it from their plotted values.
   */
  drawdowns?: Readonly<Record<string, readonly MultiSeriesNullableSourcePoint[]>>;
  /** Adds a returns pane bucketed by this calendar period; omit it for two panes. */
  returnPeriod?: NumerengReturnPeriod | undefined;
  /** Metric the returns pane draws while no legend entry is emphasized. */
  returnMetric?: string | undefined;
  /** Shows a D W M Q Y period picker in the chart header; requires `returnPeriod`. */
  onReturnPeriodChange?: ((period: NumerengReturnPeriod) => void) | undefined;
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function PortfolioDrawdownChart({
  title,
  series,
  metricColors,
  interpolation,
  cursor,
  drawdowns: givenDrawdowns,
  returnPeriod,
  returnMetric,
  onReturnPeriodChange,
}: PortfolioDrawdownChartProps) {
  const theme = useChartTheme();
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const [emphasized, setEmphasized] = useState<string | null>(null);
  const parsed = useMemo(
    () =>
      parseMultiSeries(
        series,
        metricColors ?? paletteMetricColors(series, PRIMARY_SERIES_COLOR),
        PRIMARY_SERIES_COLOR,
      ),
    [series, metricColors],
  );
  // All portfolios, including a benchmark, use the same visible value scale.
  const equity = useMemo<NumerengLineSeries[]>(
    () =>
      parsed.map((item) => ({
        key: item.metric,
        label: item.label,
        color: item.isBenchmark ? theme.benchmark : item.color,
        ...(item.isBenchmark === undefined ? {} : { isBenchmark: item.isBenchmark }),
        points: item.points,
        valueFormat: 'number',
        ...(item.interpolation === undefined ? {} : { interpolation: item.interpolation }),
      })),
    [parsed, theme.benchmark],
  );
  const drawdowns = useMemo<NumerengLineSeries[]>(
    () =>
      equity.map((item) => {
        const given = givenDrawdowns?.[item.key];
        return {
          ...item,
          points: given ? parseSourcePoints(given) : portfolioDrawdown(item.points),
          valueFormat: 'percent',
        };
      }),
    [equity, givenDrawdowns],
  );
  const dates = useMemo(() => collectDomainPoints(parsed), [parsed]);
  const brush = useChartBrush(dates);
  // Hover only changes `emphasized`; every input a LineChart receives stays referentially
  // stable across it, so a hover never re-decimates or re-sends the series data.
  const domain = useMemo(() => dateDomain(dates, brush.xDomain), [dates, brush.xDomain]);
  // Compute drawdowns before slicing so a zoom never creates a new high-water mark.
  // biome-ignore lint/correctness/useExhaustiveDependencies: brush.filterToRange is recreated per render but reads only brush.xDomain.
  const visibleEquity = useMemo(
    () => equity.map((item) => ({ ...item, points: brush.filterToRange(item.points) })),
    [equity, brush.xDomain],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: brush.filterToRange is recreated per render but reads only brush.xDomain.
  const visibleDrawdowns = useMemo(
    () => drawdowns.map((item) => ({ ...item, points: brush.filterToRange(item.points) })),
    [drawdowns, brush.xDomain],
  );
  const drawdownDomain = useMemo(() => {
    let minimum = 0;
    for (const item of visibleDrawdowns) {
      if (hidden.has(item.key)) continue;
      for (const point of item.points) {
        const value = point.value;
        if (value != null && value < minimum) minimum = value;
      }
    }
    return [minimum < 0 ? minimum * 1.05 : -0.01, 0] as const;
  }, [visibleDrawdowns, hidden]);
  // Returns compound from full history, like drawdowns, so a zoom never moves a bucket.
  // Buckets are built per portfolio on first use: a period switch draws only the focused
  // one, and the rest wait for a tooltip to list them.
  const returns = useMemo(() => {
    if (!returnPeriod) return null;
    const byKey = new Map(equity.map((item) => [item.key, item]));
    const cache = new Map<string, NumerengPeriodReturn[]>();
    return {
      get(key: string): NumerengPeriodReturn[] | undefined {
        const cached = cache.get(key);
        if (cached) return cached;
        const item = byKey.get(key);
        if (!item) return undefined;
        const buckets = periodReturns(item.points, returnPeriod);
        cache.set(key, buckets);
        return buckets;
      },
    };
  }, [equity, returnPeriod]);
  const shownPortfolios = equity.filter((item) => !item.isBenchmark && !hidden.has(item.key));
  const focus =
    shownPortfolios.find((item) => item.key === emphasized) ??
    shownPortfolios.find((item) => item.key === returnMetric) ??
    shownPortfolios[0];
  const focusBuckets = focus ? returns?.get(focus.key) : undefined;
  const returnBars = useMemo<NumerengLineSeries[]>(() => {
    if (!focusBuckets) return [];
    const { up, down } = periodReturnBars(focusBuckets);
    return [
      returnBarSeries('returns-up', chartColor('positive'), up),
      returnBarSeries('returns-down', chartColor('negative'), down),
    ];
  }, [focusBuckets]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: brush.filterToRange is recreated per render but reads only brush.xDomain.
  const visibleReturnBars = useMemo(
    () => returnBars.map((item) => ({ ...item, points: brush.filterToRange(item.points) })),
    [returnBars, brush.xDomain],
  );
  const returnsLabel = returnPeriod ? `${NUMERENG_RETURN_PERIOD_LABELS[returnPeriod]} returns` : '';
  const returnsTooltip = (date: Date) => {
    const bucket = focusBuckets ? bucketAt(focusBuckets, date) : undefined;
    if (!bucket || !returns) return null;
    return {
      date: bucket.start,
      detail: `${returnsLabel} · ${BUCKET_DATE.format(bucket.start)}`,
      items: equity.flatMap((item) => {
        if (hidden.has(item.key)) return [];
        const value = bucketAt(
          returns.get(item.key) ?? ([] as NumerengPeriodReturn[]),
          date,
        )?.value;
        return value === undefined
          ? []
          : [
              {
                label: item.label,
                value: formatTooltipValue(value, 'percent'),
                ...(value > 0 ? { positive: true } : value < 0 ? { negative: true } : {}),
                ...(item.color === undefined ? {} : { swatch: item.color }),
              },
            ];
      }),
    };
  };
  const panes = [
    {
      id: 'equity',
      label: 'Portfolio value',
      size: 'main' as const,
      series: equity,
      visible: visibleEquity,
      format: 'number' as const,
    },
    {
      id: 'drawdown',
      label: 'Drawdown from peak',
      size: 'study' as const,
      series: drawdowns,
      visible: visibleDrawdowns,
      format: 'percent' as const,
    },
  ];
  // Smoothing invents values between observations, so a smoothed line is always labelled.
  const isSmoothed = parsed.some(
    (item) =>
      !hidden.has(item.metric) &&
      resolveInterpolation(item.interpolation, interpolation) === 'smooth',
  );
  return (
    <MultiPaneTimeSeriesChart
      {...(title === undefined ? {} : { title })}
      {...(isSmoothed || (returnPeriod && onReturnPeriodChange)
        ? {
            headerRight: (
              <>
                {isSmoothed ? <ChartNote>Smoothed</ChartNote> : null}
                {returnPeriod && onReturnPeriodChange ? (
                  <ChartToggleGroup
                    ariaLabel="Return bucket period"
                    options={RETURN_PERIOD_OPTIONS}
                    value={returnPeriod}
                    onChange={onReturnPeriodChange}
                  />
                ) : null}
              </>
            ),
          }
        : {})}
      linked
      tooltipScope="pane"
      xDomain={domain}
      legend={
        <ChartLegend
          series={equity}
          hiddenSeries={hidden}
          onHiddenSeriesChange={setHidden}
          emphasizedSeries={emphasized}
          onEmphasizedSeriesChange={setEmphasized}
        />
      }
      panes={[
        ...panes.map((pane) => ({
          id: pane.id,
          label: pane.label,
          size: pane.size,
          content: (
            <LineChart
              series={pane.visible}
              benchmarkScale="shared"
              height="100%"
              hiddenSeries={hidden}
              emphasizedSeries={emphasized}
              ariaLabel={pane.label}
              {...(interpolation === undefined ? {} : { interpolation })}
              {...(cursor === undefined ? {} : { thresholdX: cursor })}
              yFormat={pane.id === 'drawdown' ? formatDrawdown : formatValue}
              {...(pane.id === 'drawdown' ? { yDomain: drawdownDomain, thresholdY: 0 } : {})}
            />
          ),
          tooltip: (date: Date) => {
            const sample = findNearestPoint(dates, date);
            if (!sample) return null;
            return {
              date: sample.date,
              detail: pane.label,
              items: pane.series.flatMap((item) => {
                if (hidden.has(item.key)) return [];
                const point = findNearestPoint(item.points, sample.date, 0);
                return point?.value == null
                  ? []
                  : [
                      {
                        label: item.label,
                        value: formatTooltipValue(point.value, pane.format),
                        ...(item.color === undefined ? {} : { swatch: item.color }),
                      },
                    ];
              }),
            };
          },
        })),
        ...(returnPeriod
          ? [
              {
                id: 'returns',
                label: focus ? `${returnsLabel} · ${focus.label}` : returnsLabel,
                size: 'study' as const,
                content: (
                  <LineChart
                    series={visibleReturnBars}
                    height="100%"
                    ariaLabel={returnsLabel}
                    {...(cursor === undefined ? {} : { thresholdX: cursor })}
                    yFormat={formatDrawdown}
                    thresholdY={0}
                  />
                ),
                tooltip: returnsTooltip,
              },
            ]
          : []),
      ]}
      controls={
        <BrushBar
          data={dates}
          {...(brush.xDomain ? { domain: brush.xDomain } : {})}
          onDomainChange={brush.setDomain}
        />
      }
    />
  );
}
