/**
 * Linked price-over-oscillator stack: a price line in the main pane and one oscillator
 * underneath as an outlined area filled to zero, green above and red below, sharing one
 * time axis, crosshair, tooltip and brush. A header toggle picks which oscillator the pane draws, and the
 * chart's transform windows (EMA, z-score) apply to the oscillator only, never the price.
 *
 * USAGE:
 *   <PriceOscillatorChart price={btc} oscillators={[average, z30, z90]} />
 *   <PriceOscillatorChart
 *     title="Aggregate Market"
 *     price={btc}
 *     oscillators={series}
 *     toggleLabels={{ aggregate_market_30d: '30D' }}
 *     transformControls={{ ema: [30, 90, 180, 365] }}
 *   />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { useMemo, useState } from 'react';
import { BrushBar } from '../components/BrushBar';
import { ChartNote } from '../components/ChartNote';
import { ChartToggleGroup, type ChartToggleOption } from '../components/ChartToggleGroup';
import { useChartTransformGroupMember } from '../components/ChartTransformGroup';
import { ChartTransformToolbar } from '../components/ChartTransformToolbar';
import {
  MultiPaneTimeSeriesChart,
  type MultiPaneTooltipSection,
} from '../components/MultiPaneTimeSeriesChart';
import { useChartBrush } from '../hooks/useChartBrush';
import { chartColor } from '../theme/chartColor';
import { LineChart, type NumerengLinePoint, type NumerengLineSeries } from './LineChart';
import { formatPercentile, latestReadout, READOUT_LOOKBACK_DAYS } from './latestReadout';
import { paddedDomain } from './lineSeries';
import {
  collectDomainPoints,
  dateDomain,
  findNearestPoint,
  formatTooltipValue,
  formatYAxis,
  type MultiSeriesOverlay,
  type MultiSeriesSourceSeries,
  type MultiSeriesValueFormat,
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

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface PriceOscillatorChartProps {
  title?: string;
  /** Heading element for the chart title; forwarded to ChartFrame (default 3). */
  headingLevel?: 2 | 3 | 4;
  /** The price line drawn in the main pane, clipped to the oscillators' time span. */
  price: MultiSeriesOverlay;
  /** Oscillators the header toggle picks between; the first draws until one is picked. */
  oscillators: readonly MultiSeriesSourceSeries[];
  /** Shorter toggle text per oscillator metric; the series label otherwise. */
  toggleLabels?: Readonly<Record<string, string>>;
  /** Oscillator pane label; the selected oscillator's label follows it. */
  oscillatorLabel?: string;
  /** Price axis and tooltip format (default `money`). */
  priceValueFormat?: MultiSeriesValueFormat;
  /** Price axis scale (default `log`). */
  priceScale?: 'linear' | 'log';
  /** Transform windows offered for the oscillator; joins an enclosing transform group. */
  transformControls?: ChartTransformControls;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const PRIMARY_SERIES_COLOR = 'var(--numereng-chart-series-primary)';
const EMPTY_TRANSFORM_CONTROLS: ChartTransformControls = {};
const AREA_OPACITY = 0.85;
const OUTLINE_COLOR = chartColor('foreground', 0.68);
const OUTLINE_OPACITY = 0.65;

// --------------------------------------------------------------------------- #
// Histogram model
// --------------------------------------------------------------------------- #

/** One side of the oscillator: filled to zero with no stroke. */
function areaSeries(
  key: string,
  color: string,
  points: readonly NumerengLinePoint[],
): NumerengLineSeries {
  return {
    key,
    label: key,
    color,
    points,
    area: true,
    areaBaseline: 'zero',
    areaOpacity: AREA_OPACITY,
    showLine: false,
    valueFormat: 'number',
  };
}

/**
 * Splits signed samples into the area above zero and the area below it. Where the line
 * crosses zero between two samples both sides gain a point at the crossing, so the fills
 * meet on the axis instead of slanting across it. A missing sample stays a gap.
 */
function signedAreas(points: readonly NumerengLinePoint[]): {
  up: NumerengLinePoint[];
  down: NumerengLinePoint[];
} {
  const up: NumerengLinePoint[] = [];
  const down: NumerengLinePoint[] = [];
  let previous: NumerengLinePoint | undefined;
  for (const point of points) {
    const value = point.value;
    const before = previous?.value;
    if (previous && value != null && before != null && before * value < 0) {
      const t0 = previous.date.getTime();
      const crossing = new Date(t0 + ((point.date.getTime() - t0) * before) / (before - value));
      up.push({ date: crossing, value: 0 });
      down.push({ date: crossing, value: 0 });
    }
    up.push({ date: point.date, value: value == null ? null : Math.max(value, 0) });
    down.push({ date: point.date, value: value == null ? null : Math.min(value, 0) });
    previous = point;
  }
  return { up, down };
}

/** The lowest and highest finite value, positive only on a log scale; null when none. */
function valueExtent(
  points: readonly NumerengLinePoint[],
  scale: 'linear' | 'log',
): readonly [number, number] | null {
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    const value = point.value;
    if (value == null || !Number.isFinite(value) || (scale === 'log' && value <= 0)) continue;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return min <= max ? [min, max] : null;
}

/** Points inside [start, end], so an older price history never stretches the value axis. */
function clipToSpan<T extends { date: Date }>(points: readonly T[], span: readonly T[]): T[] {
  const start = span[0]?.date.getTime();
  const end = span.at(-1)?.date.getTime();
  if (start === undefined || end === undefined) return [];
  return points.filter((point) => {
    const time = point.date.getTime();
    return time >= start && time <= end;
  });
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function PriceOscillatorChart({
  title,
  headingLevel = 3,
  price,
  oscillators,
  toggleLabels,
  oscillatorLabel = 'Oscillator',
  priceValueFormat = 'money',
  priceScale = 'log',
  transformControls,
}: PriceOscillatorChartProps) {
  const [selectedMetric, setSelectedMetric] = useState<string | null>(null);
  const parsed = useMemo(
    () => parseMultiSeries(oscillators, {}, PRIMARY_SERIES_COLOR),
    [oscillators],
  );
  const active = parsed.find((item) => item.metric === selectedMetric) ?? parsed[0];

  // Explicit controls join an enclosing ChartTransformGroupProvider, else keep local state.
  const controls = transformControls ?? EMPTY_TRANSFORM_CONTROLS;
  const transformGroup = useChartTransformGroupMember(transformControls);
  const [localTransformState, setLocalTransformState] = useState<ChartTransformState>(
    DEFAULT_CHART_TRANSFORM_STATE,
  );
  const transformState = transformGroup?.state ?? localTransformState;
  const changeTransformState = transformGroup?.onChange ?? setLocalTransformState;
  const zScoreWindows = resolveChartTransformWindows(controls.zScore, CHART_Z_SCORE_WINDOWS);
  const emaWindows = resolveChartTransformWindows(controls.ema, CHART_EMA_WINDOWS);
  const zScore =
    transformState.zScore != null && zScoreWindows.includes(transformState.zScore)
      ? transformState.zScore
      : null;
  const ema =
    transformState.ema != null && emaWindows.includes(transformState.ema)
      ? transformState.ema
      : null;
  const oscillatorFormat = transformedValueFormat(active?.valueFormat ?? 'number', {
    zScore,
    ema,
  });

  // Transforms run on the selected oscillator alone, over its full history.
  const transformed = useMemo(
    () => (active ? applyTimeSeriesTransforms([active], { zScore, ema })[0] : undefined),
    [active, ema, zScore],
  );
  const dates = useMemo(() => collectDomainPoints(parsed), [parsed]);
  const brush = useChartBrush(dates);
  const domain = useMemo(() => dateDomain(dates, brush.xDomain), [dates, brush.xDomain]);

  const pricePoints = useMemo(() => clipToSpan(price.points, dates), [price.points, dates]);
  const visiblePrice = useMemo<NumerengLineSeries[]>(
    () => [
      {
        key: price.id,
        label: price.label,
        color: PRIMARY_SERIES_COLOR,
        points: brush.filterToRange(pricePoints),
      },
    ],
    [brush.filterToRange, price.id, price.label, pricePoints],
  );
  // A free log axis rounds out to whole decades, leaving most of the pane empty; pinning
  // it to the visible range with ratio headroom keeps the price filling the pane.
  const priceDomain = useMemo(
    () => paddedDomain(valueExtent(visiblePrice[0]?.points ?? [], priceScale), priceScale),
    [priceScale, visiblePrice],
  );
  const oscillatorSeries = useMemo<NumerengLineSeries[]>(() => {
    if (!transformed) return [];
    const points = brush.filterToRange(transformed.points);
    const { up, down } = signedAreas(points);
    return [
      areaSeries(`${transformed.metric}-up`, chartColor('positive'), up),
      areaSeries(`${transformed.metric}-down`, chartColor('negative'), down),
      {
        key: `${transformed.metric}-outline`,
        label: transformed.label,
        color: OUTLINE_COLOR,
        opacity: OUTLINE_OPACITY,
        points,
        valueFormat: 'number',
      },
    ];
  }, [brush.filterToRange, transformed]);

  const priceTooltip = (date: Date): MultiPaneTooltipSection | null => {
    const point = findNearestPoint(pricePoints, date);
    if (!point) return null;
    return {
      date: point.date,
      items: [
        {
          label: price.label,
          value: formatTooltipValue(point.value, priceValueFormat),
          swatch: PRIMARY_SERIES_COLOR,
        },
      ],
    };
  };
  const oscillatorTooltip = (date: Date): MultiPaneTooltipSection | null => {
    const point = transformed ? findNearestPoint(transformed.points, date) : null;
    if (!active || point?.value == null) return null;
    const value = point.value;
    return {
      date: point.date,
      items: [
        {
          label: active.label,
          value: formatTooltipValue(value, oscillatorFormat),
          ...(value > 0 ? { positive: true } : value < 0 ? { negative: true } : {}),
        },
      ],
    };
  };

  const toggleOptions = useMemo<readonly ChartToggleOption<string>[]>(
    () =>
      parsed.map((item) => ({
        value: item.metric,
        label: toggleLabels?.[item.metric] ?? item.label,
        ariaLabel: item.label,
        title: item.label,
      })),
    [parsed, toggleLabels],
  );
  const hasTransformToolbar = zScoreWindows.length > 0 || emaWindows.length > 0;
  const headerRight =
    toggleOptions.length > 1 || hasTransformToolbar ? (
      <>
        {active && toggleOptions.length > 1 ? (
          <ChartToggleGroup
            ariaLabel={`${oscillatorLabel} series`}
            options={toggleOptions}
            value={active.metric}
            onChange={setSelectedMetric}
            variant={transformGroup?.toolbarVariant ?? 'rail'}
          />
        ) : null}
        {hasTransformToolbar ? (
          <ChartTransformToolbar
            controls={controls}
            value={transformState}
            onChange={changeTransformState}
            variant={transformGroup?.toolbarVariant ?? 'rail'}
          />
        ) : null}
      </>
    ) : undefined;
  // The oscillator's reading now, in the displayed units, whatever window the brush shows.
  const latest = useMemo(
    () => (transformed ? latestReadout(transformed.points) : null),
    [transformed],
  );
  const readoutNote =
    latest && active ? (
      <span
        title={`${active.label} on ${latest.date.toISOString().slice(0, 10)}; percentile within the last ${READOUT_LOOKBACK_DAYS / 365} years`}
      >
        <ChartNote>
          {formatTooltipValue(latest.value, oscillatorFormat)} ·{' '}
          {formatPercentile(latest.percentile)}
        </ChartNote>
      </span>
    ) : undefined;
  const oscillatorPaneLabel = active ? `${oscillatorLabel} · ${active.label}` : oscillatorLabel;

  return (
    <MultiPaneTimeSeriesChart
      {...(title === undefined ? {} : { title })}
      headingLevel={headingLevel}
      {...(readoutNote === undefined ? {} : { titleAccessory: readoutNote })}
      {...(headerRight === undefined ? {} : { headerRight })}
      linked
      xDomain={domain}
      panes={[
        {
          id: 'price',
          label: price.label,
          content: (
            <LineChart
              series={visiblePrice}
              height="100%"
              ariaLabel={price.label}
              yScaleType={priceScale}
              {...(priceDomain === undefined ? {} : { yDomain: priceDomain })}
              yFormat={(value) => formatYAxis(value, priceValueFormat)}
            />
          ),
          tooltip: priceTooltip,
        },
        {
          id: 'oscillator',
          label: oscillatorPaneLabel,
          size: 'study',
          content: (
            <LineChart
              series={oscillatorSeries}
              height="100%"
              ariaLabel={oscillatorPaneLabel}
              yFormat={(value) => formatYAxis(value, oscillatorFormat)}
              thresholdY={0}
            />
          ),
          tooltip: oscillatorTooltip,
        },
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
