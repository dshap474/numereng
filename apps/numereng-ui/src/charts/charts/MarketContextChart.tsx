/** Coordinated market price, profiles, flow studies and resting liquidity on one clock.
 * USAGE: <MarketContextChart price={priceModel} delta={venues} cumulative={venues} interest={oi} />
 */
// --------------------------------------------------------------------------- #
// Imports and public contracts
// --------------------------------------------------------------------------- #
import { useMemo, useState } from 'react';
import { BrushBar } from '../components/BrushBar';
import { chartTooltipHtml } from '../components/ChartTooltip';
import { TimeSeriesChart } from '../components/TimeSeriesChart';
import { multiPaneAspectRatio } from '../core/geometry';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { chartColor, chartPaletteColor } from '../theme/chartColor';
import { resolveCssColor } from '../theme/tokens';
import { MarketSceneChart } from './MarketSceneChart';
import { marketLiquidityLayer } from './marketLiquidityLayer';
import type { MarketScene, SceneLayer, ScenePane, SceneTitle } from './marketScene';
import type { SceneTooltipParam } from './marketSceneHover';
import { buildPriceProfileScene, priceProfileTooltipItems } from './PriceProfileChart';
import { formatPriceProfileTime } from './priceProfileModel';
import type { PriceProfileChartProps, PriceProfilePoint } from './priceProfileTypes';
import { formatNumerengValue } from './qfValueFormat';
import './MarketContextChart.css';

export interface MarketContextStudy {
  key: string;
  label: string;
  points: readonly PriceProfilePoint[];
  color?: string;
}
export interface MarketContextHeatmap {
  label: string;
  cells: readonly (readonly [number, number, number])[];
  price_step: number;
  duration: number;
  status: string;
  sources: readonly string[];
}
export interface MarketContextChartProps {
  price: PriceProfileChartProps;
  delta: readonly MarketContextStudy[];
  cumulative: readonly MarketContextStudy[];
  interest: readonly MarketContextStudy[];
  heatmap: MarketContextHeatmap;
  cumulativeLabel: string;
  deltaUnit: string;
  interestUnit: string;
}

// --------------------------------------------------------------------------- #
// One scene, one domain, one linked crosshair
// --------------------------------------------------------------------------- #
const compactStudyValue = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1,
});
/** The study panes' right edge, and the narrower CVD pane's. */
const STUDY_RIGHT = 18;
const CVD_RIGHT = 170;

/**
 * The price chart's panes moved into the coordinated stack, with the delta, CVD and open
 * interest studies and the resting-book layer added on the same clock.
 */
export function buildMarketContextScene(
  props: MarketContextChartProps,
  window: readonly [number, number] | undefined,
  theme: NumerengChartTheme,
): MarketScene {
  const { price, delta, cumulative, interest, heatmap, cumulativeLabel, deltaUnit, interestUnit } =
    props;
  const base = buildPriceProfileScene(
    { ...price, hiddenSeries: new Set(), ...(window ? { window } : {}) },
    theme,
  );
  const volumeAxis = base.panes.length - 1;
  const pricePane = base.panes[0] as ScenePane;
  const leftGutter = Number(pricePane.grid.left ?? 68);
  const panes: ScenePane[] = base.panes.map((pane, index) => ({
    ...pane,
    grid: {
      ...pane.grid,
      top: index === volumeAxis ? '69%' : '40.5%',
      bottom: index === volumeAxis ? '26.5%' : '34%',
      ...(index === 0 || index === volumeAxis ? { right: STUDY_RIGHT } : {}),
    },
  }));
  const titles: SceneTitle[] = [];
  const link = [pricePane.id, (panes[volumeAxis] as ScenePane).id];
  const up = resolveCssColor('var(--numereng-chart-candle-up)');
  const down = resolveCssColor('var(--numereng-chart-candle-down)');
  const [start, end] = window ?? price.xDomain;
  const gridColor = { color: resolveCssColor(theme.grid), opacity: theme.gridOpacity };
  function study(
    studies: readonly MarketContextStudy[],
    top: number,
    height: number,
    right: number,
    label: string,
    bars: boolean,
  ) {
    const id = `study:${panes.length}`;
    titles.push({ text: label, left: leftGutter, top: `${top - 1.5}%` });
    link.push(id);
    const layers: SceneLayer[] = [];
    const hover: ScenePane['hover'][number][] = [];
    let low = Number.POSITIVE_INFINITY;
    let high = Number.NEGATIVE_INFINITY;
    studies.forEach((item, index) => {
      const color = resolveCssColor(item.color ?? chartPaletteColor(index));
      const points = window
        ? item.points.filter(([time]) => time >= window[0] && time <= window[1])
        : item.points;
      for (const [, value] of points)
        if (value != null && Number.isFinite(value)) {
          low = Math.min(low, value);
          high = Math.max(high, value);
        }
      layers.push(
        bars
          ? { kind: 'bars', points, up, down, maxWidth: 4 }
          : { kind: 'line', points, color, width: theme.lineWidth },
      );
      hover.push({
        id: item.key,
        name: bars ? item.label : `${item.label} · CVD`,
        color: bars ? up : color,
        data: points,
      });
    });
    // Bars keep zero on the axis; CVD lines scale to their own extent.
    const extent: [number, number] | null = Number.isFinite(low)
      ? bars
        ? [Math.min(0, low), Math.max(0, high)]
        : [low, high]
      : null;
    panes.push({
      id,
      grid: { left: leftGutter, right, top: `${top}%`, height: `${height}%` },
      x: { type: 'time', min: start, max: end, pointer: true },
      y: {
        extent,
        splitNumber: 2,
        labels: { format: (value) => compactStudyValue.format(value), margin: 10 },
        split: gridColor,
        pointer: 'line',
      },
      layers,
      hover,
    });
  }
  const available = (item: MarketContextStudy) =>
    item.points.some(([, value]) => value != null) ? '' : ' · unavailable';
  delta.forEach((item, index) => {
    study(
      [item],
      3 + index * 4.5,
      2.8,
      STUDY_RIGHT,
      `${item.label} · Δ ${deltaUnit}${available(item)}`,
      true,
    );
  });
  study(cumulative, 27, 7.5, CVD_RIGHT, cumulativeLabel, false);
  interest.forEach((item, index) => {
    study(
      [item],
      78 + index * 7,
      4.5,
      STUDY_RIGHT,
      `${item.label} · Δ OI ${interestUnit}${available(item)}`,
      true,
    );
  });
  titles.push(
    { text: price.title ?? price.price.label, left: leftGutter, top: '36%' },
    {
      text: `${heatmap.label} · ${heatmap.sources.join(' + ') || 'no source'} · ${heatmap.status}`,
      left: leftGutter,
      top: '37.5%',
    },
    { text: price.volume?.label ?? 'Volume', left: leftGutter, top: '67.5%' },
  );
  const maximum = heatmap.cells.reduce((largest, cell) => Math.max(largest, cell[2]), 1);
  const priceMin = Number(pricePane.y.min);
  const priceMax = Number(pricePane.y.max);
  panes[0] = {
    ...(panes[0] as ScenePane),
    layers: [
      marketLiquidityLayer({
        cells: heatmap.cells,
        duration: heatmap.duration,
        priceStep: heatmap.price_step,
        maximum,
        color: resolveCssColor(chartColor(1)),
        domain: [start, end],
        priceDomain: [priceMin, priceMax],
      }),
      ...(panes[0] as ScenePane).layers,
    ],
  };
  return {
    ...base,
    panes,
    link,
    titles,
    legend: {
      items: cumulative.map((item, index) => ({
        label: item.label,
        color: resolveCssColor(item.color ?? chartPaletteColor(index)),
      })),
      right: STUDY_RIGHT,
      top: '26.5%',
    },
  };
}

/** Price rows, then every study's value at the hovered time in pane order. */
export function marketContextTooltipHtml(
  params: readonly SceneTooltipParam[],
  props: MarketContextChartProps,
): string {
  const { price, delta, cumulative, interest, deltaUnit, interestUnit } = props;
  const items = priceProfileTooltipItems(params, price);
  for (const param of params) {
    if (![...delta, ...cumulative, ...interest].some((item) => item.key === param.seriesId))
      continue;
    const value = Array.isArray(param.value) ? param.value[1] : null;
    items.push({
      label: `${param.seriesName ?? ''}${delta.some((item) => item.key === param.seriesId) ? ` · Δ ${deltaUnit}` : interest.some((item) => item.key === param.seriesId) ? ` · Δ OI ${interestUnit}` : ''}`,
      value: typeof value === 'number' ? formatNumerengValue(value, 'number') : 'Unavailable',
    });
  }
  return items.length
    ? chartTooltipHtml({
        date: formatPriceProfileTime(Number(params[0]?.axisValue), price.timeZone ?? 'utc', true),
        items,
      })
    : '';
}

export function MarketContextChart(props: MarketContextChartProps) {
  const theme = useChartTheme();
  const { price } = props;
  const [window, setWindow] = useState<[Date, Date] | undefined>();
  const start = window?.[0].getTime();
  const end = window?.[1].getTime();
  // biome-ignore lint/correctness/useExhaustiveDependencies: the props are listed individually so a fresh props object does not rebuild the scene.
  const scene = useMemo(
    () =>
      buildMarketContextScene(
        props,
        start != null && end != null ? [start, end] : undefined,
        theme,
      ),
    [
      theme,
      start,
      end,
      props.price,
      props.delta,
      props.cumulative,
      props.interest,
      props.heatmap,
      props.cumulativeLabel,
      props.deltaUnit,
      props.interestUnit,
    ],
  );
  return (
    <div className="numereng-market-context">
      <TimeSeriesChart
        className="numereng-market-context-frame"
        aspectRatio={multiPaneAspectRatio(['main', 'study', 'study', 'study'])}
        controls={
          <BrushBar
            data={[{ date: new Date(price.xDomain[0]) }, { date: new Date(price.xDomain[1]) }]}
            {...(window ? { domain: window } : {})}
            onDomainChange={setWindow}
          />
        }
      >
        <MarketSceneChart
          scene={scene}
          ariaLabel={price.ariaLabel}
          tooltip={(params) => marketContextTooltipHtml(params, props)}
          tooltipClassName="numereng-market-context-tooltip"
        />
      </TimeSeriesChart>
    </div>
  );
}
