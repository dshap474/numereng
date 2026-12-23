/**
 * Price path beside a horizontal price-distribution profile.
 *
 * The left panel plots one price line, stepped level lines that switch from dashed to
 * solid at a declared time, horizontal reference segments, vertical time guides,
 * labelled event markers and execution fills (dots sized by quantity, solid or hollow).
 * Distributions (mass per price row) share the price scale in
 * a right panel, or a faint left overlay behind price, with optional highlighted bands.
 * The frame is the package TimeSeriesChart: right-rail legend, BrushBar under the plot.
 * Drawn with WebGPU as a MarketScene (price, profile and volume panes on one plot).
 *
 * USAGE:
 *   <PriceProfileChart
 *     ariaLabel="Session"
 *     xDomain={[open, close]}
 *     price={{ key: 'close', label: 'Close', points }}
 *     levels={[{ key: 'mid', label: 'Developing mid', endLabel: 'MID', color, points, dashedUntil }]}
 *     profiles={[{ key: 'day', label: 'Day profile', color, rows, rowSize: 50, band: [lo, hi] }]}
 *     timeZone="utc"
 *   />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { useMemo, useState } from 'react';

import { BrushBar } from '../components/BrushBar';
import { ChartLegend } from '../components/ChartLegend';
import { ChartNote } from '../components/ChartNote';
import { type ChartTooltipItem, chartTooltipHtml } from '../components/ChartTooltip';
import { TimeSeriesChart } from '../components/TimeSeriesChart';
import {
  multiPaneAspectRatio,
  NUMERENG_CHART_INSET,
  NUMERENG_CHART_LABEL_GAP,
  NUMERENG_CHART_TIME_AXIS_HEIGHT,
  valueGutterWidth,
} from '../core/geometry';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import { chartColor, withOpacity } from '../theme/chartColor';
import { resolveCssColor } from '../theme/tokens';
import { axisLabelWidth, extremeLabelVisibility } from './axisLabelWidth';
import { MarketSceneChart } from './MarketSceneChart';
import { marketCandleLayer, marketVolumeLayer } from './marketPriceLayers';
import type { MarketScene, SceneHoverSeries, SceneLayer, ScenePane } from './marketScene';
import type { SceneTooltipParam } from './marketSceneHover';
import {
  fillHover,
  fillLayer,
  guideLayer,
  LEVEL_ID,
  levelLayers,
  lineLayer,
  markerLayer,
  segmentLayer,
} from './priceProfileLayers';
import {
  breakLineGaps,
  clampWindow,
  formatPriceProfileTime,
  priceProfileExtent,
} from './priceProfileModel';

export { breakLineGaps, formatPriceProfileTime, priceProfileExtent } from './priceProfileModel';

import { profileLayer, profileLegendColor } from './priceProfileDistribution';
import type { PriceProfileChartProps, PriceProfileModel } from './priceProfileTypes';
import { formatNumerengValue } from './qfValueFormat';

export type {
  PriceProfileChartProps,
  PriceProfileDistribution,
  PriceProfileFill,
  PriceProfileFills,
  PriceProfileLevel,
  PriceProfileLine,
  PriceProfileMarker,
  PriceProfileModel,
  PriceProfilePoint,
  PriceProfileSegment,
  PriceProfileTimeGuide,
} from './priceProfileTypes';

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

const PROFILE_PANEL_LEFT = '78%';
const PRICE_PANEL_RIGHT = '22%';
const PLOT_TOP = 16;
const VALUE_SPLIT_NUMBER = 5;
const EMPTY_HIDDEN: ReadonlySet<string> = new Set();

/** One series' row as the axis tooltip receives it. */
export interface PriceProfileTooltipParam {
  seriesId?: string;
  seriesName?: string;
  color?: string;
  axisValue?: number;
  value?: unknown;
}

// --------------------------------------------------------------------------- #
// Tooltip
// --------------------------------------------------------------------------- #

/** Rows for the hovered time: the price, then each level at its nearest drawn point. */
export function priceProfileTooltipItems(
  params: readonly PriceProfileTooltipParam[],
  model: Pick<PriceProfileModel, 'price' | 'levels' | 'valueFormat'> &
    Partial<Pick<PriceProfileModel, 'markers' | 'segments' | 'candles' | 'volume' | 'fills'>>,
): ChartTooltipItem[] {
  const axisValue = Number(params[0]?.axisValue);
  const best = new Map<string, { distance: number; value: number; color: string }>();
  for (const param of params) {
    const id = param.seriesId ?? '';
    const key = id.startsWith(LEVEL_ID)
      ? id.slice(LEVEL_ID.length).replace(/:(dashed|solid)$/, '')
      : id;
    const datum = Array.isArray(param.value) ? param.value : null;
    const value = datum?.[1];
    if (typeof value !== 'number' || !Number.isFinite(value)) continue;
    const distance = Math.abs(Number(datum?.[0]) - axisValue);
    const current = best.get(key);
    if (!current || distance < current.distance) {
      best.set(key, { distance, value, color: param.color ?? '' });
    }
  }
  const rows: ChartTooltipItem[] = [];
  for (const line of [model.price, ...(model.levels ?? [])]) {
    const hit = best.get(line.key === model.price.key ? 'price' : line.key);
    if (!hit) continue;
    rows.push({
      label: line.label,
      value: formatNumerengValue(hit.value, model.valueFormat),
      ...(hit.color ? { swatch: hit.color } : {}),
    });
  }
  const candle = params.find(
    (param) => param.seriesId === 'price' && Array.isArray(param.value) && param.value.length === 6,
  );
  if (candle && Array.isArray(candle.value)) {
    for (const [label, index] of [
      ['Open', 2],
      ['High', 3],
      ['Low', 4],
    ] as const)
      rows.push({
        label,
        value: formatNumerengValue(Number(candle.value[index]), model.valueFormat),
      });
  }
  for (const segment of model.segments ?? []) {
    if (axisValue >= segment.from && axisValue <= segment.to)
      rows.push({
        label: segment.label,
        value: formatNumerengValue(segment.value, model.valueFormat),
        swatch: segment.color,
      });
  }
  const tolerance = model.candles?.[0]?.duration ?? model.volume?.bars[0]?.duration ?? 60_000;
  for (const marker of model.markers ?? []) {
    if (Math.abs(marker.time - axisValue) <= tolerance / 2)
      rows.push({
        label: `${marker.label} · ${formatPriceProfileTime(marker.time, 'utc')}`,
        value: formatNumerengValue(marker.value, model.valueFormat),
        swatch: marker.color,
      });
  }
  // Fills in the hovered minute: their total size and size-weighted price.
  const inMinute = (model.fills?.points ?? []).filter(
    (fill) => Math.abs(fill.time - axisValue) <= tolerance / 2,
  );
  const filledSize = inMinute.reduce((sum, fill) => sum + fill.size, 0);
  if (model.fills && filledSize > 0)
    rows.push({
      label: `${model.fills.label} · ${formatNumerengValue(filledSize, 'number')}`,
      value: formatNumerengValue(
        inMinute.reduce((sum, fill) => sum + fill.price * fill.size, 0) / filledSize,
        model.valueFormat,
      ),
      swatch: model.fills.color,
    });
  const volume = params.find((param) => param.seriesId === 'volume');
  if (volume && Array.isArray(volume.value))
    rows.push({
      label: model.volume?.label ?? 'Volume',
      value: formatNumerengValue(Number(volume.value[1]), 'number'),
    });
  return rows;
}

/** The axis tooltip: the hovered time, then the rows priceProfileTooltipItems lists. */
export function priceProfileTooltipHtml(
  params: readonly SceneTooltipParam[],
  model: Parameters<typeof priceProfileTooltipItems>[1] & Pick<PriceProfileModel, 'timeZone'>,
): string {
  const items = priceProfileTooltipItems(params, model);
  if (items.length === 0) return '';
  return chartTooltipHtml({
    date: formatPriceProfileTime(Number(params[0]?.axisValue), model.timeZone ?? 'local', true),
    items,
  });
}

// --------------------------------------------------------------------------- #
// Scene builder
// --------------------------------------------------------------------------- #

/** The price pane's layers and tooltip series, in ECharts' series order. */
function pricePaneContent(
  model: PriceProfileModel,
  theme: NumerengChartTheme,
  format: (value: number) => string,
): { layers: SceneLayer[]; hover: SceneHoverSeries[] } {
  const hidden = model.hiddenSeries;
  const timeZone = model.timeZone ?? 'local';
  const layers: SceneLayer[] = [];
  const hover: SceneHoverSeries[] = [];
  if (model.holding)
    layers.push({
      kind: 'xband',
      from: model.holding[0],
      to: model.holding[1],
      color: resolveCssColor(withOpacity(chartColor('info'), 0.08)),
      z: 1,
    });
  if (model.candles) {
    const candles = marketCandleLayer(hidden.has(model.price.key) ? [] : model.candles);
    layers.push(candles.layer);
    hover.push(candles.hover);
  } else {
    const color = resolveCssColor(model.price.color ?? theme.benchmark);
    const points = hidden.has(model.price.key)
      ? []
      : breakLineGaps(model.price.points, model.maxGap);
    layers.push(lineLayer(points, color));
    hover.push({ id: 'price', name: model.price.label, color, data: points });
  }
  for (const level of model.levels ?? []) {
    const built = levelLayers(
      level,
      resolveCssColor(level.color ?? theme.axis),
      model.maxGap,
      hidden.has(level.key),
    );
    layers.push(...built.layers);
    hover.push(...built.hover);
  }
  if (model.fills) {
    const color = resolveCssColor(model.fills.color);
    const off = hidden.has(model.fills.key);
    layers.push(fillLayer(model.fills, color, off));
    hover.push(fillHover(model.fills, color, off));
  }
  // Annotations survive hiding the price line.
  for (const segment of model.segments ?? []) layers.push(segmentLayer(segment));
  for (const guide of model.timeGuides ?? []) layers.push(guideLayer(guide, theme));
  if (model.markers?.length) layers.push(markerLayer(model.markers, theme, timeZone, format));
  return { layers, hover };
}

/**
 * The chart as a MarketScene: the price pane, the profile panel (beside it, or overlaid on
 * its left) and the volume study, placed and scaled as the ECharts grids were.
 */
export function buildPriceProfileScene(
  model: PriceProfileModel,
  theme: NumerengChartTheme,
): MarketScene {
  const hidden = model.hiddenSeries;
  const timeZone = model.timeZone ?? 'local';
  const format = (value: number) => formatNumerengValue(value, model.valueFormat);
  const [yMin, yMax] = priceProfileExtent(model);
  const [x0, x1] = clampWindow(model.window, model.xDomain);
  const formatTime = (value: number) =>
    x1 - x0 > 86_400_000
      ? formatPriceProfileTime(value, timeZone, true).slice(5, 16)
      : formatPriceProfileTime(value, timeZone);
  const profiles = model.profiles ?? [];
  const hasProfile = profiles.length > 0;
  const overlayProfile = model.profilePlacement === 'overlay-left';
  const hasVolume = model.volume != null;
  const priceRight = hasProfile && !overlayProfile ? PRICE_PANEL_RIGHT : NUMERENG_CHART_INSET;
  const priceBottom = hasVolume ? '28%' : NUMERENG_CHART_TIME_AXIS_HEIGHT;
  let maxMass = 1;
  for (const profile of profiles) {
    if (profile.legend !== false && hidden.has(profile.key)) continue;
    for (const [, mass] of profile.rows) maxMass = Math.max(maxMass, mass);
  }
  const left = valueGutterWidth(
    axisLabelWidth({
      domain: [yMin, yMax],
      scale: 'linear',
      splitNumber: VALUE_SPLIT_NUMBER,
      format,
      fontSize: theme.axisFontSize,
    }),
  );
  const frame = resolveCssColor(theme.frame);
  const grid = { color: resolveCssColor(theme.grid), opacity: theme.gridOpacity };
  const content = pricePaneContent(model, theme, format);
  const panes: ScenePane[] = [
    {
      id: 'price',
      grid: { left, right: priceRight, top: PLOT_TOP, bottom: priceBottom },
      x: {
        type: 'time',
        min: x0,
        max: x1,
        labels: hasVolume ? undefined : formatTime,
        line: frame,
        pointer: true,
      },
      y: {
        extent: null,
        min: yMin,
        max: yMax,
        splitNumber: VALUE_SPLIT_NUMBER,
        labels: {
          format,
          margin: NUMERENG_CHART_LABEL_GAP,
          ...extremeLabelVisibility([yMin, yMax], 'linear', VALUE_SPLIT_NUMBER),
        },
        split: grid,
        // The price at the crosshair, on the value axis in the tooltip's chrome.
        pointer: 'label',
        pointerFormat: format,
      },
      layers: content.layers,
      hover: content.hover,
    },
  ];
  if (hasProfile)
    panes.push({
      id: 'profile',
      grid: overlayProfile
        ? { left, width: '26%', top: PLOT_TOP, bottom: priceBottom }
        : {
            left: PROFILE_PANEL_LEFT,
            right: NUMERENG_CHART_INSET,
            top: PLOT_TOP,
            bottom: priceBottom,
          },
      x: { type: 'value', min: 0, max: maxMass * 1.05, pointer: false },
      y: { extent: null, min: yMin, max: yMax, splitNumber: VALUE_SPLIT_NUMBER, pointer: 'none' },
      layers: profiles.map((profile) =>
        profileLayer(profile, profile.legend !== false && hidden.has(profile.key), overlayProfile),
      ),
      hover: [],
    });
  if (model.volume) {
    const bars = model.volume.bars.filter(
      (bar) => bar.availableTime >= x0 && bar.availableTime <= x1,
    );
    const volume = marketVolumeLayer({ ...model.volume, bars }, theme.axis);
    panes.push({
      id: 'volume',
      grid: { left, right: priceRight, top: '76%', bottom: NUMERENG_CHART_TIME_AXIS_HEIGHT },
      x: { type: 'time', min: x0, max: x1, labels: formatTime, line: frame, pointer: true },
      y: {
        extent: [0, bars.reduce((max, bar) => Math.max(max, bar.volume), 0)],
        min: 0,
        splitNumber: 2,
        labels: {
          format: (value) => formatNumerengValue(value, 'number'),
          margin: NUMERENG_CHART_LABEL_GAP,
        },
        pointer: 'line',
      },
      layers: [volume.layer],
      hover: [volume.hover],
    });
  }
  return { panes, link: ['price', 'volume'], utc: timeZone === 'utc' };
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function PriceProfileChart({
  ariaLabel,
  brush = true,
  title,
  headerRight,
  footer,
  ...model
}: PriceProfileChartProps) {
  const theme = useChartTheme();
  const [hiddenSeries, setHiddenSeries] = useState<ReadonlySet<string>>(EMPTY_HIDDEN);
  const { xDomain, focusWindow } = model;
  // The brush belongs to one domain and focus window; a new one re-opens it there.
  const brushKey = `${xDomain[0]}:${xDomain[1]}:${focusWindow?.[0] ?? ''}:${focusWindow?.[1] ?? ''}`;
  // `window: null` is the full domain the user brushed back to.
  const [brushState, setBrushState] = useState<{
    key: string;
    window: [number, number] | null;
  } | null>(null);
  const visibleWindow =
    brushState?.key === brushKey
      ? (brushState.window ?? undefined)
      : focusWindow
        ? clampWindow(focusWindow, xDomain)
        : undefined;
  const brushData = useMemo(
    () => [{ date: new Date(xDomain[0]) }, { date: new Date(xDomain[1]) }],
    [xDomain[0], xDomain[1]],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: the model fields are listed individually so a fresh props object does not rebuild the option.
  const scene = useMemo(
    () =>
      buildPriceProfileScene(
        { ...model, hiddenSeries, ...(visibleWindow ? { window: visibleWindow } : {}) },
        theme,
      ),
    [
      hiddenSeries,
      theme,
      visibleWindow?.[0],
      visibleWindow?.[1],
      model.price,
      model.candles,
      model.volume,
      model.holding,
      model.levels,
      model.segments,
      model.timeGuides,
      model.markers,
      model.fills,
      model.profiles,
      model.profilePlacement,
      model.maxGap,
      model.valueFormat,
      model.timeZone,
      xDomain[0],
      xDomain[1],
    ],
  );
  const legendSeries = useMemo(
    () => [
      {
        key: model.price.key,
        label: model.price.label,
        color: model.candles
          ? 'var(--numereng-chart-candle-up)'
          : (model.price.color ?? theme.benchmark),
        points: [],
      },
      ...(model.levels ?? [])
        .filter((level) => level.legend)
        .map((level) => ({
          key: level.key,
          label: level.label,
          color: level.color ?? theme.axis,
          points: [],
        })),
      ...(model.fills
        ? [{ key: model.fills.key, label: model.fills.label, color: model.fills.color, points: [] }]
        : []),
      ...(model.profiles ?? [])
        .filter((profile) => profile.legend !== false)
        .map((profile) => ({
          key: profile.key,
          label: profile.label,
          color: profileLegendColor(profile),
          points: [],
        })),
    ],
    [
      model.price,
      model.candles,
      model.levels,
      model.fills,
      model.profiles,
      theme.benchmark,
      theme.axis,
    ],
  );

  return (
    <TimeSeriesChart
      {...(model.volume ? { aspectRatio: multiPaneAspectRatio(['main', 'study']) } : {})}
      {...(title === undefined ? {} : { title })}
      {...(headerRight === undefined ? {} : { headerRight })}
      footer={
        model.levels?.some((level) => level.interpolation === 'smooth') ? (
          <>
            {footer}
            <ChartNote>Smoothed</ChartNote>
          </>
        ) : (
          footer
        )
      }
      legend={
        <ChartLegend
          series={legendSeries}
          hiddenSeries={hiddenSeries}
          onHiddenSeriesChange={setHiddenSeries}
        />
      }
      {...(brush
        ? {
            controls: (
              <BrushBar
                data={brushData}
                {...(visibleWindow
                  ? { domain: [new Date(visibleWindow[0]), new Date(visibleWindow[1])] as const }
                  : {})}
                onDomainChange={(next) =>
                  setBrushState({
                    key: brushKey,
                    window: next ? [next[0].getTime(), next[1].getTime()] : null,
                  })
                }
              />
            ),
          }
        : {})}
    >
      <MarketSceneChart
        scene={scene}
        ariaLabel={ariaLabel}
        tooltip={(params) => priceProfileTooltipHtml(params, model)}
      />
    </TimeSeriesChart>
  );
}
