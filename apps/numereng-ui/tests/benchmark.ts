/**
 * Performance benchmark and hill-climbing suite for numereng-ui.
 *
 * Covers the kit's real CPU and rendering hot paths with deterministic seeded datasets:
 *   - charts:data  decimation, LTTB, multi-series parsing, Z-score/EMA, domains, plot models
 *   - charts:gpu   polylines (linear/smooth/dash), gradient slicing, rounded/sharp bands,
 *                  stacked series, market scene batching, orderbook depth & liquidity,
 *                  execution tape, axis/time scales, CSS colour resolution
 *   - tables       numeric/string sorting, column format detection, virtualized DataTable scroll
 *   - ui:core      number/time formatters, cn(), hover hit-testing, DOM tooltips,
 *                  NetworkGraph force layout, LineageGraph, Treemap, Heatmap, useChartTheme
 *
 * USAGE:
 *   pnpm bench                                        # full suite
 *   pnpm bench --quick                                # fast iteration loop
 *   pnpm bench --filter "line|table"                  # regex filter on id / category / name
 *   pnpm bench --save .dev/bench-baseline.json        # write JSON baseline
 *   pnpm bench --compare .dev/bench-baseline.json     # diff current vs saved baseline
 *   pnpm bench --json                                 # machine-readable JSON only
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { readFileSync, writeFileSync } from 'node:fs';
import { createElement, type ReactNode } from 'react';
import { flushSync } from 'react-dom';
import { createRoot, type Root } from 'react-dom/client';

import { rectBandData } from '../src/charts/charts/barGpu';
import { Heatmap, type HeatmapCell } from '../src/charts/charts/Heatmap';
import { lineHoverHits } from '../src/charts/charts/LineChartOverlay';
import { decimateLineData, type NumerengLineDatum } from '../src/charts/charts/lineDecimation';
import { lineDashes, lineGeometry, lineGpuOption } from '../src/charts/charts/lineGpu';
import { lineInsets, lineLayout } from '../src/charts/charts/lineLayout';
import { buildLinePlot } from '../src/charts/charts/lineModel';
import type { NumerengLineSeries } from '../src/charts/charts/lineSeries';
import { layoutMarketScene, type MarketScene } from '../src/charts/charts/marketScene';
import { marketSceneGpuOption } from '../src/charts/charts/marketSceneGpu';
import {
  axisDomain,
  collectDomainPoints,
  dateDomain,
  formatTooltipValue,
  formatYAxis,
  logAxisDomain,
  lttb,
  type MultiSeriesSourceSeries,
  parseMultiSeries,
} from '../src/charts/charts/multiSeriesModel';
import {
  depthGpuOption,
  depthLayout,
  depthSeries,
  depthView,
} from '../src/charts/charts/orderbook/depthModel';
import {
  buildLiquidityGrid,
  liquidityColorField,
  liquidityColorStops,
  snapshotTooltipHtml,
} from '../src/charts/charts/orderbook/liquidityModel';
import type {
  OrderbookHeatmapData,
  OrderbookHistoricalScale,
  OrderbookLevel,
} from '../src/charts/charts/orderbook/orderbookTypes';
import { formatNumerengValue } from '../src/charts/charts/qfValueFormat';
import type { StackedTimeSeries } from '../src/charts/charts/StackedTimeChart';
import {
  buildSegmentedAreaSeries,
  type SegmentedAreaPoint,
} from '../src/charts/charts/segmentedAreaSeries';
import { stackedModel, stackedOption, stackedPaths } from '../src/charts/charts/stackedTimeModel';
import { Treemap, type TreemapNode } from '../src/charts/charts/Treemap';
import { applyTimeSeriesTransforms } from '../src/charts/charts/timeSeriesTransforms';
import {
  hideOverlappingLabels,
  type LabelSpan,
  niceValueScale,
} from '../src/charts/core/axisScale';
import { NUMERENG_CHART_LINE_WIDTH } from '../src/charts/core/geometry';
import { gpuColor } from '../src/charts/core/gpuOption';
import { showGpuTooltip } from '../src/charts/core/gpuTooltip';
import { timeScaleTicks } from '../src/charts/core/timeScale';
import {
  depthCells,
  type ExecutionTapeBook,
  type ExecutionTapeTrade,
  mergeTrades,
  sizeCeiling,
} from '../src/charts/execution/executionTapeModel';
import { type NumerengChartTheme, useChartTheme } from '../src/charts/hooks/useChartTheme';
import { LineageGraph, type LineageGraphItem } from '../src/charts/lineage/LineageGraph';
import {
  NetworkGraph,
  type NetworkGraphLink,
  type NetworkGraphNode,
} from '../src/charts/network/NetworkGraph';
import { resolveCssColor } from '../src/charts/theme/tokens';
import { cn } from '../src/lib/cn';
import {
  formatBytes,
  formatCompact,
  formatCount,
  formatLocaleMoney,
  formatLocalePrice,
  formatSignedMoney,
} from '../src/lib/number-format';
import { formatShortDateTime, formatTimestamp, parseLocalDay } from '../src/lib/time-format';
import { DataTable } from '../src/tables/composed/DataTable';
import { columnFormat, formatGrouped } from '../src/tables/core/format';
import { sortRows } from '../src/tables/core/sort';
import { MemoryRouter } from './memory-router';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type BenchmarkCategory = 'charts:data' | 'charts:gpu' | 'tables' | 'ui:core';

export interface BenchmarkSpec {
  id: string;
  category: BenchmarkCategory;
  name: string;
  /** Runs one unit of work and returns a value fed into the anti-DCE sink. */
  run: () => unknown;
  /** Optional sanity assertion executed once before timing. */
  verify?: (result: unknown) => void;
  /** Optional per-benchmark cap on batch size for expensive React/DOM renders. */
  maxBatch?: number;
  /** Optional cleanup after this benchmark finishes. */
  teardown?: () => void;
}

export interface BenchmarkMeasurement {
  id: string;
  category: BenchmarkCategory;
  name: string;
  medianMs: number;
  p95Ms: number;
  minMs: number;
  madPct: number;
  opsPerSec: number;
  batchSize: number;
  samples: number;
}

export interface BenchmarkReport {
  timestamp: string;
  nodeVersion: string;
  nodeEnv: string;
  mode: 'standard' | 'quick';
  scoreGeomMeanMs: number;
  totalMedianMs: number;
  categoryTotalsMs: Record<string, number>;
  results: Record<string, BenchmarkMeasurement>;
}

export interface BenchmarkOptions {
  filter?: RegExp | undefined;
  quick?: boolean | undefined;
  savePath?: string | undefined;
  comparePath?: string | undefined;
  json?: boolean | undefined;
}

// --------------------------------------------------------------------------- #
// Deterministic PRNG & DOM environment
// --------------------------------------------------------------------------- #

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface JsdomWindow {
  document: Document;
  Element: typeof Element;
  HTMLElement: typeof HTMLElement;
  HTMLDivElement: typeof HTMLDivElement;
  HTMLSpanElement: typeof HTMLSpanElement;
  HTMLCanvasElement: typeof HTMLCanvasElement;
  SVGElement: typeof SVGElement;
  Node: typeof Node;
  MutationObserver: typeof MutationObserver;
  CustomEvent: typeof CustomEvent;
  Event: typeof Event;
  getComputedStyle: typeof getComputedStyle;
}

let domReady = false;

async function ensureDomEnvironment(): Promise<void> {
  if (domReady) return;
  domReady = true;

  const moduleName = 'jsdom';
  const { JSDOM } = (await import(/* @vite-ignore */ moduleName)) as {
    JSDOM: new (
      html: string,
      options?: { url?: string; pretendToBeVisual?: boolean },
    ) => { window: JsdomWindow };
  };
  const dom = new JSDOM('<!doctype html><html><body></body></html>', {
    url: 'http://localhost/',
    pretendToBeVisual: false,
  });
  const win = dom.window;

  const globals: Record<string, unknown> = {
    window: win,
    document: win.document,
    Element: win.Element,
    HTMLElement: win.HTMLElement,
    HTMLDivElement: win.HTMLDivElement,
    HTMLSpanElement: win.HTMLSpanElement,
    HTMLCanvasElement: win.HTMLCanvasElement,
    SVGElement: win.SVGElement,
    Node: win.Node,
    MutationObserver: win.MutationObserver,
    CustomEvent: win.CustomEvent,
    Event: win.Event,
    getComputedStyle: win.getComputedStyle.bind(win),
    CSS: {
      escape: (value: string) => value.replace(/([^\w-])/g, '\\$1'),
    },
    ResizeObserver: class BenchResizeObserver implements ResizeObserver {
      disconnect(): void {}
      observe(): void {}
      unobserve(): void {}
    },
    requestAnimationFrame: (callback: FrameRequestCallback) => {
      callback(performance.now());
      return 1;
    },
    cancelAnimationFrame: () => {},
  };

  for (const [key, value] of Object.entries(globals)) {
    Object.defineProperty(globalThis, key, {
      configurable: true,
      writable: true,
      value,
    });
  }

  Object.defineProperty(win, 'matchMedia', {
    configurable: true,
    value: (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      addListener: () => undefined,
      removeListener: () => undefined,
      dispatchEvent: () => false,
    }),
  });

  Object.defineProperty(win.HTMLCanvasElement.prototype, 'getContext', {
    configurable: true,
    value: () => null,
  });

  const rect = {
    x: 0,
    y: 0,
    top: 0,
    left: 0,
    right: 960,
    bottom: 540,
    width: 960,
    height: 540,
    toJSON: () => ({}),
  };
  Object.defineProperty(win.HTMLElement.prototype, 'getBoundingClientRect', {
    configurable: true,
    value: () => rect,
  });
  Object.defineProperty(win.SVGElement.prototype, 'getBoundingClientRect', {
    configurable: true,
    value: () => rect,
  });
  Object.defineProperty(win.HTMLElement.prototype, 'clientWidth', {
    configurable: true,
    get: () => 960,
  });
  Object.defineProperty(win.HTMLElement.prototype, 'clientHeight', {
    configurable: true,
    get: () => 540,
  });
  Object.defineProperty(win.HTMLElement.prototype, 'offsetWidth', {
    configurable: true,
    get: () => 960,
  });
  Object.defineProperty(win.HTMLElement.prototype, 'offsetHeight', {
    configurable: true,
    get: () => 540,
  });
}

function mountHost(): { container: HTMLDivElement; root: Root; destroy: () => void } {
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  return {
    container,
    root,
    destroy: () => {
      flushSync(() => root.unmount());
      container.remove();
    },
  };
}

function renderSync(root: Root, node: ReactNode): void {
  flushSync(() => {
    root.render(createElement(MemoryRouter, null, node));
  });
}

// --------------------------------------------------------------------------- #
// Shared fixtures
// --------------------------------------------------------------------------- #

const BENCH_THEME: NumerengChartTheme = {
  axis: 'rgba(181, 181, 179, 1)',
  axisFontSize: 12,
  background: 'rgba(26, 25, 24, 1)',
  benchmark: 'rgba(164, 163, 160, 1)',
  crosshair: 'rgba(255, 255, 255, 0.32)',
  focus: 'rgba(116, 171, 242, 1)',
  fontFamily: '"IBM Plex Sans", sans-serif',
  frame: 'rgba(255, 255, 255, 0.12)',
  grid: 'rgba(255, 255, 255, 0.07)',
  gridOpacity: 1,
  lineWidth: NUMERENG_CHART_LINE_WIDTH,
  palette: [
    'rgba(241, 211, 155, 1)',
    'rgba(107, 164, 240, 1)',
    'rgba(87, 198, 174, 1)',
    'rgba(191, 134, 232, 1)',
    'rgba(235, 133, 108, 1)',
    'rgba(128, 206, 118, 1)',
    'rgba(235, 128, 168, 1)',
    'rgba(104, 193, 214, 1)',
  ],
  tooltipBackground: 'rgba(39, 38, 36, 1)',
  tooltipBorder: 'rgba(255, 255, 255, 0.08)',
  tooltipText: 'rgba(238, 238, 236, 1)',
};

const DAY_MS = 86_400_000;
const BASE_EPOCH = Date.UTC(2018, 0, 1);

function isoDay(dayOffset: number): string {
  const date = new Date(BASE_EPOCH + dayOffset * DAY_MS);
  const y = date.getUTCFullYear();
  const m = String(date.getUTCMonth() + 1).padStart(2, '0');
  const d = String(date.getUTCDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

async function buildBenchmarks(): Promise<BenchmarkSpec[]> {
  await ensureDomEnvironment();
  const rng = createRng(0x57_09_42);

  // ---- Chart data fixtures ----
  const rawDecimateData: NumerengLineDatum[] = Array.from({ length: 20_000 }, (_, i) => {
    const t = BASE_EPOCH + i * 60_000;
    if (i % 997 === 500) return [t, '-'];
    return [t, Math.sin(i / 41) * 120 + Math.cos(i / 13) * 35 + (rng() - 0.5) * 12];
  });

  const multiSourceSeries: MultiSeriesSourceSeries[] = Array.from({ length: 8 }, (_, s) => ({
    metric: `factor_${s}`,
    axis: s === 6 ? 'right' : s === 7 ? 'tertiary' : 'left',
    label: `Factor ${s}`,
    isBenchmark: s === 5,
    points: Array.from({ length: 3000 }, (_, i) => ({
      x: isoDay(i),
      y: 100 + Math.sin((i + s * 17) / 29) * 25 + i * 0.04 + (rng() - 0.5) * 3,
    })),
    transformHistory: Array.from({ length: 400 }, (_, i) => ({
      x: isoDay(i - 400),
      y: 95 + Math.sin((i + s * 11) / 23) * 18,
    })),
  }));

  const parsedMulti = parseMultiSeries(multiSourceSeries, {}, BENCH_THEME.palette[0] ?? '#fff');

  const lttbPoints = Array.from({ length: 20_000 }, (_, i) => ({
    date: new Date(BASE_EPOCH + i * 60_000),
    value: Math.sin(i / 53) * 100 + Math.cos(i / 7) * 15 + (rng() - 0.5) * 8,
  }));

  const transformSeries = parsedMulti.slice(0, 4);

  const denseLineSeries: NumerengLineSeries[] = Array.from({ length: 6 }, (_, s) => ({
    key: `s${s}`,
    label: `Series ${s}`,
    axis: s === 5 ? 'secondary' : 'primary',
    isBenchmark: s === 4,
    color: BENCH_THEME.palette[s % BENCH_THEME.palette.length] ?? '#fff',
    points: Array.from({ length: 15_000 }, (_, i) => ({
      date: new Date(BASE_EPOCH + i * 300_000),
      value: i % 1500 === 750 ? null : 50 + Math.sin((i + s * 31) / 80) * 30 + (rng() - 0.5) * 5,
    })),
  }));

  const mediumLineSeries: NumerengLineSeries[] = Array.from({ length: 6 }, (_, s) => ({
    key: `m${s}`,
    label: `Medium ${s}`,
    axis: s === 5 ? 'secondary' : 'primary',
    isBenchmark: s === 4,
    color: BENCH_THEME.palette[s % BENCH_THEME.palette.length] ?? '#fff',
    points: Array.from({ length: 4000 }, (_, i) => ({
      date: new Date(BASE_EPOCH + i * 900_000),
      value: 100 + Math.sin((i + s * 19) / 40) * 20 + (rng() - 0.5) * 2,
    })),
  }));

  const smoothLineSeries: NumerengLineSeries[] = Array.from({ length: 3 }, (_, s) => ({
    key: `sm${s}`,
    label: `Smooth ${s}`,
    interpolation: 'smooth',
    color: BENCH_THEME.palette[s] ?? '#fff',
    points: Array.from({ length: 2000 }, (_, i) => ({
      date: new Date(BASE_EPOCH + i * 1_800_000),
      value: 50 + Math.sin((i + s * 13) / 25) * 20,
    })),
  }));

  const segmentedPoints: SegmentedAreaPoint<'bull' | 'bear' | 'chop'>[] = Array.from(
    { length: 10_000 },
    (_, i) => ({
      date: new Date(BASE_EPOCH + i * 3_600_000),
      value: 100 + Math.sin(i / 60) * 40,
      segment: i % 150 < 60 ? 'bull' : i % 150 < 110 ? 'bear' : 'chop',
    }),
  );
  const segmentedSpec = [
    { id: 'bull' as const, color: 'rgba(128, 206, 118, 1)' },
    { id: 'bear' as const, color: 'rgba(235, 133, 108, 1)' },
    { id: 'chop' as const, color: 'rgba(107, 164, 240, 1)' },
  ];
  const builtSegmented = buildSegmentedAreaSeries({
    points: segmentedPoints.slice(0, 4000),
    segments: segmentedSpec,
    interpolation: 'step-end',
  });
  const gradientLineSeries: NumerengLineSeries[] = builtSegmented.map((s) => ({
    key: s.id,
    label: s.id,
    color: s.color ?? 'rgba(128, 206, 118, 1)',
    points: s.data,
    showLine: false,
    area: true,
    areaBaseline: 'zero',
    ...(s.areaFill ? { areaColor: s.areaFill } : {}),
    opacity: 0.85,
  }));

  const makeLinePlotInput = (plotted: readonly NumerengLineSeries[]) => ({
    plotted,
    theme: BENCH_THEME,
    xDomain: undefined,
    yDomain: undefined,
    ySecondaryDomain: undefined,
    yTertiaryDomain: undefined,
    benchmarkDomain: undefined,
    benchmarkScale: 'own' as const,
    yScaleType: 'linear' as const,
    benchmarkScaleType: 'linear' as const,
    yAxisInverse: false,
    ySecondaryAxisInverse: false,
    ySplitNumber: undefined,
    formats: { primary: formatYAxis, secondary: formatYAxis, tertiary: formatYAxis },
    names: { primary: undefined, secondary: undefined, tertiary: undefined },
    showYAxisLabels: true,
    visibleSecondaryAxis: true,
    visibleTertiaryAxis: false,
    thresholdY: 0,
    interpolation: undefined,
    timeZone: 'utc' as const,
  });

  const mediumPlot = buildLinePlot(makeLinePlotInput(mediumLineSeries));
  const smoothPlot = buildLinePlot(makeLinePlotInput(smoothLineSeries));
  const gradientPlot = buildLinePlot(makeLinePlotInput(gradientLineSeries));
  const mediumGeom = lineGeometry(mediumPlot, false);
  const mediumInsets = lineInsets(
    mediumPlot,
    { mode: 'contain', nameBand: 0 },
    BENCH_THEME.axisFontSize,
    true,
  );
  const mediumDashes = lineDashes(mediumPlot, mediumGeom, 860, 380);
  const focusMap = new Map<string, number>(
    mediumPlot.series.map((s, i) => [s.key, i === 0 ? 1 : 0.25]),
  );

  // ---- Bar / Heatmap band fixtures ----
  const roundedRects = Array.from({ length: 2500 }, (_, i) => {
    const col = i % 50;
    const row = Math.floor(i / 50);
    return {
      left: col * 16 + 0.5,
      top: row * 10 + 0.5,
      width: 15,
      height: 9,
      radius: 3.5,
    };
  });
  const sharpRects = Array.from({ length: 2000 }, (_, i) => ({
    left: i * 0.45,
    top: 100 + Math.sin(i / 20) * 80,
    width: 0.35,
    height: 100 - Math.sin(i / 20) * 80,
  }));

  // ---- Stacked time chart fixtures ----
  const stackedDates = Array.from({ length: 2000 }, (_, i) => new Date(BASE_EPOCH + i * DAY_MS));
  const stackedSeries: StackedTimeSeries[] = Array.from({ length: 12 }, (_, s) => ({
    key: `st_${s}`,
    label: `Stack ${s}`,
    kind: s < 8 ? 'area' : s < 10 ? 'bar' : 'line',
    stack: s < 10 ? 'total' : undefined,
    step: s % 3 === 0,
    values: Array.from({ length: 2000 }, (_, i) => {
      const sign = s % 4 === 3 ? -1 : 1;
      return sign * (5 + Math.abs(Math.sin((i + s * 7) / 18)) * 20);
    }),
  }));
  const stackedColors = stackedSeries.map(
    (_, s) => BENCH_THEME.palette[s % BENCH_THEME.palette.length] ?? '#fff',
  );
  const preStackedModel = stackedModel(stackedDates, stackedSeries, stackedColors);
  const preStackedPaths = stackedPaths(preStackedModel);

  // ---- MarketScene fixtures ----
  const sceneStart = BASE_EPOCH;
  const sceneEnd = BASE_EPOCH + 500 * 60_000;
  const sceneCandles = Array.from({ length: 500 }, (_, i) => {
    const open = 100 + Math.sin(i / 20) * 8;
    const close = open + (rng() - 0.5) * 3;
    const t = sceneStart + i * 60_000;
    return {
      time: t,
      availableTime: t,
      duration: 60_000,
      open,
      close,
      high: Math.max(open, close) + rng() * 1.5,
      low: Math.min(open, close) - rng() * 1.5,
      volume: 100 + rng() * 900,
    };
  });
  const sceneLiquidity: [number, number, number][] = Array.from({ length: 10_000 }, (_, i) => {
    const col = i % 250;
    const row = Math.floor(i / 250);
    return [sceneStart + col * 120_000, 88 + row * 0.6, rng() * 500];
  });
  const sceneLines = Array.from({ length: 4 }, (_, s) => ({
    kind: 'line' as const,
    color: BENCH_THEME.palette[s] ?? '#fff',
    width: 1.5,
    dash: s % 2 === 1 ? ([6, 3] as const) : undefined,
    points: Array.from(
      { length: 500 },
      (_, i) =>
        [sceneStart + i * 60_000, 100 + Math.sin((i + s * 10) / 18) * 7] as readonly [
          number,
          number,
        ],
    ),
  }));
  const marketScene: MarketScene = {
    utc: true,
    link: ['price'],
    panes: [
      {
        id: 'price',
        grid: { left: 60, right: 20, top: 20, bottom: 40 },
        x: {
          type: 'time',
          min: sceneStart,
          max: sceneEnd,
          labels: (v) => new Date(v).toISOString().slice(11, 16),
          line: BENCH_THEME.frame,
          pointer: true,
        },
        y: {
          extent: [86, 114],
          splitNumber: 5,
          labels: { format: (v) => v.toFixed(1), margin: 8 },
          split: { color: BENCH_THEME.grid, opacity: 1 },
          pointer: 'label',
        },
        layers: [
          {
            kind: 'liquidity',
            cells: sceneLiquidity,
            duration: 120_000,
            priceStep: 0.6,
            maximum: 500,
            color: BENCH_THEME.palette[2] ?? '#fff',
            z: 1,
          },
          {
            kind: 'candles',
            bars: sceneCandles,
            up: 'rgba(128, 206, 118, 1)',
            down: 'rgba(235, 133, 108, 1)',
            z: 2,
          },
          ...sceneLines,
          {
            kind: 'crosses',
            points: sceneLines[0]?.points ?? [],
            color: BENCH_THEME.palette[0] ?? '#fff',
            z: 3,
          },
        ],
        hover: [],
      },
    ],
  };
  const preMarketLayout = layoutMarketScene(marketScene, {
    width: 960,
    height: 540,
    fontSize: 12,
    axisColor: BENCH_THEME.axis,
  });

  // ---- Orderbook depth & liquidity fixtures ----
  const obLevels: OrderbookLevel[] = Array.from({ length: 2000 }, (_, i) => ({
    price: i < 1000 ? 100 - (1000 - i) * 0.05 : 100.05 + (i - 1000) * 0.05,
    size: 1 + rng() * 50,
    side: i < 1000 ? 'bid' : 'ask',
  }));
  const obSnapshots = Array.from({ length: 200 }, (_, i) => ({
    timestamp: 1_700_000_000 + i * 5,
    midprice: 100 + Math.sin(i / 15) * 2,
  }));
  const obCells: [number, number, number][] = Array.from({ length: 15_000 }, (_, i) => [
    i % 200,
    Math.floor(rng() * 100),
    1 + rng() * 1000,
  ]);
  const obHeatmapData: OrderbookHeatmapData = {
    snapshots: obSnapshots,
    cells: obCells,
    price_min: 95,
    price_step: 0.1,
    price_bins: 100,
  };
  const obScale: OrderbookHistoricalScale = {
    p50: 250,
    p90: 700,
    p95: 850,
    p99: 960,
    priceStep: 0.1,
  };
  const preLiquidityGrid = buildLiquidityGrid(obHeatmapData);

  // ---- Execution tape fixtures ----
  const tapeTrades: ExecutionTapeTrade[] = Array.from({ length: 20_000 }, (_, i) => ({
    time: BASE_EPOCH + Math.floor(i * 15),
    price: Math.round((100 + Math.sin(i / 200) * 2 + (rng() - 0.5) * 0.3) * 100) / 100,
    size: 0.5 + rng() * 40,
    side: i % 2 === 0 ? 'buy' : 'sell',
  }));
  const tapeBooks: ExecutionTapeBook[] = Array.from({ length: 300 }, (_, i) => ({
    time: BASE_EPOCH + i * 1000,
    bids: Array.from(
      { length: 25 },
      (_, lvl) => [100 - lvl * 0.05, 5 + rng() * 100] as readonly [number, number],
    ),
    asks: Array.from(
      { length: 25 },
      (_, lvl) => [100.05 + lvl * 0.05, 5 + rng() * 100] as readonly [number, number],
    ),
  }));
  const tapeSizes = Array.from({ length: 20_000 }, () => rng() * 1000);

  // ---- Tables fixtures ----
  interface TableBenchRow extends Record<string, unknown> {
    id: number;
    symbol: string;
    sector: string;
    price: number | null;
    pnl: number;
    sharpe: number;
    volume: number;
    ret1d: number;
    drawdown: number;
    timestamp: number;
  }
  const symbols = ['BTC', 'ETH', 'SOL', 'ARB', 'AVAX', 'LINK', 'AAVE', 'UNI', 'MKR', 'LDO'];
  const sectors = ['L1', 'L2', 'DeFi', 'Infra', 'Perp'];
  const tableRows: TableBenchRow[] = Array.from({ length: 10_000 }, (_, i) => ({
    id: i,
    symbol: `${symbols[i % symbols.length]}-${(i % 97) + 1}`,
    sector: sectors[i % sectors.length] ?? 'L1',
    price: i % 50 === 0 ? null : Math.round((10 + rng() * 50_000) * 100) / 100,
    pnl: (rng() - 0.48) * 250_000,
    sharpe: Math.round((rng() * 4 - 0.5) * 1000) / 1000,
    volume: Math.floor(rng() * 50_000_000),
    ret1d: (rng() - 0.5) * 0.15,
    drawdown: -rng() * 0.4,
    timestamp: BASE_EPOCH + i * 60_000,
  }));
  const tableColumnArrays = [
    tableRows.map((r) => r.id),
    tableRows.map((r) => r.symbol),
    tableRows.map((r) => r.price),
    tableRows.map((r) => r.pnl),
    tableRows.map((r) => r.sharpe),
    tableRows.map((r) => r.volume),
    tableRows.map((r) => r.ret1d),
    tableRows.map((r) => r.drawdown),
  ];

  // ---- Formatting fixtures ----
  const formatNumbers = Array.from({ length: 2000 }, (_, i) => (i - 1000) * 1234.56789);
  const formatIsoStrings = Array.from({ length: 500 }, (_, i) =>
    new Date(BASE_EPOCH + i * 3_600_000).toISOString(),
  );
  const formatDayStrings = Array.from({ length: 1000 }, (_, i) => isoDay(i));

  // ---- Graph & DOM fixtures ----
  const networkNodes: NetworkGraphNode[] = Array.from({ length: 180 }, (_, i) => ({
    id: `n${i}`,
    label: `Node ${i}`,
    kind: i % 4 === 0 ? 'secondary' : 'primary',
    weight: 1 + (i % 7),
    series: (i % 8) + 1,
  }));
  const networkLinks: NetworkGraphLink[] = Array.from({ length: 450 }, (_, i) => ({
    source: `n${i % 180}`,
    target: `n${(i * 17 + 13) % 180}`,
  }));

  const lineageItems: LineageGraphItem[] = Array.from({ length: 400 }, (_, i) => ({
    id: `v${String(i).padStart(3, '0')}`,
    parentId:
      i === 0 ? null : `v${String(Math.max(0, i - 1 - (i % 5 === 0 ? 4 : 0))).padStart(3, '0')}`,
    label: `v${String(i).padStart(3, '0')}`,
    tone: i % 7 === 0 ? 'success' : i % 11 === 0 ? 'warning' : 'info',
    marked: i % 40 === 0,
    description: `Experiment iteration ${i} evaluating factor decay`,
  }));

  const treemapNodes: TreemapNode[] = Array.from({ length: 12 }, (_, g) => ({
    id: `grp-${g}`,
    name: `Group ${g}`,
    value: 1000 + g * 150,
    color: BENCH_THEME.palette[g % BENCH_THEME.palette.length],
    children: Array.from({ length: 24 }, (_, c) => ({
      id: `leaf-${g}-${c}`,
      name: `Asset ${g}-${c}`,
      value: 15 + ((g * 31 + c * 17) % 120),
    })),
  }));

  const heatmapAxis = Array.from({ length: 40 }, (_, i) => `F${String(i).padStart(2, '0')}`);
  const heatmapCells: HeatmapCell[] = [];
  for (let y = 0; y < 40; y += 1) {
    for (let x = 0; x < 40; x += 1) {
      const val = Math.sin((x + 1) * (y + 1) * 0.21);
      heatmapCells.push({
        x,
        y,
        value: val,
        display: val.toFixed(2),
        tooltip: `F${x} vs F${y}: ${val.toFixed(3)}`,
        color: val >= 0 ? 'rgba(128, 206, 118, 0.7)' : 'rgba(235, 133, 108, 0.7)',
      });
    }
  }

  // ---- Shared DOM hosts for React render benchmarks ----
  const dataTableHost = mountHost();
  const networkHost = mountHost();
  const lineageHost = mountHost();
  const treemapHost = mountHost();
  const heatmapHost = mountHost();
  const themeHost = mountHost();
  const tooltipEl = document.createElement('div');
  document.body.appendChild(tooltipEl);

  const ThemeSubscriber = () => {
    const theme = useChartTheme();
    return createElement('span', { 'data-bg': theme.background });
  };

  let scrollTick = 0;

  return [
    // =========================================================================
    // charts:data
    // =========================================================================
    {
      id: 'charts.decimateLineData',
      category: 'charts:data',
      name: 'decimateLineData (20k pts w/ gaps)',
      run: () => decimateLineData(rawDecimateData),
      verify: (res) => {
        const out = res as NumerengLineDatum[];
        if (out.length < 1000 || out.length > 5000) throw new Error(`unexpected len ${out.length}`);
      },
    },
    {
      id: 'charts.parseMultiSeries',
      category: 'charts:data',
      name: 'parseMultiSeries (8x3k YYYY-MM-DD)',
      run: () => parseMultiSeries(multiSourceSeries, {}, 'rgba(241, 211, 155, 1)'),
      verify: (res) => {
        const out = res as ReturnType<typeof parseMultiSeries>;
        if (out.length !== 8 || out[0]?.points.length !== 3000) throw new Error('parse mismatch');
      },
    },
    {
      id: 'charts.lttb',
      category: 'charts:data',
      name: 'lttb (20k -> 600 pts)',
      run: () => lttb(lttbPoints, 600),
      verify: (res) => {
        if ((res as unknown[]).length !== 600) throw new Error('lttb count mismatch');
      },
    },
    {
      id: 'charts.transforms',
      category: 'charts:data',
      name: 'applyTimeSeriesTransforms (4x3.4k, Z90+EMA30)',
      run: () => applyTimeSeriesTransforms(transformSeries, { zScore: 90, ema: 30 }),
      verify: (res) => {
        const out = res as ReturnType<typeof applyTimeSeriesTransforms>;
        if (out.length !== 4 || (out[0]?.points.length ?? 0) < 2500)
          throw new Error('transform mismatch');
      },
    },
    {
      id: 'charts.domains',
      category: 'charts:data',
      name: 'collectDomainPoints + axis/log/dateDomain (8x3k)',
      run: () => {
        const domainPts = collectDomainPoints(parsedMulti);
        const left = axisDomain(parsedMulti, 'left', 'number');
        const right = axisDomain(parsedMulti, 'right', 'number');
        const log = logAxisDomain(parsedMulti, 'left');
        const dates = dateDomain(domainPts);
        return domainPts.length + left[1] + right[1] + log[1] + dates[1].getTime();
      },
      verify: (res) => {
        if (typeof res !== 'number' || !Number.isFinite(res)) throw new Error('invalid domain');
      },
    },
    {
      id: 'charts.buildLinePlot',
      category: 'charts:data',
      name: 'buildLinePlot (6x15k pts -> decimated)',
      run: () => buildLinePlot(makeLinePlotInput(denseLineSeries)),
      verify: (res) => {
        const plot = res as ReturnType<typeof buildLinePlot>;
        if (plot.series.length !== 6 || plot.timeTicks.length < 2)
          throw new Error('line plot invalid');
      },
    },
    {
      id: 'charts.segmentedArea',
      category: 'charts:data',
      name: 'buildSegmentedAreaSeries (10k pts)',
      run: () =>
        buildSegmentedAreaSeries({
          points: segmentedPoints,
          segments: segmentedSpec,
          interpolation: 'step-end',
        }),
      verify: (res) => {
        const out = res as ReturnType<typeof buildSegmentedAreaSeries>;
        const fill = out[0]?.areaFill;
        if (out.length !== 1 || !fill || typeof fill === 'string' || fill.stops.length < 50)
          throw new Error('segmented area invalid');
      },
    },

    // =========================================================================
    // charts:gpu
    // =========================================================================
    {
      id: 'gpu.lineGeometry.linear',
      category: 'charts:gpu',
      name: 'lineGeometry linear (6x4k pts)',
      run: () => lineGeometry(mediumPlot, false),
      verify: (res) => {
        const g = res as ReturnType<typeof lineGeometry>;
        if (g.series.length !== 6 || g.series[0]?.line.length !== 8000)
          throw new Error('linear geom mismatch');
      },
    },
    {
      id: 'gpu.lineGeometry.smooth',
      category: 'charts:gpu',
      name: 'lineGeometry smooth cubic Bezier (3x2k pts)',
      run: () => lineGeometry(smoothPlot, false),
      verify: (res) => {
        const g = res as ReturnType<typeof lineGeometry>;
        if ((g.series[0]?.line.length ?? 0) < 4000) throw new Error('smooth geom mismatch');
      },
    },
    {
      id: 'gpu.lineGeometry.gradient',
      category: 'charts:gpu',
      name: 'lineGeometry gradient area (4k pts, 64 slices)',
      run: () => lineGeometry(gradientPlot, false),
      verify: (res) => {
        const g = res as ReturnType<typeof lineGeometry>;
        if (g.series[0]?.areas.length !== 64) throw new Error('gradient slices mismatch');
      },
    },
    {
      id: 'gpu.lineDashes',
      category: 'charts:gpu',
      name: 'lineDashes (benchmark 4k pts)',
      run: () => lineDashes(mediumPlot, mediumGeom, 860, 380),
      verify: (res) => {
        const map = res as Map<string, Float32Array>;
        if (map.size !== 1) throw new Error('dashes missing');
      },
    },
    {
      id: 'gpu.lineGpuOption',
      category: 'charts:gpu',
      name: 'lineGpuOption (focus change, 6 series)',
      run: () =>
        lineGpuOption({
          theme: BENCH_THEME,
          plot: mediumPlot,
          geometry: mediumGeom,
          dashes: mediumDashes,
          insets: mediumInsets,
          plotSize: [860, 380],
          focus: focusMap,
          xBands: [
            {
              from: new Date(BASE_EPOCH + 100 * DAY_MS),
              to: new Date(BASE_EPOCH + 200 * DAY_MS),
              color: 'rgba(107, 164, 240, 1)',
            },
          ],
          thresholdY: 100,
        }),
      verify: (res) => {
        const opt = res as ReturnType<typeof lineGpuOption>;
        if ((opt.series?.length ?? 0) < 6) throw new Error('gpu option empty');
      },
    },
    {
      id: 'gpu.rectBandData.rounded',
      category: 'charts:gpu',
      name: 'rectBandData rounded (50x50 heatmap cells)',
      run: () => rectBandData(roundedRects, 800, 500),
      verify: (res) => {
        if ((res as Float32Array).length < 10_000) throw new Error('rounded band too small');
      },
    },
    {
      id: 'gpu.rectBandData.sharp',
      category: 'charts:gpu',
      name: 'rectBandData sharp (2k bars)',
      run: () => rectBandData(sharpRects, 900, 300),
      verify: (res) => {
        if ((res as Float32Array).length < 10_000) throw new Error('sharp band too small');
      },
    },
    {
      id: 'gpu.stackedModelPaths',
      category: 'charts:gpu',
      name: 'stackedModel + stackedPaths + option (12x2k)',
      run: () => {
        const m = stackedModel(stackedDates, stackedSeries, stackedColors);
        const p = stackedPaths(m);
        const opt = stackedOption({
          theme: BENCH_THEME,
          model: m,
          paths: p,
          frame: { left: 60, top: 20, right: 20, bottom: 40, width: 880, height: 340 },
          lifted: stackedSeries.map(() => false),
        });
        return (opt.series?.length ?? 0) + preStackedPaths.bands.length;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 10) throw new Error('stacked option empty');
      },
    },
    {
      id: 'gpu.marketScene',
      category: 'charts:gpu',
      name: 'marketSceneGpuOption (500 candles + 10k liq + 4 lines)',
      run: () => marketSceneGpuOption(BENCH_THEME, preMarketLayout),
      verify: (res) => {
        const opt = res as ReturnType<typeof marketSceneGpuOption>;
        if ((opt.series?.length ?? 0) < 10) throw new Error('market scene empty');
      },
    },
    {
      id: 'gpu.orderbookDepth',
      category: 'charts:gpu',
      name: 'orderbook depthSeries + view + layout + gpuOption (2k)',
      run: () => {
        const s = depthSeries(obLevels, true);
        const v = depthView(s, [true, true], { start: 20, end: 80 });
        const l = depthLayout(v, [960, 400], 12);
        return depthGpuOption({ theme: BENCH_THEME, view: v, layout: l });
      },
      verify: (res) => {
        const opt = res as ReturnType<typeof depthGpuOption>;
        if ((opt.series?.length ?? 0) < 4) throw new Error('depth option empty');
      },
    },
    {
      id: 'gpu.orderbookLiquidity',
      category: 'charts:gpu',
      name: 'orderbook liquidityGrid + colorField + 50x hover tooltip',
      run: () => {
        const g = buildLiquidityGrid(obHeatmapData);
        const field = liquidityColorField(g, 'historical', obScale);
        const stops = liquidityColorStops(BENCH_THEME, 'relative');
        let htmlLen = 0;
        for (let i = 0; i < 50; i += 1) {
          const html = snapshotTooltipHtml(g, obHeatmapData, (i * 3) % 200, (i * 7) % 100, {
            scaleMode: 'historical',
            sizeLabel: 'BTC',
            historicalScale: obScale,
          });
          htmlLen += html?.length ?? 0;
        }
        return field.z.length + stops.length + htmlLen + preLiquidityGrid.columns;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 20_000) throw new Error('liquidity bench invalid');
      },
    },
    {
      id: 'gpu.executionTape',
      category: 'charts:gpu',
      name: 'executionTape mergeTrades(20k) + depthCells(300) + ceiling',
      run: () => {
        const merged = mergeTrades(tapeTrades, 500);
        const cells = depthCells(tapeBooks, 1000, BASE_EPOCH + 300_000);
        const ceil = sizeCeiling(tapeSizes);
        return merged.length + cells.length + ceil;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 1000) throw new Error('tape bench invalid');
      },
    },
    {
      id: 'gpu.scalesAndLayout',
      category: 'charts:gpu',
      name: 'timeScaleTicks + niceValueScale + hideOverlap + lineLayout (50x)',
      run: () => {
        let acc = 0;
        const spans: LabelSpan[] = Array.from({ length: 40 }, (_, i) => ({
          center: i * 24,
          size: 46,
          priority: i % 5,
        }));
        for (let i = 0; i < 50; i += 1) {
          const ticks = timeScaleTicks([BASE_EPOCH + i * DAY_MS, BASE_EPOCH + (365 + i) * DAY_MS], {
            utc: true,
          });
          const scale = niceValueScale({ extent: [-123.45 - i, 987.65 + i] });
          const vis = spans.map(() => true);
          hideOverlappingLabels(spans, vis);
          const l = lineLayout(mediumPlot, mediumInsets, {
            width: 860 + (i % 10),
            height: 380,
            fontSize: 12,
            drawsTimeAxis: true,
            timeZone: 'utc',
            primaryNameGap: 48,
            labelMargin: 8,
          });
          acc += ticks.length + scale.ticks.length + l.xLabels.length;
        }
        return acc;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 500) throw new Error('scales bench invalid');
      },
    },
    {
      id: 'gpu.colorResolution',
      category: 'charts:gpu',
      name: 'resolveCssColor + gpuColor (2k cached lookups)',
      run: () => {
        const palette = BENCH_THEME.palette;
        let acc = 0;
        for (let i = 0; i < 2000; i += 1) {
          const c = palette[i % palette.length] as string;
          const resolved = resolveCssColor(c);
          const gc = gpuColor(resolved);
          acc += gc.alpha + gc.color.length;
        }
        return acc;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 10_000) throw new Error('color bench invalid');
      },
    },

    // =========================================================================
    // tables
    // =========================================================================
    {
      id: 'tables.sortNumeric',
      category: 'tables',
      name: 'sortRows numeric w/ nulls (10k rows)',
      run: () => sortRows(tableRows, { column: 'price', direction: 'desc' }),
      verify: (res) => {
        if ((res as unknown[]).length !== 10_000) throw new Error('sort len mismatch');
      },
    },
    {
      id: 'tables.sortString',
      category: 'tables',
      name: 'sortRows string numeric collation (10k rows)',
      run: () => sortRows(tableRows, { column: 'symbol', direction: 'asc' }),
      verify: (res) => {
        if ((res as unknown[]).length !== 10_000) throw new Error('sort len mismatch');
      },
    },
    {
      id: 'tables.columnFormat',
      category: 'tables',
      name: 'columnFormat + formatGrouped (10k rows x 8 cols)',
      run: () => {
        let total = 0;
        for (const col of tableColumnArrays) {
          const fmt = columnFormat(col, false);
          total += fmt.scale + (fmt.numeric ? 1 : 0);
        }
        for (let i = 0; i < 500; i += 1) {
          total += formatGrouped(tableRows[i]?.pnl ?? 0, 2).length;
        }
        return total;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 1000) throw new Error('columnFormat invalid');
      },
    },
    {
      id: 'tables.dataTableVirtualRerender',
      category: 'tables',
      name: 'DataTable virtualized dense sortable (10k rows, 6 renders)',
      maxBatch: 15,
      run: () => {
        let renderedRows = 0;
        for (let step = 0; step < 6; step += 1) {
          scrollTick += 1;
          renderSync(
            dataTableHost.root,
            createElement(DataTable, {
              data: tableRows,
              columns: ['id', 'symbol', 'sector', 'price', 'pnl', 'sharpe', 'volume', 'ret1d'],
              maxRows: 10_000,
              dense: true,
              rowOffset: 0,
              sortable: true,
              defaultSort: { column: 'pnl', direction: 'desc' },
              virtualize: { rowHeight: 28, overscan: 8 },
              className: scrollTick % 2 === 0 ? 'bench-a' : 'bench-b',
            }),
          );
          renderedRows += dataTableHost.container.querySelectorAll('tbody tr').length;
        }
        return renderedRows;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 50) throw new Error('DataTable did not render rows');
      },
      teardown: () => dataTableHost.destroy(),
    },

    // =========================================================================
    // ui:core
    // =========================================================================
    {
      id: 'ui.formatters',
      category: 'ui:core',
      name: 'number + date + chart formatters batch (2k values)',
      run: () => {
        let len = 0;
        for (let i = 0; i < formatNumbers.length; i += 1) {
          const v = formatNumbers[i] as number;
          len += formatCount(v).length;
          len += formatLocaleMoney(v, 2).length;
          len += formatSignedMoney(v, 2).length;
          len += formatLocalePrice(v, 1).length;
          len += formatCompact(v, { currency: 'USD' }).length;
          len += formatBytes(Math.abs(v) * 1024).length;
          len += formatYAxis(v, 'money').length;
          len += formatTooltipValue(v, 'money').length;
          len += formatNumerengValue(v, 'integer').length;
        }
        for (let i = 0; i < formatIsoStrings.length; i += 1) {
          const s = formatIsoStrings[i] as string;
          len += formatShortDateTime(s).length;
          len += formatTimestamp(s, { precision: 'second' }).length;
        }
        for (let i = 0; i < formatDayStrings.length; i += 1) {
          len += parseLocalDay(formatDayStrings[i] as string).getDate();
        }
        return len;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 50_000) throw new Error('formatters invalid');
      },
    },
    {
      id: 'ui.cn',
      category: 'ui:core',
      name: 'cn() class join (10k calls)',
      run: () => {
        let len = 0;
        for (let i = 0; i < 10_000; i += 1) {
          len += cn(
            'data-table-cell',
            i % 2 === 0 && 'tabular-nums',
            false,
            undefined,
            i % 3 === 0 ? 'text-muted-foreground' : 'text-foreground',
            null,
            'whitespace-nowrap',
          ).length;
        }
        return len;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 100_000) throw new Error('cn invalid');
      },
    },
    {
      id: 'ui.lineHoverHits',
      category: 'ui:core',
      name: 'lineHoverHits binary search (6x4k pts, 500 pointer moves)',
      run: () => {
        const [start, end] = mediumPlot.xExtent ?? [BASE_EPOCH, BASE_EPOCH + 1];
        let count = 0;
        for (let i = 0; i < 500; i += 1) {
          const t = start + ((end - start) * i) / 500;
          count += lineHoverHits(mediumPlot, t).length;
        }
        return count;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 500) throw new Error('hover hits invalid');
      },
    },
    {
      id: 'ui.gpuTooltipMove',
      category: 'ui:core',
      name: 'showGpuTooltip DOM pointer moves (500 moves)',
      run: () => {
        for (let i = 0; i < 500; i += 1) {
          const bucket = Math.floor(i / 5);
          showGpuTooltip(
            tooltipEl,
            `<strong>Day ${bucket}</strong><br/>PnL: $12,345.67`,
            [100 + i, 200 + (i % 40)],
            [960, 540],
          );
        }
        return tooltipEl.style.transform.length;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 10) throw new Error('tooltip invalid');
      },
      teardown: () => tooltipEl.remove(),
    },
    {
      id: 'ui.useChartThemeMount',
      category: 'ui:core',
      name: 'useChartTheme x24 mounted charts',
      maxBatch: 80,
      run: () => {
        renderSync(
          themeHost.root,
          createElement(
            'div',
            null,
            Array.from({ length: 24 }, (_, i) => createElement(ThemeSubscriber, { key: i })),
          ),
        );
        const count = themeHost.container.querySelectorAll('span').length;
        renderSync(themeHost.root, null);
        return count;
      },
      verify: (res) => {
        if (res !== 24) throw new Error('theme mount mismatch');
      },
      teardown: () => themeHost.destroy(),
    },
    {
      id: 'ui.networkGraph',
      category: 'ui:core',
      name: 'NetworkGraph force layout + render (180 nodes, 450 links)',
      maxBatch: 6,
      run: () => {
        const freshNodes = networkNodes.slice();
        renderSync(
          networkHost.root,
          createElement(NetworkGraph, {
            nodes: freshNodes,
            links: networkLinks,
            label: 'Design space',
            selectedId: 'n12',
            onSelect: () => {},
          }),
        );
        return networkHost.container.querySelectorAll('.numereng-network-node').length;
      },
      verify: (res) => {
        if (res !== 180) throw new Error(`network nodes mismatch: ${String(res)}`);
      },
      teardown: () => networkHost.destroy(),
    },
    {
      id: 'ui.lineageGraph',
      category: 'ui:core',
      name: 'LineageGraph layout + render (400 nodes)',
      maxBatch: 30,
      run: () => {
        const freshItems = lineageItems.slice();
        renderSync(
          lineageHost.root,
          createElement(LineageGraph, {
            items: freshItems,
            label: 'Versions',
            selectedId: 'v320',
            onSelect: () => {},
          }),
        );
        return lineageHost.container.querySelectorAll('.numereng-lineage-node').length;
      },
      verify: (res) => {
        if (res !== 400) throw new Error(`lineage nodes mismatch: ${String(res)}`);
      },
      teardown: () => lineageHost.destroy(),
    },
    {
      id: 'ui.treemap',
      category: 'ui:core',
      name: 'Treemap squarify + render (300 nodes)',
      maxBatch: 30,
      run: () => {
        const freshNodes = treemapNodes.slice();
        renderSync(
          treemapHost.root,
          createElement(Treemap, {
            nodes: freshNodes,
            ariaLabel: 'Lake size',
            height: 540,
          }),
        );
        return treemapHost.container.querySelectorAll('[data-tile]').length;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 100)
          throw new Error(`treemap tiles mismatch: ${String(res)}`);
      },
      teardown: () => treemapHost.destroy(),
    },
    {
      id: 'ui.heatmap',
      category: 'ui:core',
      name: 'Heatmap layout + gpuOption + render (40x40 = 1600 cells)',
      maxBatch: 15,
      run: () => {
        const freshCells = heatmapCells.slice();
        renderSync(
          heatmapHost.root,
          createElement(Heatmap, {
            xLabels: heatmapAxis,
            yLabels: heatmapAxis,
            cells: freshCells,
            ariaLabel: 'Correlation',
            height: 540,
          }),
        );
        return heatmapHost.container.querySelectorAll('.numereng-gpu-overlay span').length;
      },
      verify: (res) => {
        if (typeof res !== 'number' || res < 1000)
          throw new Error(`heatmap spans mismatch: ${String(res)}`);
      },
      teardown: () => heatmapHost.destroy(),
    },
  ];
}

// --------------------------------------------------------------------------- #
// Timing engine
// --------------------------------------------------------------------------- #

let sink: unknown = null;

function quantile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = pos - lo;
  return (sorted[lo] ?? 0) * (1 - frac) + (sorted[hi] ?? 0) * frac;
}

function measureBenchmark(spec: BenchmarkSpec, quick: boolean): BenchmarkMeasurement {
  const first = spec.run();
  sink = first;
  spec.verify?.(first);

  const warmupTargetMs = quick ? 25 : 65;
  const sampleTargetMs = quick ? 15 : 35;
  const sampleCount = quick ? 5 : 11;
  const maxBatch = spec.maxBatch ?? 50_000;

  // Warmup: let V8 tier up to TurboFan and collect initial speed estimate.
  let warmIters = 0;
  const warmStart = performance.now();
  while (warmIters < 3 || performance.now() - warmStart < warmupTargetMs) {
    sink = spec.run();
    warmIters += 1;
    if (warmIters >= 500 && performance.now() - warmStart >= warmupTargetMs) break;
  }
  const warmElapsed = Math.max(0.001, performance.now() - warmStart);
  const estMs = warmElapsed / warmIters;

  // Calibrate batch size so each sample exceeds timer jitter without running too long.
  const batchSize = Math.max(1, Math.min(maxBatch, Math.round(sampleTargetMs / estMs)));

  const maybeGc = (globalThis as { gc?: () => void }).gc;
  maybeGc?.();

  const perIterMs: number[] = [];
  for (let sample = 0; sample < sampleCount; sample += 1) {
    const start = performance.now();
    for (let i = 0; i < batchSize; i += 1) {
      sink = spec.run();
    }
    const elapsed = performance.now() - start;
    perIterMs.push(elapsed / batchSize);
  }

  perIterMs.sort((a, b) => a - b);
  const medianMs = quantile(perIterMs, 0.5);
  const p95Ms = quantile(perIterMs, 0.95);
  const minMs = perIterMs[0] ?? 0;
  const absDevs = perIterMs.map((v) => Math.abs(v - medianMs)).sort((a, b) => a - b);
  const mad = quantile(absDevs, 0.5);
  const madPct = medianMs > 0 ? (mad / medianMs) * 100 : 0;

  return {
    id: spec.id,
    category: spec.category,
    name: spec.name,
    medianMs: Number(medianMs.toFixed(4)),
    p95Ms: Number(p95Ms.toFixed(4)),
    minMs: Number(minMs.toFixed(4)),
    madPct: Number(madPct.toFixed(1)),
    opsPerSec: medianMs > 0 ? Number((1000 / medianMs).toFixed(1)) : 0,
    batchSize,
    samples: sampleCount,
  };
}

export async function runBenchmarks(options: BenchmarkOptions = {}): Promise<BenchmarkReport> {
  const quick = Boolean(options.quick);
  const specs = await buildBenchmarks();
  const selected = options.filter
    ? specs.filter(
        (spec) =>
          options.filter?.test(spec.id) ||
          options.filter?.test(spec.category) ||
          options.filter?.test(spec.name),
      )
    : specs;

  const results: Record<string, BenchmarkMeasurement> = {};
  const categoryTotalsMs: Record<string, number> = {};
  let logSum = 0;
  let totalMedianMs = 0;

  for (const spec of selected) {
    const measurement = measureBenchmark(spec, quick);
    results[spec.id] = measurement;
    categoryTotalsMs[spec.category] = Number(
      ((categoryTotalsMs[spec.category] ?? 0) + measurement.medianMs).toFixed(3),
    );
    totalMedianMs += measurement.medianMs;
    logSum += Math.log(Math.max(measurement.medianMs, 0.0001));
  }

  for (const spec of specs) spec.teardown?.();

  // Keep anti-DCE sink observable.
  if (sink === Symbol.for('never')) console.log(sink);

  const count = Object.keys(results).length;
  const scoreGeomMeanMs = count > 0 ? Number(Math.exp(logSum / count).toFixed(4)) : 0;

  return {
    timestamp: new Date().toISOString(),
    nodeVersion: process.version,
    nodeEnv: process.env.NODE_ENV ?? 'unset',
    mode: quick ? 'quick' : 'standard',
    scoreGeomMeanMs,
    totalMedianMs: Number(totalMedianMs.toFixed(3)),
    categoryTotalsMs,
    results,
  };
}

// --------------------------------------------------------------------------- #
// Formatting & CLI
// --------------------------------------------------------------------------- #

function formatMs(ms: number): string {
  if (ms >= 100) return `${ms.toFixed(1)}ms`;
  if (ms >= 1) return `${ms.toFixed(2)}ms`;
  return `${(ms * 1000).toFixed(1)}µs`;
}

function padRight(text: string, width: number): string {
  return text.length >= width ? text : text + ' '.repeat(width - text.length);
}

function padLeft(text: string, width: number): string {
  return text.length >= width ? text : ' '.repeat(width - text.length) + text;
}

function printReport(report: BenchmarkReport, baseline?: BenchmarkReport): void {
  console.log(
    `\nnumereng-ui benchmark (${report.mode}, NODE_ENV=${report.nodeEnv}, Node ${report.nodeVersion})`,
  );
  console.log('='.repeat(baseline ? 108 : 88));

  const header = baseline
    ? `${padRight('Benchmark', 48)} ${padLeft('Base', 10)} ${padLeft('Now', 10)} ${padLeft('Speedup', 9)} ${padLeft('Delta', 9)} ${padLeft('±MAD', 7)}`
    : `${padRight('Benchmark', 48)} ${padLeft('Median', 10)} ${padLeft('p95', 10)} ${padLeft('ops/s', 10)} ${padLeft('±MAD', 7)}`;
  console.log(header);
  console.log('-'.repeat(baseline ? 108 : 88));

  const categories: BenchmarkCategory[] = ['charts:data', 'charts:gpu', 'tables', 'ui:core'];
  for (const category of categories) {
    const rows = Object.values(report.results).filter((r) => r.category === category);
    if (rows.length === 0) continue;
    console.log(`\n[${category}]`);
    for (const row of rows) {
      const label = row.name.length > 47 ? `${row.name.slice(0, 44)}...` : row.name;
      const base = baseline?.results[row.id];
      if (baseline) {
        if (base) {
          const speedup = base.medianMs / Math.max(row.medianMs, 0.0001);
          const pct = ((row.medianMs - base.medianMs) / Math.max(base.medianMs, 0.0001)) * 100;
          const marker = speedup >= 1.05 ? '+' : speedup <= 0.95 ? '!' : ' ';
          console.log(
            `${marker}${padRight(label, 47)} ${padLeft(formatMs(base.medianMs), 10)} ${padLeft(formatMs(row.medianMs), 10)} ${padLeft(`${speedup.toFixed(2)}x`, 9)} ${padLeft(`${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`, 9)} ${padLeft(`${row.madPct.toFixed(1)}%`, 7)}`,
          );
        } else {
          console.log(
            ` ${padRight(label, 47)} ${padLeft('-', 10)} ${padLeft(formatMs(row.medianMs), 10)} ${padLeft('-', 9)} ${padLeft('new', 9)} ${padLeft(`${row.madPct.toFixed(1)}%`, 7)}`,
          );
        }
      } else {
        console.log(
          `${padRight(label, 48)} ${padLeft(formatMs(row.medianMs), 10)} ${padLeft(formatMs(row.p95Ms), 10)} ${padLeft(String(row.opsPerSec), 10)} ${padLeft(`${row.madPct.toFixed(1)}%`, 7)}`,
        );
      }
    }
  }

  console.log(`\n${'='.repeat(baseline ? 108 : 88)}`);
  if (baseline) {
    // Compare geometric mean over shared benchmarks so filtered or expanded runs stay apples-to-apples.
    const sharedIds = Object.keys(report.results).filter((id) => id in baseline.results);
    let baseLog = 0;
    let curLog = 0;
    let baseTotal = 0;
    let curTotal = 0;
    for (const id of sharedIds) {
      const b = baseline.results[id] as BenchmarkMeasurement;
      const c = report.results[id] as BenchmarkMeasurement;
      baseLog += Math.log(Math.max(b.medianMs, 0.0001));
      curLog += Math.log(Math.max(c.medianMs, 0.0001));
      baseTotal += b.medianMs;
      curTotal += c.medianMs;
    }
    const baseGm = sharedIds.length > 0 ? Math.exp(baseLog / sharedIds.length) : 0;
    const curGm = sharedIds.length > 0 ? Math.exp(curLog / sharedIds.length) : 0;
    const gmSpeedup = curGm > 0 ? baseGm / curGm : 0;
    const totalSpeedup = curTotal > 0 ? baseTotal / curTotal : 0;
    console.log(
      `Geom Mean (${sharedIds.length} shared): ${formatMs(baseGm)} -> ${formatMs(curGm)} (${gmSpeedup.toFixed(2)}x) | Total: ${formatMs(baseTotal)} -> ${formatMs(curTotal)} (${totalSpeedup.toFixed(2)}x)`,
    );
  } else {
    console.log(
      `Geom Mean: ${formatMs(report.scoreGeomMeanMs)} | Total median: ${formatMs(report.totalMedianMs)}`,
    );
  }
  console.log(
    `Category totals: ${Object.entries(report.categoryTotalsMs)
      .map(([k, v]) => `${k}=${formatMs(v)}`)
      .join('  ')}\n`,
  );
}

function parseCliArgs(argv: readonly string[]): BenchmarkOptions {
  const options: BenchmarkOptions = {};
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (!arg || arg === '--') continue;
    if (arg === '--quick') options.quick = true;
    else if (arg === '--json') options.json = true;
    else if (arg === '--filter' && argv[i + 1]) {
      options.filter = new RegExp(argv[i + 1] as string, 'i');
      i += 1;
    } else if (arg === '--save' && argv[i + 1]) {
      options.savePath = argv[i + 1];
      i += 1;
    } else if (arg === '--compare' && argv[i + 1]) {
      options.comparePath = argv[i + 1];
      i += 1;
    }
  }
  return options;
}

export async function runCli(argv: readonly string[]): Promise<BenchmarkReport> {
  const options = parseCliArgs(argv);
  const report = await runBenchmarks(options);
  if (options.savePath) {
    writeFileSync(options.savePath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
  }
  const baseline = options.comparePath
    ? (JSON.parse(readFileSync(options.comparePath, 'utf8')) as BenchmarkReport)
    : undefined;
  if (options.json) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    printReport(report, baseline);
  }
  return report;
}
