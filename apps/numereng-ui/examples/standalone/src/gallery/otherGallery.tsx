/**
 * Gallery entries for the Phase 2 charts: bars and grids (2A), market and profile (2B),
 * order book and execution (2C). Data is synthetic and deterministic.
 *
 * USAGE:
 *   import { OTHER_GALLERY } from './otherGallery';
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { ChartFrame } from 'numereng-ui/charts/chrome';
import { ExecutionTapeChart } from 'numereng-ui/charts/execution';
import {
  OrderbookDepthChart,
  OrderbookLiquidityChart,
  OrderbookPanel,
  type OrderbookPanelData,
} from 'numereng-ui/charts/orderbook';
import {
  CategoryBars,
  Funnel,
  Heatmap,
  type HeatmapCell,
  Histogram,
  type MarketCandle,
  MarketContextChart,
  MiniStackedBars,
  OptimizerGrid,
  type OptimizerGridSelection,
  PriceProfileChart,
  type PriceProfileChartProps,
  StackedTimeChart,
  TimelineChart,
  TransitionMatrix,
  Treemap,
} from 'numereng-ui/charts/renderers';
import { chartColor } from 'numereng-ui/charts/theme';
import { type ReactNode, useState } from 'react';

import {
  DAY_MS,
  GALLERY_START,
  MINUTE_MS,
  rng,
  syntheticBook,
  syntheticTape,
  walk,
} from './galleryData';
import type { GalleryEntry } from './lineGallery';

// --------------------------------------------------------------------------- #
// Bars and grids (2A)
// --------------------------------------------------------------------------- #

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug'];
const STACK_DATES = Array.from({ length: 90 }, (_, i) => new Date(GALLERY_START + i * DAY_MS));
const HEAT_X = ['1h', '4h', '1d', '1w', '1m'];
const HEAT_Y = ['BTC', 'ETH', 'SOL', 'DOGE', 'AVAX'];
const HEAT_CELLS: HeatmapCell[] = HEAT_Y.flatMap((_, y) =>
  HEAT_X.map((label, x) => {
    const value = Math.sin(x * 1.3 + y * 0.7) * 0.08;
    return {
      x,
      y,
      value,
      display: `${(value * 100).toFixed(1)}%`,
      tooltip: `${HEAT_Y[y]} ${label}: ${(value * 100).toFixed(2)}%`,
      color: value >= 0 ? chartColor('positive') : chartColor('negative'),
      selected: x === 2 && y === 1,
    };
  }),
);
const REGIMES = ['Bull', 'Range', 'Bear'];
const MATRIX = [
  [
    { count: 80, probability: 0.8 },
    { count: 15, probability: 0.15 },
    { count: 5, probability: 0.05 },
  ],
  [
    { count: 20, probability: 0.2 },
    { count: 60, probability: 0.6 },
    { count: 20, probability: 0.2 },
  ],
  [
    { count: 4, probability: 0.04 },
    { count: 26, probability: 0.26 },
    { count: 70, probability: 0.7 },
  ],
];

const OPT_DIMENSIONS = [
  { key: 'lookback', label: 'Lookback', format: 'number' as const, values: [10, 20, 40, 80] },
  { key: 'threshold', label: 'Threshold', format: 'bps' as const, values: [5, 10, 20, 40] },
];
const OPT_METRICS = [
  { key: 'sharpe', label: 'Sharpe', format: 'number' as const, higherIsBetter: true },
  { key: 'drawdown', label: 'Max drawdown', format: 'percent' as const, higherIsBetter: false },
];
const OPT_ROWS =
  OPT_DIMENSIONS[0]?.values.flatMap((lookback, i) =>
    (OPT_DIMENSIONS[1]?.values ?? []).map((threshold, j) => ({
      id: `r-${lookback}-${threshold}`,
      rank: i * 4 + j + 1,
      ...(i === 1 && j === 1 ? { isControl: true } : {}),
      values: {
        lookback,
        threshold,
        sharpe: Math.round((1.4 - Math.abs(i - 1.5) * 0.4 - Math.abs(j - 1) * 0.3) * 100) / 100,
        drawdown: -0.1 - i * 0.02 - j * 0.015,
      },
    })),
  ) ?? [];

function Optimizer() {
  const [selection, setSelection] = useState<OptimizerGridSelection>({
    xKey: 'lookback',
    yKey: 'threshold',
    metricKey: 'sharpe',
    rowId: 'r-20-10',
  });
  return (
    <OptimizerGrid
      dimensions={OPT_DIMENSIONS}
      metrics={OPT_METRICS}
      rows={OPT_ROWS}
      selection={selection}
      onChange={setSelection}
    />
  );
}

// --------------------------------------------------------------------------- #
// Market and profile (2B)
// --------------------------------------------------------------------------- #

const SESSION_OPEN = Date.UTC(2026, 9, 5, 0);
const SESSION_CLOSE = SESSION_OPEN + 24 * 60 * MINUTE_MS;
const SESSION_PRICES = walk(3, 24 * 12, 62_000, 0.004);
const SESSION_POINTS = SESSION_PRICES.map(
  (price, i) => [SESSION_OPEN + i * 5 * MINUTE_MS, price] as const,
);
const PROFILE_ROWS = (() => {
  const counts = new Map<number, number>();
  for (const price of SESSION_PRICES) {
    const row = Math.round(price / 100) * 100;
    counts.set(row, (counts.get(row) ?? 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => a[0] - b[0]);
})();
const PROFILE_PRICES = PROFILE_ROWS.map(([price]) => price);
const VALUE_BAND = [
  PROFILE_PRICES[Math.floor(PROFILE_PRICES.length * 0.3)] ?? 0,
  PROFILE_PRICES[Math.floor(PROFILE_PRICES.length * 0.7)] ?? 0,
] as const;
const CANDLES: MarketCandle[] = (() => {
  const out: MarketCandle[] = [];
  for (let i = 0; i < SESSION_PRICES.length; i += 6) {
    const slice = SESSION_PRICES.slice(i, i + 6);
    const time = SESSION_OPEN + i * 5 * MINUTE_MS;
    out.push({
      time,
      open: slice[0] ?? 0,
      close: slice.at(-1) ?? 0,
      high: Math.max(...slice),
      low: Math.min(...slice),
      volume: 100 + ((i * 37) % 80),
      availableTime: time + 30 * MINUTE_MS,
      duration: 30 * MINUTE_MS,
    });
  }
  return out;
})();
const PRICE_PROPS: PriceProfileChartProps = {
  ariaLabel: 'Session price and profile',
  title: 'BTC session',
  xDomain: [SESSION_OPEN, SESSION_CLOSE],
  price: { key: 'close', label: 'Close', points: SESSION_POINTS },
  candles: CANDLES,
  levels: [
    {
      key: 'vwap',
      label: 'VWAP',
      color: chartColor(3),
      style: 'dashed',
      legend: true,
      points: SESSION_POINTS.map(([time], i) => [time, 62_000 + i * 2] as const),
    },
  ],
  markers: [
    {
      key: 'entry',
      time: SESSION_OPEN + 6 * 60 * MINUTE_MS,
      value: SESSION_PRICES[72] ?? 62_000,
      label: 'Entry',
      color: chartColor('positive'),
      role: 'entry',
      side: 'buy',
    },
  ],
  profiles: [
    {
      key: 'session',
      label: 'Session profile',
      color: chartColor(2),
      rows: PROFILE_ROWS,
      rowSize: 100,
      band: VALUE_BAND,
    },
  ],
  timeZone: 'utc',
};
const study = (seed: number, scale: number) =>
  walk(seed, 24 * 12, 100, 0.05).map(
    (value, i) => [SESSION_OPEN + i * 5 * MINUTE_MS, (value - 100) * scale] as const,
  );

// --------------------------------------------------------------------------- #
// Order book and execution (2C)
// --------------------------------------------------------------------------- #

const BOOK = syntheticBook('time');
const CANDLE_BOOK = syntheticBook('candles');
const TAPE = syntheticTape();
const PANEL_DATA: OrderbookPanelData = {
  ...BOOK.data,
  first: BOOK.data.snapshots[0]?.timestamp ?? null,
  last: BOOK.data.snapshots.at(-1)?.timestamp ?? null,
  start: BOOK.data.snapshots[0]?.timestamp ?? null,
  end: BOOK.data.snapshots.at(-1)?.timestamp ?? null,
  snapshot_count: BOOK.data.snapshots.length,
};

function Liquidity({ candles }: { candles: boolean }) {
  const book = candles ? CANDLE_BOOK : BOOK;
  const [selected, setSelected] = useState(90);
  const chart = (
    <OrderbookLiquidityChart
      data={book.data}
      selectedIndex={selected}
      onSelect={setSelected}
      {...(book.candles ? { candles: book.candles } : {})}
      ariaLabel="BTCUSDT"
    />
  );
  return (
    <ChartFrame title={candles ? 'Liquidity, 1s candles' : 'Liquidity'}>
      {candles ? <div style={{ height: 420 }}>{chart}</div> : chart}
    </ChartFrame>
  );
}

function Panel() {
  const [selected, setSelected] = useState(90);
  const [depthMode, setDepthMode] = useState<'cumulative' | 'band'>('cumulative');
  const noop = () => undefined;
  return (
    <OrderbookPanel
      title="Order book"
      controls={{
        start: PANEL_DATA.start,
        hours: 24,
        bandPercent: 2,
        onStartChange: noop,
        onHoursChange: noop,
        onBandPercentChange: noop,
      }}
      heatmap={{ data: PANEL_DATA, loading: false, error: null }}
      depth={{ data: BOOK.levels, loading: false, error: null }}
      historical={{ data: BOOK.historical, loading: false, error: null }}
      selectedIndex={selected}
      onSelect={setSelected}
      depthMode={depthMode}
      onDepthModeChange={setDepthMode}
    />
  );
}

function framed(title: string, chart: ReactNode): ReactNode {
  return <ChartFrame title={title}>{chart}</ChartFrame>;
}

// --------------------------------------------------------------------------- #
// Entries
// --------------------------------------------------------------------------- #

export const OTHER_GALLERY: readonly GalleryEntry[] = [
  {
    id: 'category-bars',
    title: 'CategoryBars',
    phase: '2A',
    render: () =>
      framed(
        'Monthly PnL',
        <CategoryBars
          categories={MONTHS}
          series={[
            { name: 'Strategy', values: MONTHS.map((_, i) => Math.round(Math.sin(i) * 120)) },
            { name: 'Control', values: MONTHS.map((_, i) => (i === 3 ? null : 40 - i * 9)) },
          ]}
          unit=" bps"
          height={280}
        />,
      ),
  },
  {
    id: 'histogram',
    title: 'Histogram (axes)',
    phase: '2A',
    render: () => {
      const random = rng(83);
      const values = Array.from({ length: 21 }, (_, i) =>
        Math.round(80 * Math.exp(-((i - 10) ** 2) / 18) + random() * 6),
      );
      return framed(
        'Return distribution',
        <Histogram
          values={values}
          labels={values.map((_, i) => `${(i - 10) * 0.5}%`)}
          height={240}
          axes
        />,
      );
    },
  },
  {
    id: 'mini-stacked-bars',
    title: 'MiniStackedBars',
    phase: '2A',
    render: () =>
      framed(
        'Fills by venue',
        <MiniStackedBars
          labels={MONTHS}
          series={[
            { key: 'a', label: 'Binance', values: MONTHS.map((_, i) => 10 + i * 2) },
            { key: 'b', label: 'Bybit', values: MONTHS.map((_, i) => 8 + ((i * 5) % 7)) },
            { key: 'c', label: 'OKX', values: MONTHS.map((_, i) => 4 + (i % 3)) },
          ]}
          ariaLabel="Fills by venue"
          height={120}
        />,
      ),
  },
  {
    id: 'stacked-time-chart',
    title: 'StackedTimeChart',
    phase: '2A',
    render: () =>
      framed(
        'Exposure by asset',
        <StackedTimeChart
          dates={STACK_DATES}
          ariaLabel="Exposure by asset"
          series={[
            {
              key: 'btc',
              label: 'BTC',
              kind: 'area',
              stack: 'gross',
              values: STACK_DATES.map((_, i) => 0.4 + 0.1 * Math.sin(i / 8)),
            },
            {
              key: 'eth',
              label: 'ETH',
              kind: 'area',
              stack: 'gross',
              values: STACK_DATES.map((_, i) => 0.25 + 0.05 * Math.cos(i / 6)),
            },
            {
              key: 'trades',
              label: 'Trades',
              kind: 'bar',
              values: STACK_DATES.map((_, i) => (i % 9 === 0 ? 0.2 : null)),
            },
            {
              key: 'net',
              label: 'Net',
              kind: 'line',
              step: true,
              values: STACK_DATES.map((_, i) => 0.3 + 0.2 * Math.sin(i / 15)),
            },
          ]}
          yFormat={(value) => `${Math.round(value * 100)}%`}
          markers={[{ date: new Date(GALLERY_START + 30 * DAY_MS), label: 'Rebalance' }]}
          selected={new Date(GALLERY_START + 60 * DAY_MS)}
          height={300}
        />,
      ),
  },
  {
    id: 'heatmap',
    title: 'Heatmap',
    phase: '2A',
    render: () =>
      framed(
        'Returns by horizon',
        <Heatmap
          xLabels={HEAT_X}
          yLabels={HEAT_Y}
          cells={HEAT_CELLS}
          ariaLabel="Returns"
          height={260}
          showCellLabels
        />,
      ),
  },
  {
    id: 'transition-matrix',
    title: 'TransitionMatrix',
    phase: '2A',
    render: () =>
      framed(
        'Regime transitions',
        <TransitionMatrix regimes={REGIMES} matrix={MATRIX} height={240} />,
      ),
  },
  {
    id: 'optimizer-grid',
    title: 'OptimizerGrid',
    phase: '2A',
    render: () => <Optimizer />,
  },
  {
    id: 'treemap',
    title: 'Treemap',
    phase: '2A',
    render: () =>
      framed(
        'Allocation',
        <Treemap
          ariaLabel="Allocation"
          height={300}
          formatValue={(value) => `${value.toFixed(0)}%`}
          nodes={[
            {
              id: 'crypto',
              name: 'Crypto',
              value: 60,
              color: chartColor(1),
              children: [
                { id: 'btc', name: 'BTC', value: 35 },
                { id: 'eth', name: 'ETH', value: 18 },
                { id: 'sol', name: 'SOL', value: 7 },
              ],
            },
            { id: 'cash', name: 'Cash', value: 25, color: chartColor(2) },
            { id: 'hedge', name: 'Hedges', value: 15, color: chartColor(3), detail: 'Perp shorts' },
          ]}
        />,
      ),
  },
  {
    id: 'funnel',
    title: 'Funnel',
    phase: '2A',
    render: () =>
      framed(
        'Signal funnel',
        <Funnel
          ariaLabel="Signal funnel"
          selected="filled"
          stages={[
            { id: 'raw', label: 'Raw signals', count: 1200 },
            {
              id: 'eligible',
              label: 'Eligible',
              count: 640,
              detail: [{ label: 'Liquidity', value: 400 }],
            },
            { id: 'sent', label: 'Orders sent', count: 310 },
            { id: 'filled', label: 'Filled', count: 240 },
          ]}
        />,
      ),
  },
  {
    id: 'price-profile',
    title: 'PriceProfileChart',
    phase: '2B',
    render: () => <PriceProfileChart {...PRICE_PROPS} />,
  },
  {
    id: 'market-context',
    title: 'MarketContextChart',
    phase: '2B',
    render: () => (
      <MarketContextChart
        price={{ ...PRICE_PROPS, title: 'Market context' }}
        delta={[{ key: 'delta', label: 'Delta', points: study(101, 40) }]}
        cumulative={[{ key: 'cvd', label: 'CVD', points: study(103, 200) }]}
        interest={[{ key: 'oi', label: 'Open interest', points: study(107, 10) }]}
        heatmap={{
          label: 'Liquidity',
          cells: Array.from(
            { length: 24 * 12 },
            (_, i) =>
              [
                SESSION_OPEN + i * 5 * MINUTE_MS,
                Math.round((SESSION_PRICES[i] ?? 62_000) / 100) * 100,
                ((i * 13) % 17) + 1,
              ] as const,
          ),
          price_step: 100,
          duration: 5 * MINUTE_MS,
          status: 'ok',
          sources: ['binance'],
        }}
        cumulativeLabel="CVD"
        deltaUnit="BTC"
        interestUnit="BTC"
      />
    ),
  },
  {
    id: 'timeline',
    title: 'TimelineChart',
    phase: '2B',
    render: () =>
      framed(
        'Job timeline',
        <TimelineChart
          ariaLabel="Job timeline"
          selected="fit"
          rows={[
            { id: 'load', label: 'Load', start: GALLERY_START, end: GALLERY_START + 40_000 },
            {
              id: 'fit',
              label: 'Fit',
              start: GALLERY_START + 40_000,
              end: GALLERY_START + 160_000,
              color: chartColor(2),
            },
            {
              id: 'score',
              label: 'Score',
              start: GALLERY_START + 160_000,
              end: GALLERY_START + 190_000,
              detail: 'GPU',
            },
            {
              id: 'tick',
              label: 'Publish',
              start: GALLERY_START + 200_000,
              end: GALLERY_START + 200_000,
            },
          ]}
        />,
      ),
  },
  {
    id: 'orderbook-liquidity',
    title: 'OrderbookLiquidityChart (time)',
    phase: '2C',
    render: () => <Liquidity candles={false} />,
  },
  {
    id: 'orderbook-liquidity-candles',
    title: 'OrderbookLiquidityChart (1s candles)',
    phase: '2C',
    render: () => <Liquidity candles />,
  },
  {
    id: 'orderbook-depth',
    title: 'OrderbookDepthChart',
    phase: '2C',
    render: () =>
      framed(
        'Depth',
        <div style={{ height: 320 }}>
          <OrderbookDepthChart
            levels={BOOK.levels}
            midprice={BOOK.data.snapshots.at(-1)?.midprice ?? 62_000}
            cumulative
          />
        </div>,
      ),
  },
  {
    id: 'orderbook-panel',
    title: 'OrderbookPanel',
    phase: '2C',
    render: () => <Panel />,
  },
  {
    id: 'execution-tape',
    title: 'ExecutionTapeChart',
    phase: '2C',
    render: () => (
      <ExecutionTapeChart
        title="Execution tape"
        {...TAPE}
        arrivalPrice={TAPE.quotes[0]?.ask ?? null}
        averagePrice={TAPE.fills[1]?.price ?? null}
      />
    ),
  },
];
