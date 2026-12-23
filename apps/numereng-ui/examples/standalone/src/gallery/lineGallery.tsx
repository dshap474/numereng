/**
 * Gallery entries for the line family: LineChart variants (benchmarks, areas, bands,
 * marks, axes, log, step, smooth, inverse, UTC), TimeSeriesPlot, MultiSeriesTimeChart,
 * PortfolioDrawdownChart, linked and unlinked MultiPaneTimeSeriesChart, and Sparkline.
 *
 * USAGE:
 *   import { LINE_GALLERY } from './lineGallery';
 *   LINE_GALLERY.map((entry) => <Card key={entry.id}>{entry.render()}</Card>);
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { LineChart, type NumerengLineSeries, type NumerengXBand } from 'numereng-ui/charts';
import {
  ChartFrame,
  ChartLegend,
  ChartNote,
  MultiPaneTimeSeriesChart,
} from 'numereng-ui/charts/chrome';
import {
  type MultiSeriesOverlay,
  type MultiSeriesSourceSeries,
  MultiSeriesTimeChart,
  PortfolioDrawdownChart,
  Sparkline,
  TimeSeriesPlot,
} from 'numereng-ui/charts/renderers';
import { chartColor } from 'numereng-ui/charts/theme';
import { type ReactNode, useState } from 'react';

import { DAY_MS, dailyPoints, GALLERY_START, MINUTE_MS, rng, toReturns, walk } from './galleryData';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface GalleryEntry {
  id: string;
  title: string;
  /** Port phase that owns the chart: 1 line family, 2A bars/grids, 2B market, 2C orderbook. */
  phase: '1' | '2A' | '2B' | '2C';
  render: () => ReactNode;
  /** The screenshot script also captures a hover state at this plot fraction. */
  hover?: readonly [number, number];
}

// --------------------------------------------------------------------------- #
// Data
// --------------------------------------------------------------------------- #

const STRATEGY = walk(7, 240, 100, 0.03);
const CONTROL = walk(11, 240, 100, 0.03);
const HEDGE = walk(23, 240, 100, 0.025);
const BTC = walk(5, 240, 42_000, 0.04);

const BASIC: NumerengLineSeries[] = [
  { key: 'strategy', label: 'Strategy', points: dailyPoints(STRATEGY), valueFormat: 'number' },
  { key: 'control', label: 'Control', points: dailyPoints(CONTROL), valueFormat: 'number' },
  { key: 'hedge', label: 'Hedge', points: dailyPoints(HEDGE), valueFormat: 'number' },
  { key: 'btc', label: 'BTC', points: dailyPoints(BTC), isBenchmark: true },
];

const RETURNS = toReturns(walk(13, 240, 100, 0.035));
const BANDS: NumerengXBand[] = [
  {
    from: new Date(GALLERY_START + 60 * DAY_MS),
    to: new Date(GALLERY_START + 90 * DAY_MS),
    color: chartColor('positive'),
  },
  {
    from: new Date(GALLERY_START + 170 * DAY_MS),
    to: new Date(GALLERY_START + 200 * DAY_MS),
    color: chartColor('negative'),
    opacity: 0.12,
  },
];
const MARK_INDICES = [20, 48, 95, 130, 160, 210];
const FEATURES: NumerengLineSeries[] = [
  {
    key: 'returns',
    label: 'Returns',
    points: dailyPoints(RETURNS),
    valueFormat: 'percent',
    area: true,
    areaBaseline: 'zero',
    areaColor: {
      stops: [
        { offset: 0, color: chartColor(1) },
        { offset: 1, color: chartColor(3) },
      ],
    },
    marks: MARK_INDICES.map((index, order) => ({
      date: new Date(GALLERY_START + index * DAY_MS),
      value: RETURNS[index] ?? 0,
      side: order % 2 === 0 ? ('buy' as const) : ('sell' as const),
    })),
  },
  {
    key: 'gaps',
    label: 'With gaps',
    points: dailyPoints(
      toReturns(walk(17, 240, 100, 0.02)).map((value, index) =>
        index % 60 > 50 ? null : value - 0.05,
      ),
    ),
    valueFormat: 'percent',
  },
];

const AXES: NumerengLineSeries[] = [
  { key: 'nav', label: 'NAV', points: dailyPoints(STRATEGY), valueFormat: 'currency' },
  {
    key: 'exposure',
    label: 'Exposure',
    axis: 'secondary',
    interpolation: 'step-end',
    points: dailyPoints(
      Array.from({ length: 240 }, (_, i) => [0.2, 0.5, 1, 0.75, 0][Math.floor(i / 48)] ?? 0),
    ),
    valueFormat: 'percent',
  },
  {
    key: 'positions',
    label: 'Positions',
    axis: 'tertiary',
    interpolation: 'step-end',
    points: dailyPoints(Array.from({ length: 240 }, (_, i) => 3 + (Math.floor(i / 30) % 4))),
    valueFormat: 'integer',
  },
];

const LOG: NumerengLineSeries[] = [
  {
    key: 'compound',
    label: 'Compound',
    points: dailyPoints(walk(19, 720, 10, 0.06)),
    valueFormat: 'number',
  },
  { key: 'btc', label: 'BTC', points: dailyPoints(walk(5, 720, 30_000, 0.05)), isBenchmark: true },
];

const SMOOTH: NumerengLineSeries[] = [
  {
    key: 'signal',
    label: 'Signal',
    interpolation: 'smooth',
    area: true,
    points: dailyPoints(walk(29, 40, 50, 0.08), GALLERY_START, 7 * DAY_MS),
  },
  {
    key: 'single',
    label: 'Single point',
    points: [{ date: new Date(GALLERY_START + 140 * DAY_MS), value: 55 }],
  },
];

const RANKS: NumerengLineSeries[] = [
  {
    key: 'rank',
    label: 'Rank',
    interpolation: 'step-end',
    points: dailyPoints(
      Array.from({ length: 120 }, (_, i) => 1 + ((Math.floor(i / 7) * 7 + (i % 3)) % 20)),
    ),
    valueFormat: 'integer',
  },
];

const INTRADAY_START = Date.UTC(2026, 9, 5, 0);
const INTRADAY: NumerengLineSeries[] = [
  {
    key: 'price',
    label: 'BTC',
    points: dailyPoints(walk(3, 24 * 12, 62_000, 0.004), INTRADAY_START, 5 * MINUTE_MS),
    valueFormat: 'currency',
  },
];

const DENSE: NumerengLineSeries[] = [
  {
    key: 'dense',
    label: 'Minute bars',
    points: dailyPoints(walk(31, 50_000, 100, 0.004), GALLERY_START, MINUTE_MS),
  },
  {
    key: 'dense-2',
    label: 'Minute bars 2',
    points: dailyPoints(walk(37, 50_000, 100, 0.004), GALLERY_START, MINUTE_MS),
  },
];

const MULTI_SERIES: MultiSeriesSourceSeries[] = [
  { metric: 'strategy', label: 'Strategy', values: STRATEGY },
  { metric: 'control', label: 'Control', values: CONTROL },
  { metric: 'hedge', label: 'Hedge', values: HEDGE },
].map(({ metric, label, values }) => ({
  metric,
  label,
  axis: 'left',
  points: values.map((y, i) => ({ x: new Date(GALLERY_START + i * DAY_MS), y })),
}));
const MULTI_BENCHMARK: MultiSeriesOverlay = {
  id: 'btc',
  label: 'BTC',
  points: BTC.map((value, i) => ({ date: new Date(GALLERY_START + i * DAY_MS), value })),
};

const PORTFOLIOS = [
  { metric: 'strategy', label: 'Strategy', values: STRATEGY },
  { metric: 'control', label: 'Control', values: CONTROL },
  { metric: 'btc', label: 'BTC', values: BTC.map((value) => value / 420), isBenchmark: true },
].map(({ metric, label, values, isBenchmark }) => ({
  metric,
  label,
  axis: 'left' as const,
  ...(isBenchmark ? { isBenchmark } : {}),
  points: values.map((y, i) => ({ x: new Date(GALLERY_START + i * DAY_MS), y })),
}));

// --------------------------------------------------------------------------- #
// Composite entries
// --------------------------------------------------------------------------- #

const PANE_DOMAIN: readonly [Date, Date] = [
  new Date(GALLERY_START),
  new Date(GALLERY_START + 239 * DAY_MS),
];
const OSCILLATOR = dailyPoints(
  Array.from({ length: 240 }, (_, i) => 50 + 30 * Math.sin(i / 9) + 10 * Math.sin(i / 3)),
);
const VOLUME = dailyPoints(walk(53, 240, 1000, 0.3));

function nearest(points: readonly { date: Date; value: number | null }[], date: Date) {
  const index = Math.round((date.getTime() - GALLERY_START) / DAY_MS);
  return points[Math.max(0, Math.min(points.length - 1, index))];
}

function LinkedPanes({ shellTooltip }: { shellTooltip: boolean }) {
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const [emphasized, setEmphasized] = useState<string | null>(null);
  const price = BASIC.slice(0, 2);
  const row = (label: string, points: typeof OSCILLATOR, format: (v: number) => string) =>
    shellTooltip
      ? {
          tooltip: (date: Date) => {
            const point = nearest(points, date);
            return point?.value == null
              ? null
              : { date: point.date, items: [{ label, value: format(point.value) }] };
          },
        }
      : {};
  return (
    <MultiPaneTimeSeriesChart
      title={shellTooltip ? 'Linked panes, shell tooltip' : 'Linked panes, pane tooltips'}
      linked
      xDomain={PANE_DOMAIN}
      legend={
        <ChartLegend
          series={price}
          hiddenSeries={hidden}
          onHiddenSeriesChange={setHidden}
          emphasizedSeries={emphasized}
          onEmphasizedSeriesChange={setEmphasized}
        />
      }
      panes={[
        {
          id: 'price',
          label: 'Price',
          content: (
            <LineChart
              series={price}
              hiddenSeries={hidden}
              emphasizedSeries={emphasized}
              height="100%"
              ariaLabel="Price pane"
            />
          ),
          ...row('Strategy', dailyPoints(STRATEGY), (v) => v.toFixed(2)),
        },
        {
          id: 'oscillator',
          label: 'Oscillator',
          size: 'study',
          content: (
            <LineChart
              series={[{ key: 'osc', label: 'Oscillator', points: OSCILLATOR }]}
              thresholdY={70}
              height="100%"
              ariaLabel="Oscillator pane"
            />
          ),
          ...row('Oscillator', OSCILLATOR, (v) => v.toFixed(1)),
        },
        {
          id: 'volume',
          label: 'Volume',
          size: 'study',
          content: (
            <LineChart
              series={[{ key: 'vol', label: 'Volume', points: VOLUME, area: true }]}
              yAxisName="Units"
              height="100%"
              ariaLabel="Volume pane"
            />
          ),
          ...row('Volume', VOLUME, (v) => v.toFixed(0)),
        },
      ]}
    />
  );
}

function UnlinkedPanes() {
  return (
    <MultiPaneTimeSeriesChart
      title="Unlinked panes"
      panes={[
        {
          id: 'a',
          label: 'Strategy',
          content: <LineChart series={BASIC.slice(0, 1)} height="100%" ariaLabel="Strategy" />,
        },
        {
          id: 'b',
          label: 'Oscillator',
          size: 'study',
          content: (
            <LineChart
              series={[{ key: 'osc', label: 'Oscillator', points: OSCILLATOR }]}
              height="100%"
              ariaLabel="Oscillator"
            />
          ),
        },
      ]}
    />
  );
}

function Sparklines() {
  const random = rng(61);
  const values = Array.from({ length: 60 }, () => random());
  const withGaps = values.map((value, index) => (index % 17 === 5 ? null : value));
  return (
    <ChartFrame title="Sparklines" actions={<ChartNote>Smoothed</ChartNote>}>
      <div style={{ display: 'grid', gap: 16, gridTemplateColumns: 'repeat(3, 1fr)', padding: 16 }}>
        <Sparkline values={walk(67, 60, 10, 0.05)} height={32} ariaLabel="Linear sparkline" />
        <Sparkline values={withGaps} height={32} ariaLabel="Gapped sparkline" />
        <Sparkline
          values={walk(71, 30, 10, 0.08)}
          height={32}
          interpolation="smooth"
          ariaLabel="Smoothed sparkline"
        />
        <Sparkline values={walk(73, 200, 10, 0.05)} height={48} ariaLabel="Tall sparkline" />
        <Sparkline
          values={walk(79, 40, 10, 0.05)}
          height={48}
          interpolation="step-end"
          ariaLabel="Step sparkline"
        />
        <Sparkline values={[3, 2]} height={48} ariaLabel="Two-point sparkline" />
      </div>
    </ChartFrame>
  );
}

function framed(title: string, chart: ReactNode): ReactNode {
  return <ChartFrame title={title}>{chart}</ChartFrame>;
}

// --------------------------------------------------------------------------- #
// Entries
// --------------------------------------------------------------------------- #

export const LINE_GALLERY: readonly GalleryEntry[] = [
  {
    id: 'line-basic',
    title: 'LineChart: three series and a benchmark',
    phase: '1',
    hover: [0.55, 0.5],
    render: () => framed('Equity', <LineChart series={BASIC} ariaLabel="Equity" />),
  },
  {
    id: 'line-features',
    title: 'LineChart: gradient area, bands, thresholds, marks, gaps, axis name',
    phase: '1',
    hover: [0.4, 0.5],
    render: () =>
      framed(
        'Returns',
        <LineChart
          series={FEATURES}
          xBands={BANDS}
          thresholdY={0.1}
          thresholdX={new Date(GALLERY_START + 150 * DAY_MS)}
          yAxisName="Return"
          ariaLabel="Returns"
        />,
      ),
  },
  {
    id: 'line-axes',
    title: 'LineChart: secondary and tertiary axes, step-end',
    phase: '1',
    hover: [0.5, 0.5],
    render: () =>
      framed(
        'NAV and exposure',
        <LineChart
          series={AXES}
          yAxisName="NAV"
          ySecondaryAxisName="Exposure"
          yTertiaryAxisName="Positions"
          ariaLabel="NAV and exposure"
        />,
      ),
  },
  {
    id: 'line-log',
    title: 'LineChart: log scale, benchmark indexed to primary',
    phase: '1',
    render: () =>
      framed(
        'Compound growth',
        <LineChart series={LOG} yScaleType="log" benchmarkScale="primary" ariaLabel="Compound" />,
      ),
  },
  {
    id: 'line-smooth',
    title: 'LineChart: smooth area and a single point',
    phase: '1',
    render: () => framed('Signal', <LineChart series={SMOOTH} height={280} ariaLabel="Signal" />),
  },
  {
    id: 'line-inverse',
    title: 'LineChart: inverse rank axis, explicit domain, 4 splits',
    phase: '1',
    render: () =>
      framed(
        'Rank',
        <LineChart
          series={RANKS}
          yAxisInverse
          yDomain={[1, 20]}
          ySplitNumber={4}
          height={240}
          ariaLabel="Rank"
        />,
      ),
  },
  {
    id: 'line-utc',
    title: 'LineChart: intraday UTC',
    phase: '1',
    hover: [0.3, 0.5],
    render: () =>
      framed(
        'Session',
        <LineChart series={INTRADAY} timeZone="utc" height={260} ariaLabel="Session" />,
      ),
  },
  {
    id: 'line-dense',
    title: 'LineChart: 2 x 50,000 points (decimated)',
    phase: '1',
    hover: [0.5, 0.5],
    render: () => framed('Dense', <LineChart series={DENSE} ariaLabel="Dense" />),
  },
  {
    id: 'time-series-plot',
    title: 'TimeSeriesPlot with tooltip rows',
    phase: '1',
    hover: [0.6, 0.5],
    render: () => (
      <ChartFrame title="TimeSeriesPlot">
        <div style={{ height: 320 }}>
          <TimeSeriesPlot
            data={dailyPoints(STRATEGY).map((point) => ({
              date: point.date,
              value: point.value ?? 0,
            }))}
            series={[
              {
                id: 'strategy',
                data: dailyPoints(STRATEGY).map((p) => ({ date: p.date, value: p.value ?? 0 })),
                color: chartColor(1),
                area: true,
              },
              {
                id: 'control',
                data: dailyPoints(CONTROL).map((p) => ({ date: p.date, value: p.value ?? 0 })),
                color: chartColor(2),
              },
            ]}
            tooltipItems={(nearestPoint) => [
              { label: 'Strategy', value: nearestPoint.value.toFixed(2), swatch: chartColor(1) },
            ]}
            tooltipDetail={() => 'net of fees'}
          />
        </div>
      </ChartFrame>
    ),
  },
  {
    id: 'multi-series-time-chart',
    title: 'MultiSeriesTimeChart with benchmark overlay and transforms',
    phase: '1',
    hover: [0.5, 0.5],
    render: () => (
      <MultiSeriesTimeChart
        title="Equity curves"
        series={MULTI_SERIES}
        benchmark={MULTI_BENCHMARK}
        valueFormat="number"
        transformControls={{ zScore: true, ema: true }}
      />
    ),
  },
  {
    id: 'portfolio-drawdown',
    title: 'PortfolioDrawdownChart with cursor',
    phase: '1',
    hover: [0.5, 0.3],
    render: () => (
      <PortfolioDrawdownChart
        title="Portfolio"
        series={PORTFOLIOS}
        cursor={new Date(GALLERY_START + 180 * DAY_MS)}
      />
    ),
  },
  {
    id: 'multi-pane-shell',
    title: 'MultiPaneTimeSeriesChart linked, shell tooltip',
    phase: '1',
    hover: [0.5, 0.3],
    render: () => <LinkedPanes shellTooltip />,
  },
  {
    id: 'multi-pane-linked',
    title: 'MultiPaneTimeSeriesChart linked, pane tooltips',
    phase: '1',
    hover: [0.5, 0.3],
    render: () => <LinkedPanes shellTooltip={false} />,
  },
  {
    id: 'multi-pane-unlinked',
    title: 'MultiPaneTimeSeriesChart unlinked',
    phase: '1',
    render: () => <UnlinkedPanes />,
  },
  {
    id: 'sparkline',
    title: 'Sparkline: linear, gaps, smooth, step',
    phase: '1',
    render: () => <Sparklines />,
  },
];
