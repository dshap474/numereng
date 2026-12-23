/**
 * Line-chart visibility transition contract tests: benchmark axes and styling, focus
 * dimming, inverse and log axes, isolated points and intraday time labels, read from the
 * plot model and the ChartGPU option the chart hands its WebGPU host.
 *
 * USAGE:
 *   pnpm test -- line-chart-visibility.test.tsx
 */

// --------------------------------------------------------------------------- #
// Mocks
// --------------------------------------------------------------------------- #

import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const captured = vi.hoisted(() => ({
  options: [] as Array<Record<string, unknown>>,
  overlays: [] as Array<Record<string, unknown>>,
}));

vi.mock(import('../../src/charts/core/NumerengGpuChart'), async (importOriginal) => {
  const React = await import('react');
  return {
    ...(await importOriginal()),
    NumerengGpuChart: ({ option, children, onResize }) => {
      captured.options.push(option as unknown as Record<string, unknown>);
      if (React.isValidElement(children))
        captured.overlays.push(children.props as Record<string, unknown>);
      React.useLayoutEffect(() => onResize?.(800, 320), [onResize]);
      return <div data-testid="numereng-gpu-chart">{children}</div>;
    },
  };
});

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { LineChart, type NumerengLineSeries } from '../../src/charts/charts/LineChart';
import type { LineLayout } from '../../src/charts/charts/lineLayout';
import type { LinePlot } from '../../src/charts/charts/lineModel';
import { niceValueScale } from '../../src/charts/core/axisScale';
import { NUMERENG_DARK_THEME } from '../../src/charts/theme/defaults';
import { resolveCssColor } from '../../src/charts/theme/tokens';

// --------------------------------------------------------------------------- #
// Fixtures
// --------------------------------------------------------------------------- #

const series: readonly NumerengLineSeries[] = [
  {
    key: 'strategy',
    label: 'Strategy',
    points: [
      { date: new Date('2026-01-01T00:00:00Z'), value: 1 },
      { date: new Date('2026-01-02T00:00:00Z'), value: 2 },
    ],
  },
];

interface GpuSeries {
  type: string;
  data: Float32Array;
  lineStyle?: { opacity: number };
}

function lastPlot(): LinePlot {
  return captured.overlays.at(-1)?.plot as LinePlot;
}

function lastLayout(): LineLayout {
  return captured.overlays.at(-1)?.layout as LineLayout;
}

/** The ChartGPU line series, in plot order (rules and areas are area series). */
function lastLines(): GpuSeries[] {
  const option = captured.options.at(-1) as { series: GpuSeries[] };
  return option.series.filter((item) => item.type === 'line');
}

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('LineChart visibility transitions', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    captured.options.length = 0;
    captured.overlays.length = 0;
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('renders benchmarks grey and dashed on an independent hidden axis', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <LineChart
          series={[
            ...series,
            { points: series[0]?.points ?? [], key: 'control', label: 'Control', color: 'red' },
            {
              points: series[0]?.points ?? [],
              key: 'btc',
              label: 'BTC',
              isBenchmark: true,
              color: 'red',
            },
          ]}
          height={320}
          benchmarkDomain={[1000, 2000]}
        />,
      ),
    );
    const plot = lastPlot();
    expect(plot.series.map((item) => item.axis)).toEqual([0, 0, 1]);
    expect(plot.series.map((item) => item.benchmark)).toEqual([false, false, true]);
    expect(plot.series[2]?.color).not.toBe('red');
    expect(plot.axes[1]).toMatchObject({ role: 'benchmark', labels: false });
    expect(plot.axes[1]?.scale.domain).toEqual([1000, 2000]);
    // The benchmark line is cut into dashes: NaN-separated runs, unlike the solid lines.
    const lines = lastLines();
    expect(lines[0]?.data.some(Number.isNaN)).toBe(false);
    expect(lines[2]?.data.some(Number.isNaN)).toBe(true);
    await act(async () => root.unmount());
  });

  it('shares already-comparable benchmark values without rebasing or a second axis', async () => {
    const root = createRoot(host);
    const btc: NumerengLineSeries = {
      key: 'btc',
      label: 'BTC',
      isBenchmark: true,
      points: [
        { date: new Date('2026-01-01'), value: -0.5 },
        { date: new Date('2026-01-02'), value: -0.2 },
      ],
    };
    await act(async () =>
      root.render(<LineChart series={[...series, btc]} benchmarkScale="shared" />),
    );
    const plot = lastPlot();
    expect(plot.axes).toHaveLength(1);
    expect(plot.series[1]?.axis).toBe(0);
    expect([...(plot.series[1]?.values ?? [])]).toEqual([-0.5, -0.2]);
    expect(plot.series[1]?.benchmark).toBe(true);
    await act(async () => root.unmount());
  });

  it('repaints series swaps and legend visibility changes without animation', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(<LineChart series={series} hiddenSeries={new Set()} height={320} />),
    );
    expect(captured.options.at(-1)).toMatchObject({ animation: false });

    await act(async () =>
      root.render(<LineChart series={series} hiddenSeries={new Set(['strategy'])} height={320} />),
    );
    expect(captured.options.at(-1)).toMatchObject({ animation: false });
    expect(lastPlot().series).toHaveLength(0);

    const swapped: NumerengLineSeries = {
      key: 'swapped',
      label: 'Swapped',
      points: series[0]?.points ?? [],
    };
    await act(async () => root.render(<LineChart series={[swapped]} height={320} />));
    expect(captured.options.at(-1)).toMatchObject({ animation: false });
    expect(lastPlot().series.map((item) => item.key)).toEqual(['swapped']);

    await act(async () => root.unmount());
  });

  it('dims non-hovered series immediately and restores them immediately', async () => {
    const root = createRoot(host);
    const comparisonSeries: NumerengLineSeries = {
      key: 'comparison',
      label: 'Comparison',
      points: series[0]?.points ?? [],
    };
    await act(async () =>
      root.render(<LineChart series={[...series, comparisonSeries]} height={320} />),
    );

    await act(async () =>
      root.render(
        <LineChart
          series={[...series, comparisonSeries]}
          emphasizedSeries="strategy"
          height={320}
        />,
      ),
    );
    expect(lastLines().map((item) => item.lineStyle?.opacity)).toEqual([1, 0.25]);

    await act(async () =>
      root.render(<LineChart series={[...series, comparisonSeries]} height={320} />),
    );
    expect(lastLines().map((item) => item.lineStyle?.opacity)).toEqual([1, 1]);

    await act(async () => root.unmount());
  });

  it('focuses a series by restyling the same geometry without rebuilding it', async () => {
    const root = createRoot(host);
    const comparisonSeries: NumerengLineSeries = {
      key: 'comparison',
      label: 'Comparison',
      points: series[0]?.points ?? [],
    };
    const stableSeries = [...series, comparisonSeries];
    await act(async () => root.render(<LineChart series={stableSeries} height={320} />));
    const initial = lastLines().map((item) => item.data);
    const initialPlot = lastPlot();

    await act(async () =>
      root.render(<LineChart series={stableSeries} emphasizedSeries="strategy" height={320} />),
    );
    expect(lastPlot()).toBe(initialPlot);
    const focused = lastLines();
    expect(focused.map((item) => item.data)).toEqual(initial);
    for (const [index, item] of focused.entries()) expect(item.data).toBe(initial[index]);

    await act(async () => root.unmount());
  });

  it('draws inverse rank axes upside down', async () => {
    const root = createRoot(host);
    await act(async () => root.render(<LineChart series={series} height={320} yAxisInverse />));
    const plot = lastPlot();
    expect(plot.axes[0]?.inverse).toBe(true);
    // The larger value sits lower: its label is further down the plot.
    const labels = lastLayout().yLabels;
    const top = labels.reduce((a, b) => (a.y < b.y ? a : b));
    const bottom = labels.reduce((a, b) => (a.y > b.y ? a : b));
    expect(Number(top.text)).toBeLessThan(Number(bottom.text));

    await act(async () => root.unmount());
  });

  it('renders an isolated observation as a visible point', async () => {
    const root = createRoot(host);
    const isolated: NumerengLineSeries = {
      key: 'isolated',
      label: 'Isolated observation',
      points: [{ date: new Date('2026-01-01T00:00:00Z'), value: 3.75 }],
    };
    await act(async () => root.render(<LineChart series={[isolated]} height={320} />));
    expect(lastPlot().series[0]?.single).toBe(true);
    expect(lastLines()).toHaveLength(0);
    const dot = host.querySelector<HTMLElement>('.numereng-gpu-dot:not(.numereng-gpu-hover-dot)');
    expect(dot?.style.width).toBe('7px');

    await act(async () => root.unmount());
  });

  it('keeps metric axes linear while rendering the hidden benchmark axis logarithmically', async () => {
    const root = createRoot(host);
    const primary = series[0];
    if (!primary) throw new Error('Primary fixture is required');
    const secondary: NumerengLineSeries = { ...primary, key: 'secondary', axis: 'secondary' };
    const benchmark: NumerengLineSeries = {
      ...primary,
      key: 'btc',
      isBenchmark: true,
    };
    await act(async () =>
      root.render(
        <LineChart
          series={[...series, secondary, benchmark]}
          benchmarkScaleType="log"
          height={320}
        />,
      ),
    );
    const plot = lastPlot();
    expect(plot.axes.map((axis) => axis.scale.type)).toEqual(['linear', 'linear', 'log']);
    expect(plot.axes[2]).toMatchObject({ role: 'benchmark', labels: false });
    expect(plot.series.find((item) => item.key === 'btc')?.axis).toBe(2);

    await act(async () => root.unmount());
  });

  it('forces benchmarks onto a hidden axis with a dim dashed semantic-grey style', async () => {
    const root = createRoot(host);
    const primary = series[0];
    if (!primary) throw new Error('Primary fixture is required');
    const benchmark: NumerengLineSeries = {
      ...primary,
      key: 'benchmark',
      color: '#ff0000',
      isBenchmark: true,
    };

    await act(async () =>
      root.render(<LineChart series={[primary, benchmark]} height={320} visibleSecondaryAxis />),
    );
    const plot = lastPlot();
    const rendered = plot.series.find((item) => item.key === 'benchmark');
    expect(rendered).toMatchObject({
      color: resolveCssColor(NUMERENG_DARK_THEME.benchmark),
      opacity: 0.72,
      benchmark: true,
      axis: 1,
    });
    expect(plot.axes[1]).toMatchObject({ role: 'benchmark', labels: false });
    expect(lastLines()[1]?.lineStyle?.opacity).toBeCloseTo(0.72);
    expect(lastLines()[1]?.data.some(Number.isNaN)).toBe(true);

    await act(async () => root.unmount());
  });

  it('indexes a primary-scale benchmark to the strategy and widens the shared domain to it', async () => {
    const root = createRoot(host);
    const day = (n: number) => new Date(Date.UTC(2026, 0, n));
    const strategy: NumerengLineSeries = {
      key: 'strategy',
      label: 'Strategy',
      points: [2, 3, 4].map((n, i) => ({ date: day(n), value: [2, 2.2, 2.4][i] ?? 0 })),
    };
    const btc: NumerengLineSeries = {
      key: 'btc',
      label: 'BTC',
      isBenchmark: true,
      points: [1, 2, 3, 4].map((n, i) => ({ date: day(n), value: [90, 100, 150, 50][i] ?? 0 })),
    };
    await act(async () =>
      root.render(<LineChart series={[strategy, btc]} height={320} benchmarkScale="primary" />),
    );
    const plot = lastPlot();
    // Starts with the strategy (day 2) at its level 2; BTC +50% then -50% from there.
    expect([...(plot.series.find((item) => item.key === 'btc')?.values ?? [])]).toEqual([2, 3, 1]);
    // One domain spans strategy and indexed BTC (1..3), padded 5%.
    const [low, high] = plot.axes[0]?.scale.domain ?? [0, 0];
    expect(low).toBeCloseTo(0.9);
    expect(high).toBeCloseTo(3.1);
    expect(plot.axes[1]?.role).toBe('benchmark');
    expect(plot.axes[1]?.scale.domain).toEqual(plot.axes[0]?.scale.domain);
    expect(plot.axes[0]?.scale).toEqual(niceValueScale({ extent: [1, 3], min: low, max: high }));
    await act(async () => root.unmount());
  });

  it('formats inferred intraday domains as clock time', async () => {
    const root = createRoot(host);
    const intradaySeries: readonly NumerengLineSeries[] = [
      {
        key: 'intraday',
        label: 'Intraday',
        points: [
          { date: new Date(2026, 7, 30, 9), value: 1 },
          { date: new Date(2026, 7, 30, 10), value: 2 },
        ],
      },
    ];
    await act(async () => root.render(<LineChart series={intradaySeries} height={320} />));
    const labels = lastLayout().xLabels.map((label) => label.text);

    expect(labels.length).toBeGreaterThan(0);
    expect(labels).toContain('09:30');

    await act(async () => root.unmount());
  });
});
