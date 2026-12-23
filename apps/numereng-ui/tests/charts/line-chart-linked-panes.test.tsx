/**
 * Line-chart geometry inside a linked multi-pane stack, plus background bands.
 *
 * USAGE:
 *   pnpm test -- line-chart-linked-panes.test.tsx
 */

// --------------------------------------------------------------------------- #
// Mocks
// --------------------------------------------------------------------------- #

import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** Latest option and overlay props of every mounted chart, in mount (pane) order. */
const charts = vi.hoisted(
  () => new Map<string, { option: Record<string, unknown>; overlay: Record<string, unknown> }>(),
);

vi.mock(import('../../src/charts/core/NumerengGpuChart'), async (importOriginal) => {
  const React = await import('react');
  return {
    ...(await importOriginal()),
    NumerengGpuChart: ({ option, children, onResize, onPointerMove, onPointerLeave }) => {
      const id = React.useId();
      charts.set(id, {
        option: option as unknown as Record<string, unknown>,
        overlay: React.isValidElement(children) ? (children.props as Record<string, unknown>) : {},
      });
      React.useLayoutEffect(() => onResize?.(800, 320), [onResize]);
      React.useEffect(() => () => void charts.delete(id), [id]);
      return (
        <div
          data-testid="numereng-gpu-chart"
          onPointerMove={onPointerMove}
          onPointerLeave={onPointerLeave}
        >
          {children}
        </div>
      );
    },
  };
});

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import {
  LineChart,
  type NumerengLineSeries,
  type NumerengXBand,
} from '../../src/charts/charts/LineChart';
import type { LineLayout } from '../../src/charts/charts/lineLayout';
import type { LinePlot } from '../../src/charts/charts/lineModel';
import { formatTooltipDate } from '../../src/charts/charts/timeAxisFormat';
import {
  type MultiPaneLink,
  MultiPaneLinkProvider,
} from '../../src/charts/components/MultiPaneContext';
import { MultiPaneTimeSeriesChart } from '../../src/charts/components/MultiPaneTimeSeriesChart';
import { niceValueScale } from '../../src/charts/core/axisScale';

// --------------------------------------------------------------------------- #
// Fixtures
// --------------------------------------------------------------------------- #

const series: readonly NumerengLineSeries[] = [
  {
    key: 'score',
    label: 'Score',
    points: [
      { date: new Date('2026-01-01T00:00:00Z'), value: 1 },
      { date: new Date('2026-01-02T00:00:00Z'), value: 2 },
    ],
  },
];
const domain: readonly [Date, Date] = [
  new Date('2025-12-01T00:00:00Z'),
  new Date('2026-02-01T00:00:00Z'),
];

const SIZE = { width: 800, height: 320 } as const;

interface Pane {
  plot: LinePlot;
  layout: LineLayout;
  drawsTimeAxis: boolean;
  /** Plot insets from the chart edges, as the grid used to state them. */
  insets: { top: number; right: number; bottom: number; left: number };
  option: { series: Array<{ type: string; data: Float32Array; baseline?: number }> } & Record<
    string,
    unknown
  >;
}

function panes(): Pane[] {
  return [...charts.values()].map(({ option, overlay }) => {
    const layout = overlay.layout as LineLayout;
    const { plot: rect } = layout;
    return {
      plot: overlay.plot as LinePlot,
      layout,
      drawsTimeAxis: overlay.drawsTimeAxis as boolean,
      insets: {
        top: rect.top,
        left: rect.left,
        right: SIZE.width - rect.left - rect.width,
        bottom: SIZE.height - rect.top - rect.height,
      },
      option: option as Pane['option'],
    };
  });
}

function lastPane(): Pane {
  const pane = panes().at(-1);
  if (!pane) throw new Error('no chart rendered');
  return pane;
}

/** Point at the middle of each chart's plot; report whether its tooltip and crosshair show. */
async function hoverEachChart(host: HTMLElement) {
  const hosts = [...host.querySelectorAll<HTMLElement>('[data-testid="numereng-gpu-chart"]')];
  const all = panes();
  const shown: Array<{ tooltip: boolean; crosshair: boolean }> = [];
  for (const [index, element] of hosts.entries()) {
    const rect = all[index]?.layout.plot;
    if (!rect) continue;
    await act(async () =>
      element.dispatchEvent(
        new PointerEvent('pointermove', {
          bubbles: true,
          clientX: rect.left + rect.width / 2,
          clientY: rect.top + rect.height / 2,
        }),
      ),
    );
    shown.push({
      tooltip:
        element.querySelector<HTMLElement>('.numereng-gpu-tooltip-box')?.dataset.visible === 'true',
      crosshair:
        element.querySelector<HTMLElement>('.numereng-gpu-crosshair-x')?.style.visibility ===
        'visible',
    });
  }
  return shown;
}

/** Full-height area series: the x-bands (gridlines and rules are one pixel row). */
function bandSeries(pane: Pane) {
  return pane.option.series.filter(
    (item) => item.type === 'area' && item.baseline === 0 && item.data[1] === 1,
  );
}

function movePointer(target: Element, x: number, y: number, width = 400, height = 300) {
  Object.defineProperty(target, 'getBoundingClientRect', {
    configurable: true,
    value: () => ({ left: 0, top: 0, width, height, right: width, bottom: height }),
  });
  target.dispatchEvent(
    new PointerEvent('pointermove', {
      clientX: x,
      clientY: y,
      bubbles: true,
      pointerType: 'mouse',
    }),
  );
}

function renderLinked(link: MultiPaneLink, chart = <LineChart series={series} height="100%" />) {
  return <MultiPaneLinkProvider value={link}>{chart}</MultiPaneLinkProvider>;
}

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('LineChart inside a linked pane', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    charts.clear();
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('uses the shared gutters, hides the time axis above the bottom pane, and takes the stack domain', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        renderLinked({ position: 'top', gutter: { left: 64, right: 16 }, xDomain: domain }),
      ),
    );
    const top = lastPane();
    expect(top.insets).toEqual({ top: 32, right: 16, bottom: 12, left: 64 });
    expect(top.drawsTimeAxis).toBe(false);
    expect(top.layout.xLabels).toHaveLength(0);
    expect(top.plot.xExtent).toEqual([domain[0].getTime(), domain[1].getTime()]);
    expect(top.plot.axes[0]?.scale).toEqual(niceValueScale({ extent: [1, 2], splitNumber: 3 }));
    expect(top.plot.axes[0]?.showMinLabel).toBeUndefined();
    // The pane tooltip stays on; only the stack draws a crosshair.
    expect(await hoverEachChart(host)).toEqual([{ tooltip: true, crosshair: false }]);

    await act(async () =>
      root.render(
        renderLinked({ position: 'bottom', gutter: { left: 64, right: 16 }, xDomain: domain }),
      ),
    );
    const bottom = lastPane();
    expect(bottom.insets).toMatchObject({ top: 32, bottom: 26, left: 64 });
    expect(bottom.drawsTimeAxis).toBe(true);
    expect(bottom.layout.xLabels.length).toBeGreaterThan(0);
    expect(host.querySelectorAll('.numereng-gpu-rule')).toHaveLength(1);

    await act(async () => root.unmount());
  });

  it('lets an explicit chart domain and tick count override the stack defaults', async () => {
    const root = createRoot(host);
    const own: readonly [Date, Date] = [
      new Date('2026-01-01T00:00:00Z'),
      new Date('2026-01-02T00:00:00Z'),
    ];
    await act(async () =>
      root.render(
        renderLinked(
          { position: 'only', gutter: { left: 48, right: 8 }, xDomain: domain },
          <LineChart series={series} height="100%" xDomain={own} ySplitNumber={5} />,
        ),
      ),
    );
    const pane = lastPane();
    expect(pane.insets).toMatchObject({ left: 48, right: 8, bottom: 26 });
    expect(pane.plot.xExtent?.[0]).toBe(own[0].getTime());
    expect(pane.plot.axes[0]?.scale).toEqual(niceValueScale({ extent: [1, 2], splitNumber: 5 }));

    await act(async () => root.unmount());
  });

  it('keeps the standalone geometry when no stack links the chart', async () => {
    const root = createRoot(host);
    await act(async () => root.render(<LineChart series={series} height={320} />));
    const pane = lastPane();
    // Card inset on every side, plus the value labels on the left and time labels below.
    expect(pane.insets).toMatchObject({ top: 16, right: 16, bottom: 16 + 12 + 8 });
    expect(pane.insets.left).toBeGreaterThan(16 + 8);
    expect(pane.drawsTimeAxis).toBe(true);
    expect(pane.plot.axes[0]?.scale).toEqual(niceValueScale({ extent: [1, 2] }));
    expect(pane.plot.axes[0]?.showMinLabel).toBeUndefined();
    expect(await hoverEachChart(host)).toEqual([{ tooltip: true, crosshair: true }]);

    await act(async () => root.unmount());
  });
});

describe('LineChart background bands', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    charts.clear();
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('draws each band as a full-height fill under the data, clipped to the plot', async () => {
    const root = createRoot(host);
    const bands: readonly NumerengXBand[] = [
      { from: domain[0], to: new Date('2026-01-01T12:00:00Z'), color: '#123456' },
      {
        from: new Date('2026-01-01T12:00:00Z'),
        to: new Date('2026-03-01T00:00:00Z'),
        color: '#654321',
        opacity: 0.2,
      },
    ];
    await act(async () => root.render(<LineChart series={series} height={320} xBands={bands} />));
    const pane = lastPane();
    const drawn = bandSeries(pane) as unknown as Array<{
      data: Float32Array;
      areaStyle: { color: string; opacity: number };
    }>;
    expect(drawn.map((item) => item.areaStyle)).toEqual([
      { color: 'rgba(18, 52, 86, 1)', opacity: 0.08 },
      { color: 'rgba(101, 67, 33, 1)', opacity: 0.2 },
    ]);
    // Bands start at the plot edge and meet at the half-day mark; neither spills past it.
    expect([...(drawn[0]?.data ?? [])]).toEqual([0, 1, 0.5, 1]);
    expect([...(drawn[1]?.data ?? [])]).toEqual([0.5, 1, 1, 1]);
    // They sit under the line.
    const order = pane.option.series.map((item) => item.type);
    expect(order.lastIndexOf('area')).toBeLessThan(order.indexOf('line'));

    await act(async () => root.render(<LineChart series={series} height={320} />));
    expect(bandSeries(lastPane())).toHaveLength(0);

    await act(async () => root.unmount());
  });
});

describe('MultiPaneTimeSeriesChart linked mode', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    charts.clear();
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('links every pane with its position and the shared domain', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <MultiPaneTimeSeriesChart
          linked
          xDomain={domain}
          panes={[
            { id: 'a', label: 'A', content: <LineChart series={series} height="100%" /> },
            { id: 'b', label: 'B', content: <LineChart series={series} height="100%" /> },
            { id: 'c', label: 'C', content: <LineChart series={series} height="100%" /> },
          ]}
        />,
      ),
    );
    const stack = panes();
    expect(stack.map((pane) => pane.drawsTimeAxis)).toEqual([false, false, true]);
    expect(stack.map((pane) => pane.insets.bottom)).toEqual([12, 12, 26]);
    expect(stack.every((pane) => pane.plot.xExtent?.[0] === domain[0].getTime())).toBe(true);
    expect(host.querySelectorAll('.numereng-multi-pane-chart-pane.is-linked')).toHaveLength(3);
    expect(host.querySelector('.numereng-multi-pane-chart-stack.is-linked')).not.toBeNull();

    await act(async () => root.unmount());
  });

  it('leaves unlinked stacks on the standalone per-pane geometry', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <MultiPaneTimeSeriesChart
          panes={[
            { id: 'a', label: 'A', content: <LineChart series={series} height="100%" /> },
            { id: 'b', label: 'B', content: <LineChart series={series} height="100%" /> },
          ]}
        />,
      ),
    );
    const stack = panes();
    expect(stack.map((pane) => pane.drawsTimeAxis)).toEqual([true, true]);
    expect(stack.every((pane) => pane.insets.top === 16 && pane.insets.left > 16 + 8)).toBe(true);
    expect(host.querySelector('.numereng-multi-pane-chart-pane.is-linked')).toBeNull();

    await act(async () => root.unmount());
  });

  it('sizes one shared gutter from the widest value labels any pane reports', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <MultiPaneTimeSeriesChart
          linked
          xDomain={domain}
          panes={[
            {
              id: 'price',
              label: 'Price',
              content: (
                <LineChart
                  series={series}
                  height="100%"
                  yDomain={[80_000, 120_000]}
                  yFormat={(value) => `$${(value / 1_000).toFixed(1)}k`}
                />
              ),
            },
            {
              id: 'score',
              label: 'Score',
              content: (
                <LineChart
                  series={series}
                  height="100%"
                  yDomain={[0, 1]}
                  yFormat={(value) => value.toFixed(1)}
                />
              ),
            },
          ]}
        />,
      ),
    );
    // Card inset, seven-character price labels at the 12px fallback glyph width, label gap.
    const expectedLeft = 16 + Math.ceil(7 * 12 * 0.6) + 8;
    expect(panes().map((pane) => pane.insets.left)).toEqual([expectedLeft, expectedLeft]);
    const labels = host.querySelectorAll<HTMLElement>('.numereng-multi-pane-chart-pane-label');
    expect([...labels].map((label) => label.style.left)).toEqual([
      `${expectedLeft}px`,
      `${expectedLeft}px`,
    ]);

    await act(async () => root.unmount());
  });

  it('keeps an explicit left gutter over the measured one', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <MultiPaneTimeSeriesChart
          linked
          xDomain={domain}
          gutter={{ left: 96 }}
          panes={[
            {
              id: 'price',
              label: 'Price',
              content: <LineChart series={series} height="100%" yDomain={[80_000, 120_000]} />,
            },
          ]}
        />,
      ),
    );
    expect(lastPane().insets.left).toBe(96);

    await act(async () => root.unmount());
  });

  it('renders one tooltip for every pane that declares rows and silences the pane tooltips', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <MultiPaneTimeSeriesChart
          linked
          xDomain={domain}
          gutter={{ left: 64, right: 16 }}
          panes={[
            {
              id: 'price',
              label: 'Price',
              content: <LineChart series={series} height="100%" />,
              tooltip: (date) => ({
                date,
                items: [{ label: 'BTC', value: `$${date.getUTCDate()}` }],
              }),
            },
            {
              id: 'score',
              label: 'Score',
              content: <LineChart series={series} height="100%" />,
              tooltip: (date) => ({ date, items: [{ label: 'Score', value: '0.50' }] }),
            },
            {
              id: 'silent',
              label: 'Silent',
              content: <LineChart series={series} height="100%" />,
              tooltip: () => null,
            },
          ]}
        />,
      ),
    );
    // No pane tooltip or pointer either: the stack's crosshair is the only cursor feedback.
    const silent = { tooltip: false, crosshair: false };
    expect(await hoverEachChart(host)).toEqual([silent, silent, silent]);
    expect(host.querySelector('.numereng-multi-pane-chart-tooltip')).toBeNull();

    const stack = host.querySelector('.numereng-multi-pane-chart-stack');
    if (!stack) throw new Error('stack missing');
    // Halfway across the plot area: 64 + (400 - 64 - 16) / 2 = 224 → the domain midpoint.
    await act(async () => movePointer(stack, 224, 40));
    const tooltip = host.querySelector('.numereng-multi-pane-chart-tooltip');
    expect(tooltip).not.toBeNull();
    expect(host.querySelector('.numereng-multi-pane-chart-crosshair')).not.toBeNull();
    const midpoint = new Date((domain[0].getTime() + domain[1].getTime()) / 2);
    expect(tooltip?.querySelector('.tooltip-date')?.textContent).toBe(formatTooltipDate(midpoint));
    expect(tooltip?.querySelectorAll('.numereng-multi-pane-chart-tooltip-section')).toHaveLength(2);
    expect(
      [...(tooltip?.querySelectorAll('.tooltip-row') ?? [])].map((row) => row.textContent),
    ).toEqual([`BTC$${midpoint.getUTCDate()}`, 'Score0.50']);

    // Over the left gutter there is nothing to point at.
    await act(async () => movePointer(stack, 20, 40));
    expect(host.querySelector('.numereng-multi-pane-chart-tooltip')).toBeNull();
    expect(host.querySelector('.numereng-multi-pane-chart-crosshair')).toBeNull();

    await act(async () => stack.dispatchEvent(new PointerEvent('pointerleave', { bubbles: true })));
    expect(host.querySelector('.numereng-multi-pane-chart-tooltip')).toBeNull();

    await act(async () => root.unmount());
  });

  it('leaves the pane tooltips on when no pane declares shared rows', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <MultiPaneTimeSeriesChart
          linked
          xDomain={domain}
          panes={[
            { id: 'a', label: 'A', content: <LineChart series={series} height="100%" /> },
            { id: 'b', label: 'B', content: <LineChart series={series} height="100%" /> },
          ]}
        />,
      ),
    );
    const shown = await hoverEachChart(host);
    expect(shown.map((pane) => pane.tooltip)).toEqual([true, true]);

    await act(async () => root.unmount());
  });
});
