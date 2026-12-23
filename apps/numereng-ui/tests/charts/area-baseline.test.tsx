/**
 * Area-baseline forwarding from the segmented builder through to the plot model the
 * WebGPU LineChart draws from.
 *
 * USAGE:
 *   pnpm test -- tests/charts/area-baseline.test.tsx
 */

// --------------------------------------------------------------------------- #
// Mocks
// --------------------------------------------------------------------------- #

import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const capturedOverlays = vi.hoisted<Array<Record<string, unknown>>>(() => []);

vi.mock(import('../../src/charts/core/NumerengGpuChart'), async (importOriginal) => {
  const React = await import('react');
  return {
    ...(await importOriginal()),
    NumerengGpuChart: ({ children, onResize }) => {
      if (React.isValidElement(children))
        capturedOverlays.push(children.props as Record<string, unknown>);
      React.useLayoutEffect(() => onResize?.(800, 320), [onResize]);
      return <div data-testid="numereng-gpu-chart">{children}</div>;
    },
  };
});

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { LineChart, type NumerengLineSeries } from '../../src/charts/charts/LineChart';
import type { LinePlot } from '../../src/charts/charts/lineModel';
import { buildSegmentedAreaSeries } from '../../src/charts/charts/segmentedAreaSeries';
import { TimeSeriesPlot } from '../../src/charts/charts/TimeSeriesPlot';

// --------------------------------------------------------------------------- #
// Fixtures
// --------------------------------------------------------------------------- #

const POINTS = [
  { date: new Date('2026-01-01T00:00:00Z'), value: 3 },
  { date: new Date('2026-01-02T00:00:00Z'), value: 5 },
];

function lastPlot(): LinePlot {
  return capturedOverlays.at(-1)?.plot as LinePlot;
}

function lastAreaOrigin(): number | undefined {
  return lastPlot().series[0]?.area?.origin;
}

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('area baseline', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    capturedOverlays.length = 0;
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('fills an all-positive zero-baseline series from zero, not the axis edge', async () => {
    const series: readonly NumerengLineSeries[] = [
      { key: 'a', label: 'A', points: POINTS, area: true, areaBaseline: 'zero' },
    ];
    const root = createRoot(host);
    await act(async () => root.render(<LineChart series={series} height={320} />));

    expect(lastAreaOrigin()).toBe(0);
    await act(async () => root.unmount());
  });

  it("fills a range-baseline series from ECharts' auto origin, zero clamped into the axis", async () => {
    const series: readonly NumerengLineSeries[] = [
      { key: 'a', label: 'A', points: POINTS, area: true, areaBaseline: 'range' },
    ];
    const root = createRoot(host);
    await act(async () => root.render(<LineChart series={series} height={320} />));

    expect(lastAreaOrigin()).toBe(lastPlot().axes[0]?.scale.domain[0]);
    expect(lastAreaOrigin()).toBeGreaterThan(0);
    await act(async () => root.unmount());
  });

  it('forwards the baseline the segmented-area builder sets through TimeSeriesPlot', async () => {
    const built = buildSegmentedAreaSeries({
      points: [
        { date: POINTS[0]?.date ?? new Date(), value: 3, segment: 'a' },
        { date: POINTS[1]?.date ?? new Date(), value: 5, segment: 'a' },
      ],
      segments: [{ id: 'a', color: 'rgb(0, 0, 255)' }],
    });
    expect(built[0]?.areaBaseline).toBe('zero');

    const root = createRoot(host);
    await act(async () =>
      root.render(
        <TimeSeriesPlot
          data={built[0]?.data ?? []}
          series={built}
          xDomain={[POINTS[0]?.date ?? new Date(), POINTS[1]?.date ?? new Date()]}
        />,
      ),
    );

    expect(lastAreaOrigin()).toBe(0);
    await act(async () => root.unmount());
  });
});
