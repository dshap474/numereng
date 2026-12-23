/**
 * One line width: every plotted data line draws at NUMERENG_CHART_LINE_WIDTH, at rest and
 * under legend dimming; gridlines and reference rules stay one pixel row.
 *
 * USAGE:
 *   pnpm test -- line-chart-line-width.test.tsx
 */

// --------------------------------------------------------------------------- #
// Mocks
// --------------------------------------------------------------------------- #

import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const capturedOptions = vi.hoisted<Array<Record<string, unknown>>>(() => []);

vi.mock(import('../../src/charts/core/NumerengGpuChart'), async (importOriginal) => {
  const React = await import('react');
  return {
    ...(await importOriginal()),
    NumerengGpuChart: ({ option, children, onResize }) => {
      capturedOptions.push(option as unknown as Record<string, unknown>);
      React.useLayoutEffect(() => onResize?.(800, 320), [onResize]);
      return <div data-testid="numereng-gpu-chart">{children}</div>;
    },
  };
});

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { LineChart, type NumerengLineSeries } from '../../src/charts/charts/LineChart';
import { NUMERENG_CHART_LINE_WIDTH } from '../../src/charts/core/geometry';
import { gpuStrokeWidth } from '../../src/charts/core/gpuOption';

// --------------------------------------------------------------------------- #
// Fixtures
// --------------------------------------------------------------------------- #

const points = [
  { date: new Date('2026-01-01T00:00:00Z'), value: -1 },
  { date: new Date('2026-01-02T00:00:00Z'), value: 2 },
];

const series: readonly NumerengLineSeries[] = [
  { key: 'strategy', label: 'Strategy', points },
  { key: 'faded', label: 'Faded', points, opacity: 0.5, interpolation: 'step-end' },
  { key: 'area', label: 'Area', points, area: true },
  { key: 'btc', label: 'BTC', points, isBenchmark: true },
  { key: 'fill', label: 'Fill', points, area: true, showLine: false },
];

interface CapturedSeries {
  type: 'line' | 'area';
  data: Float32Array;
  baseline?: number;
  lineStyle?: { width: number };
}

/** The ChartGPU option's line series and its 1px rule areas for a 320px-tall chart. */
function lastSeries(): CapturedSeries[] {
  return (capturedOptions.at(-1) as { series: CapturedSeries[] }).series;
}

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('LineChart line width', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    capturedOptions.length = 0;
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('draws every data line at 1.5px, dimmed or not, and keeps reference rules 1px', async () => {
    expect(NUMERENG_CHART_LINE_WIDTH).toBe(1.5);
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <LineChart series={series} height={320} thresholdY={1} emphasizedSeries="strategy" />,
      ),
    );
    const drawn = lastSeries().filter((item) => item.type === 'line');
    // Every series but the line-less fill draws a line, at the stroke that reads as 1.5px.
    expect(drawn).toHaveLength(4);
    for (const item of drawn) expect(item.lineStyle?.width).toBe(gpuStrokeWidth(1.5));
    // Gridlines, zero line and the reference line are areas one pixel row tall.
    const rules = lastSeries().filter(
      (item) =>
        item.type === 'area' &&
        item.data.length === 4 &&
        item.data[0] === 0 &&
        item.data[2] === 1 &&
        item.data[1] === item.data[3],
    );
    expect(rules.length).toBeGreaterThan(1);
    const plotHeight = 320 - 16 - (16 + 12 + 8);
    for (const rule of rules) {
      expect((rule.data[1] as number) - (rule.baseline as number)).toBeCloseTo(1 / plotHeight);
    }
    const dashed = lastSeries().find(
      (item) => item.type === 'area' && item.data.some(Number.isNaN),
    );
    expect((dashed?.data[1] as number) - (dashed?.baseline as number)).toBeCloseTo(1 / plotHeight);
    await act(async () => root.unmount());
  });
});
