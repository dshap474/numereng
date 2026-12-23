/**
 * Line-chart area-gradient contract: a horizontal gradient fills as flat-colour slices
 * across the series' x extent, so hard stops stay hard.
 *
 * USAGE:
 *   pnpm test -- tests/charts/line-chart-area-gradient.test.tsx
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

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('LineChart area gradients', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    capturedOptions.length = 0;
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('fills a horizontal hard-stop gradient as slices that switch colour at the stop', async () => {
    const series: readonly NumerengLineSeries[] = [
      {
        key: 'regimes',
        label: 'Regimes',
        points: [
          { date: new Date('2026-01-01T00:00:00Z'), value: 1 },
          { date: new Date('2026-01-02T00:00:00Z'), value: 2 },
        ],
        area: true,
        areaColor: {
          stops: [
            { offset: 0, color: 'rgb(0, 0, 255)' },
            { offset: 0.5, color: 'rgb(0, 0, 255)' },
            { offset: 0.5, color: 'rgb(255, 0, 0)' },
            { offset: 1, color: 'rgb(255, 0, 0)' },
          ],
        },
      },
    ];
    const root = createRoot(host);
    await act(async () => root.render(<LineChart series={series} height={320} />));
    const option = capturedOptions.at(-1) as {
      series: Array<{ type: string; data: Float32Array; areaStyle?: { color: string } }>;
    };
    // Gridlines are one-row areas; the fill slices span part of the series' x extent.
    const slices = option.series.filter(
      (item) => item.type === 'area' && (item.data[2] as number) - (item.data[0] as number) < 1,
    );

    expect(slices).toHaveLength(64);
    const colors = slices.map((item) => item.areaStyle?.color);
    expect(colors.slice(0, 32).every((color) => color === 'rgba(0, 0, 255, 1)')).toBe(true);
    expect(colors.slice(32).every((color) => color === 'rgba(255, 0, 0, 1)')).toBe(true);
    expect(option.series.filter((item) => item.type === 'line')).toHaveLength(1);

    await act(async () => root.unmount());
  });
});
