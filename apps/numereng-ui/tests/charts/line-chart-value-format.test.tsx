/**
 * `NumerengSeries.valueFormat` rendering contract for the line engine: the hover tooltip and the
 * value-axis labels format with the series' format unless the chart passes its own.
 *
 * USAGE:
 *   pnpm test -- tests/charts/line-chart-value-format.test.tsx
 */

// --------------------------------------------------------------------------- #
// Mocks
// --------------------------------------------------------------------------- #

import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';

const capturedOverlays = vi.hoisted<Array<Record<string, unknown>>>(() => []);

vi.mock(import('../../src/charts/core/NumerengGpuChart'), async (importOriginal) => {
  const React = await import('react');
  return {
    ...(await importOriginal()),
    NumerengGpuChart: ({ children, onResize, onPointerMove }) => {
      if (React.isValidElement(children))
        capturedOverlays.push(children.props as Record<string, unknown>);
      React.useLayoutEffect(() => onResize?.(800, 320), [onResize]);
      return (
        <div data-testid="numereng-gpu-chart" onPointerMove={onPointerMove}>
          {children}
        </div>
      );
    },
  };
});

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { LineChart, type NumerengLineSeries } from '../../src/charts/charts/LineChart';
import type { LineLayout } from '../../src/charts/charts/lineLayout';
import type { LinePlot } from '../../src/charts/charts/lineModel';

// --------------------------------------------------------------------------- #
// Fixtures
// --------------------------------------------------------------------------- #

const POINTS = [
  { date: new Date('2026-01-01T00:00:00Z'), value: 0.0123 },
  { date: new Date('2026-01-02T00:00:00Z'), value: 0.0456 },
];

interface Rendered {
  plot: LinePlot;
  /** Tooltip HTML with the pointer just inside the plot's left edge (the first point). */
  tooltip: string;
}

async function renderChart(
  series: readonly NumerengLineSeries[],
  extra: Record<string, unknown> = {},
): Promise<Rendered> {
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  await act(async () => root.render(<LineChart series={series} height={320} {...extra} />));
  const overlay = capturedOverlays.at(-1) ?? {};
  const layout = overlay.layout as LineLayout;
  const target = host.querySelector('[data-testid="numereng-gpu-chart"]');
  if (!target) throw new Error('chart host missing');
  await act(async () =>
    target.dispatchEvent(
      new PointerEvent('pointermove', {
        bubbles: true,
        clientX: layout.plot.left + 1,
        clientY: layout.plot.top + 10,
      }),
    ),
  );
  const tooltip = host.querySelector('.numereng-gpu-tooltip-box')?.innerHTML ?? '';
  const rendered = { plot: overlay.plot as LinePlot, tooltip };
  await act(async () => root.unmount());
  host.remove();
  return rendered;
}

// --------------------------------------------------------------------------- #
// Tests
// --------------------------------------------------------------------------- #

describe('LineChart honours NumerengSeries.valueFormat', () => {
  afterEach(() => {
    capturedOverlays.length = 0;
  });

  it('formats the tooltip value with the series format', async () => {
    const { tooltip } = await renderChart([
      { key: 'ic', label: 'IC', valueFormat: 'percent', points: POINTS },
    ]);

    expect(tooltip).toContain('IC');
    expect(tooltip).toContain('1.2300%');
  });

  it('formats the value-axis labels with the series format', async () => {
    const { plot } = await renderChart([
      { key: 'aum', label: 'AUM', valueFormat: 'currency', points: POINTS },
    ]);

    expect(plot.axes[0]?.format(1234)).toBe('$1,234');
  });

  it('accepts a function format and applies it to the tooltip', async () => {
    const { tooltip } = await renderChart([
      { key: 'raw', label: 'Raw', valueFormat: (value: number) => `${value}!`, points: POINTS },
    ]);

    expect(tooltip).toContain('0.0123!');
  });

  it('lets an explicit axis formatter win over the series format', async () => {
    const { plot } = await renderChart(
      [{ key: 'ic', label: 'IC', valueFormat: 'percent', points: POINTS }],
      { yFormat: (value: number) => `#${value}` },
    );

    expect(plot.axes[0]?.format(3)).toBe('#3');
  });

  it('renders unformatted series as qf rows with square swatches, not ECharts markers', async () => {
    const { plot, tooltip } = await renderChart([{ key: 'plain', label: 'Plain', points: POINTS }]);

    expect(tooltip).toContain(
      `class="tooltip-swatch" style="--tooltip-swatch:${plot.series[0]?.color}"`,
    );
    expect(tooltip).toContain('Plain');
    expect(tooltip).not.toContain('border-radius:10px');
    expect(plot.axes[0]?.format(3)).toBe('3');
  });
});
