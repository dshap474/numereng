/**
 * PriceProfileChart: price path, stepped levels, annotations and the side profile panel.
 *
 * USAGE:
 *   pnpm test -- price-profile-chart.test.tsx
 */

// --------------------------------------------------------------------------- #
// Mocks
// --------------------------------------------------------------------------- #

import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const capturedScenes = vi.hoisted<Array<Record<string, unknown>>>(() => []);

vi.mock('../../src/charts/charts/MarketSceneChart', () => ({
  MarketSceneChart: ({ scene }: { scene: Record<string, unknown> }) => {
    capturedScenes.push(scene);
    return <div data-testid="numereng-chart" />;
  },
}));

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { MarketScene, SceneLayer, ScenePane } from '../../src/charts/charts/marketScene';
import {
  breakLineGaps,
  buildPriceProfileScene,
  formatPriceProfileTime,
  PriceProfileChart,
  type PriceProfileChartProps,
  type PriceProfileModel,
  priceProfileExtent,
  priceProfileTooltipHtml,
  priceProfileTooltipItems,
} from '../../src/charts/charts/PriceProfileChart';
import {
  NUMERENG_CHART_LINE_WIDTH,
  NUMERENG_CHART_RULE_WIDTH,
} from '../../src/charts/core/geometry';
import type { NumerengChartTheme } from '../../src/charts/hooks/useChartTheme';
import { chartColor, withOpacity } from '../../src/charts/theme/chartColor';
import { resolveCssColor } from '../../src/charts/theme/tokens';

// --------------------------------------------------------------------------- #
// Fixtures
// --------------------------------------------------------------------------- #

const MINUTE = 60_000;
const OPEN = Date.UTC(2025, 0, 2);
const CLOSE = OPEN + 24 * 60 * MINUTE;

const theme: NumerengChartTheme = {
  axis: 'rgb(1, 1, 1)',
  axisFontSize: 11,
  background: 'rgb(2, 2, 2)',
  benchmark: 'rgb(3, 3, 3)',
  crosshair: 'rgb(4, 4, 4)',
  focus: 'rgb(5, 5, 5)',
  fontFamily: 'sans-serif',
  frame: 'rgb(6, 6, 6)',
  grid: 'rgb(7, 7, 7)',
  gridOpacity: 1,
  lineWidth: NUMERENG_CHART_LINE_WIDTH,
  palette: ['rgb(8, 8, 8)'],
  tooltipBackground: 'rgb(9, 9, 9)',
  tooltipBorder: 'rgb(10, 10, 10)',
  tooltipText: 'rgb(11, 11, 11)',
};

const props: Omit<PriceProfileChartProps, 'ariaLabel'> = {
  xDomain: [OPEN, CLOSE],
  maxGap: MINUTE,
  timeZone: 'utc',
  price: {
    key: 'close',
    label: 'Close',
    color: 'rgb(20, 20, 20)',
    points: [
      [OPEN + MINUTE, 100.5],
      [OPEN + 2 * MINUTE, 101],
      [OPEN + 5 * MINUTE, 102],
    ],
  },
  levels: [
    {
      key: 'mid',
      label: 'Developing mid',
      endLabel: 'MID',
      color: 'rgb(30, 30, 30)',
      dashedUntil: CLOSE - 60 * MINUTE,
      points: [
        [OPEN + MINUTE, 100],
        [CLOSE - 60 * MINUTE, 101],
        [CLOSE, 101.5],
      ],
    },
  ],
  segments: [
    {
      key: 'prior',
      label: 'Prior mid',
      value: 95.5,
      from: CLOSE - 14 * MINUTE,
      to: CLOSE,
      color: 'rgb(40, 40, 40)',
      style: 'dotted',
      weight: 'level',
      muted: true,
      text: 'Prior mid',
      textPosition: 'end',
    },
    {
      key: 'trigger',
      label: 'Trigger',
      value: 101,
      from: OPEN,
      to: OPEN + 120 * MINUTE,
      color: 'rgb(50, 50, 50)',
      style: 'dashed',
      weight: 'guide',
      text: 'trigger',
      textPosition: 'start',
    },
  ],
  timeGuides: [
    { key: 'a', at: OPEN, label: 'A' },
    { key: 'b', at: OPEN + 8 * 60 * MINUTE, label: 'B' },
  ],
  markers: [
    {
      key: 'm1',
      time: OPEN + MINUTE,
      value: 100.5,
      label: 'one',
      color: 'rgb(60, 60, 60)',
      labelPosition: 'bottom',
    },
    {
      key: 'm2',
      time: OPEN + 2 * MINUTE,
      value: 105,
      label: 'two',
      color: 'rgb(70, 70, 70)',
      labelPosition: 'top',
    },
  ],
  profiles: [
    {
      key: 'day',
      label: 'Day profile',
      color: 'rgb(80, 80, 80)',
      rowSize: 1,
      band: [99, 103],
      rows: [
        [99.5, 3],
        [100.5, 7],
        [104.5, 8],
      ],
    },
    {
      key: 'prior',
      label: 'Prior profile',
      color: 'rgb(90, 90, 90)',
      rowSize: 1,
      variant: 'outline',
      rows: [[94.5, 2]],
    },
  ],
};

const model: PriceProfileModel = { ...props, hiddenSeries: new Set() };

function build(overrides: Partial<PriceProfileModel> = {}): MarketScene {
  return buildPriceProfileScene({ ...model, ...overrides }, theme);
}

function pane(scene: MarketScene, id: string): ScenePane {
  const found = scene.panes.find((item) => item.id === id);
  if (!found) throw new Error(`missing pane ${id}`);
  return found;
}

function layers<K extends SceneLayer['kind']>(
  scene: MarketScene,
  id: string,
  kind: K,
): Array<Extract<SceneLayer, { kind: K }>> {
  return pane(scene, id).layers.filter(
    (layer): layer is Extract<SceneLayer, { kind: K }> => layer.kind === kind,
  );
}

function hover(scene: MarketScene, id: string) {
  const found = pane(scene, 'price').hover.find((item) => item.id === id);
  if (!found) throw new Error(`missing hover series ${id}`);
  return found;
}

// --------------------------------------------------------------------------- #
// Pure helpers
// --------------------------------------------------------------------------- #

describe('PriceProfileChart helpers', () => {
  it('breaks a line with a null one gap after a missing interval', () => {
    expect(breakLineGaps(props.price.points, MINUTE)).toEqual([
      [OPEN + MINUTE, 100.5],
      [OPEN + 2 * MINUTE, 101],
      [OPEN + 3 * MINUTE, null],
      [OPEN + 5 * MINUTE, 102],
    ]);
    expect(breakLineGaps(props.price.points, undefined)).toHaveLength(3);
  });

  it('pads one shared price extent over every plotted value', () => {
    const [low, high] = priceProfileExtent(model);
    // 94.5 (prior row) .. 105 (marker) padded by 5% of the 10.5 range.
    expect(low).toBeCloseTo(94.5 - 0.525);
    expect(high).toBeCloseTo(105 + 0.525);
  });

  it('formats the clock in UTC regardless of the runtime time zone', () => {
    expect(formatPriceProfileTime(OPEN + 61 * MINUTE, 'utc')).toBe('01:01');
    expect(formatPriceProfileTime(OPEN + 61 * MINUTE, 'utc', true)).toBe('2025-01-02 01:01 UTC');
  });
});

// --------------------------------------------------------------------------- #
// Scene
// --------------------------------------------------------------------------- #

describe('buildPriceProfileScene', () => {
  it('draws the price and every level at the one data line width', () => {
    const scene = build();
    expect(hover(scene, 'price').data).toContainEqual([OPEN + 3 * MINUTE, null]);
    for (const line of layers(scene, 'price', 'line'))
      expect(line.width).toBe(NUMERENG_CHART_LINE_WIDTH);
  });

  it('dashes a level up to its switch time and draws it solid from there', () => {
    const scene = build();
    // The missing minutes after the first point break the line with a null.
    expect(hover(scene, 'level:mid:dashed').data).toEqual([
      [OPEN + MINUTE, 100],
      [OPEN + 2 * MINUTE, null],
      [CLOSE - 60 * MINUTE, 101],
    ]);
    expect(hover(scene, 'level:mid:solid').data).toEqual([
      [CLOSE - 60 * MINUTE, 101],
      [CLOSE - 59 * MINUTE, null],
      [CLOSE, 101.5],
    ]);
    const [, dashed, solid] = layers(scene, 'price', 'line');
    expect(dashed?.dash).toEqual([4, 4]);
    expect(solid?.dash).toBeUndefined();
    expect(solid?.endLabel).toEqual({ text: 'MID', color: 'rgb(30, 30, 30)' });
  });

  it('weights level segments as data lines and guides as rules', () => {
    const scene = build();
    const [prior, trigger] = layers(scene, 'price', 'segment');
    expect(prior).toMatchObject({
      width: NUMERENG_CHART_LINE_WIDTH,
      dash: [NUMERENG_CHART_LINE_WIDTH, NUMERENG_CHART_LINE_WIDTH],
      color: resolveCssColor(withOpacity('rgb(40, 40, 40)', 0.72)),
      label: { text: 'Prior mid', position: 'end' },
    });
    expect(trigger).toMatchObject({
      width: NUMERENG_CHART_RULE_WIDTH,
      dash: [4, 4],
      color: 'rgb(50, 50, 50)',
      label: { text: 'trigger', position: 'start' },
    });
    const guides = layers(scene, 'price', 'guide');
    expect(guides.map((guide) => guide.at)).toEqual([OPEN, OPEN + 8 * 60 * MINUTE]);
    // Unstyled guides take the crosshair tone, labels the axis tone.
    for (const guide of guides)
      expect(guide).toMatchObject({ color: theme.crosshair, label: { color: theme.axis } });
  });

  it('keeps each marker in its own colour and label position', () => {
    const [layer] = layers(build(), 'price', 'markers');
    expect(layer?.markers).toHaveLength(2);
    expect(layer?.markers[0]).toMatchObject({
      time: OPEN + MINUTE,
      value: 100.5,
      color: 'rgb(60, 60, 60)',
      label: { text: 'one', position: 'bottom' },
    });
    expect(layer?.markers[1]).toMatchObject({ label: { text: 'two', position: 'top' } });
  });

  it('shares one price domain across both panels and opens on the brushed window', () => {
    const scene = build({ window: [OPEN - MINUTE, OPEN + 30 * MINUTE] });
    const price = pane(scene, 'price');
    const profile = pane(scene, 'profile');
    expect(price.y.min).toBe(profile.y.min);
    expect(price.y.max).toBe(profile.y.max);
    expect(price.x).toMatchObject({ min: OPEN, max: OPEN + 30 * MINUTE });
    expect(scene.utc).toBe(true);
    expect(price.x.labels?.(OPEN + 16 * 60 * MINUTE)).toBe('16:00');
  });

  it('fills band rows, outlines comparison rows and empties hidden profiles', () => {
    // The chart owns profile opacities: band rows in the profile colour, the rest in
    // the neutral label tone, an outlined profile as a faint stroke over a faint fill.
    const [day, prior] = layers(build(), 'profile', 'profile');
    expect(day).toMatchObject({
      bandFill: resolveCssColor(withOpacity('rgb(80, 80, 80)', 0.55)),
      fill: resolveCssColor(withOpacity(chartColor('label'), 0.35)),
      band: [99, 103],
      outline: null,
    });
    expect(prior).toMatchObject({
      fill: resolveCssColor(withOpacity('rgb(90, 90, 90)', 0.05)),
      outline: resolveCssColor(withOpacity('rgb(90, 90, 90)', 0.58)),
    });
    const hidden = build({ hiddenSeries: new Set(['day', 'close']) });
    expect(layers(hidden, 'profile', 'profile')[0]?.rows).toEqual([]);
    expect(hover(hidden, 'price').data).toEqual([]);
    expect(layers(hidden, 'price', 'markers')[0]?.markers).toHaveLength(2);
  });

  it('pins the price to the value axis and keeps the profile out of the crosshair', () => {
    const scene = build();
    const price = pane(scene, 'price');
    expect(price.y.pointer).toBe('label');
    expect(price.y.pointerFormat?.(101.25)).toBe('101.25');
    expect(pane(scene, 'profile').y.pointer).toBe('none');
    expect(pane(scene, 'profile').x.pointer).toBe(false);
  });
});

// --------------------------------------------------------------------------- #
// Tooltip
// --------------------------------------------------------------------------- #

describe('priceProfileTooltipItems', () => {
  it('lists the price, then each level at its nearest drawn point, with swatches', () => {
    const at = CLOSE - 30 * MINUTE;
    const items = priceProfileTooltipItems(
      [
        { seriesId: 'price', axisValue: at, color: 'rgb(20, 20, 20)', value: [at, 100] },
        {
          seriesId: 'level:mid:dashed',
          axisValue: at,
          color: 'rgb(30, 30, 30)',
          value: [CLOSE - 60 * MINUTE, 101],
        },
        {
          seriesId: 'level:mid:solid',
          axisValue: at,
          color: 'rgb(30, 30, 30)',
          value: [CLOSE, 101.5],
        },
      ],
      model,
    );
    expect(items).toEqual([
      { label: 'Close', value: '100', swatch: 'rgb(20, 20, 20)' },
      { label: 'Developing mid', value: '101', swatch: 'rgb(30, 30, 30)' },
    ]);
  });

  it('renders the qf tooltip with rounded-square swatches and the UTC time', () => {
    const html = priceProfileTooltipHtml(
      [
        {
          seriesId: 'price',
          seriesName: 'Close',
          axisValue: OPEN + MINUTE,
          color: 'rgb(20, 20, 20)',
          value: [OPEN + MINUTE, 100.5],
        },
      ],
      model,
    );
    expect(html).toContain('class="numereng-chart-tooltip-content"');
    expect(html).toContain('2025-01-02 00:01 UTC');
    expect(html).toContain('class="tooltip-swatch" style="--tooltip-swatch:rgb(20, 20, 20)"');
  });
});

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

describe('PriceProfileChart', () => {
  let host: HTMLDivElement;

  beforeEach(() => {
    capturedScenes.length = 0;
    host = document.createElement('div');
    document.body.appendChild(host);
  });

  afterEach(() => host.remove());

  it('opens on the focus window and lists the price and profiles in the legend rail', async () => {
    const root = createRoot(host);
    await act(async () =>
      root.render(
        <PriceProfileChart
          ariaLabel="Session"
          {...props}
          focusWindow={[OPEN + 10 * MINUTE, OPEN + 130 * MINUTE]}
        />,
      ),
    );
    const scene = capturedScenes.at(-1) as unknown as MarketScene;
    expect(pane(scene, 'price').x).toMatchObject({
      min: OPEN + 10 * MINUTE,
      max: OPEN + 130 * MINUTE,
    });
    const legend = [...host.querySelectorAll('.chart-legend-toggle')].map((node) =>
      node.getAttribute('aria-label'),
    );
    expect(legend).toEqual(['Hide Close', 'Hide Day profile', 'Hide Prior profile']);
    expect(host.querySelector('.numereng-brush')).not.toBeNull();
    await act(async () => root.unmount());
  });
});
