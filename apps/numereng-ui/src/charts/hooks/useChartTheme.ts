/**
 * Reactive numereng-charts semantic theme hook.
 *
 * USAGE:
 *   const theme = useChartTheme();
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { useSyncExternalStore } from 'react';

import { NUMERENG_CHART_LINE_WIDTH } from '../core/geometry';
import { NUMERENG_DARK_THEME, NUMERENG_LIGHT_THEME } from '../theme/defaults';
import { resolveChartColor, resolveChartFont } from '../theme/tokens';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface NumerengChartTheme {
  axis: string;
  axisFontSize: number;
  background: string;
  benchmark: string;
  /** Hover crosshair rule colour. */
  crosshair: string;
  focus: string;
  /** Concrete canvas family list for chart text (the token sans). */
  fontFamily: string;
  frame: string;
  grid: string;
  gridOpacity: number;
  /** Every data line's stroke width: NUMERENG_CHART_LINE_WIDTH. */
  lineWidth: number;
  palette: readonly string[];
  tooltipBackground: string;
  tooltipBorder: string;
  tooltipText: string;
}

// --------------------------------------------------------------------------- #
// Subscription
// --------------------------------------------------------------------------- #

const ROOT_ATTRIBUTES = [
  'data-theme',
  'data-style-preset',
  'data-density',
  'data-contrast',
] as const;

// `qf:chart-theme-change` announces a stylesheet swap no root attribute records. Bumping
// a generation in the signature makes the snapshot differ, so subscribers re-render;
// this listener registers at import, before any component subscribes.
let eventGeneration = 0;
let cachedSignature = '';
let cachedTheme: NumerengChartTheme | null = null;
let serverTheme: NumerengChartTheme | null = null;

function getServerTheme(): NumerengChartTheme {
  if (serverTheme === null) serverTheme = resolveTheme('server');
  return serverTheme;
}

const listeners = new Set<() => void>();
let detachShared: (() => void) | null = null;

function notifyAll(): void {
  for (const listener of listeners) listener();
}

if (typeof window !== 'undefined') {
  window.addEventListener('qf:chart-theme-change', () => {
    eventGeneration += 1;
    cachedSignature = '';
    cachedTheme = null;
    notifyAll();
  });
}

function mediaQuery(query: string): MediaQueryList | null {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return null;
  return window.matchMedia(query);
}

// Dark is the package default: only an explicit light preference flips the theme,
// which keeps SSR and jsdom (where no query matches) on the dark defaults.
function colorSchemeSignature(): string {
  return mediaQuery('(prefers-color-scheme: light)')?.matches ? 'light' : 'dark';
}

function signature(): string {
  if (typeof document === 'undefined') return 'server';
  const root = document.documentElement;
  return `${eventGeneration}|${root.getAttribute('data-theme') ?? ''}|${root.getAttribute('data-style-preset') ?? ''}|${root.getAttribute('data-density') ?? ''}|${root.getAttribute('data-contrast') ?? ''}|${colorSchemeSignature()}`;
}

function getThemeSnapshot(): NumerengChartTheme {
  if (typeof document === 'undefined') return getServerTheme();
  const sig = signature();
  if (cachedTheme !== null && sig === cachedSignature) return cachedTheme;
  cachedSignature = sig;
  cachedTheme = resolveTheme(sig);
  return cachedTheme;
}

function subscribe(callback: () => void): () => void {
  if (typeof document === 'undefined') return () => undefined;
  listeners.add(callback);
  if (detachShared === null) {
    const observer = new MutationObserver(notifyAll);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: [...ROOT_ATTRIBUTES],
    });
    const query = mediaQuery('(prefers-color-scheme: dark)');
    query?.addEventListener?.('change', notifyAll);
    detachShared = () => {
      observer.disconnect();
      query?.removeEventListener?.('change', notifyAll);
    };
  }
  return () => {
    listeners.delete(callback);
    if (listeners.size === 0 && detachShared !== null) {
      detachShared();
      detachShared = null;
    }
  };
}

// --------------------------------------------------------------------------- #
// Hook
// --------------------------------------------------------------------------- #

export function useChartTheme(): NumerengChartTheme {
  return useSyncExternalStore(subscribe, getThemeSnapshot, getServerTheme);
}

// --------------------------------------------------------------------------- #
// Resolution
// --------------------------------------------------------------------------- #

// The signature is a parameter, not just a memo key: React Compiler re-derives memo
// dependencies from what a body reads, and a body that only reads `defaults` would
// keep stale colours across a `data-theme` change.
function resolveTheme(themeSignature: string): NumerengChartTheme {
  const defaults = themeSignature.endsWith('|light') ? NUMERENG_LIGHT_THEME : NUMERENG_DARK_THEME;
  const palette = defaults.palette.map((fallback, index) =>
    resolveChartColor(`--numereng-chart-${index + 1}`, fallback),
  );
  return {
    axis: resolveChartColor('--numereng-chart-axis-label', defaults.axisLabel),
    axisFontSize: 12,
    background: resolveChartColor('--numereng-chart-surface', defaults.surface),
    benchmark: resolveChartColor('--numereng-chart-benchmark', defaults.benchmark),
    crosshair: resolveChartColor('--numereng-chart-crosshair', defaults.crosshair),
    focus: resolveChartColor('--numereng-chart-tone-info', defaults.focus),
    fontFamily: resolveChartFont(),
    frame: resolveChartColor('--numereng-chart-axis', defaults.axis),
    grid: resolveChartColor('--numereng-chart-grid', defaults.grid),
    gridOpacity: defaults.gridOpacity,
    lineWidth: NUMERENG_CHART_LINE_WIDTH,
    palette,
    tooltipBackground: resolveChartColor('--numereng-chart-tooltip-bg', defaults.tooltipBackground),
    tooltipBorder: resolveChartColor('--numereng-chart-tooltip-border', defaults.tooltipBorder),
    tooltipText: resolveChartColor('--numereng-chart-tooltip-text', defaults.tooltipText),
  };
}
