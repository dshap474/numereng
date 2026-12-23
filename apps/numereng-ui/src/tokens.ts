/**
 * Design token readers for JS consumers of CSS @theme variables.
 *
 * USAGE:
 *   import { CHART_PALETTE_VARS } from 'numereng-ui';
 *   const color = `var(${CHART_PALETTE_VARS[0]})`;
 *   applyNumerengTheme('slate');
 */

// --------------------------------------------------------------------------- #
// Chart palette
// --------------------------------------------------------------------------- #

export const CHART_PALETTE_VARS = [
  '--color-chart-1',
  '--color-chart-2',
  '--color-chart-3',
  '--color-chart-4',
  '--color-chart-5',
  '--color-chart-6',
  '--color-chart-7',
  '--color-chart-8',
  '--color-chart-9',
  '--color-chart-10',
  '--color-chart-11',
  '--color-chart-12',
  '--color-chart-13',
  '--color-chart-14',
  '--color-chart-15',
  '--color-chart-16',
  '--color-chart-17',
  '--color-chart-18',
  '--color-chart-19',
  '--color-chart-20',
] as const;

// --------------------------------------------------------------------------- #
// Theme palettes
// --------------------------------------------------------------------------- #

/** Palettes selectable through `data-theme` on <html>; `sand` is the legacy id for the default cool neutral (no attribute). */
export const NUMERENG_THEMES = [
  { id: 'sand', label: 'Numereng' },
  { id: 'slate', label: 'Slate' },
  { id: 'graphite', label: 'Graphite' },
  { id: 'amethyst', label: 'Amethyst' },
] as const;

export type NumerengThemeId = (typeof NUMERENG_THEMES)[number]['id'];

export const NUMERENG_DEFAULT_THEME: NumerengThemeId = 'sand';

export function isNumerengThemeId(value: unknown): value is NumerengThemeId {
  return NUMERENG_THEMES.some((theme) => theme.id === value);
}

/** Set the palette on <html>; the default removes the attribute. */
export function applyNumerengTheme(theme: NumerengThemeId): void {
  const root = document.documentElement;
  if (theme === NUMERENG_DEFAULT_THEME) root.removeAttribute('data-theme');
  else root.setAttribute('data-theme', theme);
}
