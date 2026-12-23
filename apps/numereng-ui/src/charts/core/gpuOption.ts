/**
 * Theme -> ChartGPU option mapping shared by the WebGPU charts. ChartGPU draws the data in
 * plot units (x and y in [0, 1] across the plot) and the horizontal rules under it; axis
 * labels, crosshair and tooltip are DOM overlays, so ChartGPU's own axes, gridlines,
 * labels, legend and tooltip are switched off here.
 *
 * Rules: ChartGPU's 1px gridlines straddle two pixel rows at half strength and its thin
 * annotation lines fade out, so 1px horizontal rules (gridlines, zero and reference lines)
 * are areas one pixel row tall (`gpuHorizontalRule`), placed first so they sit under the data.
 *
 * USAGE:
 *   const grid = gpuHorizontalRule({ unit: 0.5, plotTop, plotHeight, plotWidth, color, opacity });
 *   const option = gpuPlotOption(theme, { grid: insets, series: [grid, ...series] });
 *   const width = gpuStrokeWidth(theme.lineWidth);   // ChartGPU width that reads as 1.5px
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { AnnotationConfig, ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';

import type { NumerengChartTheme } from '../hooks/useChartTheme';
import { resolveCssColor } from '../theme/tokens';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface GpuPlotInsets {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export interface GpuPlotOptionInput {
  /** Plot insets in CSS pixels from the chart edges. */
  grid: GpuPlotInsets;
  series: readonly SeriesConfig[];
  /** X range the series are expressed in; plot units by default. */
  xDomain?: readonly [number, number];
  yDomain?: readonly [number, number];
  /** Filled bands and other ChartGPU annotations, in the series' coordinates. */
  annotations?: readonly AnnotationConfig[];
}

export type Rgba = [number, number, number, number];

export interface GpuHorizontalRuleInput {
  /** Height in plot units, 0 at the bottom and 1 at the top. */
  unit: number;
  /** The plot's offset from the chart top and its size, in CSS pixels. */
  plotTop: number;
  plotHeight: number;
  plotWidth: number;
  /** Any CSS colour; its alpha multiplies `opacity`. */
  color: string;
  opacity: number;
  /** Dash and gap lengths in CSS pixels; solid when omitted. */
  dash?: readonly [number, number] | undefined;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

export const GPU_TRANSPARENT = 'rgba(0, 0, 0, 0)';

/**
 * ChartGPU's anti-aliasing fades about this many pixels of a stroke, so a line drawn this
 * much wider reads as heavy as the canvas line of the requested width.
 */
export const GPU_LINE_AA_ALLOWANCE = 1.5;

// --------------------------------------------------------------------------- #
// Colours
// --------------------------------------------------------------------------- #

const GPU_COLOR_CACHE_LIMIT = 1024;
const gpuColorCache = new Map<string, { color: string; alpha: number }>();

/** `rgba(r, g, b, a)` / `rgb(r, g, b)` (resolveCssColor output) as numbers. */
export function parseCssRgba(color: string): Rgba {
  // Fast non-regex path for canonical comma-separated `rgba(r, g, b, a)` / `rgb(r, g, b)`.
  if (color.charCodeAt(0) === 114 && color.charCodeAt(1) === 103 && color.charCodeAt(2) === 98) {
    const open = color.indexOf('(');
    if (open === 3 || (open === 4 && color.charCodeAt(3) === 97)) {
      const c1 = color.indexOf(',', open + 1);
      if (c1 > open) {
        const c2 = color.indexOf(',', c1 + 1);
        if (c2 > c1) {
          const r = Number.parseFloat(color.slice(open + 1, c1));
          const g = Number.parseFloat(color.slice(c1 + 1, c2));
          const c3 = color.indexOf(',', c2 + 1);
          if (c3 > c2) {
            const b = Number.parseFloat(color.slice(c2 + 1, c3));
            const a = Number.parseFloat(color.slice(c3 + 1));
            if (
              Number.isFinite(r) &&
              Number.isFinite(g) &&
              Number.isFinite(b) &&
              Number.isFinite(a)
            )
              return [r, g, b, a];
          } else {
            const b = Number.parseFloat(color.slice(c2 + 1));
            if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) return [r, g, b, 1];
          }
        }
      }
    }
  }
  const parts = color.match(/-?[\d.]+(?:e-?\d+)?/g)?.map(Number) ?? [];
  return [parts[0] ?? 0, parts[1] ?? 0, parts[2] ?? 0, parts[3] ?? 1];
}

export function rgbaString([r, g, b, a]: Rgba): string {
  return `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${Math.round(a * 1000) / 1000})`;
}

/** A theme or caller colour as the opaque rgb ChartGPU takes plus its alpha, separately. */
export function gpuColor(color: string): { color: string; alpha: number } {
  const resolved = resolveCssColor(color);
  const cached = gpuColorCache.get(resolved);
  if (cached !== undefined) return cached;
  const [r, g, b, a] = parseCssRgba(resolved);
  const entry = { color: rgbaString([r, g, b, 1]), alpha: a };
  if (gpuColorCache.size >= GPU_COLOR_CACHE_LIMIT) gpuColorCache.clear();
  gpuColorCache.set(resolved, entry);
  return entry;
}

// --------------------------------------------------------------------------- #
// Option
// --------------------------------------------------------------------------- #

/**
 * ChartGPU stroke width in CSS pixels. The anti-aliasing fade spans device pixels, so the
 * allowance shrinks with the device pixel ratio; a fixed CSS allowance overdraws on HiDPI.
 */
export function gpuStrokeWidth(width: number, pixelRatio = currentPixelRatio()): number {
  return width > 0 ? width + GPU_LINE_AA_ALLOWANCE / pixelRatio : 0;
}

function currentPixelRatio(): number {
  const ratio = typeof window === 'undefined' ? 1 : window.devicePixelRatio;
  return Number.isFinite(ratio) && ratio > 0 ? ratio : 1;
}

/**
 * A crisp 1px horizontal rule as an area one pixel row tall, on the row ECharts' subpixel
 * snapping puts a 1px line at, in plot units (y domain [0, 1]). Dashes are NaN-broken runs.
 */
export function gpuHorizontalRule({
  unit,
  plotTop,
  plotHeight,
  plotWidth,
  color,
  opacity,
  dash,
}: GpuHorizontalRuleInput): SeriesConfig {
  const row = Math.floor(Math.round((plotTop + (1 - unit) * plotHeight) * 2) / 2) - plotTop;
  const at = (offset: number) => (plotHeight > 0 ? 1 - offset / plotHeight : 0);
  const top = at(row);
  let data: Float32Array;
  if (dash && plotWidth > 0 && dash[0] > 0) {
    const [on, off] = dash;
    const stride = on + off;
    const invW = 1 / plotWidth;
    const onNorm = on * invW;
    const runs = Math.ceil(plotWidth / stride);
    data = new Float32Array(runs * 6);
    for (let run = 0; run < runs; run += 1) {
      const start = run * stride * invW;
      const end = start + onNorm;
      const o = run * 6;
      data[o] = start;
      data[o + 1] = top;
      data[o + 2] = end < 1 ? end : 1;
      data[o + 3] = top;
      data[o + 4] = Number.NaN;
      data[o + 5] = Number.NaN;
    }
  } else {
    data = new Float32Array([0, top, 1, top]);
  }
  const fill = gpuColor(color);
  return {
    type: 'area',
    sampling: 'none',
    data,
    baseline: at(row + 1),
    color: fill.color,
    areaStyle: { color: fill.color, opacity: opacity * fill.alpha },
  };
}

export function gpuPlotOption(
  theme: NumerengChartTheme,
  { grid, series, xDomain = [0, 1], yDomain = [0, 1], annotations }: GpuPlotOptionInput,
): ChartGPUOptions {
  return {
    animation: false,
    antialias: true,
    // Honour the configured stroke width; the default LOD thins dense lines to a hairline.
    performance: { lod: 'strict' },
    legend: { show: false },
    tooltip: { show: false },
    grid: { ...grid },
    theme: {
      backgroundColor: resolveCssColor(theme.background),
      textColor: resolveCssColor(theme.axis),
      axisLineColor: GPU_TRANSPARENT,
      axisTickColor: GPU_TRANSPARENT,
      gridLineColor: GPU_TRANSPARENT,
      colorPalette: theme.palette.map((color) => resolveCssColor(color)),
      fontFamily: theme.fontFamily,
      fontSize: theme.axisFontSize,
    },
    gridLines: { show: false },
    xAxis: {
      type: 'value',
      min: xDomain[0],
      max: xDomain[1],
      tickLength: 0,
      tickFormatter: () => null,
    },
    yAxis: {
      type: 'value',
      min: yDomain[0],
      max: yDomain[1],
      tickLength: 0,
      tickFormatter: () => null,
    },
    annotations: annotations ?? [],
    series,
  };
}
