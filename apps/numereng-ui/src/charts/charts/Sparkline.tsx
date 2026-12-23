/**
 * Caller-sized compact line chart on WebGPU: one line over a category x (points at band
 * centres) and a nice-rounded value y, with a ringed dot on the latest value.
 *
 * USAGE:
 *   <Sparkline values={[1, 2, null]} height={32} />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions } from '@chartgpu/chartgpu';
import { useMemo, useState } from 'react';

import { niceValueScale, valueUnit } from '../core/axisScale';
import { extendPolylineEnds, linePolyline } from '../core/gpuGeometry';
import { gpuColor, gpuPlotOption, gpuStrokeWidth } from '../core/gpuOption';
import { NumerengGpuChart } from '../core/NumerengGpuChart';
import { type NumerengChartTheme, useChartTheme } from '../hooks/useChartTheme';
import type { NumerengInterpolation } from './interpolation';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export interface SparklineProps {
  values: readonly (number | null)[];
  height: number | string;
  className?: string | undefined;
  ariaLabel?: string | undefined;
  /** How the line joins its points; linear by default. A caller that smooths adds a "Smoothed" ChartNote. */
  interpolation?: NumerengInterpolation | undefined;
}

interface SparklineShape {
  /** Plot-unit polyline, NaN breaks at null values. */
  line: Float32Array;
  /** The latest finite point in plot units, for the end dot. */
  last: readonly [number, number] | null;
}

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** Room on the right and vertically so the end dot is never clipped. */
const GRID = { top: 4, right: 4, bottom: 4, left: 2 } as const;
/** ECharts' 5px symbol with a 1.5px surface border stroked on its edge: 6.5px across. */
const END_DOT_SIZE = 5;
const END_DOT_RING = 1.5;
const END_DOT_OUTER = END_DOT_SIZE + END_DOT_RING;
const END_DOT_FILL_RADIUS = (END_DOT_SIZE - END_DOT_RING) / 2;
/** CSS pixels the GPU viewport extends past the plot, as ECharts widens its line clip. */
const CLIP_BLEED = 1;

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

/** ECharts' category x with boundary gaps and a `scale: true` value y, in plot units. */
function sparklineShape(
  values: readonly (number | null)[],
  mode: NumerengInterpolation,
): SparklineShape {
  const count = values.length;
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (const value of values) {
    if (value == null || !Number.isFinite(value)) continue;
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  if (!(high >= low)) return { line: new Float32Array(0), last: null };
  const scale = niceValueScale({ extent: [low, high] });
  const xs = new Float64Array(count);
  const ys = new Float64Array(count);
  let last: [number, number] | null = null;
  for (let index = 0; index < count; index += 1) {
    const value = values[index];
    xs[index] = (index + 0.5) / count;
    ys[index] = value != null && Number.isFinite(value) ? valueUnit(scale, value) : Number.NaN;
    if (!Number.isNaN(ys[index] as number)) last = [xs[index] as number, ys[index] as number];
  }
  return { line: linePolyline(xs, ys, mode), last };
}

function sparklineOption(
  theme: NumerengChartTheme,
  shape: SparklineShape,
  size: readonly [number, number],
): ChartGPUOptions {
  const plotWidth = size[0] - GRID.left - GRID.right;
  const plotHeight = size[1] - GRID.top - GRID.bottom;
  const bleedX = plotWidth > 0 ? CLIP_BLEED / plotWidth : 0;
  const bleedY = plotHeight > 0 ? CLIP_BLEED / plotHeight : 0;
  const stroke = gpuColor(theme.palette[0] ?? theme.axis);
  return gpuPlotOption(theme, {
    grid: {
      top: GRID.top - CLIP_BLEED,
      right: GRID.right - CLIP_BLEED,
      bottom: GRID.bottom - CLIP_BLEED,
      left: GRID.left - CLIP_BLEED,
    },
    xDomain: [-bleedX, 1 + bleedX],
    yDomain: [-bleedY, 1 + bleedY],
    series:
      shape.line.length >= 4
        ? [
            {
              type: 'line',
              sampling: 'none',
              // ECharts drew this line with round caps, half the stroke past each end.
              data: extendPolylineEnds(shape.line, plotWidth, plotHeight, theme.lineWidth),
              color: stroke.color,
              lineStyle: {
                width: gpuStrokeWidth(theme.lineWidth),
                color: stroke.color,
                opacity: stroke.alpha,
              },
            },
          ]
        : [],
  });
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function Sparkline({
  values,
  height,
  className,
  ariaLabel = 'Trend sparkline',
  interpolation = 'linear',
}: SparklineProps) {
  const theme = useChartTheme();
  const [size, setSize] = useState<readonly [number, number]>([0, 0]);
  const shape = useMemo(() => sparklineShape(values, interpolation), [interpolation, values]);
  const option = useMemo(() => sparklineOption(theme, shape, size), [shape, size, theme]);
  const plotWidth = size[0] - GRID.left - GRID.right;
  const plotHeight = size[1] - GRID.top - GRID.bottom;
  return (
    <NumerengGpuChart
      option={option}
      height={height}
      ariaLabel={ariaLabel}
      className={className}
      onResize={(width, nextHeight) =>
        setSize((current) =>
          current[0] === width && current[1] === nextHeight ? current : [width, nextHeight],
        )
      }
    >
      {shape.last && plotWidth > 0 && plotHeight > 0 ? (
        // The end dot anchors the eye on the latest value, the reading a sparkline is for.
        <div className="numereng-gpu-overlay" aria-hidden="true">
          <div
            className="numereng-gpu-dot"
            style={{
              width: END_DOT_OUTER,
              height: END_DOT_OUTER,
              margin: -END_DOT_OUTER / 2,
              // A gradient ring: CSS borders snap 1.5px down to a whole device pixel.
              background: `radial-gradient(circle closest-side, ${theme.palette[0]} ${
                END_DOT_FILL_RADIUS - 0.5
              }px, ${theme.background} ${END_DOT_FILL_RADIUS + 0.5}px)`,
              transform: `translate(${GRID.left + shape.last[0] * plotWidth}px, ${
                GRID.top + (1 - shape.last[1]) * plotHeight
              }px)`,
            }}
          />
        </div>
      ) : null}
    </NumerengGpuChart>
  );
}
