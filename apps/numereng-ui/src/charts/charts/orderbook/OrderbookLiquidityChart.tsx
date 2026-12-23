/**
 * Order-book liquidity heatmap on WebGPU (ChartGPU): the snapshot x price-bin heatmap,
 * midpoint line or 1-second candles, selected-snapshot marker, right-rail legend, tooltip,
 * click and arrow-key selection. ChartGPU draws the heatmap and series; axis labels, legend,
 * crosshair and tooltip are DOM overlays.
 *
 * USAGE:
 *   import { OrderbookLiquidityChart } from 'numereng-ui/charts/orderbook';
 *   <OrderbookLiquidityChart data={heatmap} selectedIndex={0} onSelect={select} />
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import type { ChartGPUOptions, SeriesConfig } from '@chartgpu/chartgpu';
import { type PointerEvent, useMemo, useRef, useState } from 'react';

import { ChartState } from '../../components/ChartState';
import { NumerengGpuChart } from '../../core/NumerengGpuChart';
import { type NumerengChartTheme, useChartTheme } from '../../hooks/useChartTheme';
import { resolveCssColor } from '../../theme/tokens';
import { LiquidityLegend } from './liquidityLegend';
import {
  buildLiquidityGrid,
  candleTooltipHtml,
  cellTooltipHtml,
  formatTime,
  LIQUIDITY_MAX_GRID_SIDE,
  type LiquidityGrid,
  liquidityAxisTicks,
  liquidityColorField,
  liquidityColorStops,
  liquidityColumnAt,
  liquidityGridFits,
  liquidityHitAt,
  liquidityPriceTicks,
  snapshotTooltipHtml,
} from './liquidityModel';
import type { OrderbookLiquidityChartProps } from './orderbookTypes';

import './orderbook.css';

// --------------------------------------------------------------------------- #
// Geometry
// --------------------------------------------------------------------------- #

/** The ECharts renderer's grid; the right inset is the legend rail. */
const PLOT_INSET = { left: 88, right: 110, top: 24, bottom: 52 } as const;
/** Cursor offset of the readout, as ECharts places an item tooltip. */
const TOOLTIP_GAP = 20;
/** Extra CSS px for the midpoint line so ChartGPU's soft AA edge matches the canvas line. */
const LINE_AA_ALLOWANCE = 1.5;
/** The reference's candle border width in CSS px. */
const CANDLE_BORDER_PX = 1.25;
const TRANSPARENT = 'rgba(0, 0, 0, 0)';

interface PlotFrame {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** CSS left offset of a plot-width fraction; resolves against the live chart width. */
function plotLeftCss(fraction: number): string {
  return `calc(${PLOT_INSET.left}px + (100% - ${PLOT_INSET.left + PLOT_INSET.right}px) * ${fraction})`;
}

function plotFrame(host: HTMLElement): PlotFrame {
  return {
    left: PLOT_INSET.left,
    top: PLOT_INSET.top,
    width: Math.max(1, host.clientWidth - PLOT_INSET.left - PLOT_INSET.right),
    height: Math.max(1, host.clientHeight - PLOT_INSET.top - PLOT_INSET.bottom),
  };
}

// --------------------------------------------------------------------------- #
// Option construction
// --------------------------------------------------------------------------- #

interface OptionInput {
  grid: LiquidityGrid;
  data: OrderbookLiquidityChartProps['data'];
  theme: NumerengChartTheme;
  colormap: string[];
  field: ReturnType<typeof liquidityColorField>;
  /** Price per CSS pixel of plot height; 0 until the chart has been measured. */
  pricePerPixel: number;
}

function buildOption({
  grid,
  data,
  theme,
  colormap,
  field,
  pricePerPixel,
}: OptionInput): ChartGPUOptions {
  const yMin = data.price_min;
  const yMax = data.price_min + data.price_step * data.price_bins;
  const paletteFirst = resolveCssColor(theme.palette[0] ?? theme.axis);
  const heatmap: SeriesConfig = {
    type: 'heatmap',
    name: 'Liquidity',
    data: {
      xStart: grid.xStart,
      xStep: grid.xStep,
      yStart: grid.yStart,
      yStep: grid.yStep,
      columns: grid.columns,
      rows: grid.rows,
      z: field.z,
    },
    colormap,
    zMin: field.zMin,
    zMax: field.zMax,
    nullHandling: 'transparent',
  };
  const overlay: SeriesConfig =
    grid.mode === 'candles'
      ? {
          type: 'candlestick',
          name: '1s candles',
          sampling: 'none',
          priceLabel: false,
          barWidth: '80%',
          itemStyle: {
            upColor: resolveCssColor(theme.tooltipText),
            downColor: resolveCssColor(theme.axis),
            upBorderColor: resolveCssColor(theme.tooltipText),
            downBorderColor: resolveCssColor(theme.tooltipText),
            borderWidth: CANDLE_BORDER_PX,
          },
          data: grid.candles.map((candle) => {
            // ECharts strokes each body with a 1.25px border, so a flat candle still reads
            // as a bar; ChartGPU draws bodies unstroked, so pad them by the same amount.
            const pad = (CANDLE_BORDER_PX / 2) * pricePerPixel;
            const rising = candle.close >= candle.open;
            const open = candle.open + (rising ? -pad : pad);
            const close = candle.close + (rising ? pad : -pad);
            return [
              grid.xStart + (candle.index + 0.5) * grid.xStep,
              open,
              close,
              Math.min(candle.low, open, close),
              Math.max(candle.high, open, close),
            ] as const;
          }),
        }
      : {
          type: 'line',
          name: 'Midpoint',
          sampling: 'none',
          color: paletteFirst,
          // ChartGPU's anti-aliasing fades about 1.5px of a quad line; widen it to read as
          // heavy as the canvas line it replaces.
          lineStyle: { color: paletteFirst, width: theme.lineWidth + LINE_AA_ALLOWANCE },
          data: grid.midpoint,
        };
  return {
    animation: false,
    antialias: true,
    // Honour the configured line width; the default LOD may thin dense lines to a hairline.
    performance: { lod: 'strict' },
    legend: { show: false },
    tooltip: { show: false },
    grid: { ...PLOT_INSET },
    theme: {
      backgroundColor: resolveCssColor(theme.background),
      textColor: resolveCssColor(theme.axis),
      // Both axis lines read this colour; the x rule is a DOM overlay, the y rule is hidden.
      axisLineColor: TRANSPARENT,
      axisTickColor: TRANSPARENT,
      gridLineColor: resolveCssColor(theme.grid),
      colorPalette: theme.palette.map((color) => resolveCssColor(color)),
      fontFamily: theme.fontFamily,
      fontSize: theme.axisFontSize,
    },
    gridLines: {
      show: true,
      opacity: theme.gridOpacity,
      horizontal: { show: true, color: resolveCssColor(theme.grid) },
      vertical: false,
    },
    xAxis: {
      type: 'time',
      min: grid.xMin,
      max: grid.xMax,
      tickLength: 0,
      // X labels are DOM (liquidityAxisTicks) so they follow ECharts' tick intervals.
      tickFormatter: () => null,
    },
    yAxis: {
      type: 'value',
      min: yMin,
      max: yMax,
      tickLength: 0,
      // Labels are DOM (liquidityPriceTicks); this count puts the grid lines on them.
      tickCount: liquidityPriceTicks(yMin, yMax).tickCount,
      tickFormatter: () => null,
    },
    series: [heatmap, overlay],
  };
}

// --------------------------------------------------------------------------- #
// Component
// --------------------------------------------------------------------------- #

export function OrderbookLiquidityChart({
  data,
  selectedIndex,
  onSelect,
  candles,
  ariaLabel = 'Orderbook liquidity',
  sizeLabel = 'Size (provider units)',
  scaleMode = 'relative',
  historicalScale,
}: OrderbookLiquidityChartProps) {
  const theme = useChartTheme();
  const crosshairRef = useRef<HTMLDivElement | null>(null);
  const tooltipRef = useRef<HTMLDivElement | null>(null);
  const indicatorRef = useRef<HTMLSpanElement | null>(null);
  const grid = useMemo(() => buildLiquidityGrid(data, candles), [data, candles]);
  const field = useMemo(
    () => liquidityColorField(grid, scaleMode, historicalScale),
    [grid, scaleMode, historicalScale],
  );
  const colormap = useMemo(() => liquidityColorStops(theme, scaleMode), [theme, scaleMode]);
  // Only candles need the plot's price scale; time mode never rebuilds its option on resize.
  const [plotHeight, setPlotHeight] = useState(0);
  const pricePerPixel =
    grid.mode === 'candles' && plotHeight > 0
      ? (data.price_step * data.price_bins) / plotHeight
      : 0;
  const option = useMemo(
    () => buildOption({ grid, data, theme, colormap, field, pricePerPixel }),
    [grid, data, theme, colormap, field, pricePerPixel],
  );
  const ticks = useMemo(() => liquidityAxisTicks(grid), [grid]);
  const priceTicks = useMemo(
    () =>
      liquidityPriceTicks(data.price_min, data.price_min + data.price_step * data.price_bins).ticks,
    [data.price_min, data.price_step, data.price_bins],
  );

  if (
    scaleMode === 'historical' &&
    (!historicalScale || historicalScale.priceStep !== data.price_step)
  ) {
    return (
      <ChartState
        status="error"
        message="Historical scale requires a baseline calibrated with the same price-bin width."
      />
    );
  }
  if (!liquidityGridFits(grid)) {
    return (
      <ChartState
        status="error"
        message={`This window needs a ${grid.columns} x ${grid.rows} grid; the WebGPU heatmap draws at most ${LIQUIDITY_MAX_GRID_SIDE} per side.`}
      />
    );
  }

  const yMin = data.price_min;
  const yMax = data.price_min + data.price_step * data.price_bins;
  const selectedBook = grid.mode === 'time' ? data.snapshots[selectedIndex] : undefined;
  const selectedPill = selectedBook
    ? {
        at: (selectedBook.timestamp * 1000 - grid.origin - grid.xMin) / (grid.xMax - grid.xMin),
        label: formatTime(selectedBook.timestamp),
      }
    : null;
  const toData = (frame: PlotFrame, px: number, py: number) => ({
    x: grid.xMin + ((px - frame.left) / frame.width) * (grid.xMax - grid.xMin),
    y: yMax - ((py - frame.top) / frame.height) * (yMax - yMin),
  });
  const toPx = (frame: PlotFrame, x: number, y: number) => ({
    px: frame.left + ((x - grid.xMin) / (grid.xMax - grid.xMin)) * frame.width,
    py: frame.top + ((yMax - y) / (yMax - yMin)) * frame.height,
  });

  const cellSize = (hit: { row: number; column: number }) => {
    const value = grid.size[hit.row * grid.columns + hit.column];
    return value === undefined || Number.isNaN(value) ? null : value;
  };

  /** The readout under a pointer, the snapshot it selects, and where the crosshair sits. */
  const resolve = (host: HTMLElement, px: number, py: number) => {
    const frame = plotFrame(host);
    const inside =
      px >= frame.left &&
      px <= frame.left + frame.width &&
      py >= frame.top &&
      py <= frame.top + frame.height;
    if (!inside) return null;
    const { x, y } = toData(frame, px, py);
    const column = liquidityColumnAt(grid, x);
    if (grid.mode === 'candles') {
      const candle = grid.candles.find((entry) => entry.index === column);
      const center = toPx(frame, grid.xStart + (column + 0.5) * grid.xStep, y).px;
      if (candle) {
        const half = (0.8 * frame.width) / grid.columns / 2;
        const top = toPx(frame, x, candle.high).py - 2;
        const bottom = toPx(frame, x, candle.low).py + 2;
        if (Math.abs(px - center) <= Math.max(half, 2) && py >= top && py <= bottom)
          return {
            crosshair: center,
            html: candleTooltipHtml(grid, candle, sizeLabel),
            select: null,
            size: null,
          };
      }
      const hit = liquidityHitAt(grid, x, y);
      return {
        crosshair: center,
        html: hit
          ? cellTooltipHtml(grid, data, hit, { scaleMode, sizeLabel, historicalScale })
          : null,
        select: hit?.snapshot ?? null,
        size: hit ? cellSize(hit) : null,
      };
    }
    // One fixed readout for the snapshot column under the pointer, line or cell alike.
    const snapshot = grid.columnSnapshot[column] ?? -1;
    const row = Math.floor((y - grid.yStart) / grid.yStep);
    const hit = liquidityHitAt(grid, x, y);
    return {
      crosshair: px,
      html: snapshotTooltipHtml(grid, data, column, row, {
        scaleMode,
        sizeLabel,
        historicalScale,
      }),
      select: snapshot >= 0 ? snapshot : null,
      size: hit ? cellSize(hit) : null,
    };
  };

  const hide = () => {
    if (crosshairRef.current) crosshairRef.current.style.display = 'none';
    if (tooltipRef.current) tooltipRef.current.style.display = 'none';
    if (indicatorRef.current) indicatorRef.current.style.display = 'none';
  };

  const indicate = (size: number | null) => {
    const indicator = indicatorRef.current;
    if (!indicator) return;
    if (size === null || scaleMode === 'historical') {
      indicator.style.display = 'none';
      return;
    }
    const share = Math.max(0, Math.min(1, size / grid.maximum));
    indicator.style.display = 'block';
    indicator.style.top = `${(1 - share) * 100}%`;
    indicator.style.background = colormap[1 + Math.round(share * (colormap.length - 2))] ?? '';
    indicator.dataset.value = size.toLocaleString(undefined, { maximumFractionDigits: 2 });
  };

  const pointer = (event: PointerEvent<HTMLDivElement>) => {
    const host = event.currentTarget;
    const rect = host.getBoundingClientRect();
    return { host, px: event.clientX - rect.left, py: event.clientY - rect.top };
  };

  const handleMove = (event: PointerEvent<HTMLDivElement>) => {
    const { host, px, py } = pointer(event);
    const result = resolve(host, px, py);
    const crosshair = crosshairRef.current;
    const tooltip = tooltipRef.current;
    if (!result || !crosshair || !tooltip) {
      hide();
      return;
    }
    const frame = plotFrame(host);
    indicate(result.size);
    crosshair.style.display = 'block';
    crosshair.style.transform = `translateX(${Math.round(result.crosshair)}px)`;
    crosshair.style.top = `${frame.top}px`;
    crosshair.style.height = `${frame.height}px`;
    if (!result.html) {
      tooltip.style.display = 'none';
      return;
    }
    tooltip.innerHTML = result.html;
    tooltip.style.display = 'block';
    const width = tooltip.offsetWidth;
    const height = tooltip.offsetHeight;
    let left = px + TOOLTIP_GAP;
    let top = py + TOOLTIP_GAP;
    if (left + width > host.clientWidth) left = px - TOOLTIP_GAP - width;
    if (top + height > host.clientHeight) top = py - TOOLTIP_GAP - height;
    tooltip.style.transform = `translate(${Math.max(0, left)}px, ${Math.max(0, top)}px)`;
  };

  return (
    <NumerengGpuChart
      option={option}
      height={candles ? '100%' : undefined}
      ariaLabel={
        candles
          ? `${ariaLabel} heatmap with provisional 1-second candles. ${scaleMode} size scale.`
          : `${ariaLabel} heatmap. ${scaleMode} size scale. Selected ${formatTime(data.snapshots[selectedIndex]?.timestamp ?? 0)} UTC. Click a cell to inspect depth. Left and right arrows select timestamps.`
      }
      interactive={Boolean(onSelect)}
      onPointerMove={handleMove}
      onPointerLeave={hide}
      onResize={(_width, height) =>
        setPlotHeight(Math.max(1, height - PLOT_INSET.top - PLOT_INSET.bottom))
      }
      onClick={(event) => {
        if (!onSelect) return;
        const rect = event.currentTarget.getBoundingClientRect();
        const result = resolve(
          event.currentTarget,
          event.clientX - rect.left,
          event.clientY - rect.top,
        );
        if (result?.select != null && data.snapshots[result.select]) onSelect(result.select);
      }}
      onKeyDown={(event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        onSelect?.(
          Math.max(
            0,
            Math.min(
              data.snapshots.length - 1,
              selectedIndex + (event.key === 'ArrowLeft' ? -1 : 1),
            ),
          ),
        );
      }}
    >
      <div
        className="numereng-ob-axis-line"
        aria-hidden="true"
        style={{
          left: PLOT_INSET.left,
          right: PLOT_INSET.right,
          bottom: PLOT_INSET.bottom,
          background: theme.frame,
        }}
      />
      {priceTicks.map((tick) => (
        <span
          key={tick.at}
          className="numereng-ob-axis-label numereng-ob-price-label"
          aria-hidden="true"
          style={{
            right: `calc(100% - ${PLOT_INSET.left - 8}px)`,
            top: `calc(${PLOT_INSET.top}px + (100% - ${PLOT_INSET.top + PLOT_INSET.bottom}px) * ${1 - tick.at})`,
          }}
        >
          {tick.label}
        </span>
      ))}
      {ticks.map((tick) => (
        <span
          key={tick.at}
          className="numereng-ob-axis-label"
          aria-hidden="true"
          style={{ left: plotLeftCss(tick.at), top: `calc(100% - ${PLOT_INSET.bottom - 8}px)` }}
        >
          {tick.label}
        </span>
      ))}
      {selectedPill ? (
        <div
          className="numereng-ob-selected-line"
          aria-hidden="true"
          style={{
            left: plotLeftCss(selectedPill.at),
            top: PLOT_INSET.top,
            bottom: PLOT_INSET.bottom,
            color: theme.axis,
          }}
        />
      ) : null}
      {selectedPill ? (
        <span
          className="numereng-ob-selected-label"
          aria-hidden="true"
          style={{
            left: plotLeftCss(selectedPill.at),
            top: PLOT_INSET.top - 6,
            color: theme.tooltipText,
            background: theme.tooltipBackground,
          }}
        >
          {selectedPill.label}
        </span>
      ) : null}
      <div
        ref={crosshairRef}
        className="numereng-ob-crosshair"
        aria-hidden="true"
        style={{ borderLeftColor: theme.crosshair }}
      />
      <LiquidityLegend
        theme={theme}
        scaleMode={scaleMode === 'historical' && historicalScale ? 'historical' : 'relative'}
        maximum={grid.maximum}
        indicatorRef={indicatorRef}
      />
      <div ref={tooltipRef} className="numereng-ob-tooltip" role="tooltip" />
    </NumerengGpuChart>
  );
}
