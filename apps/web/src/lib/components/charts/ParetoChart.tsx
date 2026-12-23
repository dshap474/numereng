import { type ChartState, ScatterChart, Tooltip } from 'numereng-ui/charts/numeric';
import { Fragment, useId, useMemo, useState } from 'react';
import { renderSlot } from '$lib/react/view';

type ColorMode = 'default' | 'model' | 'target';
type EntityType = 'run' | 'hpo_best' | 'ensemble';
type MetricMode = 'payout' | 'native';
interface Run {
  run_id: string;
  config_name?: string;
  corr_mean?: number | null;
  mmc_mean?: number | null;
  corr_payout_mean?: number | null;
  mmc_payout_mean?: number | null;
  model_type: string;
  seed?: number | null;
  target: string;
  entity_type?: EntityType;
  corr_sharpe?: number | null;
  mmc_coverage_ratio_rows?: number | null;
  bmc_mean?: number | null;
  bmc_last_200_eras_mean?: number | null;
  max_drawdown?: number | null;
}
interface Props {
  runs: Run[];
  height?: number;
  colorMode?: ColorMode;
  metricMode?: MetricMode;
  showIsoLines?: boolean;
  corrWeight?: number;
  mmcWeight?: number;
  className?: string;
}
export default function ParetoChart(props: Props) {
  function formatModelName(value: string): string {
    const normalized = value.replace(/[_-]+/g, ' ').trim();
    if (!normalized) return 'Unknown';
    return normalized
      .split(/\s+/)
      .map((part) => {
        const lower = part.toLowerCase();
        if (lower === 'lgbm') return 'LGBM';
        if (lower === 'xgboost') return 'XGBoost';
        if (lower === 'hpo') return 'HPO';
        return part.charAt(0).toUpperCase() + part.slice(1).toLowerCase();
      })
      .join(' ');
  }
  function opPrefix(entityType: EntityType | undefined): string {
    if (entityType === 'ensemble') return 'Ensemble';
    if (entityType === 'hpo_best') return 'HPO';
    return 'Run';
  }
  function formatLabel(key: string, mode: ColorMode): string {
    if (mode === 'target') {
      return formatTargetName(key);
    }
    return key;
  }
  function formatTargetName(value: string): string {
    const stripped = value.replace(/^target_/, '');
    const parts = stripped
      .split(/[_\s-]+/)
      .map((part) => part.trim())
      .filter(Boolean);
    if (parts.length === 0) return value;
    const maybeDay = parts[parts.length - 1];
    const hasNumericSuffix = /^\d+$/.test(maybeDay);
    const nameParts = hasNumericSuffix ? parts.slice(0, -1) : parts;
    const daySuffix = hasNumericSuffix ? ` ${maybeDay}` : '';
    const name = nameParts.map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join(' ');
    return `${name}${daySuffix}`.trim();
  }
  function corrValue(run: Run): number | null {
    const value = metricMode === 'native' ? run.corr_mean : run.corr_payout_mean;
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  }
  function mmcValue(run: Run): number | null {
    const value = metricMode === 'native' ? run.mmc_mean : run.mmc_payout_mean;
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  }
  function _tooltipTitle(run: Run): string {
    const base = `${run.model_type} · ${run.target}`;
    return run.seed == null ? base : `${base} · seed ${run.seed}`;
  }
  function computeBands(
    xMin: number,
    xMax: number,
    yMin: number,
    yMax: number,
    isos: number[],
    wX: number,
    wY: number,
    xScale: (v: number) => number,
    yScale: (v: number) => number,
  ): {
    points: string;
    even: boolean;
  }[] {
    const cornerC = (x: number, y: number) => wX * x + wY * y;
    const cMin = Math.min(
      cornerC(xMin, yMin),
      cornerC(xMax, yMin),
      cornerC(xMin, yMax),
      cornerC(xMax, yMax),
    );
    const cMax = Math.max(
      cornerC(xMin, yMin),
      cornerC(xMax, yMin),
      cornerC(xMin, yMax),
      cornerC(xMax, yMax),
    );
    const sortedIso = [...isos]
      .filter((value) => Number.isFinite(value))
      .sort((a, b) => a - b)
      .filter((value) => value > cMin + 1e-9 && value < cMax - 1e-9);
    const extended = [cMin, ...sortedIso, cMax];
    function lineRectIntersections(C: number): [number, number][] {
      const pts: [number, number][] = [];
      const yAtXMin = (C - wX * xMin) / wY;
      if (yAtXMin >= yMin - 1e-9 && yAtXMin <= yMax + 1e-9)
        pts.push([xMin, Math.max(yMin, Math.min(yMax, yAtXMin))]);
      const yAtXMax = (C - wX * xMax) / wY;
      if (yAtXMax >= yMin - 1e-9 && yAtXMax <= yMax + 1e-9)
        pts.push([xMax, Math.max(yMin, Math.min(yMax, yAtXMax))]);
      const xAtYMin = (C - wY * yMin) / wX;
      if (xAtYMin > xMin + 1e-9 && xAtYMin < xMax - 1e-9) pts.push([xAtYMin, yMin]);
      const xAtYMax = (C - wY * yMax) / wX;
      if (xAtYMax > xMin + 1e-9 && xAtYMax < xMax - 1e-9) pts.push([xAtYMax, yMax]);
      return pts;
    }
    function side(C: number, x: number, y: number) {
      return wX * x + wY * y - C;
    }
    const corners: [number, number][] = [
      [xMin, yMin],
      [xMax, yMin],
      [xMax, yMax],
      [xMin, yMax],
    ];
    const bands: {
      points: string;
      even: boolean;
    }[] = [];
    for (let i = 0; i < extended.length - 1; i++) {
      const cLo = extended[i];
      const cHi = extended[i + 1];
      const verts: [number, number][] = [
        ...lineRectIntersections(cLo),
        ...lineRectIntersections(cHi),
      ];
      for (const c of corners) {
        const s = side(cLo, c[0], c[1]);
        const sHi = side(cHi, c[0], c[1]);
        if (s >= -1e-9 && sHi <= 1e-9) verts.push(c);
      }
      if (verts.length < 3) continue;
      let cx = 0,
        cy = 0;
      for (const v of verts) {
        cx += v[0];
        cy += v[1];
      }
      cx /= verts.length;
      cy /= verts.length;
      verts.sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
      const pts = verts.map(([x, y]) => `${xScale(x)},${yScale(y)}`).join(' ');
      bands.push({
        points: pts,
        even: i % 2 === 0,
      });
    }
    return bands;
  }
  const {
    runs,
    height,
    colorMode = 'default',
    metricMode = 'payout',
    showIsoLines = false,
    corrWeight = 0.75,
    mmcWeight = 2.25,
    className,
  } = props;
  const PALETTE = [
    '#d44030',
    '#5868b0',
    '#2e9e5e',
    '#a04aaf',
    '#c9a52e',
    '#3a9a8e',
    '#c04030',
    '#4a9ec2',
    '#7daa30',
    '#a03a6e',
    '#b88a24',
    '#2e5a7a',
    '#48a850',
    '#c46040',
    '#6060b8',
    '#38906a',
    '#c89430',
    '#4878a8',
    '#a8a030',
    '#3a8e88',
  ];
  let [highlightedSeries, updateHighlightedSeries] = useState<string | null>(() => null);
  const clipId = useId();
  const corrAxisLabel = useMemo(
    () => (metricMode === 'native' ? 'CORR' : 'CORR (Payout Target)'),
    [metricMode],
  );
  const mmcAxisLabel = useMemo(
    () => (metricMode === 'native' ? 'MMC' : 'MMC (Payout Target)'),
    [metricMode],
  );
  const corrTooltipLabel = useMemo(
    () => (metricMode === 'native' ? 'CORR' : 'CORR (Payout)'),
    [metricMode],
  );
  const mmcTooltipLabel = useMemo(
    () => (metricMode === 'native' ? 'MMC' : 'MMC (Payout)'),
    [metricMode],
  );
  const emptyStateLabel = useMemo(
    () => (metricMode === 'native' ? 'No native CORR/MMC data' : 'No payout-target CORR/MMC data'),
    [metricMode],
  );

  // --------------------------------------------------------------------------- //
  // Series grouping (independent of hover state)
  // --------------------------------------------------------------------------- //
  const seriesConfig = useMemo(() => {
    if (colorMode === 'default') return undefined;
    const groups = new Map<
      string,
      {
        label: string;
        data: Run[];
      }
    >();
    for (const run of runs) {
      const key =
        colorMode === 'model' ? `${opPrefix(run.entity_type)}::${run.model_type}` : run.target;
      const label =
        colorMode === 'model'
          ? `${opPrefix(run.entity_type)}: ${formatModelName(run.model_type)}`
          : formatLabel(run.target, colorMode);
      if (!groups.has(key))
        groups.set(key, {
          label,
          data: [],
        });
      groups.get(key)?.data.push(run);
    }
    const sortedKeys = [...groups.keys()].sort();
    return sortedKeys.map((key, i) => ({
      key,
      label: groups.get(key)?.label,
      data: groups.get(key)?.data,
      color: PALETTE[i % PALETTE.length],
    }));
  }, [colorMode, runs]);
  const isoValues = useMemo(() => {
    if (!showIsoLines || runs.length === 0) return [];
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const run of runs) {
      const corr = corrValue(run);
      const mmc = mmcValue(run);
      if (corr == null || mmc == null) continue;
      xMin = Math.min(xMin, corr);
      xMax = Math.max(xMax, corr);
      yMin = Math.min(yMin, mmc);
      yMax = Math.max(yMax, mmc);
    }
    const xRange = xMax - xMin;
    const yRange = yMax - yMin;
    const xPad = Math.max(xRange * 0.08, 0.00035);
    const yPad = Math.max(yRange * 0.1, 0.00035);
    const domXMin = xMin - xPad;
    const domXMax = xMax + xPad;
    const domYMin = yMin - yPad;
    const domYMax = yMax + yPad;
    const cornerC = (x: number, y: number) => corrWeight * x + mmcWeight * y;
    const cMin = Math.min(
      cornerC(domXMin, domYMin),
      cornerC(domXMax, domYMin),
      cornerC(domXMin, domYMax),
      cornerC(domXMax, domYMax),
    );
    const cMax = Math.max(
      cornerC(domXMin, domYMin),
      cornerC(domXMax, domYMin),
      cornerC(domXMin, domYMax),
      cornerC(domXMax, domYMax),
    );
    if (!Number.isFinite(cMin) || !Number.isFinite(cMax)) return [];
    if (Math.abs(cMax - cMin) < 1e-12) return [cMin];
    const lineCount = 6;
    const step = (cMax - cMin) / (lineCount + 1);
    const values: number[] = [];
    for (let i = 1; i <= lineCount; i++) {
      values.push(cMin + i * step);
    }
    return values;
  }, [showIsoLines, runs, metricMode, corrWeight, mmcWeight]);
  const paddedDomains = useMemo(() => {
    if (runs.length === 0) return null;
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const run of runs) {
      const corr = corrValue(run);
      const mmc = mmcValue(run);
      if (corr == null || mmc == null) continue;
      xMin = Math.min(xMin, corr);
      xMax = Math.max(xMax, corr);
      yMin = Math.min(yMin, mmc);
      yMax = Math.max(yMax, mmc);
    }
    if (!Number.isFinite(xMin) || !Number.isFinite(yMin)) return null;
    const xRange = xMax - xMin;
    const yRange = yMax - yMin;
    const xPad = Math.max(xRange * 0.08, 0.00035);
    const yPad = Math.max(yRange * 0.1, 0.00035);
    return {
      xDomain: [xMin - xPad, xMax + xPad] as [number, number],
      yDomain: [yMin - yPad, yMax + yPad] as [number, number],
    };
  }, [runs, metricMode]);
  const chartAxisProps = useMemo(
    () => ({
      xAxis: {
        label: corrAxisLabel,
        ticks: 8,
        tickSpacing: 110,
        tickLabelProps: {
          fontSize: 11,
        },
        labelProps: {
          fontSize: 12,
        },
      },
      yAxis: {
        label: mmcAxisLabel,
        ticks: 7,
        tickSpacing: 70,
        tickLabelProps: {
          fontSize: 11,
        },
        labelProps: {
          fontSize: 12,
        },
      },
    }),
    [corrAxisLabel, mmcAxisLabel],
  );
  return (() => {
    const isoContent = (context: ChartState<Run>) =>
      (() => {
        const xScale = context.xScale;
        const yScale = context.yScale;
        const xDom = context.xDomain;
        const yDom = context.yDomain;
        const left = xScale(xDom[0]);
        const right = xScale(xDom[1]);
        const top = yScale(yDom[1]);
        const bottom = yScale(yDom[0]);
        const bands = computeBands(
          xDom[0],
          xDom[1],
          yDom[0],
          yDom[1],
          isoValues,
          corrWeight,
          mmcWeight,
          xScale,
          yScale,
        );
        return (
          <>
            <defs>
              <clipPath id={clipId}>
                <rect x={left} y={top} width={right - left} height={bottom - top}></rect>
              </clipPath>
            </defs>
            <g clipPath={`url(#${clipId})`}>
              {bands.length
                ? Array.from(bands).map((band, i) => (
                    <Fragment key={i}>
                      <polygon
                        points={band.points}
                        fill="#000000"
                        fillOpacity={band.even ? 0.085 : 0.045}
                        stroke="none"
                      ></polygon>
                    </Fragment>
                  ))
                : null}
            </g>
            {isoValues.length
              ? Array.from(isoValues).map((C, i) => (
                  <Fragment key={i}>
                    {(() => {
                      const x0 = xDom[0];
                      const x1 = xDom[1];
                      const y0_at_x0 = (C - corrWeight * x0) / mmcWeight;
                      const y0_at_x1 = (C - corrWeight * x1) / mmcWeight;
                      const clampedStartX =
                        y0_at_x0 > yDom[1]
                          ? (C - mmcWeight * yDom[1]) / corrWeight
                          : y0_at_x0 < yDom[0]
                            ? (C - mmcWeight * yDom[0]) / corrWeight
                            : x0;
                      const clampedStartY = Math.max(yDom[0], Math.min(yDom[1], y0_at_x0));
                      const clampedEndX =
                        y0_at_x1 > yDom[1]
                          ? (C - mmcWeight * yDom[1]) / corrWeight
                          : y0_at_x1 < yDom[0]
                            ? (C - mmcWeight * yDom[0]) / corrWeight
                            : x1;
                      const clampedEndY = Math.max(yDom[0], Math.min(yDom[1], y0_at_x1));
                      const sx = xScale(clampedStartX);
                      const sy = yScale(clampedStartY);
                      const ex = xScale(clampedEndX);
                      const ey = yScale(clampedEndY);
                      const labelY = Math.max(top + 9, Math.min(bottom - 9, ey));
                      return (
                        <>
                          <line
                            x1={sx}
                            y1={sy}
                            x2={ex}
                            y2={ey}
                            stroke="currentColor"
                            strokeOpacity="0.35"
                            strokeWidth="1"
                            strokeDasharray="6 4"
                          ></line>
                          <text
                            x={ex + 8}
                            y={labelY}
                            fontSize="9"
                            fill="currentColor"
                            fillOpacity="0.58"
                            dominantBaseline="middle"
                          >
                            {C.toFixed(3)}
                          </text>
                        </>
                      );
                    })()}
                  </Fragment>
                ))
              : null}
            <rect
              x={left}
              y={top}
              width={right - left}
              height={bottom - top}
              fill="none"
              stroke="currentColor"
              strokeOpacity="0.3"
              strokeWidth="1"
            ></rect>
          </>
        );
      })();
    const runTooltip = ({ context }: { context: ChartState<Run> }) =>
      (() => {
        const d = context.tooltip?.data as Run | undefined;
        return (
          <>
            {d
              ? (() => {
                  const corr = corrValue(d);
                  const mmc = mmcValue(d);
                  return (
                    <Tooltip.Root context={context}>
                      {({ data }) => (
                        <>
                          <div className="min-w-[300px] max-w-[360px] text-xs space-y-2">
                            <div title={d.run_id} className="font-medium font-mono break-all">
                              {d.run_id}
                            </div>
                            <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px]">
                              <span className="text-muted-foreground">{'Model'}</span>
                              <span className="truncate">{d.model_type}</span>
                              <span className="text-muted-foreground">{'Target'}</span>
                              <span className="truncate">{formatTargetName(d.target)}</span>
                              <span className="text-muted-foreground">{'Seed'}</span>
                              <span>{d.seed ?? 'n/a'}</span>
                            </div>
                            <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px]">
                              <span className="text-muted-foreground">{corrTooltipLabel}</span>
                              <span className="tabular-nums">{corr?.toFixed(5)}</span>
                              <span className="text-muted-foreground">{mmcTooltipLabel}</span>
                              <span className="tabular-nums">{mmc?.toFixed(5)}</span>
                              {metricMode === 'payout' && corr != null && mmc != null
                                ? (() => {
                                    const proxyScore = corrWeight * corr + mmcWeight * mmc;
                                    return (
                                      <>
                                        <span className="text-muted-foreground">{'Proxy'}</span>
                                        <span className="tabular-nums">
                                          {proxyScore.toFixed(5)}
                                        </span>
                                      </>
                                    );
                                  })()
                                : null}
                              {d.mmc_coverage_ratio_rows != null ? (
                                <>
                                  <span className="text-muted-foreground">{'MMC Coverage'}</span>
                                  <span className="tabular-nums">
                                    {d.mmc_coverage_ratio_rows.toFixed(3)}
                                  </span>
                                </>
                              ) : null}
                              {d.corr_sharpe != null ? (
                                <>
                                  <span className="text-muted-foreground">{'CORR Sharpe'}</span>
                                  <span className="tabular-nums">{d.corr_sharpe.toFixed(3)}</span>
                                </>
                              ) : null}
                              {d.bmc_mean != null ? (
                                <>
                                  <span className="text-muted-foreground">{'BMC Mean'}</span>
                                  <span className="tabular-nums">{d.bmc_mean.toFixed(5)}</span>
                                </>
                              ) : null}
                              {d.bmc_last_200_eras_mean != null ? (
                                <>
                                  <span className="text-muted-foreground">{'BMC Last 200'}</span>
                                  <span className="tabular-nums">
                                    {d.bmc_last_200_eras_mean.toFixed(5)}
                                  </span>
                                </>
                              ) : null}
                              {d.max_drawdown != null ? (
                                <>
                                  <span className="text-muted-foreground">{'Max DD'}</span>
                                  <span className="tabular-nums">{d.max_drawdown.toFixed(4)}</span>
                                </>
                              ) : null}
                            </div>
                          </div>
                        </>
                      )}
                    </Tooltip.Root>
                  );
                })()
              : null}
          </>
        );
      })();
    return (
      <div
        className={[`flex min-h-0 flex-col ${className ?? ''}`].filter(Boolean).join(' ')}
        style={{
          height: height ? `${height}px` : '100%',
        }}
      >
        <div className="relative min-h-0 flex-1 min-w-0">
          {runs.length > 0 ? (
            seriesConfig ? (
              <ScatterChart
                data={runs}
                x={metricMode === 'native' ? 'corr_mean' : 'corr_payout_mean'}
                y={metricMode === 'native' ? 'mmc_mean' : 'mmc_payout_mean'}
                xDomain={paddedDomains?.xDomain}
                yDomain={paddedDomains?.yDomain}
                series={seriesConfig}
                padding={{
                  top: 12,
                  right: 42,
                  bottom: 42,
                  left: 56,
                }}
                props={chartAxisProps}
                tooltip={runTooltip}
                axis={true}
                grid={{
                  x: {
                    style: 'stroke-dasharray: 4 3',
                  },
                  y: {
                    style: 'stroke-dasharray: 4 3',
                  },
                }}
                belowMarks={({ context }) => (
                  <>{showIsoLines ? renderSlot(isoContent, context) : null}</>
                )}
                marks={({ context }) => (
                  <>
                    {context.series.visibleSeries.length
                      ? Array.from(context.series.visibleSeries).map((s, i) => (
                          <Fragment key={s.key}>
                            {(() => {
                              const color = s.color ?? PALETTE[i % PALETTE.length];
                              const hl = highlightedSeries;
                              const op = hl ? (s.key === hl ? 1 : 0.15) : 0.85;
                              const r = hl ? (s.key === hl ? 7 : 4) : 5;
                              return (
                                <>
                                  {(s.data ?? []).length
                                    ? Array.from(s.data ?? []).map((d, __index) => (
                                        <Fragment key={d.run_id}>
                                          {(() => {
                                            const corr = corrValue(d);
                                            const mmc = mmcValue(d);
                                            return (
                                              <>
                                                {corr != null && mmc != null
                                                  ? (() => {
                                                      const cx = context.xScale(corr);
                                                      const cy = context.yScale(mmc);
                                                      return (
                                                        <circle
                                                          cx={cx}
                                                          cy={cy}
                                                          r={r}
                                                          fill={color}
                                                          opacity={op}
                                                        ></circle>
                                                      );
                                                    })()
                                                  : null}
                                              </>
                                            );
                                          })()}
                                        </Fragment>
                                      ))
                                    : null}
                                </>
                              );
                            })()}
                          </Fragment>
                        ))
                      : null}
                  </>
                )}
              ></ScatterChart>
            ) : (
              <ScatterChart
                data={runs}
                x={metricMode === 'native' ? 'corr_mean' : 'corr_payout_mean'}
                y={metricMode === 'native' ? 'mmc_mean' : 'mmc_payout_mean'}
                xDomain={paddedDomains?.xDomain}
                yDomain={paddedDomains?.yDomain}
                padding={{
                  top: 12,
                  right: 42,
                  bottom: 42,
                  left: 56,
                }}
                props={chartAxisProps}
                tooltip={runTooltip}
                axis={true}
                grid={{
                  x: {
                    style: 'stroke-dasharray: 4 3',
                  },
                  y: {
                    style: 'stroke-dasharray: 4 3',
                  },
                }}
                belowMarks={({ context }) => (
                  <>{showIsoLines ? renderSlot(isoContent, context) : null}</>
                )}
                marks={({ context }) => (
                  <>
                    {runs.length
                      ? Array.from(runs).map((d, __index) => (
                          <Fragment key={d.run_id}>
                            {(() => {
                              const corr = corrValue(d);
                              const mmc = mmcValue(d);
                              return (
                                <>
                                  {corr != null && mmc != null
                                    ? (() => {
                                        const cx = context.xScale(corr);
                                        const cy = context.yScale(mmc);
                                        return (
                                          <circle
                                            cx={cx}
                                            cy={cy}
                                            r="5"
                                            fill="var(--color-primary)"
                                            opacity="0.85"
                                          ></circle>
                                        );
                                      })()
                                    : null}
                                </>
                              );
                            })()}
                          </Fragment>
                        ))
                      : null}
                  </>
                )}
              ></ScatterChart>
            )
          ) : (
            <div className="flex h-full items-center justify-center text-muted-foreground">
              {emptyStateLabel}
            </div>
          )}
        </div>
        {seriesConfig ? (
          <div className="mt-4 max-h-28 shrink-0 overflow-y-auto border-t border-border pt-3">
            <div className="flex flex-wrap gap-x-4 gap-y-2">
              {seriesConfig.length
                ? Array.from(seriesConfig).map((s, __index) => (
                    <Fragment key={s.key}>
                      <div
                        title={s.label}
                        onMouseEnter={() => {
                          highlightedSeries = s.key;
                          updateHighlightedSeries(highlightedSeries);
                          return highlightedSeries;
                        }}
                        onMouseLeave={() => {
                          highlightedSeries = null;
                          updateHighlightedSeries(highlightedSeries);
                          return highlightedSeries;
                        }}
                        className="flex min-w-0 items-center gap-1.5 cursor-pointer"
                      >
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{
                            background: s.color,
                          }}
                        ></span>
                        <span className="text-[10px] leading-tight text-muted-foreground">
                          {s.label}
                        </span>
                      </div>
                    </Fragment>
                  ))
                : null}
            </div>
          </div>
        ) : null}
      </div>
    );
  })();
}
