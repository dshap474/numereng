import './FrontierChart.css';
import { type ChartState, ScatterChart, Tooltip } from 'numereng-ui/charts/numeric';
import { Fragment, useMemo } from 'react';
import type { WorkspaceRun } from '$lib/api/client';
import {
  configScores,
  estimatedDailyChurn,
  estimatedDailyChurnRetained,
  WEEKLY_CHURN_BANDS,
} from './payout';

const CHURN_BANDS = [
  { label: 'not scored', color: '#b8b8b8' },
  { label: '< 0.20', color: '#22c55e' },
  { label: '0.20–0.22', color: '#eab308' },
  { label: '0.22–0.26', color: '#f97316' },
  { label: '> 0.26 (~0.10 daily cut)', color: '#ef4444' },
] as const;

// --------------------------------------------------------------------------- //
// Seed-averaged config points
// --------------------------------------------------------------------------- //
type FrontierPoint = {
  id: string;
  experimentId: string;
  config: string;
  experimentName: string;
  seeds: number;
  x: number;
  y: number;
  yMin: number;
  yMax: number;
  ncorr: number | null;
  drawdown: number | null;
  churn: number | null;
  retained: number | null;
};
export default function FrontierChart(props: {
  runs: WorkspaceRun[];
  windowMode: 'full' | 'last200';
  windowLabel?: string;
  highlightedExperimentId?: string | null;
}) {
  // --------------------------------------------------------------------------- //
  // Domains and churn colours
  // --------------------------------------------------------------------------- //
  function padded(min: number, max: number, share: number, floor: number): [number, number] {
    const pad = Math.max((max - min) * share, floor);
    return [min - pad, max + pad];
  }
  function colorOf(churn: number | null): string {
    if (churn == null) return CHURN_BANDS[0].color;
    if (churn > WEEKLY_CHURN_BANDS.elevated) return CHURN_BANDS[4].color;
    if (churn >= WEEKLY_CHURN_BANDS.typical) return CHURN_BANDS[3].color;
    if (churn >= WEEKLY_CHURN_BANDS.low) return CHURN_BANDS[2].color;
    return CHURN_BANDS[1].color;
  }
  function fmt(value: number | null, digits = 5): string {
    return value == null || !Number.isFinite(value) ? 'n/a' : value.toFixed(digits);
  }
  const { runs, windowMode, windowLabel, highlightedExperimentId = null } = props;

  // --------------------------------------------------------------------------- //
  // Seed-averaged config points
  // --------------------------------------------------------------------------- //
  const points = useMemo(
    () =>
      configScores(runs, windowMode === 'last200' ? '_last_200_dates' : '')
        .flatMap((config): FrontierPoint[] =>
          config.nbmcSharpe == null
            ? []
            : [
                {
                  id: config.id,
                  experimentId: config.experimentId,
                  config: config.config,
                  experimentName: config.experimentName,
                  seeds: config.seeds,
                  x: config.nbmcSharpe,
                  y: config.nbmc,
                  yMin: config.nbmcMin,
                  yMax: config.nbmcMax,
                  ncorr: config.ncorr,
                  drawdown: config.nbmcDrawdown,
                  churn: config.churnMean,
                  retained: config.churnRetained,
                },
              ],
        )
        .toSorted((a, b) => (a.churn ?? -1) - (b.churn ?? -1)),
    [runs, windowMode],
  );
  const orderedPoints = useMemo(
    () =>
      highlightedExperimentId == null
        ? points
        : [
            ...points.filter((point) => point.experimentId !== highlightedExperimentId),
            ...points.filter((point) => point.experimentId === highlightedExperimentId),
          ],
    [highlightedExperimentId, points],
  );
  const churnScored = useMemo(() => points.some((point) => point.churn != null), [points]);
  const xDomain = useMemo(
    () =>
      points.length
        ? padded(
            Math.min(...points.map((p) => p.x)),
            Math.max(...points.map((p) => p.x)),
            0.06,
            0.05,
          )
        : undefined,
    [points],
  );
  const yDomain = useMemo(
    () =>
      points.length
        ? padded(
            Math.min(...points.map((p) => p.yMin)),
            Math.max(...points.map((p) => p.yMax)),
            0.1,
            0.00035,
          )
        : undefined,
    [points],
  );
  return (() => {
    const tooltip = ({ context }: { context: ChartState }) =>
      (() => {
        const point = context.tooltip?.data as FrontierPoint | undefined;
        return (
          <>
            {point ? (
              <Tooltip.Root context={context}>
                {() => (
                  <>
                    <div
                      className={['min-w-[260px] max-w-[340px] space-y-2 text-xs', 'nui-twmw2p']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <div className={['font-medium', 'nui-twmw2p'].filter(Boolean).join(' ')}>
                        {point.config}
                      </div>
                      <div
                        className={['truncate text-[11px] text-muted-foreground', 'nui-twmw2p']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {point.experimentName}
                      </div>
                      <div
                        className={[
                          'grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px] tabular-nums',
                          'nui-twmw2p',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <span
                          className={['text-muted-foreground', 'nui-twmw2p']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'Local NBMC'}
                        </span>
                        <span className="nui-twmw2p">{fmt(point.y)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-twmw2p']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'NBMC Sharpe'}
                        </span>
                        <span className="nui-twmw2p">{fmt(point.x, 2)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-twmw2p']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'NBMC max drawdown'}
                        </span>
                        <span className="nui-twmw2p">{fmt(point.drawdown, 4)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-twmw2p']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'Weekly churn (5w)'}
                        </span>
                        <span
                          className="nui-twmw2p"
                          style={{
                            color: point.churn == null ? undefined : colorOf(point.churn),
                          }}
                        >
                          {point.churn == null
                            ? 'not scored yet'
                            : `${fmt(point.churn, 3)} · ~${fmt(estimatedDailyChurn(point.churn), 3)} daily · est. keeps ${fmt(estimatedDailyChurnRetained(point.churn) * 100, 0)}%`}
                        </span>
                        <span
                          className={['text-muted-foreground', 'nui-twmw2p']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'NCORR (unpaid)'}
                        </span>
                        <span className="nui-twmw2p">{fmt(point.ncorr)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-twmw2p']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'Seeds'}
                        </span>
                        <span className="nui-twmw2p">
                          {point.seeds}
                          {point.seeds > 1
                            ? ` · NBMC ${fmt(point.yMin)} to ${fmt(point.yMax)}`
                            : ''}
                        </span>
                      </div>
                    </div>
                  </>
                )}
              </Tooltip.Root>
            ) : null}
          </>
        );
      })();
    return (
      <section
        aria-label="Frontier chart"
        className={['flex min-h-0 flex-1 flex-col gap-1.5', 'nui-twmw2p'].filter(Boolean).join(' ')}
      >
        <div
          className={[
            'flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 shrink-0',
            'nui-twmw2p',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={['flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5', 'nui-twmw2p']
              .filter(Boolean)
              .join(' ')}
          >
            <h3
              className={['text-sm font-semibold tracking-tight text-foreground', 'nui-twmw2p']
                .filter(Boolean)
                .join(' ')}
            >
              {windowLabel ?? (windowMode === 'last200' ? 'NBMC200' : 'NBMC')}
            </h3>
            <span
              className={['text-xs text-muted-foreground', 'nui-twmw2p'].filter(Boolean).join(' ')}
            >
              {points.length}
              {' configs · seed-averaged · best top-right and green · whiskers show seed range'}
            </span>
          </div>
          <span
            aria-label="Neutral churn colours"
            className={[
              'inline-flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground',
              'nui-twmw2p',
            ]
              .filter(Boolean)
              .join(' ')}
            role="img"
          >
            {churnScored && <span>weekly churn:</span>}
            {CHURN_BANDS.slice(churnScored ? 1 : 0, churnScored ? 5 : 1).map((band) => (
              <span key={band.label} className="inline-flex items-center gap-1.5 nui-twmw2p">
                <span
                  className="size-2 rounded-full nui-twmw2p"
                  style={{ background: band.color }}
                />
                {band.label}
              </span>
            ))}
            {!churnScored ? (
              <span className="nui-twmw2p">{'· churn colours appear once runs are re-scored'}</span>
            ) : null}
          </span>
        </div>
        <div
          className={['frontier-chart relative min-h-0 min-w-0 flex-1 w-full', 'nui-twmw2p']
            .filter(Boolean)
            .join(' ')}
        >
          {points.length ? (
            <ScatterChart
              data={points}
              x="x"
              y="y"
              xDomain={xDomain}
              yDomain={yDomain}
              padding={{
                top: 6,
                right: 8,
                bottom: 40,
                // Room for the rotated axis title plus signed 4-decimal ticks ("-0.0024").
                left: 84,
              }}
              props={{
                xAxis: {
                  label: 'Sharpe',
                  ticks: 8,
                  tickSpacing: 110,
                  tickLabelProps: {
                    'font-size': 12,
                  },
                  labelProps: {
                    'font-size': 13,
                    capHeight: '10px',
                    lineHeight: '16px',
                  },
                },
                yAxis: {
                  label: 'Average',
                  format: (value: number) => value.toFixed(4),
                  ticks: 7,
                  tickSpacing: 70,
                  tickLabelProps: {
                    'font-size': 12,
                  },
                  labelProps: {
                    'font-size': 13,
                    capHeight: '10px',
                    lineHeight: '16px',
                  },
                },
              }}
              tooltip={tooltip}
              axis={true}
              grid={{
                x: {
                  style: 'stroke-dasharray: 4 3',
                },
                y: {
                  style: 'stroke-dasharray: 4 3',
                },
              }}
              marks={({ context }) => (
                <>
                  {yDomain && yDomain[0] < 0 && yDomain[1] > 0 ? (
                    <line
                      x1={0}
                      x2={context.width}
                      y1={context.yScale(0)}
                      y2={context.yScale(0)}
                      stroke="var(--color-muted-foreground)"
                      strokeOpacity="0.5"
                      className="nui-twmw2p"
                    ></line>
                  ) : null}
                  {orderedPoints.length
                    ? Array.from(orderedPoints).map((point, __index) => (
                        <Fragment key={point.id}>
                          {(() => {
                            const cx = context.xScale(point.x);
                            const cy = context.yScale(point.y);
                            const highlighted =
                              highlightedExperimentId != null &&
                              point.experimentId === highlightedExperimentId;
                            const dimmed = highlightedExperimentId != null && !highlighted;
                            const r =
                              2 + Math.min(point.seeds, 4) * 0.65 + (highlighted ? 1.25 : 0);
                            const baseColor = colorOf(point.churn);
                            const color =
                              highlighted && point.churn == null ? '#ffffff' : baseColor;
                            return (
                              <>
                                {point.seeds > 1
                                  ? (() => {
                                      const up = Math.max(0, cy - context.yScale(point.yMax));
                                      const down = Math.max(0, context.yScale(point.yMin) - cy);
                                      const lineOpacity = highlighted ? 0.95 : dimmed ? 0.12 : 0.65;
                                      const lineWidth = highlighted ? 1.75 : dimmed ? 1 : 1.25;
                                      return (
                                        <>
                                          {up > 0 ? (
                                            <line
                                              x1={cx}
                                              x2={cx}
                                              y1={cy - r}
                                              y2={cy - r - up}
                                              stroke={color}
                                              strokeOpacity={lineOpacity}
                                              strokeWidth={lineWidth}
                                              className="nui-twmw2p"
                                            ></line>
                                          ) : null}
                                          {down > 0 ? (
                                            <line
                                              x1={cx}
                                              x2={cx}
                                              y1={cy + r}
                                              y2={cy + r + down}
                                              stroke={color}
                                              strokeOpacity={lineOpacity}
                                              strokeWidth={lineWidth}
                                              className="nui-twmw2p"
                                            ></line>
                                          ) : null}
                                        </>
                                      );
                                    })()
                                  : null}
                                {highlighted ? (
                                  <circle
                                    cx={cx}
                                    cy={cy}
                                    r={r + 4.5}
                                    fill={color}
                                    fillOpacity="0.2"
                                    className="nui-twmw2p"
                                  ></circle>
                                ) : null}
                                <circle
                                  cx={cx}
                                  cy={cy}
                                  r={r}
                                  fill={color}
                                  fillOpacity={highlighted ? 1 : dimmed ? 0.16 : 0.9}
                                  stroke="var(--color-background)"
                                  strokeOpacity={dimmed ? 0.2 : 1}
                                  strokeWidth={highlighted ? 1.25 : 1}
                                  aria-label={`${point.config}: NBMC ${fmt(point.y)}, Sharpe ${fmt(point.x, 2)}, churn ${point.churn == null ? 'not scored' : fmt(point.churn, 3)}`}
                                  className="nui-twmw2p"
                                ></circle>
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
            <div
              className={[
                'flex h-full items-center justify-center text-sm text-muted-foreground',
                'nui-twmw2p',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {'No configs with NBMC scores in this window.'}
            </div>
          )}
        </div>
      </section>
    );
  })();
}
