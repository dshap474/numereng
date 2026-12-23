import { Fragment, useMemo } from 'react';
import type { SubmissionRound } from '$lib/api/client';
import { renderSlot, type Snippet } from '$lib/react/view';
import {
  DASH,
  formatNumber,
  type LiveRoundMetricKey,
  roundMetric,
  roundNumber,
  roundSortValue,
  roundState,
} from './format';

// ----------------------------------------------------------------------- //
// Props
// ----------------------------------------------------------------------- //

interface Props {
  rounds: SubmissionRound[];
  metric: LiveRoundMetricKey;
  label: string;
  actions?: Snippet;
}
// ----------------------------------------------------------------------- //
// Geometry
// ----------------------------------------------------------------------- //

type Point = {
  x: number;
  y: number;
  value: number;
  roundLabel: string;
  resolved: boolean;
  estimate: boolean;
};
export default function SubmissionTrajectoryChart(props: Props) {
  const { rounds, metric, label, actions } = props;
  const WIDTH = 640;
  const HEIGHT = 180;
  const PAD_X = 44;
  const PAD_Y = 16;

  // ----------------------------------------------------------------------- //
  // Geometry
  // ----------------------------------------------------------------------- //
  const series = useMemo(
    () =>
      [...rounds]
        .sort((a, b) => roundSortValue(a) - roundSortValue(b))
        .map((row) => ({
          row,
          value: roundMetric(row, metric),
        }))
        .filter(
          (
            entry,
          ): entry is {
            row: SubmissionRound;
            value: number;
          } => entry.value !== null,
        ),
    [rounds, metric],
  );
  const bounds = useMemo(() => {
    const values = series.map((entry) => entry.value);
    if (values.length === 0)
      return {
        min: 0,
        max: 0,
      };
    const min = Math.min(0, ...values);
    const max = Math.max(0, ...values);
    return min === max
      ? {
          min: min - 0.01,
          max: max + 0.01,
        }
      : {
          min,
          max,
        };
  }, [series]);
  const points = useMemo<Point[]>(() => {
    const count = series.length;
    if (count === 0) return [];
    const span = bounds.max - bounds.min || 1;
    return series.map((entry, index) => {
      const ratio = count === 1 ? 0.5 : index / (count - 1);
      const state = roundState(entry.row).toLowerCase();
      return {
        x: PAD_X + ratio * (WIDTH - PAD_X - PAD_Y),
        y: HEIGHT - PAD_Y - ((entry.value - bounds.min) / span) * (HEIGHT - PAD_Y * 2),
        value: entry.value,
        roundLabel: roundNumber(entry.row),
        resolved: state === 'resolved',
        estimate: entry.row.is_estimate === true,
      };
    });
  }, [series, bounds]);
  const linePath = useMemo(
    () =>
      points
        .map(
          (point, index) => `${index === 0 ? 'M' : 'L'}${point.x.toFixed(1)} ${point.y.toFixed(1)}`,
        )
        .join(' '),
    [points],
  );
  const zeroY = useMemo(() => {
    const span = bounds.max - bounds.min || 1;
    return HEIGHT - PAD_Y - ((0 - bounds.min) / span) * (HEIGHT - PAD_Y * 2);
  }, [bounds]);
  return (
    <div className="rounded-md border border-white/8 bg-white/[0.02] px-3 py-3">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
        <p className="text-[11px] uppercase tracking-[0.16em] text-muted-foreground">
          {label}
          {' trajectory'}
        </p>
        <div className="flex items-center gap-3">
          <p className="font-mono text-[11px] text-muted-foreground">
            {points.length}
            {' scored '}
            {points.length === 1 ? 'round' : 'rounds'}
          </p>
          {renderSlot(actions)}
        </div>
      </div>
      {points.length === 0 ? (
        <p className="mt-3 text-sm text-muted-foreground">
          {'No scored rounds for '}
          {label}
          {' yet.'}
        </p>
      ) : (
        <>
          <svg
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            role="img"
            aria-label={`${label} by round`}
            className="mt-2 w-full"
          >
            <line
              x1={PAD_X}
              y1={zeroY}
              x2={WIDTH - PAD_Y}
              y2={zeroY}
              stroke="currentColor"
              strokeWidth="1"
              className="text-white/15"
            ></line>
            <text x="4" y={PAD_Y + 4} className="fill-current text-[10px] text-muted-foreground">
              {formatNumber(bounds.max, 3)}
            </text>
            <text
              x="4"
              y={HEIGHT - PAD_Y}
              className="fill-current text-[10px] text-muted-foreground"
            >
              {formatNumber(bounds.min, 3)}
            </text>
            <path
              d={linePath}
              fill="none"
              stroke="var(--color-chart-line)"
              strokeWidth="1.5"
            ></path>
            {points.length
              ? Array.from(points).map((point, __index) => (
                  <Fragment key={point.roundLabel}>
                    <circle
                      cx={point.x}
                      cy={point.y}
                      r={point.resolved ? 4 : 3.5}
                      fill={point.resolved ? 'var(--color-positive)' : 'transparent'}
                      stroke={point.resolved ? 'var(--color-positive)' : '#38bdf8'}
                      strokeWidth="1.5"
                      strokeDasharray={point.estimate ? '2 2' : undefined}
                    >
                      <title>{`round ${point.roundLabel}: ${formatNumber(point.value)}${point.resolved ? ' (resolved)' : ' (resolving)'}${point.estimate ? ' est.' : ''}`}</title>
                    </circle>
                  </Fragment>
                ))
              : null}
          </svg>
          <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
            <span>
              <span className="mr-1 inline-block h-2 w-2 rounded-full bg-positive align-middle"></span>
              {'resolved'}
            </span>
            <span>
              <span className="mr-1 inline-block h-2 w-2 rounded-full border border-sky-400 align-middle"></span>
              {'resolving'}
            </span>
            <span>{'dashed outline = estimate'}</span>
            <span className="font-mono">
              {'first '}
              {points[0]?.roundLabel ?? DASH}
              {' → latest '}
              {points[points.length - 1]?.roundLabel ?? DASH}
            </span>
          </div>
        </>
      )}
    </div>
  );
}
