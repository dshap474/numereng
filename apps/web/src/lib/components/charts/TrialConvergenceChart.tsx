import { Fragment, useMemo } from 'react';

interface Trial {
  number?: number;
  trial_number?: number;
  value?: number;
  state?: string;
  [key: string]: unknown;
}
interface Props {
  trials: Trial[];
  className?: string;
  direction?: string | null;
}
export default function TrialConvergenceChart(props: Props) {
  function scaleX(i: number, width: number): number {
    if (xMax <= 1) return width / 2;
    return (i / (xMax - 1)) * (width - 40) + 20;
  }
  function scaleY(v: number, height: number): number {
    const range = yMax - yMin || 1;
    return height - 20 - ((v - yMin) / range) * (height - 40);
  }
  const { trials, direction = 'maximize', className = '' } = props;
  const completedTrials = useMemo(
    () =>
      trials
        .filter(
          (t) =>
            (t.state === 'COMPLETE' || t.state == null) &&
            typeof t.value === 'number' &&
            Number.isFinite(t.value),
        )
        .sort((a, b) => (a.number ?? a.trial_number ?? 0) - (b.number ?? b.trial_number ?? 0)),
    [trials],
  );

  // --------------------------------------------------------------------------- //
  // Objective and bounds
  // --------------------------------------------------------------------------- //
  const bestSoFar = useMemo(() => {
    const minimize = direction?.toLowerCase() === 'minimize';
    let best = minimize ? Infinity : -Infinity;
    return completedTrials.map((t) => {
      if (t.value != null && (minimize ? t.value < best : t.value > best)) best = t.value;
      return {
        ...t,
        best_so_far: best,
      };
    });
  }, [direction, completedTrials]);
  const bounds = useMemo(() => {
    if (completedTrials.length === 0)
      return {
        min: 0,
        max: 1,
      };
    const values = completedTrials.map((t) => t.value ?? 0);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const padding = Math.max((max - min) * 0.05, Math.abs(max) * 0.05, 0.001);
    return {
      min: min - padding,
      max: max + padding,
    };
  }, [completedTrials]);
  const yMin = useMemo(() => bounds.min, [bounds]);
  const yMax = useMemo(() => bounds.max, [bounds]);
  const xMax = useMemo(() => completedTrials.length, [completedTrials]);
  return (
    <section
      aria-label="Trial convergence chart"
      className={[`w-full h-full ${className}`].filter(Boolean).join(' ')}
    >
      {completedTrials.length === 0 ? (
        <div className="flex h-full items-center justify-center text-muted-foreground text-sm">
          {'No completed trials'}
        </div>
      ) : (
        <svg viewBox="0 0 600 300" preserveAspectRatio="xMidYMid meet" className="w-full h-full">
          {[0.25, 0.5, 0.75].length
            ? Array.from([0.25, 0.5, 0.75]).map((frac, __index) => (
                <Fragment key={__index}>
                  <line
                    x1="20"
                    y1={300 - 20 - frac * 260}
                    x2="580"
                    y2={300 - 20 - frac * 260}
                    stroke="currentColor"
                    strokeOpacity="0.1"
                    strokeWidth="0.5"
                  ></line>
                </Fragment>
              ))
            : null}
          {bestSoFar.length
            ? Array.from(bestSoFar).map((t, i) => (
                <Fragment key={i}>
                  <circle
                    cx={scaleX(i, 600)}
                    cy={scaleY(t.value ?? 0, 300)}
                    r="2.5"
                    fill="var(--color-primary)"
                    opacity="0.4"
                  ></circle>
                </Fragment>
              ))
            : null}
          {bestSoFar.length > 1 ? (
            <polyline
              points={bestSoFar
                .map((t, i) => `${scaleX(i, 600)},${scaleY(t.best_so_far, 300)}`)
                .join(' ')}
              fill="none"
              stroke="var(--color-positive)"
              strokeWidth="2"
            ></polyline>
          ) : null}
          <text x="16" y="20" textAnchor="end" className="fill-muted-foreground text-[9px]">
            {yMax.toFixed(3)}
          </text>
          <text x="16" y="290" textAnchor="end" className="fill-muted-foreground text-[9px]">
            {yMin.toFixed(3)}
          </text>
          <text x="300" y="298" textAnchor="middle" className="fill-muted-foreground text-[9px]">
            {'Trial'}
          </text>
        </svg>
      )}
    </section>
  );
}
