import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import './SubmissionPortfolio.css';
import { Button, Input, NativeSelect } from 'numereng-ui';
import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  type AllocationReplay,
  type AllocatorInfo,
  createApi,
  type ReplayPoint,
  type SubmissionDetail,
  type SubmissionItem,
  type SubmissionPredictionCorrelations,
} from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import { parseStyle } from '$lib/react/view';
import CorrelationMatrix from './CorrelationMatrix';
import {
  loadDetails,
  peekDetails,
  refreshOrRestore,
  restoreDetails,
  submissionAllocators,
  submissionCorrelations,
} from './data';
import { formatDate, formatNumber, neutralMetrics } from './format';
import { type HistoryMetric, historySeries, selectHistory } from './history';
import { correlation, pairHistory } from './portfolio';

// Replays are pure functions of the saved details and the request; revisiting a setting is instant.
const replayCache = new WeakMap<SubmissionDetail[], Map<string, AllocationReplay>>();

// ----------------------------------------------------------------------- //
// Snapshot loading and research controls
// ----------------------------------------------------------------------- //

export default function SubmissionPortfolio(props: { items: SubmissionItem[] }) {
  function baselineTurnover(result: AllocationReplay) {
    const values = result.weeks.slice(1).map((w, i) => {
      const before = new Map(result.weeks[i].weights.map((v) => [v.name, v.equal]));
      const after = new Map(w.weights.map((v) => [v.name, v.equal]));
      const holdingsChange = [...new Set([...before.keys(), ...after.keys()])].reduce(
        (sum, n) => sum + Math.abs((after.get(n) ?? 0) - (before.get(n) ?? 0)),
        0,
      );
      const cashChange = Math.abs(
        [...before.values()].reduce((a, b) => a + b, 0) -
          [...after.values()].reduce((a, b) => a + b, 0),
      );
      return (holdingsChange + cashChange) / 2;
    });
    return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
  }
  function meanTurnover(result: Pick<AllocationReplay, 'weeks'>) {
    const values = result.weeks.flatMap((w) => (w.turnover === null ? [] : [w.turnover]));
    return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
  }
  function selectView(value: string): void {
    if (value === 'replay' && metric in neutralMetrics) {
      metric = 'bmc';
      updateMetric(metric);
    }
    if (value === 'replay' && metric !== 'bmc') {
      regime = metric.endsWith('60') ? 'ender60' : 'legacy20';
      updateRegime(regime);
    }
    view = value;
    updateView(view);
  }
  function toggle(name: string) {
    hidden = hidden.includes(name) ? hidden.filter((n) => n !== name) : [...hidden, name];
    updateHidden(hidden);
  }
  function path(key: 'equalTotal' | 'strategyTotal', points = replay.points) {
    return points
      .map(
        (p: ReplayPoint, i) =>
          `${i ? 'L' : 'M'}${55 + (i / Math.max(1, points.length - 1)) * 885},${260 - ((p[key] - low) / (high - low)) * 235}`,
      )
      .join(' ');
  }
  function downloadReceipt() {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(replay, null, 2)], {
        type: 'application/json',
      }),
    );
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `allocation-${allocator}.json`;
    anchor.click();
    URL.revokeObjectURL(url);
  }
  function download() {
    const rows = replay.weeks.flatMap((w) =>
      w.weights.map((s) =>
        [
          w.week,
          s.name,
          s.signal,
          s.equal,
          s.strategy,
          replay.comparison?.weeks
            .find((c) => c.week === w.week)
            ?.weights.find((c) => c.name === s.name)?.strategy ?? '',
          w.evaluated,
          w.skipped,
        ].join(','),
      ),
    );
    const blob = new Blob(
      [
        [
          'week,model,signal,equal_weight,strategy_weight,comparison_weight,evaluated_rounds,missing_rounds',
          ...rows,
        ].join('\n'),
      ],
      {
        type: 'text/csv',
      },
    );
    const url = URL.createObjectURL(blob),
      anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `allocation-${allocator}-${metric}-${lookback}.csv`;
    anchor.click();
    URL.revokeObjectURL(url);
  }
  // ----------------------------------------------------------------------- //
  // Snapshot loading and research controls
  // ----------------------------------------------------------------------- //
  const { items } = props;
  // Bundled list rounds render on the first frame; only older APIs need a fetch.
  const [details, updateDetails] = useState<SubmissionDetail[]>(() => peekDetails() ?? []);
  const [predictions, updatePredictions] = useState<SubmissionPredictionCorrelations | null>(() =>
    submissionCorrelations.peek(),
  );
  let [failed, updateFailed] = useState<string[]>(() => []),
    [predictionError, updatePredictionError] = useState(() => false),
    [loading, updateLoading] = useState(() => peekDetails() === null),
    [retry, updateRetry] = useState(() => 0);
  let [view, updateView] = useState(() => 'correlations'),
    [metric, updateMetric] = useState<HistoryMetric>(() => 'neutral_bmc');
  let [scope, updateScope] = useState(() => 'all'),
    [upload, updateUpload] = useState(() => 'current'),
    [method, updateMethod] = useState(() => 'pearson'),
    [period, updatePeriod] = useState(() => 'all');
  let [common, updateCommon] = useState(() => false),
    [hidden, updateHidden] = useState<string[]>(() => []),
    [pair, updatePair] = useState<string[]>(() => []);
  let [lookback, updateLookback] = useState(() => 20),
    [week, updateWeek] = useState(() => '');
  let [allocators, updateAllocators] = useState<AllocatorInfo[]>(
      () => submissionAllocators.peek()?.allocators ?? [],
    ),
    [allocator, updateAllocator] = useState(() => 'equal_weight');
  const [allocatorError, updateAllocatorError] = useState(() => false);
  let [regime, updateRegime] = useState(() => 'legacy20'),
    [parameters, updateParameters] = useState(() => '{}');
  let [comparisonAllocator, updateComparisonAllocator] = useState(() => ''),
    [comparisonParameters, updateComparisonParameters] = useState(() => '{}');
  let [capital, updateCapital] = useState(() => 100),
    [budget, updateBudget] = useState(() => 1),
    [replayLoading, updateReplayLoading] = useState(() => false),
    [replayError, updateReplayError] = useState(() => '');
  const emptyReplay: AllocationReplay = {
    points: [],
    weeks: [],
    equalTotal: 0,
    strategyTotal: 0,
    skipped: 0,
    undated: 0,
    as_of: '',
    allocator_sha256: '',
    input_sha256: '',
    capital: {
      equal: {
        idle: 0,
        locked: 0,
        positions: 0,
      },
      strategy: {
        idle: 0,
        locked: 0,
        positions: 0,
      },
    },
  };
  let [replay, updateReplay] = useState<AllocationReplay>(() => emptyReplay);
  const typedReplayInputs = useRef<string | null>(null);
  // ----------------------------------------------------------------------- //
  // Shared populations, matrix and weekly replay
  // ----------------------------------------------------------------------- //
  const series = useMemo(
    () =>
      historySeries(details, {
        metric,
        scope: view === 'replay' ? 'resolved' : scope,
        upload,
      }).map((s) =>
        view === 'replay'
          ? {
              ...s,
              points: s.points.filter((p) => p.round < 1343 === (regime === 'legacy20')),
            }
          : s,
      ),
    [details, metric, view, scope, upload, regime],
  );
  const lastRound = useMemo(
    () => Math.max(0, ...series.flatMap((s) => s.points.map((p) => p.round))),
    [series],
  );
  const from = useMemo(
    () => (period === 'all' ? 0 : lastRound - Number(period) + 1),
    [period, lastRound],
  );
  const selected = useMemo(
    () =>
      selectHistory(series, {
        hidden,
        from,
        to: Infinity,
        common: view === 'correlations' && common,
      }),
    [series, hidden, from, view, common],
  );
  const matrix = useMemo(
    () =>
      selected.map((a) =>
        selected.map((b) => {
          const points = pairHistory(a, b);
          return {
            a: a.name,
            b: b.name,
            n: points.length,
            r: correlation(
              points.map((p) => p.x),
              points.map((p) => p.y),
              method,
            ),
            first: points[0]?.round,
            last: points.at(-1)?.round,
          };
        }),
      ),
    [selected, method],
  );
  const matrixNames = useMemo(() => selected.map((s) => s.name), [selected]);
  const pickPair = useCallback((a: string, b: string) => updatePair([a, b]), []);
  const pairs = useMemo(
    () =>
      matrix
        .flatMap((row, i) => row.filter((_, j) => j > i))
        .filter((p) => p.r !== null)
        .sort((a, b) => (a.r ?? 0) - (b.r ?? 0)),
    [matrix],
  );
  const focused = useMemo(
    () =>
      matrix.flat().find(
        // The clicked off-diagonal cell, not the first row cell whose models are both in the pair.
        (p) => p.a !== p.b && pair.includes(p.a) && pair.includes(p.b),
      ) ??
      pairs.find((p) => p.n >= 20) ??
      pairs[0],
    [matrix, pair, pairs],
  );
  const focusedPoints = useMemo(() => {
    const a = selected.find((s) => s.name === focused?.a),
      b = selected.find((s) => s.name === focused?.b);
    return a && b ? pairHistory(a, b) : [];
  }, [selected, focused]);
  const rolling = useMemo(
    () =>
      focusedPoints.flatMap((p, i) => {
        const points = focusedPoints.slice(Math.max(0, i - 25), i + 1);
        const r =
          points.length === 26
            ? correlation(
                points.map((p) => p.x),
                points.map((p) => p.y),
                method,
              )
            : null;
        return r === null
          ? []
          : [
              {
                round: p.round,
                r,
              },
            ];
      }),
    [focusedPoints, method],
  );
  const strategyLabel = useMemo(
    () => allocators.find((a) => a.name === allocator)?.label ?? allocator,
    [allocators, allocator],
  );
  const comparisonLabel = useMemo(
    () => allocators.find((a) => a.name === comparisonAllocator)?.label ?? comparisonAllocator,
    [allocators, comparisonAllocator],
  );
  const activeWeek = useMemo(
    () => replay.weeks.find((w) => w.week === week) ?? replay.weeks.at(-1),
    [replay, week],
  );
  const comparisonWeek = useMemo(
    () => replay.comparison?.weeks.find((w) => w.week === activeWeek?.week),
    [replay, activeWeek],
  );
  const evaluatedWeeks = useMemo(() => replay.weeks.filter((w) => w.evaluated > 0), [replay]);
  const winningWeeks = useMemo(
    () =>
      evaluatedWeeks.filter(
        (w) =>
          replay.points
            .filter((p) => p.week === w.week)
            .reduce((sum, p) => sum + p.strategy - p.equal, 0) > 0,
      ).length,
    [evaluatedWeeks, replay],
  );
  const turnovers = useMemo(
    () => replay.weeks.flatMap((w) => (w.turnover === null ? [] : [w.turnover])),
    [replay],
  );
  const comparisonRows = useMemo(
    () => [
      {
        label: 'Equal weight',
        total: replay.equalTotal,
        values: replay.points.map((p) => p.equal),
        turnover: baselineTurnover(replay),
      },
      {
        label: strategyLabel,
        total: replay.strategyTotal,
        values: replay.points.map((p) => p.strategy),
        turnover: turnovers.length ? turnovers.reduce((a, b) => a + b, 0) / turnovers.length : null,
      },
      ...(replay.comparison
        ? [
            {
              label: comparisonLabel,
              total: replay.comparison.strategyTotal,
              values: replay.comparison.points.map((p) => p.strategy),
              turnover: meanTurnover(replay.comparison),
            },
          ]
        : []),
    ],
    [replay, strategyLabel, turnovers, comparisonLabel],
  );
  const low = useMemo(
    () =>
      Math.min(
        0,
        ...replay.points.flatMap((p) => [p.equalTotal, p.strategyTotal]),
        ...(replay.comparison?.points.map((p) => p.strategyTotal) ?? []),
      ),
    [replay],
  );
  const high = useMemo(
    () =>
      Math.max(
        0.001,
        ...replay.points.flatMap((p) => [p.equalTotal, p.strategyTotal]),
        ...(replay.comparison?.points.map((p) => p.strategyTotal) ?? []),
      ),
    [replay],
  );
  const refreshed = useMemo(
    () =>
      details
        .map((s) => s.summary.pulled_at ?? s.summary.latest_refresh_at ?? '')
        .filter(Boolean)
        .sort()[0],
    [details],
  );
  const shownPredictions = useMemo(
    () =>
      predictions?.pairs.filter(
        (p) => !hidden.includes(p.model_a) && !hidden.includes(p.model_b),
      ) ?? [],
    [predictions, hidden],
  );
  useEffect(() => {
    let active = true;
    updateAllocatorError(false);
    refreshOrRestore(submissionAllocators, { force: retry > 0 })
      .then((result) => {
        if (active) updateAllocators(result.allocators);
      })
      .catch(() => {
        if (active) updateAllocatorError(true);
      });
    return () => {
      active = false;
    };
  }, [retry]);
  useEffect(() => {
    let active = true;
    if (peekDetails() === null) {
      updateLoading(true);
      void restoreDetails().then((saved) => {
        if (active && saved) {
          updateDetails(saved);
          updateLoading(false);
        }
      });
    }
    loadDetails(items, { force: retry > 0 }).then((result) => {
      if (!active) return;
      updateDetails(result.details);
      updateFailed(result.failed);
      updateLoading(false);
    });
    updatePredictionError(false);
    refreshOrRestore(submissionCorrelations, { force: retry > 0 })
      .then((result) => {
        if (active) updatePredictions(result);
      })
      .catch(() => {
        if (active) updatePredictionError(true);
      });
    return () => {
      active = false;
    };
  }, [items, retry]);
  useEffect(() => {
    if (view !== 'replay' || loading) return;
    const controller = new AbortController();
    const request = {
      models: details.filter((d) => !hidden.includes(d.model_name)).map((d) => d.model_name),
      allocator,
      metric,
      regime,
      upload,
      lookback,
      period,
      initial_capital: capital,
      round_budget: budget,
      comparison_allocator: comparisonAllocator || null,
    };
    const rawParameters = parameters,
      rawComparison = comparisonParameters;
    const cacheKey = JSON.stringify([request, rawParameters, rawComparison]);
    const cache = replayCache.get(details) ?? new Map<string, AllocationReplay>();
    replayCache.set(details, cache);
    // Debounce only while typing numbers or JSON; view and select changes replay at once.
    const typed = JSON.stringify([rawParameters, rawComparison, lookback, capital, budget]);
    const debounce =
      typedReplayInputs.current !== null && typedReplayInputs.current !== typed ? 250 : 0;
    typedReplayInputs.current = typed;
    const cached = cache.get(cacheKey);
    if (cached) {
      updateReplay(cached);
      updateReplayError('');
      updateReplayLoading(false);
      return;
    }
    replay = emptyReplay;
    updateReplay(replay);
    replayError = '';
    updateReplayError(replayError);
    replayLoading = true;
    updateReplayLoading(replayLoading);
    const timer = setTimeout(async () => {
      try {
        const parsed: unknown = JSON.parse(rawParameters);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed))
          throw new Error('Parameters must be a JSON object.');
        const comparison: unknown = JSON.parse(rawComparison);
        if (!comparison || typeof comparison !== 'object' || Array.isArray(comparison))
          throw new Error('Comparison parameters must be a JSON object.');
        const result = await createApi(globalThis.fetch, controller.signal).getAllocationReplay({
          ...request,
          parameters: parsed as Record<string, unknown>,
          comparison_parameters: comparison as Record<string, unknown>,
        });
        cache.set(cacheKey, result);
        if (!controller.signal.aborted) {
          replay = result;
          updateReplay(replay);
        }
      } catch (error) {
        if (!controller.signal.aborted) {
          replayError = error instanceof Error ? error.message : 'Replay failed.';
          updateReplayError(replayError);
        }
      } finally {
        if (!controller.signal.aborted) {
          replayLoading = false;
          updateReplayLoading(replayLoading);
        }
      }
    }, debounce);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [
    view,
    loading,
    details,
    allocator,
    metric,
    regime,
    upload,
    lookback,
    period,
    capital,
    budget,
    comparisonAllocator,
    parameters,
    comparisonParameters,
  ]);
  return (
    <section className={['portfolio', 'nui-p9scfx'].filter(Boolean).join(' ')}>
      <header className={['toolbar', 'nui-p9scfx'].filter(Boolean).join(' ')}>
        <div className={['toolbar-title', 'nui-p9scfx'].filter(Boolean).join(' ')}>
          <div className="nui-p9scfx">
            <h2 className="nui-p9scfx">{'Model relationships & allocation'}</h2>
            <p className="nui-p9scfx">
              {'Explore diversification, then compare weekly allocation rules with equal weights.'}
            </p>
          </div>
          <span className={['muted', 'nui-p9scfx'].filter(Boolean).join(' ')}>
            {'Snapshot '}
            {formatDate(refreshed)}
          </span>
        </div>
        <nav
          aria-label="Portfolio analysis"
          className={['pill-tabs', 'nui-p9scfx'].filter(Boolean).join(' ')}
        >
          {[
            ['correlations', 'Score correlations'],
            ['replay', 'Allocation replay'],
            ['predictions', 'Prediction overlap'],
          ].length
            ? Array.from([
                ['correlations', 'Score correlations'],
                ['replay', 'Allocation replay'],
                ['predictions', 'Prediction overlap'],
              ]).map(([value, label], __index) => (
                <Fragment key={__index}>
                  <Button
                    variant="control"
                    aria-pressed={view === value}
                    onClick={() => selectView(value)}
                    className={[
                      `pill-tab pill-tab-sm ${view === value ? 'pill-tab-active' : 'text-muted-foreground hover:text-foreground'}`,
                      'nui-p9scfx',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {label}
                  </Button>
                </Fragment>
              ))
            : null}
        </nav>
      </header>
      <div className={['body', 'nui-p9scfx'].filter(Boolean).join(' ')}>
        {loading ? (
          <LoadingState variant="chart" label="Loading saved model histories"></LoadingState>
        ) : (
          <>
            {failed.length ? (
              <p role="alert" className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                {'Could not load '}
                {failed.join(', ')}
                {'. Results exclude these models. '}
                <Button
                  variant="control"
                  onClick={() => {
                    retry++;
                    updateRetry(retry);
                    return retry;
                  }}
                  className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                >
                  {'Retry'}
                </Button>
              </p>
            ) : null}
            <details open={true} className={['selection', 'nui-p9scfx'].filter(Boolean).join(' ')}>
              <summary className="nui-p9scfx">
                <span className="nui-p9scfx">{'Models'}</span>
                <span className={['count', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  {selected.length}
                  {'/'}
                  {details.length}
                  {' selected'}
                </span>
              </summary>
              <div className={['model-tools', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                <Button
                  variant="control"
                  onClick={() => {
                    hidden = [];
                    updateHidden(hidden);
                    return hidden;
                  }}
                  className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                >
                  {'Select all'}
                </Button>
                <Button
                  variant="control"
                  onClick={() => {
                    hidden = details.map((s) => s.model_name);
                    updateHidden(hidden);
                    return hidden;
                  }}
                  className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                >
                  {'Clear'}
                </Button>
                {view !== 'predictions' ? (
                  <Button
                    variant="control"
                    onClick={() => {
                      hidden = series.filter((s) => s.points.length < 20).map((s) => s.name);
                      updateHidden(hidden);
                      return hidden;
                    }}
                    className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                  >
                    {'20+ observations'}
                  </Button>
                ) : null}
              </div>
              <div className={['models', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                {series.length
                  ? Array.from(series).map((s, __index) => (
                      <Fragment key={__index}>
                        <label
                          className={[
                            hidden.includes(s.name) ? 'off' : '',
                            view !== 'predictions' && s.points.length === 0 ? 'empty' : '',
                            'nui-p9scfx',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <Input
                            type="checkbox"
                            checked={!hidden.includes(s.name)}
                            onChange={() => toggle(s.name)}
                            className="nui-p9scfx"
                          />
                          <span className="nui-p9scfx">{s.name}</span>
                          {view !== 'predictions' ? (
                            <small className="nui-p9scfx">{s.points.length}</small>
                          ) : null}
                        </label>
                      </Fragment>
                    ))
                  : null}
              </div>
            </details>
            {view !== 'predictions' ? (
              <>
                <div className={['controls', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {'Score'}
                    <NativeSelect
                      value={metric}
                      onChange={(event) => {
                        const next = event.currentTarget.value;
                        if (
                          event.currentTarget.querySelector(`option[value="${CSS.escape(next)}"]`)
                        ) {
                          metric = next as HistoryMetric;
                          updateMetric(metric);
                        }
                      }}
                      className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                    >
                      {view !== 'replay'
                        ? Object.entries(neutralMetrics).length
                          ? Array.from(Object.entries(neutralMetrics)).map(
                              ([value, label], __index) => (
                                <Fragment key={__index}>
                                  <option value={value} className="nui-p9scfx">
                                    {label}
                                  </option>
                                </Fragment>
                              ),
                            )
                          : null
                        : null}
                      <option value="bmc" className="nui-p9scfx">
                        {'BMC'}
                      </option>
                      {view !== 'replay' || regime === 'legacy20' ? (
                        <>
                          <option value="mmc20" className="nui-p9scfx">
                            {'MMC 20'}
                          </option>
                          <option value="corr20" className="nui-p9scfx">
                            {'CORR 20'}
                          </option>
                        </>
                      ) : null}
                      {view !== 'replay' || regime === 'ender60' ? (
                        <>
                          <option value="mmc60" className="nui-p9scfx">
                            {'MMC 60'}
                          </option>
                          <option value="corr60" className="nui-p9scfx">
                            {'CORR 60'}
                          </option>
                        </>
                      ) : null}
                    </NativeSelect>
                  </label>
                  <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {'Upload'}
                    <NativeSelect
                      value={upload}
                      onChange={(event) => {
                        const next = event.currentTarget.value;
                        upload = next;
                        updateUpload(upload);
                      }}
                      className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                    >
                      <option value="current" className="nui-p9scfx">
                        {'Current upload'}
                      </option>
                      <option value="all" className="nui-p9scfx">
                        {'Slot history'}
                      </option>
                    </NativeSelect>
                  </label>
                  <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {'Evaluation period'}
                    <NativeSelect
                      value={period}
                      onChange={(event) => {
                        const next = event.currentTarget.value;
                        period = next;
                        updatePeriod(period);
                      }}
                      className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                    >
                      <option value="all" className="nui-p9scfx">
                        {'All rounds'}
                      </option>
                      <option value="26" className="nui-p9scfx">
                        {'Last 26 rounds'}
                      </option>
                      <option value="52" className="nui-p9scfx">
                        {'Last 52 rounds'}
                      </option>
                      <option value="100" className="nui-p9scfx">
                        {'Last 100 rounds'}
                      </option>
                    </NativeSelect>
                  </label>
                  {view === 'correlations' ? (
                    <>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Scores'}
                        <NativeSelect
                          value={scope}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            scope = next;
                            updateScope(scope);
                          }}
                          className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        >
                          <option value="resolved" className="nui-p9scfx">
                            {'Resolved only'}
                          </option>
                          <option value="all" className="nui-p9scfx">
                            {'All scored'}
                          </option>
                          <option value="provisional" className="nui-p9scfx">
                            {'Provisional only'}
                          </option>
                        </NativeSelect>
                      </label>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Correlation'}
                        <NativeSelect
                          value={method}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            method = next;
                            updateMethod(method);
                          }}
                          className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        >
                          <option value="pearson" className="nui-p9scfx">
                            {'Pearson'}
                          </option>
                          <option value="spearman" className="nui-p9scfx">
                            {'Spearman'}
                          </option>
                        </NativeSelect>
                      </label>
                      <label className={['control-toggle', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        <Input
                          type="checkbox"
                          checked={common}
                          onChange={(event) => {
                            const next = event.currentTarget.checked;
                            common = next;
                            updateCommon(common);
                          }}
                          className="nui-p9scfx"
                        />
                        {'Common rounds across selected models'}
                      </label>
                    </>
                  ) : (
                    <>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Lookback · resolved rounds'}
                        <Input
                          type="number"
                          min="3"
                          max="100"
                          step="1"
                          value={lookback}
                          onChange={(event) => {
                            const next = event.currentTarget.valueAsNumber;
                            lookback = next;
                            updateLookback(lookback);
                          }}
                          className={['control-input', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        />
                      </label>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Allocator'}
                        <NativeSelect
                          value={allocator}
                          onChange={(event) => {
                            ((event) => {
                              const next = event.currentTarget.value;
                              allocator = next;
                              updateAllocator(allocator);
                            })(event);
                            (() => {
                              parameters = '{}';
                              updateParameters(parameters);
                              if (allocator === comparisonAllocator) {
                                comparisonAllocator = '';
                                updateComparisonAllocator(comparisonAllocator);
                              }
                              comparisonParameters = '{}';
                              updateComparisonParameters(comparisonParameters);
                            })();
                          }}
                          className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        >
                          {allocators.length
                            ? Array.from(allocators).map((a, __index) => (
                                <Fragment key={__index}>
                                  <option value={a.name} className="nui-p9scfx">
                                    {a.label}
                                    {' · '}
                                    {a.kind}
                                  </option>
                                </Fragment>
                              ))
                            : null}
                        </NativeSelect>
                      </label>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Compare with'}
                        <NativeSelect
                          value={comparisonAllocator}
                          onChange={(event) => {
                            ((event) => {
                              const next = event.currentTarget.value;
                              comparisonAllocator = next;
                              updateComparisonAllocator(comparisonAllocator);
                            })(event);
                            (() => {
                              comparisonParameters = '{}';
                              updateComparisonParameters(comparisonParameters);
                              return comparisonParameters;
                            })();
                          }}
                          className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        >
                          <option value="" className="nui-p9scfx">
                            {'Equal weight only'}
                          </option>
                          {allocators.filter(
                            (a) => a.name !== allocator && a.name !== 'equal_weight',
                          ).length
                            ? Array.from(
                                allocators.filter(
                                  (a) => a.name !== allocator && a.name !== 'equal_weight',
                                ),
                              ).map((a, __index) => (
                                <Fragment key={__index}>
                                  <option value={a.name} className="nui-p9scfx">
                                    {a.label}
                                  </option>
                                </Fragment>
                              ))
                            : null}
                        </NativeSelect>
                      </label>
                      {comparisonAllocator ? (
                        <label
                          className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        >
                          {'Comparison parameters · JSON'}
                          <Input
                            type="text"
                            value={comparisonParameters}
                            onChange={(event) => {
                              const next = event.currentTarget.value;
                              comparisonParameters = next;
                              updateComparisonParameters(comparisonParameters);
                            }}
                            spellCheck="false"
                            className={['control-input', 'nui-p9scfx'].filter(Boolean).join(' ')}
                          />
                        </label>
                      ) : null}
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Scoring regime'}
                        <NativeSelect
                          value={regime}
                          onChange={(event) => {
                            ((event) => {
                              const next = event.currentTarget.value;
                              regime = next;
                              updateRegime(regime);
                            })(event);
                            (() => {
                              metric = 'bmc';
                              updateMetric(metric);
                              return metric;
                            })();
                          }}
                          className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        >
                          <option value="legacy20" className="nui-p9scfx">
                            {'Legacy 20 · before round 1343'}
                          </option>
                          <option value="ender60" className="nui-p9scfx">
                            {'Ender 60 · round 1343 onward'}
                          </option>
                        </NativeSelect>
                      </label>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Parameters · JSON'}
                        <Input
                          type="text"
                          value={parameters}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            parameters = next;
                            updateParameters(parameters);
                          }}
                          spellCheck="false"
                          className={['control-input', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        />
                      </label>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Initial paper capital'}
                        <Input
                          type="number"
                          min="0.01"
                          step="1"
                          value={capital}
                          onChange={(event) => {
                            const next = event.currentTarget.valueAsNumber;
                            capital = next;
                            updateCapital(capital);
                          }}
                          className={['control-input', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        />
                      </label>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Budget per round'}
                        <Input
                          type="number"
                          min="0.01"
                          step="0.1"
                          value={budget}
                          onChange={(event) => {
                            const next = event.currentTarget.valueAsNumber;
                            budget = next;
                            updateBudget(budget);
                          }}
                          className={['control-input', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        />
                      </label>
                    </>
                  )}
                </div>
                <p className={['caption', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  {upload === 'current'
                    ? 'Current upload: only rounds opened after the recorded upload start. Unknown upload starts are excluded.'
                    : 'Slot history can mix different uploaded models.'}
                  {view === 'correlations'
                    ? 'Each cell uses shared rounds; hover or focus for dates and sample size. Fewer than 20 observations is thin evidence.'
                    : 'Resolved scores only. Period limits evaluation; earlier history remains available for warmup.'}
                </p>
              </>
            ) : null}
            {view === 'correlations' ? (
              <>
                <div className={['legend', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  <span className={['scale', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    <i
                      className="nui-p9scfx"
                      style={{
                        ...parseStyle('background:rgba(251,146,60,.5)'),
                      }}
                    ></i>
                    {'−1 · move oppositely'}
                  </span>
                  <span className={['scale', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    <i className="nui-p9scfx"></i>
                    {'0 · little linear / rank relationship'}
                  </span>
                  <span className={['scale', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    <i
                      className="nui-p9scfx"
                      style={{
                        ...parseStyle('background:rgba(56,189,248,.5)'),
                      }}
                    ></i>
                    {'+1 · move together'}
                  </span>
                </div>
                {selected.length >= 2 && !pairs.length ? (
                  <p className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {
                      'No correlation is available for this selection. Each pair needs at least three shared observations with varying scores. Try a wider period or deselect models with little history when using common rounds.'
                    }
                  </p>
                ) : null}
                {selected.length < 2 ? (
                  <p className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {'Select at least two models to compare.'}
                  </p>
                ) : (
                  <CorrelationMatrix
                    label={metric.toUpperCase()}
                    names={matrixNames}
                    matrix={matrix}
                    onPick={pickPair}
                  />
                )}
                {focused ? (
                  <div className={['pair-detail', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    <div className={['panel', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <h3 className="nui-p9scfx">
                        {focused.a}
                        {' × '}
                        {focused.b}
                      </h3>
                      <p className="nui-p9scfx">
                        {method}
                        {formatNumber(focused.r, 3)}
                        {' · '}
                        {focused.n}
                        {' shared rounds · '}
                        {focused.first}
                        {'–'}
                        {focused.last}
                      </p>
                      <Button
                        variant="control"
                        onClick={() => {
                          hidden = details
                            .filter((s) => ![focused.a, focused.b].includes(s.model_name))
                            .map((s) => s.model_name);
                          updateHidden(hidden);
                          selectView('replay');
                        }}
                        className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                      >
                        {'Compare weekly allocation for this pair →'}
                      </Button>
                    </div>
                    <div className={['panel', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <h3 className="nui-p9scfx">{'Correlation through time'}</h3>
                      {rolling.length ? (
                        <>
                          <svg
                            viewBox="0 0 500 130"
                            role="img"
                            aria-label="Rolling correlation over 26 shared observations"
                            className="nui-p9scfx"
                          >
                            <line
                              x1="15"
                              x2="480"
                              y1="65"
                              y2="65"
                              stroke="#555"
                              strokeDasharray="3 5"
                              className="nui-p9scfx"
                            ></line>
                            <path
                              d={rolling
                                .map(
                                  (p, i) =>
                                    `${i ? 'L' : 'M'}${15 + (i / Math.max(1, rolling.length - 1)) * 465},${65 - p.r * 50}`,
                                )
                                .join(' ')}
                              fill="none"
                              stroke="#38bdf8"
                              strokeWidth="2"
                              className="nui-p9scfx"
                            ></path>
                            <text x="15" y="125" className="nui-p9scfx">
                              {rolling[0].round}
                            </text>
                            <text x="450" y="125" className="nui-p9scfx">
                              {rolling.at(-1)?.round}
                            </text>
                          </svg>
                          <p className="nui-p9scfx">
                            {'26 shared observations · latest '}
                            {formatNumber(rolling.at(-1)?.r, 3)}
                            {' · vertical range −1 to +1'}
                          </p>
                        </>
                      ) : (
                        <p className="nui-p9scfx">
                          {'Needs 26 shared observations for a rolling view.'}
                        </p>
                      )}
                    </div>
                  </div>
                ) : null}
                <p className={['caption footnote', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  {
                    'Missing or constant series have no coefficient. Overlapping return horizons reduce independence; round counts are not independent sample counts. Correlation alone does not establish a momentum effect.'
                  }
                </p>
              </>
            ) : view === 'replay' ? (
              <>
                {allocatorError ? (
                  <p role="alert" className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {'Allocators could not be loaded. '}
                    <Button
                      variant="control"
                      onClick={() => {
                        retry++;
                        updateRetry(retry);
                        return retry;
                      }}
                      className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                    >
                      {'Retry'}
                    </Button>
                  </p>
                ) : null}
                <div className={['method', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  <p className={['method-lead', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {
                      'Historical score replay. Saved scores may have been revised; original point-in-time snapshots are unavailable. Resolution dates are enforced, but this is not a tradable staking backtest or an NMR return estimate.'
                    }
                  </p>
                  <p className="nui-p9scfx">
                    {'Monday 00:00 UTC decisions use '}
                    {lookback}
                    {
                      ' available resolved observations per eligible model. At least two models need full warmup. Weights apply to new rounds; existing principal remains locked until resolution. The equal-weight baseline uses the same eligible models and capital. Missing outcomes are excluded from both score sums. Date-only resolution is available the following day.'
                    }
                  </p>
                  {replay.as_of ? (
                    <p className="nui-p9scfx">
                      {'As of '}
                      {formatDate(replay.as_of)}
                      {' · '}
                      {strategyLabel}
                      {' principal: '}
                      {formatNumber(replay.capital.strategy.idle, 2)}
                      {' idle / '}
                      {formatNumber(replay.capital.strategy.locked, 2)}
                      {' locked in '}
                      {replay.capital.strategy.positions}
                      {' positions. Equal weight: '}
                      {formatNumber(replay.capital.equal.idle, 2)}
                      {' idle / '}
                      {formatNumber(replay.capital.equal.locked, 2)}
                      {' locked. '}
                      {replay.comparison ? (
                        <>
                          {comparisonLabel}
                          {': '}
                          {formatNumber(replay.comparison.capital.strategy.idle, 2)}
                          {' idle / '}
                          {formatNumber(replay.comparison.capital.strategy.locked, 2)}
                          {' locked. '}
                        </>
                      ) : null}
                      {' Paper units; principal only, no payout simulation.'}
                    </p>
                  ) : null}
                </div>
                {replayLoading ? (
                  <LoadingState variant="chart" label="Replaying saved observations"></LoadingState>
                ) : replayError ? (
                  <p role="alert" className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {replayError}
                  </p>
                ) : null}
                {replay.points.length ? (
                  <>
                    <div className={['stats', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <div className="nui-p9scfx">
                        <span className="nui-p9scfx">{'Equal weight · score sum'}</span>
                        <strong className="nui-p9scfx">{formatNumber(replay.equalTotal, 4)}</strong>
                      </div>
                      <div className="nui-p9scfx">
                        <span className="nui-p9scfx">
                          {strategyLabel}
                          {' · score sum'}
                        </span>
                        <strong className="nui-p9scfx">
                          {formatNumber(replay.strategyTotal, 4)}
                        </strong>
                      </div>
                      {replay.comparison ? (
                        <div className="nui-p9scfx">
                          <span className="nui-p9scfx">
                            {comparisonLabel}
                            {' · score sum'}
                          </span>
                          <strong className="nui-p9scfx">
                            {formatNumber(replay.comparison.strategyTotal, 4)}
                          </strong>
                        </div>
                      ) : null}
                      <div className="nui-p9scfx">
                        <span className="nui-p9scfx">{'Strategy minus equal'}</span>
                        <strong
                          className={[
                            replay.strategyTotal >= replay.equalTotal ? 'positive' : '',
                            'nui-p9scfx',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {formatNumber(replay.strategyTotal - replay.equalTotal, 4)}
                        </strong>
                      </div>
                      <div className="nui-p9scfx">
                        <span className="nui-p9scfx">{'Weeks strategy wins'}</span>
                        <strong className="nui-p9scfx">
                          {winningWeeks}
                          {' / '}
                          {evaluatedWeeks.length}
                        </strong>
                      </div>
                    </div>
                    <div className={['chart', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <div className={['legend', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        <span className="nui-p9scfx">
                          <i
                            className={['dot', 'nui-p9scfx'].filter(Boolean).join(' ')}
                            style={{
                              ...parseStyle('background:#a1a1aa'),
                            }}
                          ></i>
                          {'Equal weight'}
                        </span>
                        <span className="nui-p9scfx">
                          <i
                            className={['dot', 'nui-p9scfx'].filter(Boolean).join(' ')}
                            style={{
                              ...parseStyle('background:#38bdf8'),
                            }}
                          ></i>
                          {strategyLabel}
                        </span>
                        {replay.comparison ? (
                          <span className="nui-p9scfx">
                            <i
                              className={['dot', 'nui-p9scfx'].filter(Boolean).join(' ')}
                              style={{
                                ...parseStyle('background:#fbbf24'),
                              }}
                            ></i>
                            {comparisonLabel}
                          </span>
                        ) : null}
                        <span className={['axis-note', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                          {'Cumulative '}
                          {metric.toUpperCase()}
                          {' · score units'}
                        </span>
                      </div>
                      <svg
                        viewBox="0 0 970 300"
                        role="img"
                        aria-label={`Cumulative ${metric.toUpperCase()}: equal weight, ${strategyLabel}${replay.comparison ? `, ${comparisonLabel}` : ''}`}
                        className="nui-p9scfx"
                      >
                        {[0, 1, 2, 3, 4].length
                          ? Array.from([0, 1, 2, 3, 4]).map((nextFrame, __index) => (
                              <Fragment key={__index}>
                                {(() => {
                                  const value = low + ((high - low) * nextFrame) / 4;
                                  return (
                                    <>
                                      <line
                                        x1="55"
                                        x2="940"
                                        y1={260 - (nextFrame * 235) / 4}
                                        y2={260 - (nextFrame * 235) / 4}
                                        stroke="#ffffff12"
                                        className="nui-p9scfx"
                                      ></line>
                                      <text
                                        x="2"
                                        y={264 - (nextFrame * 235) / 4}
                                        className="nui-p9scfx"
                                      >
                                        {formatNumber(value, 3)}
                                      </text>
                                    </>
                                  );
                                })()}
                              </Fragment>
                            ))
                          : null}
                        <path
                          d={path('equalTotal')}
                          fill="none"
                          stroke="#a1a1aa"
                          strokeWidth="2"
                          className="nui-p9scfx"
                        ></path>
                        <path
                          d={path('strategyTotal')}
                          fill="none"
                          stroke="#38bdf8"
                          strokeWidth="2.5"
                          className="nui-p9scfx"
                        ></path>
                        {replay.comparison ? (
                          <path
                            d={path('strategyTotal', replay.comparison.points)}
                            fill="none"
                            stroke="#fbbf24"
                            strokeWidth="2"
                            className="nui-p9scfx"
                          ></path>
                        ) : null}
                        <text x="55" y="290" className="nui-p9scfx">
                          {'Round '}
                          {replay.points[0].round}
                        </text>
                        <text x="855" y="290" className="nui-p9scfx">
                          {'Round '}
                          {replay.points.at(-1)?.round}
                        </text>
                      </svg>
                    </div>
                    <div className={['scroll', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <Table aria-label="Allocation comparison" className="nui-p9scfx">
                        <TableHeader className="nui-p9scfx">
                          <TableRow className="nui-p9scfx">
                            <TableHead className="nui-p9scfx">{'Allocator'}</TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {metric.toUpperCase()}
                              {' sum'}
                            </TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {'Mean per round'}
                            </TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {'Positive rounds'}
                            </TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {'Mean weekly turnover'}
                            </TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody className="nui-p9scfx">
                          {comparisonRows.length
                            ? Array.from(comparisonRows).map((row, __index) => (
                                <Fragment key={__index}>
                                  <TableRow className="nui-p9scfx">
                                    <TableCell className="nui-p9scfx">{row.label}</TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(row.total, 5)}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(row.total / row.values.length, 5)}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {row.values.filter((v) => v > 0).length}
                                      {' / '}
                                      {row.values.length}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {row.turnover === null
                                        ? '—'
                                        : `${formatNumber(row.turnover * 100, 1)}%`}
                                    </TableCell>
                                  </TableRow>
                                </Fragment>
                              ))
                            : null}
                        </TableBody>
                      </Table>
                    </div>
                    <p className={['caption', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      {replay.points.length}
                      {' evaluated rounds · '}
                      {replay.skipped}
                      {' excluded for warmup or incomplete coverage · '}
                      {replay.undated}
                      {' observations missing timing · mean weekly turnover '}
                      {formatNumber(
                        turnovers.length
                          ? (turnovers.reduce((a, b) => a + b, 0) / turnovers.length) * 100
                          : null,
                        1,
                      )}
                      {'%. Turnover includes the cash weight; initial allocation is excluded.'}
                    </p>
                    {turnovers.length && turnovers.every((value) => value < 1e-10) ? (
                      <p className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {
                          'The selected holdings never changed across these weeks. Any advantage here reflects model selection; this replay does not demonstrate successful rotation.'
                        }
                      </p>
                    ) : null}
                    <div className={['controls', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <label className={['control-label', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                        {'Week starting · UTC'}
                        <NativeSelect
                          value={activeWeek?.week}
                          onChange={(event) => {
                            week = event.currentTarget.value;
                            updateWeek(week);
                            return week;
                          }}
                          className={['control-select', 'nui-p9scfx'].filter(Boolean).join(' ')}
                        >
                          {[...replay.weeks].reverse().length
                            ? Array.from([...replay.weeks].reverse()).map((w, __index) => (
                                <Fragment key={__index}>
                                  <option value={w.week} className="nui-p9scfx">
                                    {w.week}
                                    {' · '}
                                    {w.evaluated}
                                    {' evaluated rounds'}
                                  </option>
                                </Fragment>
                              ))
                            : null}
                        </NativeSelect>
                      </label>
                      <Button
                        variant="control"
                        onClick={download}
                        className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                      >
                        {'Export weekly weights'}
                      </Button>
                      <Button
                        variant="control"
                        onClick={downloadReceipt}
                        className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                      >
                        {'Export replay receipt'}
                      </Button>
                    </div>
                    <div className={['scroll', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <Table className="nui-p9scfx">
                        <TableHeader className="nui-p9scfx">
                          <TableRow className="nui-p9scfx">
                            <TableHead className="nui-p9scfx">{'Model'}</TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {'Historical mean'}
                            </TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {'Equal weight'}
                            </TableHead>
                            <TableHead className="nui-p9scfx">
                              {strategyLabel}
                              {' weight'}
                            </TableHead>
                            {replay.comparison ? (
                              <TableHead
                                className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                              >
                                {comparisonLabel}
                                {' weight'}
                              </TableHead>
                            ) : null}
                          </TableRow>
                        </TableHeader>
                        <TableBody className="nui-p9scfx">
                          {(activeWeek?.weights ?? []).length
                            ? Array.from(activeWeek?.weights ?? []).map((w, __index) => (
                                <Fragment key={__index}>
                                  <TableRow className="nui-p9scfx">
                                    <TableCell
                                      className={['mono', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {w.name}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(w.signal, 5)}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(w.equal * 100, 1)}
                                      {'%'}
                                    </TableCell>
                                    <TableCell className="nui-p9scfx">
                                      <div
                                        className={['weight', 'nui-p9scfx']
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className="nui-p9scfx"
                                          style={{
                                            width: `${w.strategy * 100}%`,
                                          }}
                                        ></span>
                                        <b className="nui-p9scfx">
                                          {formatNumber(w.strategy * 100, 1)}
                                          {'%'}
                                        </b>
                                      </div>
                                    </TableCell>
                                    {replay.comparison ? (
                                      <TableCell
                                        className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                      >
                                        {formatNumber(
                                          (comparisonWeek?.weights.find((c) => c.name === w.name)
                                            ?.strategy ?? 0) * 100,
                                          1,
                                        )}
                                        {'%'}
                                      </TableCell>
                                    ) : null}
                                  </TableRow>
                                </Fragment>
                              ))
                            : null}
                        </TableBody>
                      </Table>
                    </div>
                  </>
                ) : !replayLoading && !replayError ? (
                  <p className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {
                      'No comparable rounds yet. Select models with enough resolved history, shorten the lookback, or widen the period. '
                    }
                    {replay.skipped}
                    {' rounds lack warmup or complete coverage; '}
                    {replay.undated}
                    {' observations lack timing.'}
                  </p>
                ) : null}
                <p className={['caption footnote', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  {
                    'This uses today’s selected model universe and revised historical scores. Changing models, lookback or strategy parameters after inspecting results can overfit. Overlapping rounds are dependent. Any apparent advantage needs a frozen rule and future observation; score sums include unfunded capital as cash and are not returns. Fees, burns, payouts and stake-change delays are not modeled. Evaluation starts with fresh capital and no open positions.'
                  }
                </p>
              </>
            ) : (
              <>
                <h3 className={['prediction-title', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                  {'Prediction overlap'}
                </h3>
                {predictions?.prediction_source === 'numerai_selected_submissions' ? (
                  <p className={['caption', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {'Round '}
                    {predictions.round}
                    {
                      ' selected submissions. Pearson and Spearman correlations compare the same tickers across each pair of uploads.'
                    }
                  </p>
                ) : predictions?.artifact ? (
                  <p className={['caption', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {
                      'Historical package validation predictions. Correlations are averaged across shared eras.'
                    }
                  </p>
                ) : null}
                {predictionError ? (
                  <p role="alert" className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {'Prediction analysis could not be loaded. '}
                    <Button
                      variant="control"
                      onClick={() => {
                        retry++;
                        updateRetry(retry);
                        return retry;
                      }}
                      className={['control-button', 'nui-p9scfx'].filter(Boolean).join(' ')}
                    >
                      {'Retry'}
                    </Button>
                  </p>
                ) : !predictions ? (
                  <LoadingState
                    variant="table"
                    label="Loading prediction analysis"
                    rows={3}
                    compact={true}
                  ></LoadingState>
                ) : !shownPredictions.length ? (
                  <p className={['notice', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                    {
                      'No saved prediction pairs for this selection. Other pairs remain unavailable until matching prediction artifacts are analyzed.'
                    }
                  </p>
                ) : (
                  <>
                    <p className={['caption', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      {'Source snapshot '}
                      {formatDate(predictions.source_generated_at)}
                      {' · '}
                      {predictions.artifact}
                      {'. '}
                      {shownPredictions.length}
                      {' available pairs.'}
                    </p>
                    <div className={['scroll', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                      <Table className="nui-p9scfx">
                        <TableHeader className="nui-p9scfx">
                          <TableRow className="nui-p9scfx">
                            <TableHead className="nui-p9scfx">{'Models'}</TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {'Mean Pearson'}
                            </TableHead>
                            <TableHead className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}>
                              {'Mean Spearman'}
                            </TableHead>
                            <TableHead className="nui-p9scfx">{'Coverage'}</TableHead>
                            <TableHead className="nui-p9scfx">{'Upload match'}</TableHead>
                          </TableRow>
                        </TableHeader>
                        <TableBody className="nui-p9scfx">
                          {shownPredictions.length
                            ? Array.from(shownPredictions).map((p, __index) => (
                                <Fragment key={__index}>
                                  <TableRow className="nui-p9scfx">
                                    <TableCell
                                      className={['mono', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {p.model_a}
                                      {' × '}
                                      {p.model_b}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(p.pearson_mean, 3)}
                                    </TableCell>
                                    <TableCell
                                      className={['num', 'nui-p9scfx'].filter(Boolean).join(' ')}
                                    >
                                      {formatNumber(p.spearman_mean, 3)}
                                    </TableCell>
                                    <TableCell className="nui-p9scfx">
                                      {p.first_era}
                                      {p.first_era !== p.last_era ? (
                                        <>
                                          {'–'}
                                          {p.last_era}
                                          {' · '}
                                          {p.eras}
                                          {' eras'}
                                        </>
                                      ) : null}
                                      <small className="nui-p9scfx">
                                        {p.common_rows.toLocaleString()}
                                        {' shared rows'}
                                      </small>
                                    </TableCell>
                                    <TableCell className="nui-p9scfx">
                                      {p.current_uploads_match
                                        ? 'Current IDs match'
                                        : 'Historical / upload changed'}
                                    </TableCell>
                                  </TableRow>
                                </Fragment>
                              ))
                            : null}
                        </TableBody>
                      </Table>
                    </div>
                  </>
                )}
              </>
            )}
          </>
        )}
      </div>
    </section>
  );
}
