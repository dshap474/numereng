import './UnityAnalysis.css';

import { scaleTime } from 'd3-scale';
import { Button, NativeSelect } from 'numereng-ui';
import { type ChartState, LineChart, Tooltip } from 'numereng-ui/charts/numeric';
import { Fragment, useEffect, useId, useMemo, useState } from 'react';
import {
  api,
  type ExperimentBenchmarks,
  type ExperimentRoundResult,
  type ExperimentRun,
  type WorkspaceRun,
} from '$lib/api/client';
import { whenIdle } from '$lib/api/persist';
import { loadSeries, missingSeries, seriesCacheKey, unityPerEraCache } from '$lib/api/seriesCache';
import LoadingState from '$lib/components/ui/LoadingState';
import { metricNumber } from '$lib/metrics/canonical';
import { startVisiblePolling } from '$lib/polling';
import { AppLink } from '$lib/react/navigation';
import { renderSlot, type Snippet, untrack, useMount } from '$lib/react/view';
import type { SourceContext } from '$lib/source';
import MetricComparisonChart from './MetricComparisonChart';

// --------------------------------------------------------------------------- //
// Experiment runs and cancellable persisted-series reads
// --------------------------------------------------------------------------- //
type LeadView = {
  label: string;
  content: Snippet<
    [
      {
        windowMode: 'full' | 'last200';
      },
    ]
  >;
  guide?: Snippet;
};
type PerformanceGroupKey = {
  key: string;
  label: string;
};
type PerformanceExtra = {
  key: string;
  label: string;
  emptyMessage: string;
};
type PerformanceSeriesMeta = {
  key: string;
  label: string;
  color: string;
};
type Tab = (typeof tabs)[number] | typeof foldTab | string;
// Optional grouping (e.g. seeds of one config or best config per experiment): rank groups by mean NBMC200 and average their curves by date.
type PerformanceGroup = PerformanceGroupKey & {
  runs: ExperimentRun[];
};
type PlottedGroup = PerformanceGroup & {
  sourceKey: string;
};
const tabs = ['Contribution', 'Performance', 'Stability'] as const;
const foldTab = 'Held-out folds';
const diagnosticViews = ['Payout components', 'Target analysis'] as const;
export default function UnityAnalysis(props: {
  experimentId?: string;
  runs: ExperimentRun[];
  roundResults: ExperimentRoundResult[];
  source: SourceContext;
  performanceLimit?: number;
  performanceSort?: 'best' | 'recent';
  borderless?: boolean;
  leadView?: LeadView;
  trailingViews?: readonly LeadView[];
  baseViews?: readonly (typeof tabs)[number][];
  performanceGroup?: (run: ExperimentRun) => PerformanceGroupKey | null;
  performanceExtras?: PerformanceExtra[];
  performanceNoun?: string;
  highlightedKey?: string | null;
  showPerformanceLegend?: boolean;
  initialTab?: string | null;
  defaultWindowMode?: 'full' | 'last200';
  windowLabels?: {
    last200?: string;
    full?: string;
    allowLast200?: boolean;
  };
  onTabChange?: (view: string) => void;
  onPerformanceSeriesChange?: (series: PerformanceSeriesMeta[]) => void;
}) {
  function toggleBenchmarks() {
    showBenchmarks = !showBenchmarks;
    updateShowBenchmarks(showBenchmarks);
    try {
      localStorage.setItem(benchmarkPreference, String(showBenchmarks));
    } catch {
      /* Keep the in-memory preference. */
    }
  }
  function name(run: ExperimentRun): string {
    const label =
      run.run_name ?? (run as WorkspaceRun).config_label?.replace(/\.json$/, '') ?? run.run_id;
    return `${label}${run.seed != null && !label.includes(`s${run.seed}`) ? ` · seed ${run.seed}` : ''}`;
  }
  function hasRunScores(view: (typeof tabs)[number], windowSuffix: string): boolean {
    if (view === 'Performance')
      return unityRuns.some(
        (run) =>
          metricNumber(run.metrics, `${nbmc}${windowSuffix}_mean`) != null ||
          metricNumber(run.metrics, `ncorr${windowSuffix}_mean`) != null,
      );
    const xKey = view === 'Stability' ? `${nbmc}${windowSuffix}_mean` : `ncorr${windowSuffix}_mean`;
    const yKey = `${nbmc}${windowSuffix}_${view === 'Stability' ? 'sharpe' : 'mean'}`;
    return unityRuns.some(
      (run) => metricNumber(run.metrics, xKey) != null && metricNumber(run.metrics, yKey) != null,
    );
  }
  function series(run: ExperimentRun, metric: string) {
    void seriesVersion;
    const cached = unityPerEraCache.get(seriesCacheKey(source, run.run_id))?.[metric] ?? [];
    const rows = cached.map(([date, value]) => ({
      date,
      value,
    }));
    return windowMode === 'last200' ? (rows.length >= 200 ? rows.slice(-200) : []) : rows;
  }

  // --------------------------------------------------------------------------- //
  // Explicit metric coordinates and dated performance curves
  // --------------------------------------------------------------------------- //
  function pointsFor(view: (typeof tabs)[number] | (typeof diagnosticViews)[number]) {
    const targetSuffix =
      target === 'target_jupiter_60'
        ? ''
        : `_${target.replace(/^target_/, '').replaceAll('_', '')}`;
    const xKey =
      view === 'Stability'
        ? `${nbmc}${suffix}_mean`
        : `ncorr${view === 'Target analysis' ? targetSuffix : ''}${suffix}_mean`;
    const yKey =
      view === 'Stability'
        ? `${nbmc}${suffix}_sharpe`
        : `${view === 'Payout components' ? 'nmmc' : nbmc}${view === 'Target analysis' ? targetSuffix : ''}${suffix}_mean`;
    const compared = new Map(unityRuns.map((run) => [run.run_id, run]));
    if (view === 'Contribution' || view === 'Stability') {
      for (const reference of references) {
        if (!compared.has(reference.run.run_id)) compared.set(reference.run.run_id, reference.run);
      }
    }
    return [...compared.values()]
      .filter(
        (run) => view !== 'Target analysis' || (run.target_train ?? run.target_col) === target,
      )
      .map((run) => {
        const reference =
          view === 'Contribution' || view === 'Stability'
            ? referenceById.get(run.run_id)
            : undefined;
        return {
          id: run.run_id,
          name: reference?.label ?? name(run),
          model_type: run.model_type ?? 'Unknown',
          target: view === 'Target analysis' ? target : 'target_jupiter_60',
          x: metricNumber(run.metrics, xKey),
          y: metricNumber(run.metrics, yKey),
          is_champion: run.is_champion,
          source_type: 'run' as const,
          benchmark_label: reference?.label,
          color: reference?.color,
          experiment_name:
            reference?.experiment_name ?? (run as WorkspaceRun).experiment_name ?? undefined,
        };
      })
      .sort((a, b) => Number(Boolean(a.benchmark_label)) - Number(Boolean(b.benchmark_label)));
  }
  function averagedSeries(members: ExperimentRun[]) {
    const byDate = new Map<string, number[]>();
    for (const run of members) {
      for (const row of series(run, performanceMetric))
        byDate.set(row.date, [...(byDate.get(row.date) ?? []), row.value]);
    }
    return [...byDate.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([date, values]) => ({
        date,
        value: values.reduce((sum, value) => sum + value, 0) / values.length,
      }));
  }
  function formatScoredDate(value: unknown): string {
    return value instanceof Date ? value.toISOString().slice(0, 10) : '';
  }
  const _defaulttrailingViews = useMemo<NonNullable<(typeof props)['trailingViews']>>(() => [], []);
  const _defaultperformanceExtras = useMemo<NonNullable<(typeof props)['performanceExtras']>>(
    () => [],
    [],
  );
  const {
    experimentId,
    runs,
    roundResults,
    source,
    performanceLimit = Infinity,
    performanceSort = 'best',
    borderless = false,
    leadView,
    trailingViews = _defaulttrailingViews,
    baseViews,
    performanceGroup,
    performanceExtras = _defaultperformanceExtras,
    performanceNoun = 'configs',
    highlightedKey = null,
    showPerformanceLegend = false,
    initialTab = null,
    defaultWindowMode,
    windowLabels,
    onTabChange,
    onPerformanceSeriesChange,
  } = props;
  const benchmarksAvailable = useMemo(() => Boolean(experimentId), [experimentId]);
  const nbmc = 'neutral_benchmark_contribution';
  const colors = [
    '#8bb9ff',
    '#e4b374',
    '#b2d4a3',
    '#c6abf0',
    '#ed9cae',
    '#7ad9d1',
    '#f39c6b',
    '#d9e07c',
    '#98a6f8',
    '#f28b82',
  ];
  let [diagnosticsOpen, updateDiagnosticsOpen] = useState(() => false);
  let [diagnosticView, updateDiagnosticView] = useState<(typeof diagnosticViews)[number]>(
    () => 'Payout components',
  );
  let [chosenTab, updateChosenTab] = useState<Tab | null>(() => untrack(() => initialTab ?? null));
  let [hoveredLegendKey, updateHoveredLegendKey] = useState<string | null>(() => null);
  let [chosenGroup, updateChosenGroup] = useState(() => '');
  const groups = useMemo(
    () => [
      ...new Set(
        roundResults.flatMap((row) => (row.comparison_group ? [row.comparison_group] : [])),
      ),
    ],
    [roundResults],
  );
  const activeGroup = useMemo(
    () => (groups.includes(chosenGroup) ? chosenGroup : groups[0]),
    [groups, chosenGroup],
  );
  const foldPoints = useMemo(
    () =>
      roundResults
        .filter((row) => row.comparison_group && row.comparison_group === activeGroup)
        .map((row, i) => ({
          id: row.result_id,
          name: row.name,
          model_type: '',
          target: row.target_payout ?? '',
          x: metricNumber(row.metrics, 'ncorr_mean'),
          y: metricNumber(row.metrics, `${nbmc}_mean`),
          is_champion: false,
          source_type: 'fold_result' as const,
          color: colors[i] ?? `hsl(${(i * 137.508) % 360} 60% 68%)`,
        })),
    [roundResults, activeGroup],
  );
  let [chosenWindow, updateChosenWindow] = useState<'full' | 'last200' | null>(() => null);
  let [performanceMode, updatePerformanceMode] = useState<'cumulative' | 'rolling'>(
    () => 'cumulative',
  );
  let [chosenPerformanceMetric, updateChosenPerformanceMetric] = useState<string | null>(
    () => null,
  );
  const infoId = useId();
  let [seriesVersion, updateSeriesVersion] = useState(() => 0);
  let [errors, updateErrors] = useState<string[]>(() => []);
  let [loading, updateLoading] = useState(() => false);
  let [showBenchmarks, updateShowBenchmarks] = useState(() => true);
  let [benchmarks, updateBenchmarks] = useState<ExperimentBenchmarks | null>(() => null);
  let [loadedGroup, updateLoadedGroup] = useState<string | undefined>();
  let [benchmarkContext, updateBenchmarkContext] = useState(() => '');
  let [benchmarkError, updateBenchmarkError] = useState(() => '');
  const benchmarkPreference = 'numereng.unity.benchmarks';
  let [target, updateTarget] = useState(() => 'target_jupiter_60');
  const primaryRankKey =
    defaultWindowMode === 'full' ? `${nbmc}_mean` : `${nbmc}_last_200_dates_mean`;
  const fallbackRankKey =
    defaultWindowMode === 'full' ? `${nbmc}_last_200_dates_mean` : `${nbmc}_mean`;
  const unityRuns = useMemo(
    () =>
      runs
        .filter(
          (run) =>
            run.scoring_contract === 'classic-unity-v1' ||
            (!run.scoring_contract && metricNumber(run.metrics, 'ncorr_mean') != null),
        )
        .toSorted(
          (a, b) =>
            (metricNumber(b.metrics, primaryRankKey) ??
              metricNumber(b.metrics, fallbackRankKey) ??
              -Infinity) -
            (metricNumber(a.metrics, primaryRankKey) ??
              metricNumber(a.metrics, fallbackRankKey) ??
              -Infinity),
        ),
    [runs, primaryRankKey, fallbackRankKey],
  );
  const views = useMemo((): readonly Tab[] => {
    const available = tabs.filter((view) =>
      ['', '_last_200_dates'].some((windowSuffix) => hasRunScores(view, windowSuffix)),
    );
    const lead = leadView ? [leadView.label] : [];
    const trailing = trailingViews.map((view) => view.label);
    const shown = (list: readonly (typeof tabs)[number][]) =>
      baseViews ? list.filter((view) => baseViews.includes(view)) : list;
    if (groups.length) return [...lead, ...shown(available), ...trailing, foldTab];
    return [...lead, ...shown(available.length ? available : tabs), ...trailing];
  }, [unityRuns, leadView, trailingViews, baseViews, groups]);
  const hasRecentContribution = useMemo(
    () =>
      unityRuns.some(
        (run) =>
          metricNumber(run.metrics, 'ncorr_last_200_dates_mean') != null &&
          metricNumber(run.metrics, `${nbmc}_last_200_dates_mean`) != null,
      ),
    [unityRuns],
  );
  const defaultTab = useMemo(
    () =>
      leadView ? leadView.label : groups.length && !hasRecentContribution ? foldTab : views[0],
    [leadView, groups, hasRecentContribution, views],
  );
  const tab = useMemo(
    () => (chosenTab && views.includes(chosenTab) ? chosenTab : defaultTab),
    [chosenTab, views, defaultTab],
  );
  const activeTrailingView = useMemo(
    () => trailingViews.find((view) => view.label === tab),
    [trailingViews, tab],
  );
  const hasFullScores = useMemo(() => tabs.some((view) => hasRunScores(view, '')), [unityRuns]);
  const allowLast200 = windowLabels?.allowLast200 ?? true;
  const windowMode = useMemo<'full' | 'last200'>(() => {
    if (!allowLast200) return 'full';
    if (chosenWindow != null) return chosenWindow;
    if (defaultWindowMode != null) return defaultWindowMode;
    return hasRecentContribution || !hasFullScores ? 'last200' : 'full';
  }, [allowLast200, chosenWindow, defaultWindowMode, hasRecentContribution, hasFullScores]);
  const windowOptions = useMemo<readonly ['last200' | 'full', string][]>(() => {
    const fullLabel = windowLabels?.full ?? 'Full history';
    const recentLabel = windowLabels?.last200 ?? 'Last 200 dates';
    if (!allowLast200) return [['full', fullLabel]];
    return defaultWindowMode === 'full'
      ? [
          ['full', fullLabel],
          ['last200', recentLabel],
        ]
      : [
          ['last200', recentLabel],
          ['full', fullLabel],
        ];
  }, [allowLast200, defaultWindowMode, windowLabels]);
  const benchmarkGroup = useMemo(
    () => (tab === foldTab ? activeGroup : undefined),
    [tab, activeGroup],
  );
  const targets = useMemo(
    () => [
      ...new Set(unityRuns.map((run) => run.target_train ?? run.target_col ?? 'target_jupiter_60')),
    ],
    [unityRuns],
  );
  const performanceMetrics = useMemo(
    () => [
      ...[nbmc, 'ncorr'].filter((metric) =>
        unityRuns.some(
          (run) =>
            metricNumber(run.metrics, `${metric}_mean`) != null ||
            metricNumber(run.metrics, `${metric}_last_200_dates_mean`) != null,
        ),
      ),
      ...performanceExtras.map((extra) => extra.key),
    ],
    [unityRuns, performanceExtras],
  );
  // Extra metrics (e.g. churn) are levels, not returns: always plot their rolling mean, never a cumulative sum.
  // Extra metrics (e.g. churn) are levels, not returns: always plot their rolling mean, never a cumulative sum.

  const performanceMetric = useMemo(
    () =>
      chosenPerformanceMetric && performanceMetrics.includes(chosenPerformanceMetric)
        ? chosenPerformanceMetric
        : (performanceMetrics[0] ?? nbmc),
    [chosenPerformanceMetric, performanceMetrics],
  );
  const performanceExtra = useMemo(
    () => performanceExtras.find((extra) => extra.key === performanceMetric),
    [performanceExtras, performanceMetric],
  );
  const curveMode = useMemo(
    () => (performanceExtra ? 'rolling' : performanceMode),
    [performanceExtra, performanceMode],
  );
  const suffix = useMemo(() => (windowMode === 'last200' ? '_last_200_dates' : ''), [windowMode]);
  const runRevision = useMemo(
    () => JSON.stringify(unityRuns.map((run) => [run.run_id, run.status, run.metrics])),
    [unityRuns],
  );
  const comparisonRevision = useMemo(
    () =>
      JSON.stringify(
        roundResults
          .filter((row) => row.comparison_group === activeGroup)
          .map((row) => [row.result_id, row.metrics]),
      ),
    [roundResults, activeGroup],
  );
  const references = useMemo(
    () =>
      benchmarksAvailable && showBenchmarks && loadedGroup === benchmarkGroup
        ? (benchmarks?.items ?? [])
        : [],
    [benchmarksAvailable, showBenchmarks, loadedGroup, benchmarkGroup, benchmarks],
  );
  const referenceById = useMemo(
    () => new Map(references.map((reference) => [reference.run.run_id, reference])),
    [references],
  );
  const scoredPerformanceRuns = useMemo(
    () =>
      [
        ...new Map(
          [...unityRuns, ...references.map((reference) => reference.run)].map((run) => [
            run.run_id,
            run,
          ]),
        ).values(),
      ].filter(
        (run) =>
          metricNumber(run.metrics, `${performanceMetric}_mean`) != null ||
          metricNumber(run.metrics, `${performanceMetric}_last_200_dates_mean`) != null,
      ),
    [unityRuns, references, performanceMetric],
  );
  // Optional grouping (e.g. seeds of one config or best config per experiment): rank groups by mean NBMC200 and average their curves by date.
  const allPerformanceGroups = useMemo((): PerformanceGroup[] => {
    if (!performanceGroup) return [];
    const grouped = new Map<string, PerformanceGroup>();
    for (const run of scoredPerformanceRuns) {
      const resolved = performanceGroup(run);
      if (!resolved) continue;
      const { key, label } = resolved;
      const group = grouped.get(key) ?? {
        key,
        label,
        runs: [],
      };
      group.runs.push(run);
      grouped.set(key, group);
    }
    const score = (group: PerformanceGroup) => {
      const values = group.runs.flatMap(
        (run) =>
          metricNumber(run.metrics, primaryRankKey) ??
          metricNumber(run.metrics, fallbackRankKey) ??
          [],
      );
      return values.length
        ? values.reduce((sum, value) => sum + value, 0) / values.length
        : -Infinity;
    };
    const latest = (group: PerformanceGroup) =>
      group.runs.reduce((best, run) => (run.created_at > best ? run.created_at : best), '');
    return [...grouped.values()].toSorted((a, b) =>
      performanceSort === 'recent'
        ? latest(b).localeCompare(latest(a)) || score(b) - score(a)
        : score(b) - score(a),
    );
  }, [performanceGroup, scoredPerformanceRuns, performanceSort, primaryRankKey, fallbackRankKey]);
  const performanceGroups = useMemo<PlottedGroup[]>(
    () =>
      allPerformanceGroups.slice(0, performanceLimit).map((group, index) => ({
        ...group,
        sourceKey: group.key,
        key: `group-${index}`,
      })),
    [allPerformanceGroups, performanceLimit],
  );
  const performanceRuns = useMemo(
    () =>
      performanceGroup
        ? performanceGroups.flatMap((group) => group.runs)
        : scoredPerformanceRuns.slice(0, performanceLimit),
    [performanceGroup, performanceGroups, scoredPerformanceRuns, performanceLimit],
  );
  const points = useMemo(
    () =>
      tab === foldTab
        ? [
            ...foldPoints,
            ...references.map((reference) => ({
              id: reference.run.run_id,
              name: reference.label,
              benchmark_label: reference.label,
              color: reference.color,
              model_type: reference.run.model_type ?? 'Unknown',
              target: 'target_jupiter_60',
              is_champion: false,
              experiment_name: reference.experiment_name ?? undefined,
              source_type: 'run' as const,
              x: metricNumber(reference.run.metrics, 'ncorr_mean'),
              y: metricNumber(reference.run.metrics, `${nbmc}_mean`),
            })),
          ]
        : tabs.includes(tab as (typeof tabs)[number])
          ? pointsFor(tab as (typeof tabs)[number])
          : [],
    [tab, foldPoints, references, target, suffix, unityRuns, referenceById],
  );
  const diagnosticPoints = useMemo(
    () => pointsFor(diagnosticView),
    [target, suffix, unityRuns, references, referenceById, diagnosticView],
  );
  const scoredDiagnosticPoints = useMemo(
    () => diagnosticPoints.filter((point) => point.x != null && point.y != null),
    [diagnosticPoints],
  );
  const curves = useMemo(
    () =>
      performanceGroup
        ? performanceGroups.map((group) => ({
            key: group.key,
            values: averagedSeries(group.runs),
          }))
        : performanceRuns.map((run) => ({
            key: run.run_id,
            values: series(run, performanceMetric),
          })),
    [
      performanceGroup,
      performanceGroups,
      seriesVersion,
      source,
      windowMode,
      performanceMetric,
      performanceRuns,
    ],
  );
  const chartData = useMemo(() => {
    const dated = new Map<string, Record<string, Date | number | null>>();
    for (const { key, values } of curves) {
      let cumulative = 0;
      let rolling = 0;
      values.forEach((row, index) => {
        cumulative += row.value;
        rolling += row.value - (index >= 52 ? values[index - 52].value : 0);
        const item = dated.get(row.date) ?? {
          date: new Date(`${row.date.slice(0, 10)}T00:00:00Z`),
          ...Object.fromEntries(curves.map((curve) => [curve.key, null])),
        };
        item[key] = curveMode === 'cumulative' ? cumulative : index >= 51 ? rolling / 52 : null;
        dated.set(row.date, item);
      });
    }
    return [...dated.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([, row]) => row);
  }, [curves, curveMode]);
  const baseChartSeries = useMemo(
    () =>
      performanceGroup
        ? performanceGroups.map((group, index) => ({
            key: group.key,
            sourceKey: group.sourceKey,
            label: `${group.label}${group.runs.length > 1 ? ` · ${group.runs.length} seeds` : ''}`,
            value: group.key,
            color:
              index < colors.length ? colors[index] : `hsl(${(index * 137.508) % 360} 60% 68%)`,
          }))
        : performanceRuns.map((run, index) => ({
            key: run.run_id,
            sourceKey: run.run_id,
            label: referenceById.get(run.run_id)?.label ?? name(run),
            value: run.run_id,
            color:
              referenceById.get(run.run_id)?.color ??
              (index < colors.length ? colors[index] : `hsl(${(index * 137.508) % 360} 60% 68%)`),
          })),
    [performanceGroup, performanceGroups, performanceRuns, referenceById],
  );
  const effectiveHighlightKey = useMemo(
    () => hoveredLegendKey ?? highlightedKey,
    [hoveredLegendKey, highlightedKey],
  );
  const hasActiveHighlight = useMemo(
    () =>
      effectiveHighlightKey != null &&
      baseChartSeries.some((item) => item.sourceKey === effectiveHighlightKey),
    [effectiveHighlightKey, baseChartSeries],
  );
  const chartSeries = useMemo(() => {
    const many = baseChartSeries.length > 12;
    const styled = baseChartSeries.map((item, index) => {
      const isHighlighted = hasActiveHighlight && item.sourceKey === effectiveHighlightKey;
      const isDimmed = hasActiveHighlight && !isHighlighted;
      const isLead = index < 12;
      return {
        key: item.key,
        sourceKey: item.sourceKey,
        label: item.label,
        value: item.value,
        color: item.color,
        isLead,
        props: {
          opacity: isHighlighted ? 1 : isDimmed ? 0.1 : many && !isLead ? 0.28 : 0.88,
          strokeWidth: isHighlighted ? 2.75 : isDimmed ? 1.1 : many && !isLead ? 1.1 : 1.75,
        },
      };
    });
    if (hasActiveHighlight) {
      return [
        ...styled.filter((item) => item.sourceKey !== effectiveHighlightKey),
        ...styled.filter((item) => item.sourceKey === effectiveHighlightKey),
      ];
    }
    // Render background curves first so the top 12 under the active Best/Recent sort sit crisply on top.
    return many
      ? [...styled.filter((item) => !item.isLead), ...styled.filter((item) => item.isLead)]
      : styled;
  }, [baseChartSeries, hasActiveHighlight, effectiveHighlightKey]);
  useMount(() => {
    try {
      showBenchmarks = localStorage.getItem(benchmarkPreference) !== 'false';
      updateShowBenchmarks(showBenchmarks);
    } catch {
      /* Browser storage is optional. */
    }
  });
  // Callers may pass a fresh `source` literal on every render; effects key on its values instead.
  const sourceKind = source.source_kind ?? null;
  const sourceId = source.source_id ?? null;
  useEffect(() => {
    if (!showBenchmarks || !experimentId) return;
    const group = benchmarkGroup;
    const id = experimentId;
    const context = { source_kind: sourceKind, source_id: sourceId };
    const contextKey = JSON.stringify([id, context.source_kind, context.source_id, group]);
    void runRevision;
    if (group !== undefined) void comparisonRevision;
    if (contextKey !== untrack(() => benchmarkContext)) {
      benchmarks = null;
      updateBenchmarks(benchmarks);
      benchmarkError = '';
      updateBenchmarkError(benchmarkError);
      benchmarkContext = contextKey;
      updateBenchmarkContext(benchmarkContext);
    }
    return startVisiblePolling(async (signal) => {
      try {
        const result = await api.getExperimentBenchmarks(id, signal, context, group);
        if (signal.aborted) return;
        loadedGroup = group;
        updateLoadedGroup(loadedGroup);
        if (JSON.stringify(result) !== JSON.stringify(benchmarks)) {
          benchmarks = result;
          updateBenchmarks(benchmarks);
        }
        benchmarkError = '';
        updateBenchmarkError(benchmarkError);
      } catch {
        if (!signal.aborted) {
          benchmarkError =
            'Benchmarks could not refresh. Showing the last loaded references and retrying automatically.';
          updateBenchmarkError(benchmarkError);
        }
      }
    }, 15_000);
  }, [
    showBenchmarks,
    experimentId,
    benchmarkGroup,
    sourceKind,
    sourceId,
    runRevision,
    comparisonRevision,
  ]);
  // Series are requested by content, not array identity: parent re-renders (hover, polling) must
  // not abort and restart an in-flight batch.
  const performanceRunIds = useMemo(
    () => performanceRuns.map((run) => run.run_id).join(','),
    [performanceRuns],
  );
  const performanceMetricKeys = [
    ...new Set([nbmc, 'ncorr', performanceMetric, ...performanceExtras.map((extra) => extra.key)]),
  ].join(',');
  useEffect(() => {
    void runRevision;
    void performanceRunIds;
    const selectedRuns = untrack(() => performanceRuns);
    const context = { source_kind: sourceKind, source_id: sourceId };
    const metricKeys = performanceMetricKeys.split(',');
    const active = tab === 'Performance';
    if (!missingSeries(selectedRuns, metricKeys, context).length) {
      if (active) {
        loading = false;
        updateLoading(loading);
        errors = [];
        updateErrors(errors);
      }
      return;
    }
    const controller = new AbortController();
    const load = () => {
      if (active) {
        loading = selectedRuns.every(
          (run) => !unityPerEraCache.has(seriesCacheKey(context, run.run_id)),
        );
        updateLoading(loading);
        errors = [];
        updateErrors(errors);
      }
      void loadSeries({
        runs: selectedRuns,
        metricKeys,
        source: context,
        signal: controller.signal,
      }).then(({ failed }) => {
        if (controller.signal.aborted) return;
        errors = failed;
        updateErrors(errors);
        loading = false;
        updateLoading(loading);
        seriesVersion += 1;
        updateSeriesVersion(seriesVersion);
      });
    };
    // Off the Performance tab, warm its series once the page is idle so opening it is instant.
    let cancelIdle = () => {};
    if (active) load();
    else cancelIdle = whenIdle(load, 4_000);
    return () => {
      cancelIdle();
      controller.abort();
    };
  }, [tab, runRevision, performanceRunIds, performanceMetricKeys, sourceKind, sourceId]);
  useEffect(() => {
    onTabChange?.(tab);
  }, [onTabChange, tab]);
  useEffect(() => {
    onPerformanceSeriesChange?.(
      tab === 'Performance'
        ? baseChartSeries.map(({ sourceKey, label, color }) => ({
            key: sourceKey,
            label,
            color,
          }))
        : [],
    );
  }, [onPerformanceSeriesChange, tab, baseChartSeries]);
  return (() => {
    const performanceTooltip = ({ context }: { context: ChartState }) =>
      (() => {
        const row = context.tooltip?.data as Record<string, Date | number | null> | undefined;
        return (
          <>
            {row
              ? (() => {
                  const entries = baseChartSeries
                    .map((item) => ({
                      ...item,
                      val: typeof row[item.key] === 'number' ? (row[item.key] as number) : null,
                    }))
                    .filter(
                      (
                        item,
                      ): item is typeof item & {
                        val: number;
                      } => item.val != null && Number.isFinite(item.val),
                    )
                    .sort((a, b) => b.val - a.val);
                  const pinned = effectiveHighlightKey
                    ? entries.find((item) => item.sourceKey === effectiveHighlightKey)
                    : undefined;
                  const topEntries = entries.slice(0, 10);
                  const shown =
                    pinned && !topEntries.some((item) => item.key === pinned.key)
                      ? [pinned, ...topEntries.slice(0, 9)]
                      : topEntries;
                  return (
                    <Tooltip.Root context={context}>
                      {() => (
                        <>
                          <div
                            className={[
                              'min-w-[240px] max-w-[340px] space-y-1.5 text-xs',
                              'nui-1113hb4',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <div
                              className={['font-medium text-foreground', 'nui-1113hb4']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {formatScoredDate(row.date)}
                            </div>
                            <div
                              className={['space-y-0.5 text-[11px] tabular-nums', 'nui-1113hb4']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {shown.length
                                ? Array.from(shown).map((item, __index) => (
                                    <Fragment key={item.key}>
                                      <div
                                        className={[
                                          `flex items-center justify-between gap-3 ${item.sourceKey === effectiveHighlightKey ? 'font-semibold text-foreground' : 'text-foreground/85'}`,
                                          'nui-1113hb4',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            'flex min-w-0 items-center gap-1.5',
                                            'nui-1113hb4',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <span
                                            className={[
                                              'size-2 shrink-0 rounded-full',
                                              'nui-1113hb4',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                            style={{
                                              background: item.color,
                                            }}
                                          ></span>
                                          <span
                                            className={['truncate', 'nui-1113hb4']
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {item.label}
                                          </span>
                                        </span>
                                        <span
                                          className={['shrink-0 font-mono', 'nui-1113hb4']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {item.val.toFixed(4)}
                                        </span>
                                      </div>
                                    </Fragment>
                                  ))
                                : null}
                              {entries.length > shown.length ? (
                                <div
                                  className={[
                                    'pt-0.5 text-[10px] text-muted-foreground',
                                    'nui-1113hb4',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'+'}
                                  {entries.length - shown.length}
                                  {' more · hover sidebar to isolate'}
                                </div>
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
      <>
        <section
          aria-label="Unity analysis"
          className={[
            `bg-card h-full min-h-0 flex flex-col ${borderless ? 'overflow-hidden' : 'border border-border rounded-lg overflow-auto'}`,
            'nui-1113hb4',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={[
              `border-b border-border ${borderless ? 'px-4 py-2 gap-2' : 'px-5 pt-3 pb-3 gap-3'} flex flex-wrap items-center justify-between shrink-0`,
              'nui-1113hb4',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            <section
              aria-label="Unity chart view"
              className={['pill-tabs flex-wrap', 'nui-1113hb4'].filter(Boolean).join(' ')}
            >
              {views.length
                ? Array.from(views).map((label, __index) => (
                    <Fragment key={__index}>
                      <Button
                        variant="control"
                        type="button"
                        onClick={() => {
                          chosenTab = label;
                          updateChosenTab(chosenTab);
                          return chosenTab;
                        }}
                        className={[
                          `pill-tab pill-tab-sm ${tab === label ? 'pill-tab-active' : ''}`,
                          'nui-1113hb4',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {label}
                      </Button>
                    </Fragment>
                  ))
                : null}
            </section>
            <div
              className={['ml-auto flex flex-wrap items-center gap-3', 'nui-1113hb4']
                .filter(Boolean)
                .join(' ')}
            >
              {tab === foldTab ? (
                <NativeSelect
                  aria-label="Fold comparison"
                  value={activeGroup}
                  onChange={(event) => {
                    chosenGroup = event.currentTarget.value;
                    updateChosenGroup(chosenGroup);
                    return chosenGroup;
                  }}
                  className={[
                    'max-w-full rounded-md border border-border bg-card px-2 py-1.5 text-xs',
                    'nui-1113hb4',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {groups.length
                    ? Array.from(groups).map((group, __index) => (
                        <Fragment key={__index}>
                          <option value={group} className="nui-1113hb4">
                            {group}
                          </option>
                        </Fragment>
                      ))
                    : null}
                </NativeSelect>
              ) : (
                <section
                  aria-label="Scoring window"
                  className={[
                    'flex rounded-md border border-border overflow-hidden text-xs',
                    'nui-1113hb4',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {windowOptions.length
                    ? Array.from(windowOptions).map(([value, label], __index) => (
                        <Fragment key={value}>
                          <Button
                            variant="control"
                            type="button"
                            aria-pressed={windowMode === value}
                            onClick={() => {
                              chosenWindow = value;
                              updateChosenWindow(chosenWindow);
                              return chosenWindow;
                            }}
                            className={[
                              `px-2 py-1 ${windowMode === value ? 'bg-primary text-primary-foreground' : 'text-muted-foreground'}`,
                              'nui-1113hb4',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {label}
                          </Button>
                        </Fragment>
                      ))
                    : null}
                </section>
              )}
              {benchmarksAvailable ? (
                <Button
                  variant="control"
                  type="button"
                  aria-pressed={showBenchmarks}
                  onClick={toggleBenchmarks}
                  className={[
                    `min-h-10 rounded-md border border-border px-3 text-xs transition-colors hover:bg-muted focus-visible:outline-2 focus-visible:outline-primary ${showBenchmarks ? 'bg-muted text-foreground' : 'text-muted-foreground'}`,
                    'nui-1113hb4',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {' Benchmarks '}
                </Button>
              ) : null}
              {tab !== foldTab ? (
                <Button
                  variant="control"
                  type="button"
                  popoverTarget={infoId}
                  aria-label="About these charts"
                  title="About these charts"
                  className={[
                    'h-7 w-7 shrink-0 rounded-full text-muted-foreground hover:text-foreground hover:bg-muted focus-visible:outline-2 focus-visible:outline-primary flex items-center justify-center',
                    'nui-1113hb4',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <svg
                    aria-hidden="true"
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    className="nui-1113hb4"
                  >
                    <circle cx="12" cy="12" r="9" className="nui-1113hb4"></circle>
                    <path d="M12 11v6" className="nui-1113hb4"></path>
                    <circle
                      cx="12"
                      cy="7.5"
                      r=".8"
                      fill="currentColor"
                      stroke="none"
                      className="nui-1113hb4"
                    ></circle>
                  </svg>
                </Button>
              ) : null}
            </div>
          </div>
          <div
            className={[
              `${borderless ? 'px-3 pt-2 pb-1.5 gap-2 overflow-hidden' : 'p-5 gap-4'} flex-1 min-h-0 flex flex-col`,
              'nui-1113hb4',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            {benchmarksAvailable && showBenchmarks ? (
              <>
                {benchmarkError ? (
                  <p
                    role="status"
                    className={['text-xs text-amber-300', 'nui-1113hb4'].filter(Boolean).join(' ')}
                  >
                    {benchmarkError}
                  </p>
                ) : null}
                {references.length ? (
                  <section
                    aria-label="Historical benchmarks"
                    className={[
                      'flex flex-wrap items-center gap-x-4 gap-y-2 text-xs',
                      'nui-1113hb4',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <span
                      title={
                        benchmarks?.selection_mode === 'automatic'
                          ? `Top three by NBMC200 among ${benchmarks.eligible_runs ?? 0} eligible runs; full-history NBMC breaks ties. Refreshes every 15 seconds.`
                          : benchmarks?.pinned_at
                            ? `Pinned ${benchmarks.pinned_at.slice(0, 10)}; ranked by recent contribution.`
                            : undefined
                      }
                      className={['text-muted-foreground', 'nui-1113hb4'].filter(Boolean).join(' ')}
                    >
                      {benchmarks?.selection_mode === 'automatic'
                        ? 'Best NBMC200'
                        : 'Historical references'}
                    </span>
                    {references.length
                      ? Array.from(references).map((reference, __index) => (
                          <Fragment key={reference.run.run_id}>
                            <span
                              title={`${reference.experiment_name ?? reference.run.experiment_id} · ${reference.run.run_id}`}
                              className={['inline-flex items-center gap-1.5', 'nui-1113hb4']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <svg
                                aria-hidden="true"
                                viewBox="0 0 12 12"
                                fill="none"
                                stroke={reference.color}
                                strokeWidth="1.5"
                                strokeLinecap="round"
                                className={['h-3 w-3 shrink-0', 'nui-1113hb4']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <path d="M6 1v10M1 6h10" className="nui-1113hb4"></path>
                              </svg>
                              {reference.label}
                            </span>
                          </Fragment>
                        ))
                      : null}
                  </section>
                ) : !benchmarkError ? (
                  <p
                    role="status"
                    className={['text-xs text-muted-foreground', 'nui-1113hb4']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {benchmarks?.reason || 'Loading historical references…'}
                  </p>
                ) : null}
              </>
            ) : null}
            {leadView && tab === leadView.label ? (
              renderSlot(leadView.content, {
                windowMode,
              })
            ) : activeTrailingView ? (
              renderSlot(activeTrailingView.content, {
                windowMode,
              })
            ) : tab === foldTab ? (
              <>
                <section
                  aria-label="Scored predictions"
                  className={['flex flex-wrap gap-x-4 gap-y-1 text-xs', 'nui-1113hb4']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {foldPoints.length
                    ? Array.from(foldPoints).map((point, __index) => (
                        <Fragment key={__index}>
                          <span
                            className={['inline-flex items-center gap-1.5', 'nui-1113hb4']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <span
                              className={['size-2 rounded-full', 'nui-1113hb4']
                                .filter(Boolean)
                                .join(' ')}
                              style={{
                                background: point.color,
                              }}
                            ></span>
                            {point.name}
                          </span>
                        </Fragment>
                      ))
                    : null}
                </section>
                <MetricComparisonChart
                  points={points}
                  xLabel="NCORR mean"
                  yLabel="Local NBMC mean"
                  chartLabel={activeGroup}
                  className="flex-1 min-h-[320px]"
                ></MetricComparisonChart>
              </>
            ) : tab === 'Performance' ? (
              <>
                <div
                  className={[
                    'flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs shrink-0',
                    'nui-1113hb4',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div
                    className={['flex flex-wrap items-center gap-3', 'nui-1113hb4']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <label className="nui-1113hb4">
                      {'Metric '}
                      <NativeSelect
                        value={performanceMetric}
                        onChange={(event) => {
                          chosenPerformanceMetric = event.currentTarget.value;
                          updateChosenPerformanceMetric(chosenPerformanceMetric);
                          return chosenPerformanceMetric;
                        }}
                        className={['ml-1.5 bg-muted rounded px-1.5 py-0.5', 'nui-1113hb4']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {performanceMetrics.length
                          ? Array.from(performanceMetrics).map((metric, __index) => (
                              <Fragment key={__index}>
                                <option value={metric} className="nui-1113hb4">
                                  {metric === nbmc
                                    ? 'Local NBMC'
                                    : metric === 'ncorr'
                                      ? 'NCORR'
                                      : (performanceExtras.find((extra) => extra.key === metric)
                                          ?.label ?? metric)}
                                </option>
                              </Fragment>
                            ))
                          : null}
                      </NativeSelect>
                    </label>
                    <label className="nui-1113hb4">
                      {'Curve '}
                      <NativeSelect
                        value={curveMode}
                        onChange={(event) => {
                          performanceMode = event.currentTarget.value as typeof performanceMode;
                          updatePerformanceMode(performanceMode);
                          return performanceMode;
                        }}
                        disabled={Boolean(performanceExtra)}
                        title={
                          performanceExtra
                            ? `${performanceExtra.label} is shown as a rolling mean`
                            : undefined
                        }
                        className={[
                          'ml-1.5 bg-muted rounded px-1.5 py-0.5 disabled:opacity-60',
                          'nui-1113hb4',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <option value="cumulative" className="nui-1113hb4">
                          {'Cumulative sum'}
                        </option>
                        <option value="rolling" className="nui-1113hb4">
                          {'Rolling 52-date mean'}
                        </option>
                      </NativeSelect>
                    </label>
                  </div>
                  <div
                    className={[
                      'flex flex-wrap items-center gap-x-3 text-[11px] text-muted-foreground tabular-nums',
                      'nui-1113hb4',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {performanceGroup ? (
                      <span className="nui-1113hb4">
                        {performanceGroups.length < allPerformanceGroups.length
                          ? `${performanceGroups.length}/${allPerformanceGroups.length}`
                          : `All ${performanceGroups.length}`}
                        {performanceNoun}
                        {' · '}
                        {performanceSort === 'recent' ? 'recent first' : 'best first'}
                      </span>
                    ) : scoredPerformanceRuns.length > performanceRuns.length ? (
                      <span className="nui-1113hb4">
                        {'Top '}
                        {performanceRuns.length}
                        {' of '}
                        {scoredPerformanceRuns.length}
                        {' runs'}
                      </span>
                    ) : null}
                    {!loading && chartData.length ? (
                      <span aria-label="Scored date coverage" className="nui-1113hb4" role="img">
                        {chartData.length}
                        {' dates · '}
                        {formatScoredDate(chartData[0].date)}
                        {' → '}
                        {formatScoredDate(chartData[chartData.length - 1].date)}
                      </span>
                    ) : null}
                  </div>
                </div>
                {showPerformanceLegend && baseChartSeries.length ? (
                  <fieldset
                    aria-label="Performance series"
                    onMouseLeave={() => {
                      hoveredLegendKey = null;
                      updateHoveredLegendKey(hoveredLegendKey);
                      return hoveredLegendKey;
                    }}
                    className={[
                      'flex flex-wrap items-center gap-x-4 gap-y-1 text-xs shrink-0',
                      'nui-1113hb4',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {baseChartSeries.length
                      ? Array.from(baseChartSeries).map((item, __index) => (
                          <Fragment key={item.key}>
                            <Button
                              variant="control"
                              type="button"
                              onMouseEnter={() => {
                                hoveredLegendKey = item.sourceKey;
                                updateHoveredLegendKey(hoveredLegendKey);
                                return hoveredLegendKey;
                              }}
                              onMouseLeave={() => {
                                if (hoveredLegendKey === item.sourceKey) {
                                  hoveredLegendKey = null;
                                  updateHoveredLegendKey(hoveredLegendKey);
                                }
                              }}
                              onFocus={() => {
                                hoveredLegendKey = item.sourceKey;
                                updateHoveredLegendKey(hoveredLegendKey);
                                return hoveredLegendKey;
                              }}
                              onBlur={() => {
                                if (hoveredLegendKey === item.sourceKey) {
                                  hoveredLegendKey = null;
                                  updateHoveredLegendKey(hoveredLegendKey);
                                }
                              }}
                              className={[
                                `inline-flex items-center gap-1.5 transition-opacity ${hasActiveHighlight && item.sourceKey !== effectiveHighlightKey ? 'opacity-40' : 'text-foreground'}`,
                                'nui-1113hb4',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <span
                                className={['size-2.5 shrink-0 rounded-full', 'nui-1113hb4']
                                  .filter(Boolean)
                                  .join(' ')}
                                style={{
                                  background: item.color,
                                }}
                              ></span>
                              <span className="nui-1113hb4">{item.label}</span>
                            </Button>
                          </Fragment>
                        ))
                      : null}
                  </fieldset>
                ) : null}
                {errors.length ? (
                  <p
                    role="status"
                    className={['text-xs text-negative shrink-0', 'nui-1113hb4']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Could not load date scores for '}
                    {errors.length}
                    {' runs. Reopen Performance to retry.'}
                  </p>
                ) : null}
                <section
                  aria-label="Unity performance chart"
                  className={['relative flex-1 min-h-0 min-w-0 w-full', 'nui-1113hb4']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {loading ? (
                    <LoadingState variant="chart" label="Loading saved date scores"></LoadingState>
                  ) : chartData.length ? (
                    <LineChart
                      data={chartData}
                      x="date"
                      xScale={scaleTime()}
                      series={chartSeries}
                      axis={true}
                      grid={true}
                      padding={{
                        left: 48,
                        bottom: 24,
                        top: 6,
                        right: 8,
                      }}
                      tooltip={performanceTooltip}
                      props={{
                        xAxis: {
                          ticks: 6,
                          format: (value: Date) => value.toISOString().slice(0, 7),
                          tickLabelProps: {
                            'font-size': 11,
                          },
                        },
                        yAxis: {
                          ticks: 6,
                          tickLabelProps: {
                            'font-size': 11,
                          },
                        },
                      }}
                    ></LineChart>
                  ) : (
                    <p
                      className={['text-sm text-muted-foreground', 'nui-1113hb4']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {performanceExtra && !scoredPerformanceRuns.length
                        ? performanceExtra.emptyMessage
                        : 'No scored date series available for this window.'}
                    </p>
                  )}
                </section>
              </>
            ) : (
              <MetricComparisonChart
                points={points}
                xLabel={tab === 'Stability' ? 'Local NBMC mean' : 'NCORR mean'}
                yLabel={
                  tab === 'Stability'
                    ? 'Local NBMC Sharpe'
                    : windowMode === 'last200'
                      ? 'Local NBMC200'
                      : 'Local NBMC mean'
                }
                chartLabel={`Unity ${tab.toLowerCase()} chart`}
                className="flex-1 min-h-[320px]"
              ></MetricComparisonChart>
            )}
          </div>
        </section>
        <section
          id={infoId}
          popover="auto"
          aria-label="Chart guide"
          className={[
            'chart-guide rounded-lg border border-border bg-card text-foreground p-5 shadow-xl',
            'nui-1113hb4',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={['flex items-center justify-between gap-4 mb-4', 'nui-1113hb4']
              .filter(Boolean)
              .join(' ')}
          >
            <h2 className={['text-sm font-semibold', 'nui-1113hb4'].filter(Boolean).join(' ')}>
              {'About these charts'}
            </h2>
            <Button
              variant="control"
              type="button"
              popoverTarget={infoId}
              popoverTargetAction="hide"
              aria-label="Close chart guide"
              className={[
                'rounded p-1 text-muted-foreground hover:text-foreground focus-visible:outline-2 focus-visible:outline-primary',
                'nui-1113hb4',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {'✕'}
            </Button>
          </div>
          <div
            className={['space-y-4 text-sm text-muted-foreground leading-relaxed', 'nui-1113hb4']
              .filter(Boolean)
              .join(' ')}
          >
            {leadView?.guide ? renderSlot(leadView.guide) : null}
            {trailingViews.length
              ? Array.from(trailingViews).map((trailingView, __index) => (
                  <Fragment key={trailingView.label}>
                    {trailingView.guide ? renderSlot(trailingView.guide) : null}
                  </Fragment>
                ))
              : null}
            {views.includes('Contribution') ? (
              <section className="nui-1113hb4">
                <h3
                  className={['font-medium text-foreground', 'nui-1113hb4']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Contribution · does the model add useful signal?'}
                </h3>
                <p className="nui-1113hb4">
                  {
                    'NCORR measures accuracy after neutralization. Local NBMC measures what the model adds beyond the public benchmark. Plotting both helps identify models that are accurate and add something different.'
                  }
                </p>
                <AppLink
                  href="https://docs.numer.ai/numerai-tournament/models#benchmark-models"
                  target="_blank"
                  rel="noopener noreferrer"
                  className={['text-primary underline underline-offset-2', 'nui-1113hb4']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Numerai: benchmark models'}
                </AppLink>
              </section>
            ) : null}
            <section className="nui-1113hb4">
              <h3
                className={['font-medium text-foreground', 'nui-1113hb4'].filter(Boolean).join(' ')}
              >
                {'Performance · when does it work?'}
              </h3>
              <p className="nui-1113hb4">
                {
                  'Cumulative scores show progress and setbacks through time. The rolling 52-date mean shows whether recent performance is improving or weakening. These are score histories, not investment returns.'
                }
              </p>
              <AppLink
                href="https://github.com/numerai/example-scripts/blob/master/numerai/v6_example_model.ipynb"
                target="_blank"
                rel="noopener noreferrer"
                className={['text-primary underline underline-offset-2', 'nui-1113hb4']
                  .filter(Boolean)
                  .join(' ')}
              >
                {'Numerai: v6 evaluation and cumulative performance'}
              </AppLink>
            </section>
            {views.includes('Stability') ? (
              <section className="nui-1113hb4">
                <h3
                  className={['font-medium text-foreground', 'nui-1113hb4']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Stability · how consistent is it?'}
                </h3>
                <p className="nui-1113hb4">
                  {
                    'Mean local NBMC shows average contribution; Sharpe divides that mean by its standard deviation. Comparing them helps distinguish steady contribution from volatile results. Drawdown measures the largest fall from a cumulative-score peak and remains available in Run Ops.'
                  }
                </p>
                <AppLink
                  href="https://github.com/numerai/example-scripts/blob/master/numerai/v6_example_model.ipynb"
                  target="_blank"
                  rel="noopener noreferrer"
                  className={['text-primary underline underline-offset-2', 'nui-1113hb4']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Numerai: Sharpe and maximum drawdown'}
                </AppLink>
              </section>
            ) : null}
            <section
              className={['border-t border-border pt-3', 'nui-1113hb4'].filter(Boolean).join(' ')}
            >
              <h3
                className={['font-medium text-foreground', 'nui-1113hb4'].filter(Boolean).join(' ')}
              >
                {'Reading this experiment'}
              </h3>
              <p className="nui-1113hb4">
                {
                  'Every run with the required scores is plotted, including every available Performance series. There is no run-selection limit. Failed or unscored runs have no coordinates; identical scores overlap. Individual run details remain in Run Ops.'
                }
              </p>
              <p className={['mt-2', 'nui-1113hb4'].filter(Boolean).join(' ')}>
                {
                  'Local NBMC uses Jupiter60 and the fixed lgbm_jupiter_60 benchmark; it is an offline proxy, distinct from live NBMC and NMMC. Last 200 dates uses the latest 200 eligible scored dates in each run; shorter histories are unavailable. Full history uses all scored dates. Cumulative curves restart at the window’s first date; rolling means need 52 dates. Compare runs over matching evaluation periods.'
                }
              </p>
              <p className={['mt-2', 'nui-1113hb4'].filter(Boolean).join(' ')}>
                {
                  'Benchmarks shows up to three comparable historical runs across these views. Automatic selection ranks completed full-population walk-forward runs by NBMC200, breaking ties with full-history NBMC. Sampled scouts and mismatched scoring inputs are excluded. Open charts refresh every 15 seconds while visible; a leader already in this experiment is highlighted once. The selected leaders stay the same when switching scoring windows, and held-out folds use their own scored dates. These are historical leaders, not promoted champions. Stores can also retain an explicitly pinned reference policy.'
                }
              </p>
            </section>
            <details
              open={diagnosticsOpen}
              onToggle={(event) => {
                const next = event.currentTarget.open;
                diagnosticsOpen = next;
                updateDiagnosticsOpen(diagnosticsOpen);
              }}
              className={['border-t border-border pt-3', 'nui-1113hb4'].filter(Boolean).join(' ')}
            >
              <summary
                className={['text-xs cursor-pointer', 'nui-1113hb4'].filter(Boolean).join(' ')}
              >
                {'Diagnostics'}
              </summary>
              {diagnosticsOpen ? (
                <div className={['mt-4 space-y-4', 'nui-1113hb4'].filter(Boolean).join(' ')}>
                  <section
                    aria-label="Unity diagnostics view"
                    className={['pill-tabs flex-wrap w-fit', 'nui-1113hb4']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {diagnosticViews.length
                      ? Array.from(diagnosticViews).map((label, __index) => (
                          <Fragment key={__index}>
                            <Button
                              variant="control"
                              type="button"
                              aria-pressed={diagnosticView === label}
                              onClick={() => {
                                diagnosticView = label;
                                updateDiagnosticView(diagnosticView);
                                return diagnosticView;
                              }}
                              className={[
                                `pill-tab pill-tab-sm ${diagnosticView === label ? 'pill-tab-active' : ''}`,
                                'nui-1113hb4',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {label}
                            </Button>
                          </Fragment>
                        ))
                      : null}
                  </section>
                  <p
                    className={['text-xs text-muted-foreground', 'nui-1113hb4']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {windowMode === 'last200'
                      ? 'Latest 200 eligible scored dates'
                      : 'Full scored history'}
                    {' · follows the scoring window above.'}
                  </p>
                  {diagnosticView === 'Target analysis' ? (
                    <>
                      <label
                        className={['text-xs text-muted-foreground', 'nui-1113hb4']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Training target '}
                        <NativeSelect
                          value={target}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            target = next;
                            updateTarget(target);
                          }}
                          className={[
                            'ml-2 bg-muted border border-border rounded px-2 py-1 text-foreground',
                            'nui-1113hb4',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {[...new Set(['target_jupiter_60', ...targets])].length
                            ? Array.from([...new Set(['target_jupiter_60', ...targets])]).map(
                                (value, __index) => (
                                  <Fragment key={__index}>
                                    <option value={value} className="nui-1113hb4">
                                      {value}
                                    </option>
                                  </Fragment>
                                ),
                              )
                            : null}
                        </NativeSelect>
                      </label>
                      <p
                        className={['text-xs text-muted-foreground', 'nui-1113hb4']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {
                          'These diagnostics use the selected native target. Main contribution rankings always use Jupiter60.'
                        }
                      </p>
                    </>
                  ) : null}
                  {diagnosticView === 'Payout components' && !scoredDiagnosticPoints.length ? (
                    <p
                      className={['py-6 text-sm text-muted-foreground', 'nui-1113hb4']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {
                        'NMMC unavailable: these runs have no matched historical meta-model scores. Local NBMC cannot substitute for NMMC.'
                      }
                    </p>
                  ) : (
                    <>
                      <MetricComparisonChart
                        points={diagnosticPoints}
                        xLabel="NCORR mean"
                        yLabel={
                          diagnosticView === 'Payout components'
                            ? 'NMMC mean'
                            : windowMode === 'last200'
                              ? 'Local NBMC200'
                              : 'Local NBMC mean'
                        }
                        chartLabel={`Unity ${diagnosticView.toLowerCase()} chart`}
                        className="h-[340px]"
                      ></MetricComparisonChart>
                      <p
                        className={['text-xs text-muted-foreground', 'nui-1113hb4']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {scoredDiagnosticPoints.length}
                        {' scored runs · '}
                        {diagnosticPoints.length - scoredDiagnosticPoints.length}
                        {' unavailable'}
                      </p>
                    </>
                  )}
                </div>
              ) : null}
            </details>
          </div>
        </section>
      </>
    );
  })();
}
