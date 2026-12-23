import { Button } from 'numereng-ui';
import { Fragment, useEffect, useMemo, useRef, useState } from 'react';
import {
  api,
  type DiagnosticsSources,
  type ExperimentRun,
  type ResourceSample,
  type RunBundle,
  type RunBundleSection,
  type RunEvent,
  type RunManifest,
  type ScoringDashboard,
} from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import { ensureClientPerfObservers, mark, measure } from '$lib/perf';
import { AsyncContent, nextFrame, untrack, useUnmount, ViewErrorBoundary } from '$lib/react/view';
import { isLocalSource, type SourceContext } from '$lib/source';

type MainTab = 'performance' | 'diagnostics' | 'artifacts' | 'timeline';
type AsyncState<T> = {
  runId: string | null;
  loaded: boolean;
  loading: boolean;
  error: string | null;
  value: T | null;
};
type PerformanceData = {
  scoringDashboard: ScoringDashboard | null;
};
type DiagnosticsData = {
  resources: ResourceSample[] | null;
  diagnosticsSources: DiagnosticsSources | null;
};
type ArtifactsData = {
  resolvedConfig: {
    yaml: string;
  } | null;
  trials: Record<string, unknown>[] | null;
  bestParams: Record<string, unknown> | null;
};

// --------------------------------------------------------------------------- //
// Request lifecycle
// --------------------------------------------------------------------------- //
export default function RunDetailPanel(props: {
  runId: string;
  experimentId: string;
  experimentName?: string | null;
  runs?: ExperimentRun[];
  source?: SourceContext;
  readOnly?: boolean;
  onClose?: (() => void) | undefined;
}) {
  function availableMetricKeys(): string[] {
    return scoringDashboard?.meta?.available_metric_keys ?? [];
  }
  function shouldHideMetric(metricKey: string): boolean {
    const meta = scoringDashboard?.meta;
    if (!meta) return false;
    if (metricKey.startsWith('fnc_')) {
      if (
        meta.omissions?.post_training_features === 'feature_neutral_metrics_disabled' &&
        !scoringDashboard?.feature_summary
      ) {
        return true;
      }
    }
    if (meta.target_col && meta.payout_target_col && meta.target_col === meta.payout_target_col) {
      if (metricKey.endsWith('_ender20')) {
        const nativeKey = metricKey.replace(/_ender20$/, '_native');
        return availableMetricKeys().includes(nativeKey);
      }
    }
    return false;
  }
  function metricRows(
    metricKey: string,
    seriesType: 'per_era' | 'cumulative',
  ): Array<Record<string, string | number>> {
    return metricSeries.get(`${metricKey}:${seriesType}`) ?? [];
  }
  function foldMetricRows(
    metricKey: 'neutral_benchmark_contribution' | 'ncorr' | 'corr_native' | 'corr_ender20' | 'bmc',
  ): Array<Record<string, string | number>> {
    const rows = scoringDashboard?.fold_snapshots ?? [];
    const valueKey = `${metricKey}_fold_mean`;
    return rows
      .filter((row) => typeof row[valueKey] === 'number')
      .map((row) => ({
        era: Number(row.cv_fold),
        value: Number(row[valueKey]),
      }));
  }
  function metricDisplayLabel(metricKey: string): string {
    const labels: Record<string, string> = {
      ncorr: 'NCORR Jupiter60',
      nmmc: 'NMMC',
      neutral_benchmark_contribution: 'Local NBMC · Jupiter60',
      corr_native: 'CORR Native',
      corr_ender20: 'CORR Ender20',
      bmc: 'BMC',
      mmc: 'MMC',
      fnc_native: 'FNC Native',
      fnc_ender20: 'FNC Ender20',
      cwmm: 'CWMM',
      corr_with_benchmark: 'Corr vs Benchmark',
      corr_delta_vs_baseline: 'Corr Delta vs Baseline',
    };
    const label = labels[metricKey] ?? metricKey;
    const meta = scoringDashboard?.meta;
    if (meta?.target_col && meta?.payout_target_col && meta.target_col === meta.payout_target_col) {
      if (metricKey.endsWith('_native')) {
        return `${label} (Native = Ender20)`;
      }
    }
    return label;
  }
  function metricSummaryRow(metricKey: string): Record<string, unknown> | null {
    if (!scoringDashboard) return null;
    if (metricKey.startsWith('fnc_')) {
      return scoringDashboard.feature_summary;
    }
    return scoringDashboard.summary;
  }
  function metricSummaryChips(metricKey: string): Array<{
    label: string;
    value: unknown;
  }> {
    const row = metricSummaryRow(metricKey);
    if (!row) return [];
    const chips: Array<{
      label: string;
      value: unknown;
    }> = [];
    for (const suffix of ['mean', 'std', 'sharpe', 'max_drawdown', 'n_dates']) {
      const key = `${metricKey}_${suffix}`;
      if (key in row) {
        chips.push({
          label: suffix.replace('_', ' '),
          value: row[key],
        });
      }
    }
    if (metricKey === 'bmc' && typeof row.avg_corr_with_benchmark === 'number') {
      chips.push({
        label: 'avg corr vs bench',
        value: row.avg_corr_with_benchmark,
      });
    }
    return chips;
  }
  function formatScoreChip(
    chip: {
      label: string;
      value: unknown;
    },
    metricKey: string,
  ): string {
    if (typeof chip.value !== 'number' || !Number.isFinite(chip.value)) return '—';
    if (chip.label === 'n dates') return chip.value.toFixed(0);
    const contribution =
      metricKey === 'nbmc200' || metricKey.startsWith('neutral_benchmark_contribution');
    return chip.value.toFixed(
      contribution && (chip.label === 'mean' || chip.label === 'std') ? 6 : 4,
    );
  }
  function statusClass(status?: string | null): string {
    switch ((status ?? '').toUpperCase()) {
      case 'FINISHED':
      case 'COMPLETED':
        return 'bg-blue-500/20 text-blue-300 border border-blue-500/30';
      case 'RUNNING':
        return 'bg-positive/20 text-positive border border-positive/40';
      case 'FAILED':
        return 'bg-negative/20 text-negative border border-negative/40';
      case 'CANCELED':
        return 'bg-muted text-muted-foreground border border-border';
      default:
        return 'bg-muted text-muted-foreground border border-border';
    }
  }
  function formatTime(value: string | undefined | null): string {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString();
  }
  function resetState<T>(state: AsyncState<T>, preserveValue = false): AsyncState<T> {
    return {
      runId: preserveValue ? state.runId : null,
      value: preserveValue ? state.value : null,
      loaded: false,
      loading: false,
      error: null,
    };
  }
  function abortSection(section: string): void {
    const controller = sectionControllers.get(section);
    if (!controller) return;
    controller.abort();
    sectionControllers.delete(section);
  }
  function abortAllSections(): void {
    for (const controller of sectionControllers.values()) {
      controller.abort();
    }
    sectionControllers.clear();
  }
  function beginSectionRequest(section: string): AbortController {
    abortSection(section);
    const controller = new AbortController();
    sectionControllers.set(section, controller);
    return controller;
  }
  function endSectionRequest(section: string, controller: AbortController): void {
    const active = sectionControllers.get(section);
    if (active === controller) {
      sectionControllers.delete(section);
    }
  }
  function measureShell(id: string): void {
    mark(`run-detail:${id}:shell`);
    measure(`run_click_to_shell:${id}`, `run-detail:${id}:start`, `run-detail:${id}:shell`);
  }
  function markTabFetchStart(id: string, tab: MainTab): void {
    mark(`run-detail:${id}:${tab}:start`);
  }
  function markTabFetchEnd(id: string, tab: MainTab): void {
    mark(`run-detail:${id}:${tab}:end`);
    measure(
      `run_tab_fetch:${id}:${tab}`,
      `run-detail:${id}:${tab}:start`,
      `run-detail:${id}:${tab}:end`,
    );
    if (tab === 'performance') {
      measure(
        `run_click_to_performance_chart:${id}`,
        `run-detail:${id}:start`,
        `run-detail:${id}:${tab}:end`,
      );
    }
  }
  async function loadBundleSection(
    id: string,
    section: MainTab,
    sections: RunBundleSection[],
  ): Promise<RunBundle | null> {
    const controller = beginSectionRequest(section);
    markTabFetchStart(id, section);
    try {
      const payload = await api.getRunBundle(id, {
        sections,
        signal: controller.signal,
        ...source,
      });
      if (controller.signal.aborted || runId !== id) return null;
      markTabFetchEnd(id, section);
      return payload;
    } catch (err) {
      if (controller.signal.aborted) return null;
      throw err;
    } finally {
      endSectionRequest(section, controller);
    }
  }
  async function loadPerformance(id: string): Promise<void> {
    if (performanceState.loading && performanceState.runId === id) return;
    if (performanceState.loaded && performanceState.runId === id) return;
    const generation = selectionGenerationRef.current;
    performanceState = {
      ...performanceState,
      runId: id,
    };
    updatePerformanceState(performanceState);
    performanceState = {
      ...performanceState,
      loading: true,
    };
    updatePerformanceState(performanceState);
    manifestState = {
      ...manifestState,
      loading: true,
    };
    updateManifestState(manifestState);
    metricsState = {
      ...metricsState,
      loading: true,
    };
    updateMetricsState(metricsState);
    performanceState = {
      ...performanceState,
      error: null,
    };
    updatePerformanceState(performanceState);
    manifestState = {
      ...manifestState,
      error: null,
    };
    updateManifestState(manifestState);
    metricsState = {
      ...metricsState,
      error: null,
    };
    updateMetricsState(metricsState);
    try {
      const payload = await loadBundleSection(id, 'performance', [
        'manifest',
        'metrics',
        'scoring_dashboard',
      ]);
      if (payload == null) return;
      manifestState = {
        ...manifestState,
        runId: id,
      };
      updateManifestState(manifestState);
      manifestState = {
        ...manifestState,
        value: payload.manifest ?? manifestState.value,
      };
      updateManifestState(manifestState);
      manifestState = {
        ...manifestState,
        loaded: true,
      };
      updateManifestState(manifestState);
      metricsState = {
        ...metricsState,
        runId: id,
      };
      updateMetricsState(metricsState);
      metricsState = {
        ...metricsState,
        value: payload.metrics ?? metricsState.value ?? currentRun?.metrics ?? null,
      };
      updateMetricsState(metricsState);
      metricsState = {
        ...metricsState,
        loaded: true,
      };
      updateMetricsState(metricsState);
      performanceState = {
        ...performanceState,
        runId: id,
      };
      updatePerformanceState(performanceState);
      performanceState = {
        ...performanceState,
        value: {
          scoringDashboard: payload.scoring_dashboard ?? null,
        },
      };
      updatePerformanceState(performanceState);
      performanceState = {
        ...performanceState,
        loaded: true,
      };
      updatePerformanceState(performanceState);
    } catch (err) {
      if (generation !== selectionGenerationRef.current) return;
      performanceState = {
        ...performanceState,
        runId: id,
      };
      updatePerformanceState(performanceState);
      performanceState = {
        ...performanceState,
        value: null,
      };
      updatePerformanceState(performanceState);
      performanceState = {
        ...performanceState,
        error: err instanceof Error ? err.message : 'Failed to load performance data.',
      };
      updatePerformanceState(performanceState);
      performanceState = {
        ...performanceState,
        loaded: true,
      };
      updatePerformanceState(performanceState);
      manifestState = {
        ...manifestState,
        runId: id,
      };
      updateManifestState(manifestState);
      manifestState = {
        ...manifestState,
        error: performanceState.error,
      };
      updateManifestState(manifestState);
      manifestState = {
        ...manifestState,
        loaded: true,
      };
      updateManifestState(manifestState);
      metricsState = {
        ...metricsState,
        runId: id,
      };
      updateMetricsState(metricsState);
      metricsState = {
        ...metricsState,
        error: performanceState.error,
      };
      updateMetricsState(metricsState);
      metricsState = {
        ...metricsState,
        loaded: true,
      };
      updateMetricsState(metricsState);
    } finally {
      if (!(generation !== selectionGenerationRef.current)) {
        performanceState = {
          ...performanceState,
          loading: false,
        };
        updatePerformanceState(performanceState);
        manifestState = {
          ...manifestState,
          loading: false,
        };
        updateManifestState(manifestState);
        metricsState = {
          ...metricsState,
          loading: false,
        };
        updateMetricsState(metricsState);
      }
    }
  }
  async function loadDiagnostics(id: string): Promise<void> {
    if (diagnosticsState.loading && diagnosticsState.runId === id) return;
    if (diagnosticsState.loaded && diagnosticsState.runId === id) return;
    const generation = selectionGenerationRef.current;
    diagnosticsState = {
      ...diagnosticsState,
      runId: id,
    };
    updateDiagnosticsState(diagnosticsState);
    diagnosticsState = {
      ...diagnosticsState,
      loading: true,
    };
    updateDiagnosticsState(diagnosticsState);
    diagnosticsState = {
      ...diagnosticsState,
      error: null,
    };
    updateDiagnosticsState(diagnosticsState);
    try {
      const payload = await loadBundleSection(id, 'diagnostics', [
        'resources',
        'diagnostics_sources',
      ]);
      if (payload == null) return;
      diagnosticsState = {
        ...diagnosticsState,
        runId: id,
      };
      updateDiagnosticsState(diagnosticsState);
      diagnosticsState = {
        ...diagnosticsState,
        value: {
          resources: payload.resources ?? [],
          diagnosticsSources: payload.diagnostics_sources ?? null,
        },
      };
      updateDiagnosticsState(diagnosticsState);
      diagnosticsState = {
        ...diagnosticsState,
        loaded: true,
      };
      updateDiagnosticsState(diagnosticsState);
    } catch (err) {
      if (generation !== selectionGenerationRef.current) return;
      diagnosticsState = {
        ...diagnosticsState,
        runId: id,
      };
      updateDiagnosticsState(diagnosticsState);
      diagnosticsState = {
        ...diagnosticsState,
        value: null,
      };
      updateDiagnosticsState(diagnosticsState);
      diagnosticsState = {
        ...diagnosticsState,
        error: err instanceof Error ? err.message : 'Failed to load diagnostics.',
      };
      updateDiagnosticsState(diagnosticsState);
      diagnosticsState = {
        ...diagnosticsState,
        loaded: true,
      };
      updateDiagnosticsState(diagnosticsState);
    } finally {
      if (!(generation !== selectionGenerationRef.current)) {
        diagnosticsState = {
          ...diagnosticsState,
          loading: false,
        };
        updateDiagnosticsState(diagnosticsState);
      }
    }
  }
  async function loadArtifacts(id: string): Promise<void> {
    if (artifactsState.loading && artifactsState.runId === id) return;
    if (artifactsState.loaded && artifactsState.runId === id) return;
    const generation = selectionGenerationRef.current;
    artifactsState = {
      ...artifactsState,
      runId: id,
    };
    updateArtifactsState(artifactsState);
    artifactsState = {
      ...artifactsState,
      loading: true,
    };
    updateArtifactsState(artifactsState);
    artifactsState = {
      ...artifactsState,
      error: null,
    };
    updateArtifactsState(artifactsState);
    try {
      const payload = await loadBundleSection(id, 'artifacts', [
        'resolved_config',
        'trials',
        'best_params',
      ]);
      if (payload == null) return;
      artifactsState = {
        ...artifactsState,
        runId: id,
      };
      updateArtifactsState(artifactsState);
      artifactsState = {
        ...artifactsState,
        value: {
          resolvedConfig: payload.resolved_config ?? null,
          trials: payload.trials ?? null,
          bestParams: payload.best_params ?? null,
        },
      };
      updateArtifactsState(artifactsState);
      artifactsState = {
        ...artifactsState,
        loaded: true,
      };
      updateArtifactsState(artifactsState);
    } catch (err) {
      if (generation !== selectionGenerationRef.current) return;
      artifactsState = {
        ...artifactsState,
        runId: id,
      };
      updateArtifactsState(artifactsState);
      artifactsState = {
        ...artifactsState,
        value: null,
      };
      updateArtifactsState(artifactsState);
      artifactsState = {
        ...artifactsState,
        error: err instanceof Error ? err.message : 'Failed to load artifacts.',
      };
      updateArtifactsState(artifactsState);
      artifactsState = {
        ...artifactsState,
        loaded: true,
      };
      updateArtifactsState(artifactsState);
    } finally {
      if (!(generation !== selectionGenerationRef.current)) {
        artifactsState = {
          ...artifactsState,
          loading: false,
        };
        updateArtifactsState(artifactsState);
      }
    }
  }
  async function loadTimeline(id: string): Promise<void> {
    if (timelineState.loading && timelineState.runId === id) return;
    if (timelineState.loaded && timelineState.runId === id) return;
    const generation = selectionGenerationRef.current;
    timelineState = {
      ...timelineState,
      runId: id,
    };
    updateTimelineState(timelineState);
    timelineState = {
      ...timelineState,
      loading: true,
    };
    updateTimelineState(timelineState);
    timelineState = {
      ...timelineState,
      error: null,
    };
    updateTimelineState(timelineState);
    try {
      const payload = await loadBundleSection(id, 'timeline', ['events']);
      if (payload == null) return;
      timelineState = {
        ...timelineState,
        runId: id,
      };
      updateTimelineState(timelineState);
      timelineState = {
        ...timelineState,
        value: payload.events ?? [],
      };
      updateTimelineState(timelineState);
      timelineState = {
        ...timelineState,
        loaded: true,
      };
      updateTimelineState(timelineState);
    } catch (err) {
      if (generation !== selectionGenerationRef.current) return;
      timelineState = {
        ...timelineState,
        runId: id,
      };
      updateTimelineState(timelineState);
      timelineState = {
        ...timelineState,
        value: null,
      };
      updateTimelineState(timelineState);
      timelineState = {
        ...timelineState,
        error: err instanceof Error ? err.message : 'Failed to load timeline.',
      };
      updateTimelineState(timelineState);
      timelineState = {
        ...timelineState,
        loaded: true,
      };
      updateTimelineState(timelineState);
    } finally {
      if (!(generation !== selectionGenerationRef.current)) {
        timelineState = {
          ...timelineState,
          loading: false,
        };
        updateTimelineState(timelineState);
      }
    }
  }
  async function copyRunId(): Promise<void> {
    try {
      await navigator.clipboard.writeText(runId);
      copyState = 'copied';
      updateCopyState(copyState);
      clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => {
        copyState = 'idle';
        updateCopyState(copyState);
      }, 1500);
    } catch {
      copyState = 'error';
      updateCopyState(copyState);
      clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => {
        copyState = 'idle';
        updateCopyState(copyState);
      }, 1500);
    }
  }
  function ensureLazyPanel(tab: Exclude<MainTab, 'performance'>): void {
    if (tab === 'diagnostics' && diagnosticsPanelModule == null) {
      diagnosticsPanelModule = import('$lib/components/ui/run-detail/RunDetailDiagnosticsSection');
      updateDiagnosticsPanelModule(diagnosticsPanelModule);
      return;
    }
    if (tab === 'timeline' && timelinePanelModule == null) {
      timelinePanelModule = import('$lib/components/ui/run-detail/RunDetailTimelineSection');
      updateTimelinePanelModule(timelinePanelModule);
      return;
    }
    if (tab === 'artifacts' && artifactsPanelModule == null) {
      artifactsPanelModule = import('$lib/components/ui/run-detail/RunDetailArtifactsSection');
      updateArtifactsPanelModule(artifactsPanelModule);
    }
  }
  const _defaultruns = useMemo<NonNullable<(typeof props)['runs']>>(() => [], []);
  const {
    runId,
    experimentId,
    experimentName = null,
    runs = _defaultruns,
    source,
    readOnly = false,
    onClose = undefined,
  } = props;
  // --------------------------------------------------------------------------- //
  // Request lifecycle
  // --------------------------------------------------------------------------- //

  const sectionControllers = new Map<string, AbortController>();
  const selectionGenerationRef = useRef(0);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const chartModulesPromise = Promise.all([
    import('$lib/components/charts/CumulativeCorrChart'),
    import('$lib/components/charts/PerEraLineChart'),
  ]);
  let [mainTab, updateMainTab] = useState<MainTab>(() => 'performance');
  let [copyState, updateCopyState] = useState<'idle' | 'copied' | 'error'>(() => 'idle');
  let [diagnosticsPanelModule, updateDiagnosticsPanelModule] = useState<Promise<
    typeof import('$lib/components/ui/run-detail/RunDetailDiagnosticsSection')
  > | null>(() => null);
  let [timelinePanelModule, updateTimelinePanelModule] = useState<Promise<
    typeof import('$lib/components/ui/run-detail/RunDetailTimelineSection')
  > | null>(() => null);
  let [artifactsPanelModule, updateArtifactsPanelModule] = useState<Promise<
    typeof import('$lib/components/ui/run-detail/RunDetailArtifactsSection')
  > | null>(() => null);
  let [manifestState, updateManifestState] = useState<AsyncState<RunManifest>>(() => ({
    runId: null,
    loaded: false,
    loading: false,
    error: null,
    value: null,
  }));
  let [metricsState, updateMetricsState] = useState<AsyncState<Record<string, number>>>(() => ({
    runId: null,
    loaded: false,
    loading: false,
    error: null,
    value: null,
  }));
  let [performanceState, updatePerformanceState] = useState<AsyncState<PerformanceData>>(() => ({
    runId: null,
    loaded: false,
    loading: false,
    error: null,
    value: null,
  }));
  let [diagnosticsState, updateDiagnosticsState] = useState<AsyncState<DiagnosticsData>>(() => ({
    runId: null,
    loaded: false,
    loading: false,
    error: null,
    value: null,
  }));
  let [artifactsState, updateArtifactsState] = useState<AsyncState<ArtifactsData>>(() => ({
    runId: null,
    loaded: false,
    loading: false,
    error: null,
    value: null,
  }));
  let [timelineState, updateTimelineState] = useState<AsyncState<RunEvent[]>>(() => ({
    runId: null,
    loaded: false,
    loading: false,
    error: null,
    value: null,
  }));
  const currentRun = useMemo(() => runs.find((run) => run.run_id === runId) ?? null, [runs, runId]);
  const manifest = useMemo(() => manifestState.value, [manifestState]);
  const scoringDashboard = useMemo(
    () => performanceState.value?.scoringDashboard ?? null,
    [performanceState],
  );
  const resources = useMemo(() => diagnosticsState.value?.resources ?? [], [diagnosticsState]);
  const diagnosticsSources = useMemo(
    () => diagnosticsState.value?.diagnosticsSources ?? null,
    [diagnosticsState],
  );
  const resolvedConfig = useMemo(
    () => artifactsState.value?.resolvedConfig ?? null,
    [artifactsState],
  );
  const trials = useMemo(() => artifactsState.value?.trials ?? null, [artifactsState]);
  const bestParams = useMemo(() => artifactsState.value?.bestParams ?? null, [artifactsState]);
  const events = useMemo(() => timelineState.value ?? [], [timelineState]);
  const performanceTransitioning = useMemo(
    () =>
      performanceState.loading &&
      performanceState.runId !== runId &&
      performanceState.value != null,
    [performanceState, runId],
  );
  const showPerformancePlaceholder = useMemo(
    () =>
      performanceState.value == null &&
      (performanceState.loading || (!performanceState.loaded && !performanceState.error)),
    [performanceState],
  );
  const headerTitle = useMemo(
    () => manifest?.run_name ?? currentRun?.run_name ?? runId,
    [manifest, currentRun, runId],
  );
  const headerStatus = useMemo(
    () => manifest?.status ?? currentRun?.status ?? null,
    [manifest, currentRun],
  );
  const headerCreatedAt = useMemo(
    () => manifest?.created_at ?? currentRun?.created_at ?? null,
    [manifest, currentRun],
  );
  const experimentLabel = useMemo(
    () => experimentName ?? experimentId,
    [experimentName, experimentId],
  );
  const sourceLabel = useMemo(() => {
    if (isLocalSource(source)) return 'Local store';
    return source?.source_label ?? source?.source_id ?? source?.source_kind ?? 'Remote source';
  }, [source]);
  const classicFncStatus = useMemo(() => {
    const version = String(manifest?.data?.version ?? '');
    if (!version || version.startsWith('v6') || version.includes('unity')) return null;
    const training = manifest?.training as
      | {
          engine?:
            | string
            | {
                profile?: string;
              };
          scoring?: {
            status?: string;
            fnc?: {
              status?: string;
              reason?: string;
            };
          };
        }
      | undefined;
    const engine =
      typeof training?.engine === 'string' ? training.engine : training?.engine?.profile;
    const inSample = engine === 'full_history_refit' || engine === 'full_history';
    const fnc = training?.scoring?.fnc;
    if (fnc?.status === 'unavailable')
      return 'FNC unavailable · Too few eligible rows or constant predictions';
    if (fnc?.status === 'failed') return 'FNC unavailable · Scoring failed';
    const value =
      metricsState.value?.fnc_mean ?? scoringDashboard?.feature_summary?.fnc_native_mean;
    if (typeof value === 'number' && Number.isFinite(value)) {
      return `FNC native target: ${value.toFixed(4)}${inSample ? ' · In-sample diagnostic' : ''}`;
    }
    if (training?.scoring?.status === 'failed') return 'FNC unavailable · Scoring failed';
    if (headerStatus === 'RUNNING' || headerStatus === 'PENDING')
      return 'FNC pending · Calculated after training';
    return 'FNC unavailable · No saved score';
  }, [manifest, metricsState, scoringDashboard, headerStatus]);
  const resourceStats = useMemo(() => {
    if (resources.length === 0) return null;
    const cpu = resources
      .map((sample) => sample.cpu)
      .filter((value): value is number => typeof value === 'number');
    const ram = resources
      .map((sample) => sample.ram)
      .filter((value): value is number => typeof value === 'number');
    const gpu = resources
      .map((sample) => sample.gpu)
      .filter((value): value is number => typeof value === 'number');
    const avg = (vals: number[]) =>
      vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    const max = (vals: number[]) => (vals.length ? Math.max(...vals) : null);
    return {
      cpu_avg: avg(cpu),
      cpu_max: max(cpu),
      ram_avg: avg(ram),
      ram_max: max(ram),
      gpu_avg: avg(gpu),
      gpu_max: max(gpu),
    };
  }, [resources]);
  const latestResource = useMemo(() => {
    if (resources.length === 0) return null;
    return resources[resources.length - 1];
  }, [resources]);
  const performanceMetricOrder = [
    'neutral_benchmark_contribution',
    'ncorr',
    'nmmc',
    'corr_native',
    'corr_ender20',
    'bmc',
    'mmc',
    'cwmm',
    'corr_with_benchmark',
    'corr_delta_vs_baseline',
    'fnc_native',
    'fnc_ender20',
  ];
  const visiblePerformanceMetrics = useMemo(() => {
    const available = new Set(availableMetricKeys());
    return performanceMetricOrder.filter((key) => available.has(key) && !shouldHideMetric(key));
  }, [scoringDashboard]);
  const scalarScorecardCards = useMemo(() => {
    const summary = scoringDashboard?.summary;
    if (!scoringDashboard) return [];
    const cards: Array<{
      key: string;
      label: string;
      chips: Array<{
        label: string;
        value: unknown;
      }>;
    }> = [];
    for (const key of ['fnc_native', 'fnc_ender20']) {
      const chips = metricSummaryChips(key);
      if (chips.length && !availableMetricKeys().includes(key) && !shouldHideMetric(key)) {
        cards.push({
          key,
          label: metricDisplayLabel(key),
          chips,
        });
      }
    }
    const nbmc200 = metricSummaryChips('neutral_benchmark_contribution_last_200_dates');
    if (nbmc200.length)
      cards.push({
        key: 'nbmc200',
        label: 'Local NBMC200 · latest 200 eligible dates',
        chips: nbmc200,
      });
    const bmcLast200Chips = metricSummaryChips('bmc_last_200_eras');
    if (bmcLast200Chips.length > 0) {
      cards.push({
        key: 'bmc_last_200_eras',
        label: 'BMC Last 200 Eras',
        chips: bmcLast200Chips,
      });
    }
    if (typeof summary?.avg_corr_with_benchmark === 'number') {
      cards.push({
        key: 'avg_corr_with_benchmark',
        label: 'Avg Corr with Benchmark',
        chips: [
          {
            label: 'value',
            value: summary.avg_corr_with_benchmark,
          },
        ],
      });
    }
    return cards;
  }, [scoringDashboard]);
  const foldMetricCharts: Array<{
    key: 'neutral_benchmark_contribution' | 'ncorr' | 'corr_native' | 'corr_ender20' | 'bmc';
    label: string;
  }> = [
    {
      key: 'neutral_benchmark_contribution',
      label: 'Local NBMC Fold Mean',
    },
    {
      key: 'ncorr',
      label: 'NCORR Fold Mean',
    },
    {
      key: 'corr_native',
      label: 'CORR Native Fold Mean',
    },
    {
      key: 'corr_ender20',
      label: 'CORR Ender20 Fold Mean',
    },
    {
      key: 'bmc',
      label: 'BMC Fold Mean',
    },
  ];
  const metricSeries = useMemo(() => {
    const grouped = new Map<string, Array<Record<string, string | number>>>();
    for (const row of scoringDashboard?.series ?? []) {
      if (typeof row.value !== 'number' || !Number.isFinite(row.value)) continue;
      const key = `${row.metric_key}:${row.series_type}`;
      let values = grouped.get(key);
      if (!values) {
        values = [];
        grouped.set(key, values);
      }
      values.push({
        era: row.era ?? values.length + 1,
        value: row.value,
      });
    }
    return grouped;
  }, [scoringDashboard]);
  useUnmount(() => clearTimeout(copyTimerRef.current));
  useEffect(() => {
    ensureClientPerfObservers();
  }, []);
  useEffect(() => {
    const id = runId;
    void source?.source_kind;
    void source?.source_id;
    selectionGenerationRef.current += 1;
    clearTimeout(copyTimerRef.current);
    abortAllSections();
    mainTab = 'performance';
    updateMainTab(mainTab);
    copyState = 'idle';
    updateCopyState(copyState);
    untrack(() => {
      manifestState = resetState(manifestState);
      updateManifestState(manifestState);
      metricsState = resetState(metricsState);
      updateMetricsState(metricsState);
      performanceState = resetState(performanceState);
      updatePerformanceState(performanceState);
      diagnosticsState = resetState(diagnosticsState);
      updateDiagnosticsState(diagnosticsState);
      artifactsState = resetState(artifactsState);
      updateArtifactsState(artifactsState);
      timelineState = resetState(timelineState);
      updateTimelineState(timelineState);
    });
    mark(`run-detail:${id}:start`);
    void nextFrame().then(() => measureShell(id));
    untrack(() => {
      void loadPerformance(id);
    });
    return () => {
      selectionGenerationRef.current += 1;
      abortAllSections();
    };
  }, [runId, source?.source_kind, source?.source_id]);
  useEffect(() => {
    const id = runId;
    const tab = mainTab;
    untrack(() => {
      if (tab === 'performance') {
        void loadPerformance(id);
        return;
      }
      if (tab === 'diagnostics') {
        ensureLazyPanel('diagnostics');
        void loadDiagnostics(id);
        return;
      }
      if (tab === 'artifacts') {
        ensureLazyPanel('artifacts');
        void loadArtifacts(id);
        return;
      }
      ensureLazyPanel('timeline');
      void loadTimeline(id);
    });
  }, [runId, mainTab]);
  return (
    <div className="space-y-6 min-w-0 px-4 pb-6 lg:px-5">
      <header className="sticky top-0 z-20 py-3 bg-background/90 backdrop-blur border-b border-border/60">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h1 className="text-xl font-semibold">{String(headerTitle)}</h1>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              <span className="font-mono">{runId}</span>
              <span>{'•'}</span>
              <span>{experimentLabel}</span>
              <span>{'•'}</span>
              <span className="rounded border border-border/70 px-1.5 py-0.5 text-[10px] uppercase tracking-[0.18em]">
                {sourceLabel}
              </span>
              {headerCreatedAt ? (
                <>
                  <span>{'•'}</span>
                  <span>{formatTime(headerCreatedAt)}</span>
                </>
              ) : null}
            </div>
          </div>
          <div className="flex items-center gap-2">
            {onClose ? (
              <Button
                variant="control"
                type="button"
                onClick={onClose}
                className="rounded-md border border-border px-2.5 py-1.5 text-xs text-muted-foreground hover:text-foreground hover:bg-muted/30 whitespace-nowrap"
              >
                {'← Back'}
              </Button>
            ) : null}
            {headerStatus ? (
              <span
                className={[
                  `inline-flex px-2 py-1 rounded-full text-[11px] uppercase tracking-wider font-medium ${statusClass(headerStatus)}`,
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {headerStatus}
              </span>
            ) : null}
            <Button
              variant="control"
              type="button"
              onClick={() => void copyRunId()}
              className={[
                `rounded-md border border-border px-2.5 py-1.5 text-xs hover:bg-muted/30 ${copyState === 'copied' ? 'text-positive border-positive/40' : copyState === 'error' ? 'text-negative border-negative/40' : 'text-muted-foreground border-border hover:text-foreground'}`,
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {copyState === 'copied'
                ? 'Copied'
                : copyState === 'error'
                  ? 'Copy failed'
                  : 'Copy Run ID'}
            </Button>
          </div>
        </div>
      </header>
      <div className="flex flex-wrap items-center gap-2 border-b border-border">
        {[
          {
            key: 'performance',
            label: 'Performance',
          },
          {
            key: 'diagnostics',
            label: 'Diagnostics',
          },
          {
            key: 'artifacts',
            label: 'Artifacts',
          },
          {
            key: 'timeline',
            label: 'Timeline',
          },
        ].length
          ? Array.from([
              {
                key: 'performance',
                label: 'Performance',
              },
              {
                key: 'diagnostics',
                label: 'Diagnostics',
              },
              {
                key: 'artifacts',
                label: 'Artifacts',
              },
              {
                key: 'timeline',
                label: 'Timeline',
              },
            ]).map((tab, __index) => (
              <Fragment key={tab.key}>
                <Button
                  variant="control"
                  type="button"
                  onClick={() => {
                    mainTab = tab.key as MainTab;
                    updateMainTab(mainTab);
                    return mainTab;
                  }}
                  className={[
                    `px-3 py-2 text-sm font-medium transition-colors ${mainTab === tab.key ? 'border-b-2 border-primary text-foreground' : 'text-muted-foreground hover:text-foreground'}`,
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {tab.label}
                </Button>
              </Fragment>
            ))
          : null}
      </div>
      {mainTab === 'performance' ? (
        <div
          className={[
            `space-y-5 transition-opacity duration-150 ${performanceTransitioning ? 'opacity-90' : 'opacity-100'}`,
          ]
            .filter(Boolean)
            .join(' ')}
        >
          {classicFncStatus && !showPerformancePlaceholder ? (
            <p className="text-xs text-muted-foreground">{classicFncStatus}</p>
          ) : null}
          {showPerformancePlaceholder ? (
            <LoadingState variant="chart" label="Loading performance charts"></LoadingState>
          ) : performanceState.error ? (
            <div className="bg-card border border-border rounded-lg p-6 text-center text-negative text-sm">
              {performanceState.error}
            </div>
          ) : scoringDashboard == null ? (
            <div className="bg-card border border-border rounded-lg p-8 text-center text-sm text-muted-foreground">
              {headerStatus === 'FAILED'
                ? ' This run did not finish successfully, so there are no performance charts to show. '
                : headerStatus === 'CANCELED'
                  ? ' This run was canceled before scoring finished — no performance data available. '
                  : " No scoring artifacts are present locally for this run. Pull the run's scoring artifacts to populate the Performance tab. "}
            </div>
          ) : (
            <>
              {performanceTransitioning ? (
                <div className="flex justify-end -mb-2">
                  <p className="text-[11px] text-muted-foreground">{'Updating charts...'}</p>
                </div>
              ) : null}
              <div className="space-y-5">
                {scoringDashboard?.meta?.source === 'legacy_fallback' ? (
                  <div className="bg-card border border-border rounded-lg p-4">
                    <p className="text-sm text-muted-foreground">
                      {
                        ' This run predates canonical scoring series. Rescore the run to materialize MMC, FNC, and exposure charts. '
                      }
                    </p>
                  </div>
                ) : null}
                {scalarScorecardCards.length > 0 ? (
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    {scalarScorecardCards.length
                      ? Array.from(scalarScorecardCards).map((card, __index) => (
                          <Fragment key={card.key}>
                            <div className="rounded-lg border border-border bg-card p-4 space-y-3">
                              <div>
                                <h3 className="text-sm font-medium">{card.label}</h3>
                              </div>
                              <div className="flex flex-wrap gap-1.5">
                                {card.chips.length
                                  ? Array.from(card.chips).map((chip, __index) => (
                                      <Fragment key={`${card.key}-${chip.label}`}>
                                        <span className="rounded-full border border-border px-2 py-1 text-[11px] text-muted-foreground">
                                          {chip.label}
                                          {': '}
                                          {formatScoreChip(chip, card.key)}
                                        </span>
                                      </Fragment>
                                    ))
                                  : null}
                              </div>
                            </div>
                          </Fragment>
                        ))
                      : null}
                  </div>
                ) : null}
                <div className="grid grid-cols-1 2xl:grid-cols-2 gap-4">
                  {visiblePerformanceMetrics.length
                    ? Array.from(visiblePerformanceMetrics).map((metricKey, __index) => (
                        <Fragment key={metricKey}>
                          <div className="rounded-lg border border-border bg-card p-4 space-y-3">
                            <div className="flex items-start justify-between gap-3">
                              <div>
                                <h3 className="text-sm font-medium">
                                  {metricDisplayLabel(metricKey)}
                                </h3>
                                <p className="text-[11px] text-muted-foreground">
                                  {metricRows(metricKey, 'per_era').length}
                                  {['neutral_benchmark_contribution', 'ncorr', 'nmmc'].includes(
                                    metricKey,
                                  )
                                    ? 'dates'
                                    : 'eras'}
                                </p>
                              </div>
                              {metricSummaryChips(metricKey).length > 0 ? (
                                <div className="flex flex-wrap justify-end gap-1.5">
                                  {metricSummaryChips(metricKey).length
                                    ? Array.from(metricSummaryChips(metricKey)).map(
                                        (chip, __index) => (
                                          <Fragment key={`${metricKey}-${chip.label}`}>
                                            <span className="rounded-full border border-border px-2 py-1 text-[11px] text-muted-foreground">
                                              {chip.label}
                                              {': '}
                                              {formatScoreChip(chip, metricKey)}
                                            </span>
                                          </Fragment>
                                        ),
                                      )
                                    : null}
                                </div>
                              ) : null}
                            </div>
                            <div className="grid grid-cols-1 gap-3 3xl:grid-cols-2">
                              <AsyncContent
                                value={chartModulesPromise}
                                pending={
                                  <div className="grid grid-cols-1 gap-3 3xl:grid-cols-2">
                                    <LoadingState
                                      variant="chart"
                                      label="Loading chart"
                                      compact={true}
                                    ></LoadingState>
                                    <LoadingState
                                      variant="chart"
                                      label="Loading chart"
                                      compact={true}
                                    ></LoadingState>
                                  </div>
                                }
                                rejected={(_error) => <></>}
                              >
                                {([cumulativeModule, perEraModule]) =>
                                  (() => {
                                    const CumulativeChart = cumulativeModule.default;
                                    const PerEraChart = perEraModule.default;
                                    return (
                                      <>
                                        <div className="rounded-md border border-border/60 p-2">
                                          <p className="mb-2 text-[11px] uppercase tracking-wider text-muted-foreground">
                                            {'Cumulative'}
                                          </p>
                                          <CumulativeChart
                                            data={metricRows(metricKey, 'cumulative')}
                                            height="220px"
                                          ></CumulativeChart>
                                        </div>
                                        <div className="rounded-md border border-border/60 p-2">
                                          <p className="mb-2 text-[11px] uppercase tracking-wider text-muted-foreground">
                                            {[
                                              'neutral_benchmark_contribution',
                                              'ncorr',
                                              'nmmc',
                                            ].includes(metricKey)
                                              ? 'Per date'
                                              : 'Per era'}
                                          </p>
                                          <PerEraChart
                                            data={metricRows(metricKey, 'per_era')}
                                            height="220px"
                                          ></PerEraChart>
                                        </div>
                                      </>
                                    );
                                  })()
                                }
                              </AsyncContent>
                            </div>
                          </div>
                        </Fragment>
                      ))
                    : null}
                  {foldMetricCharts.length
                    ? Array.from(foldMetricCharts).map((foldChart, __index) => (
                        <Fragment key={`fold-${foldChart.key}`}>
                          {foldMetricRows(foldChart.key).length > 0 ? (
                            <div className="rounded-lg border border-border bg-card p-4 space-y-3">
                              <div>
                                <h3 className="text-sm font-medium">{foldChart.label}</h3>
                                <p className="text-[11px] text-muted-foreground">
                                  {foldMetricRows(foldChart.key).length}
                                  {' folds'}
                                </p>
                              </div>
                              <div className="rounded-md border border-border/60 p-2">
                                <AsyncContent
                                  value={chartModulesPromise}
                                  pending={
                                    <LoadingState
                                      variant="chart"
                                      label="Loading chart"
                                      compact={true}
                                    ></LoadingState>
                                  }
                                  rejected={(_error) => <></>}
                                >
                                  {([, perEraModule]) =>
                                    (() => {
                                      const FoldChart = perEraModule.default;
                                      return (
                                        <FoldChart
                                          data={foldMetricRows(foldChart.key)}
                                          height="220px"
                                        ></FoldChart>
                                      );
                                    })()
                                  }
                                </AsyncContent>
                              </div>
                            </div>
                          ) : null}
                        </Fragment>
                      ))
                    : null}
                </div>
              </div>
            </>
          )}
        </div>
      ) : mainTab === 'diagnostics' ? (
        <ViewErrorBoundary
          fallback={
            <div className="rounded-lg border border-border bg-card p-5 text-sm text-negative">
              {'Failed to render diagnostics panel.'}
            </div>
          }
        >
          {diagnosticsPanelModule ? (
            <AsyncContent
              value={diagnosticsPanelModule}
              pending={
                <LoadingState variant="document" label="Loading diagnostics panel"></LoadingState>
              }
              rejected={(_error) => <></>}
            >
              {(module) =>
                (() => {
                  const DiagnosticsPanel = module.default;
                  return (
                    <DiagnosticsPanel
                      loading={diagnosticsState.loading}
                      error={diagnosticsState.error}
                      resources={resources}
                      resourceStats={resourceStats}
                      latestResource={latestResource}
                      manifest={manifest}
                      manifestLoading={manifestState.loading}
                      manifestError={manifestState.error}
                      diagnosticsSources={diagnosticsSources}
                    ></DiagnosticsPanel>
                  );
                })()
              }
            </AsyncContent>
          ) : (
            <LoadingState variant="document" label="Loading diagnostics panel" />
          )}
        </ViewErrorBoundary>
      ) : mainTab === 'timeline' ? (
        <ViewErrorBoundary
          fallback={
            <div className="rounded-lg border border-border bg-card p-5 text-sm text-negative">
              {'Failed to render timeline panel.'}
            </div>
          }
        >
          {timelinePanelModule ? (
            <AsyncContent
              value={timelinePanelModule}
              pending={<LoadingState variant="list" label="Loading timeline panel"></LoadingState>}
              rejected={(_error) => <></>}
            >
              {(module) =>
                (() => {
                  const TimelinePanel = module.default;
                  return (
                    <TimelinePanel
                      loading={timelineState.loading}
                      error={timelineState.error}
                      events={events}
                    ></TimelinePanel>
                  );
                })()
              }
            </AsyncContent>
          ) : (
            <LoadingState variant="list" label="Loading timeline panel" />
          )}
        </ViewErrorBoundary>
      ) : mainTab === 'artifacts' ? (
        <ViewErrorBoundary
          fallback={
            <div className="rounded-lg border border-border bg-card p-5 text-sm text-negative">
              {'Failed to render artifacts panel.'}
            </div>
          }
        >
          {artifactsPanelModule ? (
            <AsyncContent
              value={artifactsPanelModule}
              pending={
                <LoadingState variant="document" label="Loading artifacts panel"></LoadingState>
              }
              rejected={(_error) => <></>}
            >
              {(module) =>
                (() => {
                  const ArtifactsPanel = module.default;
                  return (
                    <ArtifactsPanel
                      runId={runId}
                      source={source}
                      readOnly={readOnly}
                      loading={artifactsState.loading}
                      resolvedConfig={resolvedConfig}
                      trials={trials}
                      bestParams={bestParams}
                      manifest={manifest}
                      manifestLoading={manifestState.loading}
                    ></ArtifactsPanel>
                  );
                })()
              }
            </AsyncContent>
          ) : (
            <LoadingState variant="document" label="Loading artifacts panel" />
          )}
        </ViewErrorBoundary>
      ) : null}
    </div>
  );
}
