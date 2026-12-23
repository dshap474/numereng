import './RunsWorkspace.css';
import { Button, Input } from 'numereng-ui';
import { Fragment, startTransition, useCallback, useEffect, useId, useMemo, useState } from 'react';
import { AppLink, useGoto, usePage } from '$lib/react/navigation';
import { AsyncContent, KeyedContent } from '$lib/react/view';

// --------------------------------------------------------------------------- //
// Scoring versions (results across versions are incomparable)
// --------------------------------------------------------------------------- //
import { NBMC_200 } from './payout';
export type Version = 'v6' | 'v5';
export type Tab = 'analysis' | 'research' | 'progress' | 'runops';
export const VERSIONS: Record<
  Version,
  {
    contract: string;
    label: string;
    primary: string;
    primaryLabel: string;
    research: string;
  }
> = {
  v6: {
    contract: 'classic-unity-v1',
    label: 'v6 · Jupiter',
    primary: NBMC_200,
    primaryLabel: 'NBMC200 · seed avg',
    research: 'v6',
  },
  v5: {
    contract: 'classic-v5-v1',
    label: 'v5 · Classic',
    primary: 'bmc_last_200_eras_mean',
    primaryLabel: 'BMC200',
    research: 'v5',
  },
};
const runCache = new Map<Version, import('$lib/api/client').WorkspaceRun[]>();
/** Runs already in memory before any request: a boot-time response, else a stored snapshot. */
function runsOnHand(version: Version): WorkspaceRun[] | null {
  const key = runsKey(VERSIONS[version].contract);
  return peekPrimed<WorkspaceRun[]>(key) ?? peekKnown<WorkspaceRun[]>(key) ?? null;
}
/** Link props that start an experiment page's code and requests on hover (after a short dwell),
 * focus or press, so the page usually has its data by the time navigation commits. */
let intentTimer: ReturnType<typeof setTimeout> | undefined;
function openIntent(experimentId: string) {
  const start = () => {
    clearTimeout(intentTimer);
    void preloadExperimentPage().catch(() => {});
    prefetchExperiment(experimentId);
  };
  return {
    onPointerEnter: () => {
      clearTimeout(intentTimer);
      intentTimer = setTimeout(start, 80);
    },
    onPointerLeave: () => clearTimeout(intentTimer),
    onFocus: start,
    onPointerDown: start,
  };
}
const GUESSED_RESEARCH_DOC: Record<Version, string> = {
  v6: 'v6/DESIGN-SPACE.md',
  v5: 'v5/CURRENT.md',
};

import {
  createApi,
  type EvalSummaryResponse,
  type Experiment,
  type NumeraiDocNode,
  type NumeraiDocTree,
  type WorkspaceRun,
} from '$lib/api/client';
import { whenIdle } from '$lib/api/persist';
import MetricComparisonChart from '$lib/components/charts/MetricComparisonChart';
import ParetoChart from '$lib/components/charts/ParetoChart';
import UnityAnalysis from '$lib/components/charts/UnityAnalysis';
import LoadError from '$lib/components/ui/LoadError';
import LoadingState from '$lib/components/ui/LoadingState';
import MarkdownDoc from '$lib/components/ui/MarkdownDoc';
import WorkspaceLiveOps from '$lib/components/ui/WorkspaceLiveOps';
import {
  metricNumber,
  RUNOPS_ALL_SCORING_METRICS,
  RUNOPS_MAIN_METRICS,
  targetLabel,
  UNITY_ALL_METRICS,
  UNITY_MAIN_METRICS,
} from '$lib/metrics/canonical';
import { startVisiblePolling } from '$lib/polling';
import { prefetchExperiment } from './[id]/+page';
import ComplementarityLab from './ComplementarityLab';
import FrontierChart from './FrontierChart';
import { rememberExperimentsHome } from './homeLocation';
import { preloadExperimentPage } from './lazyRoutes';
import {
  bestConfigs,
  CHURN_KEYS,
  configName,
  EVAL_SCOPE_ORDER,
  EVAL_SCOPES,
  type EvalScope,
  filterRunsByScope,
  LEGACY_PAYOUT_200,
  NBMC,
  PAID_KEYS,
  PAYOUT_DESCRIPTIONS,
  PAYOUT_LABELS,
  runEvalScope,
  withDerivedMetrics,
} from './payout';
import RunsProgress from './RunsProgress';
import RunsTable from './RunsTable';
import {
  lastKnown,
  loadResearchTree,
  peekKnown,
  peekPrimed,
  remember,
  researchDocLoader,
  runsKey,
  TREE_KEY,
  takePrimed,
  warmResearchDoc,
} from './workspaceData';

// --------------------------------------------------------------------------- //
// URL state: version and tab
// --------------------------------------------------------------------------- //
// --------------------------------------------------------------------------- //
// Experiment filter and leaderboard
// --------------------------------------------------------------------------- //
type ExperimentGroup = {
  id: string;
  name: string;
  runs: number;
  best: number | null;
  sharpe: number | null;
  latest: string;
  config: string | null;
  seeds: number;
  evalBadge?: {
    text: string;
    tone: 'pass' | 'stop' | 'anchor';
  } | null;
};
// --------------------------------------------------------------------------- //
// Version-specific analysis inputs
// --------------------------------------------------------------------------- //
type ClassicView = 'similarity' | 'payout';
// Percentile bands against the version's whole experiment corpus: top decile, top quartile, middle,
// bottom quartile, bottom decile.
function percentileTone(percentile: number | null): string {
  if (percentile == null) return 'text-muted-foreground/60';
  if (percentile >= 0.9) return 'text-emerald-400';
  if (percentile >= 0.75) return 'text-emerald-300/75';
  if (percentile > 0.25) return 'text-foreground/80';
  if (percentile > 0.1) return 'text-amber-300/80';
  return 'text-red-400/85';
}
function ScoreCell(props: {
  label: string;
  value: number | null;
  digits: number;
  percentile: number | null;
}) {
  const { label, value, digits, percentile } = props;
  return (
    <span
      title={percentile == null ? undefined : `${Math.round(percentile * 100)}th percentile`}
      className="inline-flex items-baseline gap-1.5"
    >
      <span className="text-[10px] uppercase tracking-wide text-muted-foreground/60">{label}</span>
      <span className={percentileTone(percentile)}>
        {value == null ? '—' : value.toFixed(digits)}
      </span>
    </span>
  );
}
// Experiments without scored runs carry no scoring contract on their runs, so place them by manifest
// metadata first and fall back to naming and the Unity (v6) launch date.
function experimentVersion(experiment: Experiment): Version {
  const contract = experiment.metadata?.scoring_contract;
  if (contract === VERSIONS.v6.contract || contract === 'unity-eval-v2') return 'v6';
  if (contract === VERSIONS.v5.contract) return 'v5';
  return /unity|jupiter|\bv6-/i.test(`${experiment.experiment_id} ${experiment.name}`) ||
    (experiment.created_at ?? '') >= '2026-10-18'
    ? 'v6'
    : 'v5';
}
function isEvalV2Experiment(
  experiment: Experiment,
  evalSummary: EvalSummaryResponse | null,
): boolean {
  const protocol = experiment.metadata?.evaluation_protocol;
  const contract = experiment.metadata?.scoring_contract;
  return (
    protocol === 'unity-eval-v2' ||
    contract === 'unity-eval-v2' ||
    Boolean(evalSummary?.stage1_by_experiment?.[experiment.experiment_id])
  );
}
let experimentCache: Experiment[] | null = null;
let evalSummaryCache: EvalSummaryResponse | null = null;
export default function RunsWorkspace(_props: Record<string, never>) {
  function setParam(key: string, value: string) {
    const url = new URL(page.url);
    url.searchParams.set(key, value);
    if (key === 'version') {
      url.searchParams.delete('document');
      url.searchParams.delete('scope');
    }
    void goto(url, {
      replaceState: true,
      noScroll: true,
      keepFocus: true,
    });
  }

  // --------------------------------------------------------------------------- //
  // Live ops disclosure
  // --------------------------------------------------------------------------- //

  function toggleExperiment(id: string) {
    const next = new Set(selectedExperiments);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    selectedExperiments = next;
    updateSelectedExperiments(selectedExperiments);
  }

  // --------------------------------------------------------------------------- //
  // Version-specific analysis inputs
  // --------------------------------------------------------------------------- //

  function runLabel(run: WorkspaceRun): string {
    return run.run_name ?? run.config_label?.replace(/\.json$/, '') ?? run.run_id;
  }

  // --------------------------------------------------------------------------- //
  // Run detail and research memory
  // --------------------------------------------------------------------------- //
  const _modulePromise = useMemo(() => import('$lib/components/ui/RunDetailPanel'), []);
  const page = usePage();
  const goto = useGoto();
  // --------------------------------------------------------------------------- //
  // URL state: version and tab
  // --------------------------------------------------------------------------- //
  const version = useMemo<Version>(
    () => (page.url.searchParams.get('version') === 'v5' ? 'v5' : 'v6'),
    [page],
  );
  const tab = useMemo<Tab>(() => {
    const value = page.url.searchParams.get('tab');
    return value === 'research' || value === 'progress' || value === 'runops' ? value : 'analysis';
  }, [page]);
  const meta = useMemo(() => VERSIONS[version], [version]);
  useEffect(() => {
    rememberExperimentsHome(page.url.search);
  }, [page]);
  const workspaceId = useId();
  const livePanelId = `${workspaceId}-live`;
  let [liveOpsExpanded, updateLiveOpsExpanded] = useState(() => false);
  let [liveActiveCount, updateLiveActiveCount] = useState(() => 0);
  let [liveHolding, updateLiveHolding] = useState(() => false);

  // --------------------------------------------------------------------------- //
  // Run index: cached per version, refreshed serially while visible
  // --------------------------------------------------------------------------- //
  let [allRuns, updateAllRuns] = useState<WorkspaceRun[] | null>(
    () => runCache.get(version) ?? runsOnHand(version),
  );
  let [loadFailed, updateLoadFailed] = useState(() => false);
  let [refreshWarning, updateRefreshWarning] = useState(() => false);
  // --------------------------------------------------------------------------- //
  // Experiment filter and leaderboard
  // --------------------------------------------------------------------------- //
  let [selectedExperiments, updateSelectedExperiments] = useState<Set<string>>(() => new Set());
  let [hoveredExperimentId, updateHoveredExperimentId] = useState<string | null>(() => null);
  let [activeUnityTab, updateActiveUnityTab] = useState<string | null>(() => null);
  let [performanceColors, updatePerformanceColors] = useState<Map<string, string>>(() => new Map());
  let [complementarityColors, updateComplementarityColors] = useState<Map<string, string>>(
    () => new Map(),
  );
  let [experimentQuery, updateExperimentQuery] = useState(() => '');
  let [experimentSort, updateExperimentSort] = useState<'best' | 'recent'>(() => 'recent');
  // Hovering a list row restyles the charts; keep that render non-urgent so the row's own CSS hover
  // paints immediately and a quick sweep across rows only redraws the charts for the final row.
  const hoverExperiment = (id: string | null) => {
    startTransition(() => updateHoveredExperimentId(id));
  };
  const highlightedExperimentId = useMemo(
    () =>
      hoveredExperimentId != null &&
      (selectedExperiments.size === 0 || selectedExperiments.has(hoveredExperimentId))
        ? hoveredExperimentId
        : null,
    [hoveredExperimentId, selectedExperiments],
  );

  // v6 assumes the January 2027 payout: experiments rank by their best seed-averaged NBMC200 config.
  // v6 assumes the January 2027 payout: experiments rank by their best seed-averaged NBMC200 config.
  const [experiments, updateExperiments] = useState<Experiment[]>(
    () =>
      experimentCache ??
      peekPrimed<Experiment[]>('experiments') ??
      peekKnown<Experiment[]>('experiments') ??
      [],
  );
  const [evalSummary, updateEvalSummary] = useState<EvalSummaryResponse | null>(
    () => evalSummaryCache,
  );
  useEffect(() => {
    const controller = new AbortController();
    if (!experimentCache)
      void lastKnown<Experiment[]>('experiments').then((snapshot) => {
        if (snapshot && !experimentCache && !controller.signal.aborted) updateExperiments(snapshot);
      });
    (
      takePrimed<Experiment[]>('experiments') ??
      createApi(globalThis.fetch, controller.signal).listExperiments()
    )
      .then((next) => {
        if (controller.signal.aborted) return;
        experimentCache = next;
        updateExperiments(next);
        remember('experiments', next);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    createApi(globalThis.fetch, controller.signal)
      .getEvalSummary()
      .then((next) => {
        if (controller.signal.aborted) return;
        evalSummaryCache = next;
        updateEvalSummary(next);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);
  const allScoredRuns = useMemo(
    () => (version === 'v6' ? withDerivedMetrics(allRuns ?? []) : (allRuns ?? [])),
    [version, allRuns],
  );
  const hasDev764Runs = useMemo(
    () => version === 'v6' && allScoredRuns.some((run) => runEvalScope(run) === 'dev_764'),
    [version, allScoredRuns],
  );
  const rawScopeParam = page.url.searchParams.get('scope');
  const evalScope = useMemo<EvalScope>(() => {
    if (
      rawScopeParam === 'dev_764' ||
      rawScopeParam === 'lockbox' ||
      rawScopeParam === 'legacy_915'
    ) {
      return rawScopeParam;
    }
    return hasDev764Runs ? 'dev_764' : 'legacy_915';
  }, [rawScopeParam, hasDev764Runs]);
  const scopeMeta = useMemo(() => EVAL_SCOPES[evalScope], [evalScope]);
  const scoredRuns = useMemo(
    () => (version === 'v6' ? filterRunsByScope(allScoredRuns, evalScope) : allScoredRuns),
    [version, allScoredRuns, evalScope],
  );
  const experimentGroups = useMemo(() => {
    const experimentById = new Map(
      experiments.map((experiment) => [experiment.experiment_id, experiment]),
    );
    const lockboxExperimentIds = new Set(
      (evalSummary?.lockbox_entries ?? [])
        .map((entry) => (typeof entry.experiment_id === 'string' ? entry.experiment_id : null))
        .filter((id): id is string => Boolean(id)),
    );
    const badgeFor = (experimentId: string): ExperimentGroup['evalBadge'] => {
      if (version !== 'v6' || evalScope === 'legacy_915') return null;
      if (evalScope === 'dev_764' && experimentId === evalSummary?.dev_anchor_experiment_id) {
        return { text: 'Anchors', tone: 'anchor' };
      }
      const stage1 = evalSummary?.stage1_by_experiment?.[experimentId];
      if (stage1) {
        return stage1.passed_stage1
          ? { text: 'Pass S1', tone: 'pass' }
          : { text: 'Stop S1', tone: 'stop' };
      }
      const exp = experimentById.get(experimentId);
      const stopStage = exp?.metadata?.stop_stage;
      if (typeof stopStage === 'string' && stopStage.trim()) {
        return {
          text: stopStage.replace(/^STOP_/, 'Stop ').replaceAll('_', ' '),
          tone: 'stop',
        };
      }
      return null;
    };
    const groups = new Map<string, ExperimentGroup>();
    for (const run of scoredRuns) {
      // A run without an owning experiment cannot be listed or opened.
      if (!run.experiment_id) continue;
      const group = groups.get(run.experiment_id) ?? {
        id: run.experiment_id,
        name: run.experiment_name ?? run.experiment_id,
        runs: 0,
        best: null,
        sharpe: null,
        latest: '',
        config: null,
        seeds: 0,
        evalBadge: badgeFor(run.experiment_id),
      };
      group.runs += 1;
      const value = metricNumber(run.metrics, meta.primary);
      if (version === 'v5' && value != null && (group.best == null || value > group.best)) {
        group.best = value;
        group.sharpe = metricNumber(run.metrics, 'bmc_sharpe');
      }
      if (run.created_at > group.latest) group.latest = run.created_at;
      groups.set(run.experiment_id, group);
    }
    if (version === 'v6') {
      for (const config of bestConfigs(scoredRuns, scopeMeta.defaultWindow).toReversed()) {
        const group = groups.get(config.experimentId);
        if (group)
          Object.assign(group, {
            best: config.nbmc,
            sharpe: config.nbmcSharpe,
            config: config.config,
            seeds: config.seeds,
          });
      }
    }
    for (const experiment of experiments) {
      if (groups.has(experiment.experiment_id) || experimentVersion(experiment) !== version)
        continue;
      if (version === 'v6') {
        const isV2 = isEvalV2Experiment(experiment, evalSummary);
        if (evalScope === 'dev_764' && !isV2) continue;
        if (evalScope === 'lockbox' && !lockboxExperimentIds.has(experiment.experiment_id))
          continue;
        if (evalScope === 'legacy_915' && isV2) continue;
      }
      groups.set(experiment.experiment_id, {
        id: experiment.experiment_id,
        name: experiment.name || experiment.experiment_id,
        runs: 0,
        best: null,
        sharpe: null,
        latest: experiment.created_at ?? '',
        config: null,
        seeds: 0,
        evalBadge: badgeFor(experiment.experiment_id),
      });
    }
    // Show each experiment's own creation date rather than its latest run.
    const created = new Map(
      experiments.map((experiment) => [experiment.experiment_id, experiment.created_at]),
    );
    for (const group of groups.values()) group.latest = created.get(group.id) ?? group.latest;
    return [...groups.values()];
  }, [scoredRuns, meta, version, experiments, evalScope, scopeMeta, evalSummary]);
  // Percentile of each experiment's best score against every scored experiment in this version.
  const scorePercentiles = useMemo(() => {
    const rank = (values: number[]) => {
      const sorted = values.toSorted((a, b) => a - b);
      return (value: number | null) => {
        if (value == null || sorted.length < 2) return null;
        let below = 0;
        while (below < sorted.length && sorted[below] < value) below += 1;
        return below / (sorted.length - 1);
      };
    };
    const present = (values: (number | null)[]) =>
      values.filter((value): value is number => value != null && Number.isFinite(value));
    return {
      best: rank(present(experimentGroups.map((group) => group.best))),
      sharpe: rank(present(experimentGroups.map((group) => group.sharpe))),
    };
  }, [experimentGroups]);
  const visibleGroups = useMemo(() => {
    const needle = experimentQuery.trim().toLowerCase();
    const filtered = needle
      ? experimentGroups.filter((group) =>
          `${group.name} ${group.id}`.toLowerCase().includes(needle),
        )
      : experimentGroups;
    return filtered.toSorted((a, b) =>
      experimentSort === 'recent'
        ? // Experiment ids are date-prefixed and numbered, so id order is
          // creation order even when a batch of experiments shares one creation timestamp.
          b.id.localeCompare(a.id)
        : (b.best ?? -Infinity) - (a.best ?? -Infinity),
    );
  }, [experimentQuery, experimentGroups, experimentSort]);
  const runs = useMemo(
    () =>
      selectedExperiments.size
        ? scoredRuns.filter((run) => selectedExperiments.has(run.experiment_id))
        : scoredRuns,
    [selectedExperiments, scoredRuns],
  );
  let [classicView, updateClassicView] = useState<ClassicView>(() => 'similarity');
  let [classicWindow, updateClassicWindow] = useState<'last200' | 'full'>(() => 'last200');
  let [colorMode, updateColorMode] = useState<'default' | 'model' | 'target'>(() => 'default');
  const similarityPoints = useMemo(
    () =>
      runs.map((run) => ({
        id: run.run_id,
        name: runLabel(run),
        model_type: run.model_type ?? 'unknown',
        target: targetLabel(run),
        x: metricNumber(run.metrics, 'corr_with_benchmark'),
        y: metricNumber(
          run.metrics,
          classicWindow === 'full' ? 'bmc_mean' : 'bmc_last_200_eras_mean',
        ),
        is_champion: run.is_champion,
        source_type: 'run' as const,
        experiment_name: run.experiment_name ?? run.experiment_id,
      })),
    [runs, classicWindow],
  );
  const payoutRuns = useMemo(
    () =>
      runs
        .filter(
          (run) =>
            metricNumber(run.metrics, 'corr_payout_mean') != null &&
            metricNumber(run.metrics, 'mmc_payout_mean') != null,
        )
        .map((run) => ({
          run_id: run.run_id,
          config_name: `${runLabel(run)} · ${run.experiment_name ?? run.experiment_id}`,
          corr_payout_mean: metricNumber(run.metrics, 'corr_payout_mean') ?? 0,
          mmc_payout_mean: metricNumber(run.metrics, 'mmc_payout_mean') ?? 0,
          model_type: run.model_type ?? 'unknown',
          seed: run.seed,
          target: targetLabel(run),
          entity_type: 'run' as const,
          mmc_coverage_ratio_rows: metricNumber(run.metrics, 'mmc_coverage_ratio_rows'),
          bmc_mean: metricNumber(run.metrics, 'bmc_mean'),
          bmc_last_200_eras_mean: metricNumber(run.metrics, 'bmc_last_200_eras_mean'),
          corr_sharpe: metricNumber(run.metrics, 'corr_sharpe'),
          max_drawdown: metricNumber(run.metrics, 'max_drawdown'),
        })),
    [runs],
  );

  // Lead columns adapt to the active v6 scope: full-window NBMC leads Dev-764/Lockbox, NBMC200 leads Legacy 915w.
  const v6LeadColumns = useMemo(
    () =>
      evalScope === 'legacy_915'
        ? [
            NBMC_200,
            `${NBMC}_last_200_dates_sharpe`,
            `${NBMC}_last_200_dates_max_drawdown`,
            `${NBMC}_mean`,
            ...CHURN_KEYS,
            'ncorr_last_200_dates_mean',
            'nmmc_last_200_dates_mean',
            LEGACY_PAYOUT_200,
          ]
        : [
            `${NBMC}_mean`,
            `${NBMC}_sharpe`,
            `${NBMC}_max_drawdown`,
            'neutral_churn_mean',
            'neutral_churn_payout_retained',
            'ncorr_mean',
            NBMC_200,
            `${NBMC}_last_200_dates_sharpe`,
            ...CHURN_KEYS,
            'ncorr_last_200_dates_mean',
          ],
    [evalScope],
  );
  const v6LeadHidden = useMemo(
    () =>
      evalScope === 'legacy_915'
        ? CHURN_KEYS.filter((key) => !key.startsWith('neutral_churn_last_200_dates_'))
        : [
            ...CHURN_KEYS.filter(
              (key) => key !== 'neutral_churn_mean' && key !== 'neutral_churn_payout_retained',
            ),
            NBMC_200,
            `${NBMC}_last_200_dates_sharpe`,
            'ncorr_last_200_dates_mean',
          ],
    [evalScope],
  );
  const tableColumns = useMemo(() => {
    const available = new Set(runs.flatMap((run) => Object.keys(run.metrics)));
    const catalog: readonly string[] =
      version === 'v6'
        ? [...v6LeadColumns, ...UNITY_MAIN_METRICS, ...UNITY_ALL_METRICS]
        : [...RUNOPS_MAIN_METRICS, ...RUNOPS_ALL_SCORING_METRICS];
    return [...new Set(catalog)].filter((key) => available.has(key));
  }, [runs, version, v6LeadColumns]);
  const defaultHidden = useMemo(
    () =>
      version === 'v6'
        ? [
            ...UNITY_ALL_METRICS.filter(
              (key) =>
                !(UNITY_MAIN_METRICS as readonly string[]).includes(key) &&
                !v6LeadColumns.includes(key),
            ),
            ...v6LeadHidden,
          ]
        : (RUNOPS_ALL_SCORING_METRICS as readonly string[]).filter(
            (key) =>
              !(RUNOPS_MAIN_METRICS as readonly string[]).includes(key) ||
              key.startsWith('neutral_') ||
              key.startsWith('ncorr'),
          ),
    [version, v6LeadColumns, v6LeadHidden],
  );

  // --------------------------------------------------------------------------- //
  // v6 overview: seed-averaged progress, grouped performance, churn tab
  // --------------------------------------------------------------------------- //
  // One pseudo-run per config (dated by its latest seed) so Progress tracks the active scope's primary NBMC.
  const progressMetric = version === 'v6' ? scopeMeta.primaryMetric : meta.primary;
  const progressLabel = version === 'v6' ? scopeMeta.primaryLabel : meta.primaryLabel;
  const progressRuns = useMemo(
    () =>
      version === 'v6'
        ? bestConfigs(runs, scopeMeta.defaultWindow).map(
            (config): WorkspaceRun => ({
              ...config.members[0],
              run_id: config.id,
              run_name: `${config.config}${config.seeds > 1 ? ` ×${config.seeds}` : ''}`,
              created_at: config.latest,
              metrics: {
                [scopeMeta.primaryMetric]: config.nbmc,
              },
            }),
          )
        : runs,
    [version, runs, scopeMeta],
  );
  const singleExperimentSelected = useMemo(
    () => selectedExperiments.size === 1,
    [selectedExperiments],
  );
  const bestConfigByExperiment = useMemo(() => {
    const byExperiment = new Map<string, ReturnType<typeof bestConfigs>[number]>();
    if (version !== 'v6') return byExperiment;
    for (const config of bestConfigs(runs, scopeMeta.defaultWindow)) {
      if (!byExperiment.has(config.experimentId)) byExperiment.set(config.experimentId, config);
    }
    return byExperiment;
  }, [version, runs, scopeMeta]);
  // Stable across hover and polling re-renders so the Performance series request is not restarted.
  const performanceGroup = useCallback(
    (run: { experiment_id: string }) => {
      const config = configName(run as WorkspaceRun);
      if (singleExperimentSelected)
        return {
          key: `${run.experiment_id}\u0000${config}`,
          label: config,
        };
      const best = bestConfigByExperiment.get(run.experiment_id);
      if (!best || config !== best.config) return null;
      return {
        key: run.experiment_id,
        label: `${best.experimentName} · ${best.config}`,
      };
    },
    [singleExperimentSelected, bestConfigByExperiment],
  );
  let [selectedRun, updateSelectedRun] = useState<WorkspaceRun | null>(() => null);
  let [researchNodes, updateResearchNodes] = useState<NumeraiDocNode[] | null>(() => null);
  let [topics, updateTopics] = useState<NumeraiDocNode[]>(() => []);
  let [researchRevision, updateResearchRevision] = useState(() => 0);
  // Until the tree is known, open the document each version is known to lead with rather than
  // loading one document and then switching to another.
  const defaultResearchDoc = useMemo(
    () =>
      researchNodes === null
        ? GUESSED_RESEARCH_DOC[version]
        : researchNodes.some((node) => node.path === `${meta.research}/DESIGN-SPACE.md`)
          ? `${meta.research}/DESIGN-SPACE.md`
          : `${meta.research}/CURRENT.md`,
    [researchNodes, meta, version],
  );
  const researchPath = useMemo(
    () => page.url.searchParams.get('document') ?? defaultResearchDoc,
    [page, defaultResearchDoc],
  );
  const researchTabs = useMemo(() => {
    const core: {
      key: string;
      label: string;
    }[] = [];
    const coreSpecs: [string, string][] = [
      ['DESIGN-SPACE.md', 'Design Space'],
      ['CURRENT.md', 'Current'],
      ['ideas-ledger.md', 'Ideas'],
      ['partial-analyses.md', 'Tier-0'],
      ['closed-questions.md', 'Closed'],
    ];
    for (const [rel, label] of coreSpecs) {
      const full = `${meta.research}/${rel}`;
      const listed =
        researchNodes === null
          ? full === GUESSED_RESEARCH_DOC[version]
          : researchNodes.some((node) => node.path === full);
      if (rel === 'CURRENT.md' || listed) {
        core.push({
          key: full,
          label,
        });
      }
    }
    return [
      ...core,
      ...topics.map((node) => ({
        key: node.path as string,
        label: node.title.replace(/[-_]/g, ' '),
      })),
    ];
  }, [meta, researchNodes, topics, version]);
  useEffect(() => {
    const selected = version;
    const key = runsKey(VERSIONS[selected].contract);
    let active = true;
    // What is on screen: the session copy, then a stored snapshot until the network answers.
    let shown = runCache.get(selected) ?? runsOnHand(selected);
    allRuns = shown;
    updateAllRuns(allRuns);
    loadFailed = false;
    updateLoadFailed(loadFailed);
    refreshWarning = false;
    updateRefreshWarning(refreshWarning);
    if (!shown)
      void lastKnown<WorkspaceRun[]>(key).then((snapshot) => {
        if (!active || !snapshot || runCache.has(selected)) return;
        shown = snapshot;
        allRuns = snapshot;
        updateAllRuns(allRuns);
      });
    const stop = startVisiblePolling(async (signal) => {
      try {
        const next = await (takePrimed<WorkspaceRun[]>(key) ??
          createApi(globalThis.fetch, signal).listAllRuns(VERSIONS[selected].contract));
        if (signal.aborted) return;
        const changed =
          !shown || (shown !== next && JSON.stringify(shown) !== JSON.stringify(next));
        runCache.set(selected, changed ? next : (shown as WorkspaceRun[]));
        if (changed) {
          shown = next;
          allRuns = next;
          updateAllRuns(allRuns);
          remember(key, next);
        }
        refreshWarning = false;
        updateRefreshWarning(refreshWarning);
      } catch {
        if (signal.aborted) return;
        if (runCache.has(selected) || shown) {
          refreshWarning = true;
          updateRefreshWarning(refreshWarning);
        } else {
          loadFailed = true;
          updateLoadFailed(loadFailed);
        }
      }
    }, 60_000);
    return () => {
      active = false;
      stop();
    };
  }, [version]);
  // Once the visible version has painted, warm what the next click is likely to need: the other
  // version's runs and this version's research memory.
  const runsReady = allRuns !== null;
  useEffect(() => {
    if (!runsReady) return;
    const warm = () => {
      const other: Version = version === 'v6' ? 'v5' : 'v6';
      if (!runCache.has(other))
        void createApi()
          .listAllRuns(VERSIONS[other].contract)
          .then((next) => {
            if (runCache.has(other)) return;
            runCache.set(other, next);
            remember(runsKey(VERSIONS[other].contract), next);
          })
          .catch(() => {});
      void lastKnown(TREE_KEY).then((tree) => {
        if (!tree) void loadResearchTree().catch(() => {});
      });
      warmResearchDoc(GUESSED_RESEARCH_DOC[version]);
      void preloadExperimentPage().catch(() => {});
    };
    // Wait out the first-paint requests (experiments, chart series) before competing with them.
    let cancelIdle = () => {};
    const timer = setTimeout(() => {
      cancelIdle = whenIdle(warm, 5_000);
    }, 1_500);
    return () => {
      clearTimeout(timer);
      cancelIdle();
    };
  }, [version, runsReady]);
  useEffect(() => {
    void version;
    void evalScope;
    selectedExperiments = new Set();
    updateSelectedExperiments(selectedExperiments);
    hoveredExperimentId = null;
    updateHoveredExperimentId(hoveredExperimentId);
    performanceColors = new Map();
    updatePerformanceColors(performanceColors);
    complementarityColors = new Map();
    updateComplementarityColors(complementarityColors);
    selectedRun = null;
    updateSelectedRun(selectedRun);
  }, [version, evalScope]);
  useEffect(() => {
    void version;
    activeUnityTab = null;
    updateActiveUnityTab(activeUnityTab);
  }, [version]);
  useEffect(() => {
    if (tab !== 'research') return;
    const regimePrefix = `${meta.research}/`;
    const topicPrefix = `${meta.research}/topics/`;
    const controller = new AbortController();
    let fresh = false;
    const show = (tree: NumeraiDocTree) => {
      const flatten = (nodes: NumeraiDocNode[]): NumeraiDocNode[] =>
        nodes.flatMap((node) => [node, ...flatten(node.children ?? [])]);
      const flat = flatten(tree.sections.flatMap((section) => section.items));
      researchNodes = flat.filter(
        (node) => node.path?.startsWith(regimePrefix) && node.path.endsWith('.md'),
      );
      updateResearchNodes(researchNodes);
      topics = flat.filter(
        (node) => node.path?.startsWith(topicPrefix) && node.path.endsWith('.md'),
      );
      updateTopics(topics);
    };
    void lastKnown<NumeraiDocTree>(TREE_KEY).then((tree) => {
      if (tree && !fresh && !controller.signal.aborted) show(tree);
    });
    loadResearchTree(controller.signal)
      .then((tree) => {
        fresh = true;
        if (!controller.signal.aborted) show(tree);
      })
      .catch(() => {
        if (controller.signal.aborted || researchNodes !== null) return;
        researchNodes = [];
        updateResearchNodes(researchNodes);
        topics = [];
        updateTopics(topics);
      });
    return () => controller.abort();
  }, [tab, meta]);
  // A stable loader: the document reloads when its path changes, not on every workspace render.
  const loadResearchDoc = useMemo(
    () =>
      researchDocLoader(researchPath, () => {
        researchRevision += 1;
        updateResearchRevision(researchRevision);
      }),
    [researchPath],
  );
  const reportPerformanceColors = useCallback(
    (
      items: {
        key: string;
        color: string;
      }[],
    ) => {
      updatePerformanceColors((previous) => {
        const next = new Map(items.map((item) => [item.key, item.color]));
        return previous.size === next.size &&
          [...next].every(([key, color]) => previous.get(key) === color)
          ? previous
          : next;
      });
    },
    [],
  );
  const reportComplementarityColors = useCallback(
    (
      items: {
        key: string;
        color: string;
      }[],
    ) => {
      updateComplementarityColors((previous) => {
        const next = new Map(items.map((item) => [item.key, item.color]));
        return previous.size === next.size &&
          [...next].every(([key, color]) => previous.get(key) === color)
          ? previous
          : next;
      });
    },
    [],
  );
  return (() => {
    const frontier = ({ windowMode }: { windowMode: 'full' | 'last200' }) => (
      <>
        <FrontierChart
          runs={runs}
          windowMode={windowMode}
          windowLabel={
            windowMode === 'last200' ? scopeMeta.frontierLabelRecent : scopeMeta.frontierLabelFull
          }
          highlightedExperimentId={highlightedExperimentId}
        ></FrontierChart>
      </>
    );
    const complementarity = ({ windowMode }: { windowMode: 'full' | 'last200' }) => (
      <>
        <ComplementarityLab
          runs={runs}
          windowMode={windowMode}
          scope={evalScope}
          sortMode={experimentSort}
          singleExperimentSelected={singleExperimentSelected}
          highlightedExperimentId={highlightedExperimentId}
          onSeriesColorsChange={reportComplementarityColors}
        ></ComplementarityLab>
      </>
    );
    const frontierGuide = () => (
      <>
        <section className="nui-z8o6zl">
          <h3 className={['font-medium text-foreground', 'nui-z8o6zl'].filter(Boolean).join(' ')}>
            {'Frontier · which config would we stake?'}
          </h3>
          <p className="nui-z8o6zl">
            {
              'Each dot averages one config across seeds. Higher means greater local NBMC, and farther right means higher NBMC Sharpe. Whiskers span the seeds’ NBMC. Hover for NCORR, drawdown, estimated daily churn and the share of a positive payout kept.'
            }
          </p>
          <p className={['mt-2', 'nui-z8o6zl'].filter(Boolean).join(' ')}>
            {
              'Weekly neutral churn is green below 0.20, yellow from 0.20 to below 0.22, orange from 0.22 through 0.26 and red above 0.26. Five-week out-of-fold churn runs ~2.64× live five-day churn. That puts 0.26 weekly near the 0.10 daily threshold where Numerai starts reducing positive Classic payouts from Round 1399 onward.'
            }
          </p>
        </section>
      </>
    );
    const complementarityGuide = () => (
      <>
        <section className="nui-z8o6zl">
          <h3 className={['font-medium text-foreground', 'nui-z8o6zl'].filter(Boolean).join(' ')}>
            {'Complementarity · which sleeves fill each other’s burn regimes?'}
          </h3>
          <p className="nui-z8o6zl">
            {
              'Plots all scored experiments (best config per experiment, or all configs when one experiment is selected) and follows the Recent/Best sidebar sort. Switch between Era NBMC (rolling 26-date mean, drawdown, per-era, or cumulative with a live weighted blend, Newey-West 12-week Sharpe, and compound growth g(k=20)), Correlation & Gap-Fill (full pairwise temporal NBMC correlation and worst-20% burn gap-fill heatmaps), and Risk & Regime Scatters (NBMC vs. inverted Max Drawdown, 200w vs. 915w, and NBMC vs. NCORR).'
            }
          </p>
        </section>
      </>
    );
    return (
      <>
        <title>{`All runs · ${meta.label} · Numereng`}</title>
        <div
          className={[
            'experiment-detail-theme -mx-8 -mt-14 -mb-8 flex h-screen flex-col md:-mt-8',
            'nui-z8o6zl',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={[
              'analysis-top-toolbar flex flex-shrink-0 flex-col gap-2 border-b border-border px-4 py-2 md:flex-row md:items-center md:justify-between md:gap-4 md:px-8',
              'nui-z8o6zl',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            <div
              className={['flex min-w-0 items-center gap-3 pl-10 md:pl-0', 'nui-z8o6zl']
                .filter(Boolean)
                .join(' ')}
            >
              <Button
                variant="control"
                type="button"
                aria-label="Workspace live operations"
                aria-expanded={liveOpsExpanded}
                aria-controls={livePanelId}
                title={liveOpsExpanded ? 'Hide live ops' : 'Show live ops'}
                onClick={() => {
                  liveOpsExpanded = !liveOpsExpanded;
                  updateLiveOpsExpanded(liveOpsExpanded);
                  return liveOpsExpanded;
                }}
                className={[
                  'live-status-toggle',
                  liveOpsExpanded ? 'expanded' : '',
                  liveActiveCount > 0 ? 'active' : '',
                  'nui-z8o6zl',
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
                  strokeWidth="1.5"
                  className="nui-z8o6zl"
                >
                  <path d="m6 9 6 6 6-6" className="nui-z8o6zl"></path>
                </svg>
                <span
                  aria-hidden="true"
                  className={[
                    'live-toggle-dot',
                    liveHolding ? 'paused' : '',
                    liveActiveCount === 0 ? 'idle' : '',
                    'nui-z8o6zl',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                ></span>
                <span className="nui-z8o6zl">{'Live'}</span>
                {liveActiveCount > 0 ? (
                  <span className={['live-status-count', 'nui-z8o6zl'].filter(Boolean).join(' ')}>
                    {liveActiveCount}
                  </span>
                ) : null}
              </Button>
              <h1
                className={['shrink-0 py-1 text-sm font-semibold text-foreground', 'nui-z8o6zl']
                  .filter(Boolean)
                  .join(' ')}
              >
                {'All runs'}
              </h1>
              <section
                aria-label="Numerai data version"
                className={['pill-tabs shrink-0', 'nui-z8o6zl'].filter(Boolean).join(' ')}
              >
                {Object.entries(VERSIONS).length
                  ? Array.from(Object.entries(VERSIONS)).map(([key, value], __index) => (
                      <Fragment key={key}>
                        <Button
                          variant="control"
                          type="button"
                          aria-pressed={version === key}
                          onClick={() => setParam('version', key)}
                          className={[
                            `pill-tab pill-tab-sm ${version === key ? 'pill-tab-active' : ''}`,
                            'nui-z8o6zl',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {value.label}
                        </Button>
                      </Fragment>
                    ))
                  : null}
              </section>
              {version === 'v6' ? (
                <section
                  aria-label="Evaluation scope"
                  className={['pill-tabs shrink-0', 'nui-z8o6zl'].filter(Boolean).join(' ')}
                >
                  {EVAL_SCOPE_ORDER.map((scopeKey) => {
                    const item = EVAL_SCOPES[scopeKey];
                    const budgetSuffix =
                      scopeKey === 'lockbox' && evalSummary?.available
                        ? ` ${evalSummary.lockbox_used}/${evalSummary.lockbox_budget_k}`
                        : '';
                    return (
                      <Fragment key={scopeKey}>
                        <Button
                          variant="control"
                          type="button"
                          aria-pressed={evalScope === scopeKey}
                          title={
                            scopeKey === 'lockbox' && evalSummary?.available
                              ? `Lockbox budget (${evalSummary.cycle_id}): ${evalSummary.lockbox_used} / ${evalSummary.lockbox_budget_k} used`
                              : undefined
                          }
                          onClick={() => setParam('scope', scopeKey)}
                          className={[
                            `pill-tab pill-tab-sm ${evalScope === scopeKey ? 'pill-tab-active' : ''}`,
                            'nui-z8o6zl',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {item.label}
                          {budgetSuffix ? (
                            <span className="ml-1 font-mono text-[10px] opacity-75 tabular-nums">
                              {budgetSuffix}
                            </span>
                          ) : null}
                        </Button>
                      </Fragment>
                    );
                  })}
                </section>
              ) : null}
            </div>
            <section
              aria-label="Workspace section"
              className={['pill-tabs w-full justify-between md:w-auto', 'nui-z8o6zl']
                .filter(Boolean)
                .join(' ')}
            >
              {[
                ['analysis', 'Analysis'],
                ['research', 'Research'],
                ['progress', 'Progress'],
                ['runops', 'Run Ops'],
              ].length
                ? Array.from([
                    ['analysis', 'Analysis'],
                    ['research', 'Research'],
                    ['progress', 'Progress'],
                    ['runops', 'Run Ops'],
                  ]).map(([key, label], __index) => (
                    <Fragment key={key}>
                      <Button
                        variant="control"
                        type="button"
                        onClick={() => setParam('tab', key)}
                        className={[
                          `pill-tab ${tab === key ? 'pill-tab-active' : ''}`,
                          'nui-z8o6zl',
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
          </div>
          <WorkspaceLiveOps
            panelId={livePanelId}
            expanded={liveOpsExpanded}
            onExpandedChange={(next) => {
              liveOpsExpanded = next;
              updateLiveOpsExpanded(liveOpsExpanded);
            }}
            activeCount={liveActiveCount}
            onActiveCountChange={(next) => {
              liveActiveCount = next;
              updateLiveActiveCount(liveActiveCount);
            }}
            holding={liveHolding}
            onHoldingChange={(next) => {
              liveHolding = next;
              updateLiveHolding(liveHolding);
            }}
          ></WorkspaceLiveOps>
          {refreshWarning ? (
            <p
              role="status"
              className={[
                'shrink-0 border-b border-amber-400/30 px-6 py-2 text-xs text-amber-300',
                'nui-z8o6zl',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {
                'Runs could not refresh. Showing the latest loaded results and retrying automatically.'
              }
            </p>
          ) : null}
          {tab === 'research' ? (
            <KeyedContent identity={`${researchPath}:${researchRevision}`}>
              <div
                className={['min-h-0 flex-1 overflow-hidden', 'nui-z8o6zl']
                  .filter(Boolean)
                  .join(' ')}
              >
                <MarkdownDoc
                  label={`Research memory · ${meta.label}`}
                  borderless={true}
                  linkSurface="notes"
                  linkCurrentPath={researchPath}
                  tabs={researchTabs}
                  activeTab={researchPath}
                  onTabChange={(key) => setParam('document', key)}
                  load={loadResearchDoc}
                  readOnly={true}
                  readOnlyMessage=""
                ></MarkdownDoc>
              </div>
            </KeyedContent>
          ) : loadFailed ? (
            <div className={['p-8', 'nui-z8o6zl'].filter(Boolean).join(' ')}>
              <LoadError message="Runs could not be loaded. Reload to retry."></LoadError>
            </div>
          ) : !allRuns ? (
            <div
              className={[
                'grid min-h-0 flex-1 gap-5 overflow-y-auto p-5 lg:grid-cols-2',
                'nui-z8o6zl',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              <div className="space-y-3">
                {tab === 'analysis' ? (
                  <h2 className="text-xs font-medium uppercase tracking-[0.18em] text-muted-foreground">
                    Experiments
                  </h2>
                ) : null}
                <LoadingState variant="table" label="Loading every run" />
              </div>
              <LoadingState variant="chart" label="Loading scores"></LoadingState>
            </div>
          ) : tab === 'analysis' ? (
            <div
              className={['analysis-shell flex min-h-0 flex-1 flex-col lg:flex-row', 'nui-z8o6zl']
                .filter(Boolean)
                .join(' ')}
            >
              <aside
                aria-label="Experiments"
                className={[
                  'flex max-h-[40vh] min-h-0 flex-col border-b border-border lg:max-h-none lg:w-[360px] lg:shrink-0 lg:border-b-0 lg:border-r',
                  'nui-z8o6zl',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <div
                  className={['space-y-2.5 border-b border-border px-4 py-3', 'nui-z8o6zl']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div
                    className={['flex items-center justify-between gap-3', 'nui-z8o6zl']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <h2
                      className={[
                        'text-xs font-medium uppercase tracking-[0.18em] text-muted-foreground',
                        'nui-z8o6zl',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Experiments'}
                    </h2>
                    <div
                      className={[
                        'flex shrink-0 overflow-hidden rounded-md border border-border text-xs font-medium',
                        'nui-z8o6zl',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {[
                        ['recent', 'Recent'],
                        ['best', 'Best'],
                      ].length
                        ? Array.from([
                            ['recent', 'Recent'],
                            ['best', 'Best'],
                          ]).map(([key, label], __index) => (
                            <Fragment key={key}>
                              <Button
                                variant="control"
                                type="button"
                                aria-pressed={experimentSort === key}
                                onClick={() => {
                                  experimentSort = key as 'best' | 'recent';
                                  updateExperimentSort(experimentSort);
                                  return experimentSort;
                                }}
                                className={[
                                  `whitespace-nowrap px-3 py-1 transition-colors ${experimentSort === key ? 'bg-primary text-primary-foreground' : 'text-muted-foreground hover:text-foreground'}`,
                                  'nui-z8o6zl',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {label}
                              </Button>
                            </Fragment>
                          ))
                        : null}
                    </div>
                  </div>
                  <Input
                    type="search"
                    value={experimentQuery}
                    onChange={(event) => {
                      const next = event.currentTarget.value;
                      experimentQuery = next;
                      updateExperimentQuery(experimentQuery);
                    }}
                    placeholder="Filter experiments"
                    aria-label="Filter experiments"
                    className={[
                      'w-full rounded-md border border-border bg-background/40 px-2.5 py-1.5 text-xs placeholder:text-muted-foreground/60 focus:outline-none focus:ring-1 focus:ring-ring',
                      'nui-z8o6zl',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  />
                </div>
                <ul
                  onMouseLeave={() => {
                    hoveredExperimentId = null;
                    hoverExperiment(hoveredExperimentId);
                    return hoveredExperimentId;
                  }}
                  className={[
                    'min-h-0 flex-1 divide-y divide-border/40 overflow-y-auto',
                    'nui-z8o6zl',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {visibleGroups.length
                    ? Array.from(visibleGroups).map((group, __index) => (
                        <Fragment key={group.id}>
                          {(() => {
                            const active = selectedExperiments.has(group.id);
                            const lineColor =
                              version === 'v6' && !singleExperimentSelected
                                ? activeUnityTab === 'Performance'
                                  ? performanceColors.get(group.id)
                                  : activeUnityTab === 'Complementarity'
                                    ? complementarityColors.get(group.id)
                                    : undefined
                                : undefined;
                            return (
                              <li
                                onMouseEnter={() => {
                                  hoveredExperimentId = group.id;
                                  hoverExperiment(hoveredExperimentId);
                                  return hoveredExperimentId;
                                }}
                                onMouseLeave={() => {
                                  if (hoveredExperimentId === group.id) {
                                    hoveredExperimentId = null;
                                    hoverExperiment(hoveredExperimentId);
                                  }
                                }}
                                onFocus={() => {
                                  hoveredExperimentId = group.id;
                                  hoverExperiment(hoveredExperimentId);
                                  return hoveredExperimentId;
                                }}
                                onBlur={() => {
                                  if (hoveredExperimentId === group.id) {
                                    hoveredExperimentId = null;
                                    hoverExperiment(hoveredExperimentId);
                                  }
                                }}
                                className={[
                                  `flex items-stretch ${active ? 'bg-primary/10 hover:bg-primary/15' : 'hover:bg-(--color-state-hover)'}`,
                                  'nui-z8o6zl',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <Button
                                  variant="plain"
                                  type="button"
                                  aria-pressed={active}
                                  onClick={() => toggleExperiment(group.id)}
                                  className={[
                                    'min-w-0 flex-1 px-4 py-2.5 text-left hover:bg-none active:bg-none',
                                    'nui-z8o6zl',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <span
                                    className={['flex items-center gap-2', 'nui-z8o6zl']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <span
                                      className={[
                                        `h-3 w-3 shrink-0 rounded-sm border ${active ? 'border-primary bg-primary' : 'border-muted-foreground/40'}`,
                                        'nui-z8o6zl',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    ></span>
                                    {lineColor ? (
                                      <span
                                        aria-hidden="true"
                                        className={['size-2.5 shrink-0 rounded-full', 'nui-z8o6zl']
                                          .filter(Boolean)
                                          .join(' ')}
                                        style={{
                                          background: lineColor,
                                        }}
                                      ></span>
                                    ) : null}
                                    <span
                                      className={['truncate text-[13px] font-medium', 'nui-z8o6zl']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {group.name}
                                    </span>
                                  </span>
                                  <span className="mt-1 flex items-center gap-2 pl-5 font-mono text-[11px] text-muted-foreground">
                                    <span>
                                      {group.runs}
                                      {group.runs === 1 ? ' run · ' : ' runs · '}
                                      {group.latest.slice(0, 10)}
                                    </span>
                                    {group.evalBadge ? (
                                      <span
                                        className={[
                                          'rounded px-1.5 py-0.2 text-[9px] uppercase tracking-wide',
                                          group.evalBadge.tone === 'pass'
                                            ? 'bg-emerald-500/15 text-emerald-300'
                                            : group.evalBadge.tone === 'anchor'
                                              ? 'bg-sky-500/15 text-sky-300'
                                              : 'bg-amber-500/15 text-amber-300',
                                        ].join(' ')}
                                      >
                                        {group.evalBadge.text}
                                      </span>
                                    ) : null}
                                  </span>
                                  <span
                                    className="mt-0.5 flex gap-4 pl-5 font-mono text-[11px] tabular-nums"
                                    title={
                                      group.config
                                        ? `Best config: ${group.config} · ${group.seeds} seed${group.seeds === 1 ? '' : 's'}`
                                        : 'No scored runs'
                                    }
                                  >
                                    <ScoreCell
                                      label="Average"
                                      value={group.best}
                                      digits={5}
                                      percentile={scorePercentiles.best(group.best)}
                                    />
                                    <ScoreCell
                                      label="Sharpe"
                                      value={group.sharpe}
                                      digits={2}
                                      percentile={scorePercentiles.sharpe(group.sharpe)}
                                    />
                                  </span>
                                </Button>
                                <AppLink
                                  href={`/experiments/${encodeURIComponent(group.id)}`}
                                  title="Open experiment"
                                  aria-label={`Open ${group.name}`}
                                  {...openIntent(group.id)}
                                  className={[
                                    'flex items-center px-3 text-muted-foreground hover:bg-(--color-state-pressed) hover:text-foreground focus-visible:bg-(--color-state-pressed) focus-visible:text-foreground',
                                    'nui-z8o6zl',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <svg
                                    aria-hidden="true"
                                    width="14"
                                    height="14"
                                    viewBox="0 0 24 24"
                                    fill="none"
                                    stroke="currentColor"
                                    strokeWidth="1.8"
                                    className="nui-z8o6zl"
                                  >
                                    <path d="M7 17 17 7M9 7h8v8" className="nui-z8o6zl"></path>
                                  </svg>
                                </AppLink>
                              </li>
                            );
                          })()}
                        </Fragment>
                      ))
                    : null}
                </ul>
              </aside>
              <section
                aria-label="Charts wrapper"
                className={[
                  `min-h-0 min-w-0 flex-1 ${version === 'v6' ? 'p-0' : 'p-4'}`,
                  'nui-z8o6zl',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {version === 'v6' ? (
                  <div
                    className={['flex h-full min-h-0 flex-col', 'nui-z8o6zl']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {evalScope !== 'legacy_915' && evalSummary?.available ? (
                      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-b border-border bg-card/60 px-4 py-1.5 text-[11px] text-muted-foreground tabular-nums">
                        <span className="font-medium text-foreground">
                          {evalScope === 'dev_764' ? 'Eval v2 · Dev-764' : 'Eval v2 · Lockbox-135+'}
                        </span>
                        {evalScope === 'dev_764' && evalSummary.dev_partition ? (
                          <span className="font-mono">
                            {evalSummary.dev_partition.start_era ?? '2006-05-05'}
                            {' → '}
                            {evalSummary.dev_partition.end_era ?? '2023-08-18'}
                            {evalSummary.dev_partition.n_dates
                              ? ` (${evalSummary.dev_partition.n_dates} dates)`
                              : ''}
                          </span>
                        ) : null}
                        {evalScope === 'lockbox' && evalSummary.lockbox_partition ? (
                          <span className="font-mono">
                            {evalSummary.lockbox_partition.start_era ?? '2023-12-15'}
                            {' → '}
                            {evalSummary.lockbox_partition.end_era ?? '2026-07-10'}
                            {evalSummary.lockbox_partition.n_dates
                              ? ` (${evalSummary.lockbox_partition.n_dates} dates)`
                              : ''}
                          </span>
                        ) : null}
                        <span>
                          {'Cycle '}
                          <span className="font-mono text-foreground/90">
                            {evalSummary.cycle_id}
                          </span>
                        </span>
                        <span>
                          {'Lockbox budget: '}
                          <span className="font-mono text-foreground/90">
                            {evalSummary.lockbox_used} / {evalSummary.lockbox_budget_k}
                          </span>
                        </span>
                        {evalScope === 'dev_764' ? (
                          <span className="ml-auto">
                            {'Stage-1 trials: '}
                            <span className="font-mono text-foreground/90">
                              {evalSummary.stage1_primary_count} primary
                            </span>
                            {evalSummary.stage1_total_count > evalSummary.stage1_primary_count
                              ? ` (${evalSummary.stage1_total_count} total)`
                              : ''}
                          </span>
                        ) : null}
                      </div>
                    ) : null}
                    {evalScope === 'lockbox' && runs.length === 0 ? (
                      <div className="flex min-h-0 flex-1 items-center justify-center bg-card p-8">
                        <div className="max-w-lg space-y-2.5 rounded-lg border border-border bg-background/40 p-6 text-center">
                          <h3 className="text-sm font-semibold text-foreground">
                            {'Lockbox sealed · '}
                            {evalSummary?.lockbox_used ?? 0}
                            {' / '}
                            {evalSummary?.lockbox_budget_k ?? 15}
                            {' budget used'}
                          </h3>
                          <p className="text-xs leading-relaxed text-muted-foreground">
                            {
                              'No Eval v2 candidate has cleared Stage-1 Dev-764 gates to open Lockbox yet. '
                            }
                            {evalSummary?.lockbox_partition?.start_era
                              ? `Held-out window: ${evalSummary.lockbox_partition.start_era} → ${evalSummary.lockbox_partition.end_era ?? 'latest'} (${evalSummary.lockbox_partition.n_dates ?? '135+'} dates).`
                              : 'Held-out window: 2023-12-15 → latest (135+ dates).'}
                          </p>
                          <p className="text-[11px] text-muted-foreground/80">
                            {
                              'Once a candidate opens Lockbox, its canonical lockbox evaluation runs and ledger results appear here isolated from Dev-764 and Legacy 915w.'
                            }
                          </p>
                        </div>
                      </div>
                    ) : (
                      <div className={['min-h-0 flex-1', 'nui-z8o6zl'].filter(Boolean).join(' ')}>
                        <KeyedContent
                          identity={`${version}:${evalScope}:${[...selectedExperiments].join(',')}`}
                        >
                          <UnityAnalysis
                            runs={runs}
                            roundResults={[]}
                            source={{}}
                            performanceLimit={Infinity}
                            performanceSort={experimentSort}
                            borderless={true}
                            defaultWindowMode={scopeMeta.defaultWindowMode}
                            windowLabels={{
                              full: scopeMeta.fullWindowLabel,
                              last200: scopeMeta.recentWindowLabel,
                              allowLast200: scopeMeta.allowsRecent200,
                            }}
                            leadView={{
                              label: 'Frontier',
                              content: frontier,
                              guide: frontierGuide,
                            }}
                            baseViews={['Performance']}
                            trailingViews={[
                              {
                                label: 'Complementarity',
                                content: complementarity,
                                guide: complementarityGuide,
                              },
                            ]}
                            performanceGroup={performanceGroup}
                            performanceNoun={singleExperimentSelected ? 'configs' : 'experiments'}
                            highlightedKey={
                              singleExperimentSelected ? null : highlightedExperimentId
                            }
                            showPerformanceLegend={singleExperimentSelected}
                            initialTab={activeUnityTab}
                            onTabChange={updateActiveUnityTab}
                            onPerformanceSeriesChange={reportPerformanceColors}
                            performanceExtras={[
                              {
                                key: 'neutral_churn',
                                label: 'Neutral churn',
                                emptyMessage:
                                  'Churn data isn’t available yet. It fills in automatically once runs are re-scored.',
                              },
                            ]}
                          ></UnityAnalysis>
                        </KeyedContent>
                      </div>
                    )}
                  </div>
                ) : (
                  <section
                    aria-label="Classic charts"
                    className={[
                      'flex h-full flex-col rounded-lg border border-border bg-card',
                      'nui-z8o6zl',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <div
                      className={[
                        'flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-3',
                        'nui-z8o6zl',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <section
                        aria-label="Chart view"
                        className={['pill-tabs', 'nui-z8o6zl'].filter(Boolean).join(' ')}
                      >
                        {[
                          ['similarity', 'Benchmark Similarity'],
                          ['payout', 'Payout Proxy'],
                        ].length
                          ? Array.from([
                              ['similarity', 'Benchmark Similarity'],
                              ['payout', 'Payout Proxy'],
                            ]).map(([key, label], __index) => (
                              <Fragment key={key}>
                                <Button
                                  variant="control"
                                  type="button"
                                  onClick={() => {
                                    classicView = key as ClassicView;
                                    updateClassicView(classicView);
                                    return classicView;
                                  }}
                                  className={[
                                    `pill-tab pill-tab-sm ${classicView === key ? 'pill-tab-active' : ''}`,
                                    'nui-z8o6zl',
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
                        className={[
                          'flex overflow-hidden rounded-md border border-border text-[10px]',
                          'nui-z8o6zl',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {classicView === 'similarity'
                          ? [
                              ['last200', 'BMC Last 200'],
                              ['full', 'BMC Mean'],
                            ].length
                            ? Array.from([
                                ['last200', 'BMC Last 200'],
                                ['full', 'BMC Mean'],
                              ]).map(([key, label], __index) => (
                                <Fragment key={key}>
                                  <Button
                                    variant="control"
                                    type="button"
                                    onClick={() => {
                                      classicWindow = key as 'last200' | 'full';
                                      updateClassicWindow(classicWindow);
                                      return classicWindow;
                                    }}
                                    className={[
                                      `px-2 py-0.5 ${classicWindow === key ? 'bg-primary text-primary-foreground' : 'text-muted-foreground'}`,
                                      'nui-z8o6zl',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {label}
                                  </Button>
                                </Fragment>
                              ))
                            : null
                          : [
                                ['default', 'Default'],
                                ['model', 'Op'],
                                ['target', 'Target'],
                              ].length
                            ? Array.from([
                                ['default', 'Default'],
                                ['model', 'Op'],
                                ['target', 'Target'],
                              ]).map(([key, label], __index) => (
                                <Fragment key={key}>
                                  <Button
                                    variant="control"
                                    type="button"
                                    onClick={() => {
                                      colorMode = key as typeof colorMode;
                                      updateColorMode(colorMode);
                                      return colorMode;
                                    }}
                                    className={[
                                      `px-2 py-0.5 ${colorMode === key ? 'bg-primary text-primary-foreground' : 'text-muted-foreground'}`,
                                      'nui-z8o6zl',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {label}
                                  </Button>
                                </Fragment>
                              ))
                            : null}
                      </div>
                    </div>
                    <div className={['min-h-0 flex-1 p-5', 'nui-z8o6zl'].filter(Boolean).join(' ')}>
                      {classicView === 'similarity' ? (
                        <MetricComparisonChart
                          points={similarityPoints}
                          xLabel="Corr vs Benchmark"
                          yLabel={
                            classicWindow === 'full'
                              ? 'BMC Mean (Full Run)'
                              : 'BMC Mean (Last 200 Eras)'
                          }
                          chartLabel="Benchmark similarity chart"
                          className="h-full"
                        ></MetricComparisonChart>
                      ) : payoutRuns.length ? (
                        <ParetoChart
                          runs={payoutRuns}
                          colorMode={colorMode}
                          corrWeight={0.75}
                          mmcWeight={2.25}
                          showIsoLines={true}
                          className="h-full"
                        ></ParetoChart>
                      ) : (
                        <p
                          className={[
                            'py-16 text-center text-sm text-muted-foreground',
                            'nui-z8o6zl',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'No payout-target CORR/MMC data in this selection.'}
                        </p>
                      )}
                    </div>
                  </section>
                )}
              </section>
            </div>
          ) : tab === 'progress' ? (
            <RunsProgress
              runs={progressRuns}
              metric={progressMetric}
              metricLabel={progressLabel}
            ></RunsProgress>
          ) : selectedRun ? (
            (() => {
              const run = selectedRun;
              return (
                <div
                  className={[
                    'min-h-0 flex-1 overflow-y-auto overflow-x-hidden bg-card',
                    'nui-z8o6zl',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <KeyedContent identity={run.run_id}>
                    <AsyncContent
                      value={_modulePromise}
                      pending={<LoadingState variant="chart" label="Loading run"></LoadingState>}
                      rejected={(_error) => (
                        <>
                          <LoadError message="This panel could not be loaded."></LoadError>
                        </>
                      )}
                    >
                      {({ default: RunDetailPanel }) => (
                        <>
                          <RunDetailPanel
                            runId={run.run_id}
                            experimentId={run.experiment_id}
                            experimentName={run.experiment_name ?? null}
                            runs={scoredRuns.filter(
                              (item) => item.experiment_id === run.experiment_id,
                            )}
                            source={{}}
                            readOnly={true}
                            onClose={() => {
                              selectedRun = null;
                              updateSelectedRun(selectedRun);
                              return selectedRun;
                            }}
                          ></RunDetailPanel>
                        </>
                      )}
                    </AsyncContent>
                  </KeyedContent>
                </div>
              );
            })()
          ) : (
            <RunsTable
              runs={runs}
              columns={tableColumns}
              defaultHidden={defaultHidden}
              storageKey={version === 'v6' ? scopeMeta.storageKey : version}
              labels={version === 'v6' ? PAYOUT_LABELS : {}}
              descriptions={version === 'v6' ? PAYOUT_DESCRIPTIONS : {}}
              highlight={version === 'v6' ? PAID_KEYS : undefined}
              onSelect={(run) => {
                selectedRun = run;
                updateSelectedRun(selectedRun);
                return selectedRun;
              }}
            ></RunsTable>
          )}
        </div>
      </>
    );
  })();
}
