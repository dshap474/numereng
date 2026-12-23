import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import './+page.css';
import { Button, NativeSelect } from 'numereng-ui';
import { Fragment, Suspense, useEffect, useMemo, useState } from 'react';
import {
  clearSnapshotCache,
  type SubmissionCalibrationObservation,
  type SubmissionCalibrationResponse,
  type SubmissionDetail,
  type SubmissionListResponse,
} from '$lib/api/client';
import { whenIdle } from '$lib/api/persist';
import {
  clearSubmissionSnapshots,
  peekDetails,
  prefetchSubmissionViews,
  refreshOrRestore,
  requestDetail,
  restoreDetails,
  submissionCalibration,
} from '$lib/components/submissions/data';
import {
  DASH,
  dateTime,
  formatNumber,
  formatShortDate,
  formatText,
  type ScoreFamily,
  type SubmissionSortKey,
  signToneClass,
  sortSubmissionItems,
} from '$lib/components/submissions/format';
import SubmissionDetailPanel from '$lib/components/submissions/SubmissionDetailPanel';
import SubmissionLoading from '$lib/components/submissions/SubmissionLoading';
import SubmissionModelTable from '$lib/components/submissions/SubmissionModelTable';
import AccentCard from '$lib/components/ui/AccentCard';
import LoadError from '$lib/components/ui/LoadError';
import LoadingState from '$lib/components/ui/LoadingState';
import { useInvalidateAll } from '$lib/react/navigation';
import { preloadableLazy } from '$lib/react/preloadable';
import { ViewErrorBoundary } from '$lib/react/view';
import { SubmissionModel } from './lazyRoutes';

// Secondary views load after the list paints; preloaded, they mount without a Suspense fallback.
const SubmissionPortfolio = preloadableLazy(
  () => import('$lib/components/submissions/SubmissionPortfolio'),
);
const SubmissionScoreHistory = preloadableLazy(
  () => import('$lib/components/submissions/SubmissionScoreHistory'),
);
const LocalLiveCalibrationChart = preloadableLazy(
  () => import('$lib/components/charts/LocalLiveCalibrationChart'),
);

// ----------------------------------------------------------------------- //
// Types and props
// ----------------------------------------------------------------------- //

type LocalMetricKey = 'bmc200' | 'bmc' | 'corr' | 'mmc' | 'fnc';
type LiveMetricKey = 'mmc20' | 'corr20' | 'mmc60' | 'corr60';
type CalibrationScope = 'all_scored' | 'resolved_only';
type CalibrationSort = 'live_rank' | 'live_since';
type CalibrationPoint = {
  id: string;
  modelName: string;
  detailLabel?: string | null;
  target?: string | null;
  confidence?: string | null;
  liveStartedAt?: string | null;
  x: number;
  y: number;
};
export default function Page(props: {
  data: {
    submissions: SubmissionListResponse;
    cached?: boolean;
    calibration: SubmissionCalibrationResponse;
    submissionsError?: string | null;
    calibrationError?: string | null;
    submissionSnapshot?: Promise<{
      value: SubmissionListResponse;
      error: string | null;
      stale?: boolean;
    }>;
    calibrationDeferred?: boolean;
  };
}) {
  function retrySnapshots() {
    clearSnapshotCache();
    clearSubmissionSnapshots();
    void invalidateAll();
  }
  // ----------------------------------------------------------------------- //
  // Header helpers
  // ----------------------------------------------------------------------- //

  function tabClass(tab: 'live' | 'history' | 'payouts' | 'portfolio' | 'calibration'): string {
    return `pill-tab pill-tab-sm ${activeTab === tab ? 'pill-tab-active' : 'text-muted-foreground hover:text-foreground'}`;
  }
  function filterOptions(key: 'target' | 'feature_scope' | 'recipe' | 'confidence'): string[] {
    // Keep established choices available for empty snapshots, while including new recipes.
    const standard = {
      target: ['ender20', 'ender60', 'cyrusd20', 'cyrusd60', 'cross_scope'],
      feature_scope: ['small', 'medium', 'deep', 'blend'],
      recipe: ['moderate_lgbm', 'standard_large_lgbm', 'cross_scope'],
      confidence: ['waiting', 'early', 'usable_estimate', 'resolved_signal', 'stronger_signal'],
    };
    const recorded = (calibration.observations ?? [])
      .map((row) => row[key])
      .filter((value): value is string => typeof value === 'string' && value.length > 0);
    return [...new Set([...standard[key], ...recorded])].sort();
  }
  function resetFilters(): void {
    targetFilter = (() => {
      featureFilter = (() => {
        recipeFilter = (() => {
          confidenceFilter = 'all';
          updateConfidenceFilter(confidenceFilter);
          return confidenceFilter;
        })();
        updateRecipeFilter(recipeFilter);
        return recipeFilter;
      })();
      updateFeatureFilter(featureFilter);
      return featureFilter;
    })();
    updateTargetFilter(targetFilter);
  }

  // ----------------------------------------------------------------------- //
  // Calibration helpers
  // ----------------------------------------------------------------------- //

  function compareCalibrationRows(
    a: SubmissionCalibrationObservation,
    b: SubmissionCalibrationObservation,
  ): number {
    if (calibrationSort === 'live_since') {
      const timeA = dateTime(a.live_started_at);
      const timeB = dateTime(b.live_started_at);
      return timeB - timeA || compareScoredDesc(a, b) || a.model_name.localeCompare(b.model_name);
    }
    const rankA = typeof a.live_rank === 'number' ? a.live_rank : Number.POSITIVE_INFINITY;
    const rankB = typeof b.live_rank === 'number' ? b.live_rank : Number.POSITIVE_INFINITY;
    return rankA - rankB || compareScoredDesc(a, b) || a.model_name.localeCompare(b.model_name);
  }
  function compareScoredDesc(
    a: SubmissionCalibrationObservation,
    b: SubmissionCalibrationObservation,
  ): number {
    return Number(b.scored_round_count ?? 0) - Number(a.scored_round_count ?? 0);
  }
  function observationRounds(row: SubmissionCalibrationObservation): string {
    const first = row.first_round_number;
    const latest = row.latest_round_number;
    if (typeof first !== 'number' && typeof latest !== 'number') return DASH;
    if (first === latest || typeof first !== 'number') return formatText(latest);
    return `${first}-${latest}`;
  }
  function observationWindow(row: SubmissionCalibrationObservation): string {
    const first = formatShortDate(row.first_close_date ?? row.live_started_at);
    const latest = formatShortDate(row.latest_close_date ?? row.live_ended_at);
    if (first === DASH && latest === DASH) return 'window not recorded';
    if (latest === DASH || first === latest) return first;
    if (first === DASH) return latest;
    return `${first} → ${latest}`;
  }
  function calibrationRowTone(row: SubmissionCalibrationObservation): string {
    if (row.confidence === 'resolved_signal' || row.confidence === 'stronger_signal')
      return 'border-l-emerald-400/80';
    if (row.has_live_score) return 'border-l-sky-400/70';
    return 'border-l-transparent';
  }
  function rankText(value: unknown): string {
    if (typeof value !== 'number' || Number.isNaN(value)) return DASH;
    return `#${value}`;
  }
  function deltaText(value: unknown): string {
    if (typeof value !== 'number' || Number.isNaN(value)) return DASH;
    if (value === 0) return '0';
    return value > 0 ? `+${value}` : String(value);
  }
  function confidenceText(value: unknown): string {
    if (typeof value !== 'string' || !value.trim()) return 'waiting';
    return value.replaceAll('_', ' ');
  }
  function labelText(value: unknown): string {
    return formatText(value).replaceAll('_', ' ');
  }
  function deltaToneClass(value: unknown): string {
    if (typeof value !== 'number' || Number.isNaN(value)) return 'text-muted-foreground';
    if (value === 0) return 'text-muted-foreground';
    return Math.abs(value) >= 5 ? 'text-amber-300' : 'text-foreground';
  }
  function confidenceBadgeClass(value: string): string {
    if (value === 'resolved_signal' || value === 'stronger_signal')
      return 'bg-emerald-400/12 text-emerald-300';
    if (value === 'usable_estimate') return 'bg-sky-400/12 text-sky-300';
    return 'bg-white/[0.06] text-muted-foreground';
  }
  function confidenceForRow(row: SubmissionCalibrationObservation): string {
    return typeof row.confidence === 'string' && row.confidence ? row.confidence : 'waiting';
  }
  function rankForRow(
    row: SubmissionCalibrationObservation,
    key: 'local_rank' | 'live_rank' | 'rank_delta',
  ): unknown {
    return row[key] ?? null;
  }
  function localMetricValue(row: SubmissionCalibrationObservation): number | null {
    const value =
      localMetric === 'bmc200'
        ? row.local_bmc200_mean
        : localMetric === 'bmc'
          ? row.local_bmc_mean
          : localMetric === 'corr'
            ? row.local_corr_mean
            : localMetric === 'mmc'
              ? row.local_mmc_mean
              : row.local_fnc_mean;
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  }
  function liveMetricValue(row: SubmissionCalibrationObservation): number | null {
    const value =
      liveMetric === 'mmc20'
        ? row.live_mmc20
        : liveMetric === 'corr20'
          ? row.live_corr20
          : liveMetric === 'mmc60'
            ? row.live_mmc60
            : row.live_corr60;
    return typeof value === 'number' && Number.isFinite(value) ? value : null;
  }
  function buildChartPoints(rows: SubmissionCalibrationObservation[]): CalibrationPoint[] {
    return rows
      .map((row): CalibrationPoint | null => {
        const x = localMetricValue(row);
        const y = liveMetricValue(row);
        if (x === null || y === null) return null;
        return {
          id: `${row.model_name}:${row.upload_id ?? 'current'}:${row.scope}:${localMetric}:${liveMetric}`,
          modelName: row.model_name,
          detailLabel: `${row.scored_round_count ?? 0} scored rounds`,
          target: row.target,
          confidence: confidenceForRow(row),
          liveStartedAt: row.live_started_at,
          x,
          y,
        };
      })
      .filter((point): point is CalibrationPoint => point !== null);
  }
  function buildChartStats(points: CalibrationPoint[]): {
    n: number;
    r: number | null;
    r2: number | null;
  } {
    const n = points.length;
    if (n < 3)
      return {
        n,
        r: null,
        r2: null,
      };
    const meanX = points.reduce((sum, point) => sum + point.x, 0) / n;
    const meanY = points.reduce((sum, point) => sum + point.y, 0) / n;
    const sxx = points.reduce((sum, point) => sum + (point.x - meanX) ** 2, 0);
    const syy = points.reduce((sum, point) => sum + (point.y - meanY) ** 2, 0);
    const sxy = points.reduce((sum, point) => sum + (point.x - meanX) * (point.y - meanY), 0);
    if (sxx === 0 || syy === 0)
      return {
        n,
        r: null,
        r2: null,
      };
    const r = sxy / Math.sqrt(sxx * syy);
    return {
      n,
      r,
      r2: r * r,
    };
  }
  const invalidateAll = useInvalidateAll();
  const { data } = props;
  const routeSubmissions = () => data.submissions;
  const routeCalibration = () => data.calibration;
  const [submissions, updateSubmissions] = useState<SubmissionListResponse>(() =>
    routeSubmissions(),
  );
  let [calibration, updateCalibration] = useState<SubmissionCalibrationResponse>(
    () => submissionCalibration.peek() ?? routeCalibration(),
  );
  const [submissionsLoading, updateSubmissionsLoading] = useState(() => !data.cached);
  const [submissionsRefreshing, updateSubmissionsRefreshing] = useState(() =>
    Boolean(data.cached && data.submissionSnapshot),
  );
  const [submissionsStale, updateSubmissionsStale] = useState(() => false);
  let [calibrationLoading, updateCalibrationLoading] = useState(
    () => submissionCalibration.peek() === null,
  );
  const [submissionsError, updateSubmissionsError] = useState<string | null>(() => null);
  let [calibrationError, updateCalibrationError] = useState<string | null>(() => null);
  let [selectedModel, updateSelectedModel] = useState<string | null>(() => null);
  const [allDetails, updateAllDetails] = useState<SubmissionDetail[] | null>(() => peekDetails());
  const [fetchedDetail, updateFetchedDetail] = useState<SubmissionDetail | null>(() => null);
  const [detailLoading, updateDetailLoading] = useState(() => false);
  const [detailError, updateDetailError] = useState<string | null>(() => null);
  let [detailRetry, updateDetailRetry] = useState(() => 0);
  let [activeTab, updateActiveTab] = useState<
    'live' | 'history' | 'payouts' | 'portfolio' | 'calibration'
  >(() => 'live');
  let [scoreFamily, updateScoreFamily] = useState<ScoreFamily>(() => 'neutral');
  let [submissionSort, updateSubmissionSort] = useState<SubmissionSortKey>(() => 'live_since');
  let [calibrationScope, updateCalibrationScope] = useState<CalibrationScope>(() => 'all_scored');
  let [calibrationSort, updateCalibrationSort] = useState<CalibrationSort>(() => 'live_rank');
  let [localMetric, updateLocalMetric] = useState<LocalMetricKey>(() => 'bmc200');
  let [liveMetric, updateLiveMetric] = useState<LiveMetricKey>(() => 'mmc20');
  let [targetFilter, updateTargetFilter] = useState(() => 'all');
  let [featureFilter, updateFeatureFilter] = useState(() => 'all');
  let [recipeFilter, updateRecipeFilter] = useState(() => 'all');
  let [confidenceFilter, updateConfidenceFilter] = useState(() => 'all');
  let [filtersOpen, updateFiltersOpen] = useState(() => false);
  const activeFilterCount = useMemo(
    () =>
      [targetFilter, featureFilter, recipeFilter, confidenceFilter].filter(
        (value) => value !== 'all',
      ).length,
    [targetFilter, featureFilter, recipeFilter, confidenceFilter],
  );

  // ----------------------------------------------------------------------- //
  // Derived state
  // ----------------------------------------------------------------------- //

  const sortedItems = useMemo(
    () => sortSubmissionItems(submissions.items, submissionSort, scoreFamily),
    [submissions, submissionSort, scoreFamily],
  );
  const selectedItem = useMemo(
    () => sortedItems.find((item) => item.model_name === selectedModel) ?? null,
    [sortedItems, selectedModel],
  );
  // The list carries every model's rounds, so selecting a model needs no request.
  const selectedDetail = useMemo(() => {
    if (allDetails === null) return fetchedDetail;
    return allDetails.find((detail) => detail.model_name === selectedModel) ?? null;
  }, [allDetails, fetchedDetail, selectedModel]);
  const fetchesDetail = allDetails === null;
  const calibrationRows = useMemo(
    () =>
      [...(calibration.observations ?? [])]
        .filter((row) => row.scope === calibrationScope)
        .sort(compareCalibrationRows),
    [calibration, calibrationScope, calibrationSort],
  );
  const filteredCalibrationItems = useMemo(
    () =>
      calibrationRows.filter((row) => {
        const confidence = confidenceForRow(row);
        return (
          (targetFilter === 'all' || row.target === targetFilter) &&
          (featureFilter === 'all' || row.feature_scope === featureFilter) &&
          (recipeFilter === 'all' || row.recipe === recipeFilter) &&
          (confidenceFilter === 'all' || confidence === confidenceFilter)
        );
      }),
    [calibrationRows, targetFilter, featureFilter, recipeFilter, confidenceFilter],
  );
  const chartPoints = useMemo(
    () => buildChartPoints(filteredCalibrationItems),
    [localMetric, liveMetric, filteredCalibrationItems],
  );
  const chartStats = useMemo(() => buildChartStats(chartPoints), [chartPoints]);

  // ----------------------------------------------------------------------- //
  // Effects
  // ----------------------------------------------------------------------- //

  const localMetricLabels: Record<LocalMetricKey, string> = {
    bmc200: 'Local BMC200',
    bmc: 'Local BMC',
    corr: 'Local CORR',
    mmc: 'Local MMC',
    fnc: 'Local FNC',
  };
  const liveMetricLabels: Record<LiveMetricKey, string> = {
    mmc20: 'Live MMC20',
    corr20: 'Live CORR20',
    mmc60: 'Live MMC60',
    corr60: 'Live CORR60',
  };
  useEffect(() => {
    let active = true;
    updateSubmissions(routeSubmissions());
    updateSubmissionsError(data.submissionsError ?? null);
    updateSubmissionsLoading(!data.cached && Boolean(data.submissionSnapshot));
    updateSubmissionsRefreshing(Boolean(data.cached && data.submissionSnapshot));
    data.submissionSnapshot?.then((result) => {
      if (!active) return;
      // An unchanged snapshot resolves to the same object, so nothing re-renders.
      updateSubmissions(result.value);
      updateSubmissionsError(result.error);
      updateSubmissionsStale(Boolean(result.stale));
      updateSubmissionsLoading(false);
      updateSubmissionsRefreshing(false);
      if (result.error) return;
      // Preloaded views mount synchronously instead of through a throttled Suspense fallback.
      for (const view of [
        SubmissionScoreHistory,
        SubmissionPortfolio,
        LocalLiveCalibrationChart,
        SubmissionModel,
      ])
        void view.preload().catch(() => {});
      void prefetchSubmissionViews().then((details) => {
        if (active && details) updateAllDetails(details);
      });
    });
    return () => {
      active = false;
    };
  }, [data]);
  useEffect(() => {
    // Parse the saved rounds bundle (~4 MB) after the first paint, not before it.
    let active = true;
    const cancel = whenIdle(() => {
      void restoreDetails().then((saved) => {
        if (active && saved) updateAllDetails((current) => current ?? saved);
      });
    });
    return () => {
      active = false;
      cancel();
    };
  }, []);
  useEffect(() => {
    const initial = routeCalibration();
    if (!data.calibrationDeferred) {
      calibration = initial;
      updateCalibration(calibration);
      calibrationError = data.calibrationError ?? null;
      updateCalibrationError(calibrationError);
      calibrationLoading = false;
      updateCalibrationLoading(calibrationLoading);
      return;
    }
    if (activeTab !== 'calibration') return;
    let active = true;
    const saved = submissionCalibration.peek();
    if (saved) updateCalibration(saved);
    updateCalibrationLoading(saved === null);
    updateCalibrationError(null);
    // The copy saved by an earlier visit paints first and survives a failed refresh.
    if (saved === null)
      void submissionCalibration.restore().then((restored) => {
        if (!active || !restored) return;
        updateCalibration((current) => (current === routeCalibration() ? restored : current));
        updateCalibrationLoading(false);
      });
    refreshOrRestore(submissionCalibration)
      .then((value) => {
        if (active) updateCalibration(value);
      })
      .catch(() => {
        if (active) updateCalibrationError('Calibration observations could not be loaded.');
      })
      .finally(() => {
        if (active) updateCalibrationLoading(false);
      });
    return () => {
      active = false;
    };
  }, [data, activeTab]);
  useEffect(() => {
    if (sortedItems.length === 0) {
      selectedModel = null;
      updateSelectedModel(selectedModel);
      return;
    }
    if (!sortedItems.some((item) => item.model_name === selectedModel)) {
      selectedModel = sortedItems[0].model_name;
      updateSelectedModel(selectedModel);
    }
  }, [sortedItems]);
  useEffect(() => {
    // Until the rounds bundle arrives (or on APIs without it), read the selected model alone.
    const modelName = selectedModel;
    void detailRetry;
    updateDetailError(null);
    if (!modelName || !fetchesDetail) {
      updateFetchedDetail(null);
      updateDetailLoading(false);
      return;
    }
    let active = true;
    updateFetchedDetail(null);
    updateDetailLoading(true);
    requestDetail(modelName)
      .catch(async (cause: unknown) => {
        // Unreachable API: show the rounds saved by an earlier visit, if any.
        const saved = (await restoreDetails())?.find((detail) => detail.model_name === modelName);
        if (saved) return saved;
        throw cause;
      })
      .then((payload) => {
        if (active) updateFetchedDetail(payload);
      })
      .catch(() => {
        if (active) updateDetailError('Live-round snapshot could not be loaded.');
      })
      .finally(() => {
        if (active) updateDetailLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedModel, detailRetry, fetchesDetail]);
  return (
    <>
      <title className="nui-jyrlg9">{'Submissions · Numereng'}</title>
      <div
        className={[
          '-mx-8 -mt-14 -mb-8 flex h-screen min-h-0 flex-col overflow-x-hidden overflow-y-auto md:-mt-8 xl:overflow-hidden',
          'nui-jyrlg9',
        ]
          .filter(Boolean)
          .join(' ')}
      >
        <header
          className={[
            'sticky top-0 z-30 flex min-h-[68px] shrink-0 flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b border-white/10 bg-background px-5 pt-12 pb-3 md:py-3',
            'nui-jyrlg9',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={['flex min-w-0 items-baseline gap-3', 'nui-jyrlg9']
              .filter(Boolean)
              .join(' ')}
          >
            <h1
              className={['text-xl font-semibold tracking-tight text-foreground', 'nui-jyrlg9']
                .filter(Boolean)
                .join(' ')}
            >
              {'Submissions'}
            </h1>
            {submissions.items.length > 0 ? (
              <span
                className={['text-xs tabular-nums text-muted-foreground', 'nui-jyrlg9']
                  .filter(Boolean)
                  .join(' ')}
              >
                {submissions.items.length}
                {submissions.items.length === 1 ? ' model' : ' models'}
                {' · read-only snapshots'}
                {submissionsRefreshing ? ' · refreshing' : ''}
                {submissionsStale ? ' · showing saved copy, refresh failed' : ''}
              </span>
            ) : null}
          </div>
          <nav
            aria-label="Submission views"
            className={['pill-tabs max-w-full overflow-x-auto', 'nui-jyrlg9']
              .filter(Boolean)
              .join(' ')}
          >
            <Button
              variant="control"
              type="button"
              aria-pressed={activeTab === 'live'}
              onClick={() => {
                activeTab = 'live';
                updateActiveTab(activeTab);
                return activeTab;
              }}
              className={[tabClass('live'), 'nui-jyrlg9'].filter(Boolean).join(' ')}
            >
              {'Live Scores'}
            </Button>
            <Button
              variant="control"
              type="button"
              aria-pressed={activeTab === 'history'}
              onClick={() => {
                activeTab = 'history';
                updateActiveTab(activeTab);
                return activeTab;
              }}
              className={[tabClass('history'), 'nui-jyrlg9'].filter(Boolean).join(' ')}
            >
              {'Score History'}
            </Button>
            <Button
              variant="control"
              type="button"
              aria-pressed={activeTab === 'portfolio'}
              onClick={() => {
                activeTab = 'portfolio';
                updateActiveTab(activeTab);
                return activeTab;
              }}
              className={[tabClass('portfolio'), 'nui-jyrlg9'].filter(Boolean).join(' ')}
            >
              {'Portfolio'}
            </Button>
            <Button
              variant="control"
              type="button"
              aria-pressed={activeTab === 'payouts'}
              onClick={() => {
                activeTab = 'payouts';
                updateActiveTab(activeTab);
                return activeTab;
              }}
              className={[tabClass('payouts'), 'nui-jyrlg9'].filter(Boolean).join(' ')}
            >
              {'Payouts'}
            </Button>
            <Button
              variant="control"
              type="button"
              aria-pressed={activeTab === 'calibration'}
              onClick={() => {
                activeTab = 'calibration';
                updateActiveTab(activeTab);
                return activeTab;
              }}
              className={[tabClass('calibration'), 'nui-jyrlg9'].filter(Boolean).join(' ')}
            >
              {' Calibration '}
            </Button>
          </nav>
        </header>
        {submissionsLoading && activeTab !== 'calibration' ? (
          <SubmissionLoading />
        ) : submissionsError && activeTab !== 'calibration' ? (
          <p
            role="alert"
            className={['px-5 py-5 text-sm text-red-300', 'nui-jyrlg9'].filter(Boolean).join(' ')}
          >
            {submissionsError}
            <Button
              variant="control"
              onClick={retrySnapshots}
              className={['underline underline-offset-2', 'nui-jyrlg9'].filter(Boolean).join(' ')}
            >
              {'Retry'}
            </Button>
          </p>
        ) : submissions.items.length === 0 && activeTab !== 'calibration' ? (
          <div
            className={['px-8 pb-8 xl:min-h-0 xl:flex-1', 'nui-jyrlg9'].filter(Boolean).join(' ')}
          >
            <AccentCard paddingClass="px-5 py-5" roundedClass="rounded-lg">
              {() => (
                <>
                  <div className={['flex flex-col gap-2', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                    <p
                      className={['text-sm font-medium text-foreground', 'nui-jyrlg9']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'No submission snapshots found.'}
                    </p>
                    <p
                      className={['text-sm text-muted-foreground', 'nui-jyrlg9']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {' Expected local folders under '}
                      <code
                        className={['font-mono text-foreground', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {submissions.root}
                      </code>
                      {'. '}
                    </p>
                    <p
                      className={['text-sm text-muted-foreground', 'nui-jyrlg9']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {' Populate them with '}
                      <code
                        className={['font-mono text-foreground', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'uv run numereng submissions refresh'}
                      </code>
                      {', then '}
                      <code
                        className={['font-mono text-foreground', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'uv run numereng submissions calibration update'}
                      </code>
                      {'. '}
                    </p>
                  </div>
                </>
              )}
            </AccentCard>
          </div>
        ) : activeTab === 'live' ? (
          <div
            className={[
              'grid grid-cols-1 xl:min-h-0 xl:flex-1 xl:grid-cols-[minmax(0,1fr)_minmax(460px,0.92fr)] xl:overflow-hidden',
              'nui-jyrlg9',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            <SubmissionModelTable
              items={sortedItems}
              selected={selectedModel}
              sortKey={submissionSort}
              scoreFamily={scoreFamily}
              onScoreFamilyChange={(next) => {
                scoreFamily = next;
                updateScoreFamily(scoreFamily);
              }}
              onSelect={(modelName) => {
                selectedModel = modelName;
                updateSelectedModel(selectedModel);
                return selectedModel;
              }}
              onSortChange={(next) => {
                submissionSort = next;
                updateSubmissionSort(submissionSort);
                return submissionSort;
              }}
            ></SubmissionModelTable>
            <SubmissionDetailPanel
              item={selectedItem}
              detail={selectedDetail}
              loading={detailLoading}
              error={detailError}
              onRetry={() => {
                detailRetry++;
                updateDetailRetry(detailRetry);
                return detailRetry;
              }}
            ></SubmissionDetailPanel>
          </div>
        ) : activeTab === 'portfolio' ? (
          <div
            className={['flex flex-col xl:min-h-0 xl:flex-1 xl:overflow-y-auto', 'nui-jyrlg9']
              .filter(Boolean)
              .join(' ')}
          >
            <ViewErrorBoundary
              fallback={<LoadError message="Portfolio could not be loaded."></LoadError>}
            >
              <Suspense
                fallback={<LoadingState variant="chart" label="Loading portfolio"></LoadingState>}
              >
                <SubmissionPortfolio items={submissions.items}></SubmissionPortfolio>
              </Suspense>
            </ViewErrorBoundary>
          </div>
        ) : activeTab === 'payouts' ? (
          <ViewErrorBoundary
            fallback={<LoadError message="Payouts could not be loaded."></LoadError>}
          >
            <Suspense
              fallback={<LoadingState variant="chart" label="Loading payouts"></LoadingState>}
            >
              <SubmissionScoreHistory
                key="payouts"
                items={submissions.items}
                view="payouts"
              ></SubmissionScoreHistory>
            </Suspense>
          </ViewErrorBoundary>
        ) : activeTab === 'history' ? (
          <ViewErrorBoundary
            fallback={<LoadError message="Score history could not be loaded."></LoadError>}
          >
            <Suspense
              fallback={<LoadingState variant="chart" label="Loading score history"></LoadingState>}
            >
              <SubmissionScoreHistory
                key="scores"
                items={submissions.items}
              ></SubmissionScoreHistory>
            </Suspense>
          </ViewErrorBoundary>
        ) : calibrationLoading ? (
          <div className={['p-5', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
            <LoadingState variant="chart" label="Loading calibration observations"></LoadingState>
          </div>
        ) : calibrationError ? (
          <p
            role="alert"
            className={['px-5 py-5 text-sm text-red-300', 'nui-jyrlg9'].filter(Boolean).join(' ')}
          >
            {calibrationError}
            <Button
              variant="control"
              onClick={retrySnapshots}
              className={['underline underline-offset-2', 'nui-jyrlg9'].filter(Boolean).join(' ')}
            >
              {'Retry'}
            </Button>
          </p>
        ) : (
          <div
            className={['flex flex-col xl:min-h-0 xl:flex-1 xl:overflow-y-auto', 'nui-jyrlg9']
              .filter(Boolean)
              .join(' ')}
          >
            <section className={['shrink-0 bg-[#111115]', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
              <div
                className={['border-b border-white/10 bg-card px-5 py-4', 'nui-jyrlg9']
                  .filter(Boolean)
                  .join(' ')}
              >
                <div className={['calibration-toolbar', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                  <div className={['min-w-0', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                    <h2
                      className={['text-base font-semibold text-foreground', 'nui-jyrlg9']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Classic calibration'}
                    </h2>
                    <p
                      className={[
                        'mt-2 flex flex-wrap items-center gap-x-2 gap-y-1.5 text-xs text-muted-foreground',
                        'nui-jyrlg9',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <span
                        title={`${chartStats.n} of ${filteredCalibrationItems.length} observations with both metrics`}
                        className={['stat-badge', 'nui-jyrlg9'].filter(Boolean).join(' ')}
                      >
                        <span
                          className={['text-muted-foreground', 'nui-jyrlg9']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'N'}
                        </span>
                        {chartStats.n}
                        {' of '}
                        {filteredCalibrationItems.length}
                      </span>
                      <span className={['mr-1', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                        {'with both metrics'}
                      </span>
                      {chartStats.r !== null ? (
                        <>
                          <span className={['stat-badge', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                            <span
                              className={['text-muted-foreground', 'nui-jyrlg9']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {'r'}
                            </span>
                            {formatNumber(chartStats.r, 3)}
                          </span>
                          <span className={['stat-badge', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                            <span
                              className={['text-muted-foreground', 'nui-jyrlg9']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {'R²'}
                            </span>
                            {formatNumber(chartStats.r2, 3)}
                          </span>
                        </>
                      ) : (
                        <span className="nui-jyrlg9">
                          {chartStats.n < 3
                            ? 'At least 3 paired observations needed for regression'
                            : 'Regression unavailable for constant values'}
                        </span>
                      )}
                    </p>
                    <p
                      className={['mt-2 max-w-2xl text-xs text-muted-foreground', 'nui-jyrlg9']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {
                        ' This view pairs Classic package diagnostics with Classic live scores. Unity neutral scores appear in Score History. Local diagnostics may include training data. They are not held-out research scores or forecasts of live returns. '
                      }
                    </p>
                  </div>
                  <div className={['calibration-primary', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                    <label className={['control-label', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                      {' Scope '}
                      <NativeSelect
                        value={calibrationScope}
                        onChange={(event) => {
                          const next = event.currentTarget.value;
                          calibrationScope = next as CalibrationScope;
                          updateCalibrationScope(calibrationScope);
                        }}
                        className={['control-select w-full', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <option value="all_scored" className="nui-jyrlg9">
                          {'all scored'}
                        </option>
                        <option value="resolved_only" className="nui-jyrlg9">
                          {'resolved only'}
                        </option>
                      </NativeSelect>
                    </label>
                    <label className={['control-label', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                      {' Local metric '}
                      <NativeSelect
                        value={localMetric}
                        onChange={(event) => {
                          const next = event.currentTarget.value;
                          localMetric = next as LocalMetricKey;
                          updateLocalMetric(localMetric);
                        }}
                        className={['control-select w-full', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <option value="bmc200" className="nui-jyrlg9">
                          {'Local BMC200'}
                        </option>
                        <option value="bmc" className="nui-jyrlg9">
                          {'Local BMC'}
                        </option>
                        <option value="corr" className="nui-jyrlg9">
                          {'Local CORR'}
                        </option>
                        <option value="mmc" className="nui-jyrlg9">
                          {'Local MMC'}
                        </option>
                        <option value="fnc" className="nui-jyrlg9">
                          {'Local FNC'}
                        </option>
                      </NativeSelect>
                    </label>
                    <label className={['control-label', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                      {' Live metric '}
                      <NativeSelect
                        value={liveMetric}
                        onChange={(event) => {
                          const next = event.currentTarget.value;
                          liveMetric = next as LiveMetricKey;
                          updateLiveMetric(liveMetric);
                        }}
                        className={['control-select w-full', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <option value="mmc20" className="nui-jyrlg9">
                          {'Live MMC20'}
                        </option>
                        <option value="corr20" className="nui-jyrlg9">
                          {'Live CORR20'}
                        </option>
                        <option value="mmc60" className="nui-jyrlg9">
                          {'Live MMC60'}
                        </option>
                        <option value="corr60" className="nui-jyrlg9">
                          {'Live CORR60'}
                        </option>
                      </NativeSelect>
                    </label>
                    <Button
                      variant="control"
                      type="button"
                      aria-expanded={filtersOpen}
                      aria-label={
                        activeFilterCount > 0 ? `Filters, ${activeFilterCount} active` : 'Filters'
                      }
                      aria-controls="calibration-filters"
                      onClick={() => {
                        filtersOpen = !filtersOpen;
                        updateFiltersOpen(filtersOpen);
                        return filtersOpen;
                      }}
                      className={[
                        `control-button self-end ${filtersOpen || activeFilterCount > 0 ? 'border-white/20 text-foreground' : ''}`,
                        'nui-jyrlg9',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {' Filters'}
                      {activeFilterCount > 0 ? (
                        <span
                          className={[
                            'rounded bg-white/10 px-1.5 text-[10px] leading-4 text-foreground tabular-nums',
                            'nui-jyrlg9',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {activeFilterCount}
                        </span>
                      ) : null}
                      <svg
                        viewBox="0 0 16 16"
                        fill="none"
                        stroke="currentColor"
                        aria-hidden="true"
                        className={[
                          `h-3 w-3 transition-transform ${filtersOpen ? 'rotate-180' : ''}`,
                          'nui-jyrlg9',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <path d="m4 6 4 4 4-4" strokeWidth="1.5" className="nui-jyrlg9"></path>
                      </svg>
                    </Button>
                  </div>
                </div>
                {filtersOpen ? (
                  <div
                    id="calibration-filters"
                    className={[
                      'mt-4 flex flex-wrap items-end gap-3 border-t border-white/8 pt-4',
                      'nui-jyrlg9',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <div
                      className={[
                        'grid min-w-0 flex-1 grid-cols-2 gap-3 md:grid-cols-4',
                        'nui-jyrlg9',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <label className={['control-label', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                        {' Target '}
                        <NativeSelect
                          value={targetFilter}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            targetFilter = next;
                            updateTargetFilter(targetFilter);
                          }}
                          className={['control-select w-full', 'nui-jyrlg9']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <option value="all" className="nui-jyrlg9">
                            {'all'}
                          </option>
                          {filterOptions('target').length
                            ? Array.from(filterOptions('target')).map((value, __index) => (
                                <Fragment key={__index}>
                                  <option value={value} className="nui-jyrlg9">
                                    {value.replaceAll('_', ' ')}
                                  </option>
                                </Fragment>
                              ))
                            : null}
                        </NativeSelect>
                      </label>
                      <label className={['control-label', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                        {' Feature '}
                        <NativeSelect
                          value={featureFilter}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            featureFilter = next;
                            updateFeatureFilter(featureFilter);
                          }}
                          className={['control-select w-full', 'nui-jyrlg9']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <option value="all" className="nui-jyrlg9">
                            {'all'}
                          </option>
                          {filterOptions('feature_scope').length
                            ? Array.from(filterOptions('feature_scope')).map((value, __index) => (
                                <Fragment key={__index}>
                                  <option value={value} className="nui-jyrlg9">
                                    {value.replaceAll('_', ' ')}
                                  </option>
                                </Fragment>
                              ))
                            : null}
                        </NativeSelect>
                      </label>
                      <label className={['control-label', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                        {' Recipe '}
                        <NativeSelect
                          value={recipeFilter}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            recipeFilter = next;
                            updateRecipeFilter(recipeFilter);
                          }}
                          className={['control-select w-full', 'nui-jyrlg9']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <option value="all" className="nui-jyrlg9">
                            {'all'}
                          </option>
                          {filterOptions('recipe').length
                            ? Array.from(filterOptions('recipe')).map((value, __index) => (
                                <Fragment key={__index}>
                                  <option value={value} className="nui-jyrlg9">
                                    {value.replaceAll('_', ' ')}
                                  </option>
                                </Fragment>
                              ))
                            : null}
                        </NativeSelect>
                      </label>
                      <label className={['control-label', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                        {' Confidence '}
                        <NativeSelect
                          value={confidenceFilter}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            confidenceFilter = next;
                            updateConfidenceFilter(confidenceFilter);
                          }}
                          className={['control-select w-full', 'nui-jyrlg9']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <option value="all" className="nui-jyrlg9">
                            {'all'}
                          </option>
                          {filterOptions('confidence').length
                            ? Array.from(filterOptions('confidence')).map((value, __index) => (
                                <Fragment key={__index}>
                                  <option value={value} className="nui-jyrlg9">
                                    {value.replaceAll('_', ' ')}
                                  </option>
                                </Fragment>
                              ))
                            : null}
                        </NativeSelect>
                      </label>
                    </div>
                    {activeFilterCount > 0 ? (
                      <Button
                        variant="control"
                        type="button"
                        onClick={resetFilters}
                        className={[
                          'h-8 px-1 text-xs text-muted-foreground underline-offset-2 hover:text-foreground hover:underline',
                          'nui-jyrlg9',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Reset filters'}
                      </Button>
                    ) : null}
                  </div>
                ) : null}
              </div>
              <div className={['px-5 py-4', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                <ViewErrorBoundary
                  fallback={
                    <LoadError message="Calibration chart could not be loaded."></LoadError>
                  }
                >
                  <Suspense
                    fallback={
                      <LoadingState
                        variant="chart"
                        label="Loading calibration chart"
                      ></LoadingState>
                    }
                  >
                    <LocalLiveCalibrationChart
                      points={chartPoints}
                      xLabel={localMetricLabels[localMetric]}
                      yLabel={liveMetricLabels[liveMetric]}
                    ></LocalLiveCalibrationChart>
                  </Suspense>
                </ViewErrorBoundary>
              </div>
            </section>
            <section className={['bg-[#111115]', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
              <div
                className={[
                  'flex flex-wrap items-center justify-between gap-3 border-y border-white/10 bg-card px-5 py-3',
                  'nui-jyrlg9',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <h2
                  className={['text-base font-semibold text-foreground', 'nui-jyrlg9']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Calibration Observations '}
                  <span
                    className={[
                      'ml-1.5 text-sm font-normal tabular-nums text-muted-foreground',
                      'nui-jyrlg9',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {filteredCalibrationItems.length}
                  </span>
                </h2>
                <label
                  className={['flex items-center gap-2 text-xs text-muted-foreground', 'nui-jyrlg9']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {' Sort '}
                  <NativeSelect
                    value={calibrationSort}
                    onChange={(event) => {
                      const next = event.currentTarget.value;
                      calibrationSort = next as CalibrationSort;
                      updateCalibrationSort(calibrationSort);
                    }}
                    className={['control-select w-full', 'nui-jyrlg9'].filter(Boolean).join(' ')}
                    style={{
                      width: '8rem',
                    }}
                  >
                    <option value="live_rank" className="nui-jyrlg9">
                      {'live rank'}
                    </option>
                    <option value="live_since" className="nui-jyrlg9">
                      {'live since'}
                    </option>
                  </NativeSelect>
                </label>
              </div>
              <div className={['overflow-x-auto', 'nui-jyrlg9'].filter(Boolean).join(' ')}>
                <Table
                  className={['min-w-full text-left text-sm', 'nui-jyrlg9']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <TableHeader
                    className={[
                      'sticky top-0 z-10 bg-card align-bottom text-[10.5px] leading-tight uppercase tracking-[0.08em] text-muted-foreground shadow-[inset_0_-1px_0_rgba(255,255,255,0.08)]',
                      'nui-jyrlg9',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <TableRow className="nui-jyrlg9">
                      <TableHead
                        className={[
                          'sticky left-0 z-20 border-r border-white/8 bg-card py-3 pr-4 pl-5 font-medium',
                          'nui-jyrlg9',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Model'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 font-medium whitespace-nowrap', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Upload / Window'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Rounds'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Feature'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Target'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Recipe'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Local BMC200'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Local CORR'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Live MMC20'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Live CORR20'}
                      </TableHead>
                      <TableHead
                        title="Saved rank by Local BMC200, independent of chart metric"
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'BMC200 Rank'}
                      </TableHead>
                      <TableHead
                        title="Saved rank by Live MMC20, independent of chart metric"
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'MMC20 Rank'}
                      </TableHead>
                      <TableHead
                        className={['px-2.5 py-3 text-right font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Delta'}
                      </TableHead>
                      <TableHead
                        className={['py-3 pr-5 pl-3 font-medium', 'nui-jyrlg9']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Confidence'}
                      </TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody
                    className={['divide-y divide-white/6', 'nui-jyrlg9'].filter(Boolean).join(' ')}
                  >
                    {filteredCalibrationItems.length
                      ? Array.from(filteredCalibrationItems).map((row, __index) => (
                          <Fragment
                            key={`${row.model_name}:${row.upload_id ?? 'current'}:${row.scope}`}
                          >
                            <TableRow
                              className={[
                                'group transition-colors hover:bg-white/[0.025]',
                                'nui-jyrlg9',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <TableCell
                                className={[
                                  `sticky left-0 z-[5] max-w-[9rem] border-r sm:max-w-[12rem] border-l-2 border-r-white/8 bg-[#111115] py-3 pr-4 pl-5 transition-colors group-hover:bg-[#16161a] ${calibrationRowTone(row)}`,
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={[
                                    'font-mono text-sm font-semibold text-foreground',
                                    'nui-jyrlg9',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {row.model_name}
                                </div>
                                <div
                                  title={formatText(row.package_id ?? row.local_metric_source)}
                                  className={[
                                    'mt-1 truncate text-xs text-muted-foreground',
                                    'nui-jyrlg9',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {formatText(row.package_id ?? row.local_metric_source)}
                                </div>
                                {!row.local_metric_source ? (
                                  <div
                                    className={['mt-1 text-xs text-amber-300', 'nui-jyrlg9']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {'Local validation metrics unavailable'}
                                  </div>
                                ) : null}
                              </TableCell>
                              <TableCell
                                className={['px-2.5 py-3', 'nui-jyrlg9'].filter(Boolean).join(' ')}
                              >
                                <div
                                  title={formatText(row.upload_id)}
                                  className={[
                                    'max-w-[7.5rem] truncate font-mono text-xs text-foreground',
                                    'nui-jyrlg9',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {formatText(row.upload_id)}
                                </div>
                                <div
                                  className={[
                                    'mt-0.5 text-xs whitespace-nowrap text-muted-foreground',
                                    'nui-jyrlg9',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {observationWindow(row)}
                                </div>
                              </TableCell>
                              <TableCell
                                className={[
                                  'px-2.5 py-3 text-right font-mono tabular-nums text-foreground',
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div className="nui-jyrlg9">
                                  {formatText(row.scored_round_count)}
                                </div>
                                <div
                                  className={[
                                    'mt-0.5 text-xs whitespace-nowrap text-muted-foreground',
                                    'nui-jyrlg9',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {observationRounds(row)}
                                </div>
                              </TableCell>
                              <TableCell
                                className={[
                                  'px-2.5 py-3 whitespace-nowrap text-muted-foreground',
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {labelText(row.feature_scope)}
                              </TableCell>
                              <TableCell
                                className={[
                                  'px-2.5 py-3 whitespace-nowrap text-muted-foreground',
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {labelText(row.target)}
                              </TableCell>
                              <TableCell
                                className={['px-2.5 py-3 text-muted-foreground', 'nui-jyrlg9']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  title={formatText(row.recipe)}
                                  className={['max-w-[9.5rem] truncate', 'nui-jyrlg9']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {labelText(row.recipe)}
                                </div>
                              </TableCell>
                              <TableCell
                                className={[
                                  'px-2.5 py-3 text-right font-mono tabular-nums text-foreground',
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {formatNumber(row.local_bmc200_mean)}
                              </TableCell>
                              <TableCell
                                className={[
                                  'px-2.5 py-3 text-right font-mono tabular-nums text-foreground',
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {formatNumber(row.local_corr_mean)}
                              </TableCell>
                              <TableCell
                                className={[
                                  `px-2.5 py-3 text-right font-mono tabular-nums ${signToneClass(row.live_mmc20)}`,
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {formatNumber(row.live_mmc20)}
                              </TableCell>
                              <TableCell
                                className={[
                                  `px-2.5 py-3 text-right font-mono tabular-nums ${signToneClass(row.live_corr20)}`,
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {formatNumber(row.live_corr20)}
                              </TableCell>
                              <TableCell
                                className={[
                                  'px-2.5 py-3 text-right font-mono tabular-nums text-foreground',
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {rankText(rankForRow(row, 'local_rank'))}
                              </TableCell>
                              <TableCell
                                className={[
                                  'px-2.5 py-3 text-right font-mono tabular-nums text-foreground',
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {rankText(rankForRow(row, 'live_rank'))}
                              </TableCell>
                              <TableCell
                                className={[
                                  `px-2.5 py-3 text-right font-mono tabular-nums ${deltaToneClass(rankForRow(row, 'rank_delta'))}`,
                                  'nui-jyrlg9',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {deltaText(rankForRow(row, 'rank_delta'))}
                              </TableCell>
                              <TableCell
                                className={['py-3 pr-5 pl-3', 'nui-jyrlg9']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <span
                                  className={[
                                    `rounded px-1.5 py-0.5 text-[11px] whitespace-nowrap ${confidenceBadgeClass(confidenceForRow(row))}`,
                                    'nui-jyrlg9',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {confidenceText(confidenceForRow(row))}
                                </span>
                              </TableCell>
                            </TableRow>
                          </Fragment>
                        ))
                      : null}
                    {filteredCalibrationItems.length === 0 ? (
                      <TableRow className="nui-jyrlg9">
                        <TableCell
                          colSpan={14}
                          className={['px-5 py-6 text-sm text-muted-foreground', 'nui-jyrlg9']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {' No calibration observations match the current filters. '}
                        </TableCell>
                      </TableRow>
                    ) : null}
                  </TableBody>
                </Table>
              </div>
            </section>
          </div>
        )}
      </div>
    </>
  );
}
