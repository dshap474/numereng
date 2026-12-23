/**
 * Payout model for the workspace-wide runs view, assuming Numerai's January 1, 2027 rules.
 *
 * From rounds starting 2027-01-01, NBMC replaces NCORR in the Classic payout (roughly a × NBMC + b × NMMC,
 * multipliers unannounced), and positive payouts are cut by the neutral-churn penalty
 * retained = min(1, 2 / (1 + exp(10 × (mean_neutral_churn − 0.10)))). NMMC needs the unpublished Meta Model,
 * so the overview ranks seed-averaged configs by local NBMC200. The old 8 × NCORR + 32 × NMMC estimate
 * survives only as an informational "to Dec 31" Run Ops column.
 *
 * USAGE:
 *   const runs = withDerivedMetrics(apiRuns);
 *   const leader = bestConfigs(runs)[0];
 *   const points = configScores(runs, '_last_200_dates');
 */
import type { WorkspaceRun } from '$lib/api/client';
import { metricNumber } from '$lib/metrics/canonical';

// --------------------------------------------------------------------------- //
// Metric keys
// --------------------------------------------------------------------------- //

export type WindowSuffix = '' | '_last_200_dates';
export type EvalScope = 'dev_764' | 'lockbox' | 'legacy_915';
export const NBMC = 'neutral_benchmark_contribution';
export const NBMC_200 = `${NBMC}_last_200_dates_mean`;

export interface EvalScopeMeta {
  id: EvalScope;
  label: string;
  defaultWindow: WindowSuffix;
  defaultWindowMode: 'full' | 'last200';
  allowsRecent200: boolean;
  fullWindowLabel: string;
  recentWindowLabel: string;
  primaryMetric: string;
  primaryLabel: string;
  frontierLabelFull: string;
  frontierLabelRecent: string;
  storageKey: string;
}

export const EVAL_SCOPES: Record<EvalScope, EvalScopeMeta> = {
  dev_764: {
    id: 'dev_764',
    label: 'Dev-764',
    defaultWindow: '',
    defaultWindowMode: 'full',
    allowsRecent200: true,
    fullWindowLabel: 'Full Dev 764d',
    recentWindowLabel: 'Recent Dev 200d',
    primaryMetric: `${NBMC}_mean`,
    primaryLabel: 'Dev-764 NBMC · seed avg',
    frontierLabelFull: 'Dev-764 NBMC',
    frontierLabelRecent: 'Dev-200 NBMC',
    storageKey: 'v6-dev764',
  },
  lockbox: {
    id: 'lockbox',
    label: 'Lockbox-135+',
    defaultWindow: '',
    defaultWindowMode: 'full',
    allowsRecent200: false,
    fullWindowLabel: 'Lockbox 135+',
    recentWindowLabel: 'Last 200 dates',
    primaryMetric: `${NBMC}_mean`,
    primaryLabel: 'Lockbox NBMC · seed avg',
    frontierLabelFull: 'Lockbox-135+ NBMC',
    frontierLabelRecent: 'Lockbox NBMC',
    storageKey: 'v6-lockbox',
  },
  legacy_915: {
    id: 'legacy_915',
    label: 'Legacy 915w',
    defaultWindow: '_last_200_dates',
    defaultWindowMode: 'last200',
    allowsRecent200: true,
    fullWindowLabel: 'Full history',
    recentWindowLabel: 'Last 200 dates',
    primaryMetric: NBMC_200,
    primaryLabel: 'NBMC200 · seed avg',
    frontierLabelFull: 'NBMC',
    frontierLabelRecent: 'NBMC200',
    storageKey: 'v6-payout-2027',
  },
};

export const EVAL_SCOPE_ORDER: readonly EvalScope[] = ['dev_764', 'lockbox', 'legacy_915'];

export function runEvalScope(run: WorkspaceRun): EvalScope {
  const part = run.evaluation_partition?.trim().toLowerCase();
  if (part && (part === 'dev' || part.startsWith('dev_'))) return 'dev_764';
  if (part && (part === 'lockbox' || part.startsWith('lockbox_'))) return 'lockbox';
  return 'legacy_915';
}

export function filterRunsByScope(runs: WorkspaceRun[], scope: EvalScope): WorkspaceRun[] {
  return runs.filter((run) => runEvalScope(run) === scope);
}
export const CHURN_THRESHOLD = 0.1;
// Five-week OOF vs five-day archived neutral churn across 50 matched Unity v6 models.
// Live blends averaged 2.635× (2.623–2.693×).
export const WEEKLY_TO_DAILY_CHURN_RATIO = 2.64;
export const WEEKLY_CHURN_BANDS = { low: 0.2, typical: 0.22, elevated: 0.26 } as const;
export const LEGACY_NCORR_WEIGHT = 8;
export const LEGACY_NMMC_WEIGHT = 32;
export const LEGACY_PAYOUT_200 = 'payout_estimate_last_200_dates';

const CHURN_STATS = ['mean', 'max', 'share_above_threshold', 'payout_retained'] as const;
export const churnKey = (window: WindowSuffix, stat: (typeof CHURN_STATS)[number]) =>
  `neutral_churn${window}_${stat}`;
export const CHURN_KEYS = (['_last_200_dates', ''] as const).flatMap((window) =>
  CHURN_STATS.map((stat) => churnKey(window, stat)),
);

/** Metrics that will be paid (or cut payout) from January 1, 2027; highlighted in tables. */
export const PAID_KEYS = new Set<string>([
  NBMC_200,
  `${NBMC}_mean`,
  `${NBMC}_last_200_dates_sharpe`,
  `${NBMC}_sharpe`,
  ...CHURN_KEYS,
]);

/** Lower values are better for churn (drawdowns are handled by the table itself). */
export const CHURN_LOWER_IS_BETTER = CHURN_KEYS.filter((key) => !key.endsWith('_payout_retained'));

const CHURN_LABELS: Record<string, string> = {
  mean: 'Churn',
  max: 'Churn max',
  share_above_threshold: 'Churn >0.10',
  payout_retained: 'Churn retained',
};

export const PAYOUT_LABELS: Record<string, string> = {
  [NBMC_200]: 'NBMC200 (paid)',
  [`${NBMC}_mean`]: 'NBMC (paid)',
  [`${NBMC}_last_200_dates_sharpe`]: 'NBMC200 Sharpe',
  [`${NBMC}_sharpe`]: 'NBMC Sharpe',
  [`${NBMC}_last_200_dates_max_drawdown`]: 'NBMC200 Max DD',
  [`${NBMC}_max_drawdown`]: 'NBMC Max DD',
  [LEGACY_PAYOUT_200]: 'Payout est. (to Dec 31)',
  ncorr_last_200_dates_mean: 'NCORR 200 (unpaid 2027)',
  ncorr_mean: 'NCORR (unpaid 2027)',
  ...Object.fromEntries(
    (['_last_200_dates', ''] as const).flatMap((window) =>
      CHURN_STATS.map((stat) => [
        churnKey(window, stat),
        `${CHURN_LABELS[stat]}${window ? ' 200' : ''}`,
      ]),
    ),
  ),
};

const CHURN_DESCRIPTIONS: Record<(typeof CHURN_STATS)[number], string> = {
  mean: 'Mean neutral churn between consecutive submissions. From January 1, 2027 positive payouts shrink once it exceeds 0.10.',
  max: 'Largest neutral churn between consecutive submissions.',
  share_above_threshold: 'Share of dates whose neutral churn exceeds 0.10.',
  payout_retained:
    'Share of positive payout kept after the churn penalty: min(1, 2 / (1 + exp(10 × (mean churn − 0.10)))).',
};

export const PAYOUT_DESCRIPTIONS: Record<string, string> = {
  [NBMC_200]:
    'Local NBMC over the latest 200 scored dates. NBMC replaces NCORR in the Classic payout from rounds starting January 1, 2027. Offline proxy against lgbm_jupiter_60.',
  [`${NBMC}_mean`]:
    'Local NBMC over the full scored window for this scope. Paid from January 1, 2027. Offline proxy against lgbm_jupiter_60.',
  [`${NBMC}_last_200_dates_sharpe`]: 'Local NBMC200 mean divided by its standard deviation.',
  [`${NBMC}_sharpe`]:
    'Local NBMC mean divided by its standard deviation over the full scored window.',
  [`${NBMC}_last_200_dates_max_drawdown`]:
    'Maximum cumulative drawdown of local NBMC over the latest 200 scored dates.',
  [`${NBMC}_max_drawdown`]:
    'Maximum cumulative drawdown of local NBMC over the full scored window.',
  [LEGACY_PAYOUT_200]:
    'Old rules, valid through December 31, 2026: 8 × NCORR200 + 32 × NMMC200, with local NBMC200 standing in where NMMC is not scored. Informational only.',
  ncorr_last_200_dates_mean:
    'NCORR over the latest 200 scored dates. Not paid from January 1, 2027; shown for context.',
  ncorr_mean:
    'NCORR over the full scored window. Not paid from January 1, 2027; shown for context.',
  ...Object.fromEntries(
    (['_last_200_dates', ''] as const).flatMap((window) =>
      CHURN_STATS.map((stat) => [
        churnKey(window, stat),
        `${CHURN_DESCRIPTIONS[stat]} ${window ? 'Latest 200 scored dates.' : 'Full scored history.'}`,
      ]),
    ),
  ),
};

// --------------------------------------------------------------------------- //
// Per-run derived metrics
// --------------------------------------------------------------------------- //

/** Share of a positive payout kept under the neutral-churn penalty (numerai_tools.signals.neutral_churn_penalty). */
export function churnRetained(meanChurn: number): number {
  return Math.min(1, 2 / (1 + Math.exp(10 * (meanChurn - CHURN_THRESHOLD))));
}

export function estimatedDailyChurn(weeklyChurn: number): number {
  return weeklyChurn / WEEKLY_TO_DAILY_CHURN_RATIO;
}

export function estimatedDailyChurnRetained(weeklyChurn: number): number {
  return churnRetained(estimatedDailyChurn(weeklyChurn));
}

/** Add the legacy payout estimate and client-side churn retention where the store has not scored it. */
export function withDerivedMetrics(runs: WorkspaceRun[]): WorkspaceRun[] {
  return runs.map((run) => {
    const extra: Record<string, number> = {};
    const ncorr = metricNumber(run.metrics, 'ncorr_last_200_dates_mean');
    const contribution =
      metricNumber(run.metrics, 'nmmc_last_200_dates_mean') ?? metricNumber(run.metrics, NBMC_200);
    if (ncorr != null && contribution != null)
      extra[LEGACY_PAYOUT_200] = LEGACY_NCORR_WEIGHT * ncorr + LEGACY_NMMC_WEIGHT * contribution;
    for (const window of ['_last_200_dates', ''] as const) {
      const mean = metricNumber(run.metrics, churnKey(window, 'mean'));
      if (mean != null && metricNumber(run.metrics, churnKey(window, 'payout_retained')) == null) {
        extra[churnKey(window, 'payout_retained')] = churnRetained(mean);
      }
    }
    return Object.keys(extra).length ? { ...run, metrics: { ...run.metrics, ...extra } } : run;
  });
}

// --------------------------------------------------------------------------- //
// Seed-averaged configs
// --------------------------------------------------------------------------- //

export type ConfigScore = {
  id: string;
  experimentId: string;
  experimentName: string;
  config: string;
  seeds: number;
  members: WorkspaceRun[];
  nbmc: number;
  nbmcMin: number;
  nbmcMax: number;
  nbmcSharpe: number | null;
  nbmcDrawdown: number | null;
  ncorr: number | null;
  nmmc: number | null;
  churnMean: number | null;
  churnRetained: number | null;
  latest: string;
};

/** Config label without `.json`, a leading `rNN_` round prefix, or a trailing `_sNN` seed suffix. */
export function configName(run: WorkspaceRun): string {
  return (run.config_label ?? run.run_name ?? run.run_id)
    .replace(/\.json$/, '')
    .replace(/^r\d+_/, '')
    .replace(/_s\d+$/, '');
}

export function average(values: (number | null)[]): number | null {
  const present = values.filter(
    (value): value is number => value != null && Number.isFinite(value),
  );
  return present.length ? present.reduce((sum, value) => sum + value, 0) / present.length : null;
}

/** Runs grouped by (experiment, config, profile, partition) so seeds never cross-average incompatible splits. */
export function groupConfigs(runs: WorkspaceRun[], requiredKey: string): WorkspaceRun[][] {
  const groups = new Map<string, WorkspaceRun[]>();
  for (const run of runs) {
    if (metricNumber(run.metrics, requiredKey) == null) continue;
    const profile = run.evaluation_profile ?? '';
    const partition = run.evaluation_partition ?? '';
    const id = `${run.experiment_id}\u0000${configName(run)}\u0000${profile}\u0000${partition}`;
    groups.set(id, [...(groups.get(id) ?? []), run]);
  }
  return [...groups.values()];
}

/** Seed-averaged NBMC, NCORR, NMMC and churn per (experiment, config) for one scoring window. */
export function configScores(
  runs: WorkspaceRun[],
  window: WindowSuffix = '_last_200_dates',
): ConfigScore[] {
  const nbmcKey = `${NBMC}${window}_mean`;
  return groupConfigs(runs, nbmcKey).map((members): ConfigScore => {
    const avg = (key: string) => average(members.map((run) => metricNumber(run.metrics, key)));
    const nbmcs = members.map((run) => metricNumber(run.metrics, nbmcKey) as number);
    const churnMean = avg(churnKey(window, 'mean'));
    const profile = members[0].evaluation_profile ?? null;
    const partition = members[0].evaluation_partition ?? null;
    return {
      id: JSON.stringify([members[0].experiment_id, configName(members[0]), profile, partition]),
      experimentId: members[0].experiment_id,
      experimentName: members[0].experiment_name ?? members[0].experiment_id,
      config: configName(members[0]),
      seeds: members.length,
      members,
      nbmc: average(nbmcs) ?? 0,
      nbmcMin: Math.min(...nbmcs),
      nbmcMax: Math.max(...nbmcs),
      nbmcSharpe: avg(`${NBMC}${window}_sharpe`),
      nbmcDrawdown: avg(`${NBMC}${window}_max_drawdown`),
      ncorr: avg(`ncorr${window}_mean`),
      nmmc: avg(`nmmc${window}_mean`),
      churnMean,
      churnRetained:
        avg(churnKey(window, 'payout_retained')) ??
        (churnMean == null ? null : churnRetained(churnMean)),
      latest: members.reduce(
        (latest, run) => (run.created_at > latest ? run.created_at : latest),
        '',
      ),
    };
  });
}

/** Seed-averaged NBMC per (experiment, config) for the requested window, best first. */
export function bestConfigs(
  runs: WorkspaceRun[],
  window: WindowSuffix = '_last_200_dates',
): ConfigScore[] {
  return configScores(runs, window).toSorted((a, b) => b.nbmc - a.nbmc);
}
