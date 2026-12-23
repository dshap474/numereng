/** Canonical scoring labels. Usage: metricLabel("ncorr_mean"). */

// --------------------------------------------------------------------------- //
// Metric catalogs
// --------------------------------------------------------------------------- //

export const UNITY_MAIN_METRICS = [
  'neutral_benchmark_contribution_last_200_dates_mean',
  'neutral_benchmark_contribution_mean',
  'neutral_benchmark_contribution_sharpe',
  'neutral_benchmark_contribution_max_drawdown',
  'ncorr_mean',
  'ncorr_sharpe',
  'neutral_benchmark_contribution_n_dates',
] as const;

export const UNITY_ALL_METRICS = ['neutral_benchmark_contribution', 'ncorr', 'nmmc'].flatMap(
  (root) =>
    ['', '_last_200_dates'].flatMap((window) =>
      ['mean', 'std', 'sharpe', 'max_drawdown', 'n_dates'].map(
        (stat) => `${root}${window}_${stat}`,
      ),
    ),
);

function unityMetricLabel(key: string): string | null {
  if (key === 'neutral_benchmark_contribution_n_dates') return 'Scored dates';
  const match =
    /^(neutral_benchmark_contribution|ncorr|nmmc)(_last_200_dates)?_(mean|std|sharpe|max_drawdown|n_dates)$/.exec(
      key,
    );
  if (!match) return null;
  const root =
    match[1] === 'neutral_benchmark_contribution' ? 'Local NBMC' : match[1].toUpperCase();
  const window = match[2] ? (match[1] === 'neutral_benchmark_contribution' ? '200' : ' 200') : '';
  const stat =
    { mean: '', std: ' Std', sharpe: ' Sharpe', max_drawdown: ' Max DD', n_dates: ' Dates' }[
      match[3]
    ] ?? '';
  return `${root}${window}${stat}`;
}

export function metricDescription(key: string, fncFeatureCount?: number | null): string {
  if (key.startsWith('fnc_')) {
    const minimumRows =
      typeof fncFeatureCount === 'number' &&
      Number.isSafeInteger(fncFeatureCount) &&
      fncFeatureCount > 0
        ? `${fncFeatureCount + 2} eligible rows per era (${fncFeatureCount} neutralization features + 2)`
        : 'the neutralization feature count + 2 eligible rows per era';
    return `Feature-neutral correlation against the run’s native target, using fncv3_features. Computed per era after training; requires at least ${minimumRows} and nonconstant predictions. Refit scores are in-sample; compare like evaluation populations.`;
  }
  if (key.startsWith('neutral_benchmark_contribution')) {
    return `Local neutral contribution against lgbm_jupiter_60 on Jupiter60. ${key.includes('last_200_dates') ? 'Latest 200 eligible scored dates; unavailable below 200.' : 'Full scored evaluation population.'} Offline proxy; distinct from live NBMC and NMMC.`;
  }
  return metricLabel(key);
}

export const CANONICAL_METRIC_KEYS = [
  ...UNITY_MAIN_METRICS,
  'bmc_last_200_eras_mean',
  'bmc_mean',
  'bmc_std',
  'bmc_sharpe',
  'bmc_n_eras',
  'corr_mean',
  'corr_std',
  'corr_sharpe',
  'corr_n_eras',
  'fnc_mean',
  'fnc_std',
  'fnc_sharpe',
  'mmc_mean',
  'mmc_std',
  'mmc_sharpe',
  'mmc_n_eras',
  'mmc_coverage_rows',
  'mmc_coverage_eras',
  'mmc_coverage_ratio_rows',
  'mmc_coverage_ratio_eras',
  'cwmm_mean',
  'cwmm_std',
  'cwmm_sharpe',
  'max_drawdown',
] as const;

export const RUNOPS_MAIN_METRICS = [
  ...UNITY_MAIN_METRICS,
  'bmc_last_200_eras_mean',
  'bmc_mean',
  'corr_sharpe',
  'corr_mean',
  'fnc_mean',
  'mmc_mean',
  'cwmm_mean',
  'max_drawdown',
] as const;

export const RUNOPS_ALL_SCORING_METRICS = [
  ...UNITY_MAIN_METRICS,
  'bmc_last_200_eras_mean',
  'bmc_mean',
  'bmc_std',
  'bmc_sharpe',
  'corr_mean',
  'corr_std',
  'corr_sharpe',
  'fnc_mean',
  'fnc_std',
  'fnc_sharpe',
  'mmc_mean',
  'mmc_std',
  'mmc_sharpe',
  'mmc_coverage_ratio_rows',
  'cwmm_mean',
  'cwmm_std',
  'cwmm_sharpe',
  'max_drawdown',
] as const;

export const DASHBOARD_KEY_METRICS = [
  ...UNITY_MAIN_METRICS,
  'bmc_last_200_eras_mean',
  'bmc_mean',
  'corr_sharpe',
  'corr_mean',
  'fnc_mean',
  'mmc_mean',
  'mmc_coverage_ratio_rows',
] as const;

export type CanonicalMetricKey =
  | (typeof CANONICAL_METRIC_KEYS)[number]
  | 'validation_profile'
  | 'bmc_model';

export function metricNumber(
  metrics: Record<string, unknown> | null | undefined,
  key: string,
): number | null {
  if (!metrics) return null;
  const value = metrics[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function metricLabel(key: string): string {
  const unity = unityMetricLabel(key);
  if (unity) return unity;
  switch (key) {
    case 'ncorr_mean':
      return 'NCORR';
    case 'ncorr_sharpe':
      return 'NCORR Sharpe';
    case 'nmmc_mean':
      return 'NMMC';
    case 'neutral_benchmark_contribution_mean':
      return 'Neutral Benchmark Contribution (proxy)';
    case 'bmc_last_200_eras_mean':
      return 'BMC Mean (Last 200 Eras)';
    case 'bmc_mean':
      return 'BMC Mean';
    case 'bmc_std':
      return 'BMC Std';
    case 'bmc_sharpe':
      return 'BMC Sharpe';
    case 'corr_mean':
      return 'CORR Mean';
    case 'corr_std':
      return 'CORR Std';
    case 'corr_sharpe':
      return 'CORR Sharpe';
    case 'fnc_mean':
      return 'FNC Mean';
    case 'fnc_std':
      return 'FNC Std';
    case 'fnc_sharpe':
      return 'FNC Sharpe';
    case 'mmc_mean':
      return 'MMC Mean';
    case 'mmc_std':
      return 'MMC Std';
    case 'mmc_sharpe':
      return 'MMC Sharpe';
    case 'mmc_coverage_ratio_rows':
      return 'MMC Coverage Rows';
    case 'cwmm_mean':
      return 'CWMM Mean';
    case 'cwmm_std':
      return 'CWMM Std';
    case 'cwmm_sharpe':
      return 'CWMM Sharpe';
    case 'max_drawdown':
      return 'Max Drawdown';
    default:
      return key;
  }
}

export function metricShortLabel(key: string): string {
  const unity = unityMetricLabel(key);
  if (unity) return unity;
  switch (key) {
    case 'ncorr_mean':
      return 'NCORR';
    case 'ncorr_sharpe':
      return 'NCORR Sharpe';
    case 'nmmc_mean':
      return 'NMMC';
    case 'neutral_benchmark_contribution_mean':
      return 'Neutral Benchmark Contribution (proxy)';
    case 'bmc_last_200_eras_mean':
      return 'BMC 200';
    case 'bmc_mean':
      return 'BMC';
    case 'bmc_std':
      return 'BMC Std';
    case 'bmc_sharpe':
      return 'BMC Sh';
    case 'corr_mean':
      return 'CORR';
    case 'corr_std':
      return 'CORR Std';
    case 'corr_sharpe':
      return 'CORR Sh';
    case 'fnc_mean':
      return 'FNC';
    case 'fnc_std':
      return 'FNC Std';
    case 'fnc_sharpe':
      return 'FNC Sh';
    case 'mmc_mean':
      return 'MMC';
    case 'mmc_std':
      return 'MMC Std';
    case 'mmc_sharpe':
      return 'MMC Sh';
    case 'mmc_coverage_ratio_rows':
      return 'MMC Cov';
    case 'cwmm_mean':
      return 'CWMM';
    case 'cwmm_std':
      return 'CWMM Std';
    case 'cwmm_sharpe':
      return 'CWMM Sh';
    case 'max_drawdown':
      return 'Max DD';
    default:
      return key;
  }
}

export function targetLabel(value: {
  target_payout?: string | null;
  target_train?: string | null;
  target_col?: string | null;
  target?: string | null;
}): string {
  return value.target_payout ?? value.target_train ?? value.target_col ?? value.target ?? 'unknown';
}
