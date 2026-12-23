/** Read-only Viz requests and bounded snapshot/run caches. USAGE: createApi(fetch, signal). */
const browser = typeof window !== 'undefined';

import { normalizedSource, type SourceContext, sourceQueryParams } from '$lib/source';

const serverProcess = globalThis as typeof globalThis & {
  process?: {
    env?: Record<string, string | undefined>;
  };
};
export const API_BASE = browser
  ? '/api'
  : (serverProcess.process?.env?.VIZ_API_BASE ?? 'http://127.0.0.1:8502/api');
const BASE = API_BASE;

type FetchFn = typeof globalThis.fetch;

async function get<T>(
  path: string,
  fetchFn: FetchFn = globalThis.fetch,
  signal?: AbortSignal,
): Promise<T> {
  // Saved snapshots tolerate a short cache; live overview and telemetry always fetch.
  const snapshot =
    browser &&
    /^\/(?:submissions(?:\/[^/?]+)?|experiments|(?:notes|docs\/(?:numerai|numereng))\/(?:tree|content))(?:\?|$)/.test(
      path,
    );
  const epoch = snapshotEpoch;
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  if (snapshot) {
    const cached = readCache(snapshotCache, path);
    if (cached !== undefined) return cached as T;
  }
  const res = await fetchFn(`${BASE}${path}`, signal ? { signal } : undefined);
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${path}`);
  }
  const value: T = await res.json();
  if (snapshot && epoch === snapshotEpoch && !signal?.aborted)
    writeCache(snapshotCache, path, value, 15_000);
  return value;
}

export interface Experiment {
  experiment_id: string;
  name: string;
  status: string;
  preset: string | null;
  hypothesis: string | null;
  created_at: string;
  updated_at: string;
  champion_run_id: string | null;
  runs?: string[];
  run_count?: number;
  tags: string[];
  metadata?: Record<string, unknown>;
}

export interface SubmissionRound {
  neutral_mmc?: number | null;
  neutral_corr?: number | null;
  neutral_bmc?: number | null;
  round?: number | string | null;
  round_number?: number | string | null;
  state?: string | null;
  status?: string | null;
  open_date?: string | null;
  open_time?: string | null;
  close_date?: string | null;
  resolve_date?: string | null;
  mmc20?: number | null;
  corr20?: number | null;
  mmc60?: number | null;
  corr60?: number | null;
  mmc?: number | null;
  corr?: number | null;
  bmc?: number | null;
  fnc?: number | null;
  payout_nmr?: number | null;
  at_risk_nmr?: number | null;
  payout_factor?: number | null;
  corr_multiplier?: number | null;
  mmc_multiplier?: number | null;
  is_estimate?: boolean | null;
  [key: string]: unknown;
}

export interface SubmissionSummary {
  model_name: string;
  model_id?: string | null;
  status?: string | null;
  role?: string | null;
  source: Record<string, unknown>;
  offline_snapshot: Record<string, unknown>;
  latest_live_summary: Record<string, unknown>;
  latest_refresh_at?: string | null;
  round_count: number;
  resolved_round_count: number;
  resolving_round_count: number;
  latest_round?: SubmissionRound | null;
  latest_scored_round?: SubmissionRound | null;
  latest_scores?: Record<string, number | null>;
  pulled_at?: string | null;
  refresh_status?: string | null;
  refresh_source?: string | null;
  latest_resolved_round?: number | null;
  latest_scored_round_number?: number | null;
  uploaded_at?: string | null;
  live_started_at?: string | null;
  live_ended_at?: string | null;
  upload_id?: string | null;
  data_version?: string | null;
  docker_image?: string | null;
  pickle_path?: string | null;
  source_experiment_id?: string | null;
  source_package_id?: string | null;
  source_package_path?: string | null;
  upload_count?: number;
  has_upload_metadata?: boolean;
}

export interface SubmissionUpload {
  upload_id?: string | null;
  live_started_at?: string | null;
  live_ended_at?: string | null;
  [key: string]: unknown;
}

export interface SubmissionItem {
  model_name: string;
  path: string;
  metadata: Record<string, unknown>;
  summary: SubmissionSummary;
  /** Present when the list was requested with `include_rounds=true`. */
  rounds?: SubmissionRound[];
}

export interface SubmissionDetail extends SubmissionItem {
  rounds: SubmissionRound[];
  finance?: {
    stake_nmr: number | null;
    stake_history: { date: string | null; value: number | null }[];
    returns: {
      oneDay: number | null;
      threeMonths: number | null;
      oneYear: number | null;
      allTime: number | null;
    };
    pulled_at: string;
    source: string;
  } | null;
  finance_refresh_warning?: string | null;
}

export interface SubmissionPredictionCorrelations {
  prediction_source?: string | null;
  round?: number | null;
  artifact: string | null;
  source_generated_at: string | null;
  pairs: {
    model_a: string;
    model_b: string;
    eras: number;
    common_rows: number;
    first_era: string;
    last_era: string;
    pearson_mean: number;
    spearman_mean: number;
    current_uploads_match: boolean;
  }[];
}

export interface SubmissionListResponse {
  items: SubmissionItem[];
  total: number;
  root: string;
  generated_at?: string | null;
}

export interface SubmissionCalibrationRow {
  model_name: string;
  model_id?: string | null;
  upload_id?: string | null;
  upload_index?: number | null;
  experiment_id?: string | null;
  package_id?: string | null;
  recipe?: string | null;
  feature_scope?: string | null;
  target?: string | null;
  target_horizon?: string | null;
  family?: string | null;
  round_number?: number | null;
  state?: string | null;
  is_estimate?: boolean | null;
  open_date?: string | null;
  close_date?: string | null;
  resolve_date?: string | null;
  has_live_score?: boolean | null;
  local_bmc200_mean?: number | null;
  local_bmc200_sharpe?: number | null;
  local_bmc200_max_drawdown?: number | null;
  local_bmc_mean?: number | null;
  local_corr_mean?: number | null;
  local_mmc_mean?: number | null;
  local_fnc_mean?: number | null;
  local_metric_source?: string | null;
  live_bmc?: number | null;
  live_bmc_percentile?: number | null;
  live_mmc20?: number | null;
  live_mmc20_percentile?: number | null;
  live_corr20?: number | null;
  live_corr20_percentile?: number | null;
  live_mmc60?: number | null;
  live_mmc60_percentile?: number | null;
  live_corr60?: number | null;
  live_corr60_percentile?: number | null;
  live_season_score?: number | null;
  live_season_score_percentile?: number | null;
  live_started_at?: string | null;
  live_ended_at?: string | null;
  pulled_at?: string | null;
  [key: string]: unknown;
}

export interface SubmissionCalibrationObservation {
  scope: 'all_scored' | 'resolved_only' | string;
  model_name: string;
  model_id?: string | null;
  upload_id?: string | null;
  upload_index?: number | null;
  experiment_id?: string | null;
  package_id?: string | null;
  recipe?: string | null;
  feature_scope?: string | null;
  target?: string | null;
  target_horizon?: string | null;
  family?: string | null;
  live_started_at?: string | null;
  live_ended_at?: string | null;
  first_round_number?: number | null;
  latest_round_number?: number | null;
  first_close_date?: string | null;
  latest_close_date?: string | null;
  round_count?: number | null;
  scored_round_count?: number | null;
  resolved_scored_round_count?: number | null;
  has_live_score?: boolean | null;
  confidence?: string | null;
  local_bmc200_mean?: number | null;
  local_bmc200_sharpe?: number | null;
  local_bmc200_max_drawdown?: number | null;
  local_bmc_mean?: number | null;
  local_corr_mean?: number | null;
  local_mmc_mean?: number | null;
  local_fnc_mean?: number | null;
  local_metric_source?: string | null;
  live_bmc?: number | null;
  live_bmc_mean?: number | null;
  live_mmc20?: number | null;
  live_mmc20_mean?: number | null;
  live_corr20?: number | null;
  live_corr20_mean?: number | null;
  live_mmc60?: number | null;
  live_mmc60_mean?: number | null;
  live_corr60?: number | null;
  live_corr60_mean?: number | null;
  live_season_score?: number | null;
  live_season_score_mean?: number | null;
  local_rank?: number | null;
  live_rank?: number | null;
  rank_delta?: number | null;
  [key: string]: unknown;
}

export interface SubmissionCalibrationResponse {
  observations: SubmissionCalibrationObservation[];
  rows: SubmissionCalibrationRow[];
  total: number;
  row_total?: number;
  root: string;
  rows_path?: string | null;
  observations_path?: string | null;
  report_path?: string | null;
  manifest_path?: string | null;
  report: Record<string, unknown>;
  manifest: Record<string, unknown>;
}

export interface ExperimentOverviewSummary {
  total_experiments: number;
  active_experiments: number;
  completed_experiments: number;
  live_experiments: number;
  live_runs: number;
  queued_runs: number;
  attention_count: number;
}

export interface ExperimentOverviewItem {
  experiment_id: string;
  name: string;
  status: string;
  created_at: string;
  updated_at: string;
  run_count?: number | null;
  tags: string[];
  has_live: boolean;
  live_run_count: number;
  attention_state: 'failed' | 'stale' | 'canceled' | 'none' | string;
  latest_activity_at: string | null;
  source_kind?: 'local' | 'ssh' | string;
  source_id?: string;
  source_label?: string;
  detail_href?: string | null;
}

export interface LiveRunOverview {
  run_id: string;
  experiment_id?: string | null;
  experiment_name?: string | null;
  job_id: string | null;
  config_id: string | null;
  config_label: string;
  status: string;
  current_stage: string | null;
  progress_percent: number | null;
  progress_mode?: 'exact' | 'estimated' | 'indeterminate' | string;
  progress_label: string | null;
  updated_at: string | null;
  terminal_reason: string | null;
  source_kind?: 'local' | 'ssh' | string;
  source_id?: string;
  source_label?: string;
  backend?: string | null;
  provider_run_id?: string | null;
  detail_href?: string | null;
}

export interface LiveExperimentOverview {
  experiment_id: string;
  name: string;
  status: string;
  tags: string[];
  live_run_count: number;
  queued_run_count: number;
  attention_state: 'failed' | 'stale' | 'canceled' | 'none' | string;
  latest_activity_at: string | null;
  aggregate_progress_percent: number | null;
  runs: LiveRunOverview[];
  source_kind?: 'local' | 'ssh' | string;
  source_id?: string;
  source_label?: string;
  detail_href?: string | null;
}

export interface RecentExperimentActivityItem {
  experiment_id: string;
  experiment_name: string;
  run_id: string | null;
  job_id: string | null;
  config_id: string | null;
  config_label: string;
  status: string;
  current_stage: string | null;
  progress_percent: number | null;
  progress_mode?: 'exact' | 'estimated' | 'indeterminate' | string;
  progress_label: string | null;
  updated_at: string | null;
  finished_at: string | null;
  terminal_reason: string | null;
  source_kind?: 'local' | 'ssh' | string;
  source_id?: string;
  source_label?: string;
  backend?: string | null;
  provider_run_id?: string | null;
}

export interface ExperimentOverviewResponse {
  /** False when the initial local snapshot already covers every configured source. */
  remote_sources_pending?: boolean;
  generated_at?: string | null;
  summary: ExperimentOverviewSummary;
  experiments: ExperimentOverviewItem[];
  live_experiments: LiveExperimentOverview[];
  recent_activity: RecentExperimentActivityItem[];
  sources?: Array<{
    kind: string;
    id: string;
    label: string;
    host?: string | null;
    store_root?: string;
    state?: string;
    bootstrap_status?: 'ready' | 'degraded' | string;
    last_bootstrap_at?: string | null;
    last_bootstrap_error?: string | null;
  }>;
}

export interface ExperimentBenchmarks {
  items: Array<{
    run: ExperimentRun;
    label: string;
    color: string;
    experiment_name: string | null;
  }>;
  pinned_at: string | null;
  reason: string | null;
  selection_mode?: 'automatic';
  eligible_runs?: number;
}

export interface ExperimentRun {
  fnc_feature_count?: number | null;
  evaluation_profile?: string | null;
  evaluation_partition?: string | null;
  data_version?: string | null;
  scoring_contract?: string | null;
  run_id: string;
  experiment_id: string;
  status: string;
  is_champion: boolean;
  metrics: Record<string, number>;
  created_at: string;
  run_name?: string | null;
  model_type?: string | null;
  seed?: number | null;
  target?: string | null;
  target_train?: string | null;
  target_payout?: string | null;
  target_col?: string | null;
  feature_set?: string | null;
}

/** One run from `/api/runs`, the workspace-wide run index. */
export interface WorkspaceRun extends ExperimentRun {
  experiment_name?: string | null;
  config_label?: string | null;
}

export interface EvalPartitionInfo {
  start_era?: string;
  end_era?: string;
  n_dates?: number;
  max_era?: string;
  [key: string]: unknown;
}

export interface EvalStage1Summary {
  trial_id: string | null;
  experiment_ledger_id: string | null;
  candidate_name: string | null;
  control_name: string | null;
  dev_mean_bp: number | null;
  dev_recent_156w_bp: number | null;
  dsr: number | null;
  mean_neutral_churn: number | null;
  passed_stage1: boolean;
  class_b_eligible: boolean;
  timestamp_utc: string | null;
}

export interface EvalSummaryResponse {
  available: boolean;
  schema_version: string;
  cycle_id: string;
  lockbox_budget_k: number;
  lockbox_used: number;
  dev_anchor_experiment_id: string | null;
  dev_partition: EvalPartitionInfo | null;
  lockbox_partition: EvalPartitionInfo | null;
  lockbox_entries: Array<Record<string, unknown>>;
  stage1_primary_count: number;
  stage1_total_count: number;
  stage1_by_experiment: Record<string, EvalStage1Summary>;
}

export interface ExperimentRoundResult {
  result_id: string;
  comparison_group?: string;
  run_id: string;
  name: string;
  round_index: number | null;
  created_at: string;
  metrics: Record<string, number>;
  model_type?: string | null;
  target?: string | null;
  target_train?: string | null;
  target_payout?: string | null;
  feature_set?: string | null;
  source_file?: string | null;
}

export interface ResearchEntry {
  sequence: number;
  round: number;
  round_label: string;
  action: string;
  status: string;
  config: string | null;
  parent_config: string | null;
  run_id: string | null;
  seed: number | null;
  metric: number | null;
  llm: string | null;
  learning: string | null;
  error: string | null;
  changes: Array<Record<string, unknown>>;
  created_at: string | null;
  completed_at: string | null;
  wall_seconds: number | null;
}

interface ResearchCandidate {
  config: string | null;
  run_id: string | null;
  metric: number | null;
  unavailable: boolean;
}

export interface ExperimentResearch {
  holdout_plan?: {
    holdout_n_eras: number;
    era_gap: number;
    frozen: boolean;
    sealed: boolean;
  } | null;
  experiment_id: string;
  source: string;
  sources: Array<{ id: string; label: string; kind: 'current' | 'snapshot' }>;
  artifact_root: string;
  available: boolean;
  budget_rounds: number | null;
  primary_metric: string | null;
  payout_target: string | null;
  state: {
    status: string;
    consumed_rounds: number | null;
    total_rounds_completed: number | null;
    stop_reason: string | null;
    last_checkpoint: string | null;
    last_heartbeat: string | null;
    updated_at: string | null;
    last_error: string | null;
    finish_resolved: boolean;
    champion: ResearchCandidate | null;
    recommendation: ResearchCandidate | null;
    pending_round: {
      round_number: number;
      round_label: string;
      action: string;
      reserved_at: string | null;
    } | null;
  } | null;
  entries: ResearchEntry[];
  holdout: {
    enabled: boolean;
    sealed: boolean;
    primary_metric: string | null;
    holdout_primary_mean: number | null;
    holdout_n_eras: number | null;
    holdout_eras: string[];
    run_ids: string[];
    recipe_key: string | null;
  } | null;
  documents: string[];
  warnings: string[];
}

export interface RunManifest {
  run_id?: string;
  status?: string;
  model_type?: string;
  model?:
    | string
    | {
        type?: string;
        [key: string]: unknown;
      }
    | null;
  target?: string;
  data?: {
    target_train?: string;
    target_payout?: string;
    target_col?: string;
    feature_set?: string;
    [key: string]: unknown;
  } | null;
  created_at?: string;
  [key: string]: unknown;
}

export interface RunEvent {
  id: number;
  run_id: string | null;
  event_id: string | null;
  event_type: string;
  created_at: string;
  payload: Record<string, unknown>;
}

export interface ResourceSample {
  id: number;
  run_id: string | null;
  cpu: number | null;
  ram: number | null;
  gpu: number | null;
  created_at: string;
}

export interface PerEraRow {
  [key: string]: string | number;
}

export interface ScoringSeriesRow {
  run_id?: string;
  config_hash?: string;
  seed?: number | null;
  target_col?: string | null;
  payout_target_col?: string | null;
  prediction_col?: string | null;
  era: string | number;
  metric_key: string;
  series_type: 'per_era' | 'cumulative';
  value: number | null;
}

export interface FoldSnapshotRow {
  [key: string]: string | number | null;
}

export interface ScoringDashboardMeta {
  benchmark_column?: string | null;
  scoring_contract?: string;
  target_col?: string | null;
  payout_target_col?: string | null;
  available_metric_keys: string[];
  source: 'canonical' | 'legacy_fallback';
  omissions: Record<string, unknown>;
}

export interface ScoringDashboard {
  series: ScoringSeriesRow[];
  fold_snapshots: FoldSnapshotRow[] | null;
  summary: Record<string, unknown> | null;
  feature_summary: Record<string, unknown> | null;
  meta: ScoringDashboardMeta;
}

export interface ScoringSeriesBatchResponse {
  series: Record<string, Record<string, [string, number][]>>;
}

export interface DiagnosticsSourceItem {
  path?: string | null;
  exists?: boolean | null;
  sha256?: string | null;
  size_bytes?: number | null;
}

export interface DiagnosticsSources {
  columns?: Record<string, unknown> | null;
  joins?: Record<string, unknown> | null;
  sources?: Record<string, DiagnosticsSourceItem> | null;
  score_provenance_path?: string | null;
}

export interface RunBundle {
  metrics?: Record<string, number> | null;
  manifest?: RunManifest | null;
  scoring_dashboard?: ScoringDashboard | null;
  trials?: Record<string, unknown>[] | null;
  best_params?: Record<string, unknown> | null;
  resolved_config?: { yaml: string } | null;
  events?: RunEvent[] | null;
  resources?: ResourceSample[] | null;
  diagnostics_sources?: DiagnosticsSources | null;
}

export type RunBundleSection =
  | 'manifest'
  | 'metrics'
  | 'scoring_dashboard'
  | 'events'
  | 'resources'
  | 'resolved_config'
  | 'trials'
  | 'best_params'
  | 'diagnostics_sources';

export interface ExperimentConfigSummary {
  data_version?: string | null;
  run_id?: string | null;
  backend?: string | null;
  tier?: string | null;
  model_type?: string | null;
  target?: string | null;
  target_payout?: string | null;
  feature_set?: string | null;
  stages?: string[] | null;
}

export interface ExperimentConfig {
  config_id: string;
  relative_path: string;
  abs_path: string;
  sha256: string;
  mtime: string;
  summary: ExperimentConfigSummary;
  is_runnable?: boolean;
  runnable_reason?: string | null;
}

export interface DocResponse {
  content: string;
  exists: boolean;
  missing_reason?: 'docs_not_downloaded' | 'document_not_found' | string;
}

export interface ConfigListResponse {
  experiment_id: string;
  items: ExperimentConfig[];
  total: number;
}

export interface GlobalConfig {
  config_id: string;
  relative_path: string;
  experiment_id: string;
  sha256: string;
  mtime: string;
  summary: ExperimentConfigSummary;
  linked_run_id: string | null;
  linked_metrics: {
    bmc_last_200_eras_mean?: number | null;
    bmc_mean?: number | null;
    corr_sharpe?: number | null;
    corr_mean?: number | null;
    mmc_mean?: number | null;
  } | null;
}

export interface GlobalConfigListResponse {
  items: GlobalConfig[];
  total: number;
}

export interface ConfigCompareItem {
  config_id: string;
  yaml: string;
}

export interface ConfigCompareResponse {
  configs: ConfigCompareItem[];
}

export interface RunJob {
  job_id: string;
  batch_id: string;
  experiment_id: string | null;
  logical_run_id?: string | null;
  operation_type?: string | null;
  attempt_no?: number | null;
  attempt_id?: string | null;
  config_id: string;
  config_source: string;
  config_path: string;
  config_sha256: string;
  request: Record<string, unknown> | null;
  job_type: string;
  status: string;
  queue_name: string;
  priority: number;
  created_at: string;
  queued_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
  worker_id: string | null;
  pid: number | null;
  exit_code: number | null;
  signal: number | null;
  backend: string | null;
  tier: string | null;
  budget: number | null;
  timeout_seconds: number | null;
  canonical_run_id: string | null;
  external_run_id: string | null;
  run_dir: string | null;
  cancel_requested: number;
  error: Record<string, unknown> | null;
  queue_position: number | null;
}

export interface RunLifecycle {
  run_id: string;
  run_hash: string;
  config_hash: string;
  job_id: string;
  logical_run_id: string;
  attempt_id: string;
  attempt_no: number;
  source: string;
  operation_type: string;
  job_type: string;
  status:
    | 'queued'
    | 'starting'
    | 'running'
    | 'completed'
    | 'failed'
    | 'canceled'
    | 'stale'
    | string;
  experiment_id: string | null;
  config_id: string;
  config_source: string;
  config_path: string;
  config_sha256: string;
  run_dir: string;
  runtime_path: string;
  backend: string | null;
  worker_id: string | null;
  pid: number | null;
  host: string | null;
  current_stage: string | null;
  completed_stages: string[];
  progress_percent: number | null;
  progress_label: string | null;
  progress_current: number | null;
  progress_total: number | null;
  cancel_requested: boolean;
  cancel_requested_at: string | null;
  created_at: string;
  queued_at: string | null;
  started_at: string | null;
  last_heartbeat_at: string | null;
  updated_at: string;
  finished_at: string | null;
  terminal_reason: string | null;
  terminal_detail: Record<string, unknown>;
  latest_metrics: Record<string, unknown>;
  latest_sample: Record<string, unknown>;
  reconciled: boolean;
}

export interface RunJobListResponse {
  items: RunJob[];
  total: number;
}

export interface RunJobBatchResponse {
  batch_id: string;
  items: RunJob[];
  total: number;
}

export interface RunJobEvent {
  id: number;
  job_id: string;
  sequence: number;
  event_type: string;
  source: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface RunJobLog {
  id: number;
  job_id: string;
  line_no: number;
  stream: 'stdout' | 'stderr' | string;
  line: string;
  created_at: string;
}

export interface RunJobSample {
  id: number;
  job_id: string;
  process_cpu_percent: number | null;
  process_rss_gb: number | null;
  host_cpu_percent: number | null;
  host_ram_available_gb: number | null;
  host_ram_used_gb: number | null;
  host_gpu_percent: number | null;
  host_gpu_mem_used_gb: number | null;
  scope:
    | 'launcher_process_tree'
    | 'launcher_wrapper_only'
    | 'launcher_host_only'
    | 'unavailable'
    | string;
  status: 'ok' | 'partial' | 'unavailable' | string;
  cpu_percent: number | null;
  rss_gb: number | null;
  ram_available_gb: number | null;
  gpu_percent: number | null;
  gpu_mem_gb: number | null;
  created_at: string;
}

export interface RunpodPod {
  pod_id: string;
  name: string;
  status: string;
  gpu_type: string;
  gpu_count: number;
  cost_per_hour: number;
  created_at: string | null;
  volume_id: string | null;
  datacenter_id: string | null;
  ssh_command: string | null;
}

export interface RunpodPodListResponse {
  items: RunpodPod[];
  total: number;
  error?: string | null;
}

// ── HPO Study types ────────────────────────────────────────────────────

export interface HpoStudy {
  study_id: string;
  study_name?: string;
  direction?: 'maximize' | 'minimize';
  completed_trials?: number;
  experiment_id: string | null;
  name: string;
  mode: string | null;
  preset: string | null;
  n_trials: number | null;
  n_completed: number | null;
  status: string | null;
  best_trial_number: number | null;
  best_value: number | null;
  best_run_id: string | null;
  storage_path: string | null;
  config: Record<string, unknown> | null;
  created_at: string | null;
  updated_at: string | null;
}

export interface HpoStudyListResponse {
  items: HpoStudy[];
  total: number;
}

export interface HpoTrial {
  [key: string]: unknown;
}

// ── Ensemble types ─────────────────────────────────────────────────────

export interface EnsembleComponent {
  ensemble_id: string;
  run_id: string;
  weight: number | null;
  rank: number | null;
}

export interface Ensemble {
  ensemble_id: string;
  experiment_id: string | null;
  name: string;
  method: string | null;
  status: string | null;
  artifacts_path: string | null;
  config: Record<string, unknown> | null;
  created_at: string | null;
  components?: EnsembleComponent[];
  metrics?: Record<string, number | null>;
}

export interface EnsembleListResponse {
  items: Ensemble[];
  total: number;
}

export interface CorrelationMatrix {
  labels: string[];
  matrix: (number | null)[][];
}

export type EnsembleArtifactRow = Record<string, string | number | boolean | null>;

export interface EnsembleArtifacts {
  weights: EnsembleArtifactRow[] | null;
  component_metrics: EnsembleArtifactRow[] | null;
  era_metrics: EnsembleArtifactRow[] | null;
  regime_metrics: EnsembleArtifactRow[] | null;
  lineage: Record<string, unknown> | null;
  bootstrap_metrics: Record<string, unknown> | null;
  heavy_component_predictions_available: boolean;
  available_files: string[];
}

// ── Numerai docs types ─────────────────────────────────────────────

export interface NumeraiDocNode {
  title: string;
  path: string | null;
  children?: NumeraiDocNode[];
}

export interface NumeraiDocTree {
  sections: Array<{ heading: string; items: NumeraiDocNode[] }>;
  current_path?: string | null;
}

export interface SystemCapabilities {
  read_only: boolean;
  write_controls: boolean;
}

// --------------------------------------------------------------------------- //
// Short-lived run caches
// --------------------------------------------------------------------------- //

type CacheEntry<T> = { value: T; expiresAt: number };
const bundleCache = new Map<string, CacheEntry<RunBundle>>();
const immutableRunSectionCache = new Map<string, CacheEntry<unknown>>();
const snapshotCache = new Map<string, CacheEntry<unknown>>();
let snapshotEpoch = 0;
const CACHE_LIMIT = 32;
const CACHE_TTL_MS = 30_000;

function readCache<T>(cache: Map<string, CacheEntry<T>>, key: string): T | undefined {
  const entry = cache.get(key);
  if (!entry) return undefined;
  if (entry.expiresAt <= Date.now()) {
    cache.delete(key);
    return undefined;
  }
  cache.delete(key);
  cache.set(key, entry);
  return entry.value;
}

function writeCache<T>(
  cache: Map<string, CacheEntry<T>>,
  key: string,
  value: T,
  ttlMs = CACHE_TTL_MS,
): void {
  // Merging a fresh section must not extend the lifetime of older sections.
  const expiresAt = cache.get(key)?.expiresAt ?? Date.now() + ttlMs;
  cache.delete(key);
  cache.set(key, { value, expiresAt });
  if (cache.size > CACHE_LIMIT) {
    const oldest = cache.keys().next().value;
    if (oldest !== undefined) cache.delete(oldest);
  }
}

export function clearSnapshotCache(): void {
  snapshotEpoch++;
  snapshotCache.clear();
}

const RUN_BUNDLE_SECTIONS: RunBundleSection[] = [
  'manifest',
  'metrics',
  'scoring_dashboard',
  'events',
  'resources',
  'resolved_config',
  'trials',
  'best_params',
  'diagnostics_sources',
];

function cachedKey(section: string, runId: string, source?: SourceContext): string {
  const normalized = normalizedSource(source);
  return `${section}:${normalized.source_kind}:${normalized.source_id}:${runId}`;
}

function cachedGet<T>(
  section: string,
  runId: string,
  path: string,
  fetchFn: FetchFn,
  signal?: AbortSignal,
  source?: SourceContext,
): Promise<T> {
  const key = cachedKey(section, runId, source);
  const cached = readCache(immutableRunSectionCache, key) as T | undefined;
  if (cached !== undefined) {
    return Promise.resolve(cached);
  }
  return get<T>(path, fetchFn, signal).then((data) => {
    writeCache(immutableRunSectionCache, key, data);
    return data;
  });
}

// --------------------------------------------------------------------------- //
// API client
// --------------------------------------------------------------------------- //

// --------------------------------------------------------------------------- //
// Shared allocation replay contracts
// --------------------------------------------------------------------------- //
export type AllocatorInfo = { name: string; label: string; kind: string };
export type AllocationRequest = {
  models: string[];
  allocator: string;
  metric: string;
  regime: string;
  upload: string;
  lookback: number;
  period: string;
  initial_capital: number;
  round_budget: number;
  parameters: Record<string, unknown>;
  comparison_allocator?: string | null;
  comparison_parameters?: Record<string, unknown>;
};
export type ReplayPoint = {
  round: number;
  week: string;
  equal: number;
  strategy: number;
  equalTotal: number;
  strategyTotal: number;
};
export type AllocationReplay = {
  allocator?: string;
  comparison?: Omit<AllocationReplay, 'undated' | 'input_sha256' | 'comparison'>;
  points: ReplayPoint[];
  weeks: {
    week: string;
    weights: { name: string; signal: number; equal: number; strategy: number }[];
    turnover: number | null;
    evaluated: number;
    skipped: number;
  }[];
  equalTotal: number;
  strategyTotal: number;
  skipped: number;
  undated: number;
  as_of: string;
  allocator_sha256: string;
  input_sha256: string;
  capital: {
    equal: { idle: number; locked: number; positions: number };
    strategy: { idle: number; locked: number; positions: number };
  };
};

export function createApi(fetchImpl: FetchFn = globalThis.fetch, signal?: AbortSignal) {
  const fetchFn: FetchFn = signal
    ? (input, init) => fetchImpl(input, { ...init, signal: init?.signal ?? signal })
    : fetchImpl;
  const query = (params: Record<string, string | number | boolean | undefined | null>) => {
    const values = Object.entries(params).filter(
      ([, value]) => value !== undefined && value !== null,
    );
    if (values.length === 0) return '';
    return `?${new URLSearchParams(values.map(([key, value]) => [key, String(value)])).toString()}`;
  };

  return {
    listConfigs: (params?: {
      q?: string;
      experiment_id?: string;
      model_type?: string;
      target?: string;
      limit?: number;
      offset?: number;
    }) =>
      get<GlobalConfigListResponse>(
        `/configs${query({
          q: params?.q,
          experiment_id: params?.experiment_id,
          model_type: params?.model_type,
          target: params?.target,
          limit: params?.limit,
          offset: params?.offset,
        })}`,
        fetchFn,
      ),
    compareConfigs: (configIds: string[]) =>
      get<ConfigCompareResponse>(
        `/configs/compare${query({ config_ids: configIds.join(',') })}`,
        fetchFn,
      ),
    listExperiments: () => get<Experiment[]>('/experiments', fetchFn),
    listSubmissions: () => get<SubmissionListResponse>('/submissions', fetchFn),
    getSubmissionCalibration: () =>
      get<SubmissionCalibrationResponse>('/submissions/calibration', fetchFn),
    listAllocators: () =>
      get<{ allocators: AllocatorInfo[] }>('/submissions/allocators', fetchFn, signal),
    getAllocationReplay: async (request: AllocationRequest): Promise<AllocationReplay> => {
      const response = await fetchFn(`${BASE}/submissions/allocation-replay`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal,
        body: JSON.stringify(request),
      });
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(
          typeof error?.detail === 'string'
            ? error.detail
            : `Replay request failed (${response.status})`,
        );
      }
      return response.json();
    },
    getSubmissionCorrelations: () =>
      get<SubmissionPredictionCorrelations>('/submissions/correlations', fetchFn, signal),
    getSubmission: (modelName: string) =>
      get<SubmissionDetail>(`/submissions/${encodeURIComponent(modelName)}`, fetchFn, signal),
    getExperimentsOverview: (params?: { include_remote?: boolean }) =>
      get<ExperimentOverviewResponse>(
        `/experiments/overview${query({ include_remote: params?.include_remote })}`,
        fetchFn,
      ),
    getExperiment: (id: string, source?: SourceContext) =>
      get<Experiment>(`/experiments/${id}${query(sourceQueryParams(source))}`, fetchFn),
    getExperimentConfigs: (
      id: string,
      params?: { q?: string; limit?: number; offset?: number } & SourceContext,
    ) =>
      get<ConfigListResponse>(
        `/experiments/${id}/configs${query({
          q: params?.q,
          limit: params?.limit,
          offset: params?.offset,
          ...sourceQueryParams(params),
        })}`,
        fetchFn,
      ),
    listAllRuns: (scoringContract?: string) =>
      get<WorkspaceRun[]>(`/runs${query({ scoring_contract: scoringContract })}`, fetchFn, signal),
    getExperimentRuns: (id: string, source?: SourceContext) =>
      get<ExperimentRun[]>(`/experiments/${id}/runs${query(sourceQueryParams(source))}`, fetchFn),
    getExperimentBenchmarks: (
      id: string,
      signal?: AbortSignal,
      source?: SourceContext,
      comparisonGroup?: string,
    ) =>
      get<ExperimentBenchmarks>(
        `/experiments/${id}/benchmarks${query({ ...sourceQueryParams(source), comparison_group: comparisonGroup })}`,
        (input, init) => fetchFn(input, { ...init, cache: 'no-cache' }),
        signal,
      ),
    getExperimentResearch: (id: string, researchSource = 'current', source?: SourceContext) =>
      get<ExperimentResearch>(
        `/experiments/${id}/research${query({ ...sourceQueryParams(source), source: researchSource })}`,
        fetchFn,
      ),
    getExperimentResearchDocument: (
      id: string,
      document: string,
      researchSource = 'current',
      source?: SourceContext,
    ) =>
      get<{ content: string; exists: boolean }>(
        `/experiments/${id}/research/document${query({ ...sourceQueryParams(source), source: researchSource, document })}`,
        fetchFn,
      ),
    getExperimentRoundResults: (id: string, source?: SourceContext) =>
      get<ExperimentRoundResult[]>(
        `/experiments/${id}/round-results${query(sourceQueryParams(source))}`,
        fetchFn,
      ),
    getRunManifest: (runId: string, signal?: AbortSignal, source?: SourceContext) =>
      cachedGet<RunManifest>(
        'manifest',
        runId,
        `/runs/${runId}/manifest${query(sourceQueryParams(source))}`,
        fetchFn,
        signal,
        source,
      ),
    getRunMetrics: (runId: string, signal?: AbortSignal, source?: SourceContext) =>
      cachedGet<Record<string, number>>(
        'metrics',
        runId,
        `/runs/${runId}/metrics${query(sourceQueryParams(source))}`,
        fetchFn,
        signal,
        source,
      ),
    getRunScoringDashboard: (
      runId: string,
      signal?: AbortSignal,
      source?: SourceContext,
      revision?: string,
    ) => {
      const path = `/runs/${runId}/scoring-dashboard${query(sourceQueryParams(source))}`;
      const request: FetchFn =
        revision === undefined
          ? fetchFn
          : (input, init) => fetchFn(input, { ...init, cache: 'no-cache' });
      return cachedGet<ScoringDashboard>(
        `scoring-dashboard:${revision ?? ''}`,
        runId,
        path,
        request,
        signal,
        source,
      );
    },
    getRunsScoringSeries: async (
      runIds: string[],
      metricKeys?: string[],
      signal?: AbortSignal,
      source?: SourceContext,
    ): Promise<ScoringSeriesBatchResponse> => {
      const response = await fetchFn(
        `${BASE}/runs/scoring-series${query(sourceQueryParams(source))}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal,
          body: JSON.stringify({ run_ids: runIds, metric_keys: metricKeys ?? null }),
        },
      );
      if (!response.ok) {
        throw new Error(`Batch scoring series request failed (${response.status})`);
      }
      return response.json();
    },
    getTrials: (runId: string, signal?: AbortSignal, source?: SourceContext) =>
      cachedGet<Record<string, unknown>[]>(
        'trials',
        runId,
        `/runs/${runId}/trials${query(sourceQueryParams(source))}`,
        fetchFn,
        signal,
        source,
      ),
    getBestParams: (runId: string, signal?: AbortSignal, source?: SourceContext) =>
      cachedGet<Record<string, unknown>>(
        'best-params',
        runId,
        `/runs/${runId}/best-params${query(sourceQueryParams(source))}`,
        fetchFn,
        signal,
        source,
      ),
    getResolvedConfig: (runId: string, signal?: AbortSignal, source?: SourceContext) =>
      cachedGet<{ yaml: string }>(
        'config',
        runId,
        `/runs/${runId}/config${query(sourceQueryParams(source))}`,
        fetchFn,
        signal,
        source,
      ),
    getRunDiagnosticsSources: (runId: string, signal?: AbortSignal, source?: SourceContext) =>
      cachedGet<DiagnosticsSources>(
        'diagnostics-sources',
        runId,
        `/runs/${runId}/diagnostics-sources${query(sourceQueryParams(source))}`,
        fetchFn,
        signal,
        source,
      ),
    getRunEvents: (runId: string, limit = 50, signal?: AbortSignal, source?: SourceContext) =>
      get<RunEvent[]>(
        `/runs/${runId}/events${query({ limit, ...sourceQueryParams(source) })}`,
        fetchFn,
        signal,
      ),
    getRunResources: (runId: string, limit = 50, signal?: AbortSignal, source?: SourceContext) =>
      get<ResourceSample[]>(
        `/runs/${runId}/resources${query({ limit, ...sourceQueryParams(source) })}`,
        fetchFn,
        signal,
      ),
    listRunJobs: (
      params?: {
        experiment_id?: string;
        status?: string;
        limit?: number;
        offset?: number;
        include_attempts?: boolean;
      } & SourceContext,
    ) =>
      get<RunJobListResponse>(
        `/run-jobs${query({
          experiment_id: params?.experiment_id,
          status: params?.status,
          limit: params?.limit,
          offset: params?.offset,
          include_attempts: params?.include_attempts,
          ...sourceQueryParams(params),
        })}`,
        fetchFn,
      ),
    getRunLifecycle: (runId: string, source?: SourceContext) =>
      get<RunLifecycle>(`/runs/${runId}/lifecycle${query(sourceQueryParams(source))}`, fetchFn),
    listRunpodPods: () => get<RunpodPodListResponse>('/runpod/pods', fetchFn),
    getRunJob: (jobId: string, source?: SourceContext) =>
      get<RunJob>(`/run-jobs/${jobId}${query(sourceQueryParams(source))}`, fetchFn),
    getRunJobBatch: (batchId: string) =>
      get<RunJobBatchResponse>(`/run-jobs/batches/${batchId}`, fetchFn),
    getRunJobEvents: (
      jobId: string,
      params?: { after_id?: number; limit?: number } & SourceContext,
    ) =>
      get<RunJobEvent[]>(
        `/run-jobs/${jobId}/events${query({
          after_id: params?.after_id,
          limit: params?.limit,
          ...sourceQueryParams(params),
        })}`,
        fetchFn,
      ),
    getRunJobLogs: (
      jobId: string,
      params?: {
        after_id?: number;
        limit?: number;
        stream?: 'all' | 'stdout' | 'stderr';
      } & SourceContext,
    ) =>
      get<RunJobLog[]>(
        `/run-jobs/${jobId}/logs${query({
          after_id: params?.after_id,
          limit: params?.limit,
          stream: params?.stream,
          ...sourceQueryParams(params),
        })}`,
        fetchFn,
      ),
    getRunJobSamples: (
      jobId: string,
      params?: { after_id?: number; limit?: number } & SourceContext,
    ) =>
      get<RunJobSample[]>(
        `/run-jobs/${jobId}/samples${query({
          after_id: params?.after_id,
          limit: params?.limit,
          ...sourceQueryParams(params),
        })}`,
        fetchFn,
      ),
    runJobStreamUrl: (
      jobId: string,
      params?: {
        after_event_id?: number;
        after_log_id?: number;
        after_sample_id?: number;
      } & SourceContext,
    ) =>
      `${BASE}/run-jobs/${jobId}/stream${query({
        after_event_id: params?.after_event_id,
        after_log_id: params?.after_log_id,
        after_sample_id: params?.after_sample_id,
        ...sourceQueryParams(params),
      })}`,
    getRunBundle: (
      runId: string,
      params?: { sections?: RunBundleSection[]; signal?: AbortSignal } & SourceContext,
    ): Promise<RunBundle> => {
      const key = cachedKey('bundle', runId, params);
      const cached = readCache(bundleCache, key);
      const requestedSections = params?.sections?.length
        ? Array.from(new Set(params.sections))
        : RUN_BUNDLE_SECTIONS;
      if (
        cached &&
        requestedSections.every(
          (section) => section !== 'events' && section !== 'resources' && cached[section] != null,
        )
      ) {
        return Promise.resolve(cached);
      }
      return get<RunBundle>(
        `/runs/${runId}/bundle${query({
          sections: params?.sections?.length ? requestedSections.join(',') : undefined,
          ...sourceQueryParams(params),
        })}`,
        fetchFn,
        params?.signal,
      ).then((data) => {
        // Other tabs can finish while this request is pending.
        const next = { ...(readCache(bundleCache, key) ?? {}), ...data };
        writeCache(bundleCache, key, next);
        return next;
      });
    },
    getSystemCapabilities: () => get<SystemCapabilities>('/system/capabilities', fetchFn),
    getExperimentDoc: (id: string, filename: string, source?: SourceContext) =>
      get<DocResponse>(
        `/experiments/${id}/docs/${filename}${query(sourceQueryParams(source))}`,
        fetchFn,
      ),
    getRunDoc: (runId: string, filename: string, source?: SourceContext) =>
      get<DocResponse>(
        `/runs/${runId}/docs/${filename}${query(sourceQueryParams(source))}`,
        fetchFn,
      ),

    // ── HPO Studies ────────────────────────────────────────────────
    listStudies: (params?: {
      experiment_id?: string;
      status?: string;
      limit?: number;
      offset?: number;
    }) =>
      get<HpoStudyListResponse>(
        `/studies${query({ experiment_id: params?.experiment_id, status: params?.status, limit: params?.limit, offset: params?.offset })}`,
        fetchFn,
      ),
    getStudy: (studyId: string, source?: SourceContext) =>
      get<HpoStudy>(`/studies/${studyId}${query(sourceQueryParams(source))}`, fetchFn),
    getStudyTrials: (studyId: string, source?: SourceContext) =>
      get<HpoTrial[]>(`/studies/${studyId}/trials${query(sourceQueryParams(source))}`, fetchFn),
    getExperimentStudies: (experimentId: string, source?: SourceContext) =>
      get<HpoStudy[]>(
        `/experiments/${experimentId}/studies${query(sourceQueryParams(source))}`,
        fetchFn,
      ),

    // ── Ensembles ──────────────────────────────────────────────────
    listEnsembles: (params?: { experiment_id?: string; limit?: number; offset?: number }) =>
      get<EnsembleListResponse>(
        `/ensembles${query({ experiment_id: params?.experiment_id, limit: params?.limit, offset: params?.offset })}`,
        fetchFn,
      ),
    getEnsemble: (ensembleId: string, source?: SourceContext) =>
      get<Ensemble>(`/ensembles/${ensembleId}${query(sourceQueryParams(source))}`, fetchFn),
    getEnsembleCorrelations: (ensembleId: string, source?: SourceContext) =>
      get<CorrelationMatrix>(
        `/ensembles/${ensembleId}/correlations${query(sourceQueryParams(source))}`,
        fetchFn,
      ),
    getEnsembleArtifacts: (ensembleId: string, source?: SourceContext) =>
      get<EnsembleArtifacts>(
        `/ensembles/${ensembleId}/artifacts${query(sourceQueryParams(source))}`,
        fetchFn,
      ),
    getExperimentEnsembles: (experimentId: string, source?: SourceContext) =>
      get<Ensemble[]>(
        `/experiments/${experimentId}/ensembles${query(sourceQueryParams(source))}`,
        fetchFn,
      ),

    // ── Numerai docs ──────────────────────────────────────────────
    getNumeraiDocTree: () => get<NumeraiDocTree>('/docs/numerai/tree', fetchFn),
    getNumeraiDocContent: (path: string) =>
      get<DocResponse>(`/docs/numerai/content?path=${encodeURIComponent(path)}`, fetchFn),

    // ── Numereng docs ─────────────────────────────────────────────
    getNumerengDocTree: () => get<NumeraiDocTree>('/docs/numereng/tree', fetchFn),
    getNumerengDocContent: (path: string) =>
      get<DocResponse>(`/docs/numereng/content?path=${encodeURIComponent(path)}`, fetchFn),

    // ── Notes ─────────────────────────────────────────────────────
    getNotesTree: () => get<NumeraiDocTree>('/notes/tree', fetchFn),
    getNotesContent: (path: string) =>
      get<DocResponse>(`/notes/content?path=${encodeURIComponent(path)}`, fetchFn),

    // ── Unity Eval v2 ─────────────────────────────────────────────
    getEvalSummary: () => get<EvalSummaryResponse>('/eval/summary', fetchFn, signal),
  };
}

/** Default client for use in components (browser-side) */
export const api = createApi();
