import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import type * as React from 'react';
import './ExperimentWorkspace.css';
import { Button, Input } from 'numereng-ui';
import { Fragment, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { AppLink, useGoto, usePage } from '$lib/react/navigation';
import {
  AsyncContent,
  KeyedContent,
  parseStyle,
  renderSlot,
  untrack,
  useElementRef,
  WindowEvents,
} from '$lib/react/view';
import { experimentsHomeHref } from '../homeLocation';

// Keep the selected workspace tab when switching experiments in this session.
type PageTab = 'analysis' | 'research' | 'progress' | 'runops';
let lastPageTab: PageTab = 'analysis';

import {
  api,
  type ConfigListResponse,
  createApi,
  type Ensemble,
  type Experiment,
  type ExperimentConfig,
  type ExperimentRoundResult,
  type ExperimentRun,
  type HpoStudy,
  type RunJob,
  type RunJobEvent,
  type RunJobListResponse,
  type RunJobLog,
  type RunJobSample,
  type RunLifecycle,
  type SystemCapabilities,
} from '$lib/api/client';
import MetricComparisonChart from '$lib/components/charts/MetricComparisonChart';
import ParetoChart from '$lib/components/charts/ParetoChart';
import UnityAnalysis from '$lib/components/charts/UnityAnalysis';
import ExperimentLiveRuns from '$lib/components/ui/ExperimentLiveRuns';
import LoadError from '$lib/components/ui/LoadError';
import LoadingState from '$lib/components/ui/LoadingState';
import MarkdownDoc from '$lib/components/ui/MarkdownDoc';
import Select, { type SelectOption } from '$lib/components/ui/Select';
import type { ExperimentDocContext } from '$lib/markdown/experiment';
import {
  DASHBOARD_KEY_METRICS,
  metricDescription,
  metricNumber,
  metricShortLabel,
  RUNOPS_ALL_SCORING_METRICS,
  RUNOPS_MAIN_METRICS,
  targetLabel,
  UNITY_ALL_METRICS,
  UNITY_MAIN_METRICS,
} from '$lib/metrics/canonical';
import {
  hostGpu,
  hostRamAvailableGb,
  latestSample as latestMonitorSample,
  sampleAverages as monitorSampleAverages,
  processCpu,
  processRssGb,
  sampleStatusMessage,
  scopeLabel,
} from '$lib/monitor/samples';
import { startVisiblePolling } from '$lib/polling';
import { isLocalSource, type SourceContext, withSourceHref } from '$lib/source';
import { fmt, fmtGb, fmtPercent } from '$lib/utils';

type ChartTab = 'charts' | 'composite' | 'target-analysis';
type ParetoColorMode = 'default' | 'model' | 'target';
type OpType = 'run' | 'hpo' | 'ensemble';
interface Operation {
  op_id: string;
  op_type: OpType;
  name: string;
  model_type: string;
  target: string;
  feature_set: string;
  metrics: Record<string, number | null>;
  status: string | null;
}
type ProgressState =
  | 'not_started'
  | 'queued'
  | 'training'
  | 'completed'
  | 'failed'
  | 'canceled'
  | 'stale';
interface ProgressRow {
  config_id: string;
  relative_path: string;
  model_type: string;
  target: string;
  feature_set: string;
  status: ProgressState;
  run_id: string | null;
  job_id: string | null;
  job_status: string | null;
  current_stage: string | null;
  progress_percent: number | null;
  progress_label: string | null;
  updated_at: string | null;
  finished_at: string | null;
  created_at: string | null;
}
export default function ExperimentWorkspace(props: {
  data: {
    experiment: Experiment;
    runs: ExperimentRun[];
    roundResults: ExperimentRoundResult[];
    configs: ConfigListResponse;
    runJobs: RunJobListResponse;
    studies: HpoStudy[];
    ensembles: Ensemble[];
    capabilities: SystemCapabilities;
    source: SourceContext;
    loadWarnings: string[];
    pendingSections?: string[];
  };
}) {
  function selectPageTab(tab: PageTab) {
    pageTab = tab;
    updatePageTab(pageTab);
    const url = new URL(page.url);
    url.searchParams.set('tab', tab);
    url.searchParams.delete('document');
    void goto(url, {
      replaceState: true,
      noScroll: true,
      keepFocus: true,
    });
  }
  // --------------------------------------------------------------------------- //
  // Resizable analysis panes
  // --------------------------------------------------------------------------- //

  function resizeReader(value: number) {
    readerWidth = Math.min(75, Math.max(25, value));
    updateReaderWidth(readerWidth);
  }
  function startPaneDrag(event: PointerEvent | React.PointerEvent) {
    if (event.button !== 0) return;
    event.preventDefault();
    const handle = event.currentTarget as HTMLElement;
    handle.focus();
    handle.setPointerCapture(event.pointerId);
    paneDrag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startWidth: readerWidth,
    };
    updatePaneDrag(paneDrag);
  }
  function movePaneDrag(event: PointerEvent | React.PointerEvent) {
    if (!paneDrag || event.pointerId !== paneDrag.pointerId) return;
    const width = analysisShell?.getBoundingClientRect().width ?? 0;
    if (width > 0)
      resizeReader(paneDrag.startWidth + ((event.clientX - paneDrag.startX) / width) * 100);
  }
  function endPaneDrag(event: PointerEvent | React.PointerEvent) {
    if (event.pointerId !== paneDrag?.pointerId) return;
    paneDrag = null;
    updatePaneDrag(paneDrag);
    const handle = event.currentTarget as HTMLElement;
    if (handle.hasPointerCapture(event.pointerId)) handle.releasePointerCapture(event.pointerId);
  }
  function resizePaneWithKeyboard(event: KeyboardEvent | React.KeyboardEvent) {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'Home') resizeReader(25);
    else if (event.key === 'End') resizeReader(75);
    else resizeReader(readerWidth + (event.key === 'ArrowLeft' ? -2 : 2));
  }
  function runOpsColumnsStorageKey(experimentId: string): string {
    const sourceKey = isLocalSource(data.source)
      ? ''
      : `:${data.source.source_kind}:${data.source.source_id}`;
    return `numereng:runops:hidden-columns:${experimentId}${sourceKey}`;
  }
  function runOpsHeatmapStorageKey(experimentId: string): string {
    const sourceKey = isLocalSource(data.source)
      ? ''
      : `:${data.source.source_kind}:${data.source.source_id}`;
    return `numereng:runops:heatmap:${experimentId}${sourceKey}`;
  }
  function toggleHeatmap() {
    runOpsHeatmapEnabled = !runOpsHeatmapEnabled;
    updateRunOpsHeatmapEnabled(runOpsHeatmapEnabled);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(
          runOpsHeatmapStorageKey(data.experiment.experiment_id),
          runOpsHeatmapEnabled ? '1' : '0',
        );
      } catch {
        // ignore
      }
    }
  }
  function setColumnVisibility(col: string, visible: boolean) {
    const next = new Set(runOpsHiddenColumns);
    if (visible) next.delete(col);
    else next.add(col);
    runOpsHiddenColumns = next;
    updateRunOpsHiddenColumns(runOpsHiddenColumns);
    if (typeof window !== 'undefined') {
      try {
        window.localStorage.setItem(
          runOpsColumnsStorageKey(data.experiment.experiment_id),
          JSON.stringify([...next]),
        );
      } catch {
        // ignore
      }
    }
  }
  function opMetricValue(op: Operation, key: string): number | undefined {
    return metricNumber(op.metrics, key) ?? undefined;
  }

  // Per-column min/max across the current visible ops, used to drive a
  // subtle monochrome luminance tint on each metric cell. Computed once per
  // (sortedOps, metricColumns) change rather than per cell.
  // Per-column min/max across the current visible ops, used to drive a
  // subtle monochrome luminance tint on each metric cell. Computed once per
  // (sortedOps, metricColumns) change rather than per cell.

  // red-500
  // red-500

  function metricCellTint(col: string, value: number | undefined | null): string {
    if (!runOpsHeatmapEnabled) return '';
    if (value == null || Number.isNaN(value)) return '';
    const range = metricColumnRanges.get(col);
    if (!range) return '';
    const span = range.max - range.min;
    if (span <= 0) return '';
    let ratio = (value - range.min) / span;
    if (METRIC_LOWER_IS_BETTER.has(col)) {
      ratio = 1 - ratio;
    }
    const signed = ratio * 2 - 1; // -1 (worst) ... 0 (median) ... 1 (best)
    const strength = Math.abs(signed);
    const alpha = strength * HEATMAP_MAX_ALPHA;
    if (alpha <= 0) return '';
    const rgb = signed >= 0 ? HEATMAP_POSITIVE_RGB : HEATMAP_NEGATIVE_RGB;
    return `rgba(${rgb}, ${alpha.toFixed(3)})`;
  }
  function nativeTargetKey(run: ExperimentRun): string | null {
    return run.target_train ?? run.target_col ?? run.target ?? null;
  }
  function formatTargetOptionLabel(target: string): string {
    const stripped = target.replace(/^target_/, '');
    const parts = stripped.split('_').filter(Boolean);
    if (parts.length === 0) return target;
    const day = parts.length > 1 ? parts[parts.length - 1] : null;
    const nameParts = day ? parts.slice(0, -1) : parts;
    const name = nameParts.map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join(' ');
    return day ? `${name} ${day}` : name;
  }
  function jobSortKey(job: RunJob): number {
    if (job.status === 'running' || job.status === 'starting') return 0;
    if (job.status === 'canceling') return 1;
    if (job.status === 'queued') return 2;
    return 3; // terminal: completed, failed, canceled, stale
  }
  function sortedJobs(items: RunJob[]): RunJob[] {
    return [...items].sort((a, b) => jobSortKey(a) - jobSortKey(b));
  }
  function pickInitialJob(items: RunJob[]): string | null {
    const running = items.find((i) => i.status === 'running' || i.status === 'starting');
    if (running) return running.job_id;
    const queued = items.find((i) => i.status === 'queued');
    if (queued) return queued.job_id;
    return items.length > 0 ? items[0].job_id : null;
  }
  function toggleSort(col: string) {
    if (sortColumn === col) {
      sortDirection = sortDirection === 'desc' ? 'asc' : 'desc';
      updateSortDirection(sortDirection);
    } else {
      sortColumn = col;
      updateSortColumn(sortColumn);
      sortDirection = 'desc';
      updateSortDirection(sortDirection);
    }
  }
  function sortIndicator(col: string): string {
    if (sortColumn !== col) return '';
    return sortDirection === 'desc' ? ' ▼' : ' ▲';
  }
  function _metricValue(run: ExperimentRun, key: string): number | undefined {
    return metricNumber(run.metrics, key) ?? undefined;
  }
  function runJobStatusClass(status: string): string {
    switch (status) {
      case 'queued':
        return 'bg-muted text-muted-foreground';
      case 'starting':
      case 'running':
        return 'bg-positive/15 text-positive';
      case 'canceling':
        return 'bg-amber-500/20 text-amber-300';
      case 'completed':
        return 'bg-blue-500/20 text-blue-300';
      case 'failed':
        return 'bg-negative/20 text-negative';
      case 'canceled':
      case 'stale':
        return 'bg-muted text-muted-foreground';
      default:
        return 'bg-muted text-muted-foreground';
    }
  }
  function resolveProgressStatus({
    latestJob,
    linkedRun,
    lifecycle,
  }: {
    latestJob: RunJob | null;
    linkedRun: ExperimentRun | null;
    lifecycle: RunLifecycle | null;
  }): ProgressState {
    if (lifecycle && !ACTIVE_JOB_STATUSES.has(lifecycle.status)) {
      return mapLifecycleStatus(lifecycle.status);
    }
    if (latestJob && TERMINAL_JOB_STATUSES.has(latestJob.status)) {
      return mapLifecycleStatus(latestJob.status);
    }
    if (lifecycle) {
      return mapLifecycleStatus(lifecycle.status);
    }
    if (latestJob) {
      return mapLifecycleStatus(latestJob.status);
    }
    if (linkedRun) {
      return 'completed';
    }
    return 'not_started';
  }
  function mapLifecycleStatus(status: string): ProgressState {
    switch (status) {
      case 'queued':
        return 'queued';
      case 'starting':
      case 'running':
        return 'training';
      case 'completed':
        return 'completed';
      case 'failed':
        return 'failed';
      case 'canceled':
        return 'canceled';
      case 'stale':
        return 'stale';
      default:
        return 'not_started';
    }
  }
  function progressStatusClass(status: ProgressState): string {
    switch (status) {
      case 'completed':
        return 'bg-positive/15 text-positive';
      case 'training':
        return 'bg-sky-500/15 text-sky-300';
      case 'queued':
        return 'bg-muted text-muted-foreground';
      case 'failed':
        return 'bg-negative/15 text-negative';
      case 'canceled':
        return 'bg-amber-500/20 text-amber-300';
      case 'stale':
        return 'bg-muted text-muted-foreground';
      default:
        return 'bg-muted text-muted-foreground';
    }
  }
  function progressStatusLabel(status: ProgressState): string {
    switch (status) {
      case 'not_started':
        return 'not started';
      case 'training':
        return 'training';
      default:
        return status;
    }
  }
  function progressBarWidth(percent: number | null | undefined): string {
    if (percent == null || Number.isNaN(percent)) return '0%';
    return `${Math.min(100, Math.max(0, percent))}%`;
  }
  function shortId(value: string | null | undefined, length = 8): string {
    if (!value) return '-';
    if (value.length <= length) return value;
    return value.slice(0, length);
  }
  function fileName(value: string | null | undefined): string {
    if (!value) return '-';
    const parts = value.split('/').filter(Boolean);
    return parts.length === 0 ? value : parts[parts.length - 1];
  }
  function fmtTime(value: string | null | undefined): string {
    if (!value) return '-';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleTimeString();
  }
  function fmtDateTime(value: string | null | undefined): string {
    if (!value) return '-';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString();
  }
  async function refreshConfigs() {
    const generation = ++configsRefreshGenerationRef.current;
    configsError = null;
    updateConfigsError(configsError);
    try {
      const result = await api.getExperimentConfigs(data.experiment.experiment_id, {
        limit: 500,
        offset: 0,
        ...data.source,
      });
      if (generation !== configsRefreshGenerationRef.current) return;
      configItems = result.items;
      updateConfigItems(configItems);
      configTotal = result.total;
      updateConfigTotal(configTotal);
    } catch (error) {
      if (generation !== configsRefreshGenerationRef.current) return;
      configsError = error instanceof Error ? error.message : 'Failed to refresh config catalog.';
      updateConfigsError(configsError);
    }
  }
  async function refreshRunJobs({
    keepSelection = true,
    signal,
  }: {
    keepSelection: boolean;
    signal?: AbortSignal;
  }) {
    if (jobsBusy) return;
    const api = createApi(globalThis.fetch, signal);
    const generation = ++jobsRefreshGenerationRef.current;
    jobsBusy = true;
    updateJobsBusy(jobsBusy);
    jobsError = null;
    updateJobsError(jobsError);
    try {
      const result = await api.listRunJobs({
        experiment_id: data.experiment.experiment_id,
        limit: 200,
        offset: 0,
        ...data.source,
      });
      if (signal?.aborted || generation !== jobsRefreshGenerationRef.current) return;
      runJobs = sortedJobs(result.items);
      updateRunJobs(runJobs);
      runJobsTotal = result.total;
      updateRunJobsTotal(runJobsTotal);
      if (
        !keepSelection ||
        !selectedJobId ||
        !runJobs.some((item) => item.job_id === selectedJobId)
      ) {
        selectedJobId = pickInitialJob(runJobs);
        updateSelectedJobId(selectedJobId);
      }
      selectedJob = selectedJobId
        ? (runJobs.find((item) => item.job_id === selectedJobId) ?? selectedJob)
        : null;
      updateSelectedJob(selectedJob);
    } catch (error) {
      if (signal?.aborted || generation !== jobsRefreshGenerationRef.current) return;
      jobsError = error instanceof Error ? error.message : 'Failed to refresh jobs.';
      updateJobsError(jobsError);
    } finally {
      if (!(generation !== jobsRefreshGenerationRef.current)) {
        jobsBusy = false;
        updateJobsBusy(jobsBusy);
      }
    }
  }
  async function refreshProgressLifecycles(signal: AbortSignal) {
    const api = createApi(globalThis.fetch, signal);
    const generation = ++progressPollGenerationRef.current;
    await refreshRunJobs({
      keepSelection: true,
      signal,
    });
    if (signal.aborted || generation !== progressPollGenerationRef.current) return;
    const runIds = new Set<string>();
    for (const job of runJobs) {
      const runId = job.canonical_run_id;
      if (!runId) continue;
      if (!TERMINAL_JOB_STATUSES.has(job.status) || runLifecycles.has(runId)) {
        runIds.add(runId);
      }
    }
    if (runIds.size === 0) {
      if (generation === progressPollGenerationRef.current) {
        runLifecycles = new Map();
        updateRunLifecycles(runLifecycles);
      }
      return;
    }
    const results = await Promise.allSettled(
      [...runIds].map(async (runId) => {
        const lifecycle = await api.getRunLifecycle(runId, data.source);
        return [runId, lifecycle] as const;
      }),
    );
    if (signal.aborted || generation !== progressPollGenerationRef.current) return;
    const next = new Map<string, RunLifecycle>();
    const existing = runLifecycles;
    for (const [index, runId] of [...runIds].entries()) {
      const result = results[index];
      if (result?.status === 'fulfilled') {
        next.set(result.value[0], result.value[1]);
        continue;
      }
      const previous = existing.get(runId);
      if (previous) {
        next.set(runId, previous);
      }
    }
    runLifecycles = next;
    updateRunLifecycles(runLifecycles);
  }
  function closeMonitorStream() {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (currentStreamRef.current) {
      currentStreamRef.current.close();
      currentStreamRef.current = null;
    }
  }
  function parseSseData<T>(value: MessageEvent): T | null {
    try {
      return JSON.parse(value.data) as T;
    } catch {
      return null;
    }
  }
  function appendEvent(event: RunJobEvent) {
    jobEvents = [...jobEvents, event].slice(-400);
    updateJobEvents(jobEvents);
    eventCursor = Math.max(eventCursor, event.id);
    updateEventCursor(eventCursor);
  }
  function appendLog(log: RunJobLog) {
    jobLogs = [...jobLogs, log].slice(-1200);
    updateJobLogs(jobLogs);
    logCursor = Math.max(logCursor, log.id);
    updateLogCursor(logCursor);
  }
  function appendSample(sample: RunJobSample) {
    jobSamples = [...jobSamples, sample].slice(-600);
    updateJobSamples(jobSamples);
    sampleCursor = Math.max(sampleCursor, sample.id);
    updateSampleCursor(sampleCursor);
  }
  function scheduleReconnect(jobId: string, generation: number) {
    if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
    reconnectTimerRef.current = setTimeout(() => {
      if (generation !== monitorGenerationRef.current || selectedJobId !== jobId) return;
      startMonitorStream(jobId, generation);
    }, 1500);
  }
  function startMonitorStream(jobId: string, generation: number) {
    closeMonitorStream();
    streamState = 'connecting';
    updateStreamState(streamState);
    streamError = null;
    updateStreamError(streamError);
    const url = api.runJobStreamUrl(jobId, {
      after_event_id: eventCursor,
      after_log_id: logCursor,
      after_sample_id: sampleCursor,
      ...data.source,
    });
    const stream = new EventSource(url);
    currentStreamRef.current = stream;
    stream.onopen = () => {
      if (generation !== monitorGenerationRef.current) return;
      streamState = 'open';
      updateStreamState(streamState);
      streamError = null;
      updateStreamError(streamError);
    };
    stream.addEventListener('job_event', (raw) => {
      if (generation !== monitorGenerationRef.current || selectedJobId !== jobId) return;
      const event = parseSseData<RunJobEvent>(raw as MessageEvent);
      if (!event) return;
      appendEvent(event);
      if (event.event_type.startsWith('job_')) {
        void refreshRunJobs({
          keepSelection: true,
        });
      }
      if (
        event.event_type === 'job_completed' ||
        event.event_type === 'job_failed' ||
        event.event_type === 'job_canceled' ||
        event.event_type === 'job_stale'
      ) {
        streamState = 'closed';
        updateStreamState(streamState);
        closeMonitorStream();
      }
    });
    stream.addEventListener('log_line', (raw) => {
      if (generation !== monitorGenerationRef.current || selectedJobId !== jobId) return;
      const item = parseSseData<RunJobLog>(raw as MessageEvent);
      if (!item) return;
      appendLog(item);
    });
    stream.addEventListener('resource_sample', (raw) => {
      if (generation !== monitorGenerationRef.current || selectedJobId !== jobId) return;
      const item = parseSseData<RunJobSample>(raw as MessageEvent);
      if (!item) return;
      appendSample(item);
    });
    stream.onerror = () => {
      if (generation !== monitorGenerationRef.current || selectedJobId !== jobId) return;
      if (currentStreamRef.current === stream) {
        stream.close();
        currentStreamRef.current = null;
      }
      if (streamState === 'closed') return;
      const latest = runJobs.find((item) => item.job_id === jobId) ?? selectedJob;
      if (latest && !TERMINAL_JOB_STATUSES.has(latest.status)) {
        streamState = 'reconnecting';
        updateStreamState(streamState);
        streamError = 'Connection dropped. Reconnecting...';
        updateStreamError(streamError);
        scheduleReconnect(jobId, generation);
      } else {
        streamState = 'closed';
        updateStreamState(streamState);
      }
    };
  }
  async function activateMonitor(jobId: string | null) {
    monitorGenerationRef.current += 1;
    const generation = monitorGenerationRef.current;
    closeMonitorStream();
    monitorError = null;
    updateMonitorError(monitorError);
    streamError = null;
    updateStreamError(streamError);
    if (!jobId) {
      selectedJob = null;
      updateSelectedJob(selectedJob);
      jobEvents = [];
      updateJobEvents(jobEvents);
      jobLogs = [];
      updateJobLogs(jobLogs);
      jobSamples = [];
      updateJobSamples(jobSamples);
      streamState = 'idle';
      updateStreamState(streamState);
      return;
    }
    monitorLoading = true;
    updateMonitorLoading(monitorLoading);
    try {
      const [job, events, logs, samples] = await Promise.all([
        api.getRunJob(jobId, data.source),
        api.getRunJobEvents(jobId, {
          limit: 400,
          ...data.source,
        }),
        api.getRunJobLogs(jobId, {
          limit: 1200,
          stream: 'all',
          ...data.source,
        }),
        api.getRunJobSamples(jobId, {
          limit: 600,
          ...data.source,
        }),
      ]);
      if (generation !== monitorGenerationRef.current || selectedJobId !== jobId) return;
      selectedJob = job;
      updateSelectedJob(selectedJob);
      jobEvents = events;
      updateJobEvents(jobEvents);
      jobLogs = logs;
      updateJobLogs(jobLogs);
      jobSamples = samples;
      updateJobSamples(jobSamples);
      eventCursor = events.length > 0 ? events[events.length - 1].id : 0;
      updateEventCursor(eventCursor);
      logCursor = logs.length > 0 ? logs[logs.length - 1].id : 0;
      updateLogCursor(logCursor);
      sampleCursor = samples.length > 0 ? samples[samples.length - 1].id : 0;
      updateSampleCursor(sampleCursor);
      if (!TERMINAL_JOB_STATUSES.has(job.status)) {
        startMonitorStream(jobId, generation);
      } else {
        streamState = 'closed';
        updateStreamState(streamState);
      }
    } catch (error) {
      if (generation !== monitorGenerationRef.current) return;
      monitorError = error instanceof Error ? error.message : 'Failed to load monitor data.';
      updateMonitorError(monitorError);
      streamState = 'error';
      updateStreamState(streamState);
    } finally {
      if (generation === monitorGenerationRef.current) {
        monitorLoading = false;
        updateMonitorLoading(monitorLoading);
      }
    }
  }
  function selectJob(jobId: string) {
    selectedJobId = jobId;
    updateSelectedJobId(selectedJobId);
  }
  function selectOperation(op: Operation) {
    selectedOp = {
      id: op.op_id,
      type: op.op_type,
    };
    updateSelectedOp(selectedOp);
  }
  function selectOperationAndShowDetail(op: Operation) {
    selectOperation(op);
    runOpsView = 'chart';
    updateRunOpsView(runOpsView);
  }
  function opTypeLabel(opType: OpType): string {
    if (opType === 'hpo') return 'HPO';
    if (opType === 'ensemble') return 'Ens';
    return 'Run';
  }
  function opTypeBadgeClass(opType: OpType): string {
    if (opType === 'hpo') return 'bg-violet-500/20 text-violet-300';
    if (opType === 'ensemble') return 'bg-amber-500/20 text-amber-300';
    return 'bg-blue-500/20 text-blue-300';
  }
  function prettyEventPayload(event: RunJobEvent): string {
    const value = JSON.stringify(event.payload);
    if (value.length <= 120) return value;
    return `${value.slice(0, 120)}...`;
  }
  function jobTypeBadge(job: RunJob): string {
    const jt = job.job_type;
    if (jt === 'hpo') return 'HPO';
    if (jt === 'ensemble') return 'Ens';
    return '';
  }
  const _modulePromise4 = useMemo(() => import('$lib/components/ui/EnsembleDetailPanel'), []);
  const _modulePromise3 = useMemo(() => import('$lib/components/ui/HpoDetailPanel'), []);
  const _modulePromise2 = useMemo(() => import('$lib/components/ui/RunDetailPanel'), []);
  const _modulePromise = useMemo(() => import('$lib/components/ui/ResearchPanel'), []);
  const page = usePage();
  const goto = useGoto();
  const { data } = props;
  const bootstrapPending = useMemo(() => Boolean(data.pendingSections?.length), [data]);
  let [pageTab, updatePageTab] = useState<PageTab>(() => lastPageTab);
  const sectionPending = useMemo(
    () =>
      (data.pendingSections ?? []).some((section) =>
        pageTab === 'research'
          ? false
          : pageTab === 'analysis'
            ? ['runs', 'roundResults'].includes(section)
            : pageTab === 'progress'
              ? ['runs', 'runJobs'].includes(section)
              : true,
      ),
    [data, pageTab],
  );
  const ACTIVE_JOB_STATUSES = new Set(['queued', 'starting', 'running', 'canceling']);
  const TERMINAL_JOB_STATUSES = new Set(['completed', 'failed', 'canceled', 'stale']);
  let [sortColumn, updateSortColumn] = useState(() => 'bmc_last_200_eras_mean');
  let [sortDirection, updateSortDirection] = useState<'asc' | 'desc'>(() => 'desc');
  let [chartTab, updateChartTab] = useState<ChartTab>(() => 'charts');
  let [benchmarkSimilarityBmcMode, updateBenchmarkSimilarityBmcMode] = useState<'last200' | 'full'>(
    () => 'last200',
  );
  const analysisReaderId = useId();
  const livePanelId = `${analysisReaderId}-live`;
  let [liveRunsExpanded, updateLiveRunsExpanded] = useState(() => false);
  let [analysisShell, updateAnalysisShell] = useState<HTMLDivElement | null>(() => null);
  let [readerWidth, updateReaderWidth] = useState(() => 50);
  let [paneDrag, updatePaneDrag] = useState<{
    pointerId: number;
    startX: number;
    startWidth: number;
  } | null>(() => null);
  let [runOpsView, updateRunOpsView] = useState<'table' | 'chart'>(() => 'table');
  let [runOpsColumnPickerOpen, updateRunOpsColumnPickerOpen] = useState(() => false);
  let [runOpsHiddenColumns, updateRunOpsHiddenColumns] = useState<Set<string>>(() => new Set());
  let [runOpsHeatmapEnabled, updateRunOpsHeatmapEnabled] = useState(() => true);
  let [launchSectionOpen, updateLaunchSectionOpen] = useState(() => true);
  let [queueSectionOpen, updateQueueSectionOpen] = useState(() => true);
  let [monitorSectionOpen, updateMonitorSectionOpen] = useState(() => true);
  let [progressQuery, updateProgressQuery] = useState(() => '');
  const SHOW_RUNOPS_SIDEBAR = false;
  const PARETO_COLOR_MODES: ParetoColorMode[] = ['default', 'model', 'target'];
  const PARETO_COLOR_MODE_LABELS: Record<ParetoColorMode, string> = {
    default: 'Default',
    model: 'Op',
    target: 'Target',
  };
  const PARETO_CORR_WEIGHT = 0.75;
  const PARETO_MMC_WEIGHT = 2.25;
  let [paretoColorMode, updateParetoColorMode] = useState<ParetoColorMode>(() => 'default');
  let [selectedTargetAnalysisTarget, updateSelectedTargetAnalysisTarget] = useState(() => '');
  let [configItems, updateConfigItems] = useState<ExperimentConfig[]>(() => []);
  let [configTotal, updateConfigTotal] = useState<number>(() => 0);
  let [configQuery, updateConfigQuery] = useState(() => '');
  let [configsError, updateConfigsError] = useState<string | null>(() => null);
  let [runJobs, updateRunJobs] = useState<RunJob[]>(() => []);
  let [runJobsTotal, updateRunJobsTotal] = useState<number>(() => 0);
  let [jobsBusy, updateJobsBusy] = useState(() => false);
  let [jobsError, updateJobsError] = useState<string | null>(() => null);
  let [runLifecycles, updateRunLifecycles] = useState(() => new Map<string, RunLifecycle>());
  const progressPollGenerationRef = useRef(0);
  let [documentVisible, updateDocumentVisible] = useState(() => true);
  let [selectedJobId, updateSelectedJobId] = useState<string | null>(() => null);
  let [selectedJob, updateSelectedJob] = useState<RunJob | null>(() => null);
  let [selectedOp, updateSelectedOp] = useState<{
    id: string;
    type: OpType;
  } | null>(() => null);
  const readOnly = useMemo(() => Boolean(data.capabilities?.read_only), [data]);
  const fncFeatureCount = useMemo(() => {
    const counts = new Set(data.runs.map((run) => run.fnc_feature_count));
    return counts.size === 1 ? [...counts][0] : null;
  }, [data]);
  const unity = useMemo(
    () =>
      data.configs.items.some((config) => /^v6\./.test(config.summary.data_version ?? '')) ||
      data.runs.some(
        (run) =>
          run.scoring_contract === 'classic-unity-v1' ||
          metricNumber(run.metrics, 'ncorr_mean') != null,
      ) ||
      data.roundResults.some(
        (result) => result.comparison_group && metricNumber(result.metrics, 'ncorr_mean') != null,
      ),
    [data],
  );
  const chartViews: [ChartTab, string][] = [
    ['charts', 'Benchmark Similarity'],
    ['composite', 'Payout Proxy'],
    ['target-analysis', 'Target Analysis'],
  ];
  const sourceLabel = useMemo(() => {
    if (isLocalSource(data.source)) return 'Local store';
    return (
      data.source.source_label ??
      data.source.source_id ??
      data.source.source_kind ??
      'Remote source'
    );
  }, [data]);
  const COMPLETED_RUN_STATUSES = new Set(['FINISHED', 'COMPLETED', 'COMPLETE']);
  // MarkdownDoc reloads whenever `load` changes identity, so key it on the document's inputs only.
  const docExperimentId = data.experiment.experiment_id;
  const docSourceKind = data.source.source_kind;
  const docSourceId = data.source.source_id;
  const loadExperimentDoc = useCallback(
    (signal?: AbortSignal) =>
      createApi(globalThis.fetch, signal).getExperimentDoc(docExperimentId, 'EXPERIMENT.md', {
        source_kind: docSourceKind,
        source_id: docSourceId,
      }),
    [docExperimentId, docSourceKind, docSourceId],
  );
  const experimentDocContext = useMemo<ExperimentDocContext>(() => {
    const roundIndexes = new Set<number>();
    for (const result of data.roundResults) {
      if (typeof result.round_index === 'number' && Number.isFinite(result.round_index)) {
        roundIndexes.add(result.round_index);
      }
    }
    const completedRuns = data.runs.filter((run) =>
      COMPLETED_RUN_STATUSES.has((run.status ?? '').toUpperCase()),
    ).length;
    const failedRuns = data.runs.filter(
      (run) => (run.status ?? '').toUpperCase() === 'FAILED',
    ).length;
    return {
      experimentId: data.experiment.experiment_id,
      name: data.experiment.name,
      status: data.experiment.status,
      createdAt: data.experiment.created_at,
      updatedAt: data.experiment.updated_at,
      championRunId: data.experiment.champion_run_id,
      tags: data.experiment.tags ?? [],
      stats: {
        totalRuns: data.runs.length,
        completedRuns,
        failedRuns,
        roundCount: roundIndexes.size,
        studyCount: data.studies.length,
        ensembleCount: data.ensembles.length,
      },
    };
  }, [data]);
  let [monitorTab, updateMonitorTab] = useState<'events' | 'logs' | 'resources'>(() => 'events');
  let [monitorLoading, updateMonitorLoading] = useState(() => false);
  let [monitorError, updateMonitorError] = useState<string | null>(() => null);
  let [streamState, updateStreamState] = useState<
    'idle' | 'connecting' | 'open' | 'reconnecting' | 'closed' | 'error'
  >(() => 'idle');
  let [streamError, updateStreamError] = useState<string | null>(() => null);
  let [jobEvents, updateJobEvents] = useState<RunJobEvent[]>(() => []);
  let [jobLogs, updateJobLogs] = useState<RunJobLog[]>(() => []);
  let [jobSamples, updateJobSamples] = useState<RunJobSample[]>(() => []);
  let [eventCursor, updateEventCursor] = useState(() => 0);
  let [logCursor, updateLogCursor] = useState(() => 0);
  let [sampleCursor, updateSampleCursor] = useState(() => 0);
  const currentStreamRef = useRef<EventSource | null>(null);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const monitorGenerationRef = useRef(0);
  const configsRefreshGenerationRef = useRef(0);
  const jobsRefreshGenerationRef = useRef(0);
  const runOpsAvailableMetricKeys = useMemo(() => {
    const keys = new Set<string>();
    for (const run of data.runs) {
      for (const key of Object.keys(run.metrics)) {
        keys.add(key);
      }
    }
    return keys;
  }, [data]);
  const runOpsMainMetricColumns = useMemo(() => {
    return unity
      ? [...UNITY_MAIN_METRICS]
      : RUNOPS_MAIN_METRICS.filter(
          (key) => key === 'fnc_mean' || runOpsAvailableMetricKeys.has(key),
        );
  }, [unity, runOpsAvailableMetricKeys]);
  const allMetricColumns = useMemo(() => {
    const ordered: string[] = [];
    const seen = new Set<string>();
    for (const key of unity
      ? [...UNITY_MAIN_METRICS, ...UNITY_ALL_METRICS]
      : [...RUNOPS_MAIN_METRICS, ...RUNOPS_ALL_SCORING_METRICS]) {
      if (
        (!runOpsAvailableMetricKeys.has(key) &&
          !(unity && (UNITY_MAIN_METRICS as readonly string[]).includes(key)) &&
          !(!unity && key === 'fnc_mean')) ||
        seen.has(key)
      )
        continue;
      ordered.push(key);
      seen.add(key);
    }
    return ordered;
  }, [unity, runOpsAvailableMetricKeys]);
  const metricColumns = useMemo(
    () => allMetricColumns.filter((col) => !runOpsHiddenColumns.has(col)),
    [allMetricColumns, runOpsHiddenColumns],
  );
  const runOpsMetricDividerColumn = useMemo(() => {
    if (runOpsMainMetricColumns.length === 0) return null;
    return runOpsMainMetricColumns[runOpsMainMetricColumns.length - 1];
  }, [runOpsMainMetricColumns]);

  // Metrics where a lower number is preferable — standard deviations and the
  // drawdown. Everything else defaults to "higher is better" in the tint scale.
  // Metrics where a lower number is preferable — standard deviations and the
  // drawdown. Everything else defaults to "higher is better" in the tint scale.
  const METRIC_LOWER_IS_BETTER = new Set<string>([
    'bmc_std',
    'corr_std',
    'fnc_std',
    'mmc_std',
    'cwmm_std',
    'max_drawdown',
    ...UNITY_ALL_METRICS.filter((key) => key.endsWith('_std') || key.endsWith('_max_drawdown')),
  ]);
  const sortedOps = useMemo(() => {
    const ops: Operation[] = [];
    for (const run of data.runs) {
      ops.push({
        op_id: run.run_id,
        op_type: 'run',
        name: run.run_name || run.run_id,
        model_type: run.model_type ?? '-',
        target: targetLabel(run),
        feature_set: run.feature_set ?? '-',
        metrics: run.metrics,
        status: run.status,
      });
    }
    for (const study of data.studies) {
      ops.push({
        op_id: study.study_id,
        op_type: 'hpo',
        name: study.name || study.study_name || study.study_id,
        model_type: study.mode ?? '-',
        target: '-',
        feature_set: '-',
        metrics:
          study.best_value != null
            ? {
                best_value: study.best_value,
              }
            : {},
        status: study.status,
      });
    }
    for (const ens of data.ensembles) {
      ops.push({
        op_id: ens.ensemble_id,
        op_type: 'ensemble',
        name: ens.name || ens.ensemble_id,
        model_type: ens.method ?? '-',
        target: '-',
        feature_set: '-',
        metrics: ens.metrics ?? {},
        status: ens.status,
      });
    }
    const dir = sortDirection === 'desc' ? 1 : -1;
    return ops.sort((a, b) => {
      const av = metricNumber(a.metrics, sortColumn);
      const bv = metricNumber(b.metrics, sortColumn);
      if (av == null) return bv == null ? 0 : 1;
      if (bv == null) return -1;
      return (bv - av) * dir;
    });
  }, [data, sortDirection, sortColumn]);
  const metricColumnRanges = useMemo(() => {
    const ranges = new Map<
      string,
      {
        min: number;
        max: number;
      }
    >();
    for (const col of metricColumns) {
      let min = Number.POSITIVE_INFINITY;
      let max = Number.NEGATIVE_INFINITY;
      for (const op of sortedOps) {
        const value = opMetricValue(op, col);
        if (value == null || Number.isNaN(value)) continue;
        if (value < min) min = value;
        if (value > max) max = value;
      }
      if (Number.isFinite(min) && Number.isFinite(max)) {
        ranges.set(col, {
          min,
          max,
        });
      }
    }
    return ranges;
  }, [metricColumns, sortedOps]);

  // Cell tint is a subtle red-to-green gradient keyed on the value's rank
  // within its column. Alpha is a U-shape around the midpoint so median
  // values stay (nearly) untinted and the extremes speak the loudest.
  // Only reds/greens are used — the rest of the UI stays monochrome, so the
  // semantic colors register as a whisper rather than a branding choice.
  // Cell tint is a subtle red-to-green gradient keyed on the value's rank
  // within its column. Alpha is a U-shape around the midpoint so median
  // values stay (nearly) untinted and the extremes speak the loudest.
  // Only reds/greens are used — the rest of the UI stays monochrome, so the
  // semantic colors register as a whisper rather than a branding choice.
  const HEATMAP_MAX_ALPHA = 0.09;
  const HEATMAP_POSITIVE_RGB = '34, 197, 94'; // emerald-500
  // emerald-500
  const HEATMAP_NEGATIVE_RGB = '239, 68, 68';
  const _selectedOperationItem = useMemo(() => {
    const current = selectedOp;
    if (!current) return null;
    return (
      sortedOps.find((item) => item.op_id === current.id && item.op_type === current.type) ?? null
    );
  }, [selectedOp, sortedOps]);
  const configNameByRunId = useMemo(() => {
    const map = new Map<string, string>();
    const sourceItems = configItems.length > 0 ? configItems : (data.configs.items ?? []);
    for (const item of sourceItems) {
      const runId = item.summary.run_id ?? null;
      if (!runId) continue;
      const label = fileName(item.relative_path || item.config_id);
      if (!map.has(runId)) map.set(runId, label);
    }
    return map;
  }, [configItems, data]);
  const benchmarkSimilarityPoints = useMemo(() => {
    const metricKey = benchmarkSimilarityBmcMode === 'full' ? 'bmc_mean' : 'bmc_last_200_eras_mean';
    const runPoints = data.runs
      .filter(
        (r) =>
          metricNumber(r.metrics, metricKey) != null &&
          metricNumber(r.metrics, 'corr_with_benchmark') != null,
      )
      .map((r) => ({
        id: r.run_id,
        name: r.run_name ?? configNameByRunId.get(r.run_id) ?? r.run_id,
        model_type: r.model_type ?? 'unknown',
        target: targetLabel(r),
        corr_with_benchmark: metricNumber(r.metrics, 'corr_with_benchmark') ?? 0,
        bmc_mean: metricNumber(r.metrics, 'bmc_mean'),
        bmc_last_200_eras_mean: metricNumber(r.metrics, 'bmc_last_200_eras_mean') ?? 0,
        is_champion: r.is_champion,
        source_type: 'run' as const,
      }));
    const roundPoints = data.roundResults
      .filter(
        (r) =>
          metricNumber(r.metrics, metricKey) != null &&
          metricNumber(r.metrics, 'corr_with_benchmark') != null,
      )
      .map((r) => ({
        id: r.result_id,
        name: r.name,
        model_type: r.model_type ?? 'derived',
        target: r.target ?? '-',
        corr_with_benchmark: metricNumber(r.metrics, 'corr_with_benchmark') ?? 0,
        bmc_mean: metricNumber(r.metrics, 'bmc_mean'),
        bmc_last_200_eras_mean: metricNumber(r.metrics, 'bmc_last_200_eras_mean') ?? 0,
        is_champion: false,
        source_type: 'round_result' as const,
      }));
    return [...runPoints, ...roundPoints];
  }, [benchmarkSimilarityBmcMode, data, configNameByRunId]);
  const hpoBestRunIds = useMemo(
    () => new Set(data.studies.map((s) => s.best_run_id).filter(Boolean) as string[]),
    [data],
  );
  const latestJobByConfigId = useMemo(() => {
    const map = new Map<string, RunJob>();
    for (const job of runJobs) {
      if (!job.config_id) continue;
      const existing = map.get(job.config_id);
      if (!existing || (job.created_at ?? '') > (existing.created_at ?? '')) {
        map.set(job.config_id, job);
      }
    }
    return map;
  }, [runJobs]);
  const runById = useMemo(() => {
    const map = new Map<string, ExperimentRun>();
    for (const run of data.runs) {
      map.set(run.run_id, run);
    }
    return map;
  }, [data]);
  const progressRows = useMemo(() => {
    const sourceItems = configItems.length > 0 ? configItems : (data.configs.items ?? []);
    return sourceItems.map((item): ProgressRow => {
      const latestJob = latestJobByConfigId.get(item.config_id) ?? null;
      const linkedRunId = latestJob?.canonical_run_id ?? item.summary.run_id ?? null;
      const linkedRun = linkedRunId ? (runById.get(linkedRunId) ?? null) : null;
      const lifecycle = linkedRunId ? (runLifecycles.get(linkedRunId) ?? null) : null;
      const status = resolveProgressStatus({
        latestJob,
        linkedRun,
        lifecycle,
      });
      return {
        config_id: item.config_id,
        relative_path: item.relative_path,
        model_type: item.summary.model_type ?? '-',
        target: item.summary.target ?? '-',
        feature_set: item.summary.feature_set ?? '-',
        status,
        run_id: linkedRunId,
        job_id: latestJob?.job_id ?? null,
        job_status: latestJob?.status ?? null,
        current_stage: lifecycle?.current_stage ?? null,
        progress_percent:
          status === 'queued' || status === 'training'
            ? (lifecycle?.progress_percent ?? null)
            : null,
        progress_label:
          status === 'queued' || status === 'training' ? (lifecycle?.progress_label ?? null) : null,
        updated_at:
          lifecycle?.last_heartbeat_at ??
          lifecycle?.updated_at ??
          latestJob?.updated_at ??
          latestJob?.finished_at ??
          linkedRun?.created_at ??
          null,
        finished_at:
          lifecycle?.finished_at ?? latestJob?.finished_at ?? linkedRun?.created_at ?? null,
        created_at: latestJob?.created_at ?? linkedRun?.created_at ?? null,
      };
    });
  }, [configItems, data, latestJobByConfigId, runById, runLifecycles]);
  const progressCounts = useMemo(() => {
    const counts = {
      total: progressRows.length,
      not_started: 0,
      queued: 0,
      training: 0,
      completed: 0,
      failed: 0,
      canceled: 0,
      stale: 0,
    };
    for (const row of progressRows) {
      counts[row.status] += 1;
    }
    return counts;
  }, [progressRows]);
  const nextPendingRow = useMemo(
    () => progressRows.find((row) => row.status === 'not_started') ?? null,
    [progressRows],
  );
  const nextAttentionRow = useMemo(() => {
    for (const status of ['failed', 'stale', 'canceled'] as const) {
      const match = progressRows.find((row) => row.status === status);
      if (match) return match;
    }
    return null;
  }, [progressRows]);
  const filteredProgressRows = useMemo(() => {
    const query = progressQuery.trim().toLowerCase();
    if (!query) return progressRows;
    return progressRows.filter((row) =>
      [
        row.relative_path,
        row.model_type,
        row.target,
        row.feature_set,
        row.status,
        row.run_id ?? '',
        row.job_id ?? '',
        row.current_stage ?? '',
        row.progress_label ?? '',
      ]
        .join(' ')
        .toLowerCase()
        .includes(query),
    );
  }, [progressQuery, progressRows]);
  const paretoRuns = useMemo(() => {
    const runPoints = data.runs
      .filter(
        (r) =>
          metricNumber(r.metrics, 'corr_payout_mean') != null &&
          metricNumber(r.metrics, 'mmc_payout_mean') != null,
      )
      .map((r) => ({
        run_id: r.run_id,
        config_name:
          configNameByRunId.get(r.run_id) ??
          r.run_name ??
          `${r.model_type ?? 'unknown'} · ${targetLabel(r)}`,
        corr_payout_mean: metricNumber(r.metrics, 'corr_payout_mean') ?? 0,
        mmc_payout_mean: metricNumber(r.metrics, 'mmc_payout_mean') ?? 0,
        model_type: r.model_type ?? 'unknown',
        seed: r.seed,
        target: targetLabel(r),
        entity_type: hpoBestRunIds.has(r.run_id) ? ('hpo_best' as const) : ('run' as const),
        mmc_coverage_ratio_rows: metricNumber(r.metrics, 'mmc_coverage_ratio_rows'),
        bmc_mean: metricNumber(r.metrics, 'bmc_mean'),
        bmc_last_200_eras_mean: metricNumber(r.metrics, 'bmc_last_200_eras_mean'),
        corr_sharpe: metricNumber(r.metrics, 'corr_sharpe'),
        max_drawdown: metricNumber(r.metrics, 'max_drawdown'),
      }));
    const roundPoints = data.roundResults
      .filter(
        (r) =>
          metricNumber(r.metrics, 'corr_payout_mean') != null &&
          metricNumber(r.metrics, 'mmc_payout_mean') != null,
      )
      .map((r) => ({
        run_id: r.run_id,
        config_name:
          configNameByRunId.get(r.run_id) ??
          r.name ??
          `${r.model_type ?? 'derived'} · ${r.target ?? '-'}`,
        corr_payout_mean: metricNumber(r.metrics, 'corr_payout_mean') ?? 0,
        mmc_payout_mean: metricNumber(r.metrics, 'mmc_payout_mean') ?? 0,
        model_type: r.model_type ?? 'derived',
        target: r.target ?? '-',
        entity_type: 'run' as const,
        mmc_coverage_ratio_rows: metricNumber(r.metrics, 'mmc_coverage_ratio_rows'),
        bmc_mean: metricNumber(r.metrics, 'bmc_mean'),
        bmc_last_200_eras_mean: metricNumber(r.metrics, 'bmc_last_200_eras_mean'),
        corr_sharpe: metricNumber(r.metrics, 'corr_sharpe'),
        max_drawdown: metricNumber(r.metrics, 'max_drawdown'),
      }));
    const ensemblePoints = data.ensembles
      .filter(
        (e) =>
          metricNumber(e.metrics, 'corr_payout_mean') != null &&
          metricNumber(e.metrics, 'mmc_payout_mean') != null,
      )
      .map((e) => ({
        run_id: e.ensemble_id,
        config_name: e.name ?? 'ensemble',
        corr_payout_mean: metricNumber(e.metrics, 'corr_payout_mean') ?? 0,
        mmc_payout_mean: metricNumber(e.metrics, 'mmc_payout_mean') ?? 0,
        model_type: e.method ?? 'ensemble',
        target: 'ensemble',
        entity_type: 'ensemble' as const,
        mmc_coverage_ratio_rows: metricNumber(e.metrics, 'mmc_coverage_ratio_rows'),
        bmc_mean: metricNumber(e.metrics, 'bmc_mean'),
        bmc_last_200_eras_mean: metricNumber(e.metrics, 'bmc_last_200_eras_mean'),
        corr_sharpe: metricNumber(e.metrics, 'corr_sharpe'),
        max_drawdown: metricNumber(e.metrics, 'max_drawdown'),
      }));
    return [...runPoints, ...roundPoints, ...ensemblePoints];
  }, [data, configNameByRunId, hpoBestRunIds]);
  const targetAnalysisOptions = useMemo(() => {
    const counts = new Map<string, number>();
    for (const run of data.runs) {
      const target = nativeTargetKey(run);
      if (!target) continue;
      if (
        metricNumber(run.metrics, 'corr_mean') == null ||
        metricNumber(run.metrics, 'mmc_mean') == null
      ) {
        continue;
      }
      counts.set(target, (counts.get(target) ?? 0) + 1);
    }
    return [...counts.entries()]
      .sort((a, b) => {
        if (b[1] !== a[1]) return b[1] - a[1];
        return a[0].localeCompare(b[0]);
      })
      .map(
        ([value]): SelectOption => ({
          value,
          label: formatTargetOptionLabel(value),
        }),
      );
  }, [data]);
  const targetAnalysisRuns = useMemo(() => {
    if (!selectedTargetAnalysisTarget) return [];
    return data.runs
      .filter((run) => nativeTargetKey(run) === selectedTargetAnalysisTarget)
      .filter(
        (run) =>
          metricNumber(run.metrics, 'corr_mean') != null &&
          metricNumber(run.metrics, 'mmc_mean') != null,
      )
      .map((run) => ({
        run_id: run.run_id,
        config_name:
          configNameByRunId.get(run.run_id) ??
          run.run_name ??
          `${run.model_type ?? 'unknown'} · ${formatTargetOptionLabel(selectedTargetAnalysisTarget)}`,
        corr_mean: metricNumber(run.metrics, 'corr_mean') ?? 0,
        mmc_mean: metricNumber(run.metrics, 'mmc_mean') ?? 0,
        model_type: run.model_type ?? 'unknown',
        seed: run.seed,
        target: selectedTargetAnalysisTarget,
        entity_type: hpoBestRunIds.has(run.run_id) ? ('hpo_best' as const) : ('run' as const),
        mmc_coverage_ratio_rows: metricNumber(run.metrics, 'mmc_coverage_ratio_rows'),
        bmc_mean: metricNumber(run.metrics, 'bmc_mean'),
        bmc_last_200_eras_mean: metricNumber(run.metrics, 'bmc_last_200_eras_mean'),
        corr_sharpe: metricNumber(run.metrics, 'corr_sharpe'),
        max_drawdown: metricNumber(run.metrics, 'max_drawdown'),
      }));
  }, [selectedTargetAnalysisTarget, data, configNameByRunId, hpoBestRunIds]);
  const filteredConfigs = useMemo(() => {
    const query = configQuery.trim().toLowerCase();
    return configItems.filter((item) => {
      if (!query) return true;
      const haystack = [
        item.relative_path,
        item.summary.run_id ?? '',
        item.summary.model_type ?? '',
        item.summary.target ?? '',
        item.summary.target_payout ?? '',
        item.summary.feature_set ?? '',
      ]
        .join(' ')
        .toLowerCase();
      return haystack.includes(query);
    });
  }, [configQuery, configItems]);
  const latestStageEvent = useMemo(() => {
    for (let i = jobEvents.length - 1; i >= 0; i -= 1) {
      if (jobEvents[i].event_type === 'stage_update') return jobEvents[i];
    }
    return null;
  }, [jobEvents]);
  const latestMetricEvent = useMemo(() => {
    for (let i = jobEvents.length - 1; i >= 0; i -= 1) {
      if (jobEvents[i].event_type === 'metric_update') return jobEvents[i];
    }
    return null;
  }, [jobEvents]);
  const latestSample = useMemo(() => {
    return latestMonitorSample(jobSamples);
  }, [jobSamples]);
  const sampleAverages = useMemo(() => {
    return monitorSampleAverages(jobSamples, 30);
  }, [jobSamples]);
  const telemetryMessage = useMemo(() => sampleStatusMessage(latestSample), [latestSample]);
  const activeJobs = useMemo(
    () => runJobs.filter((j) => !TERMINAL_JOB_STATUSES.has(j.status)),
    [runJobs],
  );
  const terminalJobs = useMemo(
    () => runJobs.filter((j) => TERMINAL_JOB_STATUSES.has(j.status)),
    [runJobs],
  );
  const _elementRef = useElementRef<HTMLDivElement>((next) => {
    analysisShell = next;
    updateAnalysisShell(analysisShell);
  });
  useEffect(() => {
    lastPageTab = pageTab;
  }, [pageTab]);
  useEffect(() => {
    const tab = page.url.searchParams.get('tab');
    if (tab === 'analysis' || tab === 'research' || tab === 'progress' || tab === 'runops') {
      pageTab = tab;
      updatePageTab(pageTab);
    }
  }, [page]);
  useEffect(() => {
    const experimentId = data.experiment.experiment_id;
    runOpsHiddenColumns = new Set(
      unity
        ? UNITY_ALL_METRICS.filter(
            (key) => !(UNITY_MAIN_METRICS as readonly string[]).includes(key),
          )
        : [],
    );
    updateRunOpsHiddenColumns(runOpsHiddenColumns);
    runOpsHeatmapEnabled = true;
    updateRunOpsHeatmapEnabled(runOpsHeatmapEnabled);
    selectedOp = null;
    updateSelectedOp(selectedOp);
    runLifecycles = new Map();
    updateRunLifecycles(runLifecycles);
    configsRefreshGenerationRef.current += 1;
    jobsRefreshGenerationRef.current += 1;
    jobsBusy = false;
    updateJobsBusy(jobsBusy);
    if (typeof window === 'undefined') return;
    try {
      const raw = window.localStorage.getItem(runOpsColumnsStorageKey(experimentId));
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          runOpsHiddenColumns = new Set(parsed.filter((key) => typeof key === 'string'));
          updateRunOpsHiddenColumns(runOpsHiddenColumns);
        }
      }
      const heatmapRaw = window.localStorage.getItem(runOpsHeatmapStorageKey(experimentId));
      if (heatmapRaw === '0' || heatmapRaw === 'false') {
        runOpsHeatmapEnabled = false;
        updateRunOpsHeatmapEnabled(runOpsHeatmapEnabled);
      }
    } catch {
      // localStorage might be unavailable or corrupted — fall back to defaults.
    }
  }, [data, unity]);
  useEffect(() => {
    if (!metricColumns.some((column) => column === sortColumn)) {
      sortColumn = (metricColumns[0] ?? DASHBOARD_KEY_METRICS[0]) as string;
      updateSortColumn(sortColumn);
      sortDirection = 'desc';
      updateSortDirection(sortDirection);
    }
  }, [metricColumns]);
  useEffect(() => {
    const options = targetAnalysisOptions;
    if (options.length === 0) {
      selectedTargetAnalysisTarget = '';
      updateSelectedTargetAnalysisTarget(selectedTargetAnalysisTarget);
      return;
    }
    if (!options.some((option) => option.value === selectedTargetAnalysisTarget)) {
      selectedTargetAnalysisTarget = options[0]?.value ?? '';
      updateSelectedTargetAnalysisTarget(selectedTargetAnalysisTarget);
    }
  }, [targetAnalysisOptions]);
  useEffect(() => {
    const loadedConfigs = data.configs.items ?? [];
    const loadedJobs = data.runJobs.items ?? [];
    const sortedLoadedJobs = sortedJobs(loadedJobs);
    configItems = loadedConfigs;
    updateConfigItems(configItems);
    configTotal = data.configs.total ?? loadedConfigs.length;
    updateConfigTotal(configTotal);
    runJobs = sortedLoadedJobs;
    updateRunJobs(runJobs);
    runJobsTotal = data.runJobs.total ?? loadedJobs.length;
    updateRunJobsTotal(runJobsTotal);
    selectedJobId = pickInitialJob(sortedLoadedJobs);
    updateSelectedJobId(selectedJobId);
    selectedJob = selectedJobId
      ? (sortedLoadedJobs.find((job) => job.job_id === selectedJobId) ?? null)
      : null;
    updateSelectedJob(selectedJob);
  }, [data, selectedJobId]);
  useEffect(() => {
    if (pageTab !== 'runops') return;
    if (runOpsView !== 'chart') return;
    if (selectedOp != null) return;
    const first = sortedOps[0];
    if (!first) return;
    selectedOp = {
      id: first.op_id,
      type: first.op_type,
    };
    updateSelectedOp(selectedOp);
  }, [pageTab, runOpsView, selectedOp, sortedOps]);
  useEffect(() => {
    if (typeof document === 'undefined') return;
    const updateVisibility = () => {
      documentVisible = document.visibilityState !== 'hidden';
      updateDocumentVisible(documentVisible);
    };
    updateVisibility();
    document.addEventListener('visibilitychange', updateVisibility);
    return () => document.removeEventListener('visibilitychange', updateVisibility);
  }, []);

  // --------------------------------------------------------------------------- //
  // Poll only the visible monitoring surface, one completed request at a time.
  // --------------------------------------------------------------------------- //
  useEffect(() => {
    void data.experiment.experiment_id;
    void data.source;
    if (pageTab !== 'progress' || bootstrapPending) return;
    const stop = startVisiblePolling(refreshProgressLifecycles, 3000);
    return () => {
      progressPollGenerationRef.current += 1;
      stop();
    };
  }, [data, pageTab, bootstrapPending]);
  useEffect(() => {
    void data.experiment.experiment_id;
    void data.source;
    if (!SHOW_RUNOPS_SIDEBAR || pageTab !== 'runops' || bootstrapPending) return;
    return startVisiblePolling(async (signal) => {
      if (streamState !== 'open')
        await refreshRunJobs({
          keepSelection: true,
          signal,
        });
    }, 4000);
  }, [data, pageTab, bootstrapPending]);
  useEffect(() => {
    if (!SHOW_RUNOPS_SIDEBAR || pageTab !== 'runops' || !documentVisible) return;
    const jobId = selectedJobId;
    void data.source;
    untrack(() => {
      void activateMonitor(jobId);
    });
    return () => {
      monitorGenerationRef.current += 1;
      closeMonitorStream();
    };
  }, [pageTab, documentVisible, selectedJobId, data]);
  return (() => {
    const opsControls = () => (
      <>
        <div
          className={[
            'flex items-center justify-between gap-3 border-b border-border px-4',
            'nui-164itu6',
          ]
            .filter(Boolean)
            .join(' ')}
          style={{
            height: '56px',
          }}
        >
          <div className="nui-164itu6">
            <h2
              className={['text-sm font-semibold leading-tight', 'nui-164itu6']
                .filter(Boolean)
                .join(' ')}
            >
              {'Ops'}
            </h2>
            <p
              className={['text-[11px] text-muted-foreground tabular-nums', 'nui-164itu6']
                .filter(Boolean)
                .join(' ')}
            >
              {sortedOps.length}
              {' total'}
            </p>
          </div>
          <div className={['flex items-center gap-2', 'nui-164itu6'].filter(Boolean).join(' ')}>
            <div className={['flex flex-col gap-[4px]', 'nui-164itu6'].filter(Boolean).join(' ')}>
              <Button
                variant="control"
                type="button"
                aria-label={runOpsHeatmapEnabled ? 'Disable heatmap tint' : 'Enable heatmap tint'}
                aria-pressed={runOpsHeatmapEnabled}
                title={runOpsHeatmapEnabled ? 'Heatmap on' : 'Heatmap off'}
                onClick={toggleHeatmap}
                className={[
                  `inline-flex h-[18px] w-[34px] items-center justify-center rounded-full border text-muted-foreground transition-colors ${runOpsHeatmapEnabled ? 'border-white/25 text-foreground' : 'border-white/15 hover:text-foreground hover:bg-white/10'}`,
                  'nui-164itu6',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {runOpsHeatmapEnabled ? (
                  <span
                    className={['flex items-center gap-[3px]', 'nui-164itu6']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <span
                      className={['h-[6px] w-[6px] rounded-full', 'nui-164itu6']
                        .filter(Boolean)
                        .join(' ')}
                      style={{
                        backgroundColor: 'rgba(239, 68, 68, 0.7)',
                      }}
                    ></span>
                    <span
                      className={['h-[6px] w-[6px] rounded-full', 'nui-164itu6']
                        .filter(Boolean)
                        .join(' ')}
                      style={{
                        backgroundColor: 'rgba(34, 197, 94, 0.7)',
                      }}
                    ></span>
                  </span>
                ) : (
                  <span
                    className={['flex items-center gap-[3px]', 'nui-164itu6']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <span
                      className={[
                        'h-[6px] w-[6px] rounded-full border border-muted-foreground/40',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    ></span>
                    <span
                      className={[
                        'h-[6px] w-[6px] rounded-full border border-muted-foreground/40',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    ></span>
                  </span>
                )}
              </Button>
              <div
                data-column-picker={true}
                className={['relative', 'nui-164itu6'].filter(Boolean).join(' ')}
              >
                <Button
                  variant="control"
                  type="button"
                  aria-label="Toggle column visibility"
                  aria-expanded={runOpsColumnPickerOpen}
                  onClick={() => {
                    runOpsColumnPickerOpen = !runOpsColumnPickerOpen;
                    updateRunOpsColumnPickerOpen(runOpsColumnPickerOpen);
                    return runOpsColumnPickerOpen;
                  }}
                  className={[
                    'inline-flex h-[18px] w-[34px] items-center justify-center rounded-full border border-white/15 text-muted-foreground hover:text-foreground hover:bg-white/10 transition-colors',
                    'nui-164itu6',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <svg
                    viewBox="0 0 16 16"
                    aria-hidden="true"
                    className={['h-[10px] w-[10px]', 'nui-164itu6'].filter(Boolean).join(' ')}
                  >
                    <circle
                      cx="3"
                      cy="8"
                      r="1.4"
                      fill="currentColor"
                      className="nui-164itu6"
                    ></circle>
                    <circle
                      cx="8"
                      cy="8"
                      r="1.4"
                      fill="currentColor"
                      className="nui-164itu6"
                    ></circle>
                    <circle
                      cx="13"
                      cy="8"
                      r="1.4"
                      fill="currentColor"
                      className="nui-164itu6"
                    ></circle>
                  </svg>
                </Button>
                {runOpsColumnPickerOpen ? (
                  <fieldset
                    aria-label="Metric columns"
                    className={[
                      'absolute -left-20 top-full z-40 mt-2 w-56 max-h-80 overflow-auto rounded-lg border border-border bg-card shadow-lg p-2 text-xs',
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <div
                      className={[
                        'px-2 pt-1 pb-2 text-[10px] uppercase tracking-wider text-muted-foreground',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Columns'}
                    </div>
                    {allMetricColumns.length
                      ? Array.from(allMetricColumns).map((col, __index) => (
                          <Fragment key={col}>
                            {(() => {
                              const visible = !runOpsHiddenColumns.has(col);
                              return (
                                <label
                                  title={metricDescription(col, fncFeatureCount)}
                                  className={[
                                    'flex items-center gap-2 rounded px-2 py-1 cursor-pointer hover:bg-white/5',
                                    'nui-164itu6',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <Input
                                    type="checkbox"
                                    checked={visible}
                                    onChange={(e) =>
                                      setColumnVisibility(
                                        col,
                                        (e.currentTarget as HTMLInputElement).checked,
                                      )
                                    }
                                    className={['h-3 w-3 accent-white', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  />
                                  <span
                                    className={['tabular-nums', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {metricShortLabel(col)}
                                  </span>
                                </label>
                              );
                            })()}
                          </Fragment>
                        ))
                      : null}
                  </fieldset>
                ) : null}
              </div>
            </div>
            <section
              aria-label="Ops view"
              className={['pill-tabs', 'nui-164itu6'].filter(Boolean).join(' ')}
            >
              {['table', 'chart'].length
                ? Array.from(['table', 'chart']).map((view, __index) => (
                    <Fragment key={view}>
                      <Button
                        variant="control"
                        type="button"
                        onClick={() => {
                          runOpsView = view as 'table' | 'chart';
                          updateRunOpsView(runOpsView);
                          return runOpsView;
                        }}
                        className={[
                          `pill-tab pill-tab-sm ${runOpsView === view ? 'pill-tab-active' : ''}`,
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {view}
                      </Button>
                    </Fragment>
                  ))
                : null}
            </section>
          </div>
        </div>
      </>
    );
    const operationButton = (op: Operation) =>
      (() => {
        const isSelected = selectedOp?.id === op.op_id && selectedOp?.type === op.op_type;
        return (
          <Button
            variant="control"
            type="button"
            aria-pressed={isSelected}
            title={`${op.name} · ${op.status ?? 'Status unavailable'}`}
            onClick={() => selectOperationAndShowDetail(op)}
            className={[
              `block w-full border-l-2 px-4 text-left transition-colors hover:bg-muted/20 ${isSelected ? 'border-l-primary bg-primary/10 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.05)]' : 'border-l-transparent'}`,
              'nui-164itu6',
            ]
              .filter(Boolean)
              .join(' ')}
            style={{
              height: '56px',
            }}
          >
            <div className={['flex items-center gap-2', 'nui-164itu6'].filter(Boolean).join(' ')}>
              <span
                className={[
                  `inline-flex rounded px-1.5 py-0.5 text-[9px] uppercase tracking-wide ${op.status?.toUpperCase() === 'FAILED' ? 'bg-red-500/20 text-red-300' : opTypeBadgeClass(op.op_type)}`,
                  'nui-164itu6',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {op.status?.toUpperCase() === 'FAILED' ? 'Failed' : opTypeLabel(op.op_type)}
              </span>
              <div className={['min-w-0 flex-1', 'nui-164itu6'].filter(Boolean).join(' ')}>
                <div
                  className={[
                    'truncate font-mono text-[12px] font-medium tabular-nums',
                    'nui-164itu6',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {shortId(op.op_id, 12)}
                </div>
                <div
                  className={['mt-0.5 truncate text-[10px] text-muted-foreground', 'nui-164itu6']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {op.model_type}
                  {' · '}
                  {op.target}
                  {' · '}
                  {op.feature_set}
                </div>
              </div>
            </div>
          </Button>
        );
      })();
    const opsRail = () => (
      <>
        <div
          className={[
            'w-[280px] flex-shrink-0 flex flex-col border-r border-border bg-card',
            'nui-164itu6',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          {renderSlot(opsControls)}
          <div
            className={['flex-1 min-h-0 overflow-auto divide-y divide-border/50', 'nui-164itu6']
              .filter(Boolean)
              .join(' ')}
          >
            {sortedOps.length ? (
              Array.from(sortedOps).map((op, __index) => (
                <Fragment key={`${op.op_type}:${op.op_id}`}>
                  {renderSlot(operationButton, op)}
                </Fragment>
              ))
            ) : (
              <div
                className={['px-4 py-6 text-sm text-muted-foreground', 'nui-164itu6']
                  .filter(Boolean)
                  .join(' ')}
              >
                {'No ops available.'}
              </div>
            )}
          </div>
        </div>
      </>
    );
    return (
      <>
        <WindowEvents
          onkeydown={(event) => {
            if (event.key === 'Escape') {
              runOpsColumnPickerOpen = false;
              updateRunOpsColumnPickerOpen(runOpsColumnPickerOpen);
            }
          }}
          onclick={(event) => {
            if (event.target instanceof Element && !event.target.closest('[data-column-picker]')) {
              runOpsColumnPickerOpen = false;
              updateRunOpsColumnPickerOpen(runOpsColumnPickerOpen);
            }
          }}
        />
        <div
          className={[
            'experiment-detail-theme -mx-8 -mt-14 md:-mt-8 -mb-8 flex flex-col h-screen',
            'nui-164itu6',
          ]
            .filter(Boolean)
            .join(' ')}
        >
          <div
            className={[
              'analysis-top-toolbar flex flex-col items-stretch gap-1 border-b border-border flex-shrink-0 px-4 py-2 md:flex-row md:items-center md:justify-between md:gap-4 md:px-8 md:py-0',
              'nui-164itu6',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            <div
              className={['flex min-w-0 items-center gap-3 pl-10 md:flex-1 md:pl-0', 'nui-164itu6']
                .filter(Boolean)
                .join(' ')}
            >
              <AppLink
                href={experimentsHomeHref()}
                aria-label="Back to experiments"
                title="Back to experiments"
                className="experiment-back-link"
              >
                <svg
                  aria-hidden="true"
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                >
                  <path d="m15 18-6-6 6-6" />
                </svg>
                <span>{'Experiments'}</span>
              </AppLink>
              <Button
                variant="control"
                type="button"
                aria-label="Live run status"
                aria-expanded={liveRunsExpanded}
                aria-controls={livePanelId}
                title={liveRunsExpanded ? 'Hide live run status' : 'Show live run status'}
                onClick={() => {
                  liveRunsExpanded = !liveRunsExpanded;
                  updateLiveRunsExpanded(liveRunsExpanded);
                  return liveRunsExpanded;
                }}
                className={['live-status-toggle', liveRunsExpanded ? 'expanded' : '', 'nui-164itu6']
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
                  className="nui-164itu6"
                >
                  <path d="m6 9 6 6 6-6" className="nui-164itu6"></path>
                </svg>
                <span className="nui-164itu6">{'Live'}</span>
              </Button>
              <div className={['min-w-0 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}>
                <div
                  className={['truncate text-sm font-semibold text-foreground', 'nui-164itu6']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {data.experiment.name}
                </div>
                <div
                  className={[
                    'mt-1 flex items-center gap-2 text-[10px] uppercase tracking-[0.24em] text-muted-foreground',
                    'nui-164itu6',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <span className={['truncate', 'nui-164itu6'].filter(Boolean).join(' ')}>
                    {data.experiment.experiment_id}
                  </span>
                  <span
                    className={[
                      'shrink-0 rounded border border-border/70 px-1.5 py-0.5 tracking-[0.18em]',
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {sourceLabel}
                  </span>
                </div>
              </div>
            </div>
            <section
              aria-label="Experiment section"
              className={['pill-tabs w-full justify-between md:w-auto', 'nui-164itu6']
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
                        onClick={() => selectPageTab(key as PageTab)}
                        className={[
                          `pill-tab ${pageTab === key ? 'pill-tab-active' : ''}`,
                          'nui-164itu6',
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
          <ExperimentLiveRuns
            experimentId={data.experiment.experiment_id}
            source={data.source}
            panelId={livePanelId}
            expanded={liveRunsExpanded}
            onExpandedChange={(next) => {
              liveRunsExpanded = next;
              updateLiveRunsExpanded(liveRunsExpanded);
            }}
          ></ExperimentLiveRuns>
          {data.loadWarnings.length ? (
            <div
              role="alert"
              className={[
                'shrink-0 border-b border-amber-400/30 bg-amber-400/5 px-6 py-3 text-xs text-amber-300',
                'nui-164itu6',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              <p className="nui-164itu6">
                {'Some experiment sections are unavailable. Counts and charts may be incomplete.'}
              </p>
              {data.loadWarnings.length
                ? Array.from(data.loadWarnings).map((warning, __index) => (
                    <Fragment key={__index}>
                      <p className={['mt-1', 'nui-164itu6'].filter(Boolean).join(' ')}>{warning}</p>
                    </Fragment>
                  ))
                : null}
              <Button
                variant="control"
                type="button"
                onClick={() => window.location.reload()}
                className={['mt-2 underline underline-offset-4', 'nui-164itu6']
                  .filter(Boolean)
                  .join(' ')}
              >
                {'Reload experiment'}
              </Button>
            </div>
          ) : null}
          {sectionPending ? (
            <div
              className={[
                'grid min-h-0 flex-1 gap-5 overflow-y-auto p-5 lg:grid-cols-2',
                'nui-164itu6',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              <LoadingState
                variant={pageTab === 'analysis' ? 'chart' : 'table'}
                label={`Loading ${pageTab === 'runops' ? 'run operations' : pageTab}`}
              ></LoadingState>
              <LoadingState
                variant="document"
                label="Loading saved artifacts"
                rows={8}
              ></LoadingState>
            </div>
          ) : pageTab === 'analysis' ? (
            <div
              ref={_elementRef}
              className={[
                'analysis-shell flex flex-1 min-h-0 min-w-0',
                paneDrag !== null ? 'resizing' : '',
                'nui-164itu6',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              <div
                id={analysisReaderId}
                className={['analysis-reader-pane min-h-0 min-w-0 overflow-x-hidden', 'nui-164itu6']
                  .filter(Boolean)
                  .join(' ')}
                style={{
                  flex: `0 0 ${readerWidth}%`,
                }}
              >
                <MarkdownDoc
                  borderless={true}
                  label="Experiment"
                  linkCurrentPath="EXPERIMENT.md"
                  experimentHref={withSourceHref(
                    `/experiments/${encodeURIComponent(data.experiment.experiment_id)}`,
                    data.source,
                  )}
                  load={loadExperimentDoc}
                  variant="experiment"
                  experimentContext={experimentDocContext}
                  readOnly={readOnly}
                  readOnlyMessage=""
                ></MarkdownDoc>
              </div>
              <section
                aria-label="Charts wrapper"
                className={['relative flex-1 min-h-0 min-w-0 p-4', 'nui-164itu6']
                  .filter(Boolean)
                  .join(' ')}
              >
                {/* biome-ignore lint/a11y/useSemanticElements: Interactive splitter, not a document thematic break. */}
                <div
                  role="separator"
                  tabIndex={0}
                  aria-label="Resize chart pane"
                  aria-orientation="vertical"
                  aria-controls={analysisReaderId}
                  aria-valuemin={25}
                  aria-valuemax={75}
                  aria-valuenow={Math.round(readerWidth)}
                  aria-valuetext={`${Math.round(readerWidth)} percent document width`}
                  title="Drag to resize · arrow keys to adjust · double-click to reset"
                  onPointerDown={startPaneDrag}
                  onPointerMove={movePaneDrag}
                  onPointerUp={endPaneDrag}
                  onPointerCancel={endPaneDrag}
                  onLostPointerCapture={() => {
                    paneDrag = null;
                    updatePaneDrag(paneDrag);
                    return paneDrag;
                  }}
                  onKeyDown={resizePaneWithKeyboard}
                  onDoubleClick={() => {
                    readerWidth = 50;
                    updateReaderWidth(readerWidth);
                    return readerWidth;
                  }}
                  className={['pane-resize-handle', 'nui-164itu6'].filter(Boolean).join(' ')}
                >
                  <span aria-hidden="true" className="nui-164itu6">
                    {'⋮'}
                  </span>
                </div>
                {unity ? (
                  <KeyedContent
                    identity={`${data.experiment.experiment_id}:${data.source.source_kind}:${data.source.source_id}`}
                  >
                    <UnityAnalysis
                      experimentId={data.experiment.experiment_id}
                      runs={data.runs}
                      roundResults={data.roundResults}
                      source={data.source}
                    ></UnityAnalysis>
                  </KeyedContent>
                ) : (
                  <section
                    aria-label="Charts section"
                    className={[
                      'bg-card border border-border rounded-lg h-full flex flex-col',
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <div
                      className={[
                        'flex items-center justify-between border-b border-border px-5 pt-3 pb-0 flex-shrink-0',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <section
                        aria-label="Chart view"
                        className={['pill-tabs', 'nui-164itu6'].filter(Boolean).join(' ')}
                      >
                        {chartViews.length
                          ? Array.from(chartViews).map(([key, label], __index) => (
                              <Fragment key={key}>
                                <Button
                                  variant="control"
                                  type="button"
                                  onClick={() => {
                                    chartTab = key;
                                    updateChartTab(chartTab);
                                    return chartTab;
                                  }}
                                  className={[
                                    `pill-tab pill-tab-sm ${chartTab === key ? 'pill-tab-active' : ''}`,
                                    'nui-164itu6',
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
                      {!unity && chartTab === 'charts' ? (
                        <div
                          className={[
                            'flex rounded-md border border-border overflow-hidden text-[10px]',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {[
                            ['last200', 'BMC Last 200'],
                            ['full', 'BMC Mean'],
                          ].length
                            ? Array.from([
                                ['last200', 'BMC Last 200'],
                                ['full', 'BMC Mean'],
                              ]).map(([mode, label], __index) => (
                                <Fragment key={mode}>
                                  <Button
                                    variant="control"
                                    type="button"
                                    onClick={() => {
                                      benchmarkSimilarityBmcMode = mode as 'last200' | 'full';
                                      updateBenchmarkSimilarityBmcMode(benchmarkSimilarityBmcMode);
                                      return benchmarkSimilarityBmcMode;
                                    }}
                                    className={[
                                      `px-2 py-0.5 transition-colors ${benchmarkSimilarityBmcMode === mode ? 'bg-primary text-primary-foreground' : 'bg-muted/40 text-muted-foreground hover:text-foreground'}`,
                                      'nui-164itu6',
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
                      ) : !unity && chartTab === 'composite' ? (
                        <div
                          className={[
                            'flex rounded-md border border-border overflow-hidden text-[10px]',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {PARETO_COLOR_MODES.length
                            ? Array.from(PARETO_COLOR_MODES).map((mode, __index) => (
                                <Fragment key={mode}>
                                  <Button
                                    variant="control"
                                    type="button"
                                    onClick={() => {
                                      paretoColorMode = mode;
                                      updateParetoColorMode(paretoColorMode);
                                      return paretoColorMode;
                                    }}
                                    className={[
                                      `px-2 py-0.5 transition-colors ${paretoColorMode === mode ? 'bg-primary text-primary-foreground' : 'bg-muted/40 text-muted-foreground hover:text-foreground'}`,
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {PARETO_COLOR_MODE_LABELS[mode]}
                                  </Button>
                                </Fragment>
                              ))
                            : null}
                        </div>
                      ) : chartTab === 'target-analysis' ? (
                        <div className={['w-48', 'nui-164itu6'].filter(Boolean).join(' ')}>
                          <Select
                            options={targetAnalysisOptions}
                            value={selectedTargetAnalysisTarget}
                            onValueChange={(next) => {
                              selectedTargetAnalysisTarget = next;
                              updateSelectedTargetAnalysisTarget(selectedTargetAnalysisTarget);
                            }}
                            placeholder="Select target"
                            size="xs"
                            align="right"
                            ariaLabel="Target analysis target"
                          ></Select>
                        </div>
                      ) : null}
                    </div>
                    <div
                      className={['flex-1 min-h-0 p-5', 'nui-164itu6'].filter(Boolean).join(' ')}
                    >
                      {chartTab === 'charts' ? (
                        <div
                          className={['flex flex-col h-full min-h-0', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <div
                            className={['mb-3 flex-shrink-0', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <h3
                              className={[
                                'text-xs uppercase tracking-wider text-muted-foreground font-medium',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {benchmarkSimilarityBmcMode === 'full'
                                ? 'BMC Mean vs Corr With Benchmark'
                                : 'BMC Last 200 vs Corr With Benchmark'}
                            </h3>
                          </div>
                          {benchmarkSimilarityPoints.length > 0 ? (
                            <MetricComparisonChart
                              points={benchmarkSimilarityPoints.map((point) => ({
                                ...point,
                                x: point.corr_with_benchmark,
                                y:
                                  benchmarkSimilarityBmcMode === 'full'
                                    ? point.bmc_mean
                                    : point.bmc_last_200_eras_mean,
                              }))}
                              xLabel="Corr vs Benchmark"
                              yLabel={
                                benchmarkSimilarityBmcMode === 'full'
                                  ? 'BMC Mean (Full Run)'
                                  : 'BMC Mean (Last 200 Eras)'
                              }
                              chartLabel="Benchmark similarity chart"
                              className="h-full"
                            ></MetricComparisonChart>
                          ) : (
                            <div
                              className={[
                                'flex h-full items-center justify-center text-muted-foreground text-sm',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' No benchmark-similarity data available. '}
                            </div>
                          )}
                        </div>
                      ) : chartTab === 'composite' ? (
                        <div
                          className={['flex h-full min-h-0 flex-col', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <div
                            className={['mb-3 flex-shrink-0', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <p
                              className={['text-xs text-muted-foreground', 'nui-164itu6']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {
                                ' Historical proxy from CORR (Payout Target) and MMC (Payout Target). Research-only; not a live payout forecast. '
                              }
                            </p>
                            <p
                              className={[
                                'mt-1 text-xs text-muted-foreground font-mono',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' Iso-lines: payout proxy = '}
                              {PARETO_CORR_WEIGHT.toFixed(2)}
                              {'*CORR_payout + '}
                              {PARETO_MMC_WEIGHT.toFixed(2)}
                              {'*MMC_payout '}
                            </p>
                          </div>
                          {paretoRuns.length > 0 ? (
                            <ParetoChart
                              runs={paretoRuns}
                              colorMode={paretoColorMode}
                              corrWeight={PARETO_CORR_WEIGHT}
                              mmcWeight={PARETO_MMC_WEIGHT}
                              showIsoLines={true}
                              className="h-full"
                            ></ParetoChart>
                          ) : (
                            <div
                              className={[
                                'flex h-full items-center justify-center text-muted-foreground text-sm',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' No payout-target CORR/MMC data available for payout proxy view. '}
                            </div>
                          )}
                        </div>
                      ) : (
                        <div
                          className={['flex h-full min-h-0 flex-col', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <div
                            className={['mb-3 flex-shrink-0', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <p
                              className={['text-xs text-muted-foreground', 'nui-164itu6']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' Native CORR vs MMC for runs sharing the selected target. '}
                            </p>
                          </div>
                          {targetAnalysisOptions.length === 0 ? (
                            <div
                              className={[
                                'flex h-full items-center justify-center text-muted-foreground text-sm',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' No native CORR/MMC target data available. '}
                            </div>
                          ) : targetAnalysisRuns.length > 0 ? (
                            <ParetoChart
                              runs={targetAnalysisRuns}
                              metricMode="native"
                              showIsoLines={false}
                              className="h-full"
                            ></ParetoChart>
                          ) : (
                            <div
                              className={[
                                'flex h-full items-center justify-center text-muted-foreground text-sm',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' No native CORR/MMC runs available for this target. '}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </section>
                )}
              </section>
            </div>
          ) : pageTab === 'research' ? (
            <KeyedContent
              identity={`${data.experiment.experiment_id}:${data.source.source_kind}:${data.source.source_id}`}
            >
              <AsyncContent
                value={_modulePromise}
                pending={<LoadingState variant="document" label="Loading research"></LoadingState>}
                rejected={(_error) => (
                  <>
                    <LoadError message="This panel could not be loaded."></LoadError>
                  </>
                )}
              >
                {({ default: ResearchPanel }) => (
                  <>
                    <ResearchPanel
                      experimentId={data.experiment.experiment_id}
                      source={data.source}
                      documentPath={page.url.searchParams.get('document')}
                    ></ResearchPanel>
                  </>
                )}
              </AsyncContent>
            </KeyedContent>
          ) : pageTab === 'progress' ? (
            (() => {
              const inFlightCount = progressCounts.queued + progressCounts.training;
              const completionPercent =
                progressCounts.total > 0
                  ? Math.round((progressCounts.completed / progressCounts.total) * 100)
                  : 0;
              return (
                <div
                  className={['flex-1 min-h-0 px-6 py-4 overflow-auto', 'nui-164itu6']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div className={['space-y-4', 'nui-164itu6'].filter(Boolean).join(' ')}>
                    <div
                      className={[
                        'rounded-lg border border-border bg-card px-5 py-4 space-y-3',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <div
                        className={['flex flex-wrap items-center gap-4', 'nui-164itu6']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <div
                          className={['flex items-baseline gap-2 tabular-nums', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['text-2xl font-semibold', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {progressCounts.completed}
                          </span>
                          <span
                            className={['text-sm text-muted-foreground', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'/ '}
                            {progressCounts.total}
                            {' completed'}
                          </span>
                        </div>
                        <div
                          className={[
                            'flex-1 min-w-[12rem] h-2 rounded-full bg-white/5 overflow-hidden',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <div
                            className={['h-full bg-primary transition-[width]', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                            style={{
                              width: `${completionPercent}%`,
                            }}
                          ></div>
                        </div>
                        <div
                          className={['text-sm tabular-nums text-muted-foreground', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {completionPercent}
                          {'%'}
                        </div>
                      </div>
                      <div
                        className={[
                          'flex flex-wrap items-center gap-x-4 gap-y-1 text-xs',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <span
                          className={[
                            progressCounts.not_started > 0
                              ? 'text-foreground'
                              : 'text-muted-foreground/60',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['tabular-nums', 'nui-164itu6'].filter(Boolean).join(' ')}
                          >
                            {progressCounts.not_started}
                          </span>
                          {' not started '}
                        </span>
                        <span
                          className={[
                            inFlightCount > 0 ? 'text-sky-300' : 'text-muted-foreground/60',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['tabular-nums', 'nui-164itu6'].filter(Boolean).join(' ')}
                          >
                            {inFlightCount}
                          </span>
                          {' in flight '}
                        </span>
                        <span
                          className={[
                            progressCounts.failed > 0
                              ? 'text-negative'
                              : 'text-muted-foreground/60',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['tabular-nums', 'nui-164itu6'].filter(Boolean).join(' ')}
                          >
                            {progressCounts.failed}
                          </span>
                          {' failed '}
                        </span>
                        {progressCounts.canceled > 0 ? (
                          <span
                            className={['text-amber-300', 'nui-164itu6'].filter(Boolean).join(' ')}
                          >
                            <span
                              className={['tabular-nums', 'nui-164itu6'].filter(Boolean).join(' ')}
                            >
                              {progressCounts.canceled}
                            </span>
                            {' canceled '}
                          </span>
                        ) : null}
                        {progressCounts.stale > 0 ? (
                          <span
                            className={['text-muted-foreground', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <span
                              className={['tabular-nums', 'nui-164itu6'].filter(Boolean).join(' ')}
                            >
                              {progressCounts.stale}
                            </span>
                            {' stale '}
                          </span>
                        ) : null}
                      </div>
                      {nextPendingRow ? (
                        <div
                          className={['text-xs text-muted-foreground', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['uppercase tracking-wide', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Next pending'}
                          </span>
                          <span
                            className={['mx-2 text-muted-foreground/50', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'·'}
                          </span>
                          <span
                            className={['font-mono text-foreground', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {fileName(nextPendingRow.relative_path)}
                          </span>
                          <span
                            className={['mx-2 text-muted-foreground/50', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'·'}
                          </span>
                          <span className="nui-164itu6">
                            {nextPendingRow.model_type}
                            {' · '}
                            {nextPendingRow.target}
                            {' · '}
                            {nextPendingRow.feature_set}
                          </span>
                        </div>
                      ) : null}
                    </div>
                    {nextAttentionRow ? (
                      <div
                        className={[
                          'rounded-lg border border-negative/40 bg-negative/5 px-4 py-3',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <div
                          className={[
                            'text-[11px] uppercase tracking-wide text-negative',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'Needs attention'}
                        </div>
                        <div
                          className={['mt-1 font-mono text-sm', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {fileName(nextAttentionRow.relative_path)}
                        </div>
                        <div
                          className={['mt-0.5 text-xs text-muted-foreground', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {progressStatusLabel(nextAttentionRow.status)}
                          {' · last job '}
                          {nextAttentionRow.job_id ? shortId(nextAttentionRow.job_id, 12) : '-'}
                        </div>
                      </div>
                    ) : null}
                    <div
                      className={[
                        'rounded-lg border border-border bg-card overflow-hidden',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <div
                        className={[
                          'flex items-center gap-3 border-b border-border px-4 py-3',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <div className="nui-164itu6">
                          <h2
                            className={['text-sm font-semibold', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Config Status'}
                          </h2>
                          <p
                            className={['text-xs text-muted-foreground', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {
                              'Live lifecycle state for the latest known attempt per config, with progress for queued and training runs.'
                            }
                          </p>
                        </div>
                        <Input
                          type="text"
                          aria-label="Search configs"
                          placeholder="Search configs"
                          value={progressQuery}
                          onChange={(event) => {
                            const next = event.currentTarget.value;
                            progressQuery = next;
                            updateProgressQuery(progressQuery);
                          }}
                          className={[
                            'ml-auto w-full max-w-sm rounded-md border border-border/60 bg-background/60 px-3 py-1.5 text-[12px] placeholder:text-muted-foreground/80',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        />
                      </div>
                      <div className={['overflow-auto', 'nui-164itu6'].filter(Boolean).join(' ')}>
                        <Table
                          className={['w-full text-sm', 'nui-164itu6'].filter(Boolean).join(' ')}
                        >
                          <TableHeader
                            className={['sticky top-0 z-10 bg-card', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <TableRow
                              className={[
                                'border-b border-border/60 text-left text-[11px] uppercase tracking-wide text-muted-foreground',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <TableHead
                                className={['px-4 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                {'Status'}
                              </TableHead>
                              <TableHead
                                className={['px-4 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                {'Config'}
                              </TableHead>
                              <TableHead
                                className={['px-4 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                {'Model'}
                              </TableHead>
                              <TableHead
                                className={['px-4 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                {'Target'}
                              </TableHead>
                              <TableHead
                                className={['px-4 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                {'Features'}
                              </TableHead>
                              <TableHead
                                className={['px-4 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                {'Run'}
                              </TableHead>
                              <TableHead
                                className={['px-4 py-2', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                {'Last Update'}
                              </TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody
                            className={['divide-y divide-border/50', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {filteredProgressRows.length ? (
                              Array.from(filteredProgressRows).map((row, __index) => (
                                <Fragment key={row.config_id}>
                                  <TableRow
                                    className={['hover:bg-muted/15', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <TableCell
                                      className={['px-4 py-2.5 min-w-[220px]', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <span
                                        className={[
                                          `inline-flex rounded px-2 py-0.5 text-[10px] font-medium uppercase ${progressStatusClass(row.status)}`,
                                          'nui-164itu6',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {progressStatusLabel(row.status)}
                                      </span>
                                      {row.status === 'queued' || row.status === 'training' ? (
                                        <>
                                          <div
                                            className={[
                                              'mt-2 h-2 overflow-hidden rounded-full bg-muted/60',
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            <div
                                              className={[
                                                'h-full rounded-full bg-sky-400 transition-[width] duration-500',
                                                'nui-164itu6',
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                              style={{
                                                ...parseStyle(
                                                  `width: ${progressBarWidth(row.progress_percent)}`,
                                                ),
                                              }}
                                            ></div>
                                          </div>
                                          <div
                                            className={[
                                              'mt-1 text-[11px] text-muted-foreground',
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {row.progress_label ??
                                              'Waiting for lifecycle progress...'}
                                            {row.progress_percent != null ? (
                                              <span
                                                className={['ml-1 tabular-nums', 'nui-164itu6']
                                                  .filter(Boolean)
                                                  .join(' ')}
                                              >
                                                {Math.round(row.progress_percent)}
                                                {'%'}
                                              </span>
                                            ) : null}
                                          </div>
                                        </>
                                      ) : null}
                                      {row.current_stage ? (
                                        <div
                                          className={[
                                            'mt-1 text-[11px] text-muted-foreground font-mono',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {row.current_stage}
                                        </div>
                                      ) : null}
                                    </TableCell>
                                    <TableCell
                                      className={['px-4 py-2.5', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <div
                                        className={['font-mono text-[12px]', 'nui-164itu6']
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {fileName(row.relative_path)}
                                      </div>
                                      <div
                                        className={[
                                          'text-[11px] text-muted-foreground',
                                          'nui-164itu6',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {row.relative_path}
                                      </div>
                                    </TableCell>
                                    <TableCell
                                      className={['px-4 py-2.5', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {row.model_type}
                                    </TableCell>
                                    <TableCell
                                      className={['px-4 py-2.5', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {row.target}
                                    </TableCell>
                                    <TableCell
                                      className={['px-4 py-2.5', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {row.feature_set}
                                    </TableCell>
                                    <TableCell
                                      className={['px-4 py-2.5', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {row.run_id ? (
                                        <AppLink
                                          href={withSourceHref(
                                            `/experiments/${data.experiment.experiment_id}/runs/${row.run_id}`,
                                            data.source,
                                          )}
                                          className={[
                                            'font-mono text-primary underline underline-offset-2',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {shortId(row.run_id, 12)}
                                        </AppLink>
                                      ) : row.job_id ? (
                                        <span
                                          className={[
                                            'font-mono text-muted-foreground',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {shortId(row.job_id, 12)}
                                        </span>
                                      ) : (
                                        <span
                                          className={['text-muted-foreground', 'nui-164itu6']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {'-'}
                                        </span>
                                      )}
                                    </TableCell>
                                    <TableCell
                                      className={[
                                        'px-4 py-2.5 text-muted-foreground',
                                        'nui-164itu6',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {fmtDateTime(
                                        row.updated_at ?? row.finished_at ?? row.created_at,
                                      )}
                                    </TableCell>
                                  </TableRow>
                                </Fragment>
                              ))
                            ) : (
                              <TableRow className="nui-164itu6">
                                <TableCell
                                  colSpan={7}
                                  className={[
                                    'px-4 py-6 text-center text-muted-foreground',
                                    'nui-164itu6',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'No configs match the current filter.'}
                                </TableCell>
                              </TableRow>
                            )}
                          </TableBody>
                        </Table>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })()
          ) : (
            <div
              className={[
                `flex flex-1 min-h-0 ${SHOW_RUNOPS_SIDEBAR ? 'gap-6 px-6 py-4' : ''}`,
                'nui-164itu6',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {SHOW_RUNOPS_SIDEBAR ? (
                <div
                  className={[
                    'w-[420px] flex-shrink-0 flex flex-col border border-border rounded-lg overflow-hidden bg-background',
                    'nui-164itu6',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <section
                    className={[
                      `flex flex-col min-h-0 ${launchSectionOpen ? 'flex-1' : 'flex-shrink-0'}`,
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <Button
                      variant="control"
                      type="button"
                      onClick={() => {
                        launchSectionOpen = !launchSectionOpen;
                        updateLaunchSectionOpen(launchSectionOpen);
                        return launchSectionOpen;
                      }}
                      aria-label={
                        launchSectionOpen ? 'Collapse configs section' : 'Expand configs section'
                      }
                      className={[
                        'flex-shrink-0 px-4 w-full flex items-center gap-2.5 py-2.5 bg-muted/40 hover:bg-muted/55 transition-colors cursor-pointer select-none text-left',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <span
                        className={[
                          'h-1.5 w-1.5 rounded-full bg-emerald-400/80 flex-shrink-0',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      ></span>
                      <h2
                        className={['text-[15px] font-semibold tracking-tight', 'nui-164itu6']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Configs'}
                      </h2>
                      <svg
                        viewBox="0 0 20 20"
                        fill="currentColor"
                        className={[
                          `ml-auto w-4 h-4 text-muted-foreground transition-transform ${launchSectionOpen ? '' : '-rotate-90'}`,
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <path
                          fillRule="evenodd"
                          d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z"
                          clipRule="evenodd"
                          className="nui-164itu6"
                        ></path>
                      </svg>
                    </Button>
                    {launchSectionOpen ? (
                      <>
                        <div
                          className={['flex-shrink-0 flex gap-2 px-4 pt-2.5', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <Input
                            type="text"
                            aria-label="Search configs"
                            placeholder="Search configs"
                            value={configQuery}
                            onChange={(event) => {
                              const next = event.currentTarget.value;
                              configQuery = next;
                              updateConfigQuery(configQuery);
                            }}
                            className={[
                              'flex-1 min-w-0 rounded-md border border-border/60 bg-background/60 px-3 py-1.5 text-[12px] placeholder:text-muted-foreground/80',
                              'nui-164itu6',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          />
                        </div>
                        <div
                          className={[
                            'flex-1 min-h-0 overflow-y-auto mx-4 my-2 rounded-md ring-1 ring-border/40 divide-y divide-border/40',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {filteredConfigs.length ? (
                            Array.from(filteredConfigs).map((item, __index) => (
                              <Fragment key={item.config_id}>
                                <div
                                  className={[
                                    'w-full flex items-start gap-2 px-2.5 py-1.5 text-left text-[11px] hover:bg-muted/20 border-l-2 border-transparent',
                                    'nui-164itu6',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <div
                                    className={['flex-1 min-w-0', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <div
                                      title={item.relative_path}
                                      className={[
                                        'font-mono text-[10px] leading-tight truncate',
                                        'nui-164itu6',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {fileName(item.relative_path)}
                                    </div>
                                    {item.summary.run_id ? (
                                      <div
                                        className={[
                                          'mt-0.5 text-[10px] text-muted-foreground font-mono',
                                          'nui-164itu6',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {shortId(item.summary.run_id, 12)}
                                      </div>
                                    ) : null}
                                  </div>
                                  <div
                                    className={['text-right shrink-0', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <div className="nui-164itu6">
                                      {item.summary.model_type ?? '-'}
                                    </div>
                                    <div
                                      title={
                                        item.summary.target_payout ?? item.summary.target ?? '-'
                                      }
                                      className={[
                                        'text-muted-foreground text-[10px] truncate max-w-[120px]',
                                        'nui-164itu6',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {item.summary.target_payout ?? item.summary.target ?? '-'}
                                    </div>
                                  </div>
                                </div>
                              </Fragment>
                            ))
                          ) : (
                            <div
                              className={[
                                'px-3 py-3 text-center text-muted-foreground text-[11px]',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' No configs found. '}
                            </div>
                          )}
                        </div>
                        <div
                          className={['flex-shrink-0 px-4 pb-2.5 space-y-2', 'nui-164itu6']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <p
                            className={['text-[11px] text-muted-foreground', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {filteredConfigs.length}
                            {' visible / '}
                            {configTotal}
                            {' total'}
                          </p>
                          {configsError ? (
                            <p
                              className={['text-xs text-negative', 'nui-164itu6']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {configsError}
                            </p>
                          ) : null}
                        </div>
                      </>
                    ) : null}
                  </section>
                  <section
                    className={[
                      `flex flex-col min-h-0 ${queueSectionOpen ? 'flex-1' : 'flex-shrink-0'}`,
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <Button
                      variant="control"
                      type="button"
                      onClick={() => {
                        queueSectionOpen = !queueSectionOpen;
                        updateQueueSectionOpen(queueSectionOpen);
                        return queueSectionOpen;
                      }}
                      aria-label={
                        queueSectionOpen ? 'Collapse run queue section' : 'Expand run queue section'
                      }
                      className={[
                        'flex-shrink-0 px-4 w-full flex items-center gap-2.5 py-2.5 bg-muted/40 hover:bg-muted/55 transition-colors cursor-pointer select-none text-left',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <span
                        className={[
                          'h-1.5 w-1.5 rounded-full bg-sky-400/80 flex-shrink-0',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      ></span>
                      <h2
                        className={['text-[15px] font-semibold tracking-tight', 'nui-164itu6']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Run Queue'}
                      </h2>
                      <span
                        className={['text-xs text-muted-foreground ml-auto', 'nui-164itu6']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {activeJobs.length}
                        {' active'}
                      </span>
                      <svg
                        viewBox="0 0 20 20"
                        fill="currentColor"
                        className={[
                          `w-4 h-4 text-muted-foreground transition-transform ${queueSectionOpen ? '' : '-rotate-90'}`,
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <path
                          fillRule="evenodd"
                          d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z"
                          clipRule="evenodd"
                          className="nui-164itu6"
                        ></path>
                      </svg>
                    </Button>
                    {queueSectionOpen ? (
                      <div
                        className={[
                          'flex-1 min-h-0 overflow-y-auto px-4 py-2.5 space-y-2.5',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <div
                          className={[
                            'rounded-md bg-background/30 ring-1 ring-border/40',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <Table
                            className={['w-full text-[11px]', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <TableHeader
                              className={['sticky top-0 z-10 bg-background', 'nui-164itu6']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <TableRow
                                className={[
                                  'border-b border-border/60 bg-muted/10 text-left',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <TableHead
                                  scope="col"
                                  className={['px-2 py-1', 'nui-164itu6'].filter(Boolean).join(' ')}
                                >
                                  {'Job'}
                                </TableHead>
                                <TableHead
                                  scope="col"
                                  className={['px-2 py-1', 'nui-164itu6'].filter(Boolean).join(' ')}
                                >
                                  {'Status'}
                                </TableHead>
                                <TableHead
                                  scope="col"
                                  className={['px-2 py-1', 'nui-164itu6'].filter(Boolean).join(' ')}
                                >
                                  {'Config'}
                                </TableHead>
                              </TableRow>
                            </TableHeader>
                            <TableBody
                              className={['divide-y divide-border/50', 'nui-164itu6']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {activeJobs.length ? (
                                Array.from(activeJobs).map((job, __index) => (
                                  <Fragment key={job.job_id}>
                                    <TableRow
                                      onClick={() => selectJob(job.job_id)}
                                      className={[
                                        `hover:bg-muted/20 cursor-pointer ${selectedJobId === job.job_id ? 'bg-muted/30' : ''}`,
                                        'nui-164itu6',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <TableCell
                                        className={['px-2 py-1 font-mono', 'nui-164itu6']
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        {shortId(job.job_id, 10)}
                                        {jobTypeBadge(job) ? (
                                          <span
                                            className={[
                                              'ml-1 inline-block rounded px-1 py-0 text-[9px] bg-violet-500/20 text-violet-300',
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {jobTypeBadge(job)}
                                          </span>
                                        ) : null}
                                      </TableCell>
                                      <TableCell
                                        className={['px-2 py-1', 'nui-164itu6']
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            `inline-block rounded px-1.5 py-0.5 text-[10px] uppercase ${runJobStatusClass(job.status)}`,
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {job.status}
                                        </span>
                                        {job.queue_position != null ? (
                                          <div
                                            className={[
                                              'mt-0.5 text-[10px] text-muted-foreground',
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {'q'}
                                            {job.queue_position}
                                          </div>
                                        ) : null}
                                      </TableCell>
                                      <TableCell
                                        className={['px-2 py-1', 'nui-164itu6']
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <div
                                          title={job.config_id}
                                          className={[
                                            'font-mono text-[10px] truncate max-w-[170px]',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {fileName(job.config_id)}
                                        </div>
                                        {job.canonical_run_id ? (
                                          <AppLink
                                            href={withSourceHref(
                                              `/experiments/${data.experiment.experiment_id}/runs/${job.canonical_run_id}`,
                                              data.source,
                                            )}
                                            onClick={(event) => event.stopPropagation()}
                                            className={[
                                              'text-primary underline underline-offset-2 text-[10px]',
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {'run '}
                                            {shortId(job.canonical_run_id, 10)}
                                          </AppLink>
                                        ) : null}
                                      </TableCell>
                                    </TableRow>
                                  </Fragment>
                                ))
                              ) : (
                                <TableRow className="nui-164itu6">
                                  <TableCell
                                    colSpan={3}
                                    className={[
                                      'px-3 py-3 text-center text-muted-foreground',
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {'No active jobs.'}
                                  </TableCell>
                                </TableRow>
                              )}
                            </TableBody>
                          </Table>
                        </div>
                        {terminalJobs.length > 0 ? (
                          <details className={['pt-1', 'nui-164itu6'].filter(Boolean).join(' ')}>
                            <summary
                              className={[
                                'text-xs text-muted-foreground cursor-pointer hover:text-foreground select-none',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' Job History ('}
                              {terminalJobs.length}
                              {') '}
                            </summary>
                            <div
                              className={[
                                'mt-2 max-h-44 overflow-auto rounded-md bg-background/30 ring-1 ring-border/40',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <Table
                                className={['w-full text-[11px]', 'nui-164itu6']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <TableHeader
                                  className={['sticky top-0 z-10 bg-background', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <TableRow
                                    className={[
                                      'border-b border-border/60 bg-muted/10 text-left',
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <TableHead
                                      scope="col"
                                      className={['px-2 py-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'Job'}
                                    </TableHead>
                                    <TableHead
                                      scope="col"
                                      className={['px-2 py-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'Status'}
                                    </TableHead>
                                    <TableHead
                                      scope="col"
                                      className={['px-2 py-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'Config'}
                                    </TableHead>
                                    <TableHead
                                      scope="col"
                                      className={['px-2 py-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'Finished'}
                                    </TableHead>
                                  </TableRow>
                                </TableHeader>
                                <TableBody
                                  className={['divide-y divide-border/50', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {terminalJobs.length
                                    ? Array.from(terminalJobs).map((job, __index) => (
                                        <Fragment key={job.job_id}>
                                          <TableRow
                                            onClick={() => selectJob(job.job_id)}
                                            className={[
                                              `hover:bg-muted/20 cursor-pointer ${selectedJobId === job.job_id ? 'bg-muted/30' : ''}`,
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            <TableCell
                                              className={['px-2 py-1 font-mono', 'nui-164itu6']
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {shortId(job.job_id, 10)}
                                              {jobTypeBadge(job) ? (
                                                <span
                                                  className={[
                                                    'ml-1 inline-block rounded px-1 py-0 text-[9px] bg-violet-500/20 text-violet-300',
                                                    'nui-164itu6',
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  {jobTypeBadge(job)}
                                                </span>
                                              ) : null}
                                            </TableCell>
                                            <TableCell
                                              className={['px-2 py-1', 'nui-164itu6']
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              <span
                                                className={[
                                                  `inline-block rounded px-1.5 py-0.5 text-[10px] uppercase ${runJobStatusClass(job.status)}`,
                                                  'nui-164itu6',
                                                ]
                                                  .filter(Boolean)
                                                  .join(' ')}
                                              >
                                                {job.status}
                                              </span>
                                            </TableCell>
                                            <TableCell
                                              className={['px-2 py-1', 'nui-164itu6']
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              <div
                                                title={job.config_id}
                                                className={[
                                                  'font-mono text-[10px] truncate max-w-[160px]',
                                                  'nui-164itu6',
                                                ]
                                                  .filter(Boolean)
                                                  .join(' ')}
                                              >
                                                {fileName(job.config_id)}
                                              </div>
                                              {job.canonical_run_id ? (
                                                <AppLink
                                                  href={withSourceHref(
                                                    `/experiments/${data.experiment.experiment_id}/runs/${job.canonical_run_id}`,
                                                    data.source,
                                                  )}
                                                  onClick={(event) => event.stopPropagation()}
                                                  className={[
                                                    'text-primary underline underline-offset-2 text-[10px]',
                                                    'nui-164itu6',
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  {'run '}
                                                  {shortId(job.canonical_run_id, 10)}
                                                </AppLink>
                                              ) : null}
                                            </TableCell>
                                            <TableCell
                                              className={[
                                                'px-2 py-1 text-[10px] text-muted-foreground',
                                                'nui-164itu6',
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {fmtTime(job.finished_at)}
                                            </TableCell>
                                          </TableRow>
                                        </Fragment>
                                      ))
                                    : null}
                                </TableBody>
                              </Table>
                            </div>
                          </details>
                        ) : null}
                        {jobsError ? (
                          <p
                            className={['text-xs text-negative mt-2', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {jobsError}
                          </p>
                        ) : null}
                      </div>
                    ) : null}
                  </section>
                  <section
                    className={[
                      `flex flex-col min-h-0 ${monitorSectionOpen ? 'flex-1' : 'flex-shrink-0'}`,
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <Button
                      variant="control"
                      type="button"
                      onClick={() => {
                        monitorSectionOpen = !monitorSectionOpen;
                        updateMonitorSectionOpen(monitorSectionOpen);
                        return monitorSectionOpen;
                      }}
                      aria-label={
                        monitorSectionOpen
                          ? 'Collapse live monitor section'
                          : 'Expand live monitor section'
                      }
                      className={[
                        'flex-shrink-0 px-4 w-full flex items-center gap-2.5 py-2.5 bg-muted/40 hover:bg-muted/55 transition-colors cursor-pointer select-none text-left',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <span
                        className={[
                          'h-1.5 w-1.5 rounded-full bg-violet-400/80 flex-shrink-0',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      ></span>
                      <h3
                        className={[
                          'text-[15px] font-semibold tracking-tight whitespace-nowrap',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {'Live Monitor'}
                      </h3>
                      {selectedJob ? (
                        <div
                          className={[
                            'flex items-center gap-1.5 text-[10px] text-muted-foreground whitespace-nowrap shrink-0 ml-auto',
                            'nui-164itu6',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['font-mono text-muted-foreground/90', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {shortId(selectedJob.job_id, 12)}
                          </span>
                          <span
                            className={[
                              `inline-block rounded px-1.5 py-0.5 uppercase ${runJobStatusClass(selectedJob.status)}`,
                              'nui-164itu6',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {selectedJob.status}
                          </span>
                        </div>
                      ) : null}
                      <svg
                        viewBox="0 0 20 20"
                        fill="currentColor"
                        className={[
                          `w-4 h-4 text-muted-foreground transition-transform ${monitorSectionOpen ? '' : '-rotate-90'} ${selectedJob ? '' : 'ml-auto'}`,
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <path
                          fillRule="evenodd"
                          d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z"
                          clipRule="evenodd"
                          className="nui-164itu6"
                        ></path>
                      </svg>
                    </Button>
                    {monitorSectionOpen ? (
                      <div
                        className={[
                          'flex-1 min-h-0 overflow-y-auto px-4 py-2.5 space-y-3',
                          'nui-164itu6',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {monitorLoading ? (
                          <LoadingState
                            variant="cards"
                            label="Loading monitor"
                            compact={true}
                          ></LoadingState>
                        ) : monitorError ? (
                          <p
                            className={['text-sm text-negative', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {monitorError}
                          </p>
                        ) : !selectedJob ? (
                          <p
                            className={['text-sm text-muted-foreground', 'nui-164itu6']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Select a queued or running job to monitor live progress.'}
                          </p>
                        ) : (
                          <>
                            {latestSample ? (
                              <p
                                className={['text-[11px] text-muted-foreground', 'nui-164itu6']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {' Telemetry scope: '}
                                {scopeLabel(latestSample.scope)}
                              </p>
                            ) : null}
                            {telemetryMessage ? (
                              <p
                                className={['text-xs text-amber-300', 'nui-164itu6']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {telemetryMessage}
                              </p>
                            ) : null}
                            {TERMINAL_JOB_STATUSES.has(selectedJob.status) &&
                            selectedJob.status !== 'completed' ? (
                              <div
                                className={[
                                  'rounded-md border border-negative/40 bg-negative/10 px-3 py-2.5',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['flex items-center gap-2 mb-1.5', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <span
                                    className={[
                                      `inline-block rounded px-1.5 py-0.5 text-[10px] uppercase ${runJobStatusClass(selectedJob.status)}`,
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {selectedJob.status}
                                  </span>
                                  <span
                                    className={['text-xs font-medium text-negative', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {'Job '}
                                    {shortId(selectedJob.job_id, 10)}
                                  </span>
                                </div>
                                {selectedJob.error?.message ? (
                                  <p
                                    className={['text-xs text-foreground', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {String(selectedJob.error.message)}
                                  </p>
                                ) : selectedJob.exit_code == null && selectedJob.signal == null ? (
                                  <p
                                    className={['text-xs text-foreground', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {'Process terminated unexpectedly (likely OOM kill)'}
                                  </p>
                                ) : (
                                  <p
                                    className={['text-xs text-foreground', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {' Exit code: '}
                                    {selectedJob.exit_code ?? 'unknown'}
                                    {selectedJob.signal != null ? (
                                      <>
                                        {', Signal: '}
                                        {selectedJob.signal}
                                      </>
                                    ) : null}
                                  </p>
                                )}
                              </div>
                            ) : null}
                            <div
                              className={['grid grid-cols-2 gap-2 text-xs', 'nui-164itu6']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <div
                                className={[
                                  'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['text-muted-foreground uppercase', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'Current stage'}
                                </div>
                                <div
                                  className={['font-medium mt-1', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {String(latestStageEvent?.payload.current_stage ?? '-')}
                                </div>
                              </div>
                              <div
                                className={[
                                  'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['text-muted-foreground uppercase', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'Completed stages'}
                                </div>
                                <div
                                  className={['font-medium mt-1', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {Array.isArray(latestStageEvent?.payload.completed_stages)
                                    ? latestStageEvent?.payload.completed_stages.length
                                    : '-'}
                                </div>
                              </div>
                              <div
                                className={[
                                  'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['text-muted-foreground uppercase', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'CPU (job tree)'}
                                </div>
                                <div
                                  className={['font-medium mt-1 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {fmtPercent(processCpu(latestSample))}
                                </div>
                              </div>
                              <div
                                className={[
                                  'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['text-muted-foreground uppercase', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'RAM (job tree)'}
                                </div>
                                <div
                                  className={['font-medium mt-1 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {fmtGb(processRssGb(latestSample))}
                                </div>
                              </div>
                              <div
                                className={[
                                  'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['text-muted-foreground uppercase', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'RAM free (host)'}
                                </div>
                                <div
                                  className={['font-medium mt-1 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {fmtGb(hostRamAvailableGb(latestSample))}
                                </div>
                              </div>
                              <div
                                className={[
                                  'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                <div
                                  className={['text-muted-foreground uppercase', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'GPU (host)'}
                                </div>
                                <div
                                  className={['font-medium mt-1 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {fmtPercent(hostGpu(latestSample))}
                                </div>
                              </div>
                            </div>
                            {latestMetricEvent ? (
                              <div
                                className={['text-xs text-muted-foreground', 'nui-164itu6']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {' Latest metrics: '}
                                <span
                                  className={['ml-2 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'bmc_last_200_eras_mean '}
                                  {fmt(
                                    (latestMetricEvent.payload.bmc_last_200_eras_mean as
                                      | number
                                      | undefined) ?? null,
                                  )}
                                </span>
                                <span
                                  className={['ml-2 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'corr_sharpe '}
                                  {fmt(
                                    (latestMetricEvent.payload.corr_sharpe as number | undefined) ??
                                      null,
                                  )}
                                </span>
                                <span
                                  className={['ml-2 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'corr_mean '}
                                  {fmt(
                                    (latestMetricEvent.payload.corr_mean as number | undefined) ??
                                      null,
                                  )}
                                </span>
                                <span
                                  className={['ml-2 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'mmc_mean '}
                                  {fmt(
                                    (latestMetricEvent.payload.mmc_mean as number | undefined) ??
                                      null,
                                  )}
                                </span>
                                <span
                                  className={['ml-2 tabular-nums', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'bmc_mean '}
                                  {fmt(
                                    (latestMetricEvent.payload.bmc_mean as number | undefined) ??
                                      null,
                                  )}
                                </span>
                              </div>
                            ) : null}
                            <div
                              className={[
                                'inline-flex rounded-md border border-border/60 bg-background/25 p-0.5',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {['events', 'logs', 'resources'].length
                                ? Array.from(['events', 'logs', 'resources']).map(
                                    (tab, __index) => (
                                      <Fragment key={tab}>
                                        <Button
                                          variant="control"
                                          type="button"
                                          onClick={() => {
                                            monitorTab = tab as 'events' | 'logs' | 'resources';
                                            updateMonitorTab(monitorTab);
                                            return monitorTab;
                                          }}
                                          className={[
                                            `px-2.5 py-1 rounded text-[11px] capitalize transition-colors ${monitorTab === tab ? 'bg-muted/70 text-foreground' : 'text-muted-foreground hover:text-foreground'}`,
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {tab}
                                        </Button>
                                      </Fragment>
                                    ),
                                  )
                                : null}
                            </div>
                            {monitorTab === 'events' ? (
                              <div
                                className={['max-h-56 overflow-auto space-y-1.5', 'nui-164itu6']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {[...jobEvents].reverse().slice(0, 50).length ? (
                                  Array.from([...jobEvents].reverse().slice(0, 50)).map(
                                    (event, __index) => (
                                      <Fragment key={event.id}>
                                        <div
                                          className={[
                                            'rounded-md border border-border/45 bg-background/25 px-2.5 py-1.5',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <div
                                            className={[
                                              'flex items-center justify-between gap-2',
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            <span
                                              className={['font-medium text-xs', 'nui-164itu6']
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {event.event_type}
                                            </span>
                                            <span
                                              className={[
                                                'text-[10px] text-muted-foreground',
                                                'nui-164itu6',
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {fmtTime(event.created_at)}
                                            </span>
                                          </div>
                                          {Object.keys(event.payload).length > 0 ? (
                                            <p
                                              className={[
                                                'mt-1 text-[10px] text-muted-foreground font-mono break-all',
                                                'nui-164itu6',
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {prettyEventPayload(event)}
                                            </p>
                                          ) : null}
                                        </div>
                                      </Fragment>
                                    ),
                                  )
                                ) : (
                                  <p
                                    className={['text-xs text-muted-foreground', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {'No events yet.'}
                                  </p>
                                )}
                              </div>
                            ) : monitorTab === 'logs' ? (
                              <div
                                className={[
                                  'max-h-56 overflow-auto rounded-md border border-border/45 bg-background/25 p-2 font-mono text-[10px] leading-relaxed',
                                  'nui-164itu6',
                                ]
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {jobLogs.slice(-300).length ? (
                                  Array.from(jobLogs.slice(-300)).map((log, __index) => (
                                    <Fragment key={log.id}>
                                      <div
                                        className={[
                                          `whitespace-pre-wrap break-all ${log.stream === 'stderr' ? 'text-negative' : 'text-foreground'}`,
                                          'nui-164itu6',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={['text-muted-foreground', 'nui-164itu6']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {'['}
                                          {fmtTime(log.created_at)}
                                          {']'}
                                        </span>
                                        <span
                                          className={[
                                            'text-muted-foreground ml-1 uppercase',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {log.stream}
                                        </span>
                                        <span
                                          className={['ml-2', 'nui-164itu6']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {log.line}
                                        </span>
                                      </div>
                                    </Fragment>
                                  ))
                                ) : (
                                  <p
                                    className={['text-xs text-muted-foreground', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {'No logs yet.'}
                                  </p>
                                )}
                              </div>
                            ) : (
                              <div
                                className={['space-y-2.5', 'nui-164itu6'].filter(Boolean).join(' ')}
                              >
                                <div
                                  className={['grid grid-cols-2 gap-2 text-xs', 'nui-164itu6']
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <div
                                    className={[
                                      'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <div
                                      className={['text-muted-foreground uppercase', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'CPU avg (job tree)'}
                                    </div>
                                    <div
                                      className={['font-medium tabular-nums mt-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {fmtPercent(sampleAverages?.process_cpu_percent)}
                                    </div>
                                  </div>
                                  <div
                                    className={[
                                      'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <div
                                      className={['text-muted-foreground uppercase', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'RAM avg (job tree)'}
                                    </div>
                                    <div
                                      className={['font-medium tabular-nums mt-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {fmtGb(sampleAverages?.process_rss_gb)}
                                    </div>
                                  </div>
                                  <div
                                    className={[
                                      'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <div
                                      className={['text-muted-foreground uppercase', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'RAM free (host)'}
                                    </div>
                                    <div
                                      className={['font-medium tabular-nums mt-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {fmtGb(
                                        latestSample?.host_ram_available_gb ??
                                          latestSample?.ram_available_gb,
                                      )}
                                    </div>
                                  </div>
                                  <div
                                    className={[
                                      'rounded-md border border-border/45 bg-background/25 px-2 py-1.5',
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <div
                                      className={['text-muted-foreground uppercase', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {'GPU avg (host)'}
                                    </div>
                                    <div
                                      className={['font-medium tabular-nums mt-1', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {fmtPercent(sampleAverages?.host_gpu_percent)}
                                    </div>
                                  </div>
                                </div>
                                <div
                                  className={[
                                    'max-h-44 overflow-auto rounded-md bg-background/30 ring-1 ring-border/40',
                                    'nui-164itu6',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <Table
                                    className={['w-full text-xs', 'nui-164itu6']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <TableHeader
                                      className={['sticky top-0 z-10 bg-background', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      <TableRow
                                        className={[
                                          'border-b border-border/60 bg-muted/10',
                                          'nui-164itu6',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <TableHead
                                          scope="col"
                                          className={[
                                            'text-left px-2 py-1 text-muted-foreground uppercase',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {'Time'}
                                        </TableHead>
                                        <TableHead
                                          scope="col"
                                          className={[
                                            'text-right px-2 py-1 text-muted-foreground uppercase',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {'CPU (job tree)'}
                                        </TableHead>
                                        <TableHead
                                          scope="col"
                                          className={[
                                            'text-right px-2 py-1 text-muted-foreground uppercase',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {'RAM (job tree)'}
                                        </TableHead>
                                        <TableHead
                                          scope="col"
                                          className={[
                                            'text-right px-2 py-1 text-muted-foreground uppercase',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {'RAM free (host)'}
                                        </TableHead>
                                        <TableHead
                                          scope="col"
                                          className={[
                                            'text-right px-2 py-1 text-muted-foreground uppercase',
                                            'nui-164itu6',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {'GPU (host)'}
                                        </TableHead>
                                      </TableRow>
                                    </TableHeader>
                                    <TableBody
                                      className={['divide-y divide-border/50', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {[...jobSamples].reverse().slice(0, 25).length ? (
                                        Array.from([...jobSamples].reverse().slice(0, 25)).map(
                                          (sample, __index) => (
                                            <Fragment key={sample.id}>
                                              <TableRow className="nui-164itu6">
                                                <TableCell
                                                  className={['px-2 py-1', 'nui-164itu6']
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  {fmtTime(sample.created_at)}
                                                </TableCell>
                                                <TableCell
                                                  className={[
                                                    'px-2 py-1 text-right tabular-nums',
                                                    'nui-164itu6',
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  {fmtPercent(processCpu(sample))}
                                                </TableCell>
                                                <TableCell
                                                  className={[
                                                    'px-2 py-1 text-right tabular-nums',
                                                    'nui-164itu6',
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  {fmtGb(processRssGb(sample))}
                                                </TableCell>
                                                <TableCell
                                                  className={[
                                                    'px-2 py-1 text-right tabular-nums',
                                                    'nui-164itu6',
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  {fmtGb(hostRamAvailableGb(sample))}
                                                </TableCell>
                                                <TableCell
                                                  className={[
                                                    'px-2 py-1 text-right tabular-nums',
                                                    'nui-164itu6',
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                >
                                                  {fmtPercent(hostGpu(sample))}
                                                </TableCell>
                                              </TableRow>
                                            </Fragment>
                                          ),
                                        )
                                      ) : (
                                        <TableRow className="nui-164itu6">
                                          <TableCell
                                            colSpan={5}
                                            className={[
                                              'px-3 py-4 text-center text-muted-foreground',
                                              'nui-164itu6',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {'No resource samples yet.'}
                                          </TableCell>
                                        </TableRow>
                                      )}
                                    </TableBody>
                                  </Table>
                                </div>
                              </div>
                            )}
                            {streamError ? (
                              <p
                                className={['text-xs text-amber-300 mt-2', 'nui-164itu6']
                                  .filter(Boolean)
                                  .join(' ')}
                              >
                                {streamError}
                              </p>
                            ) : null}
                          </>
                        )}
                      </div>
                    ) : null}
                  </section>
                  <div
                    className={[
                      'flex-shrink-0 flex justify-end px-4 py-2 border-t border-border',
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <Button
                      variant="control"
                      type="button"
                      onClick={() => {
                        void refreshConfigs();
                        void refreshRunJobs({
                          keepSelection: true,
                        });
                      }}
                      disabled={jobsBusy}
                      className={[
                        'px-2 py-1 rounded-md border border-border/60 text-[11px] text-muted-foreground hover:text-foreground hover:bg-muted/20 transition-colors',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Refresh'}
                    </Button>
                  </div>
                </div>
              ) : null}
              {runOpsView !== 'table' ? renderSlot(opsRail) : null}
              <div
                className={[
                  'flex-1 min-w-0 flex flex-col min-h-0 relative bg-card overflow-hidden',
                  'nui-164itu6',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {runOpsView === 'table' ? (
                  <div
                    className={['overflow-auto flex-1 min-h-0', 'nui-164itu6']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <Table
                      className={[
                        'w-max min-w-full text-sm leading-[1.35] border-separate border-spacing-0',
                        'nui-164itu6',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <TableHeader className="nui-164itu6">
                        <TableRow className="nui-164itu6">
                          <TableHead
                            scope="col"
                            className={[
                              'sticky left-0 top-0 z-30 w-[280px] min-w-[280px] max-w-[280px] bg-card p-0 text-left font-normal border-r border-border',
                              'nui-164itu6',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {renderSlot(opsControls)}
                          </TableHead>
                          {metricColumns.length
                            ? Array.from(metricColumns).map((col, __index) => (
                                <Fragment key={col}>
                                  <TableHead
                                    scope="col"
                                    title={metricDescription(col, fncFeatureCount)}
                                    aria-sort={
                                      sortColumn === col
                                        ? sortDirection === 'asc'
                                          ? 'ascending'
                                          : 'descending'
                                        : 'none'
                                    }
                                    className={[
                                      `sticky top-0 z-20 min-w-[88px] border-b border-border/70 bg-card px-3 align-middle font-medium text-[11px] tracking-wide text-muted-foreground text-right cursor-pointer hover:text-foreground select-none ${runOpsMetricDividerColumn === col ? 'border-r border-border/60' : ''}`,
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                    style={{
                                      height: '56px',
                                    }}
                                  >
                                    <Button
                                      variant="control"
                                      type="button"
                                      onClick={() => toggleSort(col)}
                                      className={['h-full w-full text-right', 'nui-164itu6']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {metricShortLabel(col)}
                                      {sortIndicator(col)}
                                    </Button>
                                  </TableHead>
                                </Fragment>
                              ))
                            : null}
                        </TableRow>
                      </TableHeader>
                      <TableBody className="nui-164itu6">
                        {sortedOps.length ? (
                          Array.from(sortedOps).map((op, __index) => (
                            <Fragment key={`${op.op_type}:${op.op_id}`}>
                              {(() => {
                                const isSelected =
                                  selectedOp?.id === op.op_id && selectedOp?.type === op.op_type;
                                return (
                                  <TableRow
                                    onClick={() => selectOperationAndShowDetail(op)}
                                    className={[
                                      `group cursor-pointer transition-colors hover:bg-white/[0.03] ${isSelected ? '' : 'odd:bg-white/[0.015]'}`,
                                      'nui-164itu6',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                    style={{
                                      height: '56px',
                                    }}
                                  >
                                    <TableCell
                                      className={[
                                        'sticky left-0 z-10 w-[280px] min-w-[280px] max-w-[280px] border-b border-r border-border bg-card p-0',
                                        'nui-164itu6',
                                      ]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {renderSlot(operationButton, op)}
                                    </TableCell>
                                    {metricColumns.length
                                      ? Array.from(metricColumns).map((col, __index) => (
                                          <Fragment key={col}>
                                            {(() => {
                                              const value = opMetricValue(op, col);
                                              const tint = isSelected
                                                ? ''
                                                : metricCellTint(col, value);
                                              return (
                                                <TableCell
                                                  className={[
                                                    `min-w-[88px] border-b border-border/40 px-3 text-right tabular-nums align-middle ${isSelected ? 'bg-primary/10' : ''} ${runOpsMetricDividerColumn === col ? 'border-r border-border/60' : ''}`,
                                                    'nui-164itu6',
                                                  ]
                                                    .filter(Boolean)
                                                    .join(' ')}
                                                  style={{
                                                    backgroundColor: tint || undefined,
                                                  }}
                                                >
                                                  {value == null || Number.isNaN(value) ? (
                                                    <span
                                                      className={[
                                                        'text-muted-foreground/40',
                                                        'nui-164itu6',
                                                      ]
                                                        .filter(Boolean)
                                                        .join(' ')}
                                                    >
                                                      {'—'}
                                                    </span>
                                                  ) : col.endsWith('_n_dates') ? (
                                                    value.toFixed(0)
                                                  ) : (
                                                    value.toFixed(
                                                      col.startsWith(
                                                        'neutral_benchmark_contribution',
                                                      ) && col.endsWith('_mean')
                                                        ? 6
                                                        : 4,
                                                    )
                                                  )}
                                                </TableCell>
                                              );
                                            })()}
                                          </Fragment>
                                        ))
                                      : null}
                                  </TableRow>
                                );
                              })()}
                            </Fragment>
                          ))
                        ) : (
                          <TableRow className="nui-164itu6">
                            <TableCell
                              colSpan={metricColumns.length + 1}
                              className={[
                                'px-4 py-6 text-center text-sm text-muted-foreground',
                                'nui-164itu6',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {' No ops available. '}
                            </TableCell>
                          </TableRow>
                        )}
                      </TableBody>
                    </Table>
                  </div>
                ) : selectedOp?.type === 'run' ? (
                  <div
                    className={['overflow-y-auto overflow-x-hidden flex-1 min-h-0', 'nui-164itu6']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <KeyedContent identity={selectedOp.id}>
                      <AsyncContent
                        value={_modulePromise2}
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
                              runId={selectedOp?.id ?? ''}
                              experimentId={data.experiment.experiment_id}
                              experimentName={data.experiment.name}
                              runs={data.runs}
                              source={data.source}
                              readOnly={readOnly}
                              onClose={() => {
                                selectedOp = null;
                                updateSelectedOp(selectedOp);
                                runOpsView = 'table';
                                updateRunOpsView(runOpsView);
                              }}
                            ></RunDetailPanel>
                          </>
                        )}
                      </AsyncContent>
                    </KeyedContent>
                  </div>
                ) : selectedOp?.type === 'hpo' ? (
                  <div
                    className={['overflow-y-auto overflow-x-hidden flex-1 min-h-0', 'nui-164itu6']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <AsyncContent
                      value={_modulePromise3}
                      pending={<LoadingState variant="chart" label="Loading study"></LoadingState>}
                      rejected={(_error) => (
                        <>
                          <LoadError message="This panel could not be loaded."></LoadError>
                        </>
                      )}
                    >
                      {({ default: HpoDetailPanel }) => (
                        <>
                          <HpoDetailPanel
                            studyId={selectedOp?.id ?? ''}
                            experimentId={data.experiment.experiment_id}
                            source={data.source}
                            onClose={() => {
                              selectedOp = null;
                              updateSelectedOp(selectedOp);
                              runOpsView = 'table';
                              updateRunOpsView(runOpsView);
                            }}
                          ></HpoDetailPanel>
                        </>
                      )}
                    </AsyncContent>
                  </div>
                ) : selectedOp?.type === 'ensemble' ? (
                  <div
                    className={['overflow-y-auto overflow-x-hidden flex-1 min-h-0', 'nui-164itu6']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <AsyncContent
                      value={_modulePromise4}
                      pending={
                        <LoadingState variant="chart" label="Loading ensemble"></LoadingState>
                      }
                      rejected={(_error) => (
                        <>
                          <LoadError message="This panel could not be loaded."></LoadError>
                        </>
                      )}
                    >
                      {({ default: EnsembleDetailPanel }) => (
                        <>
                          <EnsembleDetailPanel
                            ensembleId={selectedOp?.id ?? ''}
                            experimentId={data.experiment.experiment_id}
                            source={data.source}
                            onClose={() => {
                              selectedOp = null;
                              updateSelectedOp(selectedOp);
                              runOpsView = 'table';
                              updateRunOpsView(runOpsView);
                            }}
                          ></EnsembleDetailPanel>
                        </>
                      )}
                    </AsyncContent>
                  </div>
                ) : (
                  <div
                    className={[
                      'flex flex-1 items-center justify-center text-sm text-muted-foreground',
                      'nui-164itu6',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {' Select an op from the left to inspect it. '}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </>
    );
  })();
}
