import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import './ComplementarityLab.css';
import { scaleTime } from 'd3-scale';
import { Button, Input } from 'numereng-ui';
import { type ChartState, LineChart, ScatterChart, Tooltip } from 'numereng-ui/charts/numeric';
import { Fragment, useEffect, useMemo, useState } from 'react';
import type { WorkspaceRun } from '$lib/api/client';
import { loadSeries, missingSeries, seriesCacheKey, unityPerEraCache } from '$lib/api/seriesCache';
import LoadingState from '$lib/components/ui/LoadingState';
import { parseStyle, untrack } from '$lib/react/view';
import { type ConfigScore, configScores, type EvalScope, NBMC } from './payout';

// --------------------------------------------------------------------------- //
// Sub-view state and colour palette
// --------------------------------------------------------------------------- //
type SubView = 'era' | 'matrix' | 'scatters';
type CurveMode = 'rolling26' | 'drawdown' | 'per_era' | 'cumulative';
type ScatterMode = 'drawdown' | 'regime' | 'orthogonality';
// --------------------------------------------------------------------------- //
// Seed-averaged per-era NBMC series, sidebar colour sync, and blend stats
// --------------------------------------------------------------------------- //
type ConfigSeries = {
  id: string;
  experimentId: string;
  label: string;
  shortLabel: string;
  experimentName: string;
  color: string;
  rankIndex: number;
  byDate: Map<string, number>;
  dates: string[];
};
// --------------------------------------------------------------------------- //
// Sub-view 3: Non-collinear Risk & Regime Scatters (all configs)
// --------------------------------------------------------------------------- //
type AltPoint = {
  id: string;
  experimentId: string;
  experimentName: string;
  config: string;
  seeds: number;
  x: number;
  y: number;
  yMin: number;
  yMax: number;
  nbmc200: number | null;
  nbmc915: number | null;
  dd: number | null;
  ncorr: number | null;
  sharpe: number | null;
  color: string;
};
export default function ComplementarityLab(props: {
  runs: WorkspaceRun[];
  windowMode: 'full' | 'last200';
  scope?: EvalScope;
  sortMode?: 'best' | 'recent';
  singleExperimentSelected?: boolean;
  highlightedExperimentId?: string | null;
  onSeriesColorsChange?: (
    series: {
      key: string;
      color: string;
    }[],
  ) => void;
}) {
  function colorForIndex(index: number): string {
    if (index < LEAD_PALETTE.length) return LEAD_PALETTE[index];
    return `hsl(${Math.round((index * 137.508) % 360)} 62% 66%)`;
  }

  // --------------------------------------------------------------------------- //
  // Seed-averaged configs across ALL scored experiments, sorted by Best / Recent
  // --------------------------------------------------------------------------- //

  // Weight helpers (default = equal weight 1 across all active sleeves; preset buttons let you focus Top 5 / Top 10).
  // Weight helpers (default = equal weight 1 across all active sleeves; preset buttons let you focus Top 5 / Top 10).
  function weightOf(id: string): number {
    const raw = weightsById[id];
    return typeof raw === 'number' && Number.isFinite(raw) && raw >= 0 ? raw : 1;
  }
  function setWeight(id: string, value: number) {
    const clamped = Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : 0;
    weightsById = {
      ...weightsById,
      [id]: clamped,
    };
    updateWeightsById(weightsById);
  }
  function applyWeightPreset(mode: 'all' | 'top5' | 'top10') {
    if (mode === 'all') {
      weightsById = {};
      updateWeightsById(weightsById);
      return;
    }
    const keep = mode === 'top5' ? 5 : 10;
    const next: Record<string, number> = {};
    targetConfigs.forEach((item, index) => {
      next[item.id] = index < keep ? 1 : 0;
    });
    weightsById = next;
    updateWeightsById(weightsById);
  }
  // --------------------------------------------------------------------------- //
  // Seed-averaged per-era NBMC series, sidebar colour sync, and blend stats
  // --------------------------------------------------------------------------- //
  function shortTag(config: ConfigScore): string {
    if (singleExperimentSelected) {
      return config.config.length > 28 ? `${config.config.slice(0, 26)}…` : config.config;
    }
    const expCode = config.experimentName.match(/^([A-Za-z0-9-]+):/)?.[1];
    if (expCode)
      return `${expCode} · ${config.config.slice(0, 16)}${config.config.length > 16 ? '…' : ''}`;
    const expShort = config.experimentName.replace(/^Unity\s+/i, '');
    return expShort.length > 24 ? `${expShort.slice(0, 22)}…` : expShort;
  }
  function seriesMetrics(values: number[]) {
    const n = values.length;
    if (!n)
      return {
        mean: 0,
        std: 0,
        sharpe: 0,
        nwSharpe: 0,
        maxDd: 0,
        g20: 0,
      };
    const mean = values.reduce((a, b) => a + b, 0) / n;
    const centered = values.map((v) => v - mean);
    const variance = centered.reduce((a, b) => a + b * b, 0) / n;
    const std = Math.sqrt(Math.max(variance, 1e-18));
    let nwVar = variance;
    const maxLag = Math.min(12, n - 1);
    for (let lag = 1; lag <= maxLag; lag++) {
      const w = 1 - lag / (maxLag + 1);
      let cov = 0;
      for (let i = lag; i < n; i++) cov += centered[i] * centered[i - lag];
      nwVar += 2 * w * (cov / n);
    }
    const nwStd = Math.sqrt(Math.max(nwVar, 1e-18));
    let cum = 0;
    let peak = 0;
    let maxDd = 0;
    let logSum = 0;
    for (const v of values) {
      cum += v;
      if (cum > peak) peak = cum;
      if (peak - cum > maxDd) maxDd = peak - cum;
      const clipped = Math.max(-0.25, Math.min(0.25, 20 * v));
      logSum += Math.log1p(clipped);
    }
    return {
      mean,
      std,
      sharpe: mean / std,
      nwSharpe: mean / nwStd,
      maxDd,
      g20: logSum / n,
    };
  }
  // --------------------------------------------------------------------------- //
  // Sub-view 1: Era NBMC chart rows & highlight-aware series
  // --------------------------------------------------------------------------- //
  function transformSeries(values: number[], mode: CurveMode): (number | null)[] {
    if (mode === 'per_era') return values;
    if (mode === 'cumulative') {
      let acc = 0;
      return values.map((v) => (acc += v));
    }
    if (mode === 'drawdown') {
      let acc = 0;
      let peak = 0;
      return values.map((v) => {
        acc += v;
        if (acc > peak) peak = acc;
        return acc - peak;
      });
    }
    const win = Math.min(26, Math.max(4, Math.floor(values.length / 4)));
    let running = 0;
    return values.map((v, idx) => {
      running += v - (idx >= win ? values[idx - win] : 0);
      return idx >= win - 1 ? running / win : null;
    });
  }
  function pearson(a: number[], b: number[]): number | null {
    if (a.length < 4 || a.length !== b.length) return null;
    const ma = a.reduce((s, v) => s + v, 0) / a.length;
    const mb = b.reduce((s, v) => s + v, 0) / b.length;
    let num = 0;
    let da = 0;
    let db = 0;
    for (let i = 0; i < a.length; i++) {
      const xa = a[i] - ma;
      const xb = b[i] - mb;
      num += xa * xb;
      da += xa * xa;
      db += xb * xb;
    }
    const denom = Math.sqrt(da * db);
    return denom > 1e-12 ? num / denom : null;
  }

  // Pairwise overlap computation so one shorter legacy experiment never truncates the 915-date overlap of other pairs.
  // Pairwise overlap computation so one shorter legacy experiment never truncates the 915-date overlap of other pairs.

  function corrCellStyle(val: number | null, isDiag: boolean): string {
    if (isDiag || val == null)
      return 'background: rgba(148, 163, 184, 0.08); color: var(--color-muted-foreground);';
    if (val <= 0.25) return 'background: rgba(34, 197, 94, 0.22); color: #86efac;';
    if (val <= 0.45) return 'background: rgba(45, 212, 191, 0.14); color: #99f6e4;';
    if (val <= 0.7) return 'background: rgba(148, 163, 184, 0.10); color: var(--color-foreground);';
    if (val <= 0.85) return 'background: rgba(245, 158, 11, 0.18); color: #fcd34d;';
    return 'background: rgba(239, 68, 68, 0.22); color: #fca5a5;';
  }
  function gapCellStyle(val: number | null, isDiag: boolean): string {
    if (val == null)
      return 'background: rgba(148, 163, 184, 0.08); color: var(--color-muted-foreground);';
    if (isDiag) return 'background: rgba(239, 68, 68, 0.18); color: #fca5a5;';
    if (val >= 0.005) return 'background: rgba(34, 197, 94, 0.26); color: #86efac;';
    if (val > 0.001) return 'background: rgba(34, 197, 94, 0.13); color: #bbf7d0;';
    if (val >= -0.001)
      return 'background: rgba(148, 163, 184, 0.10); color: var(--color-foreground);';
    return 'background: rgba(239, 68, 68, 0.16); color: #fca5a5;';
  }

  // --------------------------------------------------------------------------- //
  // Sub-view 3: Non-collinear Risk & Regime Scatters (all configs)
  // --------------------------------------------------------------------------- //
  function nbmc915Color(value: number | null): string {
    if (value == null) return '#94a3b8';
    if (value >= 0.009) return '#22c55e';
    if (value >= 0.005) return '#38bdf8';
    if (value >= 0) return '#a1a1aa';
    return '#ef4444';
  }
  function ddColor(value: number | null, fullWindow = false): string {
    if (value == null) return '#94a3b8';
    const good = fullWindow ? 0.25 : 0.08;
    const mid = fullWindow ? 0.4 : 0.16;
    if (value <= good) return '#22c55e';
    if (value <= mid) return '#f59e0b';
    return '#ef4444';
  }
  function padded(min: number, max: number, share: number, floor: number): [number, number] {
    const pad = Math.max((max - min) * share, floor);
    return [min - pad, max + pad];
  }
  function fmt(value: number | null, digits = 5): string {
    return value == null || !Number.isFinite(value) ? 'n/a' : value.toFixed(digits);
  }
  function formatDate(value: unknown): string {
    return value instanceof Date ? value.toISOString().slice(0, 10) : '';
  }
  const {
    runs,
    windowMode,
    scope = 'legacy_915',
    sortMode = 'best',
    singleExperimentSelected = false,
    highlightedExperimentId = null,
    onSeriesColorsChange,
  } = props;
  const allowsRegimeScatter = scope !== 'lockbox';
  const fullWindowTag =
    scope === 'dev_764' ? 'Dev-764' : scope === 'lockbox' ? 'Lockbox-135+' : '915w';
  const recentWindowTag = scope === 'dev_764' ? 'Dev-200' : '200w';

  // --------------------------------------------------------------------------- //
  // Sub-view state and colour palette
  // --------------------------------------------------------------------------- //
  let [subView, updateSubView] = useState<SubView>(() => 'era');
  let [curveMode, updateCurveMode] = useState<CurveMode>(() => 'rolling26');
  let [scatterMode, updateScatterMode] = useState<ScatterMode>(() => 'drawdown');
  let [nonOverlapping, updateNonOverlapping] = useState(() => false);
  let [matrixCap, updateMatrixCap] = useState<'all' | 'top12'>(() => 'all');
  let [showPortfolio, updateShowPortfolio] = useState(() => true);
  let [weightsOpen, updateWeightsOpen] = useState(() => false);
  let [weightsQuery, updateWeightsQuery] = useState(() => '');
  let [weightsById, updateWeightsById] = useState<Record<string, number>>(() => ({}));
  let [hoveredPair, updateHoveredPair] = useState<{
    row: string;
    col: string;
  } | null>(() => null);
  const LEAD_PALETTE = [
    '#60a5fa',
    '#f59e0b',
    '#34d399',
    '#c084fc',
    '#f472b6',
    '#2dd4bf',
    '#fb923c',
    '#a3e635',
    '#818cf8',
    '#f87171',
    '#38bdf8',
    '#facc15',
  ];
  const recentConfigs = useMemo(
    () => configScores(runs, '_last_200_dates').toSorted((a, b) => b.nbmc - a.nbmc),
    [runs],
  );
  const fullConfigs = useMemo(
    () => configScores(runs, '').toSorted((a, b) => b.nbmc - a.nbmc),
    [runs],
  );
  const activeConfigs = useMemo(
    () => (windowMode === 'last200' ? recentConfigs : fullConfigs),
    [windowMode, recentConfigs, fullConfigs],
  );
  const fullById = useMemo(
    () => new Map(fullConfigs.map((item) => [item.id, item])),
    [fullConfigs],
  );
  const recentById = useMemo(
    () => new Map(recentConfigs.map((item) => [item.id, item])),
    [recentConfigs],
  );

  // Track each experiment's latest run timestamp so Recent sort matches the left sidebar exactly.
  // Track each experiment's latest run timestamp so Recent sort matches the left sidebar exactly.
  const experimentLatest = useMemo(() => {
    const map = new Map<string, string>();
    for (const run of runs) {
      const prev = map.get(run.experiment_id) ?? '';
      if (run.created_at > prev) map.set(run.experiment_id, run.created_at);
    }
    return map;
  }, [runs]);

  // Show EVERY scored experiment (best config per experiment), or ALL configs when one experiment is filtered.
  // Show EVERY scored experiment (best config per experiment), or ALL configs when one experiment is filtered.
  const targetConfigs = useMemo(() => {
    let list: ConfigScore[];
    if (singleExperimentSelected) {
      list = [...activeConfigs];
    } else {
      const bestPerExp = new Map<string, ConfigScore>();
      for (const item of activeConfigs) {
        if (!bestPerExp.has(item.experimentId)) bestPerExp.set(item.experimentId, item);
      }
      list = [...bestPerExp.values()];
    }
    return list.toSorted((a, b) => {
      if (sortMode === 'recent') {
        const la = singleExperimentSelected
          ? a.latest
          : (experimentLatest.get(a.experimentId) ?? a.latest);
        const lb = singleExperimentSelected
          ? b.latest
          : (experimentLatest.get(b.experimentId) ?? b.latest);
        return lb.localeCompare(la) || b.nbmc - a.nbmc;
      }
      return b.nbmc - a.nbmc;
    });
  }, [singleExperimentSelected, activeConfigs, sortMode, experimentLatest]);
  const hasCustomWeights = useMemo(() => Object.keys(weightsById).length > 0, [weightsById]);
  const activeWeightCount = useMemo(
    () => targetConfigs.filter((item) => weightOf(item.id) > 0).length,
    [targetConfigs, weightsById],
  );

  // --------------------------------------------------------------------------- //
  // Fast single-request batch per-era NBMC loader (shared session cache)
  // --------------------------------------------------------------------------- //
  let [seriesVersion, updateSeriesVersion] = useState(() => 0);
  let [loadingSeries, updateLoadingSeries] = useState(() => false);
  let [loadErrors, updateLoadErrors] = useState(() => 0);
  const resolvedSeries = useMemo((): ConfigSeries[] => {
    void seriesVersion;
    return targetConfigs.map((config, index) => {
      const sums = new Map<
        string,
        {
          sum: number;
          count: number;
        }
      >();
      for (const run of config.members) {
        const pairs = unityPerEraCache.get(seriesCacheKey({}, run.run_id))?.[NBMC];
        if (!pairs?.length) continue;
        for (const [date, value] of pairs) {
          const acc = sums.get(date) ?? {
            sum: 0,
            count: 0,
          };
          acc.sum += value;
          acc.count += 1;
          sums.set(date, acc);
        }
      }
      const allDates = [...sums.keys()].sort((a, b) => a.localeCompare(b));
      const dates =
        windowMode === 'last200' ? (allDates.length >= 200 ? allDates.slice(-200) : []) : allDates;
      const byDate = new Map<string, number>();
      for (const date of dates) {
        const acc = sums.get(date)!;
        byDate.set(date, acc.sum / acc.count);
      }
      return {
        id: config.id,
        experimentId: config.experimentId,
        label: singleExperimentSelected
          ? `${config.config}${config.seeds > 1 ? ` ×${config.seeds}` : ''}`
          : `${config.experimentName} · ${config.config}${config.seeds > 1 ? ` ×${config.seeds}` : ''}`,
        shortLabel: shortTag(config),
        experimentName: config.experimentName,
        color: colorForIndex(index),
        rankIndex: index,
        byDate,
        dates,
      };
    });
  }, [seriesVersion, targetConfigs, windowMode, singleExperimentSelected]);
  const loadedSeries = useMemo(
    () => resolvedSeries.filter((item) => item.dates.length > 0),
    [resolvedSeries],
  );

  // Sync matching colour dots back into the left experiment sidebar!
  // Sync matching colour dots back into the left experiment sidebar!

  // Union of dates for Era NBMC curves (so every experiment plots even if start dates differ slightly),
  // and common intersection across weighted sleeves for exact portfolio blend & matrices.
  // Union of dates for Era NBMC curves (so every experiment plots even if start dates differ slightly),
  // and common intersection across weighted sleeves for exact portfolio blend & matrices.
  const allEraDates = useMemo(() => {
    const dateSet = new Set<string>();
    for (const item of loadedSeries) {
      for (const d of item.dates) dateSet.add(d);
    }
    return [...dateSet].sort((a, b) => a.localeCompare(b));
  }, [loadedSeries]);
  const weightedSeries = useMemo(
    () => loadedSeries.filter((item) => weightOf(item.id) > 0),
    [loadedSeries, weightsById],
  );

  // Per-date weighted blend across available sleeves (renormalized on each date, requiring >= half of weighted sleeves
  // so early 2006-only legacy runs don't distort a 46-experiment blend, and one short run never truncates the timeline).
  // Per-date weighted blend across available sleeves (renormalized on each date, requiring >= half of weighted sleeves
  // so early 2006-only legacy runs don't distort a 46-experiment blend, and one short run never truncates the timeline).
  const portfolioByDate = useMemo(() => {
    const map = new Map<string, number>();
    if (weightedSeries.length < 2 || !allEraDates.length) return map;
    const minPresent =
      weightedSeries.length <= 2 ? weightedSeries.length : Math.ceil(weightedSeries.length * 0.5);
    for (const date of allEraDates) {
      let sum = 0;
      let wSum = 0;
      let present = 0;
      for (const item of weightedSeries) {
        const val = item.byDate.get(date);
        if (val == null) continue;
        const w = weightOf(item.id);
        sum += val * w;
        wSum += w;
        present += 1;
      }
      if (present >= minPresent && wSum > 0) {
        map.set(date, sum / wSum);
      }
    }
    return map;
  }, [weightedSeries, allEraDates, weightsById]);
  const blendDates = useMemo(() => [...portfolioByDate.keys()], [portfolioByDate]);
  const portfolioValues = useMemo(
    () => blendDates.map((d) => portfolioByDate.get(d) ?? 0),
    [blendDates, portfolioByDate],
  );
  const normalizedBlendWeights = useMemo(() => {
    const raw = weightedSeries.map((item) => weightOf(item.id));
    const total = raw.reduce((sum, val) => sum + val, 0);
    if (total <= 0)
      return weightedSeries.map(() => (weightedSeries.length ? 1 / weightedSeries.length : 0));
    return raw.map((val) => val / total);
  }, [weightedSeries, weightsById]);
  const singleStats = useMemo(
    () =>
      weightedSeries.map((item) => ({
        item,
        stats: seriesMetrics(item.dates.map((date) => item.byDate.get(date) ?? 0)),
      })),
    [weightedSeries],
  );
  const portfolioStats = useMemo(
    () => (portfolioValues.length ? seriesMetrics(portfolioValues) : null),
    [portfolioValues],
  );
  const bestSingleMean = useMemo(
    () => (singleStats.length ? Math.max(...singleStats.map((s) => s.stats.mean)) : 0),
    [singleStats],
  );
  const bestSingleDd = useMemo(
    () => (singleStats.length ? Math.min(...singleStats.map((s) => s.stats.maxDd)) : 0),
    [singleStats],
  );
  const avgSingleDd = useMemo(
    () =>
      singleStats.length
        ? singleStats.reduce((sum, s) => sum + s.stats.maxDd, 0) / singleStats.length
        : 0,
    [singleStats],
  );
  const eraChartData = useMemo(() => {
    if (!allEraDates.length) return [] as Record<string, Date | number | null>[];
    const perSeriesMaps = loadedSeries.map((item, idx) => {
      const transformed = transformSeries(
        item.dates.map((d) => item.byDate.get(d) ?? 0),
        curveMode,
      );
      const byDate = new Map<string, number | null>();
      item.dates.forEach((d, i) => {
        byDate.set(d, transformed[i]);
      });
      return {
        key: `s${idx}`,
        byDate,
      };
    });
    let portMap: Map<string, number | null> | null = null;
    if (showPortfolio && portfolioValues.length) {
      const pt = transformSeries(portfolioValues, curveMode);
      portMap = new Map();
      blendDates.forEach((d, i) => {
        portMap?.set(d, pt[i]);
      });
    }
    return allEraDates.map((date) => {
      const row: Record<string, Date | number | null> = {
        date: new Date(`${date}T00:00:00Z`),
      };
      for (const entry of perSeriesMaps) row[entry.key] = entry.byDate.get(date) ?? null;
      if (portMap) row.portfolio = portMap.get(date) ?? null;
      return row;
    });
  }, [allEraDates, loadedSeries, curveMode, showPortfolio, portfolioValues, blendDates]);
  const hasEraHighlight = useMemo(
    () =>
      highlightedExperimentId != null &&
      loadedSeries.some((item) => item.experimentId === highlightedExperimentId),
    [highlightedExperimentId, loadedSeries],
  );
  const eraChartSeries = useMemo(() => {
    const many = loadedSeries.length > 12;
    const styled = loadedSeries.map((item, idx) => {
      const isHighlighted = hasEraHighlight && item.experimentId === highlightedExperimentId;
      const isDimmed = hasEraHighlight && !isHighlighted;
      const isLead = idx < 12;
      return {
        key: `s${idx}`,
        experimentId: item.experimentId,
        label: item.shortLabel,
        value: `s${idx}`,
        color: item.color,
        isLead,
        props: {
          strokeWidth: isHighlighted ? 2.8 : isDimmed ? 1 : many && !isLead ? 1.05 : 1.65,
          opacity: isHighlighted
            ? 1
            : isDimmed
              ? 0.1
              : many && !isLead
                ? 0.24
                : showPortfolio && portfolioValues.length
                  ? 0.72
                  : 0.9,
        },
      };
    });
    const ordered = hasEraHighlight
      ? [
          ...styled.filter((s) => s.experimentId !== highlightedExperimentId),
          ...styled.filter((s) => s.experimentId === highlightedExperimentId),
        ]
      : many
        ? [...styled.filter((s) => !s.isLead), ...styled.filter((s) => s.isLead)]
        : styled;
    const out = ordered.map(({ key, label, value, color, props }) => ({
      key,
      label,
      value,
      color,
      props,
    }));
    if (showPortfolio && portfolioValues.length) {
      out.push({
        key: 'portfolio',
        label: `Combined (${weightedSeries.length})`,
        value: 'portfolio',
        color: '#f8fafc',
        props: {
          strokeWidth: 2.5,
          opacity: hasEraHighlight ? 0.45 : 1,
        },
      });
    }
    return out;
  }, [
    loadedSeries,
    hasEraHighlight,
    highlightedExperimentId,
    showPortfolio,
    portfolioValues,
    weightedSeries,
  ]);

  // --------------------------------------------------------------------------- //
  // Sub-view 2: Full Temporal Correlation & Worst-20% Gap-Fill Matrices
  // --------------------------------------------------------------------------- //
  const matrixSeries = useMemo(
    () => (matrixCap === 'top12' ? loadedSeries.slice(0, 12) : loadedSeries),
    [matrixCap, loadedSeries],
  );
  const matrixEvalDates = useMemo(() => {
    const stride = nonOverlapping ? 12 : 1;
    return stride > 1 ? allEraDates.filter((_, idx) => idx % stride === 0) : allEraDates;
  }, [nonOverlapping, allEraDates]);
  const matrixData = useMemo(() => {
    const evalDates = matrixEvalDates;
    const n = matrixSeries.length;
    const corr: (number | null)[][] = Array.from(
      {
        length: n,
      },
      () => Array(n).fill(null),
    );
    const gapFill: (number | null)[][] = Array.from(
      {
        length: n,
      },
      () => Array(n).fill(null),
    );
    const worstDatesByRow = matrixSeries.map((item) => {
      const present = evalDates
        .map((d) => ({
          d,
          v: item.byDate.get(d),
        }))
        .filter(
          (
            entry,
          ): entry is {
            d: string;
            v: number;
          } => entry.v != null,
        );
      present.sort((a, b) => a.v - b.v);
      const worstCount = Math.max(1, Math.floor(present.length * 0.2));
      return present.slice(0, worstCount).map((entry) => entry.d);
    });
    for (let i = 0; i < n; i++) {
      const rowMap = matrixSeries[i].byDate;
      const worstDates = worstDatesByRow[i];
      for (let j = 0; j < n; j++) {
        const colMap = matrixSeries[j].byDate;
        if (i === j) {
          corr[i][j] = 1;
        } else if (j > i) {
          const xs: number[] = [];
          const ys: number[] = [];
          for (const d of evalDates) {
            const xv = rowMap.get(d);
            const yv = colMap.get(d);
            if (xv != null && yv != null) {
              xs.push(xv);
              ys.push(yv);
            }
          }
          const c = pearson(xs, ys);
          corr[i][j] = c;
          corr[j][i] = c;
        }
        let sum = 0;
        let count = 0;
        for (const d of worstDates) {
          const val = colMap.get(d);
          if (val != null) {
            sum += val;
            count += 1;
          }
        }
        gapFill[i][j] = count > 0 ? sum / count : null;
      }
    }
    const typicalDates = matrixSeries.length
      ? Math.max(...matrixSeries.map((item) => evalDates.filter((d) => item.byDate.has(d)).length))
      : 0;
    const worstCount = Math.max(1, Math.floor(typicalDates * 0.2));
    return {
      datesCount: typicalDates,
      worstCount,
      corr,
      gapFill,
    };
  }, [matrixEvalDates, matrixSeries]);
  const effectiveScatterMode: ScatterMode =
    !allowsRegimeScatter && scatterMode === 'regime' ? 'drawdown' : scatterMode;
  const scatterPoints = useMemo((): AltPoint[] => {
    const out: AltPoint[] = [];
    const sourceList = effectiveScatterMode === 'regime' ? recentConfigs : activeConfigs;
    for (const item of sourceList) {
      const full = fullById.get(item.id);
      const recent = recentById.get(item.id);
      const nbmc200 = recent?.nbmc ?? null;
      const nbmc915 = full?.nbmc ?? null;
      const dd = item.nbmcDrawdown;
      const ncorr = item.ncorr;
      let x: number | null = null;
      let y: number | null = item.nbmc;
      let color = '#94a3b8';
      if (effectiveScatterMode === 'drawdown') {
        if (dd == null) continue;
        x = dd;
        color = nbmc915Color(nbmc915);
      } else if (effectiveScatterMode === 'regime') {
        if (nbmc915 == null || nbmc200 == null) continue;
        x = nbmc915;
        y = nbmc200;
        color = ddColor(recent?.nbmcDrawdown ?? null, false);
      } else {
        if (ncorr == null) continue;
        x = ncorr;
        color = ddColor(dd, windowMode === 'full');
      }
      out.push({
        id: item.id,
        experimentId: item.experimentId,
        experimentName: item.experimentName,
        config: item.config,
        seeds: item.seeds,
        x,
        y,
        yMin: item.nbmcMin,
        yMax: item.nbmcMax,
        nbmc200,
        nbmc915,
        dd,
        ncorr,
        sharpe: item.nbmcSharpe,
        color,
      });
    }
    return out;
  }, [effectiveScatterMode, recentConfigs, activeConfigs, fullById, recentById, windowMode]);
  const orderedScatterPoints = useMemo(
    () =>
      highlightedExperimentId == null
        ? scatterPoints
        : [
            ...scatterPoints.filter((p) => p.experimentId !== highlightedExperimentId),
            ...scatterPoints.filter((p) => p.experimentId === highlightedExperimentId),
          ],
    [highlightedExperimentId, scatterPoints],
  );
  const scatterXDomain = useMemo((): [number, number] | undefined => {
    if (!scatterPoints.length) return undefined;
    const xs = scatterPoints.map((p) => p.x);
    const [lo, hi] = padded(Math.min(...xs), Math.max(...xs), 0.05, 0.002);
    return effectiveScatterMode === 'drawdown' ? [Math.max(0, lo), hi] : [lo, hi];
  }, [scatterPoints, effectiveScatterMode]);
  const scatterYDomain = useMemo((): [number, number] | undefined => {
    if (!scatterPoints.length) return undefined;
    return padded(
      Math.min(...scatterPoints.map((p) => p.yMin)),
      Math.max(...scatterPoints.map((p) => p.yMax)),
      0.08,
      0.00035,
    );
  }, [scatterPoints]);
  const scatterMeta = useMemo(() => {
    if (effectiveScatterMode === 'drawdown') {
      return {
        title:
          windowMode === 'last200'
            ? `NBMC (${recentWindowTag}) vs. Max Drawdown`
            : `NBMC (${fullWindowTag}) vs. Max Drawdown`,
        subtitle: `best top-right (high return, shallow burn) · coloured by ${fullWindowTag} NBMC`,
        xLabel: 'Max Drawdown (inverted: lower risk →)',
        yLabel: windowMode === 'last200' ? `NBMC (${recentWindowTag})` : `NBMC (${fullWindowTag})`,
        legend: [
          {
            label: `${fullWindowTag} ≥ 0.009`,
            color: '#22c55e',
          },
          {
            label: '0.005–0.009',
            color: '#38bdf8',
          },
          {
            label: '0–0.005',
            color: '#a1a1aa',
          },
          {
            label: '< 0',
            color: '#ef4444',
          },
        ],
      };
    }
    if (effectiveScatterMode === 'regime') {
      return {
        title: `Regime Check · ${recentWindowTag} vs. ${fullWindowTag}`,
        subtitle: `top-right = beats both ${recentWindowTag} and ${fullWindowTag} · dashed line is y = x · coloured by DD200`,
        xLabel: `Full Window NBMC (${fullWindowTag})`,
        yLabel: `Recent NBMC (${recentWindowTag})`,
        legend: [
          {
            label: 'DD200 ≤ 0.08',
            color: '#22c55e',
          },
          {
            label: '0.08–0.16',
            color: '#f59e0b',
          },
          {
            label: '> 0.16',
            color: '#ef4444',
          },
        ],
      };
    }
    const ddLegend =
      windowMode === 'full'
        ? [
            {
              label: 'DD ≤ 0.25',
              color: '#22c55e',
            },
            {
              label: '0.25–0.40',
              color: '#f59e0b',
            },
            {
              label: '> 0.40',
              color: '#ef4444',
            },
          ]
        : [
            {
              label: 'DD200 ≤ 0.08',
              color: '#22c55e',
            },
            {
              label: '0.08–0.16',
              color: '#f59e0b',
            },
            {
              label: '> 0.16',
              color: '#ef4444',
            },
          ];
    return {
      title:
        windowMode === 'last200'
          ? `Orthogonality · NBMC vs. NCORR (${recentWindowTag})`
          : `Orthogonality · NBMC vs. NCORR (${fullWindowTag})`,
      subtitle:
        'top-left = high unique alpha with low benchmark similarity (low live CWMM) · coloured by drawdown',
      xLabel:
        windowMode === 'last200'
          ? `NCORR (${recentWindowTag}, benchmark alignment)`
          : `NCORR (${fullWindowTag})`,
      yLabel: windowMode === 'last200' ? `NBMC (${recentWindowTag})` : `NBMC (${fullWindowTag})`,
      legend: ddLegend,
    };
  }, [effectiveScatterMode, windowMode, fullWindowTag, recentWindowTag]);
  const filteredWeightTargets = useMemo(() => {
    const needle = weightsQuery.trim().toLowerCase();
    if (!needle) return resolvedSeries;
    return resolvedSeries.filter((item) =>
      `${item.shortLabel} ${item.label} ${item.experimentName}`.toLowerCase().includes(needle),
    );
  }, [weightsQuery, resolvedSeries]);
  // Keyed by run ids, not array identity, so parent re-renders never restart an in-flight batch.
  const neededRunIds = useMemo(
    () =>
      targetConfigs
        .flatMap((config) => config.members.map((run) => run.run_id))
        .toSorted()
        .join(','),
    [targetConfigs],
  );
  useEffect(() => {
    if (subView === 'scatters') return;
    void neededRunIds;
    const neededRuns = untrack(() => targetConfigs).flatMap((config) => config.members);
    if (!missingSeries(neededRuns, [NBMC]).length) {
      loadingSeries = false;
      updateLoadingSeries(loadingSeries);
      return;
    }
    const controller = new AbortController();
    loadingSeries = neededRuns.every(
      (run) => !unityPerEraCache.has(seriesCacheKey({}, run.run_id)),
    );
    updateLoadingSeries(loadingSeries);
    loadErrors = 0;
    updateLoadErrors(loadErrors);
    void loadSeries({ runs: neededRuns, metricKeys: [NBMC], signal: controller.signal }).then(
      ({ failed }) => {
        if (controller.signal.aborted) return;
        loadErrors = failed.length;
        updateLoadErrors(loadErrors);
        loadingSeries = false;
        updateLoadingSeries(loadingSeries);
        seriesVersion += 1;
        updateSeriesVersion(seriesVersion);
      },
    );
    return () => controller.abort();
  }, [subView, neededRunIds]);
  useEffect(() => {
    if (!onSeriesColorsChange) return;
    if (subView === 'scatters' || singleExperimentSelected) {
      onSeriesColorsChange([]);
      return;
    }
    onSeriesColorsChange(
      resolvedSeries.map((item) => ({
        key: item.experimentId,
        color: item.color,
      })),
    );
  }, [onSeriesColorsChange, subView, singleExperimentSelected, resolvedSeries]);
  return (() => {
    const eraTooltip = ({ context }: { context: ChartState }) =>
      (() => {
        const row = context.tooltip?.data as Record<string, Date | number | null> | undefined;
        return (
          <>
            {row
              ? (() => {
                  const portVal =
                    typeof row.portfolio === 'number' && Number.isFinite(row.portfolio)
                      ? row.portfolio
                      : null;
                  const entries = loadedSeries
                    .map((item, idx) => ({
                      item,
                      val: typeof row[`s${idx}`] === 'number' ? (row[`s${idx}`] as number) : null,
                    }))
                    .filter(
                      (
                        entry,
                      ): entry is {
                        item: ConfigSeries;
                        val: number;
                      } => entry.val != null && Number.isFinite(entry.val),
                    )
                    .sort((a, b) => b.val - a.val);
                  const pinned = highlightedExperimentId
                    ? entries.find((e) => e.item.experimentId === highlightedExperimentId)
                    : undefined;
                  const topEntries = entries.slice(0, 8);
                  const shown =
                    pinned && !topEntries.some((e) => e.item.id === pinned.item.id)
                      ? [pinned, ...topEntries.slice(0, 7)]
                      : topEntries;
                  return (
                    <Tooltip.Root context={context}>
                      {() => (
                        <>
                          <div
                            className={[
                              'min-w-[230px] max-w-[330px] space-y-1.5 text-xs',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            <div
                              className={[
                                'flex items-center justify-between gap-2 font-medium text-foreground',
                                'nui-q2owhe',
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              <span className="nui-q2owhe">{formatDate(row.date)}</span>
                              {portVal != null ? (
                                <span
                                  className={[
                                    'font-mono text-[11px] tabular-nums text-slate-100',
                                    'nui-q2owhe',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  {'Blend '}
                                  {portVal.toFixed(4)}
                                </span>
                              ) : null}
                            </div>
                            <div
                              className={['space-y-0.5 text-[11px] tabular-nums', 'nui-q2owhe']
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {shown.length
                                ? Array.from(shown).map((entry, __index) => (
                                    <Fragment key={entry.item.id}>
                                      <div
                                        className={[
                                          `flex items-center justify-between gap-3 ${entry.item.experimentId === highlightedExperimentId ? 'font-semibold text-foreground' : 'text-foreground/85'}`,
                                          'nui-q2owhe',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            'flex min-w-0 items-center gap-1.5',
                                            'nui-q2owhe',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <span
                                            className={[
                                              'size-2 shrink-0 rounded-full',
                                              'nui-q2owhe',
                                            ]
                                              .filter(Boolean)
                                              .join(' ')}
                                            style={{
                                              background: entry.item.color,
                                            }}
                                          ></span>
                                          <span
                                            className={['truncate', 'nui-q2owhe']
                                              .filter(Boolean)
                                              .join(' ')}
                                          >
                                            {entry.item.shortLabel}
                                          </span>
                                        </span>
                                        <span
                                          className={['shrink-0 font-mono', 'nui-q2owhe']
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {entry.val.toFixed(4)}
                                        </span>
                                      </div>
                                    </Fragment>
                                  ))
                                : null}
                              {entries.length > shown.length ? (
                                <div
                                  className={[
                                    'pt-0.5 text-[10px] text-muted-foreground',
                                    'nui-q2owhe',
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
    const scatterTooltip = ({ context }: { context: ChartState }) =>
      (() => {
        const point = context.tooltip?.data as AltPoint | undefined;
        return (
          <>
            {point ? (
              <Tooltip.Root context={context}>
                {() => (
                  <>
                    <div
                      className={['min-w-[260px] max-w-[340px] space-y-2 text-xs', 'nui-q2owhe']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <div className={['font-medium', 'nui-q2owhe'].filter(Boolean).join(' ')}>
                        {point.config}
                      </div>
                      <div
                        className={['truncate text-[11px] text-muted-foreground', 'nui-q2owhe']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {point.experimentName}
                      </div>
                      <div
                        className={[
                          'grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-[11px] tabular-nums',
                          'nui-q2owhe',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <span
                          className={['text-muted-foreground', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'NBMC200'}
                        </span>
                        <span className="nui-q2owhe">{fmt(point.nbmc200)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'NBMC915 (18y)'}
                        </span>
                        <span className="nui-q2owhe">{fmt(point.nbmc915)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'Max drawdown'}
                        </span>
                        <span className="nui-q2owhe">{fmt(point.dd, 4)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'NBMC Sharpe'}
                        </span>
                        <span className="nui-q2owhe">{fmt(point.sharpe, 2)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'NCORR'}
                        </span>
                        <span className="nui-q2owhe">{fmt(point.ncorr)}</span>
                        <span
                          className={['text-muted-foreground', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'Seeds'}
                        </span>
                        <span className="nui-q2owhe">
                          {point.seeds}
                          {point.seeds > 1 ? ` · ${fmt(point.yMin)} to ${fmt(point.yMax)}` : ''}
                        </span>
                      </div>
                    </div>
                  </>
                )}
              </Tooltip.Root>
            ) : null}
          </>
        );
      })();
    return (
      <section
        aria-label="Complementarity analysis"
        className={['flex min-h-0 flex-1 flex-col gap-2 overflow-hidden', 'nui-q2owhe']
          .filter(Boolean)
          .join(' ')}
      >
        <div
          className={['flex shrink-0 flex-wrap items-center justify-between gap-2', 'nui-q2owhe']
            .filter(Boolean)
            .join(' ')}
        >
          <div
            role="tablist"
            aria-label="Complementarity chart type"
            className={[
              'flex flex-wrap items-center gap-1 rounded-md border border-border bg-background/40 p-0.5 text-xs',
              'nui-q2owhe',
            ]
              .filter(Boolean)
              .join(' ')}
          >
            {[
              ['era', 'Era NBMC'],
              ['matrix', 'Correlation & Gap-Fill'],
              ['scatters', 'Risk & Regime Scatters'],
            ].length
              ? Array.from([
                  ['era', 'Era NBMC'],
                  ['matrix', 'Correlation & Gap-Fill'],
                  ['scatters', 'Risk & Regime Scatters'],
                ]).map(([key, label], __index) => (
                  <Fragment key={key}>
                    <Button
                      variant="control"
                      type="button"
                      role="tab"
                      aria-selected={subView === key}
                      onClick={() => {
                        subView = key as SubView;
                        updateSubView(subView);
                        return subView;
                      }}
                      className={[
                        `rounded px-2.5 py-1 font-medium transition-colors ${subView === key ? 'bg-primary text-primary-foreground' : 'text-muted-foreground hover:text-foreground'}`,
                        'nui-q2owhe',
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
          {subView === 'era' ? (
            <div
              className={['flex flex-wrap items-center gap-1.5 text-xs', 'nui-q2owhe']
                .filter(Boolean)
                .join(' ')}
            >
              <span
                className={[
                  'hidden text-[11px] text-muted-foreground tabular-nums xl:inline',
                  'nui-q2owhe',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {' All '}
                {loadedSeries.length || targetConfigs.length}
                {singleExperimentSelected ? 'configs' : 'experiments'}
                {' · '}
                {sortMode === 'recent' ? 'recent first' : 'best first'}
              </span>
              <section
                aria-label="Era curve transform"
                className={['flex overflow-hidden rounded-md border border-border', 'nui-q2owhe']
                  .filter(Boolean)
                  .join(' ')}
              >
                {[
                  ['rolling26', 'Rolling 26w'],
                  ['drawdown', 'Drawdown'],
                  ['per_era', 'Per-era'],
                  ['cumulative', 'Cumulative'],
                ].length
                  ? Array.from([
                      ['rolling26', 'Rolling 26w'],
                      ['drawdown', 'Drawdown'],
                      ['per_era', 'Per-era'],
                      ['cumulative', 'Cumulative'],
                    ]).map(([key, label], __index) => (
                      <Fragment key={key}>
                        <Button
                          variant="control"
                          type="button"
                          aria-pressed={curveMode === key}
                          onClick={() => {
                            curveMode = key as CurveMode;
                            updateCurveMode(curveMode);
                            return curveMode;
                          }}
                          className={[
                            `px-2 py-1 transition-colors ${curveMode === key ? 'bg-muted text-foreground font-medium' : 'text-muted-foreground hover:text-foreground'}`,
                            'nui-q2owhe',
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
              <Button
                variant="control"
                type="button"
                aria-pressed={showPortfolio}
                onClick={() => {
                  showPortfolio = !showPortfolio;
                  updateShowPortfolio(showPortfolio);
                  return showPortfolio;
                }}
                className={[
                  `rounded-md border border-border px-2 py-1 transition-colors ${showPortfolio ? 'bg-muted text-foreground' : 'text-muted-foreground'}`,
                  'nui-q2owhe',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {'Blend'}
              </Button>
              {showPortfolio && targetConfigs.length >= 2 ? (
                <div className={['relative', 'nui-q2owhe'].filter(Boolean).join(' ')}>
                  <Button
                    variant="control"
                    type="button"
                    aria-expanded={weightsOpen}
                    onClick={() => {
                      weightsOpen = !weightsOpen;
                      updateWeightsOpen(weightsOpen);
                      return weightsOpen;
                    }}
                    className={[
                      `rounded-md border border-border px-2 py-1 transition-colors hover:text-foreground ${hasCustomWeights ? 'border-primary/60 text-foreground' : 'text-muted-foreground'}`,
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Weights ('}
                    {activeWeightCount}
                    {')'}
                  </Button>
                  {weightsOpen ? (
                    <div
                      className={[
                        'absolute right-0 top-full z-30 mt-1.5 w-[340px] rounded-lg border border-border bg-card p-2.5 shadow-xl',
                        'nui-q2owhe',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <div
                        className={['flex items-center justify-between gap-2 pb-2', 'nui-q2owhe']
                          .filter(Boolean)
                          .join(' ')}
                      >
                        <div
                          className={['flex items-center gap-1 text-[11px]', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <Button
                            variant="control"
                            type="button"
                            onClick={() => applyWeightPreset('all')}
                            className={[
                              'rounded border border-border px-1.5 py-0.5 hover:bg-muted',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'All equal'}
                          </Button>
                          <Button
                            variant="control"
                            type="button"
                            onClick={() => applyWeightPreset('top5')}
                            className={[
                              'rounded border border-border px-1.5 py-0.5 hover:bg-muted',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Top 5'}
                          </Button>
                          <Button
                            variant="control"
                            type="button"
                            onClick={() => applyWeightPreset('top10')}
                            className={[
                              'rounded border border-border px-1.5 py-0.5 hover:bg-muted',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Top 10'}
                          </Button>
                        </div>
                        <Button
                          variant="control"
                          type="button"
                          onClick={() => {
                            weightsOpen = false;
                            updateWeightsOpen(weightsOpen);
                            return weightsOpen;
                          }}
                          className={[
                            'rounded px-1.5 py-0.5 text-xs text-muted-foreground hover:text-foreground',
                            'nui-q2owhe',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          {'Done'}
                        </Button>
                      </div>
                      <Input
                        type="search"
                        value={weightsQuery}
                        onChange={(event) => {
                          const next = event.currentTarget.value;
                          weightsQuery = next;
                          updateWeightsQuery(weightsQuery);
                        }}
                        placeholder="Filter sleeves…"
                        aria-label="Filter blend sleeves"
                        className={[
                          'mb-2 w-full rounded border border-border bg-background/60 px-2 py-1 text-xs focus:outline-none focus:ring-1 focus:ring-ring',
                          'nui-q2owhe',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      />
                      <ul
                        className={[
                          'max-h-64 divide-y divide-border/30 overflow-y-auto text-xs',
                          'nui-q2owhe',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                      >
                        {filteredWeightTargets.length
                          ? Array.from(filteredWeightTargets).map((item, __index) => (
                              <Fragment key={item.id}>
                                <li
                                  className={[
                                    'flex items-center justify-between gap-2 py-1',
                                    'nui-q2owhe',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <span
                                    className={['flex min-w-0 items-center gap-1.5', 'nui-q2owhe']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    <span
                                      className={['size-2 shrink-0 rounded-full', 'nui-q2owhe']
                                        .filter(Boolean)
                                        .join(' ')}
                                      style={{
                                        background: item.color,
                                      }}
                                    ></span>
                                    <span
                                      title={item.label}
                                      className={['truncate text-foreground/90', 'nui-q2owhe']
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {item.shortLabel}
                                    </span>
                                  </span>
                                  <Input
                                    type="number"
                                    min="0"
                                    max="100"
                                    step="1"
                                    aria-label={`Weight for ${item.shortLabel}`}
                                    value={weightOf(item.id)}
                                    onInput={(event) =>
                                      setWeight(item.id, Number(event.currentTarget.value))
                                    }
                                    className={[
                                      'w-12 shrink-0 rounded border border-border/70 bg-background px-1.5 py-0.5 text-right font-mono text-[11px] tabular-nums focus:outline-none focus:ring-1 focus:ring-ring',
                                      'nui-q2owhe',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  />
                                </li>
                              </Fragment>
                            ))
                          : null}
                      </ul>
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          ) : subView === 'matrix' ? (
            <div
              className={['flex flex-wrap items-center gap-1.5 text-xs', 'nui-q2owhe']
                .filter(Boolean)
                .join(' ')}
            >
              <span
                className={['text-[11px] text-muted-foreground tabular-nums', 'nui-q2owhe']
                  .filter(Boolean)
                  .join(' ')}
              >
                {matrixSeries.length}
                {singleExperimentSelected ? 'configs' : 'experiments'}
                {' · '}
                {sortMode === 'recent' ? 'recent first' : 'best first'}
              </span>
              {loadedSeries.length > 12 ? (
                <section
                  aria-label="Matrix scope"
                  className={['flex overflow-hidden rounded-md border border-border', 'nui-q2owhe']
                    .filter(Boolean)
                    .join(' ')}
                >
                  <Button
                    variant="control"
                    type="button"
                    aria-pressed={matrixCap === 'all'}
                    onClick={() => {
                      matrixCap = 'all';
                      updateMatrixCap(matrixCap);
                      return matrixCap;
                    }}
                    className={[
                      `px-2 py-1 transition-colors ${matrixCap === 'all' ? 'bg-muted text-foreground font-medium' : 'text-muted-foreground hover:text-foreground'}`,
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'All ('}
                    {loadedSeries.length}
                    {')'}
                  </Button>
                  <Button
                    variant="control"
                    type="button"
                    aria-pressed={matrixCap === 'top12'}
                    onClick={() => {
                      matrixCap = 'top12';
                      updateMatrixCap(matrixCap);
                      return matrixCap;
                    }}
                    className={[
                      `px-2 py-1 transition-colors ${matrixCap === 'top12' ? 'bg-muted text-foreground font-medium' : 'text-muted-foreground hover:text-foreground'}`,
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Top 12'}
                  </Button>
                </section>
              ) : null}
              <section
                aria-label="Sampling cadence"
                className={['flex overflow-hidden rounded-md border border-border', 'nui-q2owhe']
                  .filter(Boolean)
                  .join(' ')}
              >
                <Button
                  variant="control"
                  type="button"
                  aria-pressed={!nonOverlapping}
                  onClick={() => {
                    nonOverlapping = false;
                    updateNonOverlapping(nonOverlapping);
                    return nonOverlapping;
                  }}
                  className={[
                    `px-2 py-1 transition-colors ${!nonOverlapping ? 'bg-muted text-foreground font-medium' : 'text-muted-foreground hover:text-foreground'}`,
                    'nui-q2owhe',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'Weekly ('}
                  {matrixData.datesCount}
                  {')'}
                </Button>
                <Button
                  variant="control"
                  type="button"
                  aria-pressed={nonOverlapping}
                  onClick={() => {
                    nonOverlapping = true;
                    updateNonOverlapping(nonOverlapping);
                    return nonOverlapping;
                  }}
                  className={[
                    `px-2 py-1 transition-colors ${nonOverlapping ? 'bg-muted text-foreground font-medium' : 'text-muted-foreground hover:text-foreground'}`,
                    'nui-q2owhe',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'12w non-overlap'}
                </Button>
              </section>
            </div>
          ) : (
            <section
              aria-label="Scatter type"
              className={[
                'flex overflow-hidden rounded-md border border-border text-xs',
                'nui-q2owhe',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {(allowsRegimeScatter
                ? [
                    ['drawdown', 'Risk (DD)'],
                    ['regime', `${recentWindowTag} vs ${fullWindowTag}`],
                    ['orthogonality', 'Orthogonality (NCORR)'],
                  ]
                : [
                    ['drawdown', 'Risk (DD)'],
                    ['orthogonality', 'Orthogonality (NCORR)'],
                  ]
              ).map(([key, label]) => (
                <Fragment key={key}>
                  <Button
                    variant="control"
                    type="button"
                    aria-pressed={effectiveScatterMode === key}
                    onClick={() => {
                      scatterMode = key as ScatterMode;
                      updateScatterMode(scatterMode);
                      return scatterMode;
                    }}
                    className={[
                      `px-2.5 py-1 transition-colors ${effectiveScatterMode === key ? 'bg-muted text-foreground font-medium' : 'text-muted-foreground hover:text-foreground'}`,
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {label}
                  </Button>
                </Fragment>
              ))}
            </section>
          )}
        </div>
        {subView === 'era' &&
        showPortfolio &&
        loadedSeries.length >= 2 &&
        loadedSeries.length <= 6 ? (
          <div
            className={['flex shrink-0 flex-wrap items-center gap-1.5 text-xs', 'nui-q2owhe']
              .filter(Boolean)
              .join(' ')}
          >
            {loadedSeries.length
              ? Array.from(loadedSeries).map((item, __index) => (
                  <Fragment key={item.id}>
                    {(() => {
                      const wIdx = weightedSeries.findIndex((s) => s.id === item.id);
                      const pct =
                        wIdx >= 0 ? Math.round((normalizedBlendWeights[wIdx] ?? 0) * 100) : 0;
                      return (
                        <div
                          className={[
                            'inline-flex items-center gap-1.5 rounded border border-border/70 bg-background/50 px-2 py-0.5',
                            'nui-q2owhe',
                          ]
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['size-2 shrink-0 rounded-full', 'nui-q2owhe']
                              .filter(Boolean)
                              .join(' ')}
                            style={{
                              background: item.color,
                            }}
                          ></span>
                          <span
                            title={item.label}
                            className={['max-w-[160px] truncate text-foreground/90', 'nui-q2owhe']
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {item.shortLabel}
                          </span>
                          <Input
                            type="number"
                            min="0"
                            max="100"
                            step="1"
                            aria-label={`Weight for ${item.shortLabel}`}
                            value={weightOf(item.id)}
                            onInput={(event) =>
                              setWeight(item.id, Number(event.currentTarget.value))
                            }
                            className={[
                              'w-10 rounded border border-border/60 bg-card px-1 py-0.2 text-right font-mono text-[11px] tabular-nums focus:outline-none focus:ring-1 focus:ring-ring',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          />
                          <span
                            className={[
                              'font-mono text-[10px] text-muted-foreground tabular-nums',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {pct}
                            {'%'}
                          </span>
                        </div>
                      );
                    })()}
                  </Fragment>
                ))
              : null}
          </div>
        ) : null}
        {subView === 'era' ? (
          <>
            {portfolioStats && showPortfolio ? (
              <div
                className={[
                  'flex shrink-0 flex-wrap items-center gap-x-5 gap-y-1 rounded-md border border-border/60 bg-background/35 px-3 py-1.5 text-xs tabular-nums',
                  'nui-q2owhe',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <span className="nui-q2owhe">
                  <span
                    className={[
                      'text-[10px] uppercase tracking-wider text-muted-foreground',
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Blend Mean'}
                  </span>
                  <span
                    className={['ml-1 font-mono font-semibold text-foreground', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {portfolioStats.mean.toFixed(5)}
                  </span>
                  <span
                    className={['text-[10px] text-muted-foreground', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'(best '}
                    {bestSingleMean.toFixed(5)}
                    {')'}
                  </span>
                </span>
                <span className="nui-q2owhe">
                  <span
                    className={[
                      'text-[10px] uppercase tracking-wider text-muted-foreground',
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'Max DD'}
                  </span>
                  <span
                    className={[
                      `ml-1 font-mono font-semibold ${portfolioStats.maxDd <= bestSingleDd ? 'text-emerald-400' : 'text-foreground'}`,
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {portfolioStats.maxDd.toFixed(4)}
                  </span>
                  <span
                    className={['text-[10px] text-muted-foreground', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'(avg '}
                    {avgSingleDd.toFixed(4)}
                    {')'}
                  </span>
                </span>
                <span className="nui-q2owhe">
                  <span
                    className={[
                      'text-[10px] uppercase tracking-wider text-muted-foreground',
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'NW-12w Sh'}
                  </span>
                  <span
                    className={['ml-1 font-mono font-semibold text-foreground', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {portfolioStats.nwSharpe.toFixed(3)}
                  </span>
                  <span
                    className={['text-[10px] text-muted-foreground', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'(naive '}
                    {portfolioStats.sharpe.toFixed(2)}
                    {')'}
                  </span>
                </span>
                <span className="nui-q2owhe">
                  <span
                    className={[
                      'text-[10px] uppercase tracking-wider text-muted-foreground',
                      'nui-q2owhe',
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {'g(k=20)'}
                  </span>
                  <span
                    className={['ml-1 font-mono font-semibold text-foreground', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {portfolioStats.g20.toFixed(4)}
                  </span>
                </span>
                <span
                  className={['ml-auto text-[11px] text-muted-foreground', 'nui-q2owhe']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {blendDates.length}
                  {' dates'}
                </span>
              </div>
            ) : null}
            {loadErrors > 0 ? (
              <p
                role="status"
                className={['shrink-0 text-xs text-amber-300', 'nui-q2owhe']
                  .filter(Boolean)
                  .join(' ')}
              >
                {'Could not load per-era scores for '}
                {loadErrors}
                {' run(s).'}
              </p>
            ) : null}
            <section
              aria-label="Era NBMC complementarity chart"
              className={['comp-chart relative min-h-0 min-w-0 flex-1 w-full', 'nui-q2owhe']
                .filter(Boolean)
                .join(' ')}
            >
              {loadingSeries && !eraChartData.length ? (
                <LoadingState
                  variant="chart"
                  label="Loading per-era NBMC series for all experiments"
                ></LoadingState>
              ) : eraChartData.length ? (
                <LineChart
                  data={eraChartData}
                  x="date"
                  xScale={scaleTime()}
                  series={eraChartSeries}
                  axis={true}
                  grid={true}
                  padding={{
                    left: 48,
                    bottom: 24,
                    top: 6,
                    right: 8,
                  }}
                  tooltip={eraTooltip}
                  props={{
                    xAxis: {
                      ticks: 7,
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
                <div
                  className={[
                    'flex h-full items-center justify-center text-sm text-muted-foreground',
                    'nui-q2owhe',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'No per-era NBMC series available in this window.'}
                </div>
              )}
            </section>
          </>
        ) : subView === 'matrix' ? (
          loadingSeries && !loadedSeries.length ? (
            <LoadingState
              variant="chart"
              label="Computing temporal correlation and gap-fill matrices"
            ></LoadingState>
          ) : matrixSeries.length >= 2 && matrixData.datesCount >= 4 ? (
            <>
              <div
                className={[
                  'grid min-h-0 flex-1 gap-3 overflow-hidden xl:grid-cols-2',
                  'nui-q2owhe',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                <section
                  className={[
                    'flex min-h-0 flex-col gap-1.5 rounded-md border border-border/70 bg-background/25 p-2.5',
                    'nui-q2owhe',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div
                    className={['flex shrink-0 items-baseline justify-between gap-2', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <h3
                      className={['text-xs font-semibold text-foreground', 'nui-q2owhe']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Temporal NBMC(t) Correlation'}
                    </h3>
                    <span
                      className={['text-[11px] text-muted-foreground tabular-nums', 'nui-q2owhe']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {matrixData.datesCount}
                      {nonOverlapping ? '12w quarters' : 'dates'}
                      {' · green = orthogonal'}
                    </span>
                  </div>
                  <div
                    className={['min-h-0 flex-1 overflow-auto', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <Table
                      className={[
                        'border-separate border-spacing-0.5 text-[10px] tabular-nums',
                        'nui-q2owhe',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <TableHeader className="nui-q2owhe">
                        <TableRow className="nui-q2owhe">
                          <TableHead
                            className={[
                              'sticky left-0 top-0 z-20 bg-card px-1.5 py-1 text-left font-normal text-muted-foreground',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'Experiment'}
                          </TableHead>
                          {matrixSeries.length
                            ? Array.from(matrixSeries).map((colItem, j) => (
                                <Fragment key={colItem.id}>
                                  {(() => {
                                    const colHi =
                                      highlightedExperimentId != null &&
                                      colItem.experimentId === highlightedExperimentId;
                                    return (
                                      <TableHead
                                        title={colItem.label}
                                        className={[
                                          `sticky top-0 z-10 bg-card px-1 py-1 text-center font-medium ${colHi ? 'text-foreground' : 'text-muted-foreground'}`,
                                          'nui-q2owhe',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            'inline-flex items-center gap-0.5',
                                            'nui-q2owhe',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <span
                                            className={['size-1.5 rounded-full', 'nui-q2owhe']
                                              .filter(Boolean)
                                              .join(' ')}
                                            style={{
                                              background: colItem.color,
                                            }}
                                          ></span>
                                          {j + 1}
                                        </span>
                                      </TableHead>
                                    );
                                  })()}
                                </Fragment>
                              ))
                            : null}
                        </TableRow>
                      </TableHeader>
                      <TableBody className="nui-q2owhe">
                        {matrixSeries.length
                          ? Array.from(matrixSeries).map((rowItem, i) => (
                              <Fragment key={rowItem.id}>
                                {(() => {
                                  const rowHi =
                                    highlightedExperimentId != null &&
                                    rowItem.experimentId === highlightedExperimentId;
                                  return (
                                    <TableRow className="nui-q2owhe">
                                      <TableCell
                                        title={rowItem.label}
                                        className={[
                                          `sticky left-0 z-10 max-w-[165px] truncate bg-card py-0.5 pl-1 pr-2 font-medium ${rowHi ? 'text-foreground' : 'text-foreground/85'}`,
                                          'nui-q2owhe',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            'mr-1 inline-block size-1.5 rounded-full align-middle',
                                            'nui-q2owhe',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                          style={{
                                            background: rowItem.color,
                                          }}
                                        ></span>
                                        <span
                                          className={[
                                            'mr-1 font-mono text-[9px] text-muted-foreground',
                                            'nui-q2owhe',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {i + 1}
                                        </span>
                                        {rowItem.shortLabel}
                                      </TableCell>
                                      {matrixSeries.length
                                        ? Array.from(matrixSeries).map((colItem, j) => (
                                            <Fragment key={colItem.id}>
                                              {(() => {
                                                const val = matrixData.corr[i][j];
                                                const cellHi =
                                                  (hoveredPair?.row === rowItem.id &&
                                                    hoveredPair?.col === colItem.id) ||
                                                  (highlightedExperimentId != null &&
                                                    (rowItem.experimentId ===
                                                      highlightedExperimentId ||
                                                      colItem.experimentId ===
                                                        highlightedExperimentId));
                                                return (
                                                  <TableCell
                                                    onMouseEnter={() => {
                                                      hoveredPair = {
                                                        row: rowItem.id,
                                                        col: colItem.id,
                                                      };
                                                      updateHoveredPair(hoveredPair);
                                                      return hoveredPair;
                                                    }}
                                                    onMouseLeave={() => {
                                                      hoveredPair = null;
                                                      updateHoveredPair(hoveredPair);
                                                      return hoveredPair;
                                                    }}
                                                    className={[
                                                      `min-w-[34px] rounded-[3px] px-1 py-1 text-center font-mono ${cellHi ? 'ring-1 ring-foreground/70' : ''}`,
                                                      'nui-q2owhe',
                                                    ]
                                                      .filter(Boolean)
                                                      .join(' ')}
                                                    style={{
                                                      ...parseStyle(corrCellStyle(val, i === j)),
                                                    }}
                                                  >
                                                    {val == null ? '—' : val.toFixed(2)}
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
                          : null}
                      </TableBody>
                    </Table>
                  </div>
                </section>
                <section
                  className={[
                    'flex min-h-0 flex-col gap-1.5 rounded-md border border-border/70 bg-background/25 p-2.5',
                    'nui-q2owhe',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  <div
                    className={['flex shrink-0 items-baseline justify-between gap-2', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <h3
                      className={['text-xs font-semibold text-foreground', 'nui-q2owhe']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Worst-20% Burn Gap-Fill'}
                    </h3>
                    <span
                      className={['text-[11px] text-muted-foreground tabular-nums', 'nui-q2owhe']
                        .filter(Boolean)
                        .join(' ')}
                    >
                      {'Col mean NBMC during Row’s worst '}
                      {matrixData.worstCount}
                      {' dates'}
                    </span>
                  </div>
                  <div
                    className={['min-h-0 flex-1 overflow-auto', 'nui-q2owhe']
                      .filter(Boolean)
                      .join(' ')}
                  >
                    <Table
                      className={[
                        'border-separate border-spacing-0.5 text-[10px] tabular-nums',
                        'nui-q2owhe',
                      ]
                        .filter(Boolean)
                        .join(' ')}
                    >
                      <TableHeader className="nui-q2owhe">
                        <TableRow className="nui-q2owhe">
                          <TableHead
                            className={[
                              'sticky left-0 top-0 z-20 bg-card px-1.5 py-1 text-left font-normal text-muted-foreground',
                              'nui-q2owhe',
                            ]
                              .filter(Boolean)
                              .join(' ')}
                          >
                            {'When this burns…'}
                          </TableHead>
                          {matrixSeries.length
                            ? Array.from(matrixSeries).map((colItem, j) => (
                                <Fragment key={colItem.id}>
                                  {(() => {
                                    const colHi =
                                      highlightedExperimentId != null &&
                                      colItem.experimentId === highlightedExperimentId;
                                    return (
                                      <TableHead
                                        title={colItem.label}
                                        className={[
                                          `sticky top-0 z-10 bg-card px-1 py-1 text-center font-medium ${colHi ? 'text-foreground' : 'text-muted-foreground'}`,
                                          'nui-q2owhe',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            'inline-flex items-center gap-0.5',
                                            'nui-q2owhe',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          <span
                                            className={['size-1.5 rounded-full', 'nui-q2owhe']
                                              .filter(Boolean)
                                              .join(' ')}
                                            style={{
                                              background: colItem.color,
                                            }}
                                          ></span>
                                          {j + 1}
                                        </span>
                                      </TableHead>
                                    );
                                  })()}
                                </Fragment>
                              ))
                            : null}
                        </TableRow>
                      </TableHeader>
                      <TableBody className="nui-q2owhe">
                        {matrixSeries.length
                          ? Array.from(matrixSeries).map((rowItem, i) => (
                              <Fragment key={rowItem.id}>
                                {(() => {
                                  const rowHi =
                                    highlightedExperimentId != null &&
                                    rowItem.experimentId === highlightedExperimentId;
                                  return (
                                    <TableRow className="nui-q2owhe">
                                      <TableCell
                                        title={rowItem.label}
                                        className={[
                                          `sticky left-0 z-10 max-w-[165px] truncate bg-card py-0.5 pl-1 pr-2 font-medium ${rowHi ? 'text-foreground' : 'text-foreground/85'}`,
                                          'nui-q2owhe',
                                        ]
                                          .filter(Boolean)
                                          .join(' ')}
                                      >
                                        <span
                                          className={[
                                            'mr-1 inline-block size-1.5 rounded-full align-middle',
                                            'nui-q2owhe',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                          style={{
                                            background: rowItem.color,
                                          }}
                                        ></span>
                                        <span
                                          className={[
                                            'mr-1 font-mono text-[9px] text-muted-foreground',
                                            'nui-q2owhe',
                                          ]
                                            .filter(Boolean)
                                            .join(' ')}
                                        >
                                          {i + 1}
                                        </span>
                                        {rowItem.shortLabel}
                                      </TableCell>
                                      {matrixSeries.length
                                        ? Array.from(matrixSeries).map((colItem, j) => (
                                            <Fragment key={colItem.id}>
                                              {(() => {
                                                const val = matrixData.gapFill[i][j];
                                                const cellHi =
                                                  (hoveredPair?.row === rowItem.id &&
                                                    hoveredPair?.col === colItem.id) ||
                                                  (highlightedExperimentId != null &&
                                                    (rowItem.experimentId ===
                                                      highlightedExperimentId ||
                                                      colItem.experimentId ===
                                                        highlightedExperimentId));
                                                return (
                                                  <TableCell
                                                    onMouseEnter={() => {
                                                      hoveredPair = {
                                                        row: rowItem.id,
                                                        col: colItem.id,
                                                      };
                                                      updateHoveredPair(hoveredPair);
                                                      return hoveredPair;
                                                    }}
                                                    onMouseLeave={() => {
                                                      hoveredPair = null;
                                                      updateHoveredPair(hoveredPair);
                                                      return hoveredPair;
                                                    }}
                                                    className={[
                                                      `min-w-[44px] rounded-[3px] px-1 py-1 text-center font-mono ${cellHi ? 'ring-1 ring-foreground/70' : ''}`,
                                                      'nui-q2owhe',
                                                    ]
                                                      .filter(Boolean)
                                                      .join(' ')}
                                                    style={{
                                                      ...parseStyle(gapCellStyle(val, i === j)),
                                                    }}
                                                  >
                                                    {val == null
                                                      ? '—'
                                                      : `${val >= 0 ? '+' : ''}${val.toFixed(4)}`}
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
                          : null}
                      </TableBody>
                    </Table>
                  </div>
                </section>
              </div>
              {hoveredPair
                ? (() => {
                    const ri = matrixSeries.findIndex((s) => s.id === hoveredPair?.row);
                    const ci = matrixSeries.findIndex((s) => s.id === hoveredPair?.col);
                    return (
                      <>
                        {ri >= 0 && ci >= 0
                          ? (() => {
                              const cVal = matrixData.corr[ri][ci];
                              const gVal = matrixData.gapFill[ri][ci];
                              const selfBurn = matrixData.gapFill[ri][ri];
                              return (
                                <p
                                  className={[
                                    'shrink-0 rounded-md border border-border/60 bg-background/40 px-3 py-1 text-xs text-muted-foreground tabular-nums',
                                    'nui-q2owhe',
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <span
                                    className={['font-medium text-foreground', 'nui-q2owhe']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {matrixSeries[ri].shortLabel}
                                  </span>
                                  {' × '}
                                  <span
                                    className={['font-medium text-foreground', 'nui-q2owhe']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {matrixSeries[ci].shortLabel}
                                  </span>
                                  {': temporal corr '}
                                  <span
                                    className={['font-mono text-foreground', 'nui-q2owhe']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {cVal == null ? 'n/a' : cVal.toFixed(3)}
                                  </span>
                                  {' · when '}
                                  {matrixSeries[ri].shortLabel}
                                  {' burns ('}
                                  <span
                                    className={['font-mono text-red-400', 'nui-q2owhe']
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {selfBurn?.toFixed(4)}
                                  </span>
                                  {'), '}
                                  {matrixSeries[ci].shortLabel}
                                  {' averages '}
                                  <span
                                    className={[
                                      `font-mono ${(gVal ?? 0) >= 0 ? 'text-emerald-400' : 'text-red-400'}`,
                                      'nui-q2owhe',
                                    ]
                                      .filter(Boolean)
                                      .join(' ')}
                                  >
                                    {gVal == null
                                      ? 'n/a'
                                      : `${gVal >= 0 ? '+' : ''}${gVal.toFixed(4)}`}
                                  </span>
                                  {'. '}
                                </p>
                              );
                            })()
                          : null}
                      </>
                    );
                  })()
                : null}
            </>
          ) : (
            <div
              className={[
                'flex flex-1 items-center justify-center text-sm text-muted-foreground',
                'nui-q2owhe',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              {
                'Select at least 2 scored experiments with overlapping per-era scores to compute matrices.'
              }
            </div>
          )
        ) : (
          <>
            <div
              className={[
                'flex shrink-0 flex-wrap items-baseline justify-between gap-x-4 gap-y-1',
                'nui-q2owhe',
              ]
                .filter(Boolean)
                .join(' ')}
            >
              <div
                className={['flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5', 'nui-q2owhe']
                  .filter(Boolean)
                  .join(' ')}
              >
                <h3
                  className={['text-sm font-semibold tracking-tight text-foreground', 'nui-q2owhe']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {scatterMeta.title}
                </h3>
                <span
                  className={['text-xs text-muted-foreground', 'nui-q2owhe']
                    .filter(Boolean)
                    .join(' ')}
                >
                  {scatterPoints.length}
                  {' configs · '}
                  {scatterMeta.subtitle}
                </span>
              </div>
              <span
                className={[
                  'inline-flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground',
                  'nui-q2owhe',
                ]
                  .filter(Boolean)
                  .join(' ')}
              >
                {scatterMeta.legend.length
                  ? Array.from(scatterMeta.legend).map((item, __index) => (
                      <Fragment key={item.label}>
                        <span
                          className={['inline-flex items-center gap-1.5', 'nui-q2owhe']
                            .filter(Boolean)
                            .join(' ')}
                        >
                          <span
                            className={['size-2 rounded-full', 'nui-q2owhe']
                              .filter(Boolean)
                              .join(' ')}
                            style={{
                              background: item.color,
                            }}
                          ></span>
                          {item.label}
                        </span>
                      </Fragment>
                    ))
                  : null}
              </span>
            </div>
            <section
              aria-label={scatterMeta.title}
              className={['alt-scatter relative min-h-0 min-w-0 flex-1 w-full', 'nui-q2owhe']
                .filter(Boolean)
                .join(' ')}
            >
              {scatterPoints.length ? (
                <ScatterChart
                  data={scatterPoints}
                  x="x"
                  y="y"
                  xDomain={scatterXDomain}
                  xReverse={scatterMode === 'drawdown'}
                  yDomain={scatterYDomain}
                  padding={{
                    top: 6,
                    right: 8,
                    bottom: 40,
                    left: 56,
                  }}
                  props={{
                    xAxis: {
                      label: scatterMeta.xLabel,
                      ticks: 8,
                      tickSpacing: 110,
                      tickLabelProps: {
                        'font-size': 12,
                      },
                      labelProps: {
                        'font-size': 13,
                        capHeight: '10px',
                        lineHeight: '16px',
                      },
                    },
                    yAxis: {
                      label: scatterMeta.yLabel,
                      ticks: 7,
                      tickSpacing: 70,
                      tickLabelProps: {
                        'font-size': 12,
                      },
                      labelProps: {
                        'font-size': 13,
                        capHeight: '10px',
                        lineHeight: '16px',
                      },
                    },
                  }}
                  tooltip={scatterTooltip}
                  axis={true}
                  grid={{
                    x: {
                      style: 'stroke-dasharray: 4 3',
                    },
                    y: {
                      style: 'stroke-dasharray: 4 3',
                    },
                  }}
                  marks={({ context }) => (
                    <>
                      {scatterYDomain && scatterYDomain[0] < 0 && scatterYDomain[1] > 0 ? (
                        <line
                          x1={0}
                          x2={context.width}
                          y1={context.yScale(0)}
                          y2={context.yScale(0)}
                          stroke="var(--color-muted-foreground)"
                          strokeOpacity="0.45"
                          className="nui-q2owhe"
                        ></line>
                      ) : null}
                      {scatterMode === 'regime' && scatterXDomain && scatterYDomain
                        ? (() => {
                            const diagLo = Math.max(scatterXDomain[0], scatterYDomain[0]);
                            const diagHi = Math.min(scatterXDomain[1], scatterYDomain[1]);
                            return (
                              <>
                                {diagHi > diagLo ? (
                                  <line
                                    x1={context.xScale(diagLo)}
                                    y1={context.yScale(diagLo)}
                                    x2={context.xScale(diagHi)}
                                    y2={context.yScale(diagHi)}
                                    stroke="var(--color-muted-foreground)"
                                    strokeOpacity="0.45"
                                    strokeDasharray="5 4"
                                    strokeWidth="1.25"
                                    className="nui-q2owhe"
                                  ></line>
                                ) : null}
                              </>
                            );
                          })()
                        : null}
                      {orderedScatterPoints.length
                        ? Array.from(orderedScatterPoints).map((point, __index) => (
                            <Fragment key={point.id}>
                              {(() => {
                                const cx = context.xScale(point.x);
                                const cy = context.yScale(point.y);
                                const highlighted =
                                  highlightedExperimentId != null &&
                                  point.experimentId === highlightedExperimentId;
                                const dimmed = highlightedExperimentId != null && !highlighted;
                                const r =
                                  2.2 + Math.min(point.seeds, 4) * 0.6 + (highlighted ? 1.25 : 0);
                                return (
                                  <>
                                    {point.seeds > 1 && scatterMode !== 'regime'
                                      ? (() => {
                                          const up = Math.max(0, cy - context.yScale(point.yMax));
                                          const down = Math.max(0, context.yScale(point.yMin) - cy);
                                          return (
                                            <>
                                              {up > 0 ? (
                                                <line
                                                  x1={cx}
                                                  x2={cx}
                                                  y1={cy - r}
                                                  y2={cy - r - up}
                                                  stroke={point.color}
                                                  strokeOpacity={
                                                    highlighted ? 0.95 : dimmed ? 0.12 : 0.55
                                                  }
                                                  strokeWidth={highlighted ? 1.75 : 1.1}
                                                  className="nui-q2owhe"
                                                ></line>
                                              ) : null}
                                              {down > 0 ? (
                                                <line
                                                  x1={cx}
                                                  x2={cx}
                                                  y1={cy + r}
                                                  y2={cy + r + down}
                                                  stroke={point.color}
                                                  strokeOpacity={
                                                    highlighted ? 0.95 : dimmed ? 0.12 : 0.55
                                                  }
                                                  strokeWidth={highlighted ? 1.75 : 1.1}
                                                  className="nui-q2owhe"
                                                ></line>
                                              ) : null}
                                            </>
                                          );
                                        })()
                                      : null}
                                    {highlighted ? (
                                      <circle
                                        cx={cx}
                                        cy={cy}
                                        r={r + 4.5}
                                        fill={point.color}
                                        fillOpacity="0.2"
                                        className="nui-q2owhe"
                                      ></circle>
                                    ) : null}
                                    <circle
                                      cx={cx}
                                      cy={cy}
                                      r={r}
                                      fill={point.color}
                                      fillOpacity={highlighted ? 1 : dimmed ? 0.15 : 0.88}
                                      stroke="var(--color-background)"
                                      strokeOpacity={dimmed ? 0.2 : 1}
                                      strokeWidth={highlighted ? 1.25 : 1}
                                      aria-label={`${point.config}: y=${fmt(point.y)}, x=${fmt(point.x, 4)}`}
                                      className="nui-q2owhe"
                                    ></circle>
                                  </>
                                );
                              })()}
                            </Fragment>
                          ))
                        : null}
                    </>
                  )}
                ></ScatterChart>
              ) : (
                <div
                  className={[
                    'flex h-full items-center justify-center text-sm text-muted-foreground',
                    'nui-q2owhe',
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {'No configs with the required scores in this window.'}
                </div>
              )}
            </section>
          </>
        )}
      </section>
    );
  })();
}
