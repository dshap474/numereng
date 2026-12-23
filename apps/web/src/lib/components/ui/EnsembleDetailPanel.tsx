import { Button } from 'numereng-ui';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useEffect, useMemo, useState } from 'react';
import {
  type CorrelationMatrix,
  createApi,
  type Ensemble,
  type EnsembleArtifactRow,
  type EnsembleArtifacts,
} from '$lib/api/client';
import CorrelationHeatmap from '$lib/components/charts/CorrelationHeatmap';
import EnsembleWeightsChart from '$lib/components/charts/EnsembleWeightsChart';
import LoadingState from '$lib/components/ui/LoadingState';
import { AppLink } from '$lib/react/navigation';
import { type SourceContext, withSourceHref } from '$lib/source';
import { fmt } from '$lib/utils';
export default function EnsembleDetailPanel(props: {
  ensembleId: string;
  experimentId: string;
  source?: SourceContext;
  onClose: () => void;
}) {
  function artifactColumns(rows: EnsembleArtifactRow[]): string[] {
    if (rows.length === 0) return [];
    const seen = new Set<string>();
    const ordered: string[] = [];
    for (const row of rows) {
      for (const key of Object.keys(row)) {
        if (seen.has(key)) continue;
        seen.add(key);
        ordered.push(key);
      }
    }
    return ordered;
  }
  function artifactValue(value: string | number | boolean | null): string {
    if (value === null) return '-';
    if (typeof value === 'number') return fmt(value);
    if (typeof value === 'boolean') return value ? 'true' : 'false';
    return value;
  }
  function statusClass(status: string | null): string {
    switch (status) {
      case 'completed':
        return 'bg-positive/15 text-positive';
      case 'building':
        return 'bg-blue-500/15 text-blue-400';
      case 'failed':
        return 'bg-negative/15 text-negative';
      default:
        return 'bg-muted text-muted-foreground';
    }
  }
  const { ensembleId, experimentId, source, onClose } = props;
  let [loading, updateLoading] = useState(() => true);
  let [error, updateError] = useState<string | null>(() => null);
  let [ensemble, updateEnsemble] = useState<Ensemble | null>(() => null);
  let [correlations, updateCorrelations] = useState<CorrelationMatrix>(() => ({
    labels: [],
    matrix: [],
  }));
  let [artifacts, updateArtifacts] = useState<EnsembleArtifacts | null>(() => null);

  // --------------------------------------------------------------------------- //
  // Selection lifecycle
  // --------------------------------------------------------------------------- //

  const components = useMemo(() => ensemble?.components ?? [], [ensemble]);
  const metrics = useMemo(() => ensemble?.metrics ?? {}, [ensemble]);
  const componentMetricsRows = useMemo(() => artifacts?.component_metrics ?? [], [artifacts]);
  const eraMetricsRows = useMemo(() => artifacts?.era_metrics ?? [], [artifacts]);
  const regimeMetricsRows = useMemo(() => artifacts?.regime_metrics ?? [], [artifacts]);

  // --------------------------------------------------------------------------- //
  // Artifact table columns (one scan per dataset)
  // --------------------------------------------------------------------------- //
  const componentMetricsColumns = useMemo(
    () => artifactColumns(componentMetricsRows),
    [componentMetricsRows],
  );
  const eraMetricsColumns = useMemo(() => artifactColumns(eraMetricsRows), [eraMetricsRows]);
  const regimeMetricsColumns = useMemo(
    () => artifactColumns(regimeMetricsRows),
    [regimeMetricsRows],
  );
  useEffect(() => {
    const controller = new AbortController();
    const api = createApi(globalThis.fetch, controller.signal);
    const id = ensembleId;
    loading = true;
    updateLoading(loading);
    error = null;
    updateError(error);
    ensemble = null;
    updateEnsemble(ensemble);
    correlations = {
      labels: [],
      matrix: [],
    };
    updateCorrelations(correlations);
    artifacts = null;
    updateArtifacts(artifacts);
    Promise.all([
      api.getEnsemble(id, source),
      api.getEnsembleCorrelations(id, source).catch(
        () =>
          ({
            labels: [],
            matrix: [],
          }) as CorrelationMatrix,
      ),
      api.getEnsembleArtifacts(id, source).catch(() => null),
    ]).then(
      ([e, c, a]) => {
        if (controller.signal.aborted) return;
        ensemble = e;
        updateEnsemble(ensemble);
        correlations = c;
        updateCorrelations(correlations);
        artifacts = a;
        updateArtifacts(artifacts);
        loading = false;
        updateLoading(loading);
      },
      (err) => {
        if (controller.signal.aborted) return;
        error = err instanceof Error ? err.message : 'Failed to load ensemble.';
        updateError(error);
        loading = false;
        updateLoading(loading);
      },
    );
    return () => controller.abort();
  }, [ensembleId, source]);
  return (
    <>
      {loading ? (
        <LoadingState variant="chart" label="Loading ensemble details"></LoadingState>
      ) : error ? (
        <div className="flex flex-col items-center justify-center h-full gap-3">
          <p className="text-sm text-negative">{error}</p>
          <Button
            variant="control"
            type="button"
            onClick={onClose}
            className="text-sm text-muted-foreground hover:text-foreground underline underline-offset-2"
          >
            {'← Back'}
          </Button>
        </div>
      ) : ensemble ? (
        <div className="space-y-6 min-w-0">
          <header className="sticky top-0 z-20 -mx-2 px-2 py-3 bg-background/90 backdrop-blur border-b border-border/60">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <span className="inline-block rounded px-1.5 py-0.5 text-[10px] uppercase bg-amber-500/20 text-amber-300">
                    {'Ensemble'}
                  </span>
                  <h1 className="text-xl font-semibold">{ensemble.name || ensemble.ensemble_id}</h1>
                  <span
                    className={[
                      `inline-block rounded px-2 py-0.5 text-xs uppercase ${statusClass(ensemble.status)}`,
                    ]
                      .filter(Boolean)
                      .join(' ')}
                  >
                    {ensemble.status ?? 'unknown'}
                  </span>
                </div>
                <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
                  <span className="font-mono">{ensemble.ensemble_id}</span>
                </div>
              </div>
              <Button
                variant="control"
                type="button"
                onClick={onClose}
                className="rounded-md border border-border px-2.5 py-1.5 text-xs text-muted-foreground hover:text-foreground hover:bg-muted/30 whitespace-nowrap"
              >
                {'← Back'}
              </Button>
            </div>
          </header>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="rounded-lg border border-border bg-card px-4 py-3">
              <div className="text-xs text-muted-foreground uppercase">{'Method'}</div>
              <div className="mt-1 font-medium">{ensemble.method ?? '-'}</div>
            </div>
            <div className="rounded-lg border border-border bg-card px-4 py-3">
              <div className="text-xs text-muted-foreground uppercase">{'Components'}</div>
              <div className="mt-1 font-medium">{components.length}</div>
            </div>
            {Object.entries(metrics).slice(0, 2).length
              ? Array.from(Object.entries(metrics).slice(0, 2)).map(([key, val], __index) => (
                  <Fragment key={key}>
                    <div className="rounded-lg border border-border bg-card px-4 py-3">
                      <div className="text-xs text-muted-foreground uppercase">{key}</div>
                      <div className="mt-1 font-medium tabular-nums">{fmt(val)}</div>
                    </div>
                  </Fragment>
                ))
              : null}
          </div>
          {Object.keys(metrics).length > 2 ? (
            <div className="rounded-lg border border-border bg-card p-4">
              <h2 className="text-sm font-medium mb-3">{'Ensemble Metrics'}</h2>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                {Object.entries(metrics).length
                  ? Array.from(Object.entries(metrics)).map(([key, val], __index) => (
                      <Fragment key={key}>
                        <div className="rounded-md border border-border/50 bg-background/50 px-3 py-2">
                          <div className="text-[10px] text-muted-foreground">{key}</div>
                          <div className="text-xs font-mono tabular-nums mt-0.5">{fmt(val)}</div>
                        </div>
                      </Fragment>
                    ))
                  : null}
              </div>
            </div>
          ) : null}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {components.length > 0 ? (
              <div className="rounded-lg border border-border bg-card p-4">
                <h2 className="text-sm font-medium mb-3">{'Component Weights'}</h2>
                <EnsembleWeightsChart components={components}></EnsembleWeightsChart>
              </div>
            ) : null}
            {correlations.labels.length > 0 ? (
              <div className="rounded-lg border border-border bg-card p-4">
                <h2 className="text-sm font-medium mb-3">{'Correlation Matrix'}</h2>
                <CorrelationHeatmap
                  labels={correlations.labels}
                  matrix={correlations.matrix}
                ></CorrelationHeatmap>
              </div>
            ) : null}
          </div>
          {components.length > 0 ? (
            <div className="rounded-lg border border-border bg-card overflow-hidden">
              <h2 className="text-sm font-medium px-4 py-3 border-b border-border">
                {'Components ('}
                {components.length}
                {')'}
              </h2>
              <div className="overflow-auto">
                <Table className="w-full text-xs">
                  <TableHeader>
                    <TableRow className="border-b border-border text-left">
                      <TableHead className="px-3 py-2 text-muted-foreground font-medium">
                        {'Rank'}
                      </TableHead>
                      <TableHead className="px-3 py-2 text-muted-foreground font-medium">
                        {'Run ID'}
                      </TableHead>
                      <TableHead className="px-3 py-2 text-muted-foreground font-medium text-right">
                        {'Weight'}
                      </TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody className="divide-y divide-border/50">
                    {[...components].sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99)).length
                      ? Array.from(
                          [...components].sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99)),
                        ).map((comp, __index) => (
                          <Fragment key={comp.run_id}>
                            <TableRow className="hover:bg-muted/20">
                              <TableCell className="px-3 py-1.5 tabular-nums">
                                {comp.rank ?? '-'}
                              </TableCell>
                              <TableCell className="px-3 py-1.5">
                                <AppLink
                                  href={withSourceHref(
                                    `/experiments/${experimentId}/runs/${comp.run_id}`,
                                    source,
                                  )}
                                  className="text-primary underline underline-offset-2 font-mono text-[11px]"
                                >
                                  {comp.run_id}
                                </AppLink>
                              </TableCell>
                              <TableCell className="px-3 py-1.5 text-right tabular-nums font-medium">
                                {comp.weight != null ? `${(comp.weight * 100).toFixed(1)}%` : '-'}
                              </TableCell>
                            </TableRow>
                          </Fragment>
                        ))
                      : null}
                  </TableBody>
                </Table>
              </div>
            </div>
          ) : null}
          {artifacts ? (
            <div className="rounded-lg border border-border bg-card p-4">
              <h2 className="text-sm font-medium mb-2">{'Artifact Inventory'}</h2>
              <p className="text-xs text-muted-foreground">
                {' Heavy component predictions: '}
                {artifacts.heavy_component_predictions_available ? 'available' : 'not present'}
              </p>
              {artifacts.available_files.length > 0 ? (
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {artifacts.available_files.length
                    ? Array.from(artifacts.available_files).map((filename, __index) => (
                        <Fragment key={filename}>
                          <span className="rounded border border-border/60 px-2 py-0.5 text-[10px] font-mono">
                            {filename}
                          </span>
                        </Fragment>
                      ))
                    : null}
                </div>
              ) : null}
            </div>
          ) : null}
          {componentMetricsRows.length > 0 ? (
            <div className="rounded-lg border border-border bg-card overflow-auto">
              <h2 className="text-sm font-medium px-4 py-3 border-b border-border">
                {'Component Metrics'}
              </h2>
              <Table className="w-full text-xs">
                <TableHeader>
                  <TableRow className="border-b border-border text-left">
                    {componentMetricsColumns.length
                      ? Array.from(componentMetricsColumns).map((col, __index) => (
                          <Fragment key={col}>
                            <TableHead className="px-3 py-2 text-muted-foreground font-medium">
                              {col}
                            </TableHead>
                          </Fragment>
                        ))
                      : null}
                  </TableRow>
                </TableHeader>
                <TableBody className="divide-y divide-border/50">
                  {componentMetricsRows.length
                    ? Array.from(componentMetricsRows).map((row, idx) => (
                        <Fragment key={`cmp-${idx}`}>
                          <TableRow className="hover:bg-muted/20">
                            {componentMetricsColumns.length
                              ? Array.from(componentMetricsColumns).map((col, __index) => (
                                  <Fragment key={`cmp-col-${idx}-${col}`}>
                                    <TableCell className="px-3 py-1.5 tabular-nums">
                                      {artifactValue(row[col] ?? null)}
                                    </TableCell>
                                  </Fragment>
                                ))
                              : null}
                          </TableRow>
                        </Fragment>
                      ))
                    : null}
                </TableBody>
              </Table>
            </div>
          ) : null}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            {eraMetricsRows.length > 0 ? (
              <div className="rounded-lg border border-border bg-card overflow-auto">
                <h2 className="text-sm font-medium px-4 py-3 border-b border-border">
                  {'Era Metrics'}
                </h2>
                <Table className="w-full text-xs">
                  <TableHeader>
                    <TableRow className="border-b border-border text-left">
                      {eraMetricsColumns.length
                        ? Array.from(eraMetricsColumns).map((col, __index) => (
                            <Fragment key={col}>
                              <TableHead className="px-3 py-2 text-muted-foreground font-medium">
                                {col}
                              </TableHead>
                            </Fragment>
                          ))
                        : null}
                    </TableRow>
                  </TableHeader>
                  <TableBody className="divide-y divide-border/50">
                    {eraMetricsRows.length
                      ? Array.from(eraMetricsRows).map((row, idx) => (
                          <Fragment key={`era-${idx}`}>
                            <TableRow className="hover:bg-muted/20">
                              {eraMetricsColumns.length
                                ? Array.from(eraMetricsColumns).map((col, __index) => (
                                    <Fragment key={`era-col-${idx}-${col}`}>
                                      <TableCell className="px-3 py-1.5 tabular-nums">
                                        {artifactValue(row[col] ?? null)}
                                      </TableCell>
                                    </Fragment>
                                  ))
                                : null}
                            </TableRow>
                          </Fragment>
                        ))
                      : null}
                  </TableBody>
                </Table>
              </div>
            ) : null}
            {regimeMetricsRows.length > 0 ? (
              <div className="rounded-lg border border-border bg-card overflow-auto">
                <h2 className="text-sm font-medium px-4 py-3 border-b border-border">
                  {'Regime Metrics'}
                </h2>
                <Table className="w-full text-xs">
                  <TableHeader>
                    <TableRow className="border-b border-border text-left">
                      {regimeMetricsColumns.length
                        ? Array.from(regimeMetricsColumns).map((col, __index) => (
                            <Fragment key={col}>
                              <TableHead className="px-3 py-2 text-muted-foreground font-medium">
                                {col}
                              </TableHead>
                            </Fragment>
                          ))
                        : null}
                    </TableRow>
                  </TableHeader>
                  <TableBody className="divide-y divide-border/50">
                    {regimeMetricsRows.length
                      ? Array.from(regimeMetricsRows).map((row, idx) => (
                          <Fragment key={`regime-${idx}`}>
                            <TableRow className="hover:bg-muted/20">
                              {regimeMetricsColumns.length
                                ? Array.from(regimeMetricsColumns).map((col, __index) => (
                                    <Fragment key={`regime-col-${idx}-${col}`}>
                                      <TableCell className="px-3 py-1.5 tabular-nums">
                                        {artifactValue(row[col] ?? null)}
                                      </TableCell>
                                    </Fragment>
                                  ))
                                : null}
                            </TableRow>
                          </Fragment>
                        ))
                      : null}
                  </TableBody>
                </Table>
              </div>
            ) : null}
          </div>
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            {artifacts?.lineage ? (
              <div className="rounded-lg border border-border bg-card p-4 overflow-auto">
                <h2 className="text-sm font-medium mb-2">{'Lineage'}</h2>
                <pre className="text-[11px] whitespace-pre-wrap break-all font-mono">
                  {JSON.stringify(artifacts.lineage, null, 2)}
                </pre>
              </div>
            ) : null}
            {artifacts?.bootstrap_metrics ? (
              <div className="rounded-lg border border-border bg-card p-4 overflow-auto">
                <h2 className="text-sm font-medium mb-2">{'Bootstrap Metrics'}</h2>
                <pre className="text-[11px] whitespace-pre-wrap break-all font-mono">
                  {JSON.stringify(artifacts.bootstrap_metrics, null, 2)}
                </pre>
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
    </>
  );
}
