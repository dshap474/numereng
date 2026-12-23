import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useMemo } from 'react';
import type {
  CorrelationMatrix,
  Ensemble,
  EnsembleArtifactRow,
  EnsembleArtifacts,
} from '$lib/api/client';
import CorrelationHeatmap from '$lib/components/charts/CorrelationHeatmap';
import EnsembleWeightsChart from '$lib/components/charts/EnsembleWeightsChart';
import { AppLink } from '$lib/react/navigation';
import { type SourceContext, withSourceHref } from '$lib/source';
import { fmt } from '$lib/utils';
export default function EnsembleWorkspace(props: {
  data: {
    experimentId: string;
    ensemble: Ensemble;
    correlations: CorrelationMatrix;
    artifacts: EnsembleArtifacts | null;
    source: SourceContext;
  };
}) {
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

  // --------------------------------------------------------------------------- //
  // Artifact table columns (one scan per dataset)
  // --------------------------------------------------------------------------- //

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
  const { data } = props;
  const components = useMemo(() => data.ensemble.components ?? [], [data]);
  const metrics = useMemo(() => data.ensemble.metrics ?? {}, [data]);
  const componentMetricsRows = useMemo(() => data.artifacts?.component_metrics ?? [], [data]);
  const eraMetricsRows = useMemo(() => data.artifacts?.era_metrics ?? [], [data]);
  const regimeMetricsRows = useMemo(() => data.artifacts?.regime_metrics ?? [], [data]);
  const componentMetricsColumns = useMemo(
    () => artifactColumns(componentMetricsRows),
    [componentMetricsRows],
  );
  const eraMetricsColumns = useMemo(() => artifactColumns(eraMetricsRows), [eraMetricsRows]);
  const regimeMetricsColumns = useMemo(
    () => artifactColumns(regimeMetricsRows),
    [regimeMetricsRows],
  );
  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <AppLink
          href={withSourceHref(`/experiments/${data.experimentId}`, data.source)}
          className="text-sm text-muted-foreground hover:text-foreground transition-colors"
        >
          {'← Experiment'}
        </AppLink>
        <h1 className="text-xl font-semibold">{data.ensemble.name || data.ensemble.ensemble_id}</h1>
        <span
          className={[
            `inline-block rounded px-2 py-0.5 text-xs uppercase ${statusClass(data.ensemble.status)}`,
          ]
            .filter(Boolean)
            .join(' ')}
        >
          {data.ensemble.status ?? 'unknown'}
        </span>
      </div>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <div className="rounded-lg border border-border bg-card px-4 py-3">
          <div className="text-xs text-muted-foreground uppercase">{'Method'}</div>
          <div className="mt-1 font-medium">{data.ensemble.method ?? '-'}</div>
        </div>
        <div className="rounded-lg border border-border bg-card px-4 py-3">
          <div className="text-xs text-muted-foreground uppercase">{'Components'}</div>
          <div className="mt-1 font-medium">{components.length}</div>
        </div>
        {Object.entries(metrics).slice(0, 2).length
          ? Array.from(Object.entries(metrics).slice(0, 2)).map(([key, val], __index) => (
              <Fragment key={__index}>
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
                  <Fragment key={__index}>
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
        {data.correlations.labels.length > 0 ? (
          <div className="rounded-lg border border-border bg-card p-4">
            <h2 className="text-sm font-medium mb-3">{'Correlation Matrix'}</h2>
            <CorrelationHeatmap
              labels={data.correlations.labels}
              matrix={data.correlations.matrix}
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
                  ? Array.from([...components].sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99))).map(
                      (comp, __index) => (
                        <Fragment key={__index}>
                          <TableRow className="hover:bg-muted/20">
                            <TableCell className="px-3 py-1.5 tabular-nums">
                              {comp.rank ?? '-'}
                            </TableCell>
                            <TableCell className="px-3 py-1.5">
                              <AppLink
                                href={withSourceHref(
                                  `/experiments/${data.experimentId}/runs/${comp.run_id}`,
                                  data.source,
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
                      ),
                    )
                  : null}
              </TableBody>
            </Table>
          </div>
        </div>
      ) : null}
      {data.artifacts ? (
        <div className="rounded-lg border border-border bg-card p-4">
          <h2 className="text-sm font-medium mb-2">{'Artifact Inventory'}</h2>
          <p className="text-xs text-muted-foreground">
            {' Heavy component predictions: '}
            {data.artifacts.heavy_component_predictions_available ? 'available' : 'not present'}
          </p>
          {data.artifacts.available_files.length > 0 ? (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {data.artifacts.available_files.length
                ? Array.from(data.artifacts.available_files).map((filename, __index) => (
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
        {data.artifacts?.lineage ? (
          <div className="rounded-lg border border-border bg-card p-4 overflow-auto">
            <h2 className="text-sm font-medium mb-2">{'Lineage'}</h2>
            <pre className="text-[11px] whitespace-pre-wrap break-all font-mono">
              {JSON.stringify(data.artifacts.lineage, null, 2)}
            </pre>
          </div>
        ) : null}
        {data.artifacts?.bootstrap_metrics ? (
          <div className="rounded-lg border border-border bg-card p-4 overflow-auto">
            <h2 className="text-sm font-medium mb-2">{'Bootstrap Metrics'}</h2>
            <pre className="text-[11px] whitespace-pre-wrap break-all font-mono">
              {JSON.stringify(data.artifacts.bootstrap_metrics, null, 2)}
            </pre>
          </div>
        ) : null}
      </div>
    </div>
  );
}
