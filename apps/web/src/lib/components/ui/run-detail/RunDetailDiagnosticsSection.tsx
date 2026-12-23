import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useMemo } from 'react';
import type { DiagnosticsSources, ResourceSample, RunManifest } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import { fmtGb, fmtPercent } from '$lib/utils';

// --------------------------------------------------------------------------- //
// Diagnostics state
// --------------------------------------------------------------------------- //

export default function RunDetailDiagnosticsSection(props: {
  loading?: boolean;
  error?: string | null;
  resources?: ResourceSample[];
  resourceStats?: {
    cpu_avg: number | null;
    cpu_max: number | null;
    ram_avg: number | null;
    ram_max: number | null;
    gpu_avg: number | null;
    gpu_max: number | null;
  } | null;
  latestResource?: ResourceSample | null;
  manifest?: RunManifest | null;
  manifestLoading?: boolean;
  manifestError?: string | null;
  diagnosticsSources?: DiagnosticsSources | null;
}) {
  function formatTime(value: string | undefined | null): string {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleString();
  }
  // --------------------------------------------------------------------------- //
  // Diagnostics state
  // --------------------------------------------------------------------------- //
  const _defaultresources = useMemo<NonNullable<(typeof props)['resources']>>(() => [], []);
  const {
    loading = false,
    error = null,
    resources = _defaultresources,
    resourceStats = null,
    latestResource = null,
    manifest = null,
    manifestLoading = false,
    manifestError = null,
    diagnosticsSources = null,
  } = props;
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
      <div className="bg-card border border-border rounded-lg p-5">
        <h3 className="text-sm font-semibold mb-3">{'Resource Utilization'}</h3>
        {loading ? (
          <LoadingState
            variant="document"
            label="Loading diagnostics"
            rows={4}
            compact={true}
          ></LoadingState>
        ) : error ? (
          <p className="text-sm text-negative">{error}</p>
        ) : resources.length > 0 ? (
          <>
            <div className="grid grid-cols-2 gap-3 text-xs mb-4">
              <div>
                <p className="text-muted-foreground">{'CPU Avg / Max'}</p>
                <p className="font-medium tabular-nums">
                  {fmtPercent(resourceStats?.cpu_avg)}
                  {' / '}
                  {fmtPercent(resourceStats?.cpu_max)}
                </p>
              </div>
              <div>
                <p className="text-muted-foreground">{'GPU Avg / Max'}</p>
                <p className="font-medium tabular-nums">
                  {fmtPercent(resourceStats?.gpu_avg)}
                  {' / '}
                  {fmtPercent(resourceStats?.gpu_max)}
                </p>
              </div>
              <div>
                <p className="text-muted-foreground">{'RAM Avg / Max'}</p>
                <p className="font-medium tabular-nums">
                  {fmtGb(resourceStats?.ram_avg)}
                  {' / '}
                  {fmtGb(resourceStats?.ram_max)}
                </p>
              </div>
              <div>
                <p className="text-muted-foreground">{'Latest Sample'}</p>
                <p className="font-medium tabular-nums">{formatTime(latestResource?.created_at)}</p>
              </div>
            </div>
            <section aria-label="Resource samples" className="overflow-x-auto max-h-[320px]">
              <Table className="w-full text-xs">
                <TableHeader>
                  <TableRow className="border-b border-border bg-muted/30">
                    <TableHead
                      scope="col"
                      className="text-left px-2 py-1 text-muted-foreground uppercase tracking-wider"
                    >
                      {'Time'}
                    </TableHead>
                    <TableHead
                      scope="col"
                      className="text-right px-2 py-1 text-muted-foreground uppercase tracking-wider"
                    >
                      {'CPU'}
                    </TableHead>
                    <TableHead
                      scope="col"
                      className="text-right px-2 py-1 text-muted-foreground uppercase tracking-wider"
                    >
                      {'RAM'}
                    </TableHead>
                    <TableHead
                      scope="col"
                      className="text-right px-2 py-1 text-muted-foreground uppercase tracking-wider"
                    >
                      {'GPU'}
                    </TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody className="divide-y divide-border">
                  {resources.slice(-40).reverse().length
                    ? Array.from(resources.slice(-40).reverse()).map((sample, __index) => (
                        <Fragment key={sample.id}>
                          <TableRow>
                            <TableCell className="px-2 py-1 text-muted-foreground">
                              {formatTime(sample.created_at)}
                            </TableCell>
                            <TableCell className="px-2 py-1 text-right tabular-nums">
                              {fmtPercent(sample.cpu)}
                            </TableCell>
                            <TableCell className="px-2 py-1 text-right tabular-nums">
                              {fmtGb(sample.ram)}
                            </TableCell>
                            <TableCell className="px-2 py-1 text-right tabular-nums">
                              {fmtPercent(sample.gpu)}
                            </TableCell>
                          </TableRow>
                        </Fragment>
                      ))
                    : null}
                </TableBody>
              </Table>
            </section>
          </>
        ) : (
          <p className="text-sm text-muted-foreground">{'No resource samples recorded.'}</p>
        )}
      </div>
      <div className="bg-card border border-border rounded-lg p-5">
        <h3 className="text-sm font-semibold mb-3">{'Data + Manifest Snapshot'}</h3>
        {manifestLoading ? (
          <LoadingState
            variant="document"
            label="Loading manifest"
            rows={4}
            compact={true}
          ></LoadingState>
        ) : manifestError ? (
          <p className="text-sm text-negative">{manifestError}</p>
        ) : manifest ? (
          <pre className="bg-background rounded-lg p-4 overflow-x-auto text-xs font-mono max-h-[460px]">
            <code>{JSON.stringify(manifest, null, 2)}</code>
          </pre>
        ) : (
          <p className="text-sm text-muted-foreground">{'Manifest not available.'}</p>
        )}
      </div>
      <div className="bg-card border border-border rounded-lg p-5 xl:col-span-2">
        <h3 className="text-sm font-semibold mb-3">{'Diagnostics Sources'}</h3>
        {loading ? (
          <LoadingState
            variant="document"
            label="Loading diagnostics source metadata"
            rows={4}
            compact={true}
          ></LoadingState>
        ) : diagnosticsSources ? (
          <pre className="bg-background rounded-lg p-4 overflow-x-auto text-xs font-mono max-h-[320px]">
            <code>{JSON.stringify(diagnosticsSources, null, 2)}</code>
          </pre>
        ) : (
          <p className="text-sm text-muted-foreground">
            {'Diagnostics source metadata not available.'}
          </p>
        )}
      </div>
    </div>
  );
}
