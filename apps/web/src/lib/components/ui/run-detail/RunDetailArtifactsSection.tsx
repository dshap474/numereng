import { Button } from 'numereng-ui';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from 'numereng-ui/tables';
import { Fragment, useCallback, useState } from 'react';
import { createApi, type RunManifest } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import MarkdownDoc from '$lib/components/ui/MarkdownDoc';
import type { SourceContext } from '$lib/source';

type ArtifactTab = 'config' | 'trials' | 'data' | 'notes';
export default function RunDetailArtifactsSection(props: {
  runId: string;
  source?: SourceContext;
  readOnly?: boolean;
  loading?: boolean;
  resolvedConfig?: {
    yaml: string;
  } | null;
  trials?: Record<string, unknown>[] | null;
  bestParams?: Record<string, unknown> | null;
  manifest?: RunManifest | null;
  manifestLoading?: boolean;
}) {
  const {
    runId,
    source,
    readOnly = false,
    loading = false,
    resolvedConfig = null,
    trials = null,
    bestParams = null,
    manifest = null,
    manifestLoading = false,
  } = props;
  let [artifactTab, updateArtifactTab] = useState<ArtifactTab>(() => 'config');
  // MarkdownDoc reloads whenever `load` changes identity, so key it on the document's inputs only.
  const sourceKind = source?.source_kind;
  const sourceId = source?.source_id;
  const loadRunDoc = useCallback(
    (signal?: AbortSignal) =>
      createApi(globalThis.fetch, signal).getRunDoc(runId, 'RUN.md', {
        source_kind: sourceKind,
        source_id: sourceId,
      }),
    [runId, sourceKind, sourceId],
  );
  return (
    <div className="bg-card border border-border rounded-lg overflow-hidden">
      <div className="flex border-b border-border">
        {[
          {
            key: 'config',
            label: 'Resolved Config',
          },
          {
            key: 'trials',
            label: 'HPO Trials',
          },
          {
            key: 'data',
            label: 'Manifest JSON',
          },
          {
            key: 'notes',
            label: 'Run Notes',
          },
        ].length
          ? Array.from([
              {
                key: 'config',
                label: 'Resolved Config',
              },
              {
                key: 'trials',
                label: 'HPO Trials',
              },
              {
                key: 'data',
                label: 'Manifest JSON',
              },
              {
                key: 'notes',
                label: 'Run Notes',
              },
            ]).map((tab, __index) => (
              <Fragment key={tab.key}>
                <Button
                  variant="control"
                  type="button"
                  onClick={() => {
                    artifactTab = tab.key as ArtifactTab;
                    updateArtifactTab(artifactTab);
                    return artifactTab;
                  }}
                  className={[
                    `px-4 py-2.5 text-sm font-medium transition-colors ${artifactTab === tab.key ? 'border-b-2 border-primary text-foreground bg-muted/30' : 'text-muted-foreground hover:text-foreground hover:bg-muted/20'}`,
                  ]
                    .filter(Boolean)
                    .join(' ')}
                >
                  {tab.label}
                </Button>
              </Fragment>
            ))
          : null}
      </div>
      <div className="p-5">
        {artifactTab === 'config' ? (
          loading ? (
            <LoadingState
              variant="document"
              label="Loading artifacts"
              rows={4}
              compact={true}
            ></LoadingState>
          ) : resolvedConfig?.yaml ? (
            <pre className="bg-background rounded-lg p-4 overflow-x-auto text-sm font-mono">
              <code>{resolvedConfig.yaml}</code>
            </pre>
          ) : (
            <p className="text-muted-foreground text-sm">{'Resolved config not available.'}</p>
          )
        ) : artifactTab === 'trials' ? (
          loading ? (
            <LoadingState
              variant="document"
              label="Loading artifacts"
              rows={4}
              compact={true}
            ></LoadingState>
          ) : trials && trials.length > 0 ? (
            <>
              <section aria-label="HPO trials table" className="overflow-x-auto mb-4">
                <Table className="w-full text-sm">
                  <TableHeader>
                    <TableRow className="border-b border-border bg-muted/30">
                      {Object.keys(trials[0]).length
                        ? Array.from(Object.keys(trials[0])).map((col, __index) => (
                            <Fragment key={col}>
                              <TableHead
                                scope="col"
                                className="text-left px-4 py-2 font-medium text-xs uppercase tracking-wider text-muted-foreground"
                              >
                                {col}
                              </TableHead>
                            </Fragment>
                          ))
                        : null}
                    </TableRow>
                  </TableHeader>
                  <TableBody className="divide-y divide-border">
                    {trials.length
                      ? Array.from(trials).map((trial, i) => (
                          <Fragment key={i}>
                            <TableRow className="hover:bg-muted/20 transition-colors">
                              {Object.keys(trials[0]).length
                                ? Array.from(Object.keys(trials[0])).map((col, __index) => (
                                    <Fragment key={col}>
                                      <TableCell className="px-4 py-2 tabular-nums">
                                        {String(trial[col] ?? '—')}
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
              </section>
              {bestParams ? (
                <>
                  <h3 className="text-xs uppercase tracking-wider text-muted-foreground font-medium mb-2">
                    {'Best Parameters'}
                  </h3>
                  <pre className="bg-background rounded-lg p-4 overflow-x-auto text-sm font-mono">
                    <code>{JSON.stringify(bestParams, null, 2)}</code>
                  </pre>
                </>
              ) : null}
            </>
          ) : (
            <p className="text-muted-foreground text-sm">{'No HPO trials available.'}</p>
          )
        ) : artifactTab === 'data' ? (
          manifest ? (
            <pre className="bg-background rounded-lg p-4 overflow-x-auto text-sm font-mono">
              <code>{JSON.stringify(manifest, null, 2)}</code>
            </pre>
          ) : manifestLoading ? (
            <LoadingState
              variant="document"
              label="Loading manifest"
              rows={4}
              compact={true}
            ></LoadingState>
          ) : (
            <p className="text-muted-foreground text-sm">{'Manifest not available.'}</p>
          )
        ) : artifactTab === 'notes' ? (
          <MarkdownDoc
            label="RUN.md"
            load={loadRunDoc}
            readOnly={readOnly}
            readOnlyMessage="Read-only mode: run notes editing is disabled."
          ></MarkdownDoc>
        ) : null}
      </div>
    </div>
  );
}
