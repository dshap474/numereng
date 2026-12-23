import { Button, NativeSelect } from 'numereng-ui';
import { Fragment, useCallback, useEffect, useMemo, useState } from 'react';
import { createApi, type ExperimentResearch, type ResearchEntry } from '$lib/api/client';
import LoadingState from '$lib/components/ui/LoadingState';
import { startVisiblePolling } from '$lib/polling';
import { KeyedContent } from '$lib/react/view';
import { type SourceContext, withSourceHref } from '$lib/source';
import MarkdownDoc from './MarkdownDoc';

// ----------------------------------------------------------------------- //
// Source and request lifecycle
// ----------------------------------------------------------------------- //

export default function ResearchPanel(props: {
  experimentId: string;
  source: SourceContext;
  documentPath?: string | null;
}) {
  function score(value: number | null | undefined): string {
    return value == null || !Number.isFinite(value) ? '—' : value.toFixed(6);
  }
  function readable(value: string | null | undefined): string {
    return value ? value.replaceAll('_', ' ') : '—';
  }
  function statusClass(status: string): string {
    if (status === 'failed') return 'text-red-400';
    if (status === 'completed') return 'text-emerald-400';
    return 'text-muted-foreground';
  }
  function selectRound(number: number) {
    selectedRound = number;
    updateSelectedRound(selectedRound);
    const memo = `agentic_research/rounds/r${String(number).padStart(3, '0')}.md`;
    selectedDocument = research?.documents.includes(memo) ? memo : '';
    updateSelectedDocument(selectedDocument);
  }
  function showDocument(document: string) {
    selectedDocument = document;
    updateSelectedDocument(selectedDocument);
    selectedRound = null;
    updateSelectedRound(selectedRound);
  }
  function asCode(content: string): string {
    let longest = 3;
    for (const match of content.matchAll(/`+/g)) longest = Math.max(longest, match[0].length);
    const fence = '`'.repeat(longest + 1);
    return `${fence}json\n${content}\n${fence}`;
  }
  // ----------------------------------------------------------------------- //
  // Source and request lifecycle
  // ----------------------------------------------------------------------- //

  const { experimentId, source, documentPath = null } = props;
  let [researchSource, updateResearchSource] = useState(() => 'current');
  let [research, updateResearch] = useState<ExperimentResearch | null>(() => null);
  let [error, updateError] = useState<string | null>(() => null);
  let [selectedRound, updateSelectedRound] = useState<number | null>(() => null);
  let [selectedDocument, updateSelectedDocument] = useState(() => 'agentic_research/PROGRAM.md');
  // MarkdownDoc reloads whenever `load` changes identity, so key it on the document's inputs only.
  const sourceKind = source.source_kind;
  const sourceId = source.source_id;
  const loadDocument = useCallback(
    async (signal?: AbortSignal) => {
      const result = await createApi(globalThis.fetch, signal).getExperimentResearchDocument(
        experimentId,
        selectedDocument,
        researchSource,
        { source_kind: sourceKind, source_id: sourceId },
      );
      return selectedDocument.endsWith('.md')
        ? result
        : { ...result, content: asCode(result.content) };
    },
    [experimentId, selectedDocument, researchSource, sourceKind, sourceId],
  );
  // ----------------------------------------------------------------------- //
  // Journal presentation (each line remains a distinct outcome)
  // ----------------------------------------------------------------------- //

  const rounds = useMemo(() => {
    const grouped = new Map<number, ResearchEntry[]>();
    for (const entry of research?.entries ?? []) {
      const group = grouped.get(entry.round) ?? [];
      group.push(entry);
      grouped.set(entry.round, group);
    }
    return [...grouped.entries()]
      .sort(([a], [b]) => a - b)
      .map(([number, entries]) => ({
        number,
        entries,
      }));
  }, [research]);
  const selectedEntries = useMemo(
    () => rounds.find((round) => round.number === selectedRound)?.entries ?? [],
    [rounds, selectedRound],
  );
  const snapshot = useMemo(
    () => research?.sources.find((item) => item.id === researchSource)?.kind === 'snapshot',
    [research, researchSource],
  );
  const controllerState = useMemo(() => research?.state, [research]);
  const holdout = useMemo(() => research?.holdout, [research]);
  const prepared = useMemo(
    () =>
      !controllerState &&
      !research?.primary_metric &&
      !research?.entries.length &&
      research?.documents.includes('agentic_research/PROGRAM.md'),
    [controllerState, research],
  );
  useEffect(() => {
    selectedDocument = documentPath ?? 'agentic_research/PROGRAM.md';
    updateSelectedDocument(selectedDocument);
    selectedRound = null;
    updateSelectedRound(selectedRound);
  }, [documentPath]);
  useEffect(() => {
    const id = experimentId;
    const context = source;
    const artifactSource = researchSource;
    research = null;
    updateResearch(research);
    error = null;
    updateError(error);
    selectedRound = null;
    updateSelectedRound(selectedRound);
    async function refresh(signal: AbortSignal) {
      try {
        const result = await createApi(globalThis.fetch, signal).getExperimentResearch(
          id,
          artifactSource,
          context,
        );
        if (signal.aborted) return;
        research = result;
        updateResearch(research);
        error = null;
        updateError(error);
        if (!result.documents.includes(selectedDocument)) {
          selectedDocument = result.documents[0] ?? '';
          updateSelectedDocument(selectedDocument);
        }
      } catch (cause) {
        if (!signal.aborted) {
          error =
            cause instanceof Error ? cause.message : 'Research artifacts could not be loaded.';
          updateError(error);
        }
      }
    }
    if (artifactSource === 'current') return startVisiblePolling(refresh, 5000);
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => controller.abort();
  }, [experimentId, source, researchSource]);
  return (
    <section aria-label="Agentic research" className="flex flex-1 min-h-0 flex-col overflow-y-auto">
      <div className="shrink-0 border-b border-border px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold">{'Research workspace'}</h2>
            <p className="mt-1 text-xs text-muted-foreground">
              {'Program, configs, validation evidence, and research outcomes for this experiment.'}
            </p>
          </div>
          {research ? (
            <label className="flex items-center gap-2 text-xs text-muted-foreground">
              {' Artifact source '}
              <NativeSelect
                aria-label="Research artifact source"
                value={researchSource}
                onChange={(event) => {
                  const next = event.currentTarget.value;
                  researchSource = next;
                  updateResearchSource(researchSource);
                }}
                className="min-h-10 max-w-72 rounded-md border border-border bg-background px-3 text-sm text-foreground"
              >
                {research.sources.length
                  ? Array.from(research.sources).map((item, __index) => (
                      <Fragment key={item.id}>
                        <option value={item.id}>
                          {item.kind === 'snapshot' ? `Snapshot · ${item.label}` : item.label}
                        </option>
                      </Fragment>
                    ))
                  : null}
              </NativeSelect>
            </label>
          ) : null}
        </div>
        {snapshot ? (
          <p role="status" className="mt-3 text-xs text-amber-300">
            {'Saved evidence snapshot. This is not the current controller state.'}
          </p>
        ) : research && !controllerState && research.sources.length > 1 ? (
          <p className="mt-3 text-xs text-muted-foreground">
            {'Saved research history is available in the artifact source selector.'}
          </p>
        ) : null}
        {research?.available ? (
          <p className="mt-2 break-all font-mono text-[11px] text-muted-foreground">
            {research.artifact_root}
          </p>
        ) : null}
      </div>
      {error ? (
        <p
          role="alert"
          className="m-5 rounded-md border border-red-400/30 p-3 text-sm text-red-400"
        >
          {error}
          {research ? ' Displaying the last loaded record.' : ''}
        </p>
      ) : !research ? (
        <LoadingState variant="document" label="Loading research artifacts"></LoadingState>
      ) : null}
      {research ? (
        <>
          {research.warnings.length ? (
            <div
              role="alert"
              className="mx-5 mt-4 rounded-md border border-amber-400/30 p-3 text-xs text-amber-300"
            >
              {research.warnings.length
                ? Array.from(research.warnings).map((warning, __index) => (
                    <Fragment key={__index}>
                      <p>{warning}</p>
                    </Fragment>
                  ))
                : null}
            </div>
          ) : null}
          {!research.available && research.documents.length === 0 ? (
            <p className="p-5 text-sm text-muted-foreground">
              {'No agentic research artifacts are available for this experiment.'}
            </p>
          ) : (
            <>
              {research.available || controllerState || research.entries.length ? (
                <div className="grid shrink-0 grid-cols-2 gap-x-6 gap-y-4 border-b border-border px-5 py-4 lg:grid-cols-4">
                  <div>
                    <p className="text-xs text-muted-foreground">{'Controller'}</p>
                    <p className="mt-1 text-sm font-medium capitalize">
                      {controllerState
                        ? readable(controllerState.status)
                        : prepared
                          ? 'Prepared · not started'
                          : 'State not available'}
                    </p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      {prepared
                        ? 'Awaiting an authorized pilot run.'
                        : controllerState?.stop_reason
                          ? readable(controllerState.stop_reason)
                          : controllerState?.last_checkpoint
                            ? readable(controllerState.last_checkpoint)
                            : 'No saved controller state'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">{'Training slots used'}</p>
                    <p className="mt-1 text-sm font-medium tabular-nums">
                      {controllerState?.consumed_rounds ?? (prepared ? 0 : '—')}
                      {' / '}
                      {research.budget_rounds ?? '—'}
                    </p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      {'Finish decisions do not consume a slot.'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">{'Best recorded run'}</p>
                    <p className="mt-1 text-sm font-medium tabular-nums">
                      {score(controllerState?.champion?.metric)}
                    </p>
                    <p className="mt-1 break-all text-xs text-muted-foreground">
                      {controllerState?.champion?.config ?? 'No scored run recorded'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground">{'Final recommendation'}</p>
                    <p className="mt-1 break-all text-sm font-medium">
                      {controllerState?.finish_resolved
                        ? (controllerState.recommendation?.config ?? 'Unavailable')
                        : 'Not finalized'}
                    </p>
                    {controllerState?.recommendation?.unavailable ? (
                      <p className="mt-1 text-xs text-amber-300">
                        {'The recommendation is marked unavailable.'}
                      </p>
                    ) : null}
                  </div>
                </div>
              ) : (
                <p className="border-b border-border px-5 py-3 text-xs text-muted-foreground">
                  {
                    'No automated research history recorded. Browse this experiment’s report, configs, and validation artifacts below.'
                  }
                </p>
              )}
              {controllerState?.pending_round ? (
                <p role="status" className="border-b border-border px-5 py-3 text-sm">
                  {'Pending '}
                  {controllerState.pending_round.round_label}
                  {' · '}
                  {readable(controllerState.pending_round.action)}
                  {' · reserved '}
                  {controllerState.pending_round.reserved_at ?? 'at an unknown time'}
                </p>
              ) : null}
              {controllerState?.last_error ? (
                <p className="px-5 py-3 text-xs text-red-400">{controllerState.last_error}</p>
              ) : null}
              <div className="grid shrink-0 grid-cols-1 lg:flex-1 lg:min-h-0 lg:grid-cols-[minmax(320px,0.85fr)_minmax(0,1.15fr)]">
                <div className="border-b border-border lg:min-h-0 lg:overflow-y-auto lg:border-b-0 lg:border-r">
                  {research.available || controllerState || research.entries.length ? (
                    <>
                      <div className="flex items-center justify-between gap-3 border-b border-border px-5 py-3">
                        <h3 className="text-sm font-medium">
                          {'Rounds '}
                          <span className="ml-1 text-muted-foreground tabular-nums">
                            {rounds.length}
                          </span>
                        </h3>
                        <span className="text-[11px] text-muted-foreground">
                          {research.primary_metric ??
                            (prepared ? 'Objective freezes at startup' : 'Objective not recorded')}
                        </span>
                      </div>
                      {rounds.length ? (
                        Array.from(rounds).map((round, __index) => (
                          <Fragment key={round.number}>
                            {(() => {
                              const latest = round.entries[round.entries.length - 1];
                              const roundStatus = round.entries.some(
                                (entry) => entry.status === 'completed',
                              )
                                ? 'completed'
                                : latest.status;
                              return (
                                <Button
                                  variant="control"
                                  onClick={() => selectRound(round.number)}
                                  aria-pressed={selectedRound === round.number}
                                  className={[
                                    `w-full border-b border-border/60 px-5 py-4 text-left transition-colors hover:bg-muted/40 ${selectedRound === round.number ? 'bg-primary/10' : ''}`,
                                  ]
                                    .filter(Boolean)
                                    .join(' ')}
                                >
                                  <div className="flex items-center justify-between gap-3">
                                    <span className="text-sm font-medium">
                                      {'Round '}
                                      {round.number}{' '}
                                      <span className="ml-2 text-xs font-normal text-muted-foreground">
                                        {latest.action === 'finish'
                                          ? 'Finish decision'
                                          : latest.action === 'baseline'
                                            ? 'Baseline'
                                            : 'Training'}
                                      </span>
                                    </span>
                                    <span
                                      className={[`text-xs capitalize ${statusClass(roundStatus)}`]
                                        .filter(Boolean)
                                        .join(' ')}
                                    >
                                      {roundStatus}
                                    </span>
                                  </div>
                                  <p className="mt-2 truncate text-xs text-muted-foreground">
                                    {latest.llm ??
                                      (latest.action === 'baseline'
                                        ? 'Harness baseline'
                                        : 'Agent not recorded')}
                                  </p>
                                  {round.entries.length
                                    ? Array.from(round.entries).map((entry, __index) => (
                                        <Fragment key={entry.sequence}>
                                          <div className="mt-2 flex items-center justify-between gap-3 text-xs">
                                            <span className="truncate text-muted-foreground">
                                              {entry.config ?? readable(entry.action)}
                                              {entry.seed != null ? ` · seed ${entry.seed}` : ''}
                                            </span>
                                            <span
                                              className={[
                                                `shrink-0 tabular-nums ${statusClass(entry.status)}`,
                                              ]
                                                .filter(Boolean)
                                                .join(' ')}
                                            >
                                              {entry.status === 'failed' ||
                                              entry.status === 'skipped'
                                                ? readable(entry.status)
                                                : entry.action === 'finish'
                                                  ? 'No training'
                                                  : score(entry.metric)}
                                            </span>
                                          </div>
                                        </Fragment>
                                      ))
                                    : null}
                                </Button>
                              );
                            })()}
                          </Fragment>
                        ))
                      ) : (
                        <p className="px-5 py-6 text-sm text-muted-foreground">
                          {'No journal outcomes recorded in this source yet.'}
                        </p>
                      )}
                    </>
                  ) : null}
                  {holdout || research.holdout_plan || research.available ? (
                    <div className="border-b border-border px-5 py-4">
                      <h3 className="text-sm font-medium">{'Holdout'}</h3>
                      {holdout?.enabled && holdout.sealed ? (
                        <>
                          <div className="mt-2 flex items-baseline gap-3">
                            <span className="text-xl font-medium tabular-nums">
                              {score(holdout.holdout_primary_mean)}
                            </span>
                            <span className="text-xs text-muted-foreground">
                              {'Sealed · '}
                              {holdout.holdout_n_eras ?? '—'}
                              {' eras'}
                            </span>
                          </div>
                          <p className="mt-2 text-xs text-muted-foreground">
                            {'Final evaluation, separate from search scores.'}
                          </p>
                          {holdout.holdout_eras.length ? (
                            <p className="mt-1 text-xs text-muted-foreground">
                              {'Eras '}
                              {holdout.holdout_eras[0]}
                              {'–'}
                              {holdout.holdout_eras[holdout.holdout_eras.length - 1]}
                            </p>
                          ) : null}
                        </>
                      ) : research.holdout_plan ? (
                        <>
                          <p className="mt-2 text-xs text-muted-foreground">
                            {research.holdout_plan.holdout_n_eras}
                            {' dates held out · '}
                            {research.holdout_plan.era_gap}
                            {'-date gap'}
                          </p>
                          <p className="mt-1 text-xs text-muted-foreground">
                            {research.holdout_plan.frozen
                              ? 'Partition frozen; no sealed score available.'
                              : 'Planned partition; dates freeze at research startup.'}
                          </p>
                        </>
                      ) : (
                        <p className="mt-2 text-xs text-muted-foreground">
                          {holdout && !holdout.enabled
                            ? 'Holdout disabled in this record.'
                            : 'No sealed holdout result recorded.'}
                        </p>
                      )}
                    </div>
                  ) : null}
                  <div className="px-5 py-4">
                    <h3 className="mb-2 text-sm font-medium">{'Artifacts'}</h3>
                    {research.documents.length
                      ? Array.from(research.documents).map((document, __index) => (
                          <Fragment key={document}>
                            <Button
                              variant="control"
                              title={document}
                              onClick={() => showDocument(document)}
                              className={[
                                `block min-h-10 w-full truncate rounded px-2 text-left font-mono text-[11px] transition-colors hover:bg-muted/40 ${selectedDocument === document ? 'bg-primary/10 text-primary' : 'text-muted-foreground'}`,
                              ]
                                .filter(Boolean)
                                .join(' ')}
                            >
                              {document.replace('agentic_research/', '')}
                            </Button>
                          </Fragment>
                        ))
                      : null}
                  </div>
                </div>
                <div className="flex h-[650px] min-w-0 flex-col overflow-y-auto lg:h-auto lg:min-h-0">
                  {selectedEntries.length ? (
                    <div className="space-y-3 border-b border-border px-5 py-4">
                      <h3 className="text-sm font-medium">
                        {'Round '}
                        {selectedRound}
                        {' · recorded outcomes'}
                      </h3>
                      {selectedEntries.length
                        ? Array.from(selectedEntries).map((entry, __index) => (
                            <Fragment key={entry.sequence}>
                              <div className="text-xs">
                                <p className="text-muted-foreground">
                                  {'Journal line '}
                                  {entry.sequence}
                                  {' · '}
                                  {readable(entry.status)}
                                  {entry.seed != null ? ` · seed ${entry.seed}` : ''}
                                  {' · '}
                                  {entry.completed_at ?? entry.created_at ?? 'Time not recorded'}
                                </p>
                                {entry.run_id ? (
                                  <p className="mt-1 font-mono text-muted-foreground">
                                    {'Run '}
                                    {entry.run_id}
                                  </p>
                                ) : null}
                                {entry.parent_config ? (
                                  <p className="mt-1 text-muted-foreground">
                                    {'Parent: '}
                                    {entry.parent_config}
                                  </p>
                                ) : null}
                                {entry.learning ? (
                                  <p className="mt-2 break-words leading-relaxed">
                                    {entry.learning}
                                  </p>
                                ) : null}
                                {entry.changes.length
                                  ? Array.from(entry.changes).map((change, __index) => (
                                      <Fragment key={__index}>
                                        <p className="mt-2 break-all font-mono text-muted-foreground">
                                          {String(change.path ?? 'Change')}
                                          {': '}
                                          {JSON.stringify(change.value)}
                                        </p>
                                      </Fragment>
                                    ))
                                  : null}
                                {entry.error ? (
                                  <p className="mt-2 break-words text-red-400">{entry.error}</p>
                                ) : null}
                              </div>
                            </Fragment>
                          ))
                        : null}
                      <p className="text-[11px] text-muted-foreground">
                        {
                          'The memo below is the latest saved memo for this round. Earlier outcomes remain in the journal.'
                        }
                      </p>
                    </div>
                  ) : null}
                  {selectedDocument ? (
                    <KeyedContent
                      identity={`${experimentId}:${source.source_kind}:${source.source_id}:${researchSource}:${selectedDocument}:${controllerState?.updated_at}:${research.entries.length}`}
                    >
                      <MarkdownDoc
                        label={selectedDocument.replace('agentic_research/', '')}
                        borderless={true}
                        readOnly={true}
                        untrusted={true}
                        readOnlyMessage=""
                        linkCurrentPath={selectedDocument}
                        experimentHref={
                          researchSource === 'current'
                            ? withSourceHref(
                                `/experiments/${encodeURIComponent(experimentId)}`,
                                source,
                              )
                            : null
                        }
                        load={loadDocument}
                      ></MarkdownDoc>
                    </KeyedContent>
                  ) : (
                    <p className="p-5 text-sm text-muted-foreground">
                      {'No memo saved for this round.'}
                    </p>
                  )}
                </div>
              </div>
            </>
          )}
        </>
      ) : null}
    </section>
  );
}
