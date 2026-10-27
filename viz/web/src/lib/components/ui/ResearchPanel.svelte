<!-- Read the research loop's state, journal and documents. USAGE: <ResearchPanel experimentId={id} source={source} /> -->
<script lang="ts">
	import { createApi, type ExperimentResearch, type ResearchEntry } from '$lib/api/client';
	import { withSourceHref, type SourceContext } from '$lib/source';
	import { startVisiblePolling } from '$lib/polling';
	import MarkdownDoc from './MarkdownDoc.svelte';

	// ----------------------------------------------------------------------- //
	// Source and request lifecycle
	// ----------------------------------------------------------------------- //

	let { experimentId, source, documentPath = null }: { experimentId: string; source: SourceContext; documentPath?: string | null } = $props();
	let researchSource = $state('current');
	let research = $state<ExperimentResearch | null>(null);
	let error = $state<string | null>(null);
	let selectedRound = $state<number | null>(null);
	let selectedDocument = $state('agentic_research/PROGRAM.md');
	$effect(() => {
		selectedDocument = documentPath ?? 'agentic_research/PROGRAM.md';
		selectedRound = null;
	});

	$effect(() => {
		const id = experimentId;
		const context = source;
		const artifactSource = researchSource;
		research = null;
		error = null;
		selectedRound = null;
		async function refresh(signal: AbortSignal) {
			try {
				const result = await createApi(globalThis.fetch, signal).getExperimentResearch(id, artifactSource, context);
				if (signal.aborted) return;
				research = result;
				error = null;
				if (!result.documents.includes(selectedDocument)) {
					selectedDocument = result.documents[0] ?? '';
				}
			} catch (cause) {
				if (!signal.aborted) error = cause instanceof Error ? cause.message : 'Research artifacts could not be loaded.';
			}
		}
		if (artifactSource === 'current') return startVisiblePolling(refresh, 5000);
		const controller = new AbortController();
		void refresh(controller.signal);
		return () => controller.abort();
	});

	// ----------------------------------------------------------------------- //
	// Journal presentation (each line remains a distinct outcome)
	// ----------------------------------------------------------------------- //

	let rounds = $derived.by(() => {
		const grouped = new Map<number, ResearchEntry[]>();
		for (const entry of research?.entries ?? []) {
			const group = grouped.get(entry.round) ?? [];
			group.push(entry);
			grouped.set(entry.round, group);
		}
		return [...grouped.entries()].sort(([a], [b]) => a - b).map(([number, entries]) => ({ number, entries }));
	});
	let selectedEntries = $derived(rounds.find((round) => round.number === selectedRound)?.entries ?? []);
	let snapshot = $derived(research?.sources.find((item) => item.id === researchSource)?.kind === 'snapshot');
	let controllerState = $derived(research?.state);
	let holdout = $derived(research?.holdout);
	let prepared = $derived(
		!controllerState && !research?.primary_metric && !research?.entries.length &&
		research?.documents.includes('agentic_research/PROGRAM.md')
	);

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
		const memo = `agentic_research/rounds/r${String(number).padStart(3, '0')}.md`;
		selectedDocument = research?.documents.includes(memo) ? memo : '';
	}

	function showDocument(document: string) {
		selectedDocument = document;
		selectedRound = null;
	}

	function asCode(content: string): string {
		let longest = 3;
		for (const match of content.matchAll(/`+/g)) longest = Math.max(longest, match[0].length);
		const fence = '`'.repeat(longest + 1);
		return `${fence}json\n${content}\n${fence}`;
	}
</script>

<section class="flex flex-1 min-h-0 flex-col overflow-y-auto" aria-label="Agentic research">
	<div class="shrink-0 border-b border-border px-5 py-4">
		<div class="flex flex-wrap items-center justify-between gap-3">
			<div>
				<h2 class="text-base font-semibold">Research workspace</h2>
				<p class="mt-1 text-xs text-muted-foreground">Program, configs, validation evidence, and research outcomes for this experiment.</p>
			</div>
			{#if research}
				<label class="flex items-center gap-2 text-xs text-muted-foreground">
					Artifact source
					<select aria-label="Research artifact source" bind:value={researchSource} class="min-h-10 max-w-72 rounded-md border border-border bg-background px-3 text-sm text-foreground">
						{#each research.sources as item (item.id)}
							<option value={item.id}>{item.kind === 'snapshot' ? `Snapshot · ${item.label}` : item.label}</option>
						{/each}
					</select>
				</label>
			{/if}
		</div>
		{#if snapshot}
			<p class="mt-3 text-xs text-amber-300" role="status">Saved evidence snapshot. This is not the current controller state.</p>
		{:else if research && !controllerState && research.sources.length > 1}
			<p class="mt-3 text-xs text-muted-foreground">Saved research history is available in the artifact source selector.</p>
		{/if}
		{#if research?.available}
			<p class="mt-2 break-all font-mono text-[11px] text-muted-foreground">{research.artifact_root}</p>
		{/if}
	</div>

	{#if error}
		<p role="alert" class="m-5 rounded-md border border-red-400/30 p-3 text-sm text-red-400">{error}{research ? ' Displaying the last loaded record.' : ''}</p>
	{:else if !research}
		<p class="p-5 text-sm text-muted-foreground" role="status">Loading research artifacts…</p>
	{/if}

	{#if research}
		{#if research.warnings.length}
			<div role="alert" class="mx-5 mt-4 rounded-md border border-amber-400/30 p-3 text-xs text-amber-300">
				{#each research.warnings as warning}<p>{warning}</p>{/each}
			</div>
		{/if}
		{#if !research.available && research.documents.length === 0}
			<p class="p-5 text-sm text-muted-foreground">No agentic research artifacts are available for this experiment.</p>
		{:else}
			{#if research.available || controllerState || research.entries.length}
			<div class="grid shrink-0 grid-cols-2 gap-x-6 gap-y-4 border-b border-border px-5 py-4 lg:grid-cols-4">
				<div>
					<p class="text-xs text-muted-foreground">Controller</p>
					<p class="mt-1 text-sm font-medium capitalize">{controllerState ? readable(controllerState.status) : prepared ? 'Prepared · not started' : 'State not available'}</p>
					<p class="mt-1 text-xs text-muted-foreground">{prepared ? 'Awaiting an authorized pilot run.' : controllerState?.stop_reason ? readable(controllerState.stop_reason) : controllerState?.last_checkpoint ? readable(controllerState.last_checkpoint) : 'No saved controller state'}</p>
				</div>
				<div>
					<p class="text-xs text-muted-foreground">Training slots used</p>
					<p class="mt-1 text-sm font-medium tabular-nums">{controllerState?.consumed_rounds ?? (prepared ? 0 : '—')} / {research.budget_rounds ?? '—'}</p>
					<p class="mt-1 text-xs text-muted-foreground">Finish decisions do not consume a slot.</p>
				</div>
				<div>
					<p class="text-xs text-muted-foreground">Best recorded run</p>
					<p class="mt-1 text-sm font-medium tabular-nums">{score(controllerState?.champion?.metric)}</p>
					<p class="mt-1 break-all text-xs text-muted-foreground">{controllerState?.champion?.config ?? 'No scored run recorded'}</p>
				</div>
				<div>
					<p class="text-xs text-muted-foreground">Final recommendation</p>
					<p class="mt-1 break-all text-sm font-medium">{controllerState?.finish_resolved ? controllerState.recommendation?.config ?? 'Unavailable' : 'Not finalized'}</p>
					{#if controllerState?.recommendation?.unavailable}<p class="mt-1 text-xs text-amber-300">The recommendation is marked unavailable.</p>{/if}
				</div>
			</div>
			{:else}
				<p class="border-b border-border px-5 py-3 text-xs text-muted-foreground">No automated research history recorded. Browse this experiment’s report, configs, and validation artifacts below.</p>
			{/if}
			{#if controllerState?.pending_round}
				<p role="status" class="border-b border-border px-5 py-3 text-sm">Pending {controllerState.pending_round.round_label} · {readable(controllerState.pending_round.action)} · reserved {controllerState.pending_round.reserved_at ?? 'at an unknown time'}</p>
			{/if}
			{#if controllerState?.last_error}<p class="px-5 py-3 text-xs text-red-400">{controllerState.last_error}</p>{/if}

			<div class="grid shrink-0 grid-cols-1 lg:flex-1 lg:min-h-0 lg:grid-cols-[minmax(320px,0.85fr)_minmax(0,1.15fr)]">
				<div class="border-b border-border lg:min-h-0 lg:overflow-y-auto lg:border-b-0 lg:border-r">
					{#if research.available || controllerState || research.entries.length}
					<div class="flex items-center justify-between gap-3 border-b border-border px-5 py-3">
						<h3 class="text-sm font-medium">Rounds <span class="ml-1 text-muted-foreground tabular-nums">{rounds.length}</span></h3>
						<span class="text-[11px] text-muted-foreground">{research.primary_metric ?? (prepared ? 'Objective freezes at startup' : 'Objective not recorded')}</span>
					</div>
					{#each rounds as round (round.number)}
						{@const latest = round.entries[round.entries.length - 1]}
						{@const roundStatus = round.entries.some((entry) => entry.status === 'completed') ? 'completed' : latest.status}
						<button class="w-full border-b border-border/60 px-5 py-4 text-left transition-colors hover:bg-muted/40 {selectedRound === round.number ? 'bg-primary/10' : ''}" onclick={() => selectRound(round.number)} aria-pressed={selectedRound === round.number}>
							<div class="flex items-center justify-between gap-3">
								<span class="text-sm font-medium">Round {round.number} <span class="ml-2 text-xs font-normal text-muted-foreground">{latest.action === 'finish' ? 'Finish decision' : latest.action === 'baseline' ? 'Baseline' : 'Training'}</span></span>
								<span class="text-xs capitalize {statusClass(roundStatus)}">{roundStatus}</span>
							</div>
							<p class="mt-2 truncate text-xs text-muted-foreground">{latest.llm ?? (latest.action === 'baseline' ? 'Harness baseline' : 'Agent not recorded')}</p>
							{#each round.entries as entry (entry.sequence)}
								<div class="mt-2 flex items-center justify-between gap-3 text-xs">
									<span class="truncate text-muted-foreground">{entry.config ?? readable(entry.action)}{entry.seed != null ? ` · seed ${entry.seed}` : ''}</span>
									<span class="shrink-0 tabular-nums {statusClass(entry.status)}">{entry.status === 'failed' || entry.status === 'skipped' ? readable(entry.status) : entry.action === 'finish' ? 'No training' : score(entry.metric)}</span>
								</div>
							{/each}
						</button>
					{:else}
						<p class="px-5 py-6 text-sm text-muted-foreground">No journal outcomes recorded in this source yet.</p>
					{/each}
					{/if}
					{#if holdout || research.holdout_plan || research.available}
					<div class="border-b border-border px-5 py-4">
						<h3 class="text-sm font-medium">Holdout</h3>
						{#if holdout?.enabled && holdout.sealed}
							<div class="mt-2 flex items-baseline gap-3"><span class="text-xl font-medium tabular-nums">{score(holdout.holdout_primary_mean)}</span><span class="text-xs text-muted-foreground">Sealed · {holdout.holdout_n_eras ?? '—'} eras</span></div>
							<p class="mt-2 text-xs text-muted-foreground">Final evaluation, separate from search scores.</p>
							{#if holdout.holdout_eras.length}<p class="mt-1 text-xs text-muted-foreground">Eras {holdout.holdout_eras[0]}–{holdout.holdout_eras[holdout.holdout_eras.length - 1]}</p>{/if}
						{:else if research.holdout_plan}
							<p class="mt-2 text-xs text-muted-foreground">{research.holdout_plan.holdout_n_eras} dates held out · {research.holdout_plan.era_gap}-date gap</p>
							<p class="mt-1 text-xs text-muted-foreground">{research.holdout_plan.frozen ? 'Partition frozen; no sealed score available.' : 'Planned partition; dates freeze at research startup.'}</p>
						{:else}
							<p class="mt-2 text-xs text-muted-foreground">{holdout && !holdout.enabled ? 'Holdout disabled in this record.' : 'No sealed holdout result recorded.'}</p>
						{/if}
					</div>
					{/if}
					<div class="px-5 py-4">
						<h3 class="mb-2 text-sm font-medium">Artifacts</h3>
						{#each research.documents as document (document)}
							<button class="block min-h-10 w-full truncate rounded px-2 text-left font-mono text-[11px] transition-colors hover:bg-muted/40 {selectedDocument === document ? 'bg-primary/10 text-primary' : 'text-muted-foreground'}" title={document} onclick={() => showDocument(document)}>{document.replace('agentic_research/', '')}</button>
						{/each}
					</div>
				</div>
				<div class="flex h-[650px] min-w-0 flex-col overflow-y-auto lg:h-auto lg:min-h-0">
					{#if selectedEntries.length}
						<div class="space-y-3 border-b border-border px-5 py-4">
							<h3 class="text-sm font-medium">Round {selectedRound} · recorded outcomes</h3>
							{#each selectedEntries as entry (entry.sequence)}
								<div class="text-xs">
									<p class="text-muted-foreground">Journal line {entry.sequence} · {readable(entry.status)}{entry.seed != null ? ` · seed ${entry.seed}` : ''} · {entry.completed_at ?? entry.created_at ?? 'Time not recorded'}</p>
									{#if entry.run_id}<p class="mt-1 font-mono text-muted-foreground">Run {entry.run_id}</p>{/if}
									{#if entry.parent_config}<p class="mt-1 text-muted-foreground">Parent: {entry.parent_config}</p>{/if}
									{#if entry.learning}<p class="mt-2 break-words leading-relaxed">{entry.learning}</p>{/if}
									{#each entry.changes as change}<p class="mt-2 break-all font-mono text-muted-foreground">{String(change.path ?? 'Change')}: {JSON.stringify(change.value)}</p>{/each}
									{#if entry.error}<p class="mt-2 break-words text-red-400">{entry.error}</p>{/if}
								</div>
							{/each}
							<p class="text-[11px] text-muted-foreground">The memo below is the latest saved memo for this round. Earlier outcomes remain in the journal.</p>
						</div>
					{/if}
					{#if selectedDocument}
						{#key `${experimentId}:${source.source_kind}:${source.source_id}:${researchSource}:${selectedDocument}:${controllerState?.updated_at}:${research.entries.length}`}
							<MarkdownDoc label={selectedDocument.replace('agentic_research/', '')} borderless readOnly untrusted readOnlyMessage=""
								linkCurrentPath={selectedDocument}
								experimentHref={researchSource === 'current' ? withSourceHref(`/experiments/${encodeURIComponent(experimentId)}`, source) : null}
								load={async (signal) => {
									const result = await createApi(globalThis.fetch, signal).getExperimentResearchDocument(experimentId, selectedDocument, researchSource, source);
									return selectedDocument.endsWith('.md') ? result : { ...result, content: asCode(result.content) };
								}} />
						{/key}
					{:else}<p class="p-5 text-sm text-muted-foreground">No memo saved for this round.</p>{/if}
				</div>
			</div>
		{/if}
	{/if}
</section>
