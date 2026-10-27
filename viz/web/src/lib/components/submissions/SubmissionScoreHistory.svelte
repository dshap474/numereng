<!--
	Compare submitted models on a shared round axis, using saved live-score snapshots.
	USAGE: <SubmissionScoreHistory items={submissions.items} />
-->
<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { createApi, type SubmissionDetail, type SubmissionItem } from '$lib/api/client';
	import { dateTime, formatDate, formatNumber, formatShortDate, roundSortValue, signToneClass } from './format';
	import { finite, historySeries, historyStats, selectHistory, transformHistory, type HistoryMetric, type HistoryMode, type HistoryPoint } from './history';

	// ----------------------------------------------------------------------- //
	// Saved snapshots and persistent model selection
	// ----------------------------------------------------------------------- //
	let { items, view = 'scores' }: { items: SubmissionItem[]; view?: 'scores' | 'payouts' } = $props();
	let details = $state<SubmissionDetail[]>([]);
	let failed = $state<string[]>([]);
	let loading = $state(true);
	let retry = $state(0);
	let metric = $state<HistoryMetric>(untrack(() => view) === 'payouts' ? 'payout_nmr' : 'bmc');
	let scope = $state(untrack(() => view) === 'payouts' ? 'all' : 'resolved');
	let hidden = $state<string[]>([]);
	let focus = $state<string | null>(null);
	let sidebarOpen = $state(true);
	let preferencesReady = $state(false);
	let search = $state('');
	let selectedOnly = $state(false);
	let sort = $state('name');
	let hoveredRound = $state<number | null>(null);
	let range = $state('all');
	let customFrom = $state<number | undefined>();
	let customTo = $state<number | undefined>();
	let mode = $state<HistoryMode>('raw');
	let percentile = $state(false);
	let window = $state(20);
	let axis = $state('round');
	let chart = $state(untrack(() => view) === 'payouts' ? 'bar' : 'line');
	let upload = $state('all');
	let common = $state(false);
	let showBoundaries = $state(false);
	const preferenceKey = 'numereng:submission-history:models';
	let metrics = $derived<HistoryMetric[]>(view === 'payouts' ? ['payout_nmr', 'at_risk_nmr'] : ['bmc', 'mmc20', 'corr20', 'mmc60', 'corr60', 'fnc', 'season_score', 'cwmm', 'mcwnm', 'apcwnm']);

	onMount(() => {
		try {
			const saved = JSON.parse(localStorage.getItem(preferenceKey) ?? 'null');
			if (saved && Array.isArray(saved.hidden)) hidden = saved.hidden.filter((name: unknown) => typeof name === 'string');
			if (saved && typeof saved.sidebarOpen === 'boolean') sidebarOpen = saved.sidebarOpen;
		} catch { /* Storage may be unavailable; selection still works in this view. */ }
		preferencesReady = true;
	});
	$effect(() => {
		if (!preferencesReady) return;
		try { localStorage.setItem(preferenceKey, JSON.stringify({ hidden, sidebarOpen })); } catch { /* Session-only fallback. */ }
	});
	$effect(() => {
		const names = items.map((item) => item.model_name).sort();
		void retry;
		const controller = new AbortController();
		const api = createApi(globalThis.fetch, controller.signal);
		loading = true;
		failed = [];
		Promise.allSettled(names.map((name) => api.getSubmission(name))).then((results) => {
			if (controller.signal.aborted) return;
			details = results.flatMap((result) => result.status === 'fulfilled' ? [result.value] : []);
			failed = results.flatMap((result, index) => result.status === 'rejected' ? [names[index]] : []);
			loading = false;
		});
		return () => controller.abort();
	});

	// ----------------------------------------------------------------------- //
	// Period selection, comparison summaries and display modes
	// ----------------------------------------------------------------------- //
	const W = 1100, H = 420, LEFT = 62, RIGHT = 20, TOP = 20, BOTTOM = 45;
	let series = $derived(historySeries(details, { metric, scope, upload, percentile }));
	let availableRounds = $derived([...new Set(series.flatMap((s) => s.points.map((p) => p.round)))].sort((a, b) => a - b));
	let baseMin = $derived(availableRounds[0] ?? 0);
	let baseMax = $derived(availableRounds.at(-1) ?? 1);
	let from = $derived(range === 'custom' ? Math.max(baseMin, customFrom ?? baseMin) : range === 'all' ? baseMin : Math.max(baseMin, baseMax - Number(range) + 1));
	let to = $derived(range === 'custom' ? Math.min(baseMax, customTo ?? baseMax) : baseMax);
	let selected = $derived(selectHistory(series, { hidden, from, to, common }));
	let summaries = $derived(selected.map((s) => ({ ...s, stats: historyStats(s.points) })));
	let visible = $derived(transformHistory(selected, mode, Math.max(2, Math.floor(window || 20))).map((s) => ({ ...s, points: s.points.filter((p) => coordinate(p) !== null) })));
	let points = $derived(visible.flatMap((s) => s.points));
	let rounds = $derived([...new Set(points.map((p) => p.round))].sort((a, b) => a - b));
	let low = $derived(Math.min(0, ...points.map((p) => p.value)));
	let high = $derived(Math.max(0, ...points.map((p) => p.value)));
	let padding = $derived((high - low) * 0.08 || (view === 'payouts' ? 0.1 : 0.01));
	let minimum = $derived(percentile ? 0 : low - padding);
	let maximum = $derived(percentile ? 100 : high + padding);
	let coordinates = $derived(points.map((p) => coordinate(p) ?? 0));
	let minAxis = $derived(Math.min(...coordinates, ...(coordinates.length ? [] : [0])));
	let maxAxis = $derived(Math.max(...coordinates, ...(coordinates.length ? [] : [1])));
	let ticks = $derived([...new Set(Array.from({ length: 6 }, (_, i) => axis === 'round' ? Math.round(minAxis + (maxAxis - minAxis) * i / 5) : minAxis + (maxAxis - minAxis) * i / 5))]);
	let yTicks = $derived(Array.from({ length: 5 }, (_, i) => minimum + (maximum - minimum) * i / 4));
	let selectedRound = $derived(hoveredRound !== null && rounds.includes(hoveredRound) ? hoveredRound : null);
	let sidebarModels = $derived(series.filter((s) => s.name.toLowerCase().includes(search.toLowerCase()) && (!selectedOnly || !hidden.includes(s.name))).map((s) => ({ ...s, stats: historyStats(selected.find((item) => item.name === s.name)?.points ?? s.points.filter((p) => p.round >= from && p.round <= to)) })).sort((a, b) => sort === 'name' ? a.name.localeCompare(b.name) : (sort === 'mean' ? b.stats.mean ?? -Infinity : b.stats.latest?.raw ?? -Infinity) - (sort === 'mean' ? a.stats.mean ?? -Infinity : a.stats.latest?.raw ?? -Infinity) || a.name.localeCompare(b.name)));
	let pulledDates = $derived(details.map((s) => s.summary.pulled_at ?? s.summary.latest_refresh_at).filter((date): date is string => Boolean(date)).sort((a, b) => dateTime(a) - dateTime(b)));
	let latestScored = $derived(Math.max(0, ...details.flatMap((s) => s.rounds.filter((r) => ['bmc', 'mmc20', 'corr20', 'mmc60', 'corr60'].some((key) => finite(r[key]) !== null)).map(roundSortValue))));
	let latestObserved = $derived(Math.max(0, ...details.flatMap((s) => s.rounds.map(roundSortValue))));
	let knownStake = $derived(summaries.map((s) => finite(s.detail.finance?.stake_nmr)).filter((value): value is number => value !== null));
	let payoutPoints = $derived(selectHistory(historySeries(details, { metric: 'payout_nmr', scope, upload }), { hidden, from, to, common }).flatMap((s) => s.points));
	let payoutStats = $derived(historyStats(payoutPoints));
	let payoutModels = $derived(selectHistory(historySeries(details, { metric: 'payout_nmr', scope, upload }), { hidden, from, to, common }).map(s => ({ name: s.name, stats: historyStats(s.points) })));
	let barSpan = $derived(Math.min(36, (W - LEFT - RIGHT) / (rounds.length + 1) * 0.8));
	let barWidth = $derived(barSpan / Math.max(1, visible.length));
	let markers = $derived(visible.flatMap(model => model.boundaries.flatMap(boundary => {
		const row = model.detail.rounds.find(row => roundSortValue(row) === boundary.round);
		const value = axis === 'round' ? boundary.round : dateTime(axis === 'close' ? row?.close_date : row?.resolve_date);
		return value >= minAxis && value <= maxAxis ? [{ ...boundary, name: model.name, color: model.color, value }] : [];
	})));
	let unstakedZero = $derived(view === 'payouts' && points.length > 0 && knownStake.length === 0 && points.every((p) => p.value === 0));
	let stakeHistory = $derived(summaries.flatMap((s) => (s.detail.finance?.stake_history ?? []).filter((p) => p.date && finite(p.value) !== null).map((p) => ({ name: s.name, ...p }))).sort((a, b) => dateTime(b.date) - dateTime(a.date)));

	function numberTone(value: number | null | undefined): string {
		return percentile ? 'text-foreground' : signToneClass(value);
	}
	function metricLabel(key: HistoryMetric): string {
		return key === 'payout_nmr' ? 'Payout (NMR)' : key === 'at_risk_nmr' ? 'At risk (NMR)' : key === 'season_score' ? 'Season score' : key.toUpperCase();
	}
	function formatValue(value: number | null | undefined): string {
		return percentile && value !== null && value !== undefined ? `${formatNumber(value, 1)}%` : formatNumber(value);
	}
	function coordinate(point: HistoryPoint): number | null {
		if (axis === 'round') return point.round;
		const value = dateTime(axis === 'close' ? point.closeDate : point.resolveDate);
		return value > 0 ? value : null;
	}
	function axisX(value: number): number {
		return LEFT + (maxAxis === minAxis ? 0.5 : (value - minAxis) / (maxAxis - minAxis)) * (W - LEFT - RIGHT);
	}
	function x(point: HistoryPoint): number { return axisX(coordinate(point) ?? minAxis); }
	function y(value: number): number { return H - BOTTOM - (value - minimum) / (maximum - minimum) * (H - TOP - BOTTOM); }
	function toggle(name: string): void { hidden = hidden.includes(name) ? hidden.filter((item) => item !== name) : [...hidden, name]; }
	function inspect(event: PointerEvent): void {
		const bounds = (event.currentTarget as SVGSVGElement).getBoundingClientRect();
		const position = (event.clientX - bounds.left) / bounds.width * W;
		hoveredRound = points.reduce<HistoryPoint | null>((best, point) => best === null || Math.abs(x(point) - position) < Math.abs(x(best) - position) ? point : best, null)?.round ?? null;
	}
	function zoomStart(event: Event): void { customFrom = Number((event.target as HTMLInputElement).value); customTo = to; range = 'custom'; }
	function zoomEnd(event: Event): void { customTo = Number((event.target as HTMLInputElement).value); customFrom = from; range = 'custom'; }
</script>

<!-- ------------------------------------------------------------------------ -->
<!-- Controls, comparison chart and accessible model legend                    -->
<!-- ------------------------------------------------------------------------ -->
<section class="history-workspace flex min-h-0 flex-1 flex-col overflow-hidden bg-[#111115]" aria-label={view === 'payouts' ? 'Payout history' : 'Score history'}>
	<div class="shrink-0 border-b border-white/10 bg-card px-5 py-4">
		<div class="mb-4 flex flex-wrap items-center justify-between gap-2">
			<div><h2 class="text-base font-semibold text-foreground">{view === 'payouts' ? 'Payouts over time' : 'Scores over time'}</h2><p class="mt-1 text-xs text-muted-foreground">Latest observed round {latestObserved || '—'} · latest scored {latestScored || '—'} · refreshed {pulledDates[0] ? new Date(pulledDates[0]).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) : '—'}</p></div>
			{#if view === 'payouts'}<p class="text-xs text-muted-foreground">Final <strong class="text-foreground">{formatNumber(payoutStats.final)} NMR</strong> · estimated <strong class="text-foreground">{formatNumber(payoutStats.pending)} NMR</strong> · {payoutPoints.length} known payouts · known stake {knownStake.length ? formatNumber(knownStake.reduce((a, b) => a + b, 0)) : '—'} NMR ({knownStake.length}/{summaries.length} models)</p>{/if}
		</div>
		<div class="flex flex-wrap items-end gap-3">
			<label class="control-label">Metric<select class="control-select" bind:value={metric} aria-label="History metric">{#each metrics as key}<option value={key}>{metricLabel(key)}</option>{/each}</select></label>
			<label class="control-label">{view === 'payouts' ? 'Payouts' : 'Scores'}<select class="control-select" bind:value={scope} aria-label="History score scope"><option value="resolved">Resolved only</option><option value="all">Include provisional</option>{#if view === 'payouts'}<option value="provisional">Unresolved only</option>{/if}</select></label>
			<label class="control-label">Period<select class="control-select" bind:value={range} aria-label="History period"><option value="20">Last 20 rounds</option><option value="60">Last 60 rounds</option><option value="all">All rounds</option><option value="custom">Custom rounds</option></select></label>
			{#if range === 'custom'}<label class="control-label">From<input class="control-input" type="number" min={baseMin} max={to} bind:value={customFrom} placeholder={String(baseMin)} aria-label="First history round" /></label><label class="control-label">To<input class="control-input" type="number" min={from} max={baseMax} bind:value={customTo} placeholder={String(baseMax)} aria-label="Last history round" /></label>{/if}
			{#if view === 'scores'}<label class="control-label">Values<select class="control-select" bind:value={percentile} aria-label="History values" onchange={() => { if (mode === 'cumulative') mode = 'raw'; }}><option value={false}>Score</option><option value={true}>Percentile</option></select></label>{/if}
			<label class="control-label">Display<select class="control-select" bind:value={mode} aria-label="History display"><option value="raw">Raw</option><option value="rolling">Rolling average</option><option value="cumulative" disabled={percentile}>Cumulative</option></select></label>
			{#if mode === 'rolling'}<label class="control-label">Window<input class="control-input" type="number" min="2" max="200" bind:value={window} aria-label="Rolling window" /></label>{/if}
			<label class="control-label">Axis<select class="control-select" bind:value={axis} aria-label="History axis"><option value="round">Round</option><option value="close">Close date</option><option value="resolve">Resolve date</option></select></label>
			<label class="control-label">Chart<select class="control-select" bind:value={chart} aria-label="History chart"><option value="line">Line</option><option value="bar">Bar</option></select></label>
			<label class="control-label">Upload<select class="control-select" bind:value={upload} aria-label="History upload"><option value="all">Slot history</option><option value="current">Current upload</option></select></label>
			<div class="flex flex-wrap gap-2"><label class="control-toggle"><input type="checkbox" bind:checked={common} />Common rounds only</label>
			<label class="control-toggle"><input type="checkbox" bind:checked={showBoundaries} />Upload markers</label></div>
		</div>
	</div>
	<div class="history-layout flex min-h-0 flex-1">
		<aside class="model-sidebar flex shrink-0 flex-col border-r border-white/10 bg-background" class:collapsed={!sidebarOpen} aria-label="Model selection">
			<div class="flex h-14 shrink-0 items-center justify-between px-1">
				{#if sidebarOpen}<h3 class="pl-3 text-sm font-medium text-foreground">Models <span class="ml-1 text-xs tabular-nums text-muted-foreground">{series.filter((s) => !hidden.includes(s.name)).length}/{series.length}</span></h3>{/if}
				<button class="flex h-10 w-10 shrink-0 items-center justify-center rounded text-muted-foreground hover:bg-white/5 hover:text-foreground" aria-label={sidebarOpen ? 'Collapse model sidebar' : 'Expand model sidebar'} aria-expanded={sidebarOpen} aria-controls="score-history-models" onclick={() => { sidebarOpen = !sidebarOpen; focus = null; }}><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M9 4v16" /><path d={sidebarOpen ? 'm16 9-3 3 3 3' : 'm13 9 3 3-3 3'} /></svg></button>
			</div>
			<div id="score-history-models" class="min-h-0 flex-1 overflow-y-auto" hidden={!sidebarOpen}>
				<div class="space-y-2 border-b border-white/10 px-3 pb-3">
					<input class="control-input w-full" type="search" bind:value={search} placeholder="Search models…" aria-label="Search history models" />
					<div class="flex items-center justify-between gap-2"><label class="flex items-center gap-2 text-xs text-muted-foreground"><input type="checkbox" bind:checked={selectedOnly} />Selected only</label><select class="control-select" bind:value={sort} aria-label="Sort history models"><option value="name">Name</option><option value="latest">Latest score</option><option value="mean">Period mean</option></select></div>
					<div class="control-segment flex w-full"><button onclick={() => hidden = []}>Show all</button><button onclick={() => hidden = series.map((s) => s.name)}>Hide all</button></div>
				</div>
				<p class="px-4 py-3 text-[10px] uppercase tracking-wider text-muted-foreground">{selectedRound === null ? 'Latest in period' : `Round ${selectedRound}`} · {metricLabel(metric)}{percentile ? ' percentile' : ''}</p>
				{#each sidebarModels as model (model.name)}
					{@const point = selectedRound === null ? model.stats.latest : model.points.find((p) => p.round === selectedRound)}
					<div role="group" aria-label={model.name} class="group flex items-center px-2 transition-opacity hover:bg-white/[0.03] {model.stats.n === 0 ? 'opacity-55 hover:opacity-100 focus-within:opacity-100' : ''}" onfocusin={() => focus = model.name} onfocusout={() => focus = null} onpointerenter={() => focus = model.name} onpointerleave={() => focus = null}>
						<label class="flex min-h-14 min-w-0 flex-1 cursor-pointer items-center gap-2 px-2 text-xs"><input aria-label={`Enable ${model.name}`} type="checkbox" checked={!hidden.includes(model.name)} onchange={() => toggle(model.name)} style:accent-color={model.color} /><span class="min-w-0"><span class="font-mono text-foreground">{model.name}</span><span class="mt-1 block text-[10px] text-muted-foreground">{model.stats.n} rounds · mean {formatValue(model.stats.mean)}</span></span></label>
						<span class="font-mono text-xs tabular-nums" style:color={model.color}>{formatValue(point?.raw)}</span><button class="ml-2 inline-flex h-6 shrink-0 items-center rounded border border-white/10 bg-white/[0.03] px-2 text-[10px] text-muted-foreground opacity-70 transition-[opacity,background-color,color] group-hover:opacity-100 hover:bg-white/[0.08] hover:text-foreground focus-visible:opacity-100" aria-label={`Show only ${model.name}`} onclick={() => hidden = series.filter((s) => s.name !== model.name).map((s) => s.name)}>Only</button>
					</div>
				{/each}
			</div>
		</aside>
		<div class="history-chart min-w-0 flex-1 overflow-y-auto px-5 py-4">
			<p class="mb-3 text-xs text-muted-foreground">{percentile ? 'Numerai percentile rank: 90% is approximately top 10%. Missing ranks are excluded.' : ''} {scope === 'resolved' ? 'Final resolved observations.' : 'Provisional observations can change; hollow points and dashed lines mark estimates.'} {common ? 'Only rounds shared by every selected model.' : 'Models may cover different periods.'} {upload === 'current' ? 'Rounds opened after the recorded current upload start; unknown boundaries excluded.' : 'Slot history includes prior uploads.'} {mode === 'cumulative' ? (view === 'payouts' ? 'Sum within the selected period; missing payouts are excluded.' : 'Sum of scores within the selected period, not a financial return.') : mode === 'rolling' ? `Requires ${Math.max(2, Math.floor(window || 20))} consecutive rounds in this period.` : ''}</p>
			{#if loading}<p class="py-20 text-center text-sm text-muted-foreground" role="status">Loading model histories…</p>{:else}
				{#if failed.length}<p class="mb-4 text-sm text-amber-300" role="alert">Could not load: {failed.join(', ')}. <button class="underline" onclick={() => retry++}>Retry loading histories</button></p>{/if}
				{#if view === 'payouts' && details.some((s) => s.finance_refresh_warning)}<p class="mb-3 text-xs text-amber-300">Some stake snapshots could not refresh. Saved values may be older; check their timestamps below.</p>{/if}
				{#if unstakedZero}<p class="data-callout mb-3">No known NMR stake for the {summaries.length} selected models; all {points.length} plotted {metricLabel(metric)} observations are 0.</p>{/if}
				{#if points.length}
					<div class="overflow-x-auto rounded-md border border-white/10 bg-background">
						<svg viewBox={`0 0 ${W} ${H}`} class="min-w-[640px] w-full" role="img" aria-label={`${metricLabel(metric)}${percentile ? ' percentile' : ''} history by ${axis}`} onpointermove={inspect} onpointerleave={() => hoveredRound = null}>
							{#each yTicks as tick}<line x1={LEFT} x2={W - RIGHT} y1={y(tick)} y2={y(tick)} stroke="white" stroke-opacity="0.07" /><text x={LEFT - 10} y={y(tick) + 4} text-anchor="end" fill="#a1a1aa" font-size="11">{percentile ? `${formatNumber(tick, 0)}%` : formatNumber(tick, 3)}</text>{/each}
							<line x1={LEFT} x2={W - RIGHT} y1={y(0)} y2={y(0)} stroke="white" stroke-opacity="0.25" />
							{#each ticks as tick}<text x={axisX(tick)} y={H - 23} text-anchor="middle" fill="#a1a1aa" font-size="11">{axis === 'round' ? tick : formatShortDate(new Date(tick).toISOString())}</text>{/each}<text x={W / 2} y={H - 5} text-anchor="middle" fill="#a1a1aa" font-size="11">{axis === 'round' ? 'Numerai round' : axis === 'close' ? 'Round close date' : 'Round resolve date'}</text>
							{#if showBoundaries}{#each markers as marker}<line x1={axisX(marker.value)} x2={axisX(marker.value)} y1={TOP} y2={H - BOTTOM} stroke={marker.color} stroke-opacity="0.5" stroke-dasharray="2 5"><title>{marker.name} · {marker.id} · {formatDate(marker.date)}</title></line>{/each}{/if}
							{#each visible as model, modelIndex (model.name)}
								<g opacity={focus && focus !== model.name ? 0.12 : 1} data-model={model.name}>

									{#each model.points as point, index}
										{@const previous = model.points[index - 1]}
										{#if chart === 'line' && previous && point.round === previous.round + 1}<line x1={x(previous)} y1={y(previous.value)} x2={x(point)} y2={y(point.value)} stroke={model.color} stroke-width={focus === model.name ? 2.5 : 1.5} stroke-opacity={visible.length > 5 && focus !== model.name ? 0.8 : 1} stroke-dasharray={!point.resolved || !previous.resolved ? '5 4' : undefined} />{/if}
										{#if chart === 'bar'}<rect x={x(point) - barSpan / 2 + modelIndex * barWidth} y={Math.min(y(0), y(point.value))} width={Math.max(0.4, barWidth * 0.85)} height={Math.max(1, Math.abs(y(point.value) - y(0)))} fill={model.color} fill-opacity={point.resolved ? 0.8 : 0.3}><title>{model.name} · round {point.round}: {formatValue(point.value)} ({point.resolved ? 'resolved' : 'provisional'})</title></rect>{/if}
										<circle cx={x(point)} cy={y(point.value)} r={selectedRound === point.round ? 4 : focus === model.name ? 3 : visible.length > 5 ? 1.75 : 2.5} fill={point.resolved ? model.color : 'var(--color-background)'} stroke={model.color}><title>{model.name} · round {point.round} · close {formatDate(point.closeDate)} · resolve {formatDate(point.resolveDate)}: {formatValue(point.value)} · raw {formatNumber(finite(point.row[metric]))} · percentile {point.percentile === null ? '—' : `${formatNumber(point.percentile * 100, 1)}%`} ({point.resolved ? 'resolved' : 'provisional'})</title></circle>
									{/each}
								</g>
							{/each}
							{#if selectedRound !== null}{@const inspected = points.find((p) => p.round === selectedRound)}{#if inspected}<line x1={x(inspected)} x2={x(inspected)} y1={TOP} y2={H - BOTTOM} stroke="white" stroke-opacity="0.4" stroke-dasharray="3 4" pointer-events="none" />{/if}{/if}
						</svg>
					</div>
				{:else}<p class="rounded-md border border-white/10 py-20 text-center text-sm text-muted-foreground">{hidden.length === series.length && series.length ? 'Enable a model in the sidebar to show its history.' : `No ${metricLabel(metric)}${percentile ? ' percentile' : ''} observations match this period, scope and display. Missing values are not zero.`}</p>{/if}
				<div class="my-4 flex flex-wrap items-center justify-between gap-3 text-xs text-muted-foreground"><p>{visible.filter((s) => s.points.length).length} models plotted · {points.length} observations · rounds {from}–{to}</p><p>{selectedRound === null ? 'Hover to inspect a round' : `Round ${selectedRound}`}</p></div>
				<div class="mb-5 flex items-center gap-3 rounded-md border border-white/8 bg-white/[0.015] px-3 py-1.5 text-[11px] text-muted-foreground"><span class="shrink-0 uppercase tracking-[0.12em]">Zoom</span><span class="shrink-0 font-mono tabular-nums text-foreground">{from}</span><label class="flex min-w-0 flex-1 items-center"><span class="sr-only">Zoom start</span><input class="control-range" type="range" min={baseMin} max={Math.max(baseMin, to)} value={from} oninput={zoomStart} aria-label="Zoom start round" /></label><label class="flex min-w-0 flex-1 items-center"><span class="sr-only">Zoom end</span><input class="control-range" type="range" min={Math.min(from, baseMax)} max={baseMax} value={to} oninput={zoomEnd} aria-label="Zoom end round" /></label><span class="shrink-0 font-mono tabular-nums text-foreground">{to}</span></div>
				<details class="rounded-md border border-white/10 bg-background"><summary class="cursor-pointer px-4 py-3 text-xs font-medium text-foreground hover:bg-white/[0.02]">Period comparison · {summaries.length} selected models</summary><div class="overflow-x-auto px-4 pb-4"><p class="mb-3 text-xs text-muted-foreground">{percentile ? 'Per-round percentiles in the selected period. Above 50% counts rounds ranked above the median.' : 'Raw observations in the selected period. Positive % excludes missing values.'} Standard deviation is population-based. N is observed rounds.</p><table class="w-full whitespace-nowrap text-left text-xs"><thead class="text-muted-foreground"><tr><th>Model</th><th class="num">N</th><th class="num">Mean</th><th class="num">Std dev</th><th class="num">{percentile ? 'Above 50%' : 'Positive %'}</th><th class="num">Latest</th>{#if view === 'payouts'}<th class="num">Final NMR</th><th class="num">Estimated NMR</th><th class="num">Stake NMR</th>{/if}</tr></thead><tbody>{#each summaries as model}<tr class="border-t border-white/5"><td class="font-mono" style:color={model.color}>{model.name}</td><td class="num">{model.stats.n}</td><td class="num {numberTone(model.stats.mean)}">{formatValue(model.stats.mean)}</td><td class="num">{formatValue(model.stats.std)}</td><td class="num">{model.stats.positive === null ? '—' : formatNumber((percentile ? model.points.filter(p => p.raw > 50).length / model.stats.n : model.stats.positive) * 100, 1)}</td><td class="num {numberTone(model.stats.latest?.raw)}">{formatValue(model.stats.latest?.raw)}</td>{#if view === 'payouts'}<td class="num">{formatNumber(payoutModels.find(s => s.name === model.name)?.stats.final)}</td><td class="num">{formatNumber(payoutModels.find(s => s.name === model.name)?.stats.pending)}</td><td class="num">{formatNumber(model.detail.finance?.stake_nmr)}</td>{/if}</tr>{/each}</tbody></table></div></details>
				{#if view === 'payouts'}<details class="mt-3 rounded-md border border-white/10 bg-background"><summary class="cursor-pointer px-4 py-3 text-xs font-medium text-foreground hover:bg-white/[0.02]">Stake history and returns</summary><div class="overflow-x-auto px-4 pb-4"><p class="mb-3 text-xs text-muted-foreground">Missing stake and returns remain unavailable. Payout totals include only known observations. Returns are supplied by Numerai.</p><table class="w-full whitespace-nowrap text-left text-xs"><thead class="text-muted-foreground"><tr><th>Model</th><th>Snapshot</th><th class="num">1 day</th><th class="num">3 months</th><th class="num">1 year</th><th class="num">All time</th></tr></thead><tbody>{#each summaries as model}<tr class="border-t border-white/5"><td class="font-mono">{model.name}</td><td>{formatDate(model.detail.finance?.pulled_at)}</td>{#each (['oneDay', 'threeMonths', 'oneYear', 'allTime'] as const) as key}<td class="num {signToneClass(model.detail.finance?.returns?.[key])}">{formatNumber(model.detail.finance?.returns?.[key])}</td>{/each}</tr>{/each}</tbody></table>{#if stakeHistory.length}<table class="mt-4 w-full text-left text-xs"><thead class="text-muted-foreground"><tr><th>Model</th><th>Date</th><th class="num">Stake NMR</th></tr></thead><tbody>{#each stakeHistory as point}<tr class="border-t border-white/5"><td class="font-mono">{point.name}</td><td>{formatDate(point.date)}</td><td class="num">{formatNumber(point.value)}</td></tr>{/each}</tbody></table>{:else}<p class="mt-4 text-xs text-muted-foreground">No stake history is available in these saved snapshots.</p>{/if}</div></details>{/if}
			{/if}
		</div>
	</div>
</section>

<style>
	/* ----------------------------------------------------------------------- */
	/* Controls */
	/* ----------------------------------------------------------------------- */
	.model-sidebar { width: 19rem; max-width: 75vw; }
	.model-sidebar.collapsed { width: 3rem; }
	input[type='number'] { width: 6rem; }
	th, td { padding: 0.55rem 0.75rem; }
	th { font-size: 0.6875rem; font-weight: 500; }
	th:first-child, td:first-child { padding-left: 0; }
	th:last-child, td:last-child { padding-right: 0; }
	.num { text-align: right; font-family: var(--font-mono, ui-monospace, monospace); font-variant-numeric: tabular-nums; }
	button:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible { outline: 2px solid var(--color-foreground); outline-offset: 3px; }
	@media (max-width: 767px) {
		.history-workspace { flex: none; overflow: visible; }
		.history-layout { flex-direction: column; }
		.model-sidebar, .model-sidebar.collapsed { width: 100%; max-width: none; max-height: 20rem; border-right: 0; border-bottom: 1px solid rgb(255 255 255 / 0.1); }
		.history-chart { flex: none; overflow: visible; }
	}
</style>
