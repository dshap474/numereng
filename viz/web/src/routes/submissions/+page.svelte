<!--
	Submissions page: live-round snapshots for submitted Numerai models plus the
	local-vs-live calibration view.

	USAGE:
		route `/submissions`; data comes from `+page.ts` (`/api/submissions`,
		`/api/submissions/calibration`) and per-model detail fetches.

	Read-only surface: nothing here mutates the store or calls Numerai.
-->
<script lang="ts">
	import {
		createApi,
		type SubmissionCalibrationObservation,
		type SubmissionCalibrationResponse,
		type SubmissionDetail,
		type SubmissionListResponse
	} from '$lib/api/client';
	import LocalLiveCalibrationChart from '$lib/components/charts/LocalLiveCalibrationChart.svelte';
	import SubmissionDetailPanel from '$lib/components/submissions/SubmissionDetailPanel.svelte';
	import SubmissionModelTable from '$lib/components/submissions/SubmissionModelTable.svelte';
	import {
		DASH,
		dateTime,
		formatNumber,
		formatShortDate,
		formatText,
		sortSubmissionItems,
		type SubmissionSortKey
	} from '$lib/components/submissions/format';
	import AccentCard from '$lib/components/ui/AccentCard.svelte';

	// ----------------------------------------------------------------------- //
	// Types and props
	// ----------------------------------------------------------------------- //

	type LocalMetricKey = 'bmc200' | 'bmc' | 'corr' | 'mmc' | 'fnc';
	type LiveMetricKey = 'mmc20' | 'corr20' | 'mmc60' | 'corr60';
	type CalibrationScope = 'all_scored' | 'resolved_only';
	type CalibrationSort = 'live_rank' | 'live_since';
	type CalibrationPoint = {
		id: string;
		modelName: string;
		detailLabel?: string | null;
		target?: string | null;
		confidence?: string | null;
		liveStartedAt?: string | null;
		x: number;
		y: number;
	};

	let {
		data
	}: {
		data: {
			submissions: SubmissionListResponse;
			calibration: SubmissionCalibrationResponse;
		};
	} = $props();

	const routeSubmissions = () => data.submissions;
	const routeCalibration = () => data.calibration;
	let submissions = $state<SubmissionListResponse>(routeSubmissions());
	let calibration = $state<SubmissionCalibrationResponse>(routeCalibration());
	let selectedModel = $state<string | null>(null);
	let selectedDetail = $state<SubmissionDetail | null>(null);
	let detailLoading = $state(false);
	let activeTab = $state<'live' | 'calibration'>('live');
	let submissionSort = $state<SubmissionSortKey>('live_since');
	let calibrationScope = $state<CalibrationScope>('all_scored');
	let calibrationSort = $state<CalibrationSort>('live_rank');
	let localMetric = $state<LocalMetricKey>('bmc200');
	let liveMetric = $state<LiveMetricKey>('mmc20');
	let targetFilter = $state('all');
	let featureFilter = $state('all');
	let recipeFilter = $state('all');
	let confidenceFilter = $state('all');
	let filtersOpen = $state(false);
	let activeFilterCount = $derived([targetFilter, featureFilter, recipeFilter, confidenceFilter].filter((value) => value !== 'all').length);

	// ----------------------------------------------------------------------- //
	// Derived state
	// ----------------------------------------------------------------------- //

	let sortedItems = $derived(sortSubmissionItems(submissions.items, submissionSort));
	let selectedItem = $derived(sortedItems.find((item) => item.model_name === selectedModel) ?? null);
	let calibrationRows = $derived.by(() =>
		[...(calibration.observations ?? [])]
			.filter((row) => row.scope === calibrationScope)
			.sort(compareCalibrationRows)
	);
	let filteredCalibrationItems = $derived.by(() =>
		calibrationRows.filter((row) => {
			const confidence = confidenceForRow(row);
			return (
				(targetFilter === 'all' || row.target === targetFilter) &&
				(featureFilter === 'all' || row.feature_scope === featureFilter) &&
				(recipeFilter === 'all' || row.recipe === recipeFilter) &&
				(confidenceFilter === 'all' || confidence === confidenceFilter)
			);
		})
	);
	let chartPoints = $derived.by(() => buildChartPoints(filteredCalibrationItems));
	let chartStats = $derived.by(() => buildChartStats(chartPoints));

	// ----------------------------------------------------------------------- //
	// Effects
	// ----------------------------------------------------------------------- //

	$effect(() => {
		submissions = routeSubmissions();
		calibration = routeCalibration();
	});

	$effect(() => {
		if (sortedItems.length === 0) {
			selectedModel = null;
			return;
		}
		if (!sortedItems.some((item) => item.model_name === selectedModel)) {
			selectedModel = sortedItems[0].model_name;
		}
	});

	$effect(() => {
		const modelName = selectedModel;
		if (!modelName) {
			selectedDetail = null;
			detailLoading = false;
			return;
		}

		const controller = new AbortController();
		const api = createApi(globalThis.fetch, controller.signal);
		selectedDetail = null;
		detailLoading = true;
		api
			.getSubmission(modelName)
			.then((payload) => {
				if (!controller.signal.aborted) selectedDetail = payload;
			})
			.catch(() => {
				if (!controller.signal.aborted) selectedDetail = null;
			})
			.finally(() => {
				if (!controller.signal.aborted) detailLoading = false;
			});

		return () => {
			controller.abort();
		};
	});

	// ----------------------------------------------------------------------- //
	// Header helpers
	// ----------------------------------------------------------------------- //

	function tabClass(tab: 'live' | 'calibration'): string {
		return `border-b-2 px-1 text-sm font-medium transition-colors ${activeTab === tab
			? 'border-foreground text-foreground'
			: 'border-transparent text-muted-foreground hover:text-foreground'}`;
	}

	function resetFilters(): void {
		targetFilter = featureFilter = recipeFilter = confidenceFilter = 'all';
	}

	// ----------------------------------------------------------------------- //
	// Calibration helpers
	// ----------------------------------------------------------------------- //

	const localMetricLabels: Record<LocalMetricKey, string> = {
		bmc200: 'Local BMC200',
		bmc: 'Local BMC',
		corr: 'Local CORR',
		mmc: 'Local MMC',
		fnc: 'Local FNC'
	};
	const liveMetricLabels: Record<LiveMetricKey, string> = {
		mmc20: 'Live MMC20',
		corr20: 'Live CORR20',
		mmc60: 'Live MMC60',
		corr60: 'Live CORR60'
	};

	function compareCalibrationRows(
		a: SubmissionCalibrationObservation,
		b: SubmissionCalibrationObservation
	): number {
		if (calibrationSort === 'live_since') {
			const timeA = dateTime(a.live_started_at);
			const timeB = dateTime(b.live_started_at);
			return timeB - timeA || compareScoredDesc(a, b) || a.model_name.localeCompare(b.model_name);
		}
		const rankA = typeof a.live_rank === 'number' ? a.live_rank : Number.POSITIVE_INFINITY;
		const rankB = typeof b.live_rank === 'number' ? b.live_rank : Number.POSITIVE_INFINITY;
		return rankA - rankB || compareScoredDesc(a, b) || a.model_name.localeCompare(b.model_name);
	}

	function compareScoredDesc(
		a: SubmissionCalibrationObservation,
		b: SubmissionCalibrationObservation
	): number {
		return Number(b.scored_round_count ?? 0) - Number(a.scored_round_count ?? 0);
	}

	function observationRounds(row: SubmissionCalibrationObservation): string {
		const first = row.first_round_number;
		const latest = row.latest_round_number;
		if (typeof first !== 'number' && typeof latest !== 'number') return DASH;
		if (first === latest || typeof first !== 'number') return formatText(latest);
		return `${first}-${latest}`;
	}

	function observationWindow(row: SubmissionCalibrationObservation): string {
		const first = formatShortDate(row.first_close_date ?? row.live_started_at);
		const latest = formatShortDate(row.latest_close_date ?? row.live_ended_at);
		if (first === DASH && latest === DASH) return 'window not recorded';
		if (latest === DASH || first === latest) return first;
		if (first === DASH) return latest;
		return `${first} -> ${latest}`;
	}

	function calibrationRowTone(row: SubmissionCalibrationObservation): string {
		if (row.confidence === 'resolved_signal' || row.confidence === 'stronger_signal') return 'border-l-emerald-400/80';
		if (row.has_live_score) return 'border-l-sky-400/70';
		return 'border-l-transparent';
	}

	function rankText(value: unknown): string {
		if (typeof value !== 'number' || Number.isNaN(value)) return DASH;
		return `#${value}`;
	}

	function deltaText(value: unknown): string {
		if (typeof value !== 'number' || Number.isNaN(value)) return DASH;
		if (value === 0) return '0';
		return value > 0 ? `+${value}` : String(value);
	}

	function confidenceText(value: unknown): string {
		if (typeof value !== 'string' || !value.trim()) return 'waiting';
		return value.replaceAll('_', ' ');
	}

	function confidenceForRow(row: SubmissionCalibrationObservation): string {
		return typeof row.confidence === 'string' && row.confidence ? row.confidence : 'waiting';
	}

	function rankForRow(row: SubmissionCalibrationObservation, key: 'local_rank' | 'live_rank' | 'rank_delta'): unknown {
		return row[key] ?? null;
	}

	function localMetricValue(row: SubmissionCalibrationObservation): number | null {
		const value =
			localMetric === 'bmc200'
				? row.local_bmc200_mean
				: localMetric === 'bmc'
					? row.local_bmc_mean
					: localMetric === 'corr'
						? row.local_corr_mean
						: localMetric === 'mmc'
							? row.local_mmc_mean
							: row.local_fnc_mean;
		return typeof value === 'number' && Number.isFinite(value) ? value : null;
	}

	function liveMetricValue(row: SubmissionCalibrationObservation): number | null {
		const value =
			liveMetric === 'mmc20'
				? row.live_mmc20
				: liveMetric === 'corr20'
					? row.live_corr20
					: liveMetric === 'mmc60'
						? row.live_mmc60
						: row.live_corr60;
		return typeof value === 'number' && Number.isFinite(value) ? value : null;
	}

	function buildChartPoints(rows: SubmissionCalibrationObservation[]): CalibrationPoint[] {
		return rows
			.map((row): CalibrationPoint | null => {
				const x = localMetricValue(row);
				const y = liveMetricValue(row);
				if (x === null || y === null) return null;
				return {
					id: `${row.model_name}:${row.upload_id ?? 'current'}:${row.scope}:${localMetric}:${liveMetric}`,
					modelName: row.model_name,
					detailLabel: `${row.scored_round_count ?? 0} scored rounds`,
					target: row.target,
					confidence: confidenceForRow(row),
					liveStartedAt: row.live_started_at,
					x,
					y
				};
			})
			.filter((point): point is CalibrationPoint => point !== null);
	}

	function buildChartStats(points: CalibrationPoint[]): { n: number; r: number | null; r2: number | null } {
		const n = points.length;
		if (n < 3) return { n, r: null, r2: null };
		const meanX = points.reduce((sum, point) => sum + point.x, 0) / n;
		const meanY = points.reduce((sum, point) => sum + point.y, 0) / n;
		const sxx = points.reduce((sum, point) => sum + (point.x - meanX) ** 2, 0);
		const syy = points.reduce((sum, point) => sum + (point.y - meanY) ** 2, 0);
		const sxy = points.reduce((sum, point) => sum + (point.x - meanX) * (point.y - meanY), 0);
		if (sxx === 0 || syy === 0) return { n, r: null, r2: null };
		const r = sxy / Math.sqrt(sxx * syy);
		return { n, r, r2: r * r };
	}
</script>

<svelte:head>
	<title>Submissions · Numereng</title>
</svelte:head>

<!-- ------------------------------------------------------------------------ -->
<!-- Markup                                                                    -->
<!-- ------------------------------------------------------------------------ -->

<div class="-mx-8 -mt-14 -mb-8 flex h-screen min-h-0 flex-col overflow-x-hidden overflow-y-auto md:-mt-8 xl:overflow-hidden">
	<header class="flex min-h-[68px] shrink-0 flex-wrap items-center justify-between gap-x-6 border-b border-white/10 px-5 pt-12 md:pt-0">
		<h1 class="py-4 text-xl font-semibold tracking-tight text-foreground">Submissions</h1>
		{#if submissions.items.length > 0}
			<nav class="flex min-h-12 items-stretch gap-5 self-stretch" aria-label="Submission views">
				<button type="button" class={tabClass('live')} aria-pressed={activeTab === 'live'} onclick={() => (activeTab = 'live')}>Live Scores</button>
				<button type="button" class={tabClass('calibration')} aria-pressed={activeTab === 'calibration'} onclick={() => (activeTab = 'calibration')}>
					Calibration
				</button>
			</nav>
		{/if}
	</header>

	{#if submissions.items.length === 0}
		<div class="px-8 pb-8 xl:min-h-0 xl:flex-1">
			<AccentCard paddingClass="px-5 py-5" roundedClass="rounded-lg">
				<div class="flex flex-col gap-2">
					<p class="text-sm font-medium text-foreground">No submission snapshots found.</p>
					<p class="text-sm text-muted-foreground">
						Expected local folders under <code class="font-mono text-foreground">{submissions.root}</code>.
					</p>
					<p class="text-sm text-muted-foreground">
						Populate them with <code class="font-mono text-foreground">uv run numereng submissions refresh</code>, then
						<code class="font-mono text-foreground">uv run numereng submissions calibration update</code>.
					</p>
				</div>
			</AccentCard>
		</div>
	{:else if activeTab === 'live'}
		<div
			class="grid grid-cols-1 xl:min-h-0 xl:flex-1 xl:grid-cols-[minmax(0,1fr)_minmax(460px,0.92fr)] xl:overflow-hidden"
		>
			<SubmissionModelTable
				items={sortedItems}
				selected={selectedModel}
				sortKey={submissionSort}
				onSelect={(modelName) => (selectedModel = modelName)}
				onSortChange={(next) => (submissionSort = next)}
			/>
			<SubmissionDetailPanel item={selectedItem} detail={selectedDetail} loading={detailLoading} />
		</div>
	{:else}
		<div class="flex flex-col xl:min-h-0 xl:flex-1 xl:overflow-y-auto">
			<section class="shrink-0 bg-[#111115]">
				<div class="border-b border-white/10 bg-card px-5 py-4">
					<div class="calibration-toolbar">
						<div class="min-w-0">
							<h2 class="text-base font-semibold text-foreground">Local vs live</h2>
							<p class="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
								<span class="tabular-nums">{chartStats.n} usable points</span>
								{#if chartStats.r !== null}
									<span class="tabular-nums">r = {formatNumber(chartStats.r, 3)}</span>
									<span class="tabular-nums">R² = {formatNumber(chartStats.r2, 3)}</span>
								{:else}
									<span>Not enough points for regression</span>
								{/if}
							</p>
						</div>
						<div class="calibration-primary">
							<label class="calibration-field">
								Scope
								<select bind:value={calibrationScope} class="calibration-select">
									<option value="all_scored">all scored</option>
									<option value="resolved_only">resolved only</option>
								</select>
							</label>
							<label class="calibration-field">
								Local metric
								<select bind:value={localMetric} class="calibration-select">
									<option value="bmc200">Local BMC200</option>
									<option value="bmc">Local BMC</option>
									<option value="corr">Local CORR</option>
									<option value="mmc">Local MMC</option>
									<option value="fnc">Local FNC</option>
								</select>
							</label>
							<label class="calibration-field">
								Live metric
								<select bind:value={liveMetric} class="calibration-select">
									<option value="mmc20">Live MMC20</option>
									<option value="corr20">Live CORR20</option>
									<option value="mmc60">Live MMC60</option>
									<option value="corr60">Live CORR60</option>
								</select>
							</label>
							<button
								type="button"
								class="flex h-9 items-center justify-center gap-2 self-end rounded-md border border-white/10 px-3 text-xs text-muted-foreground transition-colors hover:bg-white/5 hover:text-foreground"
								aria-expanded={filtersOpen}
								aria-label={activeFilterCount > 0 ? `Filters, ${activeFilterCount} active` : 'Filters'}
								aria-controls="calibration-filters"
								onclick={() => (filtersOpen = !filtersOpen)}
							>
								Filters{#if activeFilterCount > 0}<span class="text-foreground tabular-nums">{activeFilterCount}</span>{/if}
								<svg class="h-3 w-3 transition-transform {filtersOpen ? 'rotate-180' : ''}" viewBox="0 0 16 16" fill="none" stroke="currentColor" aria-hidden="true"><path d="m4 6 4 4 4-4" stroke-width="1.5" /></svg>
							</button>
						</div>
					</div>
					{#if filtersOpen}
						<div id="calibration-filters" class="mt-4 flex flex-wrap items-end gap-3 border-t border-white/8 pt-4">
							<div class="grid min-w-0 flex-1 grid-cols-2 gap-3 md:grid-cols-4">
								<label class="calibration-field">
									Target
									<select bind:value={targetFilter} class="calibration-select">
										<option value="all">all</option>
										<option value="ender20">ender20</option>
										<option value="ender60">ender60</option>
										<option value="cyrusd20">cyrusd20</option>
										<option value="cyrusd60">cyrusd60</option>
										<option value="cross_scope">cross_scope</option>
									</select>
								</label>
								<label class="calibration-field">
									Feature
									<select bind:value={featureFilter} class="calibration-select">
										<option value="all">all</option>
										<option value="small">small</option>
										<option value="medium">medium</option>
										<option value="deep">deep</option>
										<option value="blend">blend</option>
									</select>
								</label>
								<label class="calibration-field">
									Recipe
									<select bind:value={recipeFilter} class="calibration-select">
										<option value="all">all</option>
										<option value="moderate_lgbm">moderate_lgbm</option>
										<option value="standard_large_lgbm">standard_large_lgbm</option>
										<option value="cross_scope">cross_scope</option>
									</select>
								</label>
								<label class="calibration-field">
									Confidence
									<select bind:value={confidenceFilter} class="calibration-select">
										<option value="all">all</option>
										<option value="waiting">waiting</option>
										<option value="early">early</option>
										<option value="usable_estimate">usable_estimate</option>
										<option value="resolved_signal">resolved_signal</option>
										<option value="stronger_signal">stronger_signal</option>
									</select>
								</label>
							</div>
							{#if activeFilterCount > 0}
								<button type="button" class="h-9 px-1 text-xs text-muted-foreground hover:text-foreground" onclick={resetFilters}>Reset filters</button>
							{/if}
						</div>
					{/if}
				</div>

				<div class="px-5 py-4">
					<LocalLiveCalibrationChart
						points={chartPoints}
						xLabel={localMetricLabels[localMetric]}
						yLabel={liveMetricLabels[liveMetric]}
					/>
				</div>
			</section>

			<section class="bg-[#111115]">
				<div class="flex flex-wrap items-center justify-between gap-3 border-y border-white/10 bg-card px-5 py-3">
					<h2 class="text-base font-semibold text-foreground">Calibration Observations <span class="ml-1.5 text-sm font-normal tabular-nums text-muted-foreground">{filteredCalibrationItems.length}</span></h2>
					<label class="flex items-center gap-2 text-xs text-muted-foreground">
						Sort
						<select bind:value={calibrationSort} class="calibration-select" style:width="8rem">
							<option value="live_rank">live rank</option>
							<option value="live_since">live since</option>
						</select>
					</label>
				</div>
				<div class="overflow-x-auto">
					<table class="min-w-full text-left text-sm">
						<thead
							class="sticky top-0 z-10 bg-card text-[11px] uppercase tracking-[0.16em] text-muted-foreground shadow-[inset_0_-1px_0_rgba(255,255,255,0.08)]"
						>
								<tr>
									<th class="px-5 py-3 font-medium">Model</th>
									<th class="px-4 py-3 font-medium">Upload / Window</th>
									<th class="px-4 py-3 text-right font-medium">Rounds</th>
									<th class="px-4 py-3 font-medium">Feature</th>
									<th class="px-4 py-3 font-medium">Target</th>
									<th class="px-4 py-3 font-medium">Recipe</th>
									<th class="px-4 py-3 text-right font-medium">Local BMC200</th>
									<th class="px-4 py-3 text-right font-medium">Local CORR</th>
									<th class="px-4 py-3 text-right font-medium">Live MMC20</th>
								<th class="px-4 py-3 text-right font-medium">Live CORR20</th>
								<th class="px-4 py-3 text-right font-medium">Local Rank</th>
								<th class="px-4 py-3 text-right font-medium">Live Rank</th>
								<th class="px-4 py-3 text-right font-medium">Delta</th>
								<th class="px-4 py-3 font-medium">Confidence</th>
							</tr>
							</thead>
							<tbody class="divide-y divide-white/6">
								{#each filteredCalibrationItems as row (`${row.model_name}:${row.upload_id ?? 'current'}:${row.scope}`)}
									<tr class="border-l-2 {calibrationRowTone(row)}">
										<td class="px-5 py-3">
											<div class="font-mono text-sm font-semibold text-foreground">{row.model_name}</div>
											<div class="mt-1 text-xs text-muted-foreground">
												{formatText(row.package_id ?? row.local_metric_source)}
											</div>
										</td>
										<td class="px-4 py-3">
											<div class="font-mono text-foreground">{formatText(row.upload_id)}</div>
											<div class="mt-0.5 text-xs text-muted-foreground">{observationWindow(row)}</div>
										</td>
										<td class="px-4 py-3 text-right font-mono text-foreground">
											<div>{formatText(row.scored_round_count)}</div>
											<div class="mt-0.5 text-xs text-muted-foreground">{observationRounds(row)}</div>
										</td>
										<td class="px-4 py-3 text-muted-foreground">{formatText(row.feature_scope)}</td>
										<td class="px-4 py-3 text-muted-foreground">{formatText(row.target)}</td>
										<td class="px-4 py-3 text-muted-foreground">{formatText(row.recipe)}</td>
										<td class="px-4 py-3 text-right font-mono text-foreground">
											{formatNumber(row.local_bmc200_mean)}
										</td>
									<td class="px-4 py-3 text-right font-mono text-foreground">
										{formatNumber(row.local_corr_mean)}
									</td>
									<td class="px-4 py-3 text-right font-mono text-foreground">
										{formatNumber(row.live_mmc20)}
									</td>
									<td class="px-4 py-3 text-right font-mono text-foreground">
										{formatNumber(row.live_corr20)}
									</td>
									<td class="px-4 py-3 text-right font-mono text-foreground">
										{rankText(rankForRow(row, 'local_rank'))}
									</td>
									<td class="px-4 py-3 text-right font-mono text-foreground">
										{rankText(rankForRow(row, 'live_rank'))}
									</td>
									<td class="px-4 py-3 text-right font-mono text-foreground">
										{deltaText(rankForRow(row, 'rank_delta'))}
									</td>
									<td class="px-4 py-3 text-muted-foreground">
										{confidenceText(confidenceForRow(row))}
									</td>
								</tr>
							{/each}
							{#if filteredCalibrationItems.length === 0}
								<tr>
									<td class="px-5 py-6 text-sm text-muted-foreground" colspan="14">
										No calibration observations match the current filters.
									</td>
								</tr>
							{/if}
						</tbody>
					</table>
				</div>
			</section>
		</div>
	{/if}
</div>

<style>
	/* --------------------------------------------------------------------------- */
	/* Calibration controls */
	/* --------------------------------------------------------------------------- */
	.calibration-toolbar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: 1rem 2rem;
	}
	.calibration-primary {
		display: grid;
		grid-template-columns: repeat(3, minmax(120px, 160px)) auto;
		gap: 0.75rem;
	}
	.calibration-field {
		display: flex;
		min-width: 0;
		flex-direction: column;
		gap: 0.375rem;
		font-size: 0.6875rem;
		color: var(--color-muted-foreground);
	}
	.calibration-select {
		width: 100%;
		min-width: 0;
		height: 2.25rem;
		border: 1px solid rgb(255 255 255 / 0.1);
		border-radius: 0.375rem;
		background: var(--color-background);
		padding: 0 0.625rem;
		font-size: 0.75rem;
		color: var(--color-foreground);
	}
	@media (max-width: 639px) {
		.calibration-primary {
			width: 100%;
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}
</style>
