<!--
	Submissions page: live-round snapshots for submitted Numerai models plus the
	local-vs-live calibration view.

	USAGE:
		route `/submissions`; data comes from `+page.ts` (`/api/submissions`,
		`/api/submissions/calibration`) and per-model detail fetches.

	Read-only surface: nothing here mutates the store or calls Numerai.
-->
<script lang="ts">
	import { invalidateAll } from '$app/navigation';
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
	import SubmissionPortfolio from '$lib/components/submissions/SubmissionPortfolio.svelte';
	import SubmissionScoreHistory from '$lib/components/submissions/SubmissionScoreHistory.svelte';
	import {
		DASH,
		dateTime,
		formatNumber,
		formatShortDate,
		formatText,
		signToneClass,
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
			submissionsError?: string | null;
			calibrationError?: string | null;
		};
	} = $props();

	const routeSubmissions = () => data.submissions;
	const routeCalibration = () => data.calibration;
	let submissions = $state<SubmissionListResponse>(routeSubmissions());
	let calibration = $state<SubmissionCalibrationResponse>(routeCalibration());
	let selectedModel = $state<string | null>(null);
	let selectedDetail = $state<SubmissionDetail | null>(null);
	let detailLoading = $state(false);
	let detailError = $state<string | null>(null);
	let detailRetry = $state(0);
	let activeTab = $state<'live' | 'history' | 'payouts' | 'portfolio' | 'calibration'>('live');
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
		void detailRetry;
		detailError = null;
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
				if (!controller.signal.aborted) detailError = 'Live-round snapshot could not be loaded.';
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

	function tabClass(tab: 'live' | 'history' | 'payouts' | 'portfolio' | 'calibration'): string {
		return `pill-tab pill-tab-sm ${activeTab === tab ? 'pill-tab-active' : 'text-muted-foreground hover:text-foreground'}`;
	}

	function filterOptions(key: 'target' | 'feature_scope' | 'recipe' | 'confidence'): string[] {
		// Keep established choices available for empty snapshots, while including new recipes.
		const standard = {
			target: ['ender20', 'ender60', 'cyrusd20', 'cyrusd60', 'cross_scope'],
			feature_scope: ['small', 'medium', 'deep', 'blend'],
			recipe: ['moderate_lgbm', 'standard_large_lgbm', 'cross_scope'],
			confidence: ['waiting', 'early', 'usable_estimate', 'resolved_signal', 'stronger_signal']
		};
		const recorded = (calibration.observations ?? []).map(row => row[key]).filter((value): value is string => typeof value === 'string' && value.length > 0);
		return [...new Set([...standard[key], ...recorded])].sort();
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
		return `${first} → ${latest}`;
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

	function labelText(value: unknown): string {
		return formatText(value).replaceAll('_', ' ');
	}

	function deltaToneClass(value: unknown): string {
		if (typeof value !== 'number' || Number.isNaN(value)) return 'text-muted-foreground';
		if (value === 0) return 'text-muted-foreground';
		return Math.abs(value) >= 5 ? 'text-amber-300' : 'text-foreground';
	}

	function confidenceBadgeClass(value: string): string {
		if (value === 'resolved_signal' || value === 'stronger_signal') return 'bg-emerald-400/12 text-emerald-300';
		if (value === 'usable_estimate') return 'bg-sky-400/12 text-sky-300';
		return 'bg-white/[0.06] text-muted-foreground';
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
	<header class="sticky top-0 z-30 flex min-h-[68px] shrink-0 flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b border-white/10 bg-background px-5 pt-12 pb-3 md:py-3">
		<div class="flex min-w-0 items-baseline gap-3">
			<h1 class="text-xl font-semibold tracking-tight text-foreground">Submissions</h1>
			{#if submissions.items.length > 0}
				<span class="text-xs tabular-nums text-muted-foreground">{submissions.items.length} {submissions.items.length === 1 ? 'model' : 'models'} · read-only snapshots</span>
			{/if}
		</div>
		{#if submissions.items.length > 0}
			<nav class="pill-tabs max-w-full overflow-x-auto" aria-label="Submission views">
				<button type="button" class={tabClass('live')} aria-pressed={activeTab === 'live'} onclick={() => (activeTab = 'live')}>Live Scores</button>
				<button type="button" class={tabClass('history')} aria-pressed={activeTab === 'history'} onclick={() => (activeTab = 'history')}>Score History</button>
				<button type="button" class={tabClass('portfolio')} aria-pressed={activeTab === 'portfolio'} onclick={() => (activeTab = 'portfolio')}>Portfolio</button>
				<button type="button" class={tabClass('payouts')} aria-pressed={activeTab === 'payouts'} onclick={() => (activeTab = 'payouts')}>Payouts</button>
				<button type="button" class={tabClass('calibration')} aria-pressed={activeTab === 'calibration'} onclick={() => (activeTab = 'calibration')}>
					Calibration
				</button>
			</nav>
		{/if}
	</header>

	{#if data.submissionsError}
		<p role="alert" class="px-5 py-5 text-sm text-red-300">{data.submissionsError} <button class="underline underline-offset-2" onclick={() => invalidateAll()}>Retry</button></p>
	{:else if submissions.items.length === 0}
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
			<SubmissionDetailPanel item={selectedItem} detail={selectedDetail} loading={detailLoading} error={detailError} onRetry={() => detailRetry++} />
		</div>
	{:else if activeTab === 'portfolio'}
		<div class="flex flex-col xl:min-h-0 xl:flex-1 xl:overflow-y-auto">
			<SubmissionPortfolio items={submissions?.items ?? []} />
		</div>
	{:else if activeTab === 'payouts'}
		<SubmissionScoreHistory items={submissions?.items ?? []} view="payouts" />
	{:else if activeTab === 'history'}
		<SubmissionScoreHistory items={submissions.items} />
	{:else if data.calibrationError}
		<p role="alert" class="px-5 py-5 text-sm text-red-300">{data.calibrationError} <button class="underline underline-offset-2" onclick={() => invalidateAll()}>Retry</button></p>
	{:else}
		<div class="flex flex-col xl:min-h-0 xl:flex-1 xl:overflow-y-auto">
			<section class="shrink-0 bg-[#111115]">
				<div class="border-b border-white/10 bg-card px-5 py-4">
					<div class="calibration-toolbar">
						<div class="min-w-0">
							<h2 class="text-base font-semibold text-foreground">Local vs live</h2>
							<p class="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1.5 text-xs text-muted-foreground">
								<span class="stat-badge" title="{chartStats.n} of {filteredCalibrationItems.length} observations with both metrics"><span class="text-muted-foreground">N</span>{chartStats.n} of {filteredCalibrationItems.length}</span>
								<span class="mr-1">with both metrics</span>
								{#if chartStats.r !== null}
									<span class="stat-badge"><span class="text-muted-foreground">r</span>{formatNumber(chartStats.r, 3)}</span>
									<span class="stat-badge"><span class="text-muted-foreground">R²</span>{formatNumber(chartStats.r2, 3)}</span>
								{:else}
									<span>{chartStats.n < 3 ? 'At least 3 paired observations needed for regression' : 'Regression unavailable for constant values'}</span>
								{/if}
							</p>
							<p class="mt-2 max-w-2xl text-xs text-muted-foreground">
								Local values are package validation diagnostics and may include training data.
								They are not held-out research scores or forecasts of live returns.
							</p>
						</div>
						<div class="calibration-primary">
							<label class="control-label">
								Scope
								<select bind:value={calibrationScope} class="control-select w-full">
									<option value="all_scored">all scored</option>
									<option value="resolved_only">resolved only</option>
								</select>
							</label>
							<label class="control-label">
								Local metric
								<select bind:value={localMetric} class="control-select w-full">
									<option value="bmc200">Local BMC200</option>
									<option value="bmc">Local BMC</option>
									<option value="corr">Local CORR</option>
									<option value="mmc">Local MMC</option>
									<option value="fnc">Local FNC</option>
								</select>
							</label>
							<label class="control-label">
								Live metric
								<select bind:value={liveMetric} class="control-select w-full">
									<option value="mmc20">Live MMC20</option>
									<option value="corr20">Live CORR20</option>
									<option value="mmc60">Live MMC60</option>
									<option value="corr60">Live CORR60</option>
								</select>
							</label>
							<button
								type="button"
								class="control-button self-end {filtersOpen || activeFilterCount > 0 ? 'border-white/20 text-foreground' : ''}"
								aria-expanded={filtersOpen}
								aria-label={activeFilterCount > 0 ? `Filters, ${activeFilterCount} active` : 'Filters'}
								aria-controls="calibration-filters"
								onclick={() => (filtersOpen = !filtersOpen)}
							>
								Filters{#if activeFilterCount > 0}<span class="rounded bg-white/10 px-1.5 text-[10px] leading-4 text-foreground tabular-nums">{activeFilterCount}</span>{/if}
								<svg class="h-3 w-3 transition-transform {filtersOpen ? 'rotate-180' : ''}" viewBox="0 0 16 16" fill="none" stroke="currentColor" aria-hidden="true"><path d="m4 6 4 4 4-4" stroke-width="1.5" /></svg>
							</button>
						</div>
					</div>
					{#if filtersOpen}
						<div id="calibration-filters" class="mt-4 flex flex-wrap items-end gap-3 border-t border-white/8 pt-4">
							<div class="grid min-w-0 flex-1 grid-cols-2 gap-3 md:grid-cols-4">
								<label class="control-label">
									Target
									<select bind:value={targetFilter} class="control-select w-full">
										<option value="all">all</option>
										{#each filterOptions('target') as value}<option {value}>{value.replaceAll('_', ' ')}</option>{/each}
									</select>
								</label>
								<label class="control-label">
									Feature
									<select bind:value={featureFilter} class="control-select w-full">
										<option value="all">all</option>
										{#each filterOptions('feature_scope') as value}<option {value}>{value.replaceAll('_', ' ')}</option>{/each}
									</select>
								</label>
								<label class="control-label">
									Recipe
									<select bind:value={recipeFilter} class="control-select w-full">
										<option value="all">all</option>
										{#each filterOptions('recipe') as value}<option {value}>{value.replaceAll('_', ' ')}</option>{/each}
									</select>
								</label>
								<label class="control-label">
									Confidence
									<select bind:value={confidenceFilter} class="control-select w-full">
										<option value="all">all</option>
										{#each filterOptions('confidence') as value}<option {value}>{value.replaceAll('_', ' ')}</option>{/each}
									</select>
								</label>
							</div>
							{#if activeFilterCount > 0}
								<button type="button" class="h-8 px-1 text-xs text-muted-foreground underline-offset-2 hover:text-foreground hover:underline" onclick={resetFilters}>Reset filters</button>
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
						<select bind:value={calibrationSort} class="control-select w-full" style:width="8rem">
							<option value="live_rank">live rank</option>
							<option value="live_since">live since</option>
						</select>
					</label>
				</div>
				<div class="overflow-x-auto">
					<table class="min-w-full text-left text-sm">
						<thead
							class="sticky top-0 z-10 bg-card align-bottom text-[10.5px] leading-tight uppercase tracking-[0.08em] text-muted-foreground shadow-[inset_0_-1px_0_rgba(255,255,255,0.08)]"
						>
							<tr>
								<th class="sticky left-0 z-20 border-r border-white/8 bg-card py-3 pr-4 pl-5 font-medium">Model</th>
								<th class="px-2.5 py-3 font-medium whitespace-nowrap">Upload / Window</th>
								<th class="px-2.5 py-3 text-right font-medium">Rounds</th>
								<th class="px-2.5 py-3 font-medium">Feature</th>
								<th class="px-2.5 py-3 font-medium">Target</th>
								<th class="px-2.5 py-3 font-medium">Recipe</th>
								<th class="px-2.5 py-3 text-right font-medium">Local BMC200</th>
								<th class="px-2.5 py-3 text-right font-medium">Local CORR</th>
								<th class="px-2.5 py-3 text-right font-medium">Live MMC20</th>
								<th class="px-2.5 py-3 text-right font-medium">Live CORR20</th>
								<th class="px-2.5 py-3 text-right font-medium" title="Saved rank by Local BMC200, independent of chart metric">BMC200 Rank</th>
								<th class="px-2.5 py-3 text-right font-medium" title="Saved rank by Live MMC20, independent of chart metric">MMC20 Rank</th>
								<th class="px-2.5 py-3 text-right font-medium">Delta</th>
								<th class="py-3 pr-5 pl-3 font-medium">Confidence</th>
							</tr>
						</thead>
						<tbody class="divide-y divide-white/6">
							{#each filteredCalibrationItems as row (`${row.model_name}:${row.upload_id ?? 'current'}:${row.scope}`)}
								<tr class="group transition-colors hover:bg-white/[0.025]">
									<td class="sticky left-0 z-[5] max-w-[9rem] border-r sm:max-w-[12rem] border-l-2 border-r-white/8 bg-[#111115] py-3 pr-4 pl-5 transition-colors group-hover:bg-[#16161a] {calibrationRowTone(row)}">
										<div class="font-mono text-sm font-semibold text-foreground">{row.model_name}</div>
										<div class="mt-1 truncate text-xs text-muted-foreground" title={formatText(row.package_id ?? row.local_metric_source)}>
											{formatText(row.package_id ?? row.local_metric_source)}
										</div>
										{#if !row.local_metric_source}
											<div class="mt-1 text-xs text-amber-300">Local validation metrics unavailable</div>
										{/if}
									</td>
									<td class="px-2.5 py-3">
										<div class="max-w-[7.5rem] truncate font-mono text-xs text-foreground" title={formatText(row.upload_id)}>{formatText(row.upload_id)}</div>
										<div class="mt-0.5 text-xs whitespace-nowrap text-muted-foreground">{observationWindow(row)}</div>
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums text-foreground">
										<div>{formatText(row.scored_round_count)}</div>
										<div class="mt-0.5 text-xs whitespace-nowrap text-muted-foreground">{observationRounds(row)}</div>
									</td>
									<td class="px-2.5 py-3 whitespace-nowrap text-muted-foreground">{labelText(row.feature_scope)}</td>
									<td class="px-2.5 py-3 whitespace-nowrap text-muted-foreground">{labelText(row.target)}</td>
									<td class="px-2.5 py-3 text-muted-foreground">
										<div class="max-w-[9.5rem] truncate" title={formatText(row.recipe)}>{labelText(row.recipe)}</div>
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums text-foreground">
										{formatNumber(row.local_bmc200_mean)}
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums text-foreground">
										{formatNumber(row.local_corr_mean)}
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums {signToneClass(row.live_mmc20)}">
										{formatNumber(row.live_mmc20)}
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums {signToneClass(row.live_corr20)}">
										{formatNumber(row.live_corr20)}
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums text-foreground">
										{rankText(rankForRow(row, 'local_rank'))}
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums text-foreground">
										{rankText(rankForRow(row, 'live_rank'))}
									</td>
									<td class="px-2.5 py-3 text-right font-mono tabular-nums {deltaToneClass(rankForRow(row, 'rank_delta'))}">
										{deltaText(rankForRow(row, 'rank_delta'))}
									</td>
									<td class="py-3 pr-5 pl-3">
										<span class="rounded px-1.5 py-0.5 text-[11px] whitespace-nowrap {confidenceBadgeClass(confidenceForRow(row))}">{confidenceText(confidenceForRow(row))}</span>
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
	@media (max-width: 639px) {
		.calibration-primary {
			width: 100%;
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}
</style>
