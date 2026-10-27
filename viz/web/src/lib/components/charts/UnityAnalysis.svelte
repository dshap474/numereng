<!-- Unity contribution, performance and stability analysis. USAGE: <UnityAnalysis {runs} {source} /> -->
<script lang="ts">
	import { LineChart } from 'layerchart';
	import { scaleTime } from 'd3-scale';
	import { api, type ExperimentRun, type ScoringDashboard } from '$lib/api/client';
	import type { SourceContext } from '$lib/source';
	import { metricNumber } from '$lib/metrics/canonical';
	import MetricComparisonChart from './MetricComparisonChart.svelte';

	// --------------------------------------------------------------------------- //
	// Experiment runs and cancellable persisted-series reads
	// --------------------------------------------------------------------------- //
	let { runs, source }: { runs: ExperimentRun[]; source: SourceContext } = $props();
	const nbmc = 'neutral_benchmark_contribution';
	const colors = ['#8bb9ff', '#e4b374', '#b2d4a3', '#c6abf0', '#ed9cae'];
	const tabs = ['Contribution', 'Performance', 'Stability'] as const;
	const diagnosticViews = ['Payout components', 'Target analysis'] as const;
	let diagnosticsOpen = $state(false);
	let diagnosticView = $state<(typeof diagnosticViews)[number]>('Payout components');
	let tab = $state<(typeof tabs)[number]>('Contribution');
	let windowMode = $state<'full' | 'last200'>('last200');
	let performanceMode = $state<'cumulative' | 'rolling'>('cumulative');
	let performanceMetric = $state(nbmc);
	const infoId = $props.id();
	let dashboards = $state<Record<string, ScoringDashboard>>({});
	let errors = $state<string[]>([]);
	let loading = $state(false);
	let target = $state('target_jupiter_60');
	let unityRuns = $derived(runs.filter((run) => run.scoring_contract === 'classic-unity-v1' ||
		(!run.scoring_contract && metricNumber(run.metrics, 'ncorr_mean') != null))
		.toSorted((a, b) => (metricNumber(b.metrics, `${nbmc}_last_200_dates_mean`) ?? -Infinity) -
			(metricNumber(a.metrics, `${nbmc}_last_200_dates_mean`) ?? -Infinity)));
	let targets = $derived([...new Set(unityRuns.map((run) => run.target_train ?? run.target_col ?? 'target_jupiter_60'))]);
	let performanceRuns = $derived(unityRuns.filter((run) => metricNumber(run.metrics, `${performanceMetric}_mean`) != null));
	let suffix = $derived(windowMode === 'last200' ? '_last_200_dates' : '');

	$effect(() => {
		if (tab !== 'Performance') return;
		const ids = performanceRuns.map((run) => run.run_id);
		const context = source;
		const controller = new AbortController();
		loading = ids.length > 0;
		errors = [];
		void Promise.allSettled(ids.map(async (id) => ({
			id, dashboard: await api.getRunScoringDashboard(id, controller.signal, context)
		}))).then((results) => {
			if (controller.signal.aborted) return;
			const loaded: Record<string, ScoringDashboard> = {};
			const failed: string[] = [];
			results.forEach((result, index) => {
				if (result.status === 'fulfilled' && result.value.dashboard) loaded[result.value.id] = result.value.dashboard;
				else failed.push(ids[index]);
			});
			dashboards = loaded;
			errors = failed;
			loading = false;
		});
		return () => controller.abort();
	});

	function name(run: ExperimentRun): string {
		return `${run.run_name ?? run.run_id}${run.seed != null ? ` · seed ${run.seed}` : ''}`;
	}
	function series(run: ExperimentRun, metric: string) {
		const rows = (dashboards[run.run_id]?.series ?? []).filter((row) => row.metric_key === metric &&
			row.series_type === 'per_era' && typeof row.value === 'number' && Number.isFinite(row.value))
			.map((row) => ({ date: String(row.era), value: row.value as number }))
			.toSorted((a, b) => a.date.localeCompare(b.date));
		return windowMode === 'last200' ? (rows.length >= 200 ? rows.slice(-200) : []) : rows;
	}

	// --------------------------------------------------------------------------- //
	// Explicit metric coordinates and dated performance curves
	// --------------------------------------------------------------------------- //
	function pointsFor(view: (typeof tabs)[number] | (typeof diagnosticViews)[number]) {
		const targetSuffix = target === 'target_jupiter_60' ? '' : `_${target.replace(/^target_/, '').replaceAll('_', '')}`;
		const xKey = view === 'Stability' ? `${nbmc}${suffix}_mean` :
			`ncorr${view === 'Target analysis' ? targetSuffix : ''}${suffix}_mean`;
		const yKey = view === 'Stability' ? `${nbmc}${suffix}_sharpe` :
			`${view === 'Payout components' ? 'nmmc' : nbmc}${view === 'Target analysis' ? targetSuffix : ''}${suffix}_mean`;
		return unityRuns.filter((run) => view !== 'Target analysis' || (run.target_train ?? run.target_col) === target)
			.map((run) => ({ id: run.run_id, name: name(run), model_type: run.model_type ?? 'Unknown',
				target: view === 'Target analysis' ? target : 'target_jupiter_60',
				x: metricNumber(run.metrics, xKey), y: metricNumber(run.metrics, yKey),
				is_champion: run.is_champion, source_type: 'run' as const }));
	}
	let points = $derived(pointsFor(tab));
	let diagnosticPoints = $derived(pointsFor(diagnosticView));
	let scoredDiagnosticPoints = $derived(diagnosticPoints.filter((point) => point.x != null && point.y != null));
	let chartData = $derived.by(() => {
		const dated = new Map<string, Record<string, Date | number | null>>();
		for (const run of performanceRuns) {
			const values = series(run, performanceMetric);
			let cumulative = 0;
			let rolling = 0;
			values.forEach((row, index) => {
				cumulative += row.value;
				rolling += row.value - (index >= 52 ? values[index - 52].value : 0);
				const item = dated.get(row.date) ?? { date: new Date(`${row.date.slice(0, 10)}T00:00:00Z`),
					...Object.fromEntries(performanceRuns.map((seriesRun) => [seriesRun.run_id, null])) };
				item[run.run_id] = performanceMode === 'cumulative' ? cumulative : (index >= 51 ? rolling / 52 : null);
				dated.set(row.date, item);
			});
		}
		return [...dated.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([, row]) => row);
	});
	let chartSeries = $derived(performanceRuns.map((run, index) => ({ key: run.run_id, label: name(run), value: run.run_id, color: index < colors.length ? colors[index] : `hsl(${(index * 137.508) % 360} 60% 68%)` })));
</script>

<div class="bg-card border border-border rounded-lg h-full min-h-0 flex flex-col overflow-auto" aria-label="Unity analysis">
	<div class="border-b border-border px-5 pt-3 pb-3 flex flex-wrap gap-3 items-center justify-between">
		<div class="pill-tabs flex-wrap" aria-label="Unity chart view">
			{#each tabs as label}
				<button type="button" class={`pill-tab pill-tab-sm ${tab === label ? 'pill-tab-active' : ''}`} onclick={() => tab = label}>{label}</button>
			{/each}
		</div>
		<div class="ml-auto flex items-center gap-3">
			<div class="flex rounded-md border border-border overflow-hidden text-xs" aria-label="Scoring window">
				{#each [['last200', 'Last 200 dates'], ['full', 'Full history']] as [value, label]}
					<button type="button" aria-pressed={windowMode === value} class="px-2 py-1 {windowMode === value ? 'bg-primary text-primary-foreground' : 'text-muted-foreground'}" onclick={() => windowMode = value as typeof windowMode}>{label}</button>
				{/each}
			</div>
			<button type="button" popovertarget={infoId} aria-label="About these charts" title="About these charts" class="h-7 w-7 shrink-0 rounded-full text-muted-foreground hover:text-foreground hover:bg-muted focus-visible:outline-2 focus-visible:outline-primary flex items-center justify-center">
				<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="12" cy="12" r="9" /><path d="M12 11v6" /><circle cx="12" cy="7.5" r=".8" fill="currentColor" stroke="none" /></svg>
			</button>
		</div>
	</div>
	<div class="p-5 flex-1 min-h-0 flex flex-col gap-4">
		{#if tab === 'Performance'}
			<div class="flex flex-wrap gap-4 text-xs">
				<label>Metric <select bind:value={performanceMetric} class="ml-2 bg-muted rounded p-1"><option value={nbmc}>Local NBMC</option><option value="ncorr">NCORR</option></select></label>
				<label>Curve <select bind:value={performanceMode} class="ml-2 bg-muted rounded p-1"><option value="cumulative">Cumulative sum</option><option value="rolling">Rolling 52-date mean</option></select></label>
			</div>
			{#if errors.length}<p role="status" class="text-xs text-negative">Could not load date scores for {errors.length} runs. Reopen Performance to retry.</p>{/if}
			<div class="flex-1 min-h-[320px]" aria-label="Unity performance chart">
				{#if loading}<p class="text-sm text-muted-foreground">Loading saved date scores…</p>
				{:else if chartData.length}
					<LineChart data={chartData} x="date" xScale={scaleTime()} series={chartSeries} axis grid padding={{ left: 62, bottom: 40, top: 12, right: 16 }} props={{ xAxis: { ticks: 5, format: (value: Date) => value.toISOString().slice(0, 7), tickLabelProps: { fontSize: 11 } }, yAxis: { ticks: 5, tickLabelProps: { fontSize: 11 } } }} />
				{:else}<p class="text-sm text-muted-foreground">No scored date series available for this window.</p>{/if}
			</div>
		{:else}
			<MetricComparisonChart {points} xLabel={tab === 'Stability' ? 'Local NBMC mean' : 'NCORR mean'} yLabel={tab === 'Stability' ? 'Local NBMC Sharpe' : windowMode === 'last200' ? 'Local NBMC200' : 'Local NBMC mean'} chartLabel={`Unity ${tab.toLowerCase()} chart`} class="flex-1 min-h-[320px]" />
		{/if}
	</div>
</div>

<div id={infoId} popover="auto" aria-label="Chart guide" class="chart-guide rounded-lg border border-border bg-card text-foreground p-5 shadow-xl">
	<div class="flex items-center justify-between gap-4 mb-4">
		<h2 class="text-sm font-semibold">About these charts</h2>
		<button type="button" popovertarget={infoId} popovertargetaction="hide" aria-label="Close chart guide" class="rounded p-1 text-muted-foreground hover:text-foreground focus-visible:outline-2 focus-visible:outline-primary">✕</button>
	</div>
	<div class="space-y-4 text-sm text-muted-foreground leading-relaxed">
		<section><h3 class="font-medium text-foreground">Contribution · does the model add useful signal?</h3>
			<p>NCORR measures accuracy after neutralization. Local NBMC measures what the model adds beyond the public benchmark. Plotting both helps identify models that are accurate and add something different.</p>
			<a class="text-primary underline underline-offset-2" href="https://docs.numer.ai/numerai-tournament/models#benchmark-models" target="_blank" rel="noopener noreferrer">Numerai: benchmark models</a>
		</section>
		<section><h3 class="font-medium text-foreground">Performance · when does it work?</h3>
			<p>Cumulative scores show progress and setbacks through time. The rolling 52-date mean shows whether recent performance is improving or weakening. These are score histories, not investment returns.</p>
			<a class="text-primary underline underline-offset-2" href="https://github.com/numerai/example-scripts/blob/master/numerai/v6_example_model.ipynb" target="_blank" rel="noopener noreferrer">Numerai: v6 evaluation and cumulative performance</a>
		</section>
		<section><h3 class="font-medium text-foreground">Stability · how consistent is it?</h3>
			<p>Mean local NBMC shows average contribution; Sharpe divides that mean by its standard deviation. Comparing them helps distinguish steady contribution from volatile results. Drawdown measures the largest fall from a cumulative-score peak and remains available in Run Ops.</p>
			<a class="text-primary underline underline-offset-2" href="https://github.com/numerai/example-scripts/blob/master/numerai/v6_example_model.ipynb" target="_blank" rel="noopener noreferrer">Numerai: Sharpe and maximum drawdown</a>
		</section>
		<section class="border-t border-border pt-3"><h3 class="font-medium text-foreground">Reading this experiment</h3>
			<p>Every run with the required scores is plotted, including every available Performance series. There is no run-selection limit. Failed or unscored runs have no coordinates; identical scores overlap. Individual run details remain in Run Ops.</p>
			<p class="mt-2">Local NBMC uses Jupiter60 and the fixed lgbm_jupiter_60 benchmark; it is an offline proxy, distinct from live NBMC and NMMC. Last 200 dates uses the latest 200 eligible scored dates in each run; shorter histories are unavailable. Full history uses all scored dates. Cumulative curves restart at the window’s first date; rolling means need 52 dates. Compare runs over matching evaluation periods.</p>
		</section>
		<details bind:open={diagnosticsOpen} class="border-t border-border pt-3">
			<summary class="text-xs cursor-pointer">Diagnostics</summary>
			{#if diagnosticsOpen}
				<div class="mt-4 space-y-4">
					<div class="pill-tabs flex-wrap w-fit" aria-label="Unity diagnostics view">
						{#each diagnosticViews as label}
							<button type="button" aria-pressed={diagnosticView === label} class={`pill-tab pill-tab-sm ${diagnosticView === label ? 'pill-tab-active' : ''}`} onclick={() => diagnosticView = label}>{label}</button>
						{/each}
					</div>
					<p class="text-xs text-muted-foreground">{windowMode === 'last200' ? 'Latest 200 eligible scored dates' : 'Full scored history'} · follows the scoring window above.</p>
					{#if diagnosticView === 'Target analysis'}
						<label class="text-xs text-muted-foreground">Training target
							<select bind:value={target} class="ml-2 bg-muted border border-border rounded px-2 py-1 text-foreground">
								{#each [...new Set(['target_jupiter_60', ...targets])] as value}<option value={value}>{value}</option>{/each}
							</select>
						</label>
						<p class="text-xs text-muted-foreground">These diagnostics use the selected native target. Main contribution rankings always use Jupiter60.</p>
					{/if}
					{#if diagnosticView === 'Payout components' && !scoredDiagnosticPoints.length}
						<p class="py-6 text-sm text-muted-foreground">NMMC unavailable: these runs have no matched historical meta-model scores. Local NBMC cannot substitute for NMMC.</p>
					{:else}
						<MetricComparisonChart points={diagnosticPoints} xLabel="NCORR mean" yLabel={diagnosticView === 'Payout components' ? 'NMMC mean' : windowMode === 'last200' ? 'Local NBMC200' : 'Local NBMC mean'} chartLabel={`Unity ${diagnosticView.toLowerCase()} chart`} class="h-[340px]" />
						<p class="text-xs text-muted-foreground">{scoredDiagnosticPoints.length} scored runs · {diagnosticPoints.length - scoredDiagnosticPoints.length} unavailable</p>
					{/if}
				</div>
			{/if}
		</details>
	</div>
</div>

<style>
	.chart-guide {
		position: fixed;
		inset: 5rem 1.5rem auto auto;
		margin: 0;
		width: min(38rem, calc(100vw - 3rem));
		max-height: calc(100dvh - 7rem);
		overflow-y: auto;
	}
</style>
