<!-- Saved-score correlations and weekly allocation research. USAGE: <SubmissionPortfolio items={items} /> -->
<script lang="ts">
	import { createApi, type SubmissionDetail, type SubmissionItem, type AllocationReplay, type AllocatorInfo, type ReplayPoint, type SubmissionPredictionCorrelations } from '$lib/api/client';
	import { historySeries, selectHistory, type HistoryMetric } from './history';
	import { correlation, pairHistory } from './portfolio';
	import { formatDate, formatNumber } from './format';

	// ----------------------------------------------------------------------- //
	// Snapshot loading and research controls
	// ----------------------------------------------------------------------- //
	let { items }: { items: SubmissionItem[] } = $props();
	let details = $state<SubmissionDetail[]>([]);
	let predictions = $state<SubmissionPredictionCorrelations | null>(null);
	let failed = $state<string[]>([]), predictionError = $state(false), loading = $state(true), retry = $state(0);
	let view = $state('correlations'), metric = $state<HistoryMetric>('bmc');
	let scope = $state('resolved'), upload = $state('current'), method = $state('pearson'), period = $state('all');
	let common = $state(false), hidden = $state<string[]>([]), pair = $state<string[]>([]);
	let lookback = $state(20), week = $state('');
    let allocators = $state<AllocatorInfo[]>([]), allocator = $state('equal_weight');
	let allocatorError = $state(false);
    let regime = $state('legacy20'), parameters = $state('{}');
    let comparisonAllocator = $state(''), comparisonParameters = $state('{}');
    let capital = $state(100), budget = $state(1), replayLoading = $state(false), replayError = $state('');
    const emptyReplay: AllocationReplay = { points: [], weeks: [], equalTotal: 0, strategyTotal: 0, skipped: 0, undated: 0,
        as_of: '', allocator_sha256: '', input_sha256: '', capital: { equal: { idle: 0, locked: 0, positions: 0 }, strategy: { idle: 0, locked: 0, positions: 0 } } };
    let replay = $state<AllocationReplay>(emptyReplay);
    $effect(() => {
		void retry;
		allocatorError = false;
        const controller = new AbortController();
        createApi(globalThis.fetch, controller.signal).listAllocators().then((result) => {
            if (!controller.signal.aborted) allocators = result.allocators;
        }).catch(() => { if (!controller.signal.aborted) allocatorError = true; });
        return () => controller.abort();
    });
	$effect(() => {
		const names = items.map((item) => item.model_name);
		void retry;
		const controller = new AbortController(), api = createApi(globalThis.fetch, controller.signal);
		loading = true;
		Promise.allSettled(names.map((name) => api.getSubmission(name))).then((results) => {
			if (controller.signal.aborted) return;
			details = results.flatMap((r) => r.status === 'fulfilled' ? [r.value] : []);
			failed = results.flatMap((r, i) => r.status === 'rejected' ? [names[i]] : []);
			loading = false;
		});
		predictionError = false;
		api.getSubmissionCorrelations().then((r) => { if (!controller.signal.aborted) predictions = r; })
			.catch(() => { if (!controller.signal.aborted) predictionError = true; });
		return () => controller.abort();
	});

	// ----------------------------------------------------------------------- //
	// Shared populations, matrix and weekly replay
	// ----------------------------------------------------------------------- //
	let series = $derived(historySeries(details, { metric, scope: view === 'replay' ? 'resolved' : scope, upload }).map((s) => view === 'replay' ? { ...s, points: s.points.filter((p) => (p.round < 1343) === (regime === 'legacy20')) } : s));
	let lastRound = $derived(Math.max(0, ...series.flatMap((s) => s.points.map((p) => p.round))));
	let from = $derived(period === 'all' ? 0 : lastRound - Number(period) + 1);
	let selected = $derived(selectHistory(series, { hidden, from, to: Infinity, common: view === 'correlations' && common }));
	let matrix = $derived(selected.map((a) => selected.map((b) => {
		const points = pairHistory(a, b);
		return { a: a.name, b: b.name, n: points.length, r: correlation(points.map((p) => p.x), points.map((p) => p.y), method), first: points[0]?.round, last: points.at(-1)?.round };
	})));
	let pairs = $derived(matrix.flatMap((row, i) => row.filter((_, j) => j > i)).filter((p) => p.r !== null).sort((a, b) => (a.r ?? 0) - (b.r ?? 0)));
	let focused = $derived(matrix.flat().find((p) => pair.length === 2 && pair[0] !== pair[1] && pair.includes(p.a) && pair.includes(p.b)) ?? pairs.find((p) => p.n >= 20) ?? pairs[0]);
	let focusedPoints = $derived.by(() => {
		const a = selected.find((s) => s.name === focused?.a), b = selected.find((s) => s.name === focused?.b);
		return a && b ? pairHistory(a, b) : [];
	});
	let rolling = $derived(focusedPoints.flatMap((p, i) => {
		const points = focusedPoints.slice(Math.max(0, i - 25), i + 1);
		const r = points.length === 26 ? correlation(points.map((p) => p.x), points.map((p) => p.y), method) : null;
		return r === null ? [] : [{ round: p.round, r }];
	}));
    $effect(() => {
        if (view !== 'replay' || loading) return;
        const controller = new AbortController();
        const request = { models: details.filter((d) => !hidden.includes(d.model_name)).map((d) => d.model_name),
            allocator, metric, regime, upload, lookback, period, initial_capital: capital, round_budget: budget,
            comparison_allocator: comparisonAllocator || null };
        const rawParameters = parameters, rawComparison = comparisonParameters;
        replay = emptyReplay; replayError = ''; replayLoading = true;
        const timer = setTimeout(async () => {
            try {
                const parsed: unknown = JSON.parse(rawParameters);
                if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Parameters must be a JSON object.');
                const comparison: unknown = JSON.parse(rawComparison);
                if (!comparison || typeof comparison !== 'object' || Array.isArray(comparison)) throw new Error('Comparison parameters must be a JSON object.');
                const result = await createApi(globalThis.fetch, controller.signal).getAllocationReplay({ ...request,
                    parameters: parsed as Record<string, unknown>, comparison_parameters: comparison as Record<string, unknown> });
                if (!controller.signal.aborted) replay = result;
            } catch (error) {
                if (!controller.signal.aborted) replayError = error instanceof Error ? error.message : 'Replay failed.';
            } finally { if (!controller.signal.aborted) replayLoading = false; }
        }, 250);
        return () => { clearTimeout(timer); controller.abort(); };
    });
    let strategyLabel = $derived(allocators.find((a) => a.name === allocator)?.label ?? allocator);
    let comparisonLabel = $derived(allocators.find((a) => a.name === comparisonAllocator)?.label ?? comparisonAllocator);
	let activeWeek = $derived(replay.weeks.find((w) => w.week === week) ?? replay.weeks.at(-1));
    let comparisonWeek = $derived(replay.comparison?.weeks.find((w) => w.week === activeWeek?.week));
	let evaluatedWeeks = $derived(replay.weeks.filter((w) => w.evaluated > 0));
	let winningWeeks = $derived(evaluatedWeeks.filter((w) => replay.points.filter((p) => p.week === w.week).reduce((sum, p) => sum + p.strategy - p.equal, 0) > 0).length);
	let turnovers = $derived(replay.weeks.flatMap((w) => w.turnover === null ? [] : [w.turnover]));
    let comparisonRows = $derived([
        { label: 'Equal weight', total: replay.equalTotal, values: replay.points.map((p) => p.equal), turnover: baselineTurnover(replay) },
        { label: strategyLabel, total: replay.strategyTotal, values: replay.points.map((p) => p.strategy),
            turnover: turnovers.length ? turnovers.reduce((a, b) => a + b, 0) / turnovers.length : null },
        ...(replay.comparison ? [{ label: comparisonLabel, total: replay.comparison.strategyTotal,
            values: replay.comparison.points.map((p) => p.strategy),
            turnover: meanTurnover(replay.comparison) }] : [])
    ]);
    function baselineTurnover(result: AllocationReplay) {
        const values = result.weeks.slice(1).map((w, i) => {
            const before = new Map(result.weeks[i].weights.map((v) => [v.name, v.equal]));
            const after = new Map(w.weights.map((v) => [v.name, v.equal]));
            const holdingsChange = [...new Set([...before.keys(), ...after.keys()])].reduce((sum, n) => sum + Math.abs((after.get(n) ?? 0) - (before.get(n) ?? 0)), 0);
			const cashChange = Math.abs([...before.values()].reduce((a, b) => a + b, 0) - [...after.values()].reduce((a, b) => a + b, 0));
			return (holdingsChange + cashChange) / 2;
        });
        return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    }
    function meanTurnover(result: Pick<AllocationReplay, 'weeks'>) {
        const values = result.weeks.flatMap((w) => w.turnover === null ? [] : [w.turnover]);
        return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    }
	let low = $derived(Math.min(0, ...replay.points.flatMap((p) => [p.equalTotal, p.strategyTotal]), ...(replay.comparison?.points.map((p) => p.strategyTotal) ?? [])));
	let high = $derived(Math.max(0.001, ...replay.points.flatMap((p) => [p.equalTotal, p.strategyTotal]), ...(replay.comparison?.points.map((p) => p.strategyTotal) ?? [])));
	let refreshed = $derived(details.map((s) => s.summary.pulled_at ?? s.summary.latest_refresh_at ?? '').filter(Boolean).sort()[0]);
	let shownPredictions = $derived(predictions?.pairs.filter((p) => !hidden.includes(p.model_a) && !hidden.includes(p.model_b)) ?? []);
	function selectView(value: string): void {
		if (value === 'replay' && metric !== 'bmc') regime = metric.endsWith('60') ? 'ender60' : 'legacy20';
		view = value;
	}
	function toggle(name: string) { hidden = hidden.includes(name) ? hidden.filter((n) => n !== name) : [...hidden, name]; }
	function heat(r: number | null) { return r === null ? 'transparent' : `rgba(${r < 0 ? '251,146,60' : '56,189,248'},${0.06 + Math.abs(r) * 0.44})`; }
	function path(key: 'equalTotal' | 'strategyTotal', points = replay.points) {
		return points.map((p: ReplayPoint, i) => `${i ? 'L' : 'M'}${55 + i / Math.max(1, points.length - 1) * 885},${260 - (p[key] - low) / (high - low) * 235}`).join(' ');
	}
	function downloadReceipt() {
        const url = URL.createObjectURL(new Blob([JSON.stringify(replay, null, 2)], { type: 'application/json' }));
        const anchor = document.createElement('a'); anchor.href = url; anchor.download = `allocation-${allocator}.json`; anchor.click(); URL.revokeObjectURL(url);
    }
    function download() {
		const rows = replay.weeks.flatMap((w) => w.weights.map((s) => [w.week, s.name, s.signal, s.equal, s.strategy, replay.comparison?.weeks.find((c) => c.week === w.week)?.weights.find((c) => c.name === s.name)?.strategy ?? '', w.evaluated, w.skipped].join(',')));
		const blob = new Blob([['week,model,signal,equal_weight,strategy_weight,comparison_weight,evaluated_rounds,missing_rounds', ...rows].join('\n')], { type: 'text/csv' });
		const url = URL.createObjectURL(blob), anchor = document.createElement('a');
		anchor.href = url; anchor.download = `allocation-${allocator}-${metric}-${lookback}.csv`; anchor.click(); URL.revokeObjectURL(url);
	}
</script>

<!-- ----------------------------------------------------------------------- -->
<!-- Portfolio research surface                                              -->
<!-- ----------------------------------------------------------------------- -->
<section class="portfolio">
	<header class="toolbar">
		<div class="toolbar-title"><div><h2>Model relationships & allocation</h2><p>Explore diversification, then compare weekly allocation rules with equal weights.</p></div><span class="muted">Snapshot {formatDate(refreshed)}</span></div>
		<nav class="pill-tabs" aria-label="Portfolio analysis">
			{#each [['correlations', 'Score correlations'], ['replay', 'Allocation replay'], ['predictions', 'Prediction overlap']] as [value, label]}
				<button class="pill-tab pill-tab-sm {view === value ? 'pill-tab-active' : 'text-muted-foreground hover:text-foreground'}" aria-pressed={view === value} onclick={() => selectView(value)}>{label}</button>
			{/each}
		</nav>
	</header>
	<div class="body">
	{#if loading}<p role="status" class="notice">Loading saved model histories…</p>
	{:else}
		{#if failed.length}<p role="alert" class="notice">Could not load {failed.join(', ')}. Results exclude these models. <button class="control-button" onclick={() => retry++}>Retry</button></p>{/if}
		<details class="selection" open><summary><span>Models</span><span class="count">{selected.length}/{details.length} selected</span></summary>
			<div class="model-tools"><button class="control-button" onclick={() => hidden = []}>Select all</button><button class="control-button" onclick={() => hidden = details.map((s) => s.model_name)}>Clear</button>{#if view !== 'predictions'}<button class="control-button" onclick={() => hidden = series.filter((s) => s.points.length < 20).map((s) => s.name)}>20+ observations</button>{/if}</div>
			<div class="models">{#each series as s}<label class:off={hidden.includes(s.name)} class:empty={view !== 'predictions' && s.points.length === 0}><input type="checkbox" checked={!hidden.includes(s.name)} onchange={() => toggle(s.name)} /><span>{s.name}</span>{#if view !== 'predictions'}<small>{s.points.length}</small>{/if}</label>{/each}</div>
		</details>
		{#if view !== 'predictions'}
			<div class="controls">
				<label class="control-label">Score<select class="control-select" bind:value={metric}><option value="bmc">BMC</option>{#if view !== 'replay' || regime === 'legacy20'}<option value="mmc20">MMC 20</option><option value="corr20">CORR 20</option>{/if}{#if view !== 'replay' || regime === 'ender60'}<option value="mmc60">MMC 60</option><option value="corr60">CORR 60</option>{/if}</select></label>
				<label class="control-label">Upload<select class="control-select" bind:value={upload}><option value="current">Current upload</option><option value="all">Slot history</option></select></label>
				<label class="control-label">Evaluation period<select class="control-select" bind:value={period}><option value="all">All rounds</option><option value="26">Last 26 rounds</option><option value="52">Last 52 rounds</option><option value="100">Last 100 rounds</option></select></label>
				{#if view === 'correlations'}
					<label class="control-label">Scores<select class="control-select" bind:value={scope}><option value="resolved">Resolved only</option><option value="all">All scored</option><option value="provisional">Provisional only</option></select></label>
					<label class="control-label">Correlation<select class="control-select" bind:value={method}><option value="pearson">Pearson</option><option value="spearman">Spearman</option></select></label>
					<label class="control-toggle"><input type="checkbox" bind:checked={common} />Common rounds across selected models</label>
				{:else}
					<label class="control-label">Lookback · resolved rounds<input class="control-input" type="number" min="3" max="100" step="1" bind:value={lookback} /></label>
					<label class="control-label">Allocator<select class="control-select" bind:value={allocator} onchange={() => { parameters = '{}'; if (allocator === comparisonAllocator) comparisonAllocator = ''; comparisonParameters = '{}'; }}>{#each allocators as a}<option value={a.name}>{a.label} · {a.kind}</option>{/each}</select></label>
                    <label class="control-label">Compare with<select class="control-select" bind:value={comparisonAllocator} onchange={() => comparisonParameters = '{}'}><option value="">Equal weight only</option>{#each allocators.filter((a) => a.name !== allocator && a.name !== 'equal_weight') as a}<option value={a.name}>{a.label}</option>{/each}</select></label>
                    {#if comparisonAllocator}<label class="control-label">Comparison parameters · JSON<input class="control-input" type="text" bind:value={comparisonParameters} spellcheck="false" /></label>{/if}
                    <label class="control-label">Scoring regime<select class="control-select" bind:value={regime} onchange={() => metric = 'bmc'}><option value="legacy20">Legacy 20 · before round 1343</option><option value="ender60">Ender 60 · round 1343 onward</option></select></label>
                    <label class="control-label">Parameters · JSON<input class="control-input" type="text" bind:value={parameters} spellcheck="false" /></label>
                    <label class="control-label">Initial paper capital<input class="control-input" type="number" min="0.01" step="1" bind:value={capital} /></label>
                    <label class="control-label">Budget per round<input class="control-input" type="number" min="0.01" step="0.1" bind:value={budget} /></label>
				{/if}
			</div>
			<p class="caption">{upload === 'current' ? 'Current upload: only rounds opened after the recorded upload start. Unknown upload starts are excluded.' : 'Slot history can mix different uploaded models.'} {view === 'correlations' ? 'Each cell uses shared rounds; hover or focus for dates and sample size. Fewer than 20 observations is thin evidence.' : 'Resolved scores only. Period limits evaluation; earlier history remains available for warmup.'}</p>
		{/if}
		{#if view === 'correlations'}
			<div class="legend"><span class="scale"><i style="background:rgba(251,146,60,.5)"></i>−1 · move oppositely</span><span class="scale"><i></i>0 · little linear / rank relationship</span><span class="scale"><i style="background:rgba(56,189,248,.5)"></i>+1 · move together</span></div>
			{#if selected.length >= 2 && !pairs.length}<p class="notice">No correlation is available for this selection. Each pair needs at least three shared observations with varying scores. Try a wider period or deselect models with little history when using common rounds.</p>{/if}
			{#if selected.length < 2}<p class="notice">Select at least two models to compare.</p>{:else}
				<div class="scroll matrix-scroll"><table class="matrix"><thead><tr><th scope="col">{metric.toUpperCase()}</th>{#each selected as s}<th scope="col">{s.name}</th>{/each}</tr></thead><tbody>
					{#each matrix as row, i}<tr><th scope="row">{selected[i].name}</th>{#each row as cell}<td><button class:thin={cell.n < 20} class:none={cell.n === 0} style:background={heat(cell.r)} aria-label={`${cell.a} and ${cell.b}: ${formatNumber(cell.r, 3)}, ${cell.n} shared rounds`} title={`${cell.a} × ${cell.b}\n${cell.n} shared rounds · ${cell.first ?? '—'}–${cell.last ?? '—'}${cell.n < 20 ? '\nThin overlap' : ''}`} disabled={cell.a === cell.b} onclick={() => pair = [cell.a, cell.b]}>{formatNumber(cell.r, 2)}<small>n={cell.n}</small></button></td>{/each}</tr>{/each}
				</tbody></table></div>
			{/if}
			{#if focused}<div class="pair-detail"><div class="panel"><h3>{focused.a} × {focused.b}</h3><p>{method} {formatNumber(focused.r, 3)} · {focused.n} shared rounds · {focused.first}–{focused.last}</p><button class="control-button" onclick={() => { hidden = details.filter((s) => ![focused.a, focused.b].includes(s.model_name)).map((s) => s.model_name); selectView('replay'); }}>Compare weekly allocation for this pair →</button></div><div class="panel"><h3>Correlation through time</h3>{#if rolling.length}<svg viewBox="0 0 500 130" role="img" aria-label="Rolling correlation over 26 shared observations"><line x1="15" x2="480" y1="65" y2="65" stroke="#555" stroke-dasharray="3 5"/><path d={rolling.map((p, i) => `${i ? 'L' : 'M'}${15 + i / Math.max(1, rolling.length - 1) * 465},${65 - p.r * 50}`).join(' ')} fill="none" stroke="#38bdf8" stroke-width="2"/><text x="15" y="125">{rolling[0].round}</text><text x="450" y="125">{rolling.at(-1)?.round}</text></svg><p>26 shared observations · latest {formatNumber(rolling.at(-1)?.r, 3)} · vertical range −1 to +1</p>{:else}<p>Needs 26 shared observations for a rolling view.</p>{/if}</div></div>{/if}
			<p class="caption footnote">Missing or constant series have no coefficient. Overlapping return horizons reduce independence; round counts are not independent sample counts. Correlation alone does not establish a momentum effect.</p>
		{:else if view === 'replay'}
			{#if allocatorError}<p role="alert" class="notice">Allocators could not be loaded. <button class="control-button" onclick={() => retry++}>Retry</button></p>{/if}
			<div class="method">
				<p class="method-lead">Historical score replay. Saved scores may have been revised; original point-in-time snapshots are unavailable. Resolution dates are enforced, but this is not a tradable staking backtest or an NMR return estimate.</p>
				<p>Monday 00:00 UTC decisions use {lookback} available resolved observations per eligible model. At least two models need full warmup. Weights apply to new rounds; existing principal remains locked until resolution. The equal-weight baseline uses the same eligible models and capital. Missing outcomes are excluded from both score sums. Date-only resolution is available the following day.</p>
				{#if replay.as_of}<p>As of {formatDate(replay.as_of)} · {strategyLabel} principal: {formatNumber(replay.capital.strategy.idle, 2)} idle / {formatNumber(replay.capital.strategy.locked, 2)} locked in {replay.capital.strategy.positions} positions. Equal weight: {formatNumber(replay.capital.equal.idle, 2)} idle / {formatNumber(replay.capital.equal.locked, 2)} locked. {#if replay.comparison}{comparisonLabel}: {formatNumber(replay.comparison.capital.strategy.idle, 2)} idle / {formatNumber(replay.comparison.capital.strategy.locked, 2)} locked. {/if} Paper units; principal only, no payout simulation.</p>{/if}
			</div>
            {#if replayLoading}<p role="status" class="notice">Replaying saved observations…</p>{:else if replayError}<p role="alert" class="notice">{replayError}</p>{/if}
			{#if replay.points.length}
				<div class="stats"><div><span>Equal weight · score sum</span><strong>{formatNumber(replay.equalTotal, 4)}</strong></div><div><span>{strategyLabel} · score sum</span><strong>{formatNumber(replay.strategyTotal, 4)}</strong></div>{#if replay.comparison}<div><span>{comparisonLabel} · score sum</span><strong>{formatNumber(replay.comparison.strategyTotal, 4)}</strong></div>{/if}<div><span>Strategy minus equal</span><strong class:positive={replay.strategyTotal >= replay.equalTotal}>{formatNumber(replay.strategyTotal - replay.equalTotal, 4)}</strong></div><div><span>Weeks strategy wins</span><strong>{winningWeeks} / {evaluatedWeeks.length}</strong></div></div>
				<div class="chart"><div class="legend"><span><i class="dot" style="background:#a1a1aa"></i>Equal weight</span><span><i class="dot" style="background:#38bdf8"></i>{strategyLabel}</span>{#if replay.comparison}<span><i class="dot" style="background:#fbbf24"></i>{comparisonLabel}</span>{/if}<span class="axis-note">Cumulative {metric.toUpperCase()} · score units</span></div><svg viewBox="0 0 970 300" role="img" aria-label={`Cumulative ${metric.toUpperCase()}: equal weight, ${strategyLabel}${replay.comparison ? `, ${comparisonLabel}` : ''}`}>
					{#each [0, 1, 2, 3, 4] as tick}{@const value = low + (high - low) * tick / 4}<line x1="55" x2="940" y1={260 - tick * 235 / 4} y2={260 - tick * 235 / 4} stroke="#ffffff12"/><text x="2" y={264 - tick * 235 / 4}>{formatNumber(value, 3)}</text>{/each}
					<path d={path('equalTotal')} fill="none" stroke="#a1a1aa" stroke-width="2"/><path d={path('strategyTotal')} fill="none" stroke="#38bdf8" stroke-width="2.5"/>{#if replay.comparison}<path d={path('strategyTotal', replay.comparison.points)} fill="none" stroke="#fbbf24" stroke-width="2"/>{/if}<text x="55" y="290">Round {replay.points[0].round}</text><text x="855" y="290">Round {replay.points.at(-1)?.round}</text>
				</svg></div>
                <div class="scroll"><table aria-label="Allocation comparison"><thead><tr><th>Allocator</th><th class="num">{metric.toUpperCase()} sum</th><th class="num">Mean per round</th><th class="num">Positive rounds</th><th class="num">Mean weekly turnover</th></tr></thead><tbody>{#each comparisonRows as row}<tr><td>{row.label}</td><td class="num">{formatNumber(row.total, 5)}</td><td class="num">{formatNumber(row.total / row.values.length, 5)}</td><td class="num">{row.values.filter((v) => v > 0).length} / {row.values.length}</td><td class="num">{row.turnover === null ? '—' : `${formatNumber(row.turnover * 100, 1)}%`}</td></tr>{/each}</tbody></table></div>
				<p class="caption">{replay.points.length} evaluated rounds · {replay.skipped} excluded for warmup or incomplete coverage · {replay.undated} observations missing timing · mean weekly turnover {formatNumber(turnovers.length ? turnovers.reduce((a, b) => a + b, 0) / turnovers.length * 100 : null, 1)}%. Turnover includes the cash weight; initial allocation is excluded.</p>
				{#if turnovers.length && turnovers.every((value) => value < 1e-10)}<p class="notice">The selected holdings never changed across these weeks. Any advantage here reflects model selection; this replay does not demonstrate successful rotation.</p>{/if}
				<div class="controls"><label class="control-label">Week starting · UTC<select class="control-select" value={activeWeek?.week} onchange={(event) => week = event.currentTarget.value}>{#each [...replay.weeks].reverse() as w}<option value={w.week}>{w.week} · {w.evaluated} evaluated rounds</option>{/each}</select></label><button class="control-button" onclick={download}>Export weekly weights</button><button class="control-button" onclick={downloadReceipt}>Export replay receipt</button></div>
				<div class="scroll"><table><thead><tr><th>Model</th><th class="num">Historical mean</th><th class="num">Equal weight</th><th>{strategyLabel} weight</th>{#if replay.comparison}<th class="num">{comparisonLabel} weight</th>{/if}</tr></thead><tbody>{#each activeWeek?.weights ?? [] as w}<tr><td class="mono">{w.name}</td><td class="num">{formatNumber(w.signal, 5)}</td><td class="num">{formatNumber(w.equal * 100, 1)}%</td><td><div class="weight"><span style:width={`${w.strategy * 100}%`}></span><b>{formatNumber(w.strategy * 100, 1)}%</b></div></td>{#if replay.comparison}<td class="num">{formatNumber((comparisonWeek?.weights.find((c) => c.name === w.name)?.strategy ?? 0) * 100, 1)}%</td>{/if}</tr>{/each}</tbody></table></div>
			{:else if !replayLoading && !replayError}<p class="notice">No comparable rounds yet. Select models with enough resolved history, shorten the lookback, or widen the period. {replay.skipped} rounds lack warmup or complete coverage; {replay.undated} observations lack timing.</p>{/if}
			<p class="caption footnote">This uses today’s selected model universe and revised historical scores. Changing models, lookback or strategy parameters after inspecting results can overfit. Overlapping rounds are dependent. Any apparent advantage needs a frozen rule and future observation; score sums include unfunded capital as cash and are not returns. Fees, burns, payouts and stake-change delays are not modeled. Evaluation starts with fresh capital and no open positions.</p>
		{:else}
			<h3 class="prediction-title">Saved package prediction overlap</h3><p class="caption">Mean within-era correlations on shared prediction IDs. These are historical local validation predictions, not simultaneous hosted live predictions or guaranteed out-of-sample estimates. Score, period and upload controls do not apply here.</p>
			{#if predictionError}<p role="alert" class="notice">Prediction analysis could not be loaded. <button class="control-button" onclick={() => retry++}>Retry</button></p>{:else if !predictions}<p role="status" class="caption">Loading prediction analysis…</p>{:else if !shownPredictions.length}<p class="notice">No saved prediction pairs for this selection. Other pairs remain unavailable until matching prediction artifacts are analyzed.</p>{:else}
				<p class="caption">Source snapshot {formatDate(predictions.source_generated_at)} · {predictions.artifact}. {shownPredictions.length} available pairs; missing pairs are unknown.</p>
				<div class="scroll"><table><thead><tr><th>Models</th><th class="num">Mean Pearson</th><th class="num">Mean Spearman</th><th>Coverage</th><th>Upload match</th></tr></thead><tbody>{#each shownPredictions as p}<tr><td class="mono">{p.model_a} × {p.model_b}</td><td class="num">{formatNumber(p.pearson_mean, 3)}</td><td class="num">{formatNumber(p.spearman_mean, 3)}</td><td>{p.eras} eras · {p.first_era}–{p.last_era}<small>{p.common_rows.toLocaleString()} shared rows</small></td><td>{p.current_uploads_match ? 'Current IDs match' : 'Historical / upload changed'}</td></tr>{/each}</tbody></table></div>
			{/if}
		{/if}
	{/if}
	</div>
</section>

<style>
	/* ----------------------------------------------------------------------- */
	/* Readable controls, bounded plots and scrollable data                     */
	/* ----------------------------------------------------------------------- */
	.portfolio {
		color:var(--color-foreground);
		background:#111115;
	}
	.toolbar {
		display:flex;
		flex-direction:column;
		gap:14px;
		padding:16px 20px;
		border-bottom:1px solid rgba(255,255,255,.1);
		background:var(--color-card);
	}
	.toolbar-title {
		display:flex;
		justify-content:space-between;
		gap:20px;
		align-items:start;
	}
	.toolbar .pill-tabs {
		align-self:flex-start;
		max-width:100%;
		overflow-x:auto;
	}
	.body {
		padding:20px;
	}
	h2 {
		font-size:16px;
		font-weight:600;
	}
	h3 {
		font-size:14px;
		font-weight:600;
	}
	p,.muted {
		color:var(--color-muted-foreground);
		font-size:12px;
		line-height:1.6;
	}
	.toolbar-title p {
		margin-top:4px;
	}
	.controls,.model-tools,.legend {
		display:flex;
		gap:12px;
		align-items:center;
		flex-wrap:wrap;
	}
	.body button:focus-visible,summary:focus-visible {
		outline:2px solid var(--color-ring);
		outline-offset:2px;
	}
	summary {
		display:flex;
		align-items:center;
		gap:8px;
		cursor:pointer;
		min-height:32px;
		font-size:13px;
		font-weight:500;
	}
	summary::before {
		content:'';
		width:6px;
		height:6px;
		border-right:1.5px solid var(--color-muted-foreground);
		border-bottom:1.5px solid var(--color-muted-foreground);
		transform:rotate(-45deg);
		transition:transform 160ms;
	}
	details[open] > summary::before {
		transform:rotate(45deg);
	}
	summary::-webkit-details-marker {
		display:none;
	}
	summary .count {
		font-size:12px;
		font-weight:400;
		color:var(--color-muted-foreground);
		font-variant-numeric:tabular-nums;
	}
	.selection {
		padding:10px 14px 14px;
		border:1px solid rgba(255,255,255,.08);
		border-radius:8px;
		background:rgba(255,255,255,.015);
	}
	.model-tools {
		gap:8px;
		margin-top:8px;
	}
	.model-tools .control-button {
		height:1.75rem;
	}
	.models {
		display:flex;
		flex-wrap:wrap;
		gap:6px;
		margin-top:10px;
	}
	.models label {
		display:flex;
		gap:7px;
		align-items:center;
		border:1px solid rgba(255,255,255,.1);
		background:rgba(255,255,255,.03);
		padding:4px 9px;
		border-radius:999px;
		font:11.5px var(--font-mono, ui-monospace, monospace);
		cursor:pointer;
		transition:background-color 160ms,border-color 160ms,opacity 160ms;
	}
	.models label:hover {
		border-color:rgba(255,255,255,.2);
	}
	.models label:focus-within {
		outline:2px solid var(--color-ring);
		outline-offset:2px;
	}
	.models label.off {
		background:transparent;
		color:var(--color-muted-foreground);
	}
	.models label.empty {
		opacity:.55;
	}
	.models small {
		color:var(--color-muted-foreground);
		font-size:10.5px;
	}
	input[type=checkbox] {
		accent-color:#38bdf8;
		width:13px;
		height:13px;
	}
	.controls {
		margin:18px 0 6px;
		align-items:end;
	}
	.control-input[type=number],.control-input[type=text] {
		width:155px;
	}
	.caption {
		margin:10px 0;
	}
	.footnote {
		margin-top:18px;
		padding-top:12px;
		border-top:1px solid rgba(255,255,255,.06);
		font-size:11px;
	}
	.notice {
		display:flex;
		flex-wrap:wrap;
		align-items:center;
		gap:10px;
		margin:14px 0;
		padding:10px 14px;
		background:rgba(255,255,255,.02);
		border:1px solid rgba(255,255,255,.08);
		border-left:2px solid rgba(56,189,248,.55);
		border-radius:6px;
		color:#bcc0c8;
	}
	.method {
		margin:14px 0;
		padding:12px 14px;
		border:1px solid rgba(255,255,255,.08);
		border-left:2px solid rgba(56,189,248,.55);
		border-radius:6px;
		background:rgba(255,255,255,.02);
	}
	.method p {
		font-size:11.5px;
		line-height:1.55;
	}
	.method p + p {
		margin-top:6px;
	}
	.method .method-lead {
		color:#c4c8cf;
		font-size:12px;
	}
	.legend {
		font-size:11.5px;
		color:var(--color-muted-foreground);
		margin:14px 0;
	}
	.legend span {
		display:inline-flex;
		align-items:center;
		gap:6px;
	}
	.scale i {
		display:inline-block;
		width:14px;
		height:10px;
		border-radius:2px;
		border:1px solid rgba(255,255,255,.12);
	}
	.dot {
		display:inline-block;
		width:8px;
		height:8px;
		border-radius:999px;
	}
	.axis-note {
		margin-left:auto;
	}
	.scroll {
		overflow:auto;
		border:1px solid rgba(255,255,255,.08);
		border-radius:7px;
		background:var(--color-background);
	}
	table {
		border-collapse:separate;
		border-spacing:0;
		width:100%;
		font-size:12.5px;
		font-variant-numeric:tabular-nums;
	}
	th,td {
		padding:9px 14px;
		text-align:left;
		white-space:nowrap;
		border-bottom:1px solid rgba(255,255,255,.05);
	}
	tbody tr:last-child td,tbody tr:last-child th {
		border-bottom:0;
	}
	th {
		font-size:10.5px;
		font-weight:500;
		letter-spacing:.1em;
		text-transform:uppercase;
		color:var(--color-muted-foreground);
		background:var(--color-card);
	}
	.num {
		text-align:right;
		font-family:var(--font-mono, ui-monospace, monospace);
	}
	.mono {
		font-family:var(--font-mono, ui-monospace, monospace);
	}
	td small {
		display:block;
		font-size:11px;
		color:var(--color-muted-foreground);
		margin-top:3px;
	}
	.matrix-scroll {
		max-height:70vh;
	}
	.matrix {
		width:auto;
	}
	.matrix th {
		font:10.5px var(--font-mono, ui-monospace, monospace);
		letter-spacing:0;
		text-transform:none;
		padding:9px 5px;
		text-align:center;
	}
	.matrix thead th {
		position:sticky;
		top:0;
		z-index:2;
		border-bottom:1px solid rgba(255,255,255,.08);
	}
	.matrix th:first-child {
		position:sticky;
		left:0;
		z-index:1;
		padding:9px 10px;
		text-align:left;
		border-right:1px solid rgba(255,255,255,.08);
	}
	.matrix thead th:first-child {
		z-index:3;
	}
	.matrix td {
		padding:1px;
		text-align:center;
		border:0;
	}
	.matrix button {
		width:54px;
		min-height:42px;
		border:0;
		border-radius:3px;
		font:11.5px var(--font-mono, ui-monospace, monospace);
		color:var(--color-foreground);
		padding:4px 2px;
		cursor:pointer;
		transition:box-shadow 120ms;
	}
	.matrix button:hover:not(:disabled) {
		box-shadow:inset 0 0 0 1px rgba(255,255,255,.35);
	}
	.matrix button:disabled {
		cursor:default;
	}
	.matrix small {
		display:block;
		font-size:9px;
		margin-top:2px;
		color:#bbb;
	}
	.matrix .thin {
		opacity:.5;
	}
	.matrix .none {
		opacity:.3;
	}
	.pair-detail {
		display:grid;
		grid-template-columns:1fr 1fr;
		gap:16px;
		margin-top:16px;
	}
	.panel {
		padding:14px 16px;
		border:1px solid rgba(255,255,255,.08);
		border-radius:8px;
		background:rgba(255,255,255,.015);
	}
	.panel p {
		margin-top:4px;
	}
	.pair-detail .control-button {
		margin-top:12px;
	}
	.pair-detail svg {
		max-height:130px;
		width:100%;
	}
	svg text {
		font-size:10px;
		fill:#8b8b98;
	}
	.stats {
		display:grid;
		grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
		margin:18px 0;
		border:1px solid rgba(255,255,255,.08);
		border-radius:8px;
		background:var(--color-card);
		overflow:hidden;
	}
	.stats > div {
		padding:12px 16px;
		border-right:1px solid rgba(255,255,255,.06);
	}
	.stats > div:last-child {
		border-right:0;
	}
	.stats span {
		font-size:11px;
		color:var(--color-muted-foreground);
	}
	.stats strong {
		display:block;
		font-family:var(--font-mono, ui-monospace, monospace);
		font-size:20px;
		font-weight:500;
		font-variant-numeric:tabular-nums;
		margin-top:4px;
	}
	.positive {
		color:var(--color-positive);
	}
	.chart {
		border:1px solid rgba(255,255,255,.08);
		border-radius:8px;
		padding:0 15px;
		margin-bottom:16px;
		background:var(--color-background);
	}
	.chart svg {
		width:100%;
		max-height:340px;
	}
	.weight {
		position:relative;
		width:180px;
		height:22px;
		background:rgba(255,255,255,.03);
		border-radius:3px;
	}
	.weight span {
		position:absolute;
		background:#38bdf830;
		height:100%;
		border-radius:3px;
	}
	.weight b {
		position:relative;
		padding:0 8px;
		line-height:22px;
		font-weight:400;
		font-family:var(--font-mono, ui-monospace, monospace);
	}
	.prediction-title {
		margin-top:4px;
	}
	@media(max-width:850px) {
		.body {
			padding:16px;
		}
		.toolbar {
			padding:14px 16px;
		}
		.stats {
			grid-template-columns:repeat(2,1fr);
		}
		.stats > div {
			border-bottom:1px solid rgba(255,255,255,.06);
		}
		.pair-detail {
			grid-template-columns:1fr;
		}
		.toolbar-title {
			flex-direction:column;
			gap:6px;
		}
		.axis-note {
			margin-left:0;
		}
	}
</style>
