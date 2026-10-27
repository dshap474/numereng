<!--
	Left-hand list of submitted models on the Submissions page.

	USAGE:
		<SubmissionModelTable items={sortedItems} selected={selectedModel} onSelect={(name) => (selectedModel = name)} />

	Read-only: clicking a row selects the model for the detail panel.
-->
<script lang="ts">
	import type { SubmissionItem } from '$lib/api/client';
	import Select from '$lib/components/ui/Select.svelte';
	import {
		formatNumber,
		formatShortDate,
		formatStatusLabel,
		signToneClass,
		type SubmissionSortKey
	} from './format';

	// ----------------------------------------------------------------------- //
	// Props
	// ----------------------------------------------------------------------- //

	interface Props {
		items: SubmissionItem[];
		selected: string | null;
		sortKey: SubmissionSortKey;
		onSelect: (modelName: string) => void;
		onSortChange: (sortKey: SubmissionSortKey) => void;
	}

	let { items, selected, sortKey, onSelect, onSortChange }: Props = $props();

	const sortOptions = [
		{ value: 'live_since', label: 'live since' },
		{ value: 'name', label: 'name' },
		{ value: 'mmc20', label: 'latest MMC20' },
		{ value: 'corr20', label: 'latest CORR20' },
		{ value: 'rounds', label: 'rounds' }
	];


	// ----------------------------------------------------------------------- //
	// Aggregates
	// ----------------------------------------------------------------------- //

	let totals = $derived.by(() => ({
		models: items.length,
		resolved: items.reduce((sum, item) => sum + (item.summary.resolved_round_count ?? 0), 0),
		resolving: items.reduce((sum, item) => sum + (item.summary.resolving_round_count ?? 0), 0),
		missingMetadata: items.filter((item) => item.summary.has_upload_metadata === false).length
	}));

	function rowTone(item: SubmissionItem): string {
		if ((item.summary.resolving_round_count ?? 0) > 0) return 'border-l-sky-400/70';
		if ((item.summary.resolved_round_count ?? 0) > 0) return 'border-l-emerald-400/80';
		return 'border-l-transparent';
	}

	// ----------------------------------------------------------------------- //
	// Row navigation
	// ----------------------------------------------------------------------- //

	function activateRow(item: SubmissionItem): void {
		onSelect(item.model_name);
	}

	function onRowKeydown(event: KeyboardEvent, item: SubmissionItem): void {
		if (event.key !== 'Enter' && event.key !== ' ') return;
		event.preventDefault();
		activateRow(item);
	}
</script>

<!-- ------------------------------------------------------------------------ -->
<!-- Markup                                                                    -->
<!-- ------------------------------------------------------------------------ -->

<section
	class="flex min-h-0 flex-col border-b-[1.5px] border-white/12 bg-[#111115] xl:border-r-[1.5px] xl:border-b-0"
>
	<div
		class="flex min-h-[88px] shrink-0 flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-card px-5 py-4"
	>
		<div>
			<h2 class="text-base font-semibold text-foreground">Models <span class="ml-1.5 text-sm font-normal tabular-nums text-muted-foreground">{totals.models}</span></h2>
			<p class="mt-1 flex flex-wrap gap-x-3 text-xs text-muted-foreground">
				<span class="tabular-nums">{totals.resolved} resolved model-rounds</span>
				<span class="tabular-nums">{totals.resolving} resolving</span>
				{#if totals.missingMetadata > 0}
					<span class="text-amber-300/90">{totals.missingMetadata} without upload metadata</span>
				{/if}
			</p>
		</div>
		<label class="flex items-center gap-2 text-xs text-muted-foreground">
			Sort
			<div class="w-32">
				<Select options={sortOptions} bind:value={() => sortKey, (value) => onSortChange(value as SubmissionSortKey)} size="sm" ariaLabel="Sort submitted models" />
			</div>
		</label>
	</div>

	<div class="max-h-[28rem] min-h-0 flex-1 overflow-auto xl:max-h-none">
		<table class="w-full min-w-[36rem] table-fixed text-left text-sm">
			<thead
				class="sticky top-0 z-10 bg-card text-[11px] uppercase tracking-[0.16em] text-muted-foreground shadow-[inset_0_-1px_0_rgba(255,255,255,0.08)]"
			>
				<tr>
					<th class="w-[38%] px-5 py-3 font-medium">Model</th>
					<th class="w-[15%] px-3 py-3 font-medium whitespace-nowrap">Live Since</th>
					<th class="w-[11%] px-3 py-3 text-right font-medium">Rounds</th>
					<th class="w-[18%] px-3 py-3 text-right font-medium">MMC20</th>
					<th class="w-[18%] px-5 py-3 text-right font-medium">CORR20</th>
				</tr>
			</thead>
			<tbody class="divide-y divide-white/6">
				{#each items as item (item.model_name)}
					<tr
						class="cursor-pointer border-l-2 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-white/30 {selected === item.model_name ? 'bg-white/[0.07] shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)]' : 'hover:bg-white/[0.035]'} {rowTone(item)}"
						role="button"
						aria-pressed={selected === item.model_name}
						tabindex="0"
						title={`View ${item.model_name} live scores`}
						onclick={() => activateRow(item)}
						onkeydown={(event) => onRowKeydown(event, item)}
					>
						<td class="px-5 py-3">
							<div class="flex flex-wrap items-center gap-2">
								<span class="font-mono text-sm font-semibold text-foreground" title={item.model_name}>
									{item.model_name}
								</span>
								{#if item.summary.data_version}
									<span
										class="shrink-0 rounded border border-white/10 px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground"
									>
										{item.summary.data_version}
									</span>
								{/if}
								{#if item.summary.has_upload_metadata === false}
									<span
										class="shrink-0 text-[11px] text-amber-300/90"
										title="upload metadata not recorded on this machine"
										aria-label="upload metadata not recorded on this machine">!</span
									>
								{/if}
							</div>
							<div class="mt-1 flex min-w-0 items-center gap-1.5 text-[11px] text-muted-foreground">
								{#if item.summary.source_package_id ?? item.summary.source_experiment_id}
									<span class="min-w-0 truncate font-mono" title={item.summary.source_package_id ?? item.summary.source_experiment_id}>{item.summary.source_package_id ?? item.summary.source_experiment_id}</span>
									<span aria-hidden="true" class="text-white/20">·</span>
								{/if}
								<span class="shrink-0">{formatStatusLabel(item.summary.status ?? item.summary.refresh_status ?? item.summary.role)}</span>
							</div>
						</td>
						<td class="truncate px-3 py-3 font-mono text-xs text-muted-foreground">
							{formatShortDate(item.summary.live_started_at)}
						</td>
						<td class="px-3 py-3 text-right font-mono tabular-nums text-foreground">{item.summary.round_count}</td>
						<td
							class="px-3 py-3 text-right font-mono tabular-nums {signToneClass(item.summary.latest_scored_round?.mmc20)}"
						>
							{formatNumber(item.summary.latest_scored_round?.mmc20)}
						</td>
						<td
							class="px-5 py-3 text-right font-mono tabular-nums {signToneClass(item.summary.latest_scored_round?.corr20)}"
						>
							{formatNumber(item.summary.latest_scored_round?.corr20)}
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
</section>
