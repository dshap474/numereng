<!--
	Dedicated detail page for one submitted Numerai model.

	USAGE:
		route `/submissions/<model_name>`; data comes from `+page.ts` (`/api/submissions/<model>`).

	Full-bleed single-model layout: a page header carrying identity/status/rounds, then the shared
	`SubmissionDetailPanel` rendered at full page width. Read-only: nothing here mutates the store
	or calls Numerai.
-->
<script lang="ts">
	import { invalidateAll } from '$app/navigation';
	import type { SubmissionDetail } from '$lib/api/client';
	import SubmissionDetailPanel from '$lib/components/submissions/SubmissionDetailPanel.svelte';
	import { formatStatusLabel } from '$lib/components/submissions/format';
	import AccentCard from '$lib/components/ui/AccentCard.svelte';

	// ----------------------------------------------------------------------- //
	// Props
	// ----------------------------------------------------------------------- //

	let {
		data
	}: {
		data: {
			modelName: string;
			detail: SubmissionDetail | null;
			error?: string | null;
		};
	} = $props();

	// ----------------------------------------------------------------------- //
	// Derived state
	// ----------------------------------------------------------------------- //

	let detail = $derived(data.detail);
	let summary = $derived(detail?.summary ?? null);
	let statusLabel = $derived(
		summary ? formatStatusLabel(summary.status ?? summary.refresh_status ?? summary.role) : null
	);
	let roundCount = $derived(detail?.rounds?.length ?? 0);
</script>

<svelte:head>
	<title>{data.modelName} · Submissions · Numereng</title>
</svelte:head>

<!-- ------------------------------------------------------------------------ -->
<!-- Markup                                                                    -->
<!-- ------------------------------------------------------------------------ -->

<div class="-mx-8 -mt-14 -mb-8 flex min-h-screen flex-col overflow-x-hidden md:-mt-8">
	<header class="flex shrink-0 flex-wrap items-end justify-between gap-4 px-8 pt-14 pb-5 md:pt-8">
		<div class="min-w-0">
			<a
				class="text-sm text-muted-foreground transition-colors hover:text-foreground"
				href="/submissions">&larr; Submissions</a
			>
			<div class="mt-2 flex flex-wrap items-center gap-3">
				<h1 class="font-mono text-2xl font-semibold tracking-tight text-foreground">{data.modelName}</h1>
				{#if summary?.data_version}
					<span
						class="rounded border border-white/10 px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground"
					>
						{summary.data_version}
					</span>
				{/if}
				{#if statusLabel}
					<span class="rounded bg-white/[0.05] px-2 py-0.5 text-xs text-muted-foreground">{statusLabel}</span>
				{/if}
			</div>
		</div>
		{#if detail}
			<span class="shrink-0 rounded-md border border-white/10 px-2.5 py-1 text-xs text-muted-foreground">
				{roundCount}
				{roundCount === 1 ? 'round' : 'rounds'}
			</span>
		{/if}
	</header>

	{#if data.error}
		<p role="alert" class="px-8 py-5 text-sm text-red-300">{data.error} <button class="underline underline-offset-2" onclick={() => invalidateAll()}>Retry</button></p>
	{:else if !detail}
		<div class="px-8 pb-8">
			<AccentCard paddingClass="px-5 py-5" roundedClass="rounded-lg">
				<div class="flex flex-col gap-2">
					<p class="text-sm font-medium text-foreground">
						No submission snapshot found for <code class="font-mono">{data.modelName}</code>.
					</p>
					<p class="text-sm text-muted-foreground">
						Refresh with <code class="font-mono text-foreground">uv run numereng submissions refresh</code>, or go
						back to the <a class="underline underline-offset-2" href="/submissions">submissions list</a>.
					</p>
				</div>
			</AccentCard>
		</div>
	{:else}
		<div class="flex flex-1 flex-col border-t-[1.5px] border-white/12">
			<SubmissionDetailPanel item={detail} {detail} loading={false} showHeader={false} />
		</div>
	{/if}
</div>
