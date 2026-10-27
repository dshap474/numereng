<!-- Immediate experiment navigation with pending and recovery states. USAGE: /experiments/<id> -->
<script lang="ts">
	import type { PageData } from './$types';
	import ExperimentWorkspace from './ExperimentWorkspace.svelte';

	let { data }: { data: PageData } = $props();
</script>

<!-- ----------------------------------------------------------------------- -->
<!-- Experiment workspace loading boundary -->
<!-- ----------------------------------------------------------------------- -->
{#key data.workspace}
	{#await data.workspace}
		<section class="mx-auto max-w-xl py-16" aria-busy="true" aria-label="Loading experiment">
			<h1 class="text-xl font-semibold">Loading experiment</h1>
			<p class="mt-3 text-sm text-muted-foreground" role="status">Connecting to the experiment and its saved artifacts…</p>
		</section>
	{:then workspace}
		<ExperimentWorkspace data={workspace} />
	{:catch}
		<section class="mx-auto max-w-xl py-16" aria-label="Experiment unavailable">
			<h1 class="text-xl font-semibold">Experiment could not be loaded</h1>
			<p class="mt-3 text-sm text-muted-foreground" role="alert">The connection was interrupted. Reload to reconnect to the experiment and its saved artifacts.</p>
			<button type="button" class="mt-5 rounded-md border border-border px-4 py-2 text-sm hover:bg-muted" onclick={() => window.location.reload()}>Reload experiment</button>
		</section>
	{/await}
{/key}
