<!-- Immediate mission-control navigation. USAGE: /experiments -->
<script lang="ts">
	import type { PageData } from './$types';
	import MissionControl from './MissionControl.svelte';

	let { data }: { data: PageData } = $props();
</script>

<!-- ----------------------------------------------------------------------- -->
<!-- Real initial overview loading boundary -->
<!-- ----------------------------------------------------------------------- -->
{#key data.overview}
	{#await data.overview}
		<section class="mx-auto max-w-xl py-16" aria-busy="true" aria-label="Loading experiments">
			<h1 class="text-xl font-semibold">Loading experiments</h1>
			<p class="mt-3 text-sm text-muted-foreground" role="status">Connecting to workspace activity and saved experiments…</p>
		</section>
	{:then overview}
		<MissionControl data={{ overview, overviewPending: true }} />
	{:catch}
		<section class="mx-auto max-w-xl py-16" aria-label="Experiments unavailable">
			<h1 class="text-xl font-semibold">Experiments could not be loaded</h1>
			<p class="mt-3 text-sm text-muted-foreground" role="alert">The connection was interrupted. Reload to reconnect to workspace activity and saved experiments.</p>
			<button type="button" class="mt-5 rounded-md border border-border px-4 py-2 text-sm hover:bg-muted" onclick={() => window.location.reload()}>Reload experiments</button>
		</section>
	{/await}
{/key}
