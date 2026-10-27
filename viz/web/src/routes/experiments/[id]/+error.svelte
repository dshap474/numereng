<!-- Recover failed experiment navigation. USAGE: automatic experiment route error page. -->
<script lang="ts">
	import { page } from '$app/state';
</script>

<!-- ----------------------------------------------------------------------- -->
<!-- Experiment recovery -->
<!-- ----------------------------------------------------------------------- -->
<section class="mx-auto max-w-xl py-16" aria-label="Experiment unavailable">
	<h1 class="text-xl font-semibold">Experiment could not be loaded</h1>
	<p class="mt-3 text-sm text-muted-foreground">{page.error?.message ?? 'The connection was interrupted.'}</p>
	<p class="mt-2 text-sm text-muted-foreground">Reload to reconnect to the experiment and its saved artifacts.</p>
	<button type="button" class="mt-5 rounded-md border border-border px-4 py-2 text-sm hover:bg-muted" onclick={() => window.location.reload()}>Reload experiment</button>
</section>
