<!-- Component harness for browser regressions. USAGE: mounted by performance-regressions.mjs only. -->
<script lang="ts">
	import { tick, type Component } from 'svelte';

	// --------------------------------------------------------------------------- //
	// Test-only component host
	// --------------------------------------------------------------------------- //
	const modules = import.meta.glob<{ default: Component<Record<string, unknown>> }>('../../src/lib/components/**/*.svelte');
	let current = $state<Component<Record<string, unknown>> | null>(null);
	let props = $state<Record<string, unknown>>({});
	let currentPath = '';

	export async function show(path: string, next: Record<string, unknown>) {
		if (path !== currentPath) current = null;
		const module = await modules[`../../src/lib/components/${path}.svelte`]();
		currentPath = path;
		props = next;
		current = module.default;
		await tick();
	}

	export async function update(next: Record<string, unknown>) {
		props = { ...props, ...next };
		await tick();
	}
</script>

<div style="width: 900px; height: 700px; padding: 24px; overflow: auto;">
	{#if current}
		{@const View = current}
		<View {...props} />
	{/if}
</div>
