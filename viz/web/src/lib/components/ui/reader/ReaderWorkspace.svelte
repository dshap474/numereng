<!-- Two-pane reader with a compact mobile collection. USAGE: <ReaderWorkspace>...</ReaderWorkspace> -->
<script lang="ts">
	import type { Snippet } from 'svelte';

	let { sidebarWidthClass = 'w-[19rem]', contentClass = '', sidebar, children }: {
		sidebarWidthClass?: string;
		contentClass?: string;
		sidebar?: Snippet;
		children?: Snippet;
	} = $props();
</script>

<div class="reader-workspace -m-8 -mt-14 md:-mt-8 flex h-dvh bg-background">
	<aside class={`reader-local-rail ${sidebarWidthClass} flex-shrink-0 overflow-hidden`}>
		{@render sidebar?.()}
	</aside>

	<div class={`reader-content-region ${contentClass}`}>
		<div class="reader-content-shell">
			{@render children?.()}
		</div>
	</div>
</div>

<style>
	/* --------------------------------------------------------------------------- */
	/* Small-screen reading space */
	/* --------------------------------------------------------------------------- */
	@media (max-width: 767px) {
		.reader-workspace {
			flex-direction: column;
		}
		.reader-local-rail {
			width: 100%;
			height: 35dvh;
			min-height: 180px;
			padding-top: 2.5rem;
		}
		.reader-content-region {
			min-height: 0;
		}
	}
</style>
