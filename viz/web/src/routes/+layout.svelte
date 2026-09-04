<!-- Responsive navigation shell. USAGE: wraps all Viz routes. -->
<script lang="ts">
	import '../app.css';
	import { page } from '$app/stores';
	import { ensureClientPerfObservers, mark, measure } from '$lib/perf';

	let { data, children } = $props();

	let currentPath = $derived($page.url.pathname);
	let currentSourceKind = $derived($page.url.searchParams.get('source_kind') ?? 'local');
	let currentSourceId = $derived($page.url.searchParams.get('source_id') ?? 'local');
	let sidebarOpen = $state(false);
	let sidebarCollapsed = $state(false);
	let experimentsExpanded = $state(false);

	let onExperimentsRoute = $derived(currentPath.startsWith('/experiments'));
	let onDocsRoute = $derived(currentPath.startsWith('/docs'));
	let onNotesRoute = $derived(currentPath.startsWith('/notes'));
	let onSubmissionsRoute = $derived(currentPath.startsWith('/submissions'));

	$effect(() => { if (onExperimentsRoute) experimentsExpanded = true; });

	let showExperimentList = $derived(experimentsExpanded && !sidebarCollapsed);

	let activeExperimentId = $derived.by(() => {
		const match = currentPath.match(/\/experiments\/([^/]+)/);
		return match ? match[1] : null;
	});

	function isActive(exp: { experiment_id: string }): boolean {
		return activeExperimentId === exp.experiment_id && currentSourceKind === 'local' && currentSourceId === 'local';
	}

	function closeSidebar() {
		sidebarOpen = false;
	}

	// --------------------------------------------------------------------------- //
	// Keyboard navigation
	// --------------------------------------------------------------------------- //
	function handleShellKeydown(event: KeyboardEvent) {
		if (event.key === 'Escape' && sidebarOpen) {
			closeSidebar();
			document.getElementById('sidebar-toggle')?.focus();
		}
	}

	function toggleSidebarCollapsed() {
		sidebarCollapsed = !sidebarCollapsed;
	}

	$effect(() => {
		ensureClientPerfObservers();
		mark('layout:shell:start');
		queueMicrotask(() => {
			mark('layout:shell:end');
			measure('layout_shell_ready', 'layout:shell:start', 'layout:shell:end');
		});
	});
</script>

<svelte:window onkeydown={handleShellKeydown} />
<svelte:head><title>Numereng</title></svelte:head>

<!-- Skip to content -->
<a href="#main-content" class="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:bg-primary focus:text-primary-foreground focus:px-4 focus:py-2 focus:rounded-md focus:text-sm">
	Skip to content
</a>

<div class="flex h-screen">
	<!-- Mobile hamburger -->
	<button
		id="sidebar-toggle"
		type="button"
		class="fixed top-3 left-3 z-40 p-2 rounded-md bg-card border border-border md:hidden"
		aria-label="Toggle sidebar"
		aria-expanded={sidebarOpen}
		aria-controls="main-sidebar"
		onclick={() => (sidebarOpen = !sidebarOpen)}
	>
		<svg class="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5">
			{#if sidebarOpen}
				<path stroke-linecap="round" stroke-linejoin="round" d="M6 18L18 6M6 6l12 12" />
			{:else}
				<path stroke-linecap="round" stroke-linejoin="round" d="M3.75 6.75h16.5M3.75 12h16.5m-16.5 5.25h16.5" />
			{/if}
		</svg>
	</button>

	<!-- Backdrop -->
	{#if sidebarOpen}
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div class="fixed inset-0 z-30 bg-black/50 md:hidden" onclick={closeSidebar} onkeydown={(e) => e.key === 'Escape' && closeSidebar()}></div>
	{/if}

	<aside
		id="main-sidebar"
		data-collapsed={sidebarCollapsed ? 'true' : 'false'}
		class="shell-sidebar w-60 flex flex-col flex-shrink-0 h-screen fixed z-30 transition-transform md:relative md:translate-x-0 md:overflow-hidden md:transition-[width] md:duration-200 {sidebarOpen ? 'translate-x-0' : '-translate-x-full'} {sidebarCollapsed ? 'md:w-[4.5rem]' : 'md:w-60'}"
	>
		<div class="flex min-h-0 flex-1 flex-col px-4 pb-4 pt-[20px]">
			<a
				href="/"
				class="shell-brand-link mb-2 block text-lg font-semibold tracking-tight active:scale-[0.97]"
				aria-label="Numereng"
				onclick={closeSidebar}
			>
				{sidebarCollapsed ? 'N' : 'Numereng'}
			</a>
			<div class="min-h-0 flex-1 overflow-y-auto">
				<nav aria-label="Main navigation">
					<a
						href="/docs"
						aria-current={onDocsRoute ? 'page' : undefined}
						class="shell-nav-link mt-1 {onDocsRoute ? 'shell-nav-link-active font-medium' : ''}"
						onclick={closeSidebar}
					>
						<svg class="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5">
							<path stroke-linecap="round" stroke-linejoin="round" d="M12 6.042A8.967 8.967 0 006 3.75c-1.052 0-2.062.18-3 .512v14.25A8.987 8.987 0 016 18c2.305 0 4.408.867 6 2.292m0-14.25a8.966 8.966 0 016-2.292c1.052 0 2.062.18 3 .512v14.25A8.987 8.987 0 0018 18a8.967 8.967 0 00-6 2.292m0-14.25v14.25" />
						</svg>
						<span class="shell-nav-label">Docs</span>
					</a>
					<!-- Notes nav item -->
						<a
							href="/notes"
							aria-current={onNotesRoute ? 'page' : undefined}
							class="shell-nav-link mt-1 {onNotesRoute ? 'shell-nav-link-active font-medium' : ''}"
							onclick={closeSidebar}
					>
						<svg class="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5">
							<path stroke-linecap="round" stroke-linejoin="round" d="M16.862 4.487l1.687-1.688a1.875 1.875 0 112.652 2.652L10.582 16.07a4.5 4.5 0 01-1.897 1.13L6 18l.8-2.685a4.5 4.5 0 011.13-1.897l8.932-8.931zm0 0L19.5 7.125M18 14v4.75A2.25 2.25 0 0115.75 21H5.25A2.25 2.25 0 013 18.75V8.25A2.25 2.25 0 015.25 6H10" />
							</svg>
							<span class="shell-nav-label">Notes</span>
						</a>
						<a
							href="/submissions"
							aria-current={onSubmissionsRoute ? 'page' : undefined}
							class="shell-nav-link mt-1 {onSubmissionsRoute ? 'shell-nav-link-active font-medium' : ''}"
							onclick={closeSidebar}
						>
							<svg class="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5">
								<path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v1.25A2.25 2.25 0 005.25 20h13.5A2.25 2.25 0 0021 17.75V16.5M7.5 8.25L12 3.75m0 0l4.5 4.5M12 3.75v12" />
							</svg>
							<span class="shell-nav-label">Submissions</span>
						</a>
						<!-- Experiments nav item with expandable chevron -->
					<div class="mt-1 group relative">
						<div
							class="shell-nav-link shell-nav-link-group {onExperimentsRoute ? 'shell-nav-link-active font-medium' : ''} {showExperimentList ? 'shell-nav-link-group-open' : ''}"
						>
							<a
								href="/experiments"
								aria-current={currentPath === '/experiments' ? 'page' : undefined}
								class="shell-nav-link-main"
								onclick={closeSidebar}
							>
								<svg class="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5">
									<path stroke-linecap="round" stroke-linejoin="round" d="M9.75 3.104v5.714a2.25 2.25 0 01-.659 1.591L5 14.5M9.75 3.104c-.251.023-.501.05-.75.082m.75-.082a24.301 24.301 0 014.5 0m0 0v5.714c0 .597.237 1.17.659 1.591L19.8 15.3M14.25 3.104c.251.023.501.05.75.082M19.8 15.3l-1.57.393A9.065 9.065 0 0112 15a9.065 9.065 0 00-6.23.693L5 14.5m14.8.8l1.402 1.402c1.232 1.232.65 3.318-1.067 3.611A48.309 48.309 0 0112 21c-2.773 0-5.491-.235-8.135-.687-1.718-.293-2.3-2.379-1.067-3.61L5 14.5" />
								</svg>
								<span class="shell-nav-label">Experiments</span>
							</a>
							{#if data.experiments.length > 0}
								<button
									type="button"
									aria-label={showExperimentList ? 'Collapse experiments' : 'Expand experiments'}
									aria-hidden={sidebarCollapsed ? 'true' : undefined}
									tabindex={sidebarCollapsed ? -1 : 0}
									class="shell-nav-chevron-button ml-auto {sidebarCollapsed ? 'shell-nav-chevron-button-hidden' : ''}"
									onclick={() => (experimentsExpanded = !experimentsExpanded)}
								>
									<svg class="reader-chevron {showExperimentList ? 'rotate-90' : ''}" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
									<path stroke-linecap="round" stroke-linejoin="round" d="M8.25 4.5l7.5 7.5-7.5 7.5" />
								</svg>
							</button>
						{/if}
					</div>
					{#if showExperimentList && data.experiments.length > 0}
						<div class="shell-submenu max-h-[60vh] overflow-y-auto">
							<nav aria-label="Experiments">
								<ul class="space-y-1">
									{#each data.experiments as exp (exp.experiment_id)}
										<li>
											<a
												href={`/experiments/${exp.experiment_id}`}
												aria-current={isActive(exp) ? 'page' : undefined}
												class="shell-submenu-link block px-3 py-3 {isActive(exp)
													? 'shell-submenu-link-active'
													: ''}"
												onclick={closeSidebar}
											>
												<div class="flex items-center justify-between mb-1">
													<span class="text-[9px] text-reader-sidebar-muted/70 tabular-nums">{exp.created_at?.slice(0, 10) ?? ''}</span>
													</div>
												<span class="text-sm font-medium truncate block">{exp.name}</span>
											</a>
										</li>
									{/each}
								</ul>
							</nav>
						</div>
					{/if}
				</div>
				</nav>
			</div>
			<div class="hidden pt-3 md:block">
				<button
					type="button"
					class="shell-collapse-button flex w-full items-center rounded-md py-2 text-sm justify-center px-0"
					aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
					onclick={toggleSidebarCollapsed}
				>
					<svg class="reader-chevron h-4 w-4 flex-shrink-0 {sidebarCollapsed ? 'rotate-180' : ''}" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8">
						<path stroke-linecap="round" stroke-linejoin="round" d="M15.75 19.5L8.25 12l7.5-7.5" />
					</svg>
				</button>
			</div>
		</div>
	</aside>
	<main id="main-content" tabindex="-1" class="min-w-0 flex-1 overflow-y-auto overscroll-contain bg-background md:ml-0">
		<div class="p-8 pt-14 md:pt-8">
			{@render children()}
		</div>
	</main>
</div>
