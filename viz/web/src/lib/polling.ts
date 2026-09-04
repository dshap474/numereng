/**
 * Poll serially while the page is visible, cancelling work on hide or teardown.
 * USAGE: return startVisiblePolling((signal) => refresh(signal), 10_000);
 */

// --------------------------------------------------------------------------- //
// Visible polling lifecycle
// --------------------------------------------------------------------------- //

export function startVisiblePolling(
	refresh: (signal: AbortSignal) => Promise<void>,
	intervalMs: number
): () => void {
	let stopped = false;
	let timer: ReturnType<typeof setTimeout> | undefined;
	let controller: AbortController | null = null;

	async function poll(): Promise<void> {
		if (stopped || document.hidden || controller) return;
		const request = new AbortController();
		controller = request;
		try {
			await refresh(request.signal);
		} catch {
			// The caller owns error display; a failure must not end future polling.
		} finally {
			controller = null;
			if (!stopped && !document.hidden) {
				timer = setTimeout(poll, request.signal.aborted ? 0 : intervalMs);
			}
		}
	}

	function visibilityChanged(): void {
		clearTimeout(timer);
		if (document.hidden) controller?.abort();
		else if (!controller) timer = setTimeout(poll, 0);
	}

	document.addEventListener('visibilitychange', visibilityChanged);
	visibilityChanged();
	return () => {
		stopped = true;
		clearTimeout(timer);
		controller?.abort();
		document.removeEventListener('visibilitychange', visibilityChanged);
	};
}
