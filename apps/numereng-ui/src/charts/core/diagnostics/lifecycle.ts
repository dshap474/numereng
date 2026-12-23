/**
 * Optional lifecycle recorder used by tests and low-cardinality diagnostics.
 *
 * USAGE:
 *   setLifecycleRecorder((event) => events.push(event));
 */

// --------------------------------------------------------------------------- #
// Types and state
// --------------------------------------------------------------------------- #

export type NumerengLifecycleEvent = 'init' | 'setOption' | 'resize' | 'dispose';
export type NumerengLifecycleRecorder = (event: NumerengLifecycleEvent) => void;

let recorder: NumerengLifecycleRecorder | null = null;

// --------------------------------------------------------------------------- #
// Recorder API
// --------------------------------------------------------------------------- #

export function setLifecycleRecorder(next: NumerengLifecycleRecorder | null): void {
  recorder = next;
}

export function recordLifecycle(event: NumerengLifecycleEvent): void {
  recorder?.(event);
}
