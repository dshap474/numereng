/**
 * Mounts a long page in steps: the first `initial` items render with the page, and the rest
 * join one per idle period after it has painted, each in a transition that yields to input.
 * Items are only ever appended below those already shown, so nothing on screen moves as
 * they arrive. A page opened at a `#fragment` renders everything at once, so the browser
 * can scroll to its target.
 *
 * USAGE:
 *   const shown = useProgressiveCount(SECTIONS.length, 1);
 *   return SECTIONS.slice(0, shown).map((section) => <Section key={section.id} {...section} />);
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { startTransition, useEffect, useState } from 'react';

// --------------------------------------------------------------------------- #
// Constants
// --------------------------------------------------------------------------- #

/** Longest wait for an idle period before the next item mounts anyway. */
const IDLE_TIMEOUT_MS = 100;

// --------------------------------------------------------------------------- #
// Hook
// --------------------------------------------------------------------------- #

function onIdle(run: () => void): () => void {
  if (typeof window.requestIdleCallback === 'function') {
    const handle = window.requestIdleCallback(run, { timeout: IDLE_TIMEOUT_MS });
    return () => window.cancelIdleCallback(handle);
  }
  const handle = window.setTimeout(run, 16);
  return () => window.clearTimeout(handle);
}

export function useProgressiveCount(total: number, initial: number): number {
  const [shown, setShown] = useState(() =>
    typeof window === 'undefined' || window.location.hash ? total : Math.min(total, initial),
  );
  useEffect(() => {
    if (shown >= total) return undefined;
    return onIdle(() => startTransition(() => setShown((count) => Math.min(total, count + 1))));
  }, [shown, total]);
  return Math.min(shown, total);
}
