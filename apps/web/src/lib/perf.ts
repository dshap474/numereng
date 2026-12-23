/** Development-only performance diagnostics. USAGE: mark(name), measure(name, start, end). */
const dev = import.meta.env.DEV;

// --------------------------------------------------------------------------- //
// Performance entries
// --------------------------------------------------------------------------- //
let observersStarted = false;
const markNames = new Set<string>();

function canMeasure(): boolean {
  return dev && typeof window !== 'undefined' && typeof performance !== 'undefined';
}

export function mark(name: string): void {
  if (!canMeasure()) return;
  performance.clearMarks(name);
  markNames.delete(name);
  markNames.add(name);
  if (markNames.size > 128) {
    const oldest = markNames.values().next().value;
    if (oldest !== undefined) {
      performance.clearMarks(oldest);
      markNames.delete(oldest);
    }
  }
  performance.mark(name);
}

export function measure(name: string, start: string, end: string): void {
  if (!canMeasure()) return;
  try {
    performance.measure(name, start, end);
  } catch {
    // Ignore missing mark pairs in local dev instrumentation.
  } finally {
    performance.clearMeasures(name);
  }
}

export function ensureClientPerfObservers(): void {
  if (!canMeasure() || observersStarted || typeof PerformanceObserver === 'undefined') return;
  observersStarted = true;

  try {
    const measureObserver = new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        console.debug(`[viz-perf] measure ${entry.name}: ${entry.duration.toFixed(1)}ms`);
      }
    });
    measureObserver.observe({ entryTypes: ['measure'] });
  } catch {
    // Ignore unsupported entry types.
  }

  try {
    const longTaskObserver = new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        console.debug(
          `[viz-perf] longtask ${entry.name || 'main'}: ${entry.duration.toFixed(1)}ms`,
        );
      }
    });
    longTaskObserver.observe({ entryTypes: ['longtask'] });
  } catch {
    // Ignore unsupported entry types.
  }
}
