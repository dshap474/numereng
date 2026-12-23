/**
 * WebGPU support check and the one shared GPU context (adapter, device, ChartGPU pipeline
 * cache) every numereng-charts chart on the page renders with.
 *
 * USAGE:
 *   const context = await acquireNumerengGpuContext();      // null when WebGPU is unavailable
 *   if (context) await ChartGPU.create(host, option, context);
 *   releaseNumerengGpuContext(context);                      // after a device loss, before retrying
 *   void warmNumerengGpu();                                  // in idle time: device + pipelines ready
 *   await queueNumerengGpuCreate(() => createChart());       // one task's budget of creations at a time
 */

// --------------------------------------------------------------------------- #
// Imports and types
// --------------------------------------------------------------------------- #

import {
  ChartGPU,
  type ChartGPUCreateContext,
  type ChartGPUOptions,
  createPipelineCache,
} from '@chartgpu/chartgpu';

/** The shared context in the exact shape `ChartGPU.create` accepts as its third argument. */
export type NumerengGpuContext = ChartGPUCreateContext;

// The TypeScript DOM lib carries no WebGPU types; these are the few members read here.
interface WebGpuDevice {
  readonly lost: Promise<unknown>;
}
interface WebGpuAdapter {
  requestDevice(): Promise<WebGpuDevice>;
}
interface WebGpuNavigator {
  readonly gpu?: {
    requestAdapter(options?: {
      powerPreference?: 'high-performance' | 'low-power';
    }): Promise<WebGpuAdapter | null>;
  };
}

// --------------------------------------------------------------------------- #
// Support check
// --------------------------------------------------------------------------- #

function webGpu(): WebGpuNavigator['gpu'] {
  if (typeof navigator === 'undefined') return undefined;
  return (navigator as Navigator & WebGpuNavigator).gpu ?? undefined;
}

/** Synchronous first gate: the API exists. An adapter may still be refused. */
export function hasWebGpuApi(): boolean {
  return webGpu() != null;
}

// --------------------------------------------------------------------------- #
// Shared context
// --------------------------------------------------------------------------- #

let shared: Promise<NumerengGpuContext | null> | null = null;
let current: NumerengGpuContext | null = null;

async function createContext(): Promise<NumerengGpuContext | null> {
  const gpu = webGpu();
  if (!gpu) return null;
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    const context = {
      adapter,
      device,
      pipelineCache: createPipelineCache(device as never),
    } as unknown as NumerengGpuContext;
    // A lost device never renders again: the next chart that mounts asks for a new one.
    void device.lost.then(() => releaseNumerengGpuContext(context));
    current = context;
    return context;
  } catch {
    return null;
  }
}

/** Resolves the page's shared context, creating it on first use; null without WebGPU. */
export function acquireNumerengGpuContext(): Promise<NumerengGpuContext | null> {
  shared ??= createContext().then((context) => {
    // A refused adapter is retried by the next caller rather than cached as permanent.
    if (!context) shared = null;
    return context;
  });
  return shared;
}

/** Drops a context whose device was lost so the next acquire creates a fresh one. */
export function releaseNumerengGpuContext(context: NumerengGpuContext | null): void {
  if (context && current === context) {
    current = null;
    shared = null;
  }
}

// --------------------------------------------------------------------------- #
// Creation queue
// --------------------------------------------------------------------------- #

/** Main-thread time chart creations may take in one task before the rest wait for the next. */
const CREATE_BUDGET_MS = 8;

const createQueue: (() => Promise<void>)[] = [];
let draining = false;

/** Runs `run` in a new task, ahead of timers, so painting and input get in between. */
function nextTask(run: () => void): void {
  const channel = new MessageChannel();
  channel.port1.onmessage = () => run();
  channel.port2.postMessage(null);
}

async function drainCreates(): Promise<void> {
  const started = performance.now();
  for (let job = createQueue.shift(); job; job = createQueue.shift()) {
    await job();
    if (createQueue.length > 0 && performance.now() - started > CREATE_BUDGET_MS) {
      nextTask(() => void drainCreates());
      return;
    }
  }
  draining = false;
}

/**
 * Runs a chart creation (ChartGPU instance plus first draw) in turn with the page's other
 * charts. A batch of charts mounting together creates as many as fit in `CREATE_BUDGET_MS`
 * per task, so twenty charts landing at once never hold a frame; the first starts at once,
 * so a lone chart draws as early as before. Resolves once `create` has run.
 */
export function queueNumerengGpuCreate(create: () => Promise<void>): Promise<void> {
  return new Promise((resolve) => {
    createQueue.push(() => create().finally(resolve));
    if (draining) return;
    draining = true;
    queueMicrotask(() => void drainCreates());
  });
}

// --------------------------------------------------------------------------- #
// Warm-up
// --------------------------------------------------------------------------- #

let warmed: Promise<void> | null = null;

function nextFrame(): Promise<void> {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

/**
 * Opens the shared device and compiles the line and area pipelines into its cache by
 * drawing one throwaway chart off screen, so the first real chart of the session skips
 * both (tens of milliseconds). Safe to call more than once; a no-op without WebGPU.
 */
export function warmNumerengGpu(): Promise<void> {
  warmed ??= (async () => {
    const context = await acquireNumerengGpuContext();
    if (!context || typeof document === 'undefined') return;
    const host = document.createElement('div');
    host.setAttribute('aria-hidden', 'true');
    Object.assign(host.style, {
      position: 'fixed',
      left: '-64px',
      top: '0',
      width: '32px',
      height: '32px',
      opacity: '0',
      pointerEvents: 'none',
    });
    document.body.append(host);
    try {
      const line: [number, number][] = [
        [0, 0],
        [1, 1],
      ];
      // The options real charts use where they decide the pipeline (antialias, LOD).
      const option: ChartGPUOptions = {
        animation: false,
        antialias: true,
        performance: { lod: 'strict' },
        legend: { show: false },
        tooltip: { show: false },
        series: [
          { type: 'area', data: line },
          { type: 'line', data: line },
        ],
      };
      const chart = await ChartGPU.create(host, option, context);
      chart.renderFrame();
      await nextFrame();
      chart.dispose();
    } catch {
      // A failed warm-up only means the first chart compiles its own pipelines.
    } finally {
      host.remove();
    }
  })();
  return warmed;
}
