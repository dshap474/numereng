/**
 * App-wide performance benchmark and hill-climbing suite for numereng (Viz + DB API).
 *
 * Covers five end-to-end tracks with `--save` / `--compare` regression diffs:
 *   - features    Features discovery, panel overview, column profiling, wide parquet queries, chart bundles
 *   - discovery   Ops runs, strategy types, backtest-engine runs/replays, signals, corpus, catalog
 *   - dashboards  Live dashboard & extension routes (execution-simulator, bond-market, crypto-xs, amt-btc, etc.)
 *   - bundle      Web first-load JS/CSS budget, eager extension API overhead, duplicate KaTeX chunks, lazy chunks
 *   - routes      Headless Chromium route loads + interactive flows (readyMs, maxLongTaskMs, CLS, transfer KiB)
 *
 * USAGE:
 *   pnpm bench:app                                            # all 5 tracks against live PC API
 *   pnpm bench:app --track features,discovery,dashboards      # API tracks only
 *   pnpm bench:app --track bundle                             # built Vite bundle analysis only
 *   pnpm bench:app --track routes                             # headless Chromium route & interaction bench
 *   pnpm bench:app --api-url http://127.0.0.1:8014            # target local DB API
 *   pnpm bench:app --save .dev/app-bench-baseline.json        # save baseline JSON
 *   pnpm bench:app --compare .dev/app-bench-baseline.json     # diff current vs saved baseline
 *   pnpm bench:app --filter "bond|features|catalog"           # regex filter on id / track / name
 *   pnpm bench:app --quick                                    # fewer repeat samples for rapid iteration
 *   pnpm bench:app --json                                     # machine-readable JSON only
 */

// --------------------------------------------------------------------------- #
// Imports
// --------------------------------------------------------------------------- #

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { gzipSync } from 'node:zlib';
import { preview } from 'vite';

// --------------------------------------------------------------------------- #
// Types
// --------------------------------------------------------------------------- #

export type AppTrack = 'features' | 'discovery' | 'dashboards' | 'bundle' | 'routes';

export interface AppBenchMetric {
  id: string;
  track: AppTrack;
  name: string;
  unit: 'ms' | 'kib';
  /** Primary hillclimb score (lower is better): warm median ms for API, KiB for bundle, readyMs for routes. */
  value: number;
  coldMs?: number;
  warmMs?: number;
  p95Ms?: number;
  rawBytes?: number;
  wireBytes?: number;
  status?: number;
  maxLongTaskMs?: number;
  totalLongTaskMs?: number;
  cls?: number;
  apiRequests?: number;
  domElements?: number;
  note?: string;
}

export interface AppBenchReport {
  timestamp: string;
  nodeVersion: string;
  apiUrl: string;
  webUrl: string | null;
  tracks: AppTrack[];
  mode: 'quick' | 'standard';
  trackGeomMeans: Partial<Record<AppTrack, number>>;
  apiColdGeomMeanMs: number;
  apiWarmGeomMeanMs: number;
  results: Record<string, AppBenchMetric>;
}

export interface AppBenchOptions {
  tracks?: AppTrack[];
  filter?: RegExp;
  apiUrl?: string;
  webUrl?: string;
  quick?: boolean;
  json?: boolean;
  savePath?: string;
  comparePath?: string;
}

interface ApiSpec {
  id: string;
  track: 'features' | 'discovery' | 'dashboards';
  name: string;
  path: string;
  method?: 'GET' | 'POST';
  body?: unknown;
  timeoutMs?: number;
}

interface PlaywrightPage {
  addInitScript(fn: () => void): Promise<void>;
  on(event: string, listener: (...args: unknown[]) => void): void;
  goto(
    url: string,
    options?: { waitUntil?: 'domcontentloaded' | 'load' | 'networkidle'; timeout?: number },
  ): Promise<unknown>;
  waitForLoadState(
    state?: 'load' | 'domcontentloaded' | 'networkidle',
    options?: { timeout?: number },
  ): Promise<void>;
  waitForTimeout(ms: number): Promise<void>;
  waitForURL(predicate: (url: URL) => boolean, options: { timeout: number }): Promise<void>;
  evaluate<R>(fn: () => R): Promise<R>;
  locator(selector: string): {
    first(): {
      isVisible(options?: { timeout?: number }): Promise<boolean>;
      click(options?: { timeout?: number }): Promise<void>;
      waitFor(options: { state: 'visible'; timeout: number }): Promise<void>;
    };
  };
}

interface PlaywrightContext {
  newPage(): Promise<PlaywrightPage>;
  close(): Promise<void>;
}

interface PlaywrightBrowser {
  newContext(options: { viewport: { width: number; height: number } }): Promise<PlaywrightContext>;
  close(): Promise<void>;
}

interface PlaywrightModule {
  chromium: {
    launch(options: { headless: boolean }): Promise<PlaywrightBrowser>;
  };
}

// --------------------------------------------------------------------------- #
// Constants & Paths
// --------------------------------------------------------------------------- #

const ALL_TRACKS: readonly AppTrack[] = ['features', 'discovery', 'dashboards', 'bundle', 'routes'];
const DEFAULT_API_URL = process.env.VIZ_API_URL ?? 'http://127.0.0.1:8502';
const KIB = 1024;

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const NUMERENG_UI_ROOT = resolve(THIS_DIR, '..');
const WEB_ROOT = resolve(NUMERENG_UI_ROOT, '..', 'web');
const WEB_DIST_DIR = join(WEB_ROOT, 'dist');

// --------------------------------------------------------------------------- #
// Statistics helpers
// --------------------------------------------------------------------------- #

function median(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1
    ? (sorted[mid] as number)
    : ((sorted[mid - 1] as number) + (sorted[mid] as number)) / 2;
}

function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx] as number;
}

function geomMean(values: readonly number[]): number {
  const positives = values.filter((v) => v > 0);
  if (positives.length === 0) return 0;
  let logSum = 0;
  for (const v of positives) logSum += Math.log(v);
  return Number(Math.exp(logSum / positives.length).toFixed(3));
}

function round1(value: number): number {
  return Number(value.toFixed(1));
}

function round2(value: number): number {
  return Number(value.toFixed(2));
}

function matchesFilter(id: string, track: AppTrack, name: string, filter?: RegExp): boolean {
  if (!filter) return true;
  return filter.test(id) || filter.test(track) || filter.test(name);
}

// --------------------------------------------------------------------------- #
// HTTP Benchmarking (Tracks 1, 2, 3)
// --------------------------------------------------------------------------- #

interface HttpSample {
  status: number;
  durationMs: number;
  rawBytes: number;
  wireBytes: number;
  text: string;
}

async function fetchTimed(
  apiUrl: string,
  path: string,
  options: { method?: 'GET' | 'POST'; body?: unknown; timeoutMs?: number } = {},
): Promise<HttpSample> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), options.timeoutMs ?? 25_000);
  const headers: Record<string, string> = { 'Accept-Encoding': 'gzip' };
  const payload = options.body !== undefined ? JSON.stringify(options.body) : undefined;
  if (payload !== undefined) headers['Content-Type'] = 'application/json';

  const start = performance.now();
  try {
    const response = await fetch(`${apiUrl.replace(/\/+$/, '')}${path}`, {
      method: options.method ?? 'GET',
      headers,
      body: payload ?? null,
      signal: controller.signal,
    });
    const text = await response.text();
    const durationMs = performance.now() - start;
    const rawBytes = Buffer.byteLength(text, 'utf8');
    const contentLength = response.headers.get('content-length');
    const contentEncoding = response.headers.get('content-encoding') ?? '';
    const wireBytes =
      contentLength && Number.isFinite(Number(contentLength))
        ? Number(contentLength)
        : contentEncoding.includes('gzip')
          ? gzipSync(Buffer.from(text, 'utf8'), { level: 6 }).byteLength
          : rawBytes;
    return { status: response.status, durationMs, rawBytes, wireBytes, text };
  } catch (error) {
    return {
      status: 0,
      durationMs: performance.now() - start,
      rawBytes: 0,
      wireBytes: 0,
      text: error instanceof Error ? error.message : String(error),
    };
  } finally {
    clearTimeout(timeout);
  }
}

async function discoverLatestBacktestRunPath(apiUrl: string): Promise<string | null> {
  const sample = await fetchTimed(apiUrl, '/api/backtest-engine/runs?limit=5', {
    timeoutMs: 10_000,
  });
  if (sample.status !== 200) return null;
  try {
    const parsed = JSON.parse(sample.text) as {
      runs?: Array<{ family?: string; version?: string; preset?: string; run_id?: string }>;
    };
    const first = parsed.runs?.[0];
    if (first?.family && first.version && first.preset && first.run_id) {
      return `/api/backtest-engine/runs/${first.family}/${first.version}/${first.preset}/${first.run_id}`;
    }
  } catch {
    return null;
  }
  return null;
}

async function buildApiSpecs(
  apiUrl: string,
  activeTracks: ReadonlySet<AppTrack>,
): Promise<ApiSpec[]> {
  const specs: ApiSpec[] = [];

  if (activeTracks.has('features')) {
    specs.push(
      { id: 'features:list', track: 'features', name: 'GET /api/features', path: '/api/features' },
      {
        id: 'features:overview:crypto',
        track: 'features',
        name: 'GET /api/features/overview/…/crypto',
        path: '/api/features/overview/1d/cross_sectional/crypto/data.parquet',
      },
      {
        id: 'features:overview:cross_asset',
        track: 'features',
        name: 'GET /api/features/overview/…/cross_asset',
        path: '/api/features/overview/1d/cross_sectional/cross_asset/data.parquet',
      },
      {
        id: 'features:profile:cross_asset',
        track: 'features',
        name: 'GET /api/features/profile/…/cross_asset',
        path: '/api/features/profile/1d/cross_sectional/cross_asset/data.parquet',
      },
      {
        id: 'features:profile:crypto',
        track: 'features',
        name: 'GET /api/features/profile/…/crypto',
        path: '/api/features/profile/1d/cross_sectional/crypto/data.parquet',
      },
      {
        id: 'features:query:crypto:100',
        track: 'features',
        name: 'GET /api/datasets/features/query/…/crypto?limit=100',
        path: '/api/datasets/features/query/1d/cross_sectional/crypto/data.parquet?limit=100',
      },
      {
        id: 'features:chart-bundle:crypto',
        track: 'features',
        name: 'POST /api/features/chart-bundle/…/crypto',
        path: '/api/features/chart-bundle/1d/cross_sectional/crypto/data.parquet',
        method: 'POST',
        body: { charts: [] },
      },
    );
  }

  if (activeTracks.has('discovery')) {
    const latestRunPath = await discoverLatestBacktestRunPath(apiUrl);
    specs.push(
      {
        id: 'discovery:ops:runs',
        track: 'discovery',
        name: 'GET /api/ops/runs',
        path: '/api/ops/runs',
      },
      {
        id: 'discovery:backtests:types',
        track: 'discovery',
        name: 'GET /api/backtests/strategy-types',
        path: '/api/backtests/strategy-types',
      },
      {
        id: 'discovery:backtest-engine:runs',
        track: 'discovery',
        name: 'GET /api/backtest-engine/runs',
        path: '/api/backtest-engine/runs',
      },
      ...(latestRunPath
        ? [
            {
              id: 'discovery:backtest-engine:replay',
              track: 'discovery' as const,
              name: 'GET /api/backtest-engine/runs/{latest}',
              path: latestRunPath,
            },
          ]
        : []),
      {
        id: 'discovery:signals:list',
        track: 'discovery',
        name: 'GET /api/signals',
        path: '/api/signals',
      },
      {
        id: 'discovery:corpus:sources',
        track: 'discovery',
        name: 'GET /api/research/corpus/sources',
        path: '/api/research/corpus/sources',
      },
      {
        id: 'discovery:corpus:wiki',
        track: 'discovery',
        name: 'GET /api/research/corpus/wiki',
        path: '/api/research/corpus/wiki',
      },
      {
        id: 'discovery:catalog:raw-summary',
        track: 'discovery',
        name: 'GET /api/catalog/logical (raw summary)',
        path: '/api/catalog/logical?kind=dataset&layer=raw&summary=true&offset=0',
      },
      {
        id: 'discovery:catalog:derived',
        track: 'discovery',
        name: 'GET /api/catalog/logical (derived)',
        path: '/api/catalog/logical?kind=dataset&layer=derived&summary=false&offset=0',
      },
      {
        id: 'discovery:catalog:overview',
        track: 'discovery',
        name: 'GET /api/catalog/overview',
        path: '/api/catalog/overview',
      },
    );
  }

  if (activeTracks.has('dashboards')) {
    specs.push(
      {
        id: 'dashboards:exec-sim:assets',
        track: 'dashboards',
        name: 'GET /api/execution-simulator/assets',
        path: '/api/execution-simulator/assets',
      },
      {
        id: 'dashboards:bond-market',
        track: 'dashboards',
        name: 'GET /api/bond-market',
        path: '/api/bond-market',
      },
      {
        id: 'dashboards:robinhood:screener',
        track: 'dashboards',
        name: 'GET /api/robinhood-chain/screener',
        path: '/api/robinhood-chain/screener',
      },
      {
        id: 'dashboards:amt-btc:overview',
        track: 'dashboards',
        name: 'GET /api/research/amt-btc/strategy-overview',
        path: '/api/research/amt-btc/strategy-overview',
      },
      {
        id: 'dashboards:crypto-xs:snapshot',
        track: 'dashboards',
        name: 'GET /api/crypto-xs/snapshot',
        path: '/api/crypto-xs/snapshot',
      },
      {
        id: 'dashboards:crypto-xs:universe',
        track: 'dashboards',
        name: 'GET /api/crypto-xs/universe',
        path: '/api/crypto-xs/universe',
      },
      {
        id: 'dashboards:fomo:feed',
        track: 'dashboards',
        name: 'GET /api/fomo-tracker/feed',
        path: '/api/fomo-tracker/feed',
      },
      {
        id: 'dashboards:fomo:live-trader',
        track: 'dashboards',
        name: 'GET /api/fomo-tracker/live-trader',
        path: '/api/fomo-tracker/live-trader',
      },
    );
  }

  return specs;
}

async function runApiTrack(
  apiUrl: string,
  specs: readonly ApiSpec[],
  options: { quick: boolean; filter?: RegExp | undefined },
): Promise<AppBenchMetric[]> {
  const warmSamples = options.quick ? 2 : 3;
  const out: AppBenchMetric[] = [];
  for (const spec of specs) {
    if (!matchesFilter(spec.id, spec.track, spec.name, options.filter)) continue;
    const sample = async () => {
      const result = await fetchTimed(apiUrl, spec.path, {
        method: spec.method ?? 'GET',
        body: spec.body,
        timeoutMs: spec.timeoutMs ?? 25_000,
      });
      if (result.status !== 200) throw new Error(`${spec.id}: HTTP ${result.status}`);
      return result;
    };
    const first = await sample();
    const warmDurations: number[] = [];
    let lastSample = first;
    for (let i = 0; i < warmSamples; i += 1) {
      lastSample = await sample();
      warmDurations.push(lastSample.durationMs);
    }
    const warmMs = round1(median(warmDurations));
    const p95Ms = round1(percentile([first.durationMs, ...warmDurations], 95));
    const coldMs = round1(first.durationMs);
    out.push({
      id: spec.id,
      track: spec.track,
      name: spec.name,
      unit: 'ms',
      value: warmMs,
      coldMs,
      warmMs,
      p95Ms,
      rawBytes: lastSample.rawBytes,
      wireBytes: lastSample.wireBytes,
      status: lastSample.status,
    });
  }
  return out;
}

// --------------------------------------------------------------------------- #
// Bundle Benchmarking (Track 4)
// --------------------------------------------------------------------------- #

function collectFirstLoadHrefs(html: string): Array<{ href: string; kind: 'js' | 'css' }> {
  const hrefs: Array<{ href: string; kind: 'js' | 'css' }> = [];
  for (const [, attrs] of html.matchAll(/<script\b([^>]*)>/g)) {
    if (!attrs || !/type=["']module["']/.test(attrs)) continue;
    const src = attrs.match(/\bsrc=["']([^"']+)["']/);
    if (src?.[1]) hrefs.push({ href: src[1], kind: 'js' });
  }
  for (const [, attrs] of html.matchAll(/<link\b([^>]*)>/g)) {
    if (!attrs) continue;
    const rel = attrs.match(/\brel=["']([^"']+)["']/)?.[1];
    const href = attrs.match(/\bhref=["']([^"']+)["']/)?.[1];
    if (!href) continue;
    if (rel === 'modulepreload') hrefs.push({ href, kind: 'js' });
    else if (rel === 'stylesheet') hrefs.push({ href, kind: 'css' });
  }
  return hrefs;
}

function runBundleTrack(filter?: RegExp): AppBenchMetric[] {
  const indexPath = join(WEB_DIST_DIR, 'index.html');
  const assetsDir = join(WEB_DIST_DIR, 'assets');
  if (!existsSync(indexPath) || !existsSync(assetsDir)) {
    return [
      {
        id: 'bundle:missing',
        track: 'bundle',
        name: 'dist/ missing (run pnpm --dir apps/viz/web build)',
        unit: 'kib',
        value: 0,
        note: 'missing dist/',
      },
    ];
  }

  const html = readFileSync(indexPath, 'utf8');
  const hrefs = collectFirstLoadHrefs(html);
  let firstLoadJsBytes = 0;
  let firstLoadCssBytes = 0;
  let firstLoadExtApiBytes = 0;
  let firstLoadExtApiCount = 0;

  for (const { href, kind } of hrefs) {
    const rel = href.replace(/^\/+/, '');
    const filePath = join(WEB_DIST_DIR, rel);
    if (!existsSync(filePath)) continue;
    const gz = gzipSync(readFileSync(filePath)).byteLength;
    if (kind === 'js') {
      firstLoadJsBytes += gz;
      if (rel.includes('extension-api-')) {
        firstLoadExtApiBytes += gz;
        firstLoadExtApiCount += 1;
      }
    } else {
      firstLoadCssBytes += gz;
    }
  }

  const assetFiles = readdirSync(assetsDir).filter((file) => file.endsWith('.js'));
  const jsChunkGzip: Array<{ file: string; raw: number; gz: number }> = [];
  const katexChunks: Array<{ file: string; gz: number }> = [];
  let totalDistJsGz = 0;

  for (const file of assetFiles) {
    const content = readFileSync(join(assetsDir, file));
    const gz = gzipSync(content).byteLength;
    totalDistJsGz += gz;
    jsChunkGzip.push({ file, raw: content.byteLength, gz });
    if (/^katex-.*\.js$/.test(file)) {
      katexChunks.push({ file, gz });
    }
  }

  katexChunks.sort((a, b) => b.gz - a.gz);
  const duplicateKatexGz = katexChunks.slice(1).reduce((sum, item) => sum + item.gz, 0);

  jsChunkGzip.sort((a, b) => b.gz - a.gz);
  const top10LazyGz = jsChunkGzip.slice(0, 10).reduce((sum, item) => sum + item.gz, 0);

  const candidates: AppBenchMetric[] = [
    {
      id: 'bundle:first-load-js',
      track: 'bundle',
      name: 'First-load JS (gzip, budget 150 KiB)',
      unit: 'kib',
      value: round2(firstLoadJsBytes / KIB),
      wireBytes: firstLoadJsBytes,
    },
    {
      id: 'bundle:first-load-ext-api',
      track: 'bundle',
      name: 'First-load eager extension-api chunks (gzip)',
      unit: 'kib',
      value: round2(firstLoadExtApiBytes / KIB),
      wireBytes: firstLoadExtApiBytes,
      note: `${firstLoadExtApiCount} chunks`,
    },
    {
      id: 'bundle:duplicate-katex',
      track: 'bundle',
      name: 'Duplicate KaTeX JS chunks (gzip wasted)',
      unit: 'kib',
      value: round2(duplicateKatexGz / KIB),
      wireBytes: duplicateKatexGz,
      note: `${katexChunks.length} katex chunk(s)`,
    },
    {
      id: 'bundle:first-load-css',
      track: 'bundle',
      name: 'First-load CSS (gzip)',
      unit: 'kib',
      value: round2(firstLoadCssBytes / KIB),
      wireBytes: firstLoadCssBytes,
    },
    {
      id: 'bundle:top10-js',
      track: 'bundle',
      name: 'Top-10 largest JS chunks sum (gzip)',
      unit: 'kib',
      value: round2(top10LazyGz / KIB),
      wireBytes: top10LazyGz,
    },
    {
      id: 'bundle:total-js',
      track: 'bundle',
      name: 'All dist JS chunks sum (gzip)',
      unit: 'kib',
      value: round2(totalDistJsGz / KIB),
      wireBytes: totalDistJsGz,
      note: `${assetFiles.length} chunks`,
    },
  ];

  return candidates.filter((item) => matchesFilter(item.id, item.track, item.name, filter));
}

// --------------------------------------------------------------------------- #
// Headless Chromium Route & Interaction Benchmarking (Track 5)
// --------------------------------------------------------------------------- #

const BENCH_ROUTES: readonly { id: string; name: string; path: string }[] = [
  { id: 'route:home', name: 'Route / (Home)', path: '/' },
  { id: 'route:catalog', name: 'Route /catalog (Data Lake Map)', path: '/catalog' },
  { id: 'route:features', name: 'Route /features (Features Workspace)', path: '/features' },
  { id: 'route:signals', name: 'Route /signals (Signals)', path: '/signals' },
  { id: 'route:strategies', name: 'Route /strategies (Strategies)', path: '/strategies' },
  {
    id: 'route:backtest-engine',
    name: 'Route /backtest-engine (Engine)',
    path: '/backtest-engine',
  },
  { id: 'route:ops', name: 'Route /ops/runs (Ops Runs)', path: '/ops/runs' },
  { id: 'route:corpus', name: 'Route /corpus/wiki (Corpus Wiki)', path: '/corpus/wiki' },
  { id: 'route:docs', name: 'Route /docs (Docs)', path: '/docs' },
  {
    id: 'route:bond-market',
    name: 'Route /dashboards/bond-market',
    path: '/dashboards/bond-market',
  },
];

async function ensurePreviewServer(
  apiUrl: string,
  explicitWebUrl?: string,
): Promise<{ webUrl: string; stop: () => Promise<void> }> {
  if (explicitWebUrl) {
    return { webUrl: explicitWebUrl.replace(/\/+$/, ''), stop: async () => {} };
  }
  const target = { target: apiUrl, changeOrigin: true };
  const server = await preview({
    root: WEB_ROOT,
    logLevel: 'error',
    preview: { host: '127.0.0.1', port: 0, proxy: { '/api': target, '/health': target } },
  });
  const url = server.resolvedUrls?.local[0];
  if (!url) {
    await server.close();
    throw new Error('Vite preview did not report a local URL');
  }
  return { webUrl: url.replace(/\/+$/, ''), stop: () => server.close() };
}

async function loadPlaywright(): Promise<PlaywrightModule> {
  const entry = join(WEB_ROOT, 'node_modules', '@playwright', 'test', 'index.mjs');
  if (!existsSync(entry)) {
    throw new Error(`Playwright not found at ${entry}`);
  }
  const mod = (await import(pathToFileURL(entry).href)) as unknown as PlaywrightModule;
  return mod;
}

async function measureBrowserRoute(
  browser: PlaywrightBrowser,
  webUrl: string,
  spec: { id: string; name: string; path: string },
): Promise<AppBenchMetric> {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  let apiRequests = 0;
  let apiTransferBytes = 0;

  await page.addInitScript(() => {
    const win = window as unknown as { __benchLongTasks?: number[]; __benchCls?: number };
    win.__benchLongTasks = [];
    win.__benchCls = 0;
    try {
      new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          win.__benchLongTasks?.push(entry.duration);
        }
      }).observe({ type: 'longtask', buffered: true });
    } catch {
      // Unsupported in older runtimes.
    }
    try {
      new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          const shift = entry as unknown as { hadRecentInput?: boolean; value?: number };
          if (!shift.hadRecentInput && typeof shift.value === 'number') {
            win.__benchCls = (win.__benchCls ?? 0) + shift.value;
          }
        }
      }).observe({ type: 'layout-shift', buffered: true });
    } catch {
      // Unsupported in older runtimes.
    }
  });

  page.on('response', (rawResponse: unknown) => {
    const resp = rawResponse as { url: () => string; headers: () => Record<string, string> };
    const pathname = new URL(resp.url()).pathname;
    if (!pathname.startsWith('/api/') && pathname !== '/health') return;
    apiRequests += 1;
    const len = Number(resp.headers()['content-length'] ?? 0);
    if (Number.isFinite(len) && len > 0) apiTransferBytes += len;
  });

  const startedAt = performance.now();
  await page.goto(`${webUrl}${spec.path}`, { waitUntil: 'domcontentloaded', timeout: 25_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 });
  await page.waitForTimeout(250);
  const readyMs = round1(performance.now() - startedAt - 250);

  const metrics = await page.evaluate(() => {
    const win = window as unknown as { __benchLongTasks?: number[]; __benchCls?: number };
    const tasks = win.__benchLongTasks ?? [];
    const maxTask = tasks.length > 0 ? Math.max(...tasks) : 0;
    const totalTask = tasks.reduce((sum, v) => sum + v, 0);
    return {
      domElements: document.querySelectorAll('*').length,
      maxLongTaskMs: Math.round(maxTask),
      totalLongTaskMs: Math.round(totalTask),
      cls: Number((win.__benchCls ?? 0).toFixed(4)),
    };
  });

  await context.close();
  return {
    id: spec.id,
    track: 'routes',
    name: spec.name,
    unit: 'ms',
    value: readyMs,
    wireBytes: apiTransferBytes,
    apiRequests,
    domElements: metrics.domElements,
    maxLongTaskMs: metrics.maxLongTaskMs,
    totalLongTaskMs: metrics.totalLongTaskMs,
    cls: metrics.cls,
  };
}

async function measureCatalogInteraction(
  browser: PlaywrightBrowser,
  webUrl: string,
): Promise<AppBenchMetric> {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  await page.addInitScript(() => {
    const win = window as unknown as { __benchLongTasks?: number[] };
    win.__benchLongTasks = [];
    try {
      new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          win.__benchLongTasks?.push(entry.duration);
        }
      }).observe({ type: 'longtask', buffered: true });
    } catch {
      // Ignore.
    }
  });
  await page.goto(`${webUrl}/catalog`, { waitUntil: 'domcontentloaded', timeout: 25_000 });
  await page.waitForLoadState('networkidle', { timeout: 15_000 }).catch(() => undefined);
  await page.evaluate(() => {
    const win = window as unknown as { __benchLongTasks?: number[] };
    win.__benchLongTasks = [];
  });

  const t0 = performance.now();
  const compact = page.locator('[role="combobox"][aria-label="Data layer"]').first();
  for (const layer of ['Derived', 'Raw']) {
    if (await compact.isVisible()) {
      await compact.click();
      await page.locator(`role=option[name="${layer}"s]`).first().click();
    } else {
      await page
        .locator(`[role="radiogroup"][aria-label="Data layer"] >> role=radio[name="${layer}"s]`)
        .first()
        .click();
    }
    await page.waitForURL((url) => url.searchParams.get('layer') === layer.toLowerCase(), {
      timeout: 10_000,
    });
    await page.waitForLoadState('networkidle', { timeout: 10_000 });
    await page
      .locator('nav[aria-label="Data logical catalog"]')
      .first()
      .waitFor({ state: 'visible', timeout: 10_000 });
  }
  const elapsedMs = round1(performance.now() - t0);
  const maxLongTaskMs = await page.evaluate(() => {
    const win = window as unknown as { __benchLongTasks?: number[] };
    const tasks = win.__benchLongTasks ?? [];
    return Math.round(tasks.length > 0 ? Math.max(...tasks) : 0);
  });
  await context.close();
  return {
    id: 'route:interact:catalog-layer-roundtrip',
    track: 'routes',
    name: 'Interact /catalog Raw↔Derived layer switch',
    unit: 'ms',
    value: elapsedMs,
    maxLongTaskMs,
  };
}

async function runRoutesTrack(
  apiUrl: string,
  options: { webUrl?: string | undefined; filter?: RegExp | undefined },
): Promise<{ webUrl: string; metrics: AppBenchMetric[] }> {
  const { webUrl, stop } = await ensurePreviewServer(apiUrl, options.webUrl);
  const metrics: AppBenchMetric[] = [];
  let browser: PlaywrightBrowser | undefined;
  try {
    const pw = await loadPlaywright();
    browser = await pw.chromium.launch({ headless: true });
    for (const spec of BENCH_ROUTES) {
      if (!matchesFilter(spec.id, 'routes', spec.name, options.filter)) continue;
      metrics.push(await measureBrowserRoute(browser, webUrl, spec));
    }
    if (
      matchesFilter(
        'route:interact:catalog-layer-roundtrip',
        'routes',
        'Interact /catalog Raw↔Derived layer switch',
        options.filter,
      )
    ) {
      metrics.push(await measureCatalogInteraction(browser, webUrl));
    }
  } finally {
    try {
      await browser?.close();
    } finally {
      await stop();
    }
  }
  return { webUrl, metrics };
}

// --------------------------------------------------------------------------- #
// Runner
// --------------------------------------------------------------------------- #

export async function runAppBenchmarks(options: AppBenchOptions = {}): Promise<AppBenchReport> {
  const tracks = options.tracks && options.tracks.length > 0 ? options.tracks : [...ALL_TRACKS];
  const active = new Set<AppTrack>(tracks);
  const apiUrl = options.apiUrl ?? DEFAULT_API_URL;
  const quick = Boolean(options.quick);

  const allMetrics: AppBenchMetric[] = [];
  const apiSpecs = await buildApiSpecs(apiUrl, active);
  if (apiSpecs.length > 0) {
    allMetrics.push(...(await runApiTrack(apiUrl, apiSpecs, { quick, filter: options.filter })));
  }

  if (active.has('bundle')) {
    allMetrics.push(...runBundleTrack(options.filter));
  }

  let resolvedWebUrl: string | null = options.webUrl ?? null;
  if (active.has('routes')) {
    const routeRun = await runRoutesTrack(apiUrl, {
      webUrl: options.webUrl,
      filter: options.filter,
    });
    resolvedWebUrl = routeRun.webUrl;
    allMetrics.push(...routeRun.metrics);
  }

  const results: Record<string, AppBenchMetric> = {};
  for (const metric of allMetrics) {
    results[metric.id] = metric;
  }

  const trackGeomMeans: Partial<Record<AppTrack, number>> = {};
  for (const track of tracks) {
    const values = allMetrics.filter((m) => m.track === track && m.value > 0).map((m) => m.value);
    if (values.length > 0) trackGeomMeans[track] = geomMean(values);
  }

  const apiMetrics = allMetrics.filter(
    (m) => m.track === 'features' || m.track === 'discovery' || m.track === 'dashboards',
  );
  const apiColdGeomMeanMs = geomMean(apiMetrics.map((m) => m.coldMs ?? 0));
  const apiWarmGeomMeanMs = geomMean(apiMetrics.map((m) => m.warmMs ?? 0));

  return {
    timestamp: new Date().toISOString(),
    nodeVersion: process.version,
    apiUrl,
    webUrl: resolvedWebUrl,
    tracks,
    mode: quick ? 'quick' : 'standard',
    trackGeomMeans,
    apiColdGeomMeanMs,
    apiWarmGeomMeanMs,
    results,
  };
}

// --------------------------------------------------------------------------- #
// Formatting & CLI
// --------------------------------------------------------------------------- #

function padRight(text: string, width: number): string {
  return text.length >= width ? text : text + ' '.repeat(width - text.length);
}

function padLeft(text: string, width: number): string {
  return text.length >= width ? text : ' '.repeat(width - text.length) + text;
}

function fmtValue(value: number, unit: 'ms' | 'kib'): string {
  return unit === 'kib' ? `${value.toFixed(2)}KiB` : `${value.toFixed(1)}ms`;
}

function fmtBytes(bytes?: number): string {
  if (bytes === undefined || bytes === 0) return '-';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)}MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}KB`;
  return `${bytes}B`;
}

function printReport(report: AppBenchReport, baseline?: AppBenchReport): void {
  const width = baseline ? 124 : 114;
  console.log(
    `\nnumereng app benchmark (${report.mode}, tracks=${report.tracks.join(',')}, api=${report.apiUrl})`,
  );
  console.log('='.repeat(width));

  if (baseline) {
    console.log(
      `${padRight('Benchmark', 48)} ${padLeft('Base', 10)} ${padLeft('Now', 10)} ${padLeft('Speedup', 9)} ${padLeft('Cold B->N', 19)} ${padLeft('Wire', 9)}  Details`,
    );
  } else {
    console.log(
      `${padRight('Benchmark', 48)} ${padLeft('Primary', 10)} ${padLeft('Cold', 10)} ${padLeft('Raw', 9)} ${padLeft('Wire', 9)}  Details`,
    );
  }
  console.log('-'.repeat(width));

  for (const track of ALL_TRACKS) {
    const rows = Object.values(report.results).filter((r) => r.track === track);
    if (rows.length === 0) continue;
    console.log(`\n[${track}]`);
    for (const row of rows) {
      const label = row.name.length > 47 ? `${row.name.slice(0, 44)}...` : row.name;
      const detailsParts: string[] = [];
      if (row.maxLongTaskMs !== undefined) detailsParts.push(`maxTask=${row.maxLongTaskMs}ms`);
      if (row.cls !== undefined) detailsParts.push(`cls=${row.cls.toFixed(3)}`);
      if (row.apiRequests !== undefined) detailsParts.push(`reqs=${row.apiRequests}`);
      if (row.domElements !== undefined) detailsParts.push(`dom=${row.domElements}`);
      if (row.note) detailsParts.push(row.note);
      const details = detailsParts.join(' ');

      const base = baseline?.results[row.id];
      if (baseline) {
        if (base) {
          const speedup =
            row.value > 0 && base.value > 0
              ? `${(base.value / row.value).toFixed(2)}x`
              : base.value > 0 && row.value === 0
                ? 'inf'
                : '1.00x';
          const marker =
            base.value > 0 && (row.value === 0 || base.value / row.value >= 1.05)
              ? '+'
              : base.value > 0 && row.value > base.value * 1.05
                ? '!'
                : ' ';
          const coldDiff =
            base.coldMs !== undefined && row.coldMs !== undefined
              ? `${base.coldMs.toFixed(0)}->${row.coldMs.toFixed(0)}ms`
              : '-';
          console.log(
            `${marker}${padRight(label, 47)} ${padLeft(fmtValue(base.value, base.unit), 10)} ${padLeft(fmtValue(row.value, row.unit), 10)} ${padLeft(speedup, 9)} ${padLeft(coldDiff, 19)} ${padLeft(fmtBytes(row.wireBytes), 9)}  ${details}`,
          );
        } else {
          console.log(
            ` ${padRight(label, 47)} ${padLeft('-', 10)} ${padLeft(fmtValue(row.value, row.unit), 10)} ${padLeft('new', 9)} ${padLeft('-', 19)} ${padLeft(fmtBytes(row.wireBytes), 9)}  ${details}`,
          );
        }
      } else {
        const coldStr = row.coldMs !== undefined ? `${row.coldMs.toFixed(1)}ms` : '-';
        console.log(
          `${padRight(label, 48)} ${padLeft(fmtValue(row.value, row.unit), 10)} ${padLeft(coldStr, 10)} ${padLeft(fmtBytes(row.rawBytes), 9)} ${padLeft(fmtBytes(row.wireBytes), 9)}  ${details}`,
        );
      }
    }
  }

  console.log(`\n${'='.repeat(width)}`);
  if (baseline) {
    const sharedApiIds = Object.keys(report.results).filter((id) => {
      const r = report.results[id];
      const b = baseline.results[id];
      return (
        r && b && (r.track === 'features' || r.track === 'discovery' || r.track === 'dashboards')
      );
    });
    if (sharedApiIds.length > 0) {
      const baseCold = geomMean(sharedApiIds.map((id) => baseline.results[id]?.coldMs ?? 0));
      const curCold = geomMean(sharedApiIds.map((id) => report.results[id]?.coldMs ?? 0));
      const baseWarm = geomMean(sharedApiIds.map((id) => baseline.results[id]?.warmMs ?? 0));
      const curWarm = geomMean(sharedApiIds.map((id) => report.results[id]?.warmMs ?? 0));
      console.log(
        `API Geom Mean (${sharedApiIds.length} shared): cold ${baseCold.toFixed(1)}ms -> ${curCold.toFixed(1)}ms (${(baseCold / Math.max(curCold, 0.1)).toFixed(2)}x) | warm ${baseWarm.toFixed(1)}ms -> ${curWarm.toFixed(1)}ms (${(baseWarm / Math.max(curWarm, 0.1)).toFixed(2)}x)`,
      );
    }
    const sharedRouteIds = Object.keys(report.results).filter((id) => {
      const r = report.results[id];
      const b = baseline.results[id];
      return r && b && r.track === 'routes';
    });
    if (sharedRouteIds.length > 0) {
      const baseRoute = geomMean(sharedRouteIds.map((id) => baseline.results[id]?.value ?? 0));
      const curRoute = geomMean(sharedRouteIds.map((id) => report.results[id]?.value ?? 0));
      console.log(
        `Routes Geom Mean (${sharedRouteIds.length} shared): ${baseRoute.toFixed(1)}ms -> ${curRoute.toFixed(1)}ms (${(baseRoute / Math.max(curRoute, 0.1)).toFixed(2)}x)`,
      );
    }
  } else {
    console.log(
      `API Geom Mean: cold ${report.apiColdGeomMeanMs.toFixed(1)}ms | warm ${report.apiWarmGeomMeanMs.toFixed(1)}ms`,
    );
  }
  console.log(
    `Track Geom Means: ${Object.entries(report.trackGeomMeans)
      .map(([k, v]) => `${k}=${v}${k === 'bundle' ? 'KiB' : 'ms'}`)
      .join('  ')}\n`,
  );
}

function parseCliArgs(argv: readonly string[]): AppBenchOptions {
  const options: AppBenchOptions = {};
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (!arg || arg === '--') continue;
    if (arg === '--quick') options.quick = true;
    else if (arg === '--json') options.json = true;
    else if (arg === '--track' && argv[i + 1]) {
      const rawTracks = (argv[i + 1] as string)
        .split(',')
        .map((t) => t.trim())
        .filter((t): t is AppTrack => (ALL_TRACKS as readonly string[]).includes(t));
      options.tracks = rawTracks;
      i += 1;
    } else if (arg === '--api-url' && argv[i + 1]) {
      options.apiUrl = argv[i + 1] as string;
      i += 1;
    } else if (arg === '--web-url' && argv[i + 1]) {
      options.webUrl = argv[i + 1] as string;
      i += 1;
    } else if (arg === '--filter' && argv[i + 1]) {
      options.filter = new RegExp(argv[i + 1] as string, 'i');
      i += 1;
    } else if (arg === '--save' && argv[i + 1]) {
      options.savePath = argv[i + 1] as string;
      i += 1;
    } else if (arg === '--compare' && argv[i + 1]) {
      options.comparePath = argv[i + 1] as string;
      i += 1;
    }
  }
  return options;
}

export async function runCli(argv: readonly string[]): Promise<AppBenchReport> {
  const options = parseCliArgs(argv);
  const report = await runAppBenchmarks(options);
  if (options.savePath) {
    mkdirSync(dirname(options.savePath), { recursive: true });
    writeFileSync(options.savePath, `${JSON.stringify(report, null, 2)}\n`, 'utf8');
  }
  const baseline = options.comparePath
    ? (JSON.parse(readFileSync(options.comparePath, 'utf8')) as AppBenchReport)
    : undefined;
  if (options.json) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    printReport(report, baseline);
  }
  return report;
}
