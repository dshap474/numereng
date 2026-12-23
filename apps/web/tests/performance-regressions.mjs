#!/usr/bin/env node
/**
 * Browser regressions for Viz request lifecycles, charts, and keyboard controls.
 * USAGE: npm run test:ui
 * All API responses are fixtures; no workspace or remote state is accessed.
 */
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer as createSocketServer } from 'node:net';
import { createServer } from 'vite';
import { chromium } from 'playwright';
// --------------------------------------------------------------------------- //
// Fixtures and browser helpers
// --------------------------------------------------------------------------- //
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const experiments = ['a', 'b'].map((id) => ({ experiment_id: id, name: `Experiment ${id.toUpperCase()}`, status: 'active', tags: [], created_at: '2026-09-01', updated_at: '2026-09-01', run_count: 3, champion_run_id: null }));
const runs = [0, 1, 2].map((id) => ({ run_id: `run-${id}`, run_name: `Run ${id}`, status: 'COMPLETED', model_type: 'lgbm', target: 'target_ender_20', feature_set: 'small', is_champion: false, metrics: id === 2 ? {} : { bmc_last_200_eras_mean: 0.1 - id * 0.01, bmc_mean: 0.1, corr_mean: 0.1, mmc_mean: 0.03, corr_payout_mean: 0.1, mmc_payout_mean: 0.03, corr_sharpe: 1, corr_with_benchmark: 0.5 } }));
const study = { study_id: 'study-a', study_name: 'Study A', status: 'completed', direction: 'minimize', n_trials: 3, completed_trials: 3, best_trial_number: 2, best_value: -3, best_run_id: 'run-0', config: {} };
const trials = [-1, -2, -3].map((value, number) => ({ number, value, state: 'COMPLETE', params: { depth: 3 + number } }));
const ensemble = { ensemble_id: 'ensemble-a', name: 'Ensemble A', status: 'completed', method: 'rank', components: [{ run_id: 'run-0', weight: 1, rank: 1 }], metrics: { bmc_mean: 0.1 } };
const tree = { sections: [{ heading: 'Guides', items: [{ title: 'Slow', path: 'slow.md' }, { title: 'Fast', path: 'fast.md' }] }] };
const overview = { generated_at: '2026-09-04T12:00:00Z', summary: { total_experiments: 2, active_experiments: 2, completed_experiments: 0, live_experiments: 0, live_runs: 0, queued_runs: 0, attention_count: 0 }, experiments: experiments.map(x => ({ ...x, source_kind: 'local', source_id: 'local' })), live_experiments: [], recent_activity: [], sources: [] };
const submissions = ['Model A', 'Model B'].map(model_name => ({ model_name, path: model_name, metadata: { uploads: [{ live_started_at: '2026-09-06T00:00:00Z', upload_id: 'new' }] }, summary: { model_name, status: 'active', source: {}, offline_snapshot: {}, latest_live_summary: {}, round_count: 1, resolved_round_count: 1, resolving_round_count: 0 } }));
const scoring = { meta: { available_metric_keys: ['corr_native', 'bmc'] }, summary: {}, folds: [], series: ['corr_native', 'bmc'].flatMap(metric_key => ['per_era', 'cumulative'].flatMap(series_type => Array.from({ length: 200 }, (_, i) => ({ metric_key, series_type, era: i + 1, value: series_type === 'cumulative' ? i * 0.01 : 0.01 + Math.sin(i) * 0.02 })))) };
function fixture(url) {
    const path = url.pathname;
    if (path.endsWith('/research/document')) {
        const document = url.searchParams.get('document');
        return { exists: true, content: document.endsWith('.md')
            ? `# ${document.includes('PROGRAM') ? 'Research program' : 'Round memo'}\n\nCompare target horizons.\n\n<img src="https://invalid.test/tracker" onerror="window.researchUnsafe=true">\n\n[unsafe](javascript:alert(1))`
            : JSON.stringify({ value: '```\n<img src=x onerror="window.researchUnsafe=true">' }) };
    }
    if (path.endsWith('/research')) {
        const snapshot = url.searchParams.get('source') !== 'current';
        return {
            experiment_id: 'a', source: snapshot ? 'analysis/saved/experiment' : 'current',
            sources: [{ id: 'current', label: 'Current research', kind: 'current' }, { id: 'analysis/saved/experiment', label: 'saved', kind: 'snapshot' }],
            artifact_root: snapshot ? 'analysis/saved/experiment/agentic_research' : 'agentic_research',
            available: true, budget_rounds: 3, primary_metric: 'bmc_last_200_eras.mean', payout_target: 'target_ender_20',
            state: snapshot ? { status: 'stopped', consumed_rounds: 3, finish_resolved: true, stop_reason: 'budget_exhausted', champion: { config: 'best.json', metric: 0.0034 }, recommendation: { config: 'best.json' } } : null,
            entries: snapshot ? [
                { sequence: 1, round: 1, action: 'baseline', status: 'completed', metric: 0.001 },
                { sequence: 2, round: 2, action: 'train', status: 'failed', error: 'Scoring failed before recovery', run_id: 'same-run' },
                { sequence: 3, round: 2, action: 'train', status: 'completed', metric: 0.002, run_id: 'same-run' },
                { sequence: 4, round: 3, action: 'train', status: 'completed', metric: 0.0034 },
                { sequence: 5, round: 4, action: 'finish', status: 'completed', config: 'best.json' }
            ].map(entry => ({ changes: [], llm: 'Example agent', ...entry })) : [],
            holdout: snapshot ? { enabled: true, sealed: true, holdout_primary_mean: -0.003, holdout_n_eras: 20, holdout_eras: ['1199', '1218'] } : null,
            documents: ['agentic_research/PROGRAM.md', 'agentic_research/rounds/r002.md', 'configs/best.json'], warnings: []
        };
    }
    if (path === '/api/experiments')
        return experiments;
    if (path === '/api/experiments/overview')
        return overview;
    if (path === '/api/system/capabilities')
        return { read_only: true, write_controls: false };
    if (path === '/api/submissions')
        return { items: submissions, total: 2, root: '.numereng/submissions' };
    if (path === '/api/submissions/calibration')
        return { observations: [], rows: [], total: 0, root: '.numereng/analysis/live_calibration', report: {}, manifest: {} };
    if (path.startsWith('/api/submissions/'))
        return { ...submissions.find(item => item.model_name === decodeURIComponent(path.split('/').at(-1))), rounds: [{ round_number: 1000, state: 'resolved', bmc: 0.02, bmc_percentile: 0.9, mmc20: 0.03, corr20: 0.1, open_time: '2026-09-03T12:00:00Z', close_date: '2026-09-04', resolve_date: '2026-10-04', payout_nmr: 0 }, { round_number: 1001, state: 'resolved', bmc: null }, { round_number: 1002, state: 'resolving', bmc: -0.01, mmc20: 0.04, is_estimate: true, open_time: '2026-09-06T12:00:00Z', close_date: '2026-09-07', resolve_date: '2026-10-07', payout_nmr: -0.1 }], finance: { stake_nmr: 0, stake_history: [], returns: null, pulled_at: '2026-09-30' } };
    if (path === '/api/run-jobs')
        return { items: [], total: 0 };
    if (path.endsWith('/runs'))
        return runs;
    if (path.endsWith('/round-results'))
        return [];
    if (path.endsWith('/configs'))
        return { items: [], total: 0 };
    if (path.endsWith('/studies'))
        return [study];
    if (path.endsWith('/ensembles'))
        return [ensemble];
    if (path === '/api/studies/study-a')
        return study;
    if (path.endsWith('/trials'))
        return trials;
    if (path === '/api/ensembles/ensemble-a')
        return ensemble;
    if (path.endsWith('/correlations'))
        return { labels: ['run-0'], matrix: [[1]] };
    if (path.endsWith('/artifacts'))
        return { available_files: [], heavy_component_predictions_available: false, component_metrics: [{ metric: 'bmc', value: 0.1 }, { value: 0.2, metric: 'corr', extra: 'scored' }], era_metrics: [], regime_metrics: [] };
    if (path.endsWith('/tree'))
        return tree;
    if (path.includes('/content'))
        return { exists: true, content: `# ${url.searchParams.get('path')}\n\nContent for ${url.searchParams.get('path')}` };
    if (path.includes('/docs/EXPERIMENT.md'))
        return { exists: true, content: '# Experiment report\n\nFixture report.' };
    if (path.endsWith('/bundle')) {
        const runId = path.split('/')[3];
        const source = url.searchParams.get('source_id') ?? 'local';
        const bundle = { manifest: { run_id: runId, run_name: `${source} ${runId}`, status: 'COMPLETED' }, metrics: { corr_mean: 0.1 }, scoring_dashboard: scoring, events: [], resources: [], diagnostics_sources: {}, resolved_config: { yaml: 'model: lgbm' }, trials: [], best_params: {} };
        return Object.fromEntries((url.searchParams.get('sections')?.split(',') ?? Object.keys(bundle)).map(k => [k, bundle[k]]));
    }
    return experiments.find(x => path === `/api/experiments/${x.experiment_id}`) ?? {};
}
const harnessHtml = `<!doctype html><html><body><div id="test-root"></div><script type="module">
import React from 'react';
import { createRoot } from 'react-dom/client';
import { flushSync } from 'react-dom';
import Host from '/tests/fixtures/Components.tsx';
import '/src/app.css';
const host = React.createRef();
flushSync(() => createRoot(document.getElementById('test-root')).render(React.createElement(Host, { ref: host })));
window.harness = host.current;
window.apiModule=await import('/src/lib/api/client.ts');
window.pollModule=await import('/src/lib/polling.ts');
window.markdown=await import('/src/lib/markdown/render.ts');
window.submissionFormat=await import('/src/lib/components/submissions/format.ts');
</script></body></html>`;
async function show(page, path, props) {
    await page.evaluate(async ({ path, props }) => window.harness.show(path, props), { path, props });
}
async function visibility(page, visible) {
    await page.evaluate(visible => {
        Object.defineProperty(document, 'hidden', { configurable: true, get: () => !visible });
        document.dispatchEvent(new Event('visibilitychange'));
    }, visible);
}
// --------------------------------------------------------------------------- //
// Regression checks
// --------------------------------------------------------------------------- //
async function checkControls(page) {
    await show(page, 'ui/Select', { options: Array.from({ length: 30 }, (_, i) => ({ value: String(i), label: `Option ${i}`, disabled: i === 2 })), value: '0', ariaLabel: 'Test select' });
    const select = page.getByRole('combobox', { name: 'Test select', includeHidden: true });
    await select.focus();
    await page.keyboard.press('ArrowDown');
    assert.equal(await select.getAttribute('aria-expanded'), 'true');
    await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'option');
    await page.keyboard.press('ArrowDown');
    await page.waitForFunction(() => document.activeElement?.textContent === 'Option 1');
    await page.keyboard.press('Enter');
    assert.match(await select.innerText(), /Option 1/, 'ArrowDown must advance exactly one option');
    await page.keyboard.press('ArrowDown');
    await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'option');
    await page.keyboard.press('ArrowDown');
    await page.waitForFunction(() => document.activeElement?.textContent === 'Option 3');
    await page.keyboard.press('Enter');
    assert.match(await select.innerText(), /Option 3/, 'Disabled options must be skipped');
    await page.keyboard.press('ArrowDown');
    await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'option');
    await page.keyboard.press('End');
    await page.waitForFunction(() => document.activeElement?.textContent === 'Option 29');
    const active = page.locator('[role="option"][data-highlighted]');
    assert(await active.evaluate(el => { const list = el.closest('[role="listbox"]'); return el.getBoundingClientRect().bottom <= list.getBoundingClientRect().bottom + 1; }), 'Keyboard highlight must scroll into view');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'combobox');
    await page.keyboard.press('ArrowDown');
    await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'option');
    await page.keyboard.press('Tab');
    assert.equal(await select.getAttribute('aria-expanded'), 'true', 'The kit select keeps focus in its open popup');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => document.activeElement?.getAttribute('role') === 'combobox');
    assert.equal(await select.getAttribute('aria-expanded'), 'false');
    console.log('PASS: kit dropdown keyboard movement, disabled options, scrolling, Escape and popup focus containment.');
}
async function checkCharts(page) {
    for (const name of ['CumulativeCorrChart', 'PerEraLineChart']) {
        await show(page, `charts/${name}`, { data: [{ era: 1, value: 0.1 }, { era: 2, value: 0.2 }] });
        await page.locator('[data-numereng-gpu-state="ready"] canvas').first().waitFor();
    }
    await show(page, 'charts/SharpeBarChart', { runs: [{ run_id: 'a', composite: 1, is_champion: true }], championRunId: 'a' });
    await page.locator('[data-numereng-gpu-state="ready"] canvas').first().waitFor();
    await show(page, 'charts/ParetoChart', { runs: runs.slice(0, 2).map(r => ({ ...r, corr_mean: 0.1, mmc_mean: 0.2, target: r.run_id })), colorMode: 'target', metricMode: 'native', height: 400, showIsoLines: true });
    await page.waitForFunction(() => document.querySelectorAll('circle[cx]').length >= 2);
    const count = await page.locator('circle[cx]').count();
    await page.getByText('Run 0', { exact: true }).hover();
    assert.equal(await page.locator('circle[cx]').count(), count);
    await show(page, 'charts/TrialConvergenceChart', { trials, direction: 'minimize' });
    const ys = await page.locator('polyline').getAttribute('points');
    const values = ys.split(' ').map(x => Number(x.split(',')[1]));
    assert(values[0] < values[1] && values[1] < values[2], 'Minimizing studies must follow decreasing objective values');
    const inBounds = await page.locator('circle').evaluateAll(els => els.every(el => Number(el.getAttribute('cy')) >= 20 && Number(el.getAttribute('cy')) <= 280));
    assert(inBounds, 'Negative objectives must remain inside the plot');
    console.log('PASS: line/area/bar charts, grouped Pareto hover, negative/minimizing HPO curves.');
}
async function checkRunRequests(page, requests) {
    requests.length = 0;
    await show(page, 'ui/RunDetailPanel', { runId: 'deduplicated', experimentId: 'a' });
    await page.getByRole('heading', { name: 'local deduplicated', exact: true }).waitFor();
    await page.waitForFunction(() => {
        const charts = [...document.querySelectorAll('[aria-label="Cumulative correlation chart"]')];
        return charts.length === 2 && charts.every(chart => chart.querySelector('[data-numereng-gpu-state="ready"] canvas'));
    });
    assert.equal(requests.filter(p => p.includes('/deduplicated/bundle')).length, 1, 'Initial performance load must be single-flight');
    await page.getByRole('button', { name: 'Diagnostics', exact: true }).click();
    await page.getByText('No resource samples recorded.').waitFor();
    await page.getByRole('button', { name: 'Artifacts', exact: true }).click();
    await page.getByText('model: lgbm', { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Timeline', exact: true }).click();
    await page.getByText('No events recorded.').waitFor();
    await page.evaluate(() => window.harness.update({ source: { source_kind: 'ssh', source_id: 'remote' } }));
    await page.getByRole('heading', { name: 'remote deduplicated', exact: true }).waitFor();
    assert(requests.some(p => p.includes('source_id=remote')), 'A source change must reload the same run id');
    console.log('PASS: one initial run request, lazy detail tabs, same-id remote source changes.');
}
async function checkPollingAndCache(page) {
    const result = await page.evaluate(async () => {
        let active = 0, maxActive = 0, count = 0;
        const stop = window.pollModule.startVisiblePolling(async () => { active++; maxActive = Math.max(maxActive, active); count++; await new Promise(r => setTimeout(r, 60)); active--; }, 10);
        await new Promise(r => setTimeout(r, 240));
        stop();
        let requests = 0;
        const client = window.apiModule.createApi(async (url) => {
            requests++;
            const sections = new URL(url, location.origin).searchParams.get('sections').split(',');
            await new Promise(r => setTimeout(r, sections.includes('metrics') ? 40 : 10));
            return new Response(JSON.stringify(Object.fromEntries(sections.map(s => [s, {}]))));
        });
        await Promise.all([client.getRunBundle('cache-race', { sections: ['metrics'] }), client.getRunBundle('cache-race', { sections: ['manifest'] })]);
        await client.getRunBundle('cache-race', { sections: ['metrics', 'manifest'] });
        const afterMerge = requests;
        for (let i = 0; i < 33; i++)
            await client.getRunBundle(`bounded-${i}`, { sections: ['manifest'] });
        const beforeEviction = requests;
        await client.getRunBundle('cache-race', { sections: ['manifest'] });
        const evicted = requests === beforeEviction + 1;
        await client.getRunBundle('dynamic', { sections: ['events'] });
        const beforeDynamic = requests;
        await client.getRunBundle('dynamic', { sections: ['events'] });
        const refreshedDynamic = requests === beforeDynamic + 1;
        const originalNow = Date.now;
        const beforeExpiry = requests;
        try {
            Date.now = () => originalNow() + 31000;
            await client.getRunBundle('cache-race', { sections: ['manifest'] });
        }
        finally {
            Date.now = originalNow;
        }
        const expired = requests === beforeExpiry + 1;
        await client.getRunBundle('partial-expiry', { sections: ['manifest'] });
        let partialExpired;
        try {
            Date.now = () => originalNow() + 20000;
            await client.getRunBundle('partial-expiry', { sections: ['events'] });
            const before = requests;
            Date.now = () => originalNow() + 31000;
            await client.getRunBundle('partial-expiry', { sections: ['manifest'] });
            partialExpired = requests === before + 1;
        } finally {
            Date.now = originalNow;
        }
        return { maxActive, count, afterMerge, evicted, refreshedDynamic, expired, partialExpired };
    });
    assert.equal(result.maxActive, 1);
    assert(result.count >= 2);
    assert.equal(result.afterMerge, 2);
    assert(result.evicted);
    assert(result.expired);
    assert(result.refreshedDynamic);
    assert(result.partialExpired, 'Refreshing events must not keep an older manifest cached indefinitely');
    console.log('PASS: serial polling, concurrent bundle merging, cache bounds and expiry.');
}
async function checkReaders(page, origin) {
    const slow = '**/api/**/content?path=slow.md';
    await page.route(slow, async (route) => { await pause(300); await route.fulfill({ json: { exists: true, content: '# Stale content' } }); });
    for (const path of ['/docs', '/docs/numerai', '/notes']) {
        await page.goto(`${origin}${path}`, { waitUntil: 'domcontentloaded' });
        if (path === '/notes') await page.getByRole('button', { name: 'Guides', exact: true }).click();
        await page.getByRole('button', { name: 'Slow', exact: true }).first().click();
        await page.getByRole('button', { name: 'Fast', exact: true }).first().click();
        await page.locator('.reader-prose').getByText('Content for fast.md', { exact: true }).waitFor();
        await pause(350);
        assert(!(await page.locator('.reader-prose').innerText()).includes('Stale content'));
    }
    await page.unroute(slow);
    console.log('PASS: rapid document changes keep the selected content in Docs, Numerai Docs and Notes.');
}
/** Drop the saved Live Ops snapshot, including the one the current page writes on exit. */
const forgetLiveOps = page => page.evaluate(() => {
    const forget = () => localStorage.removeItem('numereng:live-ops:v1');
    forget();
    // Chromium fires visibilitychange after pagehide; the app saves on both.
    window.addEventListener('pagehide', forget);
    document.addEventListener('visibilitychange', forget);
});
async function checkLiveScoring(page, origin) {
    const scoringOverview = {
        ...overview,
        live_experiments: [{
            experiment_id: 'a', name: 'Experiment A', status: 'active', tags: [],
            live_run_count: 1, queued_run_count: 0, attention_state: 'none',
            latest_activity_at: overview.generated_at, aggregate_progress_percent: null,
            source_kind: 'local', source_id: 'local', detail_href: '/experiments/a',
            runs: [{ run_id: 'run-0', job_id: 'scoring-job', config_id: 'config-a',
                config_label: 'Config A scoring', status: 'running', current_stage: 'score_predictions_post_run',
                progress_percent: null, progress_mode: 'indeterminate', progress_label: 'Scoring predictions',
                updated_at: overview.generated_at, terminal_reason: null }]
        }]
    };
    const liveOverview = '**/api/experiments/overview?*';
    await page.route(liveOverview, route => route.fulfill({ json: scoringOverview }));
    try {
        await forgetLiveOps(page);
        await page.goto(`${origin}/live`);
        const card = page.locator('.mission-primary-run');
        await card.getByText('SCORING', { exact: true }).first().waitFor();
        assert.equal(await card.getByText('TRAINING', { exact: true }).count(), 0);
        assert.equal(await card.getByText('post_training_core', { exact: true }).count(), 0);
        assert.equal(await card.getByRole('progressbar').getAttribute('aria-valuenow'), null, 'Indeterminate scoring must not invent a percentage');
        assert.equal(await card.locator('.mission-progress-value').innerText(), '—', 'Unknown scoring completion must not invent a percentage');
        console.log('PASS: live scoring stage badge and no invented scoring completion percentage.');
    } finally {
        await page.unroute(liveOverview);
    }
}
async function checkExperimentIndexNavigation(page, origin) {
    const slowOverview = '**/api/experiments/overview?include_remote=false';
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    const overviewRequests = [];
    const recordRequest = request => {
        if (new URL(request.url()).pathname === '/api/experiments/overview') overviewRequests.push(request.url());
    };
    page.on('request', recordRequest);
    await page.route(slowOverview, async route => {
        await gate;
        await route.fulfill({ json: overview });
    });
    try {
        await forgetLiveOps(page);
        await page.goto(`${origin}/notes`);
        await page.getByRole('link', { name: 'Live Ops', exact: true }).click();
        await page.waitForURL(`${origin}/live`, { timeout: 1500 });
        await page.getByRole('region', { name: 'Loading Live Ops', exact: true }).waitFor({ timeout: 1500 });
        assert.equal(await page.getByText('No experiments indexed yet.', { exact: true }).count(), 0);
        assert.equal(overviewRequests.length, 1, 'Polling must wait for the initial local overview');
        release();
        await page.locator('.mission-shell').waitFor();
        await pause(100);
        assert(overviewRequests.some(url => url.includes('include_remote=true')), 'Remote refresh must follow the local overview');
    } finally {
        release();
        page.off('request', recordRequest);
        await page.unroute(slowOverview);
    }
    await page.route(slowOverview, route => route.fulfill({ status: 503, json: {} }));
    await forgetLiveOps(page);
    await page.goto(`${origin}/live`);
    await page.getByRole('heading', { name: 'Live operations could not be loaded', exact: true }).waitFor();
    await page.unroute(slowOverview);
    await page.getByRole('button', { name: 'Reload live operations', exact: true }).click();
    await page.locator('.mission-shell').waitFor();
    console.log('PASS: immediate Live Ops navigation/loading, serial initial overview and failed-load recovery.');
}
async function checkExperimentNavigation(page, origin) {
    const slowRuns = '**/api/experiments/a/runs';
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    let pendingRequests = 0;
    await page.route(slowRuns, async route => {
        pendingRequests++;
        await gate;
        await route.fulfill({ json: runs });
    });
    try {
        // Experiments are opened from the experiments home list (the sidebar has no experiment tree).
        // The fixtures predate the v6 scoring contract, so they are listed under v5.
        await page.goto(`${origin}/experiments?version=v5`);
        await page.getByRole('link', { name: 'Open Experiment A', exact: true }).click();
        await page.waitForURL(`${origin}/experiments/a`, { timeout: 1500 });
        await page.getByRole('region', { name: 'Loading Experiment workspace', exact: true }).waitFor({ timeout: 1500 });
        assert(pendingRequests > 0, 'The destination must open while its API request is still pending');
        await page.goBack();
        await page.getByRole('link', { name: 'Open Experiment B', exact: true }).click();
        await page.locator('main').getByText('Experiment B', { exact: true }).waitFor();
        release();
        await pause(100);
        assert.equal(new URL(page.url()).pathname, '/experiments/b');
        assert(await page.locator('main').getByText('Experiment B', { exact: true }).isVisible(), 'A stale load must not replace the selected experiment');
    } finally {
        release();
        await page.unroute(slowRuns);
    }
    const unavailable = '**/api/experiments/a';
    await page.route(unavailable, route => route.fulfill({ status: 503, json: {} }));
    await page.goto(`${origin}/experiments/a`);
    await page.getByRole('heading', { name: 'Experiment could not be loaded', exact: true }).waitFor();
    await page.unroute(unavailable);
    await page.getByRole('button', { name: 'Reload experiment', exact: true }).click();
    await page.locator('main').getByText('Experiment A', { exact: true }).waitFor();
    console.log('PASS: immediate experiment navigation/loading, stale destination isolation and failed-load recovery.');
}
async function checkExperiment(page, origin, requests) {
    // Open from the v5 list (where the pre-v6 fixtures live) so Back returns there.
    await page.goto(`${origin}/experiments?version=v5`, { waitUntil: 'domcontentloaded' });
    await page.getByRole('link', { name: 'Open Experiment A', exact: true }).click();
    await page.getByRole('button', { name: 'Run Ops', exact: true }).click();
    await page.locator('tbody tr').first().click();
    await page.getByRole('heading', { name: /local run-/ }).waitFor();
    await page.getByRole('button', { name: /Back/ }).first().click();
    await page.locator('th').filter({ hasText: 'BMC' }).first().waitFor();
    assert.equal(await page.getByRole('heading', { name: /local run-/ }).count(), 0, 'Back must stay in the table');
    await page.getByRole('button', { name: 'Disable heatmap tint', exact: true }).click();
    await page.getByRole('link', { name: 'Back to experiments', exact: true }).click();
    await page.getByRole('link', { name: 'Open Experiment B', exact: true }).click();
    await page.getByRole('button', { name: 'Disable heatmap tint', exact: true }).waitFor();
    await page.getByRole('link', { name: 'Back to experiments', exact: true }).click();
    await page.getByRole('link', { name: 'Open Experiment A', exact: true }).click();
    await page.getByRole('button', { name: 'Enable heatmap tint', exact: true }).waitFor();
    requests.length = 0;
    await pause(4200);
    assert(!requests.some(url => url.includes('/run-jobs')), 'An invisible monitor must not poll jobs after the route load');
    requests.length = 0;
    await page.getByRole('button', { name: 'Progress', exact: true }).click();
    await page.getByRole('heading', { name: 'Config Status' }).waitFor();
    await pause(100);
    await visibility(page, false);
    const before = requests.length;
    await pause(3100);
    assert.equal(requests.length, before, 'Hidden tabs must stop polling');
    await visibility(page, true);
    await page.waitForFunction(() => !document.hidden);
    await pause(100);
    assert(requests.length > before, 'Returning to the page must refresh immediately');
    console.log('PASS: Run Ops Back navigation and visible-only progress polling.');
    for (const path of ['/experiments/a/runs/run-0', '/experiments/a/studies/study-a', '/experiments/a/ensembles/ensemble-a']) {
        await page.goto(`${origin}${path}`, { waitUntil: 'domcontentloaded' });
        await page.getByRole('heading', { level: 1 }).first().waitFor();
    }
    console.log('PASS: standalone run, study and ensemble detail routes.');
}
async function checkHomeAndMobile(page, origin) {
    await page.addInitScript(() => {
        window.sceneDraws = 0;
        const draw = WebGL2RenderingContext.prototype.drawArrays;
        WebGL2RenderingContext.prototype.drawArrays = function (...args) { window.sceneDraws++; return draw.apply(this, args); };
    });
    await page.goto(`${origin}/`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.sceneDraws > 0);
    const sample = () => page.evaluate(() => ({ draws: window.sceneDraws, time: performance.now() }));
    const before = await sample();
    await pause(600);
    const after = await sample();
    const draws = after.draws - before.draws;
    const limit = Math.ceil((after.time - before.time) / (1000 / 60)) + 5;
    assert(draws > 0 && draws <= limit, `Launch scene must render at no more than 60fps (${draws} draws, limit ${limit})`);
    await visibility(page, false);
    const hidden = await page.evaluate(() => window.sceneDraws);
    await pause(150);
    assert.equal(await page.evaluate(() => window.sceneDraws), hidden);
    await visibility(page, true);
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await pause(100);
    const reduced = await page.evaluate(() => window.sceneDraws);
    await pause(150);
    assert.equal(await page.evaluate(() => window.sceneDraws), reduced);
    await page.getByRole('link', { name: 'Docs', exact: true }).click();
    const stopped = await page.evaluate(() => window.sceneDraws);
    await pause(150);
    assert.equal(await page.evaluate(() => window.sceneDraws), stopped);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForFunction(() => document.querySelector('.reader-content-region')?.getBoundingClientRect().width > 350);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    const toggle = page.getByRole('button', { name: 'Toggle sidebar' });
    await toggle.click();
    await page.keyboard.press('Escape');
    assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
    assert(await toggle.evaluate(el => el === document.activeElement));
    await page.setViewportSize({ width: 1440, height: 900 });
    console.log('PASS: capped launch scene animation, hidden/reduced-motion cleanup, mobile reader width and sidebar Escape.');
}
async function checkSubmissions(page, origin) {
    await page.goto(`${origin}/submissions`, { waitUntil: 'domcontentloaded' });
    await page.getByRole('heading', { name: 'Submissions', exact: true }).waitFor();
    await page.getByRole('heading', { name: 'Model A', exact: true }).waitFor();
    await page.getByRole('button', { name: 'Calibration', exact: true }).click();
    await page.getByRole('heading', { name: /^Calibration Observations/ }).waitFor();
    const filters = page.getByRole('button', { name: /^Filters/ });
    assert.equal(await filters.getAttribute('aria-expanded'), 'false');
    await filters.click();
    await page.getByRole('combobox', { name: 'Target', exact: true }).selectOption('ender60');
    assert.match(await filters.innerText(), /1/);
    await filters.click();
    assert.equal(await page.getByRole('combobox', { name: 'Target', exact: true }).count(), 0);
    assert.match(await filters.innerText(), /1/, 'Collapsed filters must show their active count');
    await filters.click();
    assert.equal(await page.getByRole('combobox', { name: 'Target', exact: true }).inputValue(), 'ender60');
    await page.getByRole('button', { name: 'Reset filters', exact: true }).click();
    assert.equal(await page.getByRole('combobox', { name: 'Target', exact: true }).inputValue(), 'all');
    await page.getByRole('combobox', { name: 'Local metric', exact: true }).selectOption('corr');
    await page.getByRole('combobox', { name: 'Live metric', exact: true }).selectOption('corr20');
    await page.getByRole('button', { name: 'Live Scores', exact: true }).click();
    await page.getByRole('heading', { name: 'Model A', exact: true }).waitFor();
    await page.getByRole('button', { name: 'Score History', exact: true }).click();
    const history = page.getByRole('region', { name: 'Score history' });
    await history.getByRole('combobox', { name: 'History metric' }).selectOption('bmc');
    await history.getByRole('combobox', { name: 'History score scope' }).selectOption('resolved');
    await history.getByRole('img').waitFor();
    assert.equal(await history.locator('circle').count(), 2, 'Resolved scope excludes provisional and missing scores');
    await history.getByRole('combobox', { name: 'History display' }).selectOption('cumulative');
    await history.getByRole('combobox', { name: 'History values' }).selectOption({ label: 'Percentile' });
    assert.equal(await history.getByRole('combobox', { name: 'History display' }).inputValue(), 'raw', 'Switching to percentile resets cumulative display');
    assert.match(await history.getByRole('img').getAttribute('aria-label'), /percentile/);
    assert.match(await history.locator('circle title').first().textContent(), /90.0%/);
    await history.getByRole('combobox', { name: 'History score scope' }).selectOption('all');
    assert.equal(await history.locator('circle').count(), 2, 'Missing percentiles are excluded rather than replaced with zero');
    assert.equal(await history.locator('option[value="cumulative"]').evaluate(option => option.disabled), true);
    await history.getByRole('combobox', { name: 'History values' }).selectOption({ label: 'Score' });
    await page.getByRole('combobox', { name: 'History score scope' }).selectOption('all');
    assert.equal(await history.locator('circle').count(), 4);
    assert.equal(await history.locator('[data-model] line').count(), 0, 'Missing rounds must not be bridged');
    await page.getByRole('button', { name: 'Show only Model A', exact: true }).click();
    assert.equal(await history.locator('[data-model]').count(), 1);
    await page.getByRole('combobox', { name: 'History metric' }).selectOption('fnc');
    await history.getByText(/No FNC observations match/).waitFor();
    await page.getByRole('combobox', { name: 'History metric' }).selectOption('mmc20');
    await page.getByRole('button', { name: 'Show all', exact: true }).click();
    assert.equal(await history.locator('[data-model]').count(), 2);
    await history.getByRole('combobox', { name: 'History display' }).selectOption('cumulative');
    assert.equal(await history.locator('circle title').first().textContent().then(text => text.includes('raw 0.0300')), true);
    await history.getByRole('combobox', { name: 'History axis' }).selectOption('resolve');
    assert.match(await history.getByRole('img').getAttribute('aria-label'), /resolve/);
    await history.getByRole('combobox', { name: 'History upload' }).selectOption('current');
    assert.equal(await history.locator('circle').count(), 2, 'Current upload excludes earlier slot rounds');
    await history.getByRole('searchbox').fill('Model B');
    assert.equal(await history.getByRole('checkbox', { name: /^Enable/ }).count(), 1);
    await history.getByRole('searchbox').fill('');
    await history.getByRole('button', { name: 'Show only Model A' }).click();
    await history.getByRole('button', { name: 'Collapse model sidebar' }).click();
    await page.reload();
    await page.getByRole('button', { name: 'Score History', exact: true }).click();
    await history.getByRole('combobox', { name: 'History metric' }).selectOption('bmc');
    await history.getByRole('button', { name: 'Expand model sidebar' }).waitFor();
    await history.getByRole('img').waitFor();
    assert.equal(await history.locator('[data-model]').count(), 1, 'Model selection persists after reload');
    await page.getByRole('button', { name: 'Payouts', exact: true }).click();
    const payouts = page.getByRole('region', { name: 'Payout history' });
    await payouts.getByRole('img').waitFor();
    assert.equal(await payouts.getByRole('combobox', { name: 'History metric' }).inputValue(), 'payout_nmr');
    assert.equal(await payouts.locator('circle').count(), 2, 'Zero final payouts remain visible alongside estimates');
    await payouts.getByRole('combobox', { name: 'History score scope' }).selectOption('resolved');
    assert.equal(await payouts.locator('circle').count(), 1, 'Resolved scope excludes estimated payouts');
    await payouts.getByRole('button', { name: 'Expand model sidebar' }).click();
    await payouts.getByRole('button', { name: 'Show all', exact: true }).click();
    await payouts.getByText(/^Period comparison/).click();
    assert.match(await payouts.locator('table').first().innerText(), /Final NMR/);
    const math = await page.evaluate(async () => {
        const { historySeries, selectHistory, transformHistory, historyStats } = await import('/src/lib/components/submissions/history.ts');
        const detail = (name, values) => ({ model_name: name, metadata: {}, summary: {}, rounds: values.map(([round, bmc]) => ({ round_number: round, bmc, state: round === 4 ? 'resolving' : 'resolved' })) });
        const series = historySeries([detail('A', [[1, 2], [2, -2], [3, 4], [4, 0], [6, 10]]), detail('B', [[2, 3], [3, null], [4, 5]])], { metric: 'bmc', scope: 'all', upload: 'all' });
        return {
            shared: selectHistory(series, { hidden: [], from: 1, to: 6, common: true }).map(s => s.points.map(p => p.round)),
            stats: historyStats(series[0].points.slice(0, 4)),
            rolling: transformHistory([series[0]], 'rolling', 2)[0].points.map(p => [p.round, p.value, p.resolved]),
            sum: transformHistory(selectHistory([series[0]], { hidden: [], from: 2, to: 4, common: false }), 'cumulative', 2)[0].points.map(p => p.value),
            empty: historyStats([]),
            percentiles: historySeries([{ model_name: 'P', metadata: {}, summary: {}, rounds: [0, 0.5, 1, null, -0.1, 1.1].map((p, i) => ({ round_number: i + 1, bmc_percentile: p, state: 'resolved' })) }], { metric: 'bmc', scope: 'all', upload: 'all', percentile: true })[0].points.map(p => p.value)
        };
    });
    assert.deepEqual(math.shared, [[2, 4], [2, 4]]);
    assert.equal(math.stats.mean, 1);
    assert.equal(math.stats.std, Math.sqrt(5));
    assert.equal(math.stats.positive, 0.5);
    assert.deepEqual(math.rolling, [[2, 0, true], [3, 1, true], [4, 2, false]], 'Rolling means require consecutive rounds and retain provisional state');
    assert.deepEqual(math.sum, [-2, 2, 2], 'Cumulative values restart at the selected period');
    assert.equal(math.empty.total, null);
    assert.deepEqual(math.percentiles, [0, 50, 100], 'Percentiles preserve zero and reject missing or invalid ranks');
    console.log('PASS: submission history transforms, common rounds, upload boundaries, persisted selection and payout zero/missing semantics.');
}
// --------------------------------------------------------------------------- //
// Research artifact view
// --------------------------------------------------------------------------- //
async function checkResearch(page, origin, requests) {
    await page.goto(`${origin}/__viz_tests`);
    await page.waitForFunction(() => window.harness);
    await show(page, 'ui/ResearchPanel', { experimentId: 'a', source: {} });
    await page.getByText('State not available', { exact: true }).waitFor();
    await page.getByRole('heading', { name: 'Research program', exact: true }).waitFor();
    await page.getByRole('combobox', { name: 'Research artifact source' }).selectOption('analysis/saved/experiment');
    await page.getByText('Saved evidence snapshot. This is not the current controller state.').waitFor();
    assert.match(await page.getByLabel('Agentic research').innerText(), /3 \/ 3/);
    assert.equal(await page.getByRole('button', { name: /^Round \d/ }).count(), 4);
    await page.getByRole('button', { name: /^Round 2 / }).click();
    await page.getByRole('heading', { name: 'Round memo', exact: true }).waitFor();
    assert(await page.getByText('Scoring failed before recovery', { exact: true }).isVisible());
    assert.equal(await page.getByText('Run same-run', { exact: true }).count(), 2, 'Both failure and recovery must remain visible');
    assert(await page.getByText('-0.003000', { exact: true }).isVisible(), 'Negative holdout must stay separate and visible');
    assert.equal(await page.locator('img[src*="tracker"], a[href^="javascript:"]').count(), 0);
    assert.equal(await page.evaluate(() => window.researchUnsafe), undefined);
    await page.getByRole('button', { name: 'configs/best.json', exact: true }).click();
    await page.locator('.md-code-block').waitFor();
    assert.equal(await page.locator('img[src="x"]').count(), 0, 'Raw JSON must remain code, even with embedded fences');
    await page.getByRole('combobox', { name: 'Research artifact source' }).selectOption('current');
    await page.getByText('State not available', { exact: true }).waitFor();
    // Let the remounted document finish its one load (well inside the 5s poll interval).
    await pause(500);
    const before = requests.filter(url => url.includes('/research')).length;
    await show(page, 'ui/Select', { value: 'a', options: [{ value: 'a', label: 'A' }] });
    await pause(5200);
    assert.equal(requests.filter(url => url.includes('/research')).length, before, 'Unmount must stop research polling');
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${origin}/experiments/a`);
    await page.getByRole('button', { name: 'Research', exact: true }).click();
    await page.getByRole('combobox', { name: 'Research artifact source' }).selectOption('analysis/saved/experiment');
    await page.getByRole('button', { name: /^Round 2 / }).click();
    await page.getByRole('heading', { name: 'Round memo', exact: true }).waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await page.setViewportSize({ width: 1440, height: 900 });
    console.log('PASS: research source isolation, failure/recovery history, slot accounting, sealed holdout and safe artifact rendering.');
}

// --------------------------------------------------------------------------- //
// Entry point
// --------------------------------------------------------------------------- //
async function main() {
    const socket = createSocketServer();
    socket.listen(0, '127.0.0.1');
    await once(socket, 'listening');
    const port = socket.address().port;
    socket.close();
    await once(socket, 'close');
    const server = await createServer({ cacheDir: 'node_modules/.vite-regressions', server: { host: '127.0.0.1', port, strictPort: true }, plugins: [{ name: 'viz-regression-harness', configureServer(server) { server.middlewares.use('/__viz_tests', async (_req, res, next) => { try {
                    res.setHeader('Content-Type', 'text/html');
                    res.end(await server.transformIndexHtml('/__viz_tests', harnessHtml));
                }
                catch (error) {
                    next(error);
                } }); } }] });
    let browser;
    try {
        await server.listen();
        const origin = `http://127.0.0.1:${server.httpServer.address().port}`;
        browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu'], ...(process.env.PLAYWRIGHT_CHANNEL ? { channel: process.env.PLAYWRIGHT_CHANNEL } : {}) });
        const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, timezoneId: 'America/Los_Angeles' });
        page.setDefaultTimeout(10000);
        const errors = [], requests = [];
        page.on('pageerror', error => { errors.push(error.message); console.error('Browser:', error.message); });
        await page.route(`${origin}/api/**`, async (route) => {
            requests.push(route.request().url());
            if (route.request().url().includes('/bundle'))
                await pause(80);
            await route.fulfill({ json: fixture(new URL(route.request().url())) });
        });
        await page.goto(`${origin}/__viz_tests`);
        await page.waitForFunction(() => window.harness && window.pollModule && window.submissionFormat);
        await checkControls(page);
        await checkCharts(page);
        await checkRunRequests(page, requests);
        await checkPollingAndCache(page);
        const markdown = await page.evaluate(() => {
            const source = 'plain log data '.repeat(5000);
            const start = performance.now();
            const html = window.markdown.renderMarkdown('```\n' + source + '\n```');
            return { ms: performance.now() - start, preserved: html.includes(source), date: window.submissionFormat.formatShortDate('2026-09-04') };
        });
        assert(markdown.preserved);
        assert(markdown.ms < 1000);
        assert.equal(markdown.date, 'Sep 4');
        console.log(`PASS: large plain-text markdown (${markdown.ms.toFixed(1)}ms) and date-only formatting.`);
        await checkReaders(page, origin);
        await checkLiveScoring(page, origin);
        await checkExperimentIndexNavigation(page, origin);
        await checkExperimentNavigation(page, origin);
        await checkExperiment(page, origin, requests);
        await checkResearch(page, origin, requests);
        await checkSubmissions(page, origin);
        await checkHomeAndMobile(page, origin);
        assert.deepEqual(errors, [], 'Browser routes must not raise uncaught exceptions');
    }
    finally {
        if (browser)
            await browser.close();
        await server.close();
    }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
