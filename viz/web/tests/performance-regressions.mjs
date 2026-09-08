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
const submissions = ['Model A', 'Model B'].map(model_name => ({ model_name, path: model_name, metadata: {}, summary: { model_name, status: 'active', source: {}, offline_snapshot: {}, latest_live_summary: {}, round_count: 1, resolved_round_count: 1, resolving_round_count: 0 } }));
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
        return { ...submissions.find(item => item.model_name === decodeURIComponent(path.split('/').at(-1))), rounds: [{ round_number: 1000, state: 'resolved', mmc20: 0.03, corr20: 0.1, close_date: '2026-09-04' }] };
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
import { mount } from 'svelte';
import Host from '/tests/fixtures/Components.svelte';
import '/src/app.css';
window.harness=mount(Host,{target:document.getElementById('test-root')});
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
    const select = page.getByRole('combobox', { name: 'Test select' });
    await select.focus();
    await select.press('ArrowDown');
    assert.equal(await select.getAttribute('aria-expanded'), 'true');
    await select.press('ArrowDown');
    await select.press('Enter');
    assert.match(await select.innerText(), /Option 1/, 'ArrowDown must advance exactly one option');
    await select.press('ArrowDown');
    await select.press('ArrowDown');
    await select.press('Enter');
    assert.match(await select.innerText(), /Option 3/, 'Disabled options must be skipped');
    await select.press('ArrowDown');
    await select.press('End');
    const activeId = await select.getAttribute('aria-activedescendant');
    const active = page.locator(`[id="${activeId}"]`);
    assert(await active.evaluate(el => { const list = el.closest('[role="listbox"]'); return el.getBoundingClientRect().bottom <= list.getBoundingClientRect().bottom + 1; }), 'Keyboard highlight must scroll into view');
    await select.press('Escape');
    await select.press('ArrowDown');
    await select.press('Tab');
    assert.equal(await select.getAttribute('aria-expanded'), 'false');
    console.log('PASS: dropdown keyboard movement, disabled options, scrolling, Escape and Tab.');
}
async function checkCharts(page) {
    for (const name of ['CumulativeCorrChart', 'PerEraLineChart']) {
        await show(page, `charts/${name}`, { data: [{ era: 1, value: 0.1 }, { era: 2, value: 0.2 }] });
        await page.locator('svg').first().waitFor();
    }
    await show(page, 'charts/SharpeBarChart', { runs: [{ run_id: 'a', composite: 1, is_champion: true }], championRunId: 'a' });
    await page.locator('svg').first().waitFor();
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
        return charts.length === 2 && charts.every(chart => chart.querySelector('svg path'));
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
        await page.getByRole('button', { name: 'Slow', exact: true }).first().click();
        await page.getByRole('button', { name: 'Fast', exact: true }).first().click();
        await page.locator('.reader-prose').getByText('Content for fast.md', { exact: true }).waitFor();
        await pause(350);
        assert(!(await page.locator('.reader-prose').innerText()).includes('Stale content'));
    }
    await page.unroute(slow);
    console.log('PASS: rapid document changes keep the selected content in Docs, Numerai Docs and Notes.');
}
async function checkExperiment(page, origin, requests) {
    await page.goto(`${origin}/experiments/a`, { waitUntil: 'domcontentloaded' });
    await page.getByRole('button', { name: 'Run Ops', exact: true }).click();
    await page.locator('tbody tr').first().click();
    await page.getByRole('heading', { name: /local run-/ }).waitFor();
    await page.getByRole('button', { name: /Back/ }).first().click();
    await page.locator('th').filter({ hasText: 'BMC' }).first().waitFor();
    assert.equal(await page.getByRole('heading', { name: /local run-/ }).count(), 0, 'Back must stay in the table');
    await page.getByRole('button', { name: 'Disable heatmap tint', exact: true }).click();
    await page.getByRole('navigation', { name: 'Experiments', exact: true }).getByRole('link', { name: /Experiment B/ }).click();
    await page.getByRole('button', { name: 'Disable heatmap tint', exact: true }).waitFor();
    await page.getByRole('navigation', { name: 'Experiments', exact: true }).getByRole('link', { name: /Experiment A/ }).click();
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
        window.noiseDraws = 0;
        const draw = WebGLRenderingContext.prototype.drawArrays;
        WebGLRenderingContext.prototype.drawArrays = function (...args) { window.noiseDraws++; return draw.apply(this, args); };
    });
    await page.goto(`${origin}/`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.noiseDraws > 0);
    const before = await page.evaluate(() => window.noiseDraws);
    await pause(600);
    const draws = await page.evaluate(() => window.noiseDraws);
    assert(draws > before && draws - before <= 22, 'Decorative grain must render at no more than 30fps');
    await visibility(page, false);
    const hidden = await page.evaluate(() => window.noiseDraws);
    await pause(150);
    assert.equal(await page.evaluate(() => window.noiseDraws), hidden);
    await visibility(page, true);
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await pause(100);
    const reduced = await page.evaluate(() => window.noiseDraws);
    await pause(150);
    assert.equal(await page.evaluate(() => window.noiseDraws), reduced);
    await page.getByRole('link', { name: 'Docs', exact: true }).click();
    const stopped = await page.evaluate(() => window.noiseDraws);
    await pause(150);
    assert.equal(await page.evaluate(() => window.noiseDraws), stopped);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForFunction(() => document.querySelector('.reader-content-region')?.getBoundingClientRect().width > 350);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    const toggle = page.getByRole('button', { name: 'Toggle sidebar' });
    await toggle.click();
    await page.keyboard.press('Escape');
    assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
    assert(await toggle.evaluate(el => el === document.activeElement));
    await page.setViewportSize({ width: 1440, height: 900 });
    console.log('PASS: capped grain animation, hidden/reduced-motion cleanup, mobile reader width and sidebar Escape.');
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
    console.log('PASS: submitted-model detail and calibration navigation.');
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
    const server = await createServer({ server: { host: '127.0.0.1', port, strictPort: true }, plugins: [{ name: 'viz-regression-harness', configureServer(server) { server.middlewares.use('/__viz_tests', async (_req, res, next) => { try {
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
        browser = await chromium.launch({ headless: true });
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
