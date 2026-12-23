#!/usr/bin/env node
/**
 * Verify the shipped Viz bundle renders the desktop Live Ops grid, its experiment drawer,
 * and the all-runs experiments workspace.
 *
 * USAGE:
 *   npm run test:packaged
 */

import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { chromium } from 'playwright';

// --------------------------------------------------------------------------- //
// Configuration
// --------------------------------------------------------------------------- //

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const VIEWPORT = { width: 1440, height: 900 };
const OVERVIEW_FIXTURE = {
	generated_at: '2026-08-22T12:00:00Z',
	summary: {
		total_experiments: 1,
		active_experiments: 1,
		completed_experiments: 0,
		live_experiments: 0,
		live_runs: 0,
		queued_runs: 0,
		attention_count: 0
	},
	experiments: [
		{
			experiment_id: 'packaged-layout-smoke',
			name: 'Packaged layout smoke',
			status: 'active',
			created_at: '2026-08-22T12:00:00Z',
			updated_at: '2026-08-22T12:00:00Z',
			run_count: 1,
			tags: ['smoke'],
			has_live: false,
			live_run_count: 0,
			attention_state: 'none',
			latest_activity_at: '2026-08-22T12:00:00Z',
			source_kind: 'local',
			detail_href: null
		}
	],
	live_experiments: [],
	recent_activity: [],
	sources: []
};

// --------------------------------------------------------------------------- //
// Process helpers
// --------------------------------------------------------------------------- //

function delay(milliseconds) {
	return new Promise((resolveDelay) => setTimeout(resolveDelay, milliseconds));
}

async function reservePort() {
	const server = createServer();
	server.listen(0, '127.0.0.1');
	await once(server, 'listening');
	const address = server.address();
	assert(address && typeof address !== 'string', 'Expected an ephemeral TCP port');
	const { port } = address;
	server.close();
	await once(server, 'close');
	return port;
}

async function waitForHealth(url, processHandle, processOutput) {
	for (let attempt = 0; attempt < 100; attempt += 1) {
		if (processHandle.exitCode !== null) {
			throw new Error(`Packaged Viz exited before readiness.\n${processOutput()}`);
		}
		try {
			const response = await fetch(url);
			if (response.ok) return;
		} catch {
			// The server is still starting.
		}
		await delay(100);
	}
	throw new Error(`Packaged Viz did not become healthy.\n${processOutput()}`);
}

async function stopProcess(processHandle) {
	if (processHandle.exitCode !== null) return;
	processHandle.kill('SIGTERM');
	await Promise.race([once(processHandle, 'exit'), delay(2_000)]);
	if (processHandle.exitCode === null) {
		processHandle.kill('SIGKILL');
		await once(processHandle, 'exit');
	}
}

// --------------------------------------------------------------------------- //
// Browser assertion
// --------------------------------------------------------------------------- //

async function inspectPackagedLayout(page, origin) {
	await page.route('**/api/experiments/overview**', (route) =>
		route.fulfill({
			status: 200,
			contentType: 'application/json',
			body: JSON.stringify(OVERVIEW_FIXTURE)
		})
	);
	await page.goto(`${origin}/live`, { waitUntil: 'networkidle' });
	await page.getByRole('heading', { name: 'Training now' }).waitFor({ state: 'visible' });

	const live = await page.evaluate(() => {
		const heading = [...document.querySelectorAll('h2')].find(
			(element) => element.textContent?.trim() === 'Training now'
		);
		const workspace = heading?.closest('section')?.parentElement;
		const title = document.querySelector('h1');
		const paneHeadings = ['Training now', 'Waiting to train', 'All run jobs'].map((label) => {
			const element = [...document.querySelectorAll('h2')].find(
				(candidate) => candidate.textContent?.trim() === label
			);
			const box = element?.getBoundingClientRect();
			return {
				label,
				visible: Boolean(
					box &&
					box.width > 0 &&
					box.height > 0 &&
					box.top >= 0 &&
					box.bottom <= window.innerHeight &&
					box.left >= 0 &&
					box.right <= window.innerWidth
				)
			};
		});
		return {
			workspaceDisplay: workspace ? getComputedStyle(workspace).display : null,
			workspaceColumns: workspace ? getComputedStyle(workspace).gridTemplateColumns.split(' ').length : 0,
			titleFontSize: title ? Number.parseFloat(getComputedStyle(title).fontSize) : 0,
			paneHeadings
		};
	});

	await page.getByRole('button', { name: /^Experiments/ }).click();
	await page.locator('.experiment-row').waitFor({ state: 'visible' });
	const row = await page.evaluate(() => {
		const element = document.querySelector('.experiment-row');
		return {
			borderRadius: element ? Number.parseFloat(getComputedStyle(element).borderRadius) : 0,
			paddingTop: element ? Number.parseFloat(getComputedStyle(element).paddingTop) : 0
		};
	});

	await page.goto(`${origin}/experiments`, { waitUntil: 'networkidle' });
	const allRunsVisible = await page.getByText('All runs', { exact: true }).first().isVisible();
	const versionSwitch = await page.getByRole('button', { name: 'v5 · Classic' }).isVisible();
	return { ...live, row, allRunsVisible, versionSwitch };
}

// --------------------------------------------------------------------------- //
// Entry point
// --------------------------------------------------------------------------- //

async function main() {
	const workspaceRoot = await mkdtemp(join(tmpdir(), 'numereng-viz-layout-'));
	const port = await reservePort();
	const origin = `http://127.0.0.1:${port}`;
	const serverOutput = [];
	const apiProcess = spawn(
		'uv',
		['run', 'python', '-m', 'uvicorn', 'apps.api.serve:app', '--host', '127.0.0.1', '--port', String(port)],
		{
			cwd: REPO_ROOT,
			env: { ...process.env, NUMERENG_WORKSPACE_ROOT: workspaceRoot },
			stdio: ['ignore', 'pipe', 'pipe']
		}
	);
	apiProcess.stdout.on('data', (chunk) => serverOutput.push(chunk.toString()));
	apiProcess.stderr.on('data', (chunk) => serverOutput.push(chunk.toString()));

	let browser;
	try {
		await waitForHealth(`${origin}/healthz`, apiProcess, () => serverOutput.join(''));
		browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHANNEL ? { channel: process.env.PLAYWRIGHT_CHANNEL } : {}) });
		const page = await browser.newPage({ viewport: VIEWPORT });
		const layout = await inspectPackagedLayout(page, origin);

		assert.equal(layout.workspaceDisplay, 'grid', `Expected desktop grid, received ${layout.workspaceDisplay}`);
		assert.equal(layout.workspaceColumns, 2, 'Expected the two-column Live Ops desktop grid');
		assert(layout.titleFontSize >= 30, `Expected title size >= 30px, received ${layout.titleFontSize}px`);
		assert(layout.row.borderRadius > 0, 'Expected drawer experiment rows to retain rounded corners');
		assert(layout.row.paddingTop > 0, 'Expected drawer experiment rows to retain vertical padding');
		for (const pane of layout.paneHeadings) {
			assert(pane.visible, `Expected ${pane.label} to be visible in the desktop viewport`);
		}
		assert(layout.allRunsVisible, 'Expected the all-runs workspace on /experiments');
		assert(layout.versionSwitch, 'Expected the v5/v6 version switch on /experiments');

		console.log('PASS: packaged Live Ops grid, experiment drawer and all-runs workspace render.');
	} finally {
		if (browser) await browser.close();
		await stopProcess(apiProcess);
		await rm(workspaceRoot, { recursive: true, force: true });
	}
}

main().catch((error) => {
	console.error(error);
	process.exitCode = 1;
});
