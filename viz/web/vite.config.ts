/** Viz dev server and API proxy. USAGE: npm run dev or npm run build. */
import tailwindcss from '@tailwindcss/vite';
import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

// --------------------------------------------------------------------------- //
// Environment and config
// --------------------------------------------------------------------------- //
const runtime = globalThis as typeof globalThis & {
	process?: { env?: Record<string, string | undefined> };
};

export default defineConfig({
	plugins: [tailwindcss(), sveltekit()],
	server: {
		proxy: {
			'/api': `http://127.0.0.1:${runtime.process?.env?.VIZ_API_PORT ?? '8502'}`
		}
	}
});
