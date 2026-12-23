import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';
import { fileURLToPath, URL } from 'node:url';
import { randomUUID } from 'node:crypto';

export default defineConfig({
  plugins: [tailwindcss(), react(), {
    name: 'numereng-build-version',
    generateBundle() { this.emitFile({ type: 'asset', fileName: '_app/version.json', source: JSON.stringify({ version: randomUUID() }) }); },
  }],
  resolve: { alias: { $lib: fileURLToPath(new URL('./src/lib', import.meta.url)) } },
  publicDir: 'static',
  build: { outDir: 'build', assetsDir: '_app/immutable', sourcemap: false },
  server: { proxy: { '/api': { target: process.env.VIZ_API_URL ?? `http://127.0.0.1:${process.env.VIZ_API_PORT ?? '8502'}`, changeOrigin: true } } },
});
