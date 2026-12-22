import { resolve } from 'node:path';
import { defineConfig } from 'vite';

// Stage 0 builds only the benchmark page. No COOP/COEP headers are set, matching GitHub Pages.
export default defineConfig({
  root: resolve(import.meta.dirname, 'bench'),
  publicDir: resolve(import.meta.dirname, 'public'),
  base: './',
  build: { outDir: resolve(import.meta.dirname, 'dist'), emptyOutDir: true },
  worker: { format: 'es' },
});
