// Runs the built benchmark page in the installed Chrome.
// Usage: node scripts/run-bench.ts <run-name>   (writes docs/stage0/bench-<run-name>.json)
// Finished models are saved as they go, so an interrupted run can be restarted.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, release, totalmem } from 'node:os';
import { join, resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { chromium } from 'playwright';
import { preview } from 'vite';
import type { LoadResult, ModelEntry } from '../bench/types.ts';

const LOADS = 3;
const web = resolve(import.meta.dirname, '..');
const runName = process.argv[2] ?? 'laptop';
const outDir = resolve(web, '../docs/stage0');
const outFile = join(outDir, `bench-${runName}.json`);

const sizes = (path: string) => {
  const data = readFileSync(path);
  return { bytes: data.length, gzipBytes: gzipSync(data).length };
};
const percentile = (values: number[], p: number): number => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(p * sorted.length) - 1)]!;
};
const round = (value: number) => Math.round(value * 10) / 10;

const manifest: ModelEntry[] = JSON.parse(
  readFileSync(join(web, 'dist/models/manifest.json'), 'utf-8'),
);
const assets = join(web, 'dist/assets');
const runtime = readdirSync(assets).map((file) => ({ file, ...sizes(join(assets, file)) }));

mkdirSync(outDir, { recursive: true });
const report = existsSync(outFile)
  ? JSON.parse(readFileSync(outFile, 'utf-8'))
  : { machine: {}, settings: {}, runtime, models: {} };

const server = await preview({ configFile: join(web, 'vite.config.ts'), preview: { port: 4173 } });
const url = server.resolvedUrls!.local[0]!;
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  for (const model of manifest) {
    if (report.models[model.name]) continue;
    const loads: LoadResult[] = [];
    for (let i = 0; i < LOADS; i++) {
      const context = await browser.newContext(); // a fresh context has an empty cache
      const page = await context.newPage();
      await page.goto(url);
      report.machine = {
        cpu: cpus()[0]!.model,
        logicalCores: cpus().length,
        ramGB: Math.round(totalmem() / 2 ** 30),
        os: release(),
        browser: `Chrome ${browser.version()} (headless)`,
      };
      report.settings = {
        loadsPerModel: LOADS,
        warmupRuns: 5,
        timedRunsPerLoad: 30,
        threads: 1,
        crossOriginIsolated: await page.evaluate(() => crossOriginIsolated),
        server: 'vite preview on localhost (no network delay)',
      };
      loads.push(await page.evaluate((file) => window.runBench(file), model.file));
      await context.close();
    }
    const runs = loads.flatMap((load) => load.runMs);
    report.models[model.name] = {
      ...sizes(join(web, 'dist/models', model.file)),
      createMsMedian: round(percentile(loads.map((l) => l.createMs), 0.5)),
      fetchMsMedian: round(percentile(loads.map((l) => l.fetchMs), 0.5)),
      firstRunMsMedian: round(percentile(loads.map((l) => l.firstRunMs), 0.5)),
      runMsMedian: round(percentile(runs, 0.5)),
      runMsP95: round(percentile(runs, 0.95)),
      timedRuns: runs.length,
    };
    writeFileSync(outFile, JSON.stringify(report, null, 2) + '\n');
    console.log(model.name, report.models[model.name]);
  }
} finally {
  await browser.close();
  await server.close();
}
