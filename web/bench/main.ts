import type { LoadResult, ModelEntry, WorkerReply } from './types.ts';

declare global {
  interface Window {
    runBench: (file: string) => Promise<LoadResult>;
  }
}

function runBench(file: string): Promise<LoadResult> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    const finish = () => worker.terminate();
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      finish();
      if (event.data.ok) resolve(event.data.result);
      else reject(new Error(event.data.error));
    };
    worker.onerror = (event) => {
      finish();
      reject(new Error(event.message));
    };
    worker.postMessage(new URL(`models/${file}`, location.href).href);
  });
}
window.runBench = runBench;

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length / 2;
  return ((sorted[Math.floor(middle)] ?? 0) + (sorted[Math.ceil(middle) - 1] ?? 0)) / 2;
}

// Manual mode, for measuring on a phone.
const button = document.querySelector<HTMLButtonElement>('#run')!;
const output = document.querySelector<HTMLPreElement>('#output')!;
button.addEventListener('click', async () => {
  button.disabled = true;
  output.textContent = `${navigator.userAgent}\ncrossOriginIsolated: ${crossOriginIsolated}\n\n`;
  try {
    const models: ModelEntry[] = await (await fetch('models/manifest.json')).json();
    for (const model of models) {
      output.textContent += `${model.name} (${(model.bytes / 1e6).toFixed(1)} MB) ... `;
      try {
        const { createMs, runMs } = await runBench(model.file);
        output.textContent += `create ${createMs.toFixed(0)} ms, run ${median(runMs).toFixed(0)} ms\n`;
      } catch (error) {
        output.textContent += `failed: ${String(error)}\n`;
      }
    }
  } finally {
    button.disabled = false;
  }
});
