import * as ort from 'onnxruntime-web/wasm';
import type { LoadResult, WorkerReply } from './types.ts';

const INPUT_SIZE = 224;
const WARMUP_RUNS = 5;
const TIMED_RUNS = 30;

// GitHub Pages cannot send the headers needed for threads, so measure one thread.
ort.env.wasm.numThreads = 1;

async function measure(url: string): Promise<LoadResult> {
  let start = performance.now();
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const fetchMs = performance.now() - start;

  start = performance.now();
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  const createMs = performance.now() - start;

  // Speed does not depend on pixel values, so a fixed pseudo-random image is enough.
  const pixels = Float32Array.from(
    { length: 3 * INPUT_SIZE * INPUT_SIZE },
    (_, i) => Math.sin(i) * 2,
  );
  const feeds = { image: new ort.Tensor('float32', pixels, [1, 3, INPUT_SIZE, INPUT_SIZE]) };
  const timeRun = async (): Promise<number> => {
    const began = performance.now();
    await session.run(feeds);
    return performance.now() - began;
  };

  const firstRunMs = await timeRun();
  for (let i = 1; i < WARMUP_RUNS; i++) await timeRun();
  const runMs: number[] = [];
  for (let i = 0; i < TIMED_RUNS; i++) runMs.push(await timeRun());
  await session.release();
  return { fetchMs, createMs, firstRunMs, runMs };
}

self.onmessage = async (event: MessageEvent<string>) => {
  let reply: WorkerReply;
  try {
    reply = { ok: true, result: await measure(event.data) };
  } catch (error) {
    reply = { ok: false, error: String(error) };
  }
  self.postMessage(reply);
};
