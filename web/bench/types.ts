export interface ModelEntry {
  name: string;
  file: string;
  bytes: number;
}

export interface LoadResult {
  fetchMs: number;
  createMs: number;
  firstRunMs: number;
  runMs: number[];
}

export type WorkerReply = { ok: true; result: LoadResult } | { ok: false; error: string };
