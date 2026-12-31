/*
Getting the model files, and keeping them for the next visit.

The browser's Cache Storage keeps the files on the visitor's own disk, so the
111 MB are downloaded once. (Browsers may clear it when space runs low, and
private windows start empty. Then the page simply downloads again.)
*/

// Published weights live in the Hugging Face model repo: GitHub refuses files
// over 100 MB. When testing on your own machine, scripts/serve_web.py serves
// the local export at /model/ instead.
const isLocalTest = ["localhost", "127.0.0.1"].includes(location.hostname);
const BASE_URL = isLocalTest
  ? new URL("/model/", location.origin).href
  : "https://huggingface.co/k3ntaki/llm-v0-110m/resolve/main/web/";

const WEIGHTS_URL = `${BASE_URL}model-int8.safetensors`;
const CACHE_NAME = "llm-v0-web-1";   // change the number when new weights are published

/** Has an earlier visit already stored the weights? */
export async function isDownloaded() {
  const cache = await openCache();
  return Boolean(cache && await cache.match(WEIGHTS_URL));
}

/** Returns {config, tokenizerData, weights}. onProgress(receivedBytes, totalBytes) covers the weights. */
export async function getModelFiles(onProgress) {
  const [config, tokenizerData] = await Promise.all([
    getFile(`${BASE_URL}config.json`).then(parseJson),
    getFile(`${BASE_URL}tokenizer.json`).then(parseJson),
  ]);
  const weights = await getFile(WEIGHTS_URL, onProgress);
  return { config, tokenizerData, weights };
}

async function getFile(url, onProgress = () => {}) {
  const cache = await openCache();
  const stored = await cache?.match(url);
  if (stored) return stored.arrayBuffer();

  const file = await download(url, onProgress);

  // Storing it can fail (disk full, private window). The model still works; it just isn't kept.
  try {
    await cache?.put(url, new Response(file));
  } catch (error) {
    console.warn("couldn't store the file for next time:", error);
  }
  return file.arrayBuffer();
}

/*
DOWNLOADS THAT SURVIVE A BAD CONNECTION
111 MB takes minutes on a slow line, and slow lines also drop. So the pieces
that have arrived are kept, and after a break we ask the server for the rest
only ("Range: bytes=5000000-"). The page gives up after several tries in a
row that brought nothing new; its "Continue" button then continues from the
same point, because the pieces stay in `partial`.
*/
const MAX_FAILED_TRIES = 5;
const STALL_MS = 20_000;       // no data for this long counts as a dropped connection
const partial = new Map();     // url -> {pieces, received, total}

async function download(url, onProgress) {
  if (!partial.has(url)) partial.set(url, { pieces: [], received: 0, total: 0 });
  const state = partial.get(url);

  let failedTries = 0;
  while (true) {
    const before = state.received;
    try {
      await downloadRest(url, state, onProgress);
      break;
    } catch (error) {
      if (error.permanent) throw error;                       // e.g. "not found": asking again won't help
      failedTries = state.received > before ? 0 : failedTries + 1;
      if (failedTries >= MAX_FAILED_TRIES) {
        throw new Error("The download keeps getting interrupted. Check your connection, then continue.");
      }
      await new Promise((resolve) => setTimeout(resolve, 1000 * 2 ** failedTries));   // 1, 2, 4, ... seconds
    }
  }
  partial.delete(url);
  return new Blob(state.pieces);
}

/** One request for everything we don't have yet. Throws if it breaks off; `state` keeps what arrived. */
async function downloadRest(url, state, onProgress) {
  const controller = new AbortController();
  let stallTimer = 0;
  const expectData = () => {
    clearTimeout(stallTimer);
    stallTimer = setTimeout(() => controller.abort(), STALL_MS);
  };

  try {
    expectData();
    const headers = state.received > 0 ? { Range: `bytes=${state.received}-` } : {};
    const response = await fetch(url, { headers, signal: controller.signal });
    if (!response.ok) {
      const error = new Error(`The download failed (error ${response.status}).`);
      error.permanent = response.status >= 400 && response.status < 500 && ![408, 429].includes(response.status);
      throw error;
    }
    if (response.status !== 206) {   // 206 = "here is the part you asked for"; anything else is the whole file
      state.pieces = [];
      state.received = 0;
    }
    // Content-Length counts this response only, so add what we already had.
    const length = Number(response.headers.get("Content-Length")) || 0;
    state.total = length ? state.received + length : 0;

    const reader = response.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      expectData();
      state.pieces.push(value);
      state.received += value.length;
      onProgress(state.received, state.total);
    }
    if (state.total && state.received < state.total) throw new Error("The connection closed early.");
  } finally {
    clearTimeout(stallTimer);
  }
}

async function openCache() {
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null;   // storage is switched off in this browser
  }
}

function parseJson(buffer) {
  return JSON.parse(new TextDecoder().decode(buffer));
}
