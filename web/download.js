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

  let response;
  try {
    response = await fetch(url);
  } catch {
    throw new Error("The download couldn't start. Check your internet connection.");
  }
  if (!response.ok) throw new Error(`The download failed (error ${response.status}).`);

  // Read it piece by piece, so the page can show progress.
  const total = Number(response.headers.get("Content-Length")) || 0;
  const pieces = [];
  let received = 0;
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read().catch(() => {
      throw new Error("The download was interrupted.");
    });
    if (done) break;
    pieces.push(value);
    received += value.length;
    onProgress(received, total);
  }
  const file = new Blob(pieces);

  // Storing it can fail (disk full, private window). The model still works; it just isn't kept.
  try {
    await cache?.put(url, new Response(file));
  } catch (error) {
    console.warn("couldn't store the file for next time:", error);
  }
  return file.arrayBuffer();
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
