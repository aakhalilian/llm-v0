/*
The model runs here, in a Web Worker: a second thread next to the page.

One token takes about a tenth of a second of solid computing. On the page's
own thread that would freeze scrolling, typing and the Stop button.

The page and the worker talk through messages:
    page -> worker   {type: "check"}                      is the model stored from an earlier visit?
                     {type: "load"}                       download (or read) it and get ready
                     {type: "chat", messages, options}    write the next reply
                     {type: "stop"}                       stop writing
    worker -> page   {type: "checked", downloaded}
                     {type: "progress", received, total}, then {type: "ready"}
                     {type: "reading", done, total}, {type: "text", text}, then {type: "finished", ...}
                     {type: "error", during, message}
*/

import { ChatSession } from "./chat.js";
import { getModelFiles, isDownloaded } from "./download.js";
import { Model } from "./model.js";
import { Tokenizer } from "./tokenizer.js";
import { parseSafetensors } from "./weights.js";

let session = null;
let stopRequested = false;

self.onmessage = async ({ data: request }) => {
  try {
    if (request.type === "check") self.postMessage({ type: "checked", downloaded: await isDownloaded() });
    else if (request.type === "load") await load();
    else if (request.type === "chat") await chat(request.messages, request.options);
    else if (request.type === "stop") stopRequested = true;
  } catch (error) {
    self.postMessage({ type: "error", during: request.type, message: error.message });
  }
};

async function load() {
  const { config, tokenizerData, weights } = await getModelFiles(
    (received, total) => self.postMessage({ type: "progress", received, total }));
  session = new ChatSession(new Model(config.model, parseSafetensors(weights)), new Tokenizer(tokenizerData));
  self.postMessage({ type: "ready" });
}

async function chat(messages, options) {
  stopRequested = false;
  const reply = session.reply(messages, options);
  let tokens = 0;
  let firstTokenAt = 0;
  while (true) {
    const { value, done } = await reply.next();
    if (done) {
      finish(tokens, firstTokenAt, value.finished ? "complete" : "length");
      return;
    }
    if (value.type === "text") {
      if (tokens === 0) firstTokenAt = performance.now();
      tokens++;
    }
    self.postMessage(value);
    await letMessagesIn();
    if (stopRequested) {
      finish(tokens, firstTokenAt, "stopped");
      return;
    }
  }
}

function finish(tokens, firstTokenAt, reason) {
  // Speed counts from the first token on, so the time spent reading the prompt isn't included.
  const seconds = (performance.now() - firstTokenAt) / 1000;
  self.postMessage({ type: "finished", reason, tokens, tokensPerSecond: tokens > 1 ? (tokens - 1) / seconds : null });
}

/*
A worker only receives messages between tasks. Without a pause after each
token, "stop" would wait until the whole reply is done. Sending ourselves a
message is the shortest pause there is (setTimeout waits at least 4 ms).
*/
const channel = new MessageChannel();
function letMessagesIn() {
  return new Promise((resolve) => {
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(null);
  });
}
