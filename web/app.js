/*
The page: shows the conversation and passes work to worker.js.

Everything the user or the model writes goes into the page through
textContent, never innerHTML, so text can't turn into markup or scripts.
*/

const element = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

const messages = [];        // the conversation so far: [{role, content}, ...]
let modelReady = false;
let replyElement = null;    // the reply being written, or null

// ---------------------------------------------------------------------------
// Loading the model
// ---------------------------------------------------------------------------

function startLoading() {
  element("start").hidden = true;
  element("progress-area").hidden = false;
  setProgress("Getting the model ready…", null);
  worker.postMessage({ type: "load" });
}

function setProgress(text, fraction) {
  element("progress-text").textContent = text;
  const bar = element("progress");
  if (fraction === null) bar.removeAttribute("value");   // unknown: the bar just moves
  else bar.value = fraction;
}

element("start").addEventListener("click", startLoading);

// ---------------------------------------------------------------------------
// The conversation
// ---------------------------------------------------------------------------

function addMessage(role, text) {
  const item = document.createElement("li");
  item.className = `message ${role}`;
  const speaker = document.createElement("span");
  speaker.className = "speaker";
  speaker.textContent = role === "user" ? "You" : "Model";
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text;
  item.append(speaker, body);
  element("messages").append(item);
  return body;
}

function send(text) {
  const content = text.trim();
  if (!content || !modelReady || replyElement) return;
  element("examples").hidden = true;
  messages.push({ role: "user", content });
  addMessage("user", content);
  replyElement = addMessage("assistant", "");
  replyElement.setAttribute("aria-busy", "true");   // screen readers wait for the whole reply
  element("prompt").value = "";
  element("status").textContent = "Reading your message…";
  updateControls();
  keepBottomInView(true);
  worker.postMessage({
    type: "chat",
    messages,
    options: {
      temperature: Number(element("temperature").value),
      maxNewTokens: Number(element("max-tokens").value),
    },
  });
}

function finishReply({ reason, tokens, tokensPerSecond }) {
  const text = replyElement.textContent.trim();
  replyElement.textContent = text;
  replyElement.removeAttribute("aria-busy");
  if (text) {
    messages.push({ role: "assistant", content: text });
  } else {
    // Stopped before the first word: take the question back too, so the
    // conversation keeps alternating between user and assistant.
    replyElement.parentElement.previousElementSibling.remove();
    replyElement.parentElement.remove();
    element("prompt").value = messages.pop().content;
  }
  replyElement = null;

  const speed = tokensPerSecond ? `${tokens} tokens at ${tokensPerSecond.toFixed(1)} per second` : `${tokens} tokens`;
  const notes = { complete: "", length: ". Cut off at the reply length limit", stopped: ". Stopped" };
  element("status").textContent = `${speed}${notes[reason]}.`;
  updateControls();
  focusPrompt();
}

function updateControls() {
  const busy = replyElement !== null;
  element("prompt").disabled = !modelReady;
  element("send").hidden = busy;
  element("send").disabled = !modelReady;
  element("stop").hidden = !busy;
  element("clear").disabled = busy || messages.length === 0;
}

/** Ready to type, but not on touch screens: there it would open the keyboard over the reply. */
function focusPrompt() {
  if (window.matchMedia("(pointer: fine)").matches) element("prompt").focus();
}

/** Follow the text as it's written, unless the reader has scrolled up. */
function keepBottomInView(always = false) {
  const page = document.documentElement;
  const distance = page.scrollHeight - window.innerHeight - window.scrollY;
  if (always || distance < 120) window.scrollTo(0, page.scrollHeight);
}

element("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  send(element("prompt").value);
});
element("prompt").addEventListener("keydown", (event) => {
  // Enter sends, Shift+Enter starts a new line. isComposing: an input method
  // (Chinese, Japanese, ...) uses Enter to accept a word, which must not send.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send(element("prompt").value);
  }
});
element("stop").addEventListener("click", () => worker.postMessage({ type: "stop" }));
element("clear").addEventListener("click", () => {
  messages.length = 0;
  element("messages").replaceChildren();
  element("examples").hidden = false;
  element("status").textContent = "";
  updateControls();
  focusPrompt();
});
for (const button of document.querySelectorAll("#examples button")) {
  button.addEventListener("click", () => send(button.textContent));
}
for (const id of ["temperature", "max-tokens"]) {
  const show = () => { element(`${id}-value`).textContent = element(id).value; };
  element(id).addEventListener("input", show);
  show();   // browsers may restore an old slider position after a reload
}

// ---------------------------------------------------------------------------
// Messages from the worker
// ---------------------------------------------------------------------------

const megabytes = (bytes) => Math.round(bytes / 1e6);

const handlers = {
  checked({ downloaded }) {
    if (downloaded) startLoading();              // nothing to download, so no need to ask
    else element("start").disabled = false;
  },
  progress({ received, total }) {
    if (total) setProgress(`Downloading: ${megabytes(received)} of ${megabytes(total)} MB`, received / total);
    else setProgress(`Downloading: ${megabytes(received)} MB`, null);
    if (received === total) setProgress("Getting the model ready…", null);
  },
  ready() {
    modelReady = true;
    element("loader").hidden = true;
    element("chat").hidden = false;
    updateControls();
    focusPrompt();
  },
  reading({ done, total }) {
    element("status").textContent = `Reading your message: ${done} of ${total} tokens`;
  },
  text({ text }) {
    if (!replyElement.textContent) element("status").textContent = "Writing…";
    replyElement.textContent += text;
    keepBottomInView();
  },
  finished: finishReply,
  error({ during, message }) {
    if (during === "chat") {
      finishReply({ reason: "stopped", tokens: 0, tokensPerSecond: null });
      element("status").textContent = message;
    } else {
      setProgress(message, 0);
      element("start").hidden = false;
      element("start").disabled = false;
      element("start").textContent = "Try again";
    }
  },
};
worker.onmessage = ({ data }) => handlers[data.type](data);
worker.onerror = () => handlers.error({
  during: "load", message: "This browser couldn't start the model. A recent Chrome, Edge, Firefox or Safari is needed.",
});

updateControls();
worker.postMessage({ type: "check" });
