# The browser demo: the model in plain JavaScript

**Goal:** let anyone chat with the final model without a server, an install, or a GPU. The page
downloads the weights and runs the model on the visitor's own device.

Terms: [GLOSSARY.md](../GLOSSARY.md#the-browser-demo).

> **One sentence to remember:** running a trained model needs only matrix-times-vector products and a
> few small functions, so about 400 lines of JavaScript, with no libraries, give the same text as PyTorch.

**Status:** done and tested locally. 7 new tests (350 in total).

---

## 1. Why this is possible

Training needs gradients, optimizers and a GPU. *Running* the model needs none of that. For one token:

| step | work |
|---|---|
| look up the token's embedding | copy 768 numbers |
| 12 blocks of attention + SwiGLU | ~85M multiplications |
| score all 32,768 tokens | 25M multiplications |

That's 110M multiplications, one per parameter, plus attention over the cached tokens (small at our
lengths). One CPU thread in JavaScript does about a billion per second, so about 0.1 s per token.

It only works because of the KV cache from [milestone 9](09_milestone_inference.md). Without it, every new
token would mean re-running the whole conversation.

## 2. The files

| file | same job as |
|---|---|
| [web/tokenizer.js](../web/tokenizer.js) | `llm/tokenizer.py`: encode and decode |
| [web/weights.js](../web/weights.js) | reads the safetensors file; the two matrix loops where the time goes |
| [web/model.js](../web/model.js) | `llm/model.py`, `attention.py`, `rope.py`, `norms.py`, `mlp.py` |
| [web/sampling.js](../web/sampling.js) | `llm/sampling.py`: temperature, top-k, top-p |
| [web/chat.js](../web/chat.js) | `llm/chat_template.py` + the generation loop |
| [web/download.js](../web/download.js) | fetches the files and keeps them for the next visit |
| [web/worker.js](../web/worker.js) | runs all of the above on a second thread |
| [web/app.js](../web/app.js) | the page: messages, buttons, progress |
| [llm/quantize.py](../llm/quantize.py) | makes the 8-bit weights |

`model.js` handles one token at a time, with no batch dimension. Two things get simpler than in Python:
there is no causal mask (future tokens aren't in the cache yet), and a prompt is just the same
function called once per token.

## 3. 8-bit weights: 441 MB → 111 MB

Each row of a weight matrix is stored as whole numbers from -127 to 127 plus one float, its scale:

    scale = max|row| / 127        stored = round(row / scale)        used = stored * scale

A small example, the row `[0.50, -0.20, 0.03]`:

| | | | |
|---|---|---|---|
| weight | 0.50 | -0.20 | 0.03 |
| stored (scale 0.003937) | 127 | -51 | 8 |
| used | 0.5000 | -0.2008 | 0.0315 |

The error is at most half a step. Small weights lose the most *relative* precision (0.03 became 0.0315),
but they also contribute the least to the sum.

| weights | download | loss on held-out chat replies |
|---|---|---|
| 32-bit | 441 MB | 1.3426 |
| **8-bit** | **111 MB** | **1.3427** |

The loss barely moves: each output adds up 768 or more products, and rounding errors that go up and down at
random mostly cancel.

8-bit shrinks the *download and memory*, and isn't meant for speed: the loop still multiplies in floating
point. On this PC, Node ran 9.1 tokens/s with 8-bit weights and 7.9 with 32-bit, from one short run each,
so don't read much into the difference.

## 4. How we know it's right

A wrong sign in RoPE wouldn't crash. It would just make the model a bit worse, which is hard to
notice in a model this small. So the JavaScript is compared with PyTorch number by number:

- **Tokenizer:** 17 tricky texts (emoji, Arabic, odd spaces, typed special tokens) and 3,000 random
  ones give identical ids.
- **Model:** on the real weights, the largest logit difference is about 1e-5, and the greedy text is
  identical for three prompts, with both 32-bit and 8-bit weights.
- **Sampling:** the same tokens survive top-k and top-p, with the same probabilities.
- **The page itself** was tried in Chrome: first and second visit, dropped and stalled downloads,
  follow-up questions, Stop, a message that's too long, and a phone-sized screen. Other browsers
  and real phones haven't been tested.

The hardest part to translate was one line, the tokenizer's split pattern. JavaScript has no possessive
quantifiers (`?+`, `++`), and its `\s` covers slightly different characters than Python's `regex`.

## 5. Four details worth reading

- **The worker** ([web/worker.js](../web/worker.js)): on the page's own thread, each token would freeze
  the page for 0.1 s. The worker also has to pause after every token, or it would never see "stop".
- **Reusing the cache between turns** (`reply()` in [web/chat.js](../web/chat.js)): the new prompt repeats
  the whole conversation. Everything identical to what's already cached is skipped, so only the new
  message is read.
- **Resuming the download** (`download()` in [web/download.js](../web/download.js)): on a slow line, 111 MB
  rarely arrive in one go. The page keeps what it has and asks for the rest with an HTTP `Range` header.
- **Text safety:** everything enters the page through `textContent`. A model can write
  `<script>`, and it must stay text.

## 6. Run it

```powershell
python scripts/export_for_hub.py     # makes publish/hub_model from the checkpoints
python scripts/export_web.py         # ~1 min: 8-bit weights, quality, JavaScript vs PyTorch
python scripts/serve_web.py          # then open http://127.0.0.1:8000
```

## 7. Limits, and things to try

- About 9 tokens/s on a desktop CPU. Phones will be slower. The next step up would be WebAssembly (several
  numbers per CPU instruction) or WebGPU, at the cost of code that's harder to read.
- **Try temperature 0** and ask the same question twice: the reply is identical. Then try 1.5.
- **Try 4 bits:** in `quantize_rows` ([llm/quantize.py](../llm/quantize.py)), change every 127 to 7, and rerun `export_web.py`
  (the file stays the same size, but you'll see what the coarser rounding does to the loss).
