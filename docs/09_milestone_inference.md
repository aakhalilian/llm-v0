# Milestone 9: inference (KV cache, sampling, speed, attention heatmaps)

**Goal:** make generation fast and controllable, measure it honestly, and look
inside the model while it reads.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-9-inference).

> **One sentence to remember:** training is limited by arithmetic, generation
> by moving memory. A decode step does almost no math, but it has to read
> every weight and the whole cache. That's why the cache exists and why MLA
> shrinks it, and on our PC even the CPU's overhead matters more than the
> math.

**Status:** done. 50 new tests (267 in total, all passing).

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/kv_cache.py](../llm/kv_cache.py) | `KVCache`: preallocated per-layer buffers, `store` / `advance` / `reset` |
| [llm/attention.py:85](../llm/attention.py#L85) | `attention_to_cache`: new queries against all cached keys, with an offset mask |
| [llm/attention.py:121](../llm/attention.py#L121) | `grouped_attention_to_cache`: GQA/MQA without copying the shared K/V heads |
| [llm/attention.py:256](../llm/attention.py#L256) | `CausalSelfAttention.forward_cached` |
| [llm/mla.py:232](../llm/mla.py#L232) | `MultiHeadLatentAttention.forward_cached`: absorbed decode, decompressed prefill |
| [llm/model.py:216](../llm/model.py#L216) | `GPT.forward_cached`: embeddings, blocks, logits for the new tokens only |
| [llm/sampling.py](../llm/sampling.py) | temperature, `top_k_filter`, `top_p_filter`, `next_token_logits`, `generate` |
| [sample.py](../sample.py) | `--top-p`, `--no-cache`, prints tokens/s |
| [scripts/benchmark_generation.py](../scripts/benchmark_generation.py) | speed with/without cache, by length and batch |
| [scripts/kv_cache_long_context.py](../scripts/kv_cache_long_context.py) | measured cache memory and GPU work at 32K: MHA vs GQA vs MLA |
| [scripts/attention_heatmap.py](../scripts/attention_heatmap.py) | heatmaps for one prompt, and a score for each head type |
| [tests/test_inference.py](../tests/test_inference.py) | 50 tests |

---

## 2. The idea: why a cache works

Generating token 101 needs the attention of token 101 over tokens 1..100, in
every layer. That needs the **keys and values** of tokens 1..100.

Milestone 3's `generate()` recomputed them: every step ran the whole sequence
through the model again. Writing N tokens therefore cost
1 + 2 + ... + N ≈ N²/2 token-passes.

**The key fact:** in causal attention, token s's key and value depend only on
tokens 0..s. Nothing that comes later can change them. So compute them once
and store them:

```
step t:   q_t, k_t, v_t = projections of the ONE new token
          cache[layer] += (k_t, v_t)
          out_t = softmax(q_t · [k_1 … k_t]ᵀ / √d) · [v_1 … v_t]
```

The MLP and the norms work on each token by itself, so they need no cache at
all ([model.py:87](../llm/model.py#L87)).

**Two phases:**
- **Prefill:** the prompt, all tokens in one parallel pass. It fills the cache
  and gives the first prediction. This is like a training forward pass:
  compute-heavy and efficient.
- **Decode:** one token per step. There's very little math per step, but every
  weight (220 MB in bf16) and the whole cache must be read from GPU memory.
  Decode is **memory-bound**.

---

## 3. The cache ([kv_cache.py](../llm/kv_cache.py))

**What's stored depends on the attention variant**, and the cache doesn't care
which one it serves:

| attention | entries per layer | shape |
|---|---|---|
| MHA / GQA / MQA | keys, values | (B, n_kv_head, T, head_dim) each |
| MLA | latents, shared RoPE keys | (B, T, d_c) and (B, 1, T, d_R) |

The only thing they share is that **time is the second-to-last axis**. That's
all `store` needs to know.

**Preallocation.** The obvious code, `torch.cat([old_keys, new_key])`, copies
the whole cache every step, which brings the N² cost back in a smaller form.
Instead each buffer is allocated **once**, for a full context
([line 66](../llm/kv_cache.py#L66)). Each step writes into the next free slots
and hands attention a **view** of the filled part,
`buffer[..., :length, :]`. A view is a window onto the same memory, not a
copy, and a test checks that
(`test_cache_writes_in_place_and_returns_everything_stored`).

**One length for all layers.** Every layer stores the same tokens. Each layer
writes at slots `length .. length + T_new - 1`, and `GPT.forward_cached` calls
`advance(T_new)` once after the last layer
([model.py:216](../llm/model.py#L216)).

**Positions.** A new token at position 517 must be rotated by RoPE for
position 517, not 0. So `_keys_and_values` and MLA's `compress` and `queries`
take a `start_position` ([attention.py:194](../llm/attention.py#L194)). For the
M3 baseline with learned positions, the embedding lookup uses the true
positions too. Forgetting this is the classic cache bug. With it deliberately
broken, the test below fails by 0.047, thousands of times its tolerance.

### 3.1 Attending to the cache: the offset mask ([attention.py:85](../llm/attention.py#L85))

New queries are the **last** T_new positions. Query i sits at position
T_all - T_new + i and may see keys 0 .. T_all - T_new + i:

```
T_all = 6, T_new = 2:          keys 0 1 2 3 4 5
   query at position 4:              ✓ ✓ ✓ ✓ ✓ ·
   query at position 5:              ✓ ✓ ✓ ✓ ✓ ✓
```

There are three cases:
- **Decode** (T_new = 1): the new token may see everything stored, so no mask.
- **Prefill** of an empty cache (T_new = T_all): the ordinary causal mask.
- **A chunk on top of a non-empty cache:** an explicit mask. SDPA's
  `is_causal=True` would be **wrong** here, because it aligns the triangle to
  the top-left corner (query 0 sees only key 0).

### 3.2 GQA without copies ([attention.py:121](../llm/attention.py#L121))

The training path shares GQA's K/V heads with `repeat_interleave`, which
copies. Against a 32K-token cache, that rebuilds full-size keys and values
(1.2 GB) **every step**, which defeats the point of a smaller cache. PyTorch's
`enable_gqa=True` avoids the copy, but on our build it falls back to the slow
reference implementation (42 ms vs 4.5 ms per prefill chunk, measured).

The trick: query heads 0..2 all use K/V head 0, heads 3..5 use K/V head 1, and
so on. So regroup the queries:

```
q (B, 12 heads, T_new, 64)  ->  (B, 4 groups, 3 × T_new, 64)
```

Each K/V head then answers its group's queries in one ordinary attention
call. That means no copies and the fast kernel: 1.6 ms per layer at 32K,
against 2.3 ms with copies.

### 3.3 MLA: absorb for decode, decompress for prefill ([mla.py:232](../llm/mla.py#L232))

Milestone 6 built `attention_from_cache`, which attends straight from the
latents with **weight absorption**. W_UK is folded into the query and W_UV
applied after the average, so full keys never exist. That's ideal for decode:
each step reads only 160 numbers per token per layer.

For prefill, though, it computes a full (queries × keys) score matrix per head
in float32, outside any fused kernel. A 512-token chunk at 16K tokens took
**2.7 s** that way, because the temporary matrices pushed GPU memory into
Windows' slow shared-memory fallback. **DeepSeek decompresses during prefill**,
and so do we now. With many queries, rebuild the full keys and values
temporarily (`decompress`, [mla.py:146](../llm/mla.py#L146)) and use the fused
kernel. The cache itself stays small either way. The long-context script went
from 2.5 minutes to 23 seconds.

### 3.4 Past the context window

The model only ever saw 1,024 tokens. When the cache is full,
`next_token_logits` ([sampling.py:83](../llm/sampling.py#L83)) empties it and
prefills the most recent **half** context. That leaves room for 512 cheap
decode steps before the next restart. The no-cache loop instead slides its
window by one token every step, so the two produce slightly different text
past 1,024 tokens, but never before.

---

## 4. Sampling ([sampling.py](../llm/sampling.py))

Each step gives one logit per token in the 32k vocabulary. Three filters
shape the choice, applied in this order
([choose_next_token, line 65](../llm/sampling.py#L65)):

1. **Temperature:** `logits / T`, then softmax. T = 0.5 doubles every logit
   gap, so the top token gains; T = 2 halves the gaps, flattening the choice.
   T = 0 is greedy.
2. **Top-k** ([line 38](../llm/sampling.py#L38)): everything below the k-th
   largest logit becomes -inf.
3. **Top-p** ([line 44](../llm/sampling.py#L44)): sort, take the cumulative
   sum, and drop a token once the tokens **before** it already reach p:

```
sorted probabilities:     0.50  0.30  0.15  0.05      p = 0.75
sum of the ones before:   0.00  0.50  0.80  0.95
keep (before < p)?         yes   yes    no    no   ->  renormalized: 0.625, 0.375
```

The most likely token is always kept, since nothing comes before it.

### 4.1 Worked example: how many tokens does top-p 0.9 keep? (real model)

| prompt | top tokens | kept by top-p 0.9 |
|---|---|---|
| `def add(a, b):` ↵ `    return a` | " +" 56%, "," 6%, " -" 5% | **17** |
| "The capital of France is" | " Paris" 21%, " the" 15%, " located" 6% | 486 |
| "The Eiffel Tower is in" | " the" 43%, " Paris" 6% | 601 |
| "My favourite food is" | " the" 8%, " chicken" 6% | **886** |

- **Top-p adapts:** 17 candidates where the code is predictable, 886 where
  anything goes. Top-k 50 would keep 50 in all four cases.
- **The small model is rarely confident.** Even for Paris it gives only 21%,
  and the 90% nucleus holds hundreds of tokens, most of them poor. That's why
  `sample.py` defaults to top-k 50: a hard cap protects a small model from its
  long tail better than top-p alone. Combining both (`--top-k 50 --top-p 0.9`)
  is common practice.

---

## 5. Correctness: tests ([test_inference.py](../tests/test_inference.py))

**The central test, `test_cached_logits_match_full_forward`:** feed the same
16 tokens in four ways (all at once, prefill then single tokens, one at a
time, uneven chunks 4 + 5 + 7) and compare every logit with one `forward()`
call. It runs for 7 variants: the M3 baseline (learned positions), modern MHA,
GQA, MQA, MLA, MLA with query compression, and MoE. That makes 28 cases, all
equal to 1e-5 in float32.

Other tests:
- greedy generation is identical with and without the cache;
- generation past the context restarts the cache without errors, and a prompt
  longer than the context uses its most recent tokens;
- the allocated bytes equal milestone 6's formula exactly;
- the cache refuses to overflow, writes in place, and keeps its buffers on
  reset;
- top-k keeps exactly k tokens; top-p keeps the right set, renormalizes, and
  adapts (1 token for a confident distribution, 18 of 20 for a flat one);
- tiny top-p and top-k = 1 both equal greedy; low temperature concentrates the
  samples.

**On the real model, in float32,** greedy text with and without the cache is
identical for 200 tokens (max logit difference 0.0001). **In bf16** they split
at token 18: the top two logits were 9.875 and 9.8125, one bf16 rounding step
apart, and the two paths add numbers in a different order. That isn't a bug;
it's what bf16 does to near-ties.

---

## 6. Speed ([benchmark_generation.py](../scripts/benchmark_generation.py))

`m85_general`, bf16 autocast, after a warm-up:

```
1. Cost of ONE decode step when the sequences are already T tokens long
           ---------- batch 1 ----------  ---------- batch 16 ---------
        T   no cache     cache  speed-up   no cache     cache  speed-up
       16     12.7ms    19.4ms      0.7x     14.1ms    16.5ms      0.9x
      128     13.3ms    14.4ms      0.9x     42.0ms    18.3ms      2.3x
      512     19.4ms    19.6ms      1.0x    155.3ms    11.2ms     13.9x
     1000     23.1ms    15.0ms      1.5x    305.0ms    15.1ms     20.2x

2. Generating 1000 tokens from a 16-token prompt (batch 1)
   no cache:     62 tokens/s
   cache:        80 tokens/s   (1.3x)

3. Batch size, with the cache (256 new tokens per sequence)
    batch  tokens/s  per sequence  cache memory
        1        82            82         38 MB
        4       318            80        151 MB
       16      1251            78        604 MB
       64      5122            80       2416 MB

4. Prefill of a 1024-token prompt: 25 ms = 40,984 tokens/s
```

### 6.1 The surprise: at batch 1 the cache barely helps

I expected a large speed-up at batch 1 and got 1.3x. **The profiler explains it:**

| one decode step, batch 1 | |
|---|---|
| GPU kernels launched | ~730 |
| GPU actually busy | ~3 ms |
| wall-clock time | ~13–15 ms |

The GPU is idle about 80% of the time, waiting for Python and the CPU to queue
the next small kernel. Each layer launches dozens: RMSNorm alone is several
(square, mean, add, rsqrt, multiply), then RoPE, QK-norm, SwiGLU, the cache
write, and autocast's dtype conversions. With the cache, the GPU work per step
shrinks, but the **overhead per step doesn't**. Without the cache, a
1,000-token forward pass is still small enough that the GPU finishes it within
that same overhead. **We are launch-bound, not compute- or memory-bound.**

(I also tried storing the weights in bf16 so autocast wouldn't convert them
every step: 17.6 vs 14.9 ms, within noise. The conversions weren't the
bottleneck; the launch count is.)

### 6.2 Where the cache does matter: when the GPU has real work

At **batch 16, T = 1000**, recomputing means 16,000 tokens through the model
per step: **305 ms**. The cache does 16 tokens: **15 ms**. That's **20x**,
and it keeps growing with length. This is the regime servers live in.

### 6.3 Batching is almost free

Batch 64 runs at **5,122 tokens/s** in total, and every sequence still gets
~80 tokens/s. The step time barely changed, because it is overhead, and the
weights are read once per step however many sequences share them. That's
why serving systems batch requests from many users together. The cost is
cache memory: 2.4 GB at batch 64 × 1,024 tokens for our MHA model.

### 6.4 How far from the hardware limit?

A decode step must read all 220 MB of bf16 weights, and at 360 GB/s that caps
batch-1 decoding at ~1,600 tokens/s. We get 80. The standard fix for launch
overhead is **CUDA graphs**: record one decode step's ~730 kernels once, then
replay them with a single launch. `torch.compile(mode="reduce-overhead")` does
this, but it needs every tensor to keep a fixed shape and address. Our cache
view grows by one token per step, so it would need the "static cache" design:
always attend over the full buffer with a position mask. That's §10's first
thing to try.

---

## 7. MHA vs MLA at long context ([kv_cache_long_context.py](../scripts/kv_cache_long_context.py))

Our trained models stop at 1,024 tokens. Cache size and per-step work don't
depend on the weight values, so the script builds **m85-sized models (110M,
12 layers) with random weights and a 32,768-token context**, fills real
caches, and measures:

```
variant  numbers/token/layer  per token  cache, measured   formula  vs MHA  GPU ms/step @4K GPU ms/step @32K
MHA                     1536    36.9 KB          1208 MB   1208 MB    1.0x             4.31            20.16
GQA-4                    512    12.3 KB           403 MB    403 MB    3.0x             4.28            20.22
MLA                      160     3.8 KB           126 MB    126 MB    9.6x             2.75             4.15

Sequences of 32,768 tokens that fit in this GPU's free memory: MHA 8, GQA-4 26, MLA 84
```

**Memory, the main result.** It's measured with
`torch.cuda.memory_allocated()` before and after the cache's first write, and
it equals the formula exactly:

```
MHA:  12 layers × 1,536 numbers × 32,768 tokens × 2 bytes = 1,208 MB
MLA:  12 layers ×   160 numbers × 32,768 tokens × 2 bytes =   126 MB    (128 latent + 32 RoPE key)
```

**9.6x less memory means 10x more simultaneous long conversations on the same
GPU** (84 vs 8). That's exactly the argument of the DeepSeek-V2 paper. At
DeepSeek-V3's size it is 57x (milestone 6). One gotcha: the first measurement
was 220 MB too high for every variant. Autocast keeps a bf16 copy of every
weight once it's used, 110M × 2 bytes. The script now creates those copies
before the "before" reading.

**GPU work per decode step at 32K** (kernel time from the profiler,
not wall-clock, which §6.1's overhead would hide):
- **MLA: 4.2 ms.** Absorbed attention is plain matrix multiplies against 126
  MB of latents.
- **MHA: 20.2 ms,** about 6x more than its 1.2 GB of reading should take (3.4
  ms at 360 GB/s). The profiler shows why: PyTorch's attention kernel splits
  one query × 12 heads into only 12 pieces of work, and the RTX 3060 has 28
  compute units. It reads at ~63 GB/s, 18% of the bandwidth. Production
  inference uses **Flash-Decoding** (Dao et al., 2023), which splits the 32K
  keys into chunks processed in parallel.
- **GQA-4: 20.2 ms**, no better than MHA, for the same reason: its 3x smaller
  cache is read by an even less parallel kernel.

**The honest summary:** part of MLA's 5x speed lead here comes from our MHA
kernel being under-used, not from MLA itself. With ideal kernels the ratio
would follow the bytes read: 1.2 GB vs 0.13 GB per step, still 9.6x. The
**memory** result needs no such caveat.

---

## 8. Attention heatmaps ([attention_heatmap.py](../scripts/attention_heatmap.py))

`python scripts/attention_heatmap.py --run m85_general` takes the prompt
*"When Mary and John went to the store, John gave a drink to Mary."* twice in
a row, and saves every head of one layer
([plots/m9_attention_layer5.png](../plots/m9_attention_layer5.png)) and one
head large, with the tokens on the axes
([plots/m9_attention_head.png](../plots/m9_attention_head.png)). Row = the
token doing the looking, column = the token looked at; gray = the future,
which the mask forbids.

It also scores every head (out of 144) on three known behaviours:

| head type | how it's measured | strongest heads |
|---|---|---|
| previous-token | average weight on t - 1 | L3H4 0.70, L4H0 0.65, L3H6 0.39 |
| attention sink | average weight on position 0 (`<eot>`) | L9H2 0.84, L8H2 0.82, L8H1 0.79 |
| **induction** | random tokens repeated twice: weight on the token *after* the earlier copy | **L5H5 0.93**, L6H7 0.88, L8H2 0.85 |

**Induction heads** (Olsson et al., 2022, Anthropic's "In-context Learning and
Induction Heads"): "the last time I saw *Mary*, the next token was *and*, so
look at *and*". In L5H5's heatmap you can see it:
- In the repeated sentence, every token looks at the token one step **after**
  its first occurrence, which forms a sharp diagonal stripe.
- It works within the first sentence too: the second " John" looks at
  " went", the word that followed the first " John", and " Mary" at the end
  looks at " and".

**The circuit:** an induction head needs to know "what came before each
token". The previous-token heads in **layers 3 and 4** write that into each
position, and the induction head in **layer 5** uses it. That ordering, with
previous-token heads first and induction heads after, is what the Anthropic
paper describes. The median head scores 0.008 on the induction test, below
the 0.013 that uniform attention would give, so L5H5's 0.93 is no accident.
The random-token test rules out meaning: the head must be copying.

**Attention sinks:** many heads in layers 8–9 put most of their weight on
`<eot>` at position 0. Softmax forces each row to sum to 1, so a head with
nothing useful to read for a token parks its attention somewhere harmless
(Xiao et al., 2023, "StreamingLLM"). L8H2 is both a sink on normal text and an
induction head on repeated random text: a head can do different jobs depending
on the input.

---

## 9. What to take away

1. **The cache is exact.** It gives the same logits as the full pass, checked
   for every variant. bf16 can still flip near-ties.
2. **Decode is a memory and overhead problem, not a math problem.** At batch
   1 our GPU is busy only 20% of each step. The cache's 20x shows up once the
   GPU has real work: long sequences and many users.
3. **Batching is nearly free** until memory runs out, and **the cache is what
   runs out.** MLA's 9.6x smaller cache means 10x more long conversations per
   GPU.
4. **Fast kernels matter as much as the algorithm.** GQA copying its heads,
   MLA absorbing during prefill and a one-query attention kernel each cost
   5–100x, and each fix was a different way of laying out the same math.
5. **You can see circuits in a 110M model.** Previous-token heads feed an
   induction head two layers later, as Anthropic's interpretability work
   predicts.

---

## 10. Things to try

1. **CUDA graphs** (the big one): a static decode step that always attends
   over the full cache buffer with a position mask, wrapped in
   `torch.compile(mode="reduce-overhead")`. It should move batch-1 decoding
   from ~80 toward several hundred tokens/s.
2. **Sampling by feel:**
   `python sample.py --run m85_general --prompt "My favourite food is" --temperature 1.2 --top-k 0 --top-p 0.9`,
   then the same with `--top-k 50 --top-p 1.0`. Which one rambles?
3. **Find your own heads:** `--prompt` with any repeated phrase, or
   `--layer 3 --head 4` to see the previous-token head that feeds L5H5.
4. **Speed it yourself:**
   `python sample.py --run m85_general --num-samples 32 --max-new-tokens 300`,
   then add `--no-cache`.
