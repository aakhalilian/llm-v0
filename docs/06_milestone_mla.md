# Milestone 6: Multi-head Latent Attention (MLA)

**Goal:** implement DeepSeek's Multi-head Latent Attention: low-rank
compression of keys and values, with decoupled RoPE. Measure its quality and
its KV cache size against standard attention.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-6-multi-head-latent-attention).

> **One sentence to remember:** standard attention caches a key and a value for
> every head; MLA caches one small latent vector per token and rebuilds the
> keys and values from it. A bit of algebra (weight absorption) means the
> rebuilding never actually has to happen at inference.

**The result in one paragraph.** MLA works as advertised on memory: its cache
is 3× or 6× smaller than standard attention's, measured from the real tensors.
On quality at our size it is **not** better than standard attention: it's
0.011–0.020 nats worse than MHA with QK-norm, and 0.004–0.013 worse than MHA
without it. Against the fair rival, GQA/MQA with *exactly the same cache
size*, it **ties** at 256 numbers per token and is **0.004 better** at 128 (right
at the noise floor). And its gap was still shrinking when training ended,
while MQA's wasn't. DeepSeek's "MLA beats MHA" doesn't reproduce at 6 heads
and 15M parameters; "MLA uses a small cache at least as well as GQA/MQA" does.

**Where MLA comes from.** DeepSeek-V2 (May 2024) introduced it, and
DeepSeek-V3 and R1 use it unchanged. Moonshot's Kimi K2 also uses MLA, trained
with Muon, the same combination we have now. Everything here follows the
DeepSeek-V2 paper's equations plus two details from DeepSeek's released code
and the V3 paper (the RMSNorm on the latent, and no bias on the up-projections).

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/mla.py](../llm/mla.py) | `MultiHeadLatentAttention`: training forward, `compress` (what's cached), `attention_from_cache` (weight absorption) |
| [llm/attention.py](../llm/attention.py) | standard attention, now also GQA/MQA (`n_kv_head`), and the shared `causal_attention` helper |
| [llm/config.py](../llm/config.py#L46) | new flags: `--attention mla`, `--mla-kv-rank`, `--mla-q-rank`, `--mla-rope-dim`, `--n-kv-head` |
| [llm/model.py](../llm/model.py#L41) | `make_attention` picks the variant; `kv_cache_numbers_per_token`, `kv_cache_bytes`; FLOPs count the wider MLA heads |
| [scripts/kv_cache_size.py](../scripts/kv_cache_size.py) | measures real cache tensors for every variant, then extrapolates to 128K tokens |
| [scripts/show_attention_logits.py](../scripts/show_attention_logits.py) | largest pre-softmax attention score per layer in trained runs |
| [scripts/run_experiments.py](../scripts/run_experiments.py#L121) | set `m6` (the table now has a `cache` column) |
| [scripts/benchmark_speed.py](../scripts/benchmark_speed.py) | `m6_*` variants |
| [tests/test_mla.py](../tests/test_mla.py) | 33 new tests, 163 in total, all passing |

Defaults (`--attention mha`, `--n-kv-head 0`) reproduce every earlier run, and
old checkpoints still load: plain MHA keeps its fused `qkv_projection`.

---

## 2. The problem: the KV cache

When the model generates, every new token attends to every earlier token. The
earlier tokens' keys and values don't change, so they're computed once and
kept: the **KV cache**. (We haven't built it yet. `sample.py` still re-reads
the whole sequence every step; milestone 9 adds the cache. But we can already
say exactly what it would hold.)

Standard attention stores, per token and per layer, one key and one value for
each head:

```
numbers per token per layer = 2 × n_head × head_dim = 2 × 6 × 64 = 768     (our small model)
bytes for a sequence        = n_layer × 768 × tokens × 2 bytes (bf16)
```

The shapes, from the real code ([attention.py:183](../llm/attention.py#L183)),
for one 512-token sequence: keys `(1, 6, 512, 64)` and values `(1, 6, 512, 64)`
per layer. 8 layers × 768 × 512 × 2 bytes = **6.3 MB**. Trivial at our size.
But the same formula for DeepSeek-V3 (61 layers, 128 heads of 128 dims) gives
**4.0 MB per token**, so **524 GB for one 128K-token conversation**. That is
why the cache, not the weights, limits context length and how many users one
GPU can serve. (`scripts/kv_cache_size.py` prints all of these; section 5.1.)

There are two ways to shrink it:

1. **Store fewer heads' worth of K/V.** MQA (one K/V head shared by every query
   head) and GQA (groups of query heads share one) do this. Llama 2/3 use GQA.
   Cost: heads lose their own keys and values, and with them some quality.
2. **Store a compressed version.** That's MLA.

---

## 3. How MLA works

### 3.1 Compress, then rebuild

For every token, MLA squeezes the hidden state `h` (384 numbers) into one
small **latent** vector, and rebuilds every head's key and value from it
([mla.py:126](../llm/mla.py#L126), [mla.py:152](../llm/mla.py#L152)):

```
c_KV = RMSNorm(W_DKV h)        96 numbers             <- this is cached
k_C  = W_UK c_KV               6 heads × 64 = 384     "content" keys
v    = W_UV c_KV               6 heads × 64 = 384     values
```

`W_DKV` is `kv_down` (96 × 384), `W_UK` is `key_up` (384 × 96), `W_UV` is
`value_up` (384 × 96). Together `W_UK · W_DKV` is a 384 × 384 matrix, but
of rank at most 96: every token's keys are forced to live in the same
96-dimensional subspace. The bet is that this costs little, because 768 key
and value numbers per token are far more than the information they carry.

### 3.2 Weight absorption: never rebuild the keys

If generation had to decompress every cached latent back into full keys at
every step, MLA would save memory but waste compute. It doesn't have to.
Take one head, with query `q` and a cached latent `c`:

```
q · k_C  =  q · (W_UK c)  =  (W_UKᵀ q) · c
```

Multiply the query by `W_UKᵀ` **once**, and score it directly against the
small latents. A tiny example (head_dim 2, latent 3), checked in Python:

```
q = [1, 2]        W_UK = [[1, 0,  2],        c = [0.5, -1, 2]
                          [0, 1, -1]]

the long way:   k = W_UK c = [4.5, -3]           q · k        = 4.5 − 6     = −1.5
absorbed:       W_UKᵀ q    = [1, 2, 0]           (W_UKᵀ q)·c  = 0.5 − 2 + 0 = −1.5
```

Same number, without ever building `k`. Values work the same way: the
attention output is `Σ aₛ (W_UV cₛ) = W_UV (Σ aₛ cₛ)`, so take the weighted
average of the *latents* first and apply `W_UV` once at the end (it can even
be pre-multiplied into the output projection).

[`attention_from_cache`](../llm/mla.py#L174) does exactly this with einsums:
`q_absorbed` at [line 202](../llm/mla.py#L202), scores against the latents
at [207](../llm/mla.py#L207), the weighted average of latents at
[219](../llm/mla.py#L219). The test `test_attention_from_cache_matches_forward`
computes attention for the last 1, 5 or 16 tokens **using only the cache**,
and gets the training forward's output to within 3×10⁻⁸. When I broke it on
purpose (wrong RoPE position for the new token, or the RoPE part dropped),
the error jumped to 0.04 and 0.025. So the test can actually fail.

Training doesn't use absorption: with the full sequence in hand,
decompressing is simplest and fast, and DeepSeek trains the same way
([mla.py:146](../llm/mla.py#L146)).

### 3.3 Decoupled RoPE: why there are extra dimensions

Our model uses RoPE (milestone 4): keys and queries are rotated by their
position. With RoPE on the content key, the score becomes

```
q_t · (R_s W_UK c_s)  =  (W_UKᵀ R_sᵀ q_t) · c_s
```

`R_s` depends on the key's position `s`, so the "absorbed query" would be
different for every cached token. You'd have to do the full work per key
again, which is exactly what absorption was avoiding.

DeepSeek's fix is to keep the content part free of RoPE and carry position
in a few **separate** dimensions that are rotated
([mla.py:96](../llm/mla.py#L96), [mla.py:108](../llm/mla.py#L108)):

```
q_R = RoPE(W_QR h)     32 dims per head      (query_rope)
k_R = RoPE(W_KR h)     32 dims, ONE for all heads      <- also cached
score(t, s) = [q_C ; q_R]_t · [k_C ; k_R]_s / √(64 + 32)
```

The concatenation at [mla.py:158](../llm/mla.py#L158) makes one dot product
compute `q_C·k_C + q_R·k_R`. The shared `k_R` is broadcast to all heads with
`.expand`, which is a view, not a copy. `test_decoupled_rope_scores_depend_only_on_distance`
checks that the RoPE part of the score between positions (5, 2) equals that
between (12, 9): it depends on distance only, as RoPE should.

**Cache per token per layer = latent + shared RoPE key = 96 + 32 = 128 numbers**,
6× smaller than standard attention's 768. The real tensors for one 512-token
sequence, per layer: latent `(1, 512, 96)` and RoPE key `(1, 1, 512, 32)`.

### 3.4 The rest of the details

- **RMSNorm on the latent** ([mla.py:126](../llm/mla.py#L126)). Not in the V2
  paper's equations, but in DeepSeek's code and mentioned in the V3 paper.
  The cache stores the latent *after* this norm.
- **No bias on `key_up` and `value_up`.** A key bias adds the same `q·b` to
  every score in a query's row, and softmax ignores a constant shift, so it
  would do nothing. A value bias could be folded into the output bias.
  Dropping both keeps absorption exact.
- **No QK-norm.** QK-norm normalizes each head's full key `W_UK c`, a vector
  that absorption never builds. So `--attention mla --qk-norm` is refused
  ([config.py:68](../llm/config.py#L68)). That's a real cost: QK-norm helped in
  milestone 4. To separate the two effects, the experiment includes an MHA run
  without QK-norm.
- **Query compression** (`--mla-q-rank`): DeepSeek also squeezes queries through
  a latent. That saves training activation memory, not cache. Off by default,
  as in DeepSeek-V2-Lite. It's implemented and tested, but not in the sweep.
- **Muon** treats each of MLA's 7 matrices as its own matrix. DeepSeek (and
  Moonshot) fuse them into 4 bigger ones; separate layers map one-to-one onto
  the paper's equations, which is the point here.

### 3.5 Parameters: MLA is not "MHA with fewer numbers"

Attention parameters per layer, from the real modules (small model):

| variant | matrices (out × in) | params per layer | model total |
|---|---|---|---|
| MHA | qkv 1152×384, out 384×384 | 591,488 | 15.77M |
| GQA-2 | q 384×384, k 128×384, v 128×384, out 384×384 | 394,368 | 14.19M |
| MQA | q 384×384, k 64×384, v 64×384, out 384×384 | 345,088 | 13.80M |
| MLA r96 | q_C 384×384, q_R 192×384, down 96×384, up_K 384×96, up_V 384×96, k_R 32×384, out 384×384 | 492,704 | 14.98M |
| MLA r224 | the same with 224 instead of 96 | 640,416 | 16.16M |

GQA and MQA save parameters by deleting K/V heads. MLA r96 saves fewer, and
r224 has *more* than MHA. The extra 192-row `query_rope` matrix is the price
of decoupled RoPE. Parameter counts differ by up to 2.4M, so they're in the
table and the interpretation keeps them in mind.

### 3.6 Speed

Training throughput, measured back to back with `benchmark_speed.py`
(compiled, bf16, Muon, batch 32 × 512):

| variant | tok/s | vs MHA |
|---|---|---|
| MHA + QK-norm | 118k | |
| MHA, no QK-norm | 121k | +3% |
| GQA-2 | 114k | −3% |
| MQA | 117k | −1% |
| MLA r224 | 81k | −31% |
| MLA r96 | 88k | −26% |

GQA/MQA cost nothing in training (their win is at inference). MLA is 26–31%
slower here. I timed the step in pieces to find out why:

```
MHA      fwd+bwd 115.8 ms   optimizer 38.3 ms   (40 Muon matrices)
MLA r96  fwd+bwd 133.1 ms   optimizer 57.6 ms   (80 Muon matrices)
```

1. **The attention kernel** (+17 ms). MLA's heads are 64 + 32 = 96 wide.
   PyTorch's memory-efficient attention kernel on this GPU takes 5.2 ms per
   layer at width 96 vs 2.7 ms at 64 (fwd+bwd, measured alone). Flash
   attention isn't in the Windows build, and custom kernels are off-limits.
2. **Muon** (+19 ms). 7 matrices per layer instead of 2: twice as many
   Newton-Schulz calls, each a handful of small kernels. Fusing into
   DeepSeek's 4 matrices would recover part of this.

None of this is MLA's fault at scale (DeepSeek's kernels are built for it),
but it's what MLA costs *here*. The comparison is at equal tokens, so the
quality numbers are unaffected.

---

## 4. Tests

`tests/test_mla.py`, 33 tests:

| test | what it proves |
|---|---|
| `test_mla_needs_rope`, `test_mla_rejects_qk_norm`, `test_kv_heads_must_divide_query_heads` | bad configs are refused with a reason |
| `test_old_checkpoint_config_loads_as_standard_attention` | M3-M5 runs still load unchanged |
| `test_output_shape`, `test_no_peeking_at_the_future` (×4 variants) | MLA, MLA+query compression, GQA and MQA are all causal LMs: changing token 10 changes nothing before it |
| `test_sdpa_matches_manual` | the fused kernel and the written-out formula agree, including MLA's unequal widths (96 vs 64) |
| `test_mla_attention_weights_are_causal_and_sum_to_one` | rows of weights sum to 1, nothing above the diagonal |
| `test_gqa_equals_mha_with_copied_key_value_heads` | GQA with K/V heads [a, b] is exactly MHA with [a, a, b, b]: checks the `repeat_interleave` grouping |
| `test_cache_entries_have_the_claimed_size` (×5) | the tensors a cache would hold have exactly the claimed size: 64 / 32 / 16 / 16 / 16 numbers per token in the tiny model |
| `test_attention_from_cache_matches_forward` (×6) | **the cache is enough**: absorbed attention from latents only = the training forward |
| `test_decoupled_rope_scores_depend_only_on_distance` | the RoPE dims encode relative position |
| `test_muon_and_adamw_split_covers_every_parameter_once` (×3) | every MLA/GQA matrix goes to Muon, the latent norms to AdamW, nothing twice or forgotten |
| `test_overfits_a_tiny_batch` (×2) | MLA and GQA can memorize a batch |

**Overfit one batch** (the rule before any real run), on the GPU through
`train.py --overfit-batch` with Muon and the full modern recipe:

| variant | loss after 600 steps |
|---|---|
| MLA r96 | 0.0009, PASS |
| MQA | 0.0009, PASS |

---

## 5. Experiment

### 5.1 KV cache size

```
python scripts/kv_cache_size.py
```

The script builds each variant, runs one real 512-token sequence through it in
bf16, adds up the bytes of the tensors a cache would hold for every layer,
and checks them against `n_layer × numbers × tokens × 2 bytes`. They match
exactly for every variant. The longer contexts use the formula (our models
were trained on 512 tokens, so those columns are "what it would cost"):

| small model (8 layers) | per token/layer | per token | 512 tokens | 32K tokens | 128K tokens | vs MHA |
|---|---|---|---|---|---|---|
| MHA | 768 | 12.3 KB | 6.3 MB | 403 MB | 1.6 GB | 1× |
| GQA-2 | 256 | 4.1 KB | 2.1 MB | 134 MB | 537 MB | 3× |
| MQA | 128 | 2.0 KB | 1.0 MB | 67 MB | 268 MB | 6× |
| MLA r224 | 224 + 32 = 256 | 4.1 KB | 2.1 MB | 134 MB | 537 MB | 3× |
| MLA r96 | 96 + 32 = 128 | 2.0 KB | 1.0 MB | 67 MB | 268 MB | 6× |

Where the numbers come from: "per token" = 8 layers × numbers × 2 bytes, for
example MHA 8 × 768 × 2 = 12,288 bytes. The big model (12 layers, 8 heads)
has 1,024 per token per layer with MHA, so the same MLA r96 saves 8× there.
More heads means more to compress.

At DeepSeek-V3's size (61 layers, 128 heads of 128 dims, latent 512 + RoPE 64)
the same formula gives **70 KB per token for MLA vs 4.0 MB for MHA: 57×**. One
128K-token conversation is 9.2 GB instead of 524 GB. With 6 heads we can't
get near that ratio. MLA is designed for models with many heads.

### 5.2 Quality at equal tokens

```
python scripts/run_experiments.py m6          # ~1h40m; --table to only print
python scripts/plot_loss_gap.py --reference m5_muon --runs m6_mha_noqknorm m6_gqa2 m6_mla_r224 m6_mqa m6_mla_r96 m6_mha_seed2 --out plots/m6_gap.png --skip-first 5
```

Same setup as `m5_muon`: small model (d384, 8 layers, 6 heads), RoPE, RMSNorm,
SwiGLU, tied weights, cosine schedule, Muon lr 1e-3, clean data, 100M tokens.
Only the attention changes.

| run | attention | cache / token / layer | params | val loss | vs MHA | tok/s |
|---|---|---|---|---|---|---|
| m5_muon (+ seed 2) | MHA + QK-norm | 768 | 15.77M | **1.4609** (1.4605 / 1.4612) | | 118k |
| m6_mha_noqknorm | MHA, no QK-norm | 768 | 15.77M | 1.4677 | +0.007 | 121k |
| m6_gqa2 | GQA, 2 K/V heads + QK-norm | 256 | 14.19M | 1.4717 | +0.011 | 114k |
| m6_mla_r224 | MLA, latent 224 | 256 | 16.16M | 1.4715 | +0.011 | 81k |
| m6_mqa | MQA, 1 K/V head + QK-norm | 128 | 13.80M | 1.4843 | +0.024 | 117k |
| m6_mla_r96 | MLA, latent 96 | 128 | 14.98M | 1.4804 | +0.020 | 88k |

(tok/s from `benchmark_speed.py`, section 3.6.)

**How big is noise?** The two MHA seeds ended 0.0006 apart, but along the way
the seed-2 curve wandered ±0.004 around the reference (the purple line in
the plot), and in milestone 5 two AdamW seeds ended 0.004 apart. So treat
**~0.004 as the noise floor**: anything smaller is a tie.

Reading the table, pair by pair:

1. **QK-norm is worth 0.007** (MHA with vs without). MLA can't have it, so part
   of MLA's deficit is this and not the compression.
2. **Cache 256: MLA r224 = GQA-2** (1.4715 vs 1.4717). A dead tie, though MLA
   has 2.0M more parameters and no QK-norm to work with.
3. **Cache 128: MLA r96 beats MQA by 0.004.** At the noise floor, so call it
   "at least as good".
4. **MLA vs MHA without QK-norm** (the apples-to-apples architecture
   comparison, both without QK-norm): r224 is +0.004 (a tie), r96 is +0.013. A
   3× compression is almost free; a 6× compression costs a little.
5. **Nothing beats full MHA here.** Every cache reduction costs some quality at
   this size. DeepSeek-V2 reports MLA *outperforming* MHA, on much larger models.
   We don't see that.

![val loss minus m5_muon](../plots/m6_gap.png)

**The shapes of the curves say more than the final numbers.** Gaps vs `m5_muon`
over training:

| tokens | MHA no QK-norm | GQA-2 | MLA r224 | MQA | MLA r96 |
|---|---|---|---|---|---|
| 16M | +0.036 | +0.015 | +0.030 | +0.017 | +0.059 |
| 33M | +0.015 | +0.014 | +0.019 | +0.022 | +0.035 |
| 49M | +0.012 | +0.013 | +0.017 | +0.022 | +0.029 |
| 66M | +0.008 | +0.010 | +0.013 | +0.021 | +0.023 |
| 82M | +0.008 | +0.011 | +0.012 | +0.024 | +0.021 |
| 100M | +0.007 | +0.011 | +0.011 | +0.024 | +0.020 |

- The **slow start is a no-QK-norm effect, not an MLA effect.** MHA without
  QK-norm starts as far behind as MLA does (+0.11 at 8M tokens in the plot),
  then catches up. All three runs without QK-norm have the same shape.
- **GQA and MQA start close and stay put** (MQA even drifts from +0.017 to
  +0.024). Sharing K/V heads is a fixed handicap.
- **MLA keeps closing the gap until the end.** r96 went from +0.059 to +0.020
  and crossed MQA at ~70M tokens; r224 went from +0.030 to +0.011 and caught
  GQA at the very end. It looks like MLA needs more data to learn its
  compression, but **we have no evidence beyond 100M tokens**, and the cosine
  schedule shapes every curve near the end. Treat it as a hint, not a result.

### 5.3 Attention logits: does MLA + Muon blow up?

```
python scripts/show_attention_logits.py --runs m5_muon m6_mha_noqknorm m6_gqa2 m6_mqa m6_mla_r224 m6_mla_r96
```

Moonshot reported that training MLA with Muon at scale let attention logits
grow until training broke, and they invented QK-clip to stop it (Kimi K2).
The largest pre-softmax score `q·k/√d` over 8 validation sequences:

| run | QK-norm | largest logit (any layer) | per layer, first to last |
|---|---|---|---|
| m5_muon (MHA) | yes | 13.4 | 8.0 11.2 12.0 12.0 13.4 13.4 12.6 12.3 |
| m6_gqa2 | yes | 13.3 | 7.4 10.6 11.7 11.9 11.7 13.3 12.7 13.3 |
| m6_mqa | yes | 12.9 | 7.0 9.9 10.4 11.5 11.8 12.9 12.4 11.6 |
| m6_mha_noqknorm | no | 19.2 | 10.5 11.4 14.1 14.0 16.8 17.7 19.2 15.8 |
| m6_mla_r224 | no | 17.7 | 10.6 12.6 10.0 13.9 17.3 15.7 17.3 17.7 |
| m6_mla_r96 | no | 18.3 | 11.6 10.9 12.3 15.7 13.9 17.1 18.3 16.7 |

Without QK-norm the logits are ~40% larger and grow with depth, but MLA is
no worse than MHA without QK-norm, and nothing is exploding. For scale, the
M3 baseline (AdamW at a constant lr, LayerNorm, learned positions, no QK-norm)
reaches **216**. So at 15M parameters and 100M tokens there's no sign of
Moonshot's problem. They hit it in large-scale runs (Kimi K2 has a trillion
total parameters), far from here.
(A logit of 18 vs 0 is a weight ratio of e¹⁸ ≈ 66 million : 1, so these heads
can still focus sharply.)

### 5.4 Samples

`python sample.py --run m6_mla_r96 --prompt "Tom found a tiny dragon" --temperature 0.7`
works unchanged (the checkpoint's config rebuilds the MLA model):

> Tom found a tiny dragon in the garden. The dragon was so small and cool, he
> could barely fit in his hand. [...] The dragon saw Tom and decided to show him
> a trick. [...] He said, "I know you are just different, but you are also
> brave. You can have your own reward if you want."

Same quality as the MHA model. A 0.02 loss difference is not visible in one
sample.

---

## 6. Honest interpretation

**What we confirmed:**
- MLA's cache is exactly `latent + RoPE dims` per token per layer, and that
  really is all attention needs: computing attention from the cache with
  absorbed weights matches the full forward pass.
- At equal cache size, MLA is at least as good as GQA/MQA, the alternative
  everyone else uses, and its curves were still improving relative to them.
- Decoupled RoPE works: positions are carried by 32 extra dimensions per head
  plus one shared key.

**What we did not see:** MLA beating standard MHA. Reasons this is expected
at our size:
- **6 heads, not 128.** MLA compresses the redundancy *between heads'* keys and
  values. With 128 heads there is a lot (DeepSeek-V3 squeezes 32,768 numbers
  into 576); with 6 there is little, so we compressed 768 → 128 and paid for it.
- **No long context, no serving.** The cache was never our bottleneck: 6 MB at
  512 tokens. MLA's payoff is memory and speed *at inference*, at long context,
  with many users. Training a 15M model on 512-token stories exercises none of that.
- **It can't use QK-norm** (−0.007 here), and on this GPU with PyTorch's kernels
  it trains 26–31% slower (section 3.6).

**So, would I use it?** For our project: MLA r224 costs ~nothing in quality
over MHA without QK-norm and cuts the cache 3×. That will matter in
milestone 9, when we build the real KV cache and measure memory at long
context. For training speed at this size, GQA is the practical choice. For
a model like DeepSeek-V3, MLA is clearly worth it: 57× less cache per token.

---

## 7. Things to try

1. `python scripts/kv_cache_size.py`: then change `MLA r96` to a big-model
   variant with more heads (`n_head=16`, keeping `d_model=512`) and watch the
   saving vs MHA grow while MLA's cache stays the same.
2. A bigger latent: add `("m6_mla_r480", ["--attention", "mla", "--mla-kv-rank", "480"], ...)`
   to the `m6` set (cache 512, still 1.5× smaller than MHA). Does MLA catch MHA without QK-norm?
3. Query compression: `--mla-q-rank 192`. It shouldn't change the cache; does it cost quality?

