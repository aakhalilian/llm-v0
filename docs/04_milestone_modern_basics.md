# Milestone 4: Modern basics

**Goal:** add the six changes that separate a 2019 GPT-2 from a 2023+ model
(Llama, Mistral, DeepSeek), each behind its own flag. Measure each one alone
against the baseline at an equal token budget, then all together. Then train
a bigger model on repaired data with whatever won.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-4-modern-basics).

> **One sentence to remember:** at our size, *how you schedule the learning
> rate* and *how you encode position* matter far more than the other four
> changes. Those four are mostly about speed, stability or saving parameters
> at large scale, and we can't measure their benefit on a 16M model.

---

## 1. Where everything lives

| file | flag | what it does |
|---|---|---|
| [llm/rope.py](../llm/rope.py) | `--position rope` | rotary position embeddings (replaces the learned position table) |
| [llm/norms.py](../llm/norms.py#L53) | `--norm rmsnorm` | RMSNorm next to the hand-written LayerNorm |
| [llm/mlp.py](../llm/mlp.py#L49) | `--mlp swiglu` | gated SwiGLU MLP next to the GELU MLP |
| [llm/attention.py](../llm/attention.py#L48) | `--qk-norm` | per-head RMSNorm on queries and keys |
| [llm/model.py](../llm/model.py#L78) | `--tie-weights` | `lm_head` reuses the token-embedding matrix |
| [llm/lr_schedule.py](../llm/lr_schedule.py#L32) | `--lr-schedule cosine` | linear warmup, then cosine decay to 10% |
| [llm/text_cleaning.py](../llm/text_cleaning.py) | `--clean` (data scripts) | repairs the mojibake found in milestone 3 |
| [scripts/run_experiments.py](../scripts/run_experiments.py) | | runs a named set of experiments, prints the comparison table |
| [scripts/benchmark_speed.py](../scripts/benchmark_speed.py) | | controlled tokens/sec per variant |
| [tests/test_modern.py](../tests/test_modern.py), [tests/test_text_cleaning.py](../tests/test_text_cleaning.py) | | new tests, 110 in total, all passing |

Every flag defaults to the M3 behaviour. An old `config.json` (with none of
these keys) still loads as the baseline. A test checks this.

---

## 2. The six techniques

### 2.1 RoPE: position as a rotation ([llm/rope.py](../llm/rope.py))

**Problem.** The baseline *adds* a learned vector to each token for its
position: one vector per slot, 0 to 511. Each vector only learns from tokens
that happen to sit in that slot. "Two tokens apart" also has no shared meaning
between slots 5→7 and 300→302: the model must learn that relationship 510 times.

**Idea** (Su et al. 2021, "RoFormer"). Leave the token vectors alone. Inside
attention, *rotate* each query and key by an angle proportional to its
position. Split each 64-dim head into 32 pairs; pair *i* at position *m* is
rotated by `m·θᵢ`, where `θᵢ = 10000^(−2i/64)`, so fast-spinning pairs and
slow-spinning pairs cover short and long distances:

```
[x1']   [cos mθ  −sin mθ] [x1]
[x2'] = [sin mθ   cos mθ] [x2]
```

**Why it works:** the dot product of two rotated vectors depends only on the
*difference* of their angles. So `q_m · k_n` depends on `m − n`. Attention
scores see relative distance directly, with no parameters to learn. Values
(`v`) are not rotated: position should affect *where* to look, not *what* is
carried back.

Code: the angles are computed once ([rope.py:40-53](../llm/rope.py#L40)). The
rotation is done in fp32 using the "rotate-half" layout
([rope.py:67-81](../llm/rope.py#L67)): pair *i* is `(x[i], x[i+32])`. It is
applied to `q` and `k` after QK-norm ([attention.py:81-87](../llm/attention.py#L81)).
`start_position` is there for the KV cache in milestone 9. Tests check that
position 0 is the identity, that vector length is preserved, and that scores
depend only on `m − n`.

**Used by:** Llama 1-3, Mistral, Qwen. DeepSeek-V2/V3 too, in a "decoupled"
form we build in milestone 6.

### 2.2 RMSNorm ([llm/norms.py:53-75](../llm/norms.py#L53))

```
LayerNorm(x) = (x − mean(x)) / std(x) · γ + β
RMSNorm(x)   =  x / √(mean(x²) + ε)  · γ
```

It drops the mean subtraction and the bias β (Zhang & Sennrich 2019). The
paper's claim is *speed with equal quality*: one fewer reduction over the
vector. Re-centering turned out not to be what makes normalization work;
re-scaling is. A test checks our version against PyTorch's `F.rms_norm`.

### 2.3 SwiGLU ([llm/mlp.py:36-72](../llm/mlp.py#L36))

```
GELU MLP:  W_down · GELU(W_up · x)                        2 matrices, hidden 1536
SwiGLU:    W_down · (SiLU(W_gate · x) ⊙ (W_up · x))       3 matrices, hidden 1024
```

One branch (`gate`) decides, per hidden unit, how much of the other branch
(`up`) passes through. Shazeer 2020 ("GLU Variants Improve Transformer")
found it gave the best perplexity among the variants he tested. With three
matrices instead of two, the hidden size is cut to ⅔ (rounded to 64: 1024),
so parameters and FLOPs match the GELU MLP. A test checks the counts are equal.

### 2.4 QK-norm ([llm/attention.py:48-49, 81-85](../llm/attention.py#L81))

Apply RMSNorm (with learned scale) to each head's `q` and `k` *before* the dot
product. Without it, the scores `q·k/√d` can grow without limit during
training. Softmax then saturates: one score dominates, its gradient vanishes,
and loss spikes or diverges. This was published as a fix for exactly that in
large models (Dehghani et al. 2023, ViT-22B; also used in OLMo 2 and Gemma 3).
It is normalized *before* RoPE. The norm's learned gain γ scales each dimension
differently, so applying it *after* the rotation would stretch the two halves
of a rotated pair unequally and break the clean `depends only on m − n`
property. Rotation preserves length, so the normalized size survives it.

### 2.5 Weight tying ([llm/model.py:74-78](../llm/model.py#L74))

The embedding maps token → vector. The `lm_head` maps vector → token scores.
Both are `vocab × d_model` matrices about the same tokens, so tying uses one
matrix for both (Press & Wolf 2017). At our size this saves
4096 × 384 = **1.57M parameters, 9% of the model**. In Llama-3-70B the same
saving would be under 2%, which is why big models usually don't tie and small
ones (GPT-2, Gemma, small Qwen) do. The tie is applied *after* init, so the
shared matrix keeps the embedding's init. A test checks that gradients from
both uses land on one tensor.

### 2.6 Warmup + cosine decay ([llm/lr_schedule.py:32-46](../llm/lr_schedule.py#L32))

```
step < 200:   lr = peak · (step + 1) / 200                      linear warmup
after:        lr = min + ½ (peak − min)(1 + cos(π · progress))   peak 1e-3 → min 1e-4
```

**Warmup:** at step 0 Adam's `v` estimates are based on a handful of
gradients and the weights are random, so full-size steps are partly noise.
Ramping up over 200 steps (3% of training) lets the estimates settle.
**Decay:** at a constant LR the weights keep jittering around a good region
with step size ∝ LR, and they never settle into it. Lowering the LR at the end
lets them settle, and the loss drops noticeably during this cooldown. This is
the GPT-3 / Llama recipe. DeepSeek-V3 uses a variant (warmup, constant, then
staged decay) for the same reason.

---

## 3. How the experiment works

All runs use **100M tokens** (half the M3 budget, ~13 min each), the same
data, the same validation batches and seed 1337. Only the flag changes.

```powershell
python scripts/run_experiments.py m4           # runs (or resumes) every run in the set
python scripts/run_experiments.py m4 --table   # prints the comparison table
python scripts/benchmark_speed.py              # controlled speed, ~3 min
```

**Seed noise.** The baseline was trained twice, with seeds 1337 and 2. They
ended 0.018 apart. Any difference smaller than ~0.02 is indistinguishable from
luck. Two seeds is a thin estimate, so treat differences near 0.02-0.03 as
"maybe".

---

## 4. Results

### 4.1 One flag at a time

| run | val loss | vs baseline (mean 1.815) | speed | memory | verdict |
|---|---|---|---|---|---|
| baseline (2 seeds) | 1.806 / 1.824 | spread **0.018** | 138k tok/s | 2.54 GB | |
| RoPE | 1.698 | **−0.117** | −4% | 2.73 GB | clear win |
| RMSNorm | 1.841 | +0.026 | +2% | 2.54 GB | slightly worse, barely past noise |
| SwiGLU | 1.865 | +0.050 | +1% | 2.53 GB | worse alone |
| QK-norm | 1.787 | −0.028 | −4% | 2.75 GB | borderline |
| tied weights | 1.808 | −0.007 | +1% | 2.52 GB | no change in loss, −1.6M params |
| warmup + cosine | 1.577 | **−0.238** | 0% | 2.54 GB | biggest win |

![one flag at a time](../plots/m4_ablation.png)

### 4.2 Together

| run | flags | val loss | vs baseline |
|---|---|---|---|
| m4_modern | all six | **1.504** | **−0.311** |
| m4_helped | RoPE + QK-norm + tying + cosine (no RMSNorm, no SwiGLU) | 1.515 | −0.300 |
| (reference) M3 baseline, **200M** tokens | | 1.671 | |

![combined runs](../plots/m4_combined.png)

**The modern recipe at 100M tokens beats the old recipe at 200M tokens** by
0.17. That's worth more than doubling the data again (the power-law fit from
M3 predicted ~1.58 at 486M tokens for the old recipe).

### 4.3 Speed (controlled benchmark)

| variant | tok/s | vs baseline | why |
|---|---|---|---|
| baseline | 138k | | |
| RoPE | 132k | −4% | extra element-wise ops on q and k, in fp32 |
| RMSNorm | 141k | +2% | one fewer reduction than LayerNorm |
| SwiGLU | 139k | +1% | same FLOPs |
| QK-norm | 132k | −4% | two extra norms per layer |
| tied | 139k | +1% | same FLOPs, slightly less optimizer work |
| all six | 132k | −4% | |

**Why a separate benchmark?** The run log's tok/s for `m4_qknorm` (93k),
`m4_tied` (76k) and `m4_cosine` (120k) are wrong. Their throughput dropped
partway through each run (qknorm: 127k for the first 40%, then 57k), because
other desktop programs were using the GPU. Loss isn't affected: every run sees
the same tokens however long it takes. But the speed column was. The benchmark
times each variant for 50 steps, back to back, on identical inputs.

---

## 5. What the results mean (the honest version)

**Warmup + cosine (−0.24): the biggest win, and it costs nothing.** Two
effects show in the plot. Early: the baseline sits on a plateau near loss 4
(it has learned word frequencies and is stuck there). The warmup run gets past
it faster, because it doesn't take full-size steps with poor Adam estimates.
Late: the curve keeps bending down as the LR falls. That is the "settling"
described in 2.6. Every serious recipe has some decay. Our M3 baseline's
constant LR was the most dated thing about it.

**RoPE (−0.12): real, and it shows from the first eval.** A learned position
table starts as random noise and has to be learned before attention can use
position at all. RoPE builds relative position in from step 0. It pays 4% in
speed. On quality per token it is clearly worth it.

**QK-norm (−0.03): what you'd expect at this size.** It's a stability fix.
Our model never had attention-logit blowups (no loss spikes in the baseline),
so there was little to fix. Its value is that you can raise the LR or the
model size without divergence. We'll lean on that in later milestones.

**Weight tying (≈0): nothing lost, 9% of parameters saved.** Same loss with
fewer parameters is a win in efficiency.

**RMSNorm (+0.03) and SwiGLU (+0.05): worse alone, neutral together.** This
is the lesson of the milestone. Run alone, both were slightly worse. Run inside
the full recipe (`m4_modern` vs `m4_helped`), removing them changes nothing:
1.504 vs 1.515, within noise. Reasons, in order of how much I'd bet on them:

1. **They interact with the LR schedule.** They were tested alone at a
   constant LR of 1e-3, which isn't the setting they were designed for. Gated
   MLPs in particular have a multiplicative path (`gate ⊙ up`) that can react
   more strongly to a too-high LR.
2. **Their benefit was never big.** RMSNorm's published claim is speed at equal
   quality, and we did get +2% speed. Shazeer's SwiGLU gains were a few
   percent of perplexity on T5-sized models. That's below our noise floor.
3. **Two seeds is thin.** +0.026 is only 1.4× our measured spread.

So "SwiGLU hurts" would be the wrong conclusion. The right one is that at
16M parameters and 100M tokens SwiGLU and RMSNorm don't show a benefit we can
measure. We keep them because they cost nothing in the full recipe, everything
later in this project (DeepSeek MoE experts are SwiGLU) assumes them, and the
published evidence for them is at sizes we can't reach.

**Anthropic hasn't published its architecture.** These six techniques come
from the cited papers and from open models (Llama, DeepSeek, Gemma, OLMo).
Nothing here is claimed to be what Claude uses.

---

## 6. Samples (same seed, temperature 0.8, top-k 50)

**M4 baseline, 100M tokens (1.806):**
> Lily had a red vest. She wanted to make something nice. She took a pot and
> some water and started to pour it into the pot. She put some water on the
> pot and turned it on. The pot broke into pieces and made a big mess. Then
> she put all the oyster in a bowl. From that day on, Lily always put her pot
> in the pot and the pot...

**m4_modern, 100M tokens (1.504):**
> One day, a little boy named Tim wanted to play with his toy rocket. [...]
> Tim tried to lift the rocket, but it was too heavy. He asked his friend,
> Sam, to help him. [...] Tim and Sam were so happy! They had won the rocket.
> They played with the rocket and had a fun day at the park.

0.3 nats looks small, but the difference reads as "loses the thread" vs "a
story with a beginning, a problem and an end".

---

## 7. The data fix (deferred from milestone 3)

### The problem

About **6.1% of training stories** (130,094 of 2,119,719) contain
**mojibake**: curly quotes that were saved as UTF-8, read back as
Windows-1252, and saved again. Each UTF-8 byte became its own character:

```
“  = bytes E2 80 9C  → read as cp1252 → â € œ      "â€œ"
’  = bytes E2 80 99  → read as cp1252 → â € ™      "â€™"
”  = bytes E2 80 9D  → 9D is undefined in cp1252 → byte lost → "â€"
```

Survey of the training split (top sequences):

| garbled | count | was |
|---|---|---|
| `â€` (bare) | 270,752 | `”` (third byte lost) |
| `â€œ` | 270,580 | `“` |
| `â€™` | 195,100 | `’` |
| `â€“` / `â€”` | 10,634 / 4,525 | `–` / `—` |
| `â€˜` | 3,171 | `‘` |
| `â€¦` | 989 | `…` |
| `Ã©` and other `Ã`/`Â` pairs | ~1,000 | `é` etc. |

The bare `â€` count matches the `â€œ` count almost exactly. That supports the
rule "bare `â€` = closing quote".

### The fix ([llm/text_cleaning.py](../llm/text_cleaning.py))

1. **Repair** ([L67-70](../llm/text_cleaning.py#L67)): exact string reversals,
   longest first. Then a regex for two-character Latin mojibake (`Ã©` → `é`),
   reversed by encoding back to cp1252 and decoding as UTF-8, and left alone if
   that fails.
2. **Normalize** ([L73-76](../llm/text_cleaning.py#L73)): curly quotes →
   straight, `…` → `...`, dashes → `-`, invisible spaces removed. 94% of
   stories already use straight quotes, so this makes the data consistent.
3. **Retrain the tokenizer** on cleaned text
   (`python scripts/train_tokenizer.py --clean --vocab-size 4096 --save-sizes 4096`),
   then **re-encode** (`python scripts/prepare_data.py --clean`, 35 s). The
   outputs are new folders (`data/tokenizer_clean/`, `data/tinystories_clean_bpe4096/`),
   so every earlier run stays reproducible.

### Did it work?

| | old data | cleaned data |
|---|---|---|
| `â€` in val text | ~7,100 | **0** |
| merged tokens containing non-ASCII bytes (vocab 4096) | 19 (`œLet`, `·couldnâ`, `€™`, ...) | **0** |
| bytes per token | 3.993 | 3.997 |
| stories with mojibake, out of 64 generated (M3 baseline / m4_modern) | 4 / 2 | **0** (m4_modern_clean) |
| val loss, all six flags, 100M tokens | 1.504 | 1.511 |

**Loss didn't move, and that's expected.** Mojibake sequences are
*easy* tokens: once the model sees `â`, `€œ` is nearly certain. Removing them
removes cheap predictions from the val set as well as noise from training.
The two val sets are different text, so a 0.007 gap (under the noise floor)
means "no measurable change". Comparing per-token losses across the two
tokenizers is fair only because their bytes per token match (3.99 vs 4.00).
The real win is in the output: zero garbage characters, and 19 vocabulary
slots now hold real words.

---

## 8. The big model

Everything above, scaled up: d_model 512, 12 layers, 8 heads (head_dim 64),
**40.7M parameters**, 282 MFLOPs per token, trained on **480M tokens of the
cleaned data**, about one pass. LR peak 1e-3, warmup 200 steps, cosine decay
over all 29,296 steps. It passed the overfit-one-batch check (0.0003) first.

```powershell
python scripts/run_experiments.py m4_big     # 2.6 hours on the RTX 3060
python sample.py --run m4_big_clean
```

| | m4_modern_clean | **m4_big_clean** |
|---|---|---|
| parameters | 15.8M | 40.7M |
| tokens | 100M | 480M |
| val loss | 1.511 | **1.254** |
| perplexity (e^loss) | 4.5 | **3.5** |
| train loss | 1.518 | 1.247 |
| speed / MFU | 132k tok/s | 53k tok/s / 59% |
| memory | 2.7 GB | 5.2 GB |
| time | 14 min | 156 min |

![big vs small](../plots/m4_big.png)

**How it compares with the prediction.** After M3 I fit a power law to the
baseline curve and guessed that a modern ~45M model on all the data would
reach ~1.40-1.45. It reached **1.25**. The fit was made on the *old* recipe at
17.5M parameters, so it couldn't account for both a better recipe and 2.3×
the parameters. Lesson: extrapolating one curve tells you about that curve,
not about a different model.

**A trap in the plot.** At 100M tokens the big model (1.53) is *no better*
than the small one (1.51). That doesn't mean size didn't help. At that point
the small run has finished its LR cooldown, while the big run is still at 91% of
peak LR and hasn't had its cooldown drop yet. **Never compare runs with
different schedules partway through.** Compare final numbers, or runs whose
schedules end at the same point.

**Train ≈ val (1.247 vs 1.254): no overfitting.** Each story was seen
about once, so the model can't have memorized the training set. A bigger
model, or a second pass over the data, would still help. The data has room
left; the compute budget is what's limiting.

**Samples** (temperature 0.8, top-k 50):
> Once upon a time, there was a little girl named Lily. She loved to walk in
> the park with her mommy. One day, they saw a big, brown dog. The dog was
> friendly and wagged its tail. Lily wanted to pet the dog, but her mommy said
> they needed to ask the owner first. So they asked the owner and the owner
> said yes. [...] When they got home, Lily's mommy asked her if she had had a
> good time. Lily said yes, but she was tired from her walk.

Dialogue, cause and effect, and a consistent cast across 200 tokens. It
still slips: in another sample Daddy offers to buy the teddy bear, then buys
the light bulb. Keeping the logic straight needs more scale than grammar does.
0 of 64 samples contain mojibake.

This model (`runs/m4_big_clean`) and `m4_modern_clean` are the clean-data
reference points for the milestones that follow.

---

## 9. Tests added

[tests/test_modern.py](../tests/test_modern.py):
- RoPE: identity at position 0, preserves vector length, `q·k` depends only on
  `m − n`, removes the position table.
- RMSNorm matches `F.rms_norm`. SwiGLU has the same parameter count as GELU.
- Tying: one shared tensor, gradients from both uses accumulate on it.
- For each variant (rope, rmsnorm, swiglu, qk_norm, tied, all): causality (a
  later token can't change earlier outputs), manual attention == SDPA,
  near-uniform predictions at init (loss ≈ ln 4096), and a short overfit.
- Old configs load as the baseline. Unknown flag values are rejected.
- Constant and cosine LR schedule shapes.

[tests/test_text_cleaning.py](../tests/test_text_cleaning.py): each garbled
sequence (including the lost-third-byte quote and Latin pairs) reverses to its
original, a real story excerpt from the data, clean text is unchanged,
typography becomes ASCII, and correctly encoded accented text (`Zoë ate crème brûlée`) is not damaged.
