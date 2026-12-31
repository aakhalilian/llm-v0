# Milestone 3: The baseline GPT

**Goal:** build a GPT-2-style decoder-only transformer by hand, train it on
TinyStories until it writes coherent little stories, and make it the reference
that every later technique is measured against.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-3-the-baseline-gpt).

> **One sentence to remember:** a GPT turns each token into a vector, lets the
> vectors exchange information (attention) and process it (MLP) over and over,
> then scores every vocabulary token as the next one, and training nudges all
> 17.5M weights to put more probability on the token that actually came next.

---

## 1. Where everything lives

| file | role |
|---|---|
| [llm/config.py](../llm/config.py) | `ModelConfig` (shape + technique flags) and `TrainConfig` (budget, optimizer, logging) |
| [llm/model.py](../llm/model.py) | `GPT` and `Block`: embeddings → blocks → final norm → lm_head → loss; GPT-2 init |
| [llm/attention.py](../llm/attention.py) | causal multi-head self-attention; `sdpa` (fused) or `manual` (readable, returns weights) |
| [llm/mlp.py](../llm/mlp.py) | `GeluMLP` |
| [llm/norms.py](../llm/norms.py) | `LayerNorm`, written out |
| [llm/adamw.py](../llm/adamw.py) | `AdamW`, written out, plus the decay / no-decay split |
| [llm/lr_schedule.py](../llm/lr_schedule.py) | constant LR for now |
| [llm/sampling.py](../llm/sampling.py) | `generate`: temperature + top-k, no cache yet |
| [train.py](../train.py) | the training loop, overfit check, CSV logging, checkpoints, results row |
| [sample.py](../sample.py) | generate stories from a checkpoint |
| [scripts/plot_runs.py](../scripts/plot_runs.py) | loss curves for one or more runs |
| [tests/test_model.py](../tests/test_model.py), [tests/test_adamw.py](../tests/test_adamw.py) | 18 tests (below) |

---

## 2. The model, following one batch through it

Shapes are for our real batch: B = 32 windows, T = 512 tokens, d_model = 384.

| step | code | shape | what happens |
|---|---|---|---|
| 1 | input | (32, 512) | token ids from the batch loader |
| 2 | `token_embedding(ids) + position_embedding(0..511)` | (32, 512, 384) | each id → its learned vector, plus a learned vector for its position |
| 3 | 8 × `Block` | (32, 512, 384) | `h = h + Attention(LN(h))`, then `h = h + MLP(LN(h))` |
| 4 | `final_norm` | (32, 512, 384) | one last LayerNorm |
| 5 | `lm_head` | (32, 512, 4096) | a score (logit) for every vocabulary token, at every position |
| 6 | `cross_entropy(logits, targets)` | () | `−log p(correct next token)`, averaged over all 16,384 positions |

### Inside a block ([llm/model.py:39-43](../llm/model.py#L39))

```python
h = h + self.attention(self.attention_norm(h))   # tokens exchange information
h = h + self.mlp(self.mlp_norm(h))               # each token processes what it gathered
```

Think of `h` as a notepad each token carries through the network. Every
sub-layer reads a **normalized copy** and **adds** a small correction. Because
of the `+`, the gradient flows from the loss straight back to the embeddings
without passing through any layer: deep stacks stay trainable.

### Inside attention ([llm/attention.py](../llm/attention.py))

1. One Linear makes Q, K, V together: (32, 512, 384) → 3 × (32, 512, 384).
2. Split into 6 heads of 64 ([line 58](../llm/attention.py#L58)): (32, 512, 384) → (32, 6, 512, 64).
3. Per head: `softmax(Q·Kᵀ / √64 + causal mask) · V`. The `sdpa` path does this
   in one fused kernel ([line 65](../llm/attention.py#L65)); the `manual` path
   spells it out ([lines 80-91](../llm/attention.py#L80)), building the
   (512 × 512) score matrix, masking the future with −∞, and applying softmax.
4. Merge the heads back to (32, 512, 384) and mix them with `output_projection`.

`test_manual_attention_matches_sdpa` checks both paths agree to 1e-5.

### Where the 17.5M parameters live

| piece | parameters | share |
|---|---|---|
| token embedding (4096 × 384) | 1,572,864 | 9.0% |
| position embedding (512 × 384) | 196,608 | 1.1% |
| attention, per block (Q,K,V + output) | 591,360 | ×8 = 27.0% |
| MLP, per block (384 → 1536 → 384) | 1,181,568 | ×8 = 53.9% |
| LayerNorms (all) | 13,056 | 0.1% |
| lm_head (384 × 4096) | 1,572,864 | 9.0% |
| **total** | **17,538,816** | |

The MLP is twice the attention: `2 × 384 × 1536` vs `4 × 384 × 384`. The two
vocabulary matrices together are 18%. Weight tying (milestone 4) shares them,
which would save 1.57M.

### Initialization ([llm/model.py:61](../llm/model.py#L61))

All weights start as normal(0, 0.02). The two layers that **write into** the
residual stream get `0.02 / √(2 × 8) = 0.005`: the stream is a sum of 16 such
contributions, and shrinking each by 1/√16 keeps the total at the same scale
however deep the model is. The result: the untrained model predicts roughly
uniformly, so the loss starts at **ln(4096) = 8.32**. We measured **8.40**. ✓

---

## 3. AdamW, by hand ([llm/adamw.py](../llm/adamw.py))

For each weight, every step:

```
w ← w · (1 − lr·λ)                      decoupled weight decay       (line 69)
m ← β₁·m + (1−β₁)·g                     running mean of the gradient (line 72)
v ← β₂·v + (1−β₂)·g²                    running mean of its square   (line 73)
w ← w − lr · m̂ / (√v̂ + ε)              step; m̂, v̂ = bias-corrected (line 81)
```

Dividing by √v gives every weight its own step size: big-gradient weights take
smaller steps, tiny-gradient weights take bigger ones.

`make_param_groups` ([line 84](../llm/adamw.py#L84)) applies weight decay only
to 2-D matrices, not to biases or LayerNorm gains.
`test_matches_torch_adamw` checks our version against `torch.optim.AdamW` over
25 steps: **identical to 1e-6.**

---

## 4. The training loop ([train.py:251](../train.py#L251))

One step, in order:

| line | code | why |
|---|---|---|
| [268](../train.py#L268) | `lr = learning_rate_at(...)` | constant 1e-3 for now |
| [272](../train.py#L272) | `x, y = train_loader.next_batch()` | 32 random windows from `train.bin` |
| [275](../train.py#L275) | `with autocast(bf16): loss = model(x, y)` | forward pass; matmuls in bf16, weights stay fp32 |
| [278](../train.py#L278) | `optimizer.zero_grad(set_to_none=True)` | gradients accumulate by default, so clear them |
| [279](../train.py#L279) | `loss.backward()` | backprop: every weight's `.grad` = ∂loss/∂weight |
| [284](../train.py#L284) | `clip_grad_norm_(..., 1.0)` | cap the gradient's total length |
| [285](../train.py#L285) | `optimizer.step()` | AdamW update |
| [287](../train.py#L287) | `interval_loss_sum += loss.detach()` | keep the sum **on the GPU**; calling `.item()` every step would make Python wait for the GPU every step |

Every 250 steps it measures validation loss on the 20 **fixed** validation
batches ([line 87](../train.py#L87)), prints a short sample, and saves
`runs/<name>/model.pt`. Every 10 steps it writes a CSV row. At the end it
writes `summary.json` and appends a row to [RESULTS.md](../RESULTS.md).

`torch.compile` ([line 214](../train.py#L214)) wraps the model; the compiled
wrapper shares its weights with `raw_model`, which we keep for saving and
sampling (variable-length sampling inputs would trigger recompiles).

---

## 5. The sanity check: overfit one batch

`python train.py --overfit-batch` trains the full model on one fixed batch
(16,384 tokens). A correct model must memorize it.

| step | without gradient clipping (first try) | with clipping (as in real training) |
|---|---|---|
| 0 | 8.40 | 8.40 |
| 100 | 4.36 | 2.13 |
| 200 | 1.92 | **0.011** |
| 300 | 0.88 (FAIL at 300 steps) | 0.0006 |
| 600 | | **0.0005 → PASS** |

Two lessons:

- **Gradient clipping mattered a lot**: ~10× faster. Early gradients are
  occasionally huge, and without a cap they throw the weights off course.
  The first version of the overfit loop forgot to clip (real training always
  did); fixing that made the check match real training.
- **The blip at step 400 (0.067)** is an *Adam spike*: near zero loss, `v`
  shrinks, so one slightly larger gradient produces an oversized step.

---

## 6. Results

Command: `python train.py --run-name baseline --notes "M3 baseline (GPT-2 style, AdamW, constant LR)"`

| setting | value |
|---|---|
| model | 17.54M params (15.77M non-embedding), 8 layers, d_model 384, 6 heads, context 512 |
| batch | 32 × 512 = 16,384 tokens per step |
| budget | 200M tokens = 12,207 steps (41% of one epoch) |
| optimizer | AdamW, lr 1e-3 constant, β = (0.9, 0.95), weight decay 0.1, clip 1.0 |

| measure | value | what it means |
|---|---|---|
| **val loss** | **1.671** | perplexity e^1.671 = **5.3**: on average the model is as unsure as choosing among ~5 tokens |
| train loss | 1.688 | ≈ val loss, so **no overfitting** (expected: each token is seen at most once) |
| speed | **135k tokens/s** | 1.6× the 85k we estimated in milestone 0 |
| MFU | **60%** | of the 25.6 TFLOPS we measured; we'd assumed 40% |
| peak memory | **2.5 GB** of 12 | lots of headroom for bigger batches or models |
| time | 25.2 min | |

![baseline loss curves](../plots/baseline.png)

### How the loss fell, and what the model wrote at each point

| step | tokens | val loss | sample ("Once upon a time…") |
|---|---|---|---|
| 0 | 0 | 8.40 | `wings frown boysLater enormous polishcream…` (random tokens) |
| 250 | 4M | 4.02 | `with a time, there. The girl saw her mom. Sally. She started his mom.` (common words, no grammar) |
| 500 | 8M | 3.54 | `there was a little girl named Lily was a big red ball. Timmy loved…` (story template, grammar breaking) |
| 1,000 | 16M | 2.88 | |
| 2,500 | 41M | 2.17 | |
| 5,000 | 82M | 1.87 | |
| 10,000 | 164M | 1.71 | |
| 12,207 | 200M | **1.67** | `there was a little girl called Amy. She loved to explore her house…` (fluent) |

**Why the curve has this shape:** the easy statistics (common words,
punctuation, "Once upon a time") are learned in the first ~10M tokens; that's
the cliff. Grammar, then story structure, then consistency (keeping names and
pronouns straight) come slowly after. The loss is **still falling** at 200M
tokens; more tokens, or a decaying learning rate (milestone 4), would help.

### A full sample (temperature 0.8, top-k 50)

> Tom found a tiny dragon in his garden. He had a big fight. He said, "Stop! You
> are hurting me!"
>
> Lily was angry. She said, "I am not a dragon. You are a nice dragon. You can't
> catch me. Go away!" …
>
> They hugged each other. They went inside to the kitchen. They played with their
> toys and ate cookies. They learned to be careful and polite. They were happy.

Fluent sentences, dialogue, a moral at the end. But the characters drift (Tom
and Lily swap roles; the dragon becomes "a nice bear"). That's typical of a
17M model: **local fluency is cheap, long-range consistency is expensive.**

---

## 7. A data problem we found: mojibake

Some samples contained `â€œ` instead of `“`. That's in the **training data**,
not our code:

- 11,403 of the first 200,000 stories (**5.7%**) contain mojibake: UTF-8 curly
  quotes that were once decoded with the wrong encoding (Windows-1252) and saved
  that way. It's a known flaw of the original TinyStories release.
- The tokenizer faithfully learned it: **18 of our 4,096 tokens** are mojibake
  fragments, some with low ids (533, 534), i.e. very frequent.
- The model faithfully reproduces it.

It barely affects the loss, but it wastes vocabulary and makes samples ugly.
The fix is to repair the text before tokenizing (map `â€œ` → `“` etc.), then
retrain the tokenizer and rebuild the data.

**Decision (2026-12-23):** deferred to the big-model run at the end of
milestone 4. The milestone 4 ablations run on the current data, which keeps
them comparable to this baseline (same data for every run). The big model gets
clean data, a new tokenizer, and a fresh clean-data baseline to compare against.

**Done in milestone 4:** see [docs/04 §7](04_milestone_modern_basics.md#7-the-data-fix-deferred-from-milestone-3).
Mojibake went from ~7,100 occurrences in val to 0.

---

## 8. Tests (18, all passing)

| test | checks |
|---|---|
| `test_layernorm_matches_pytorch` | our LayerNorm = `F.layer_norm` |
| `test_output_shapes`, `test_loss_without_targets_is_none` | (B, T, V) logits, scalar loss |
| `test_initial_loss_is_close_to_uniform_guessing` | init loss ≈ ln(vocab) |
| `test_parameter_count_matches_formula` | parameter count = hand-derived formula |
| `test_causality_future_tokens_do_not_affect_the_past` | changing token 5 leaves logits 0-4 unchanged |
| `test_manual_attention_matches_sdpa` | both attention paths agree |
| `test_attention_weights_are_causal_and_normalized` | rows sum to 1, zeros above the diagonal |
| `test_overfits_one_batch` | a tiny model memorizes random targets |
| `test_matches_torch_adamw` | our AdamW = PyTorch's |
| sampling tests | lengths, context cropping, top-k=1 = greedy, stopping at EOT |

---

## 9. Honest notes

- **No dropout**: we see each token at most once, so there's nothing to overfit.
- **Constant learning rate**: deliberately un-tuned; the schedule is a
  milestone 4 ablation.
- **Optimizer state isn't saved**, so runs can't be resumed mid-way. At 25
  minutes per run, that's a fine trade for simpler code.
- **Generation recomputes everything each token** (no KV cache): fine for a few
  stories; milestone 9 makes it fast.

---

## 10. Commands

```
python train.py --overfit-batch                              # sanity check (~1 min)
python train.py --run-name baseline --notes "M3 baseline"    # ~25 min
python sample.py --run baseline --prompt "Tom found a tiny dragon"
python scripts/plot_runs.py --runs baseline
python -m pytest -q
```

## 11. Things to try

1. **Temperature**: `python sample.py --run baseline --temperature 0.2`, then
   `--temperature 1.5`. Low temperature repeats itself ("She was happy. She was
   happy."); high temperature invents words. 0.7-0.9 is the sweet spot.
2. **A smaller model at the same budget**: `python train.py --run-name small
   --d-model 256 --n-layer 4 --n-head 4 --max-tokens 200e6`, then
   `python scripts/plot_runs.py --runs baseline small --out plots/size.png`.
   It will be faster but end at a higher loss. That's the scaling trade-off in
   miniature.
