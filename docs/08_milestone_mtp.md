# Milestone 8: Multi-token prediction (MTP)

**Goal:** add DeepSeek-V3's multi-token prediction as an extra training
objective, and measure whether it helps a model of our size.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-8-multi-token-prediction).

> **One sentence to remember:** a small extra module learns to predict the
> token *after* next, given the main model's hidden state and the real next
> token. Its loss is added during training, and the module is thrown away
> afterwards (or kept to draft tokens for speculative decoding).

**The result in one paragraph.** At equal tokens, MTP **helps**, more than I
predicted: −0.011 on the dense model (1.4496 vs 1.4605), −0.013 on top of MoE
(1.3924 vs 1.4054). All four MTP runs land between −0.010 and −0.013, about
3× the noise floor. Depth 2 and weight 0.1 change nothing beyond noise. But
MTP costs +21% compute per token. Given that compute as **more tokens**
instead, the plain model reaches 1.4383 (−0.022), twice MTP's gain. So at our
size MTP pays off **per token, not per FLOP**: worth it when data is the
limit (as in our final big run, which uses all the clean data), not when
time is. Bonus: the MTP module's guess for the token after next is accepted
**88%** of the time in greedy decoding, matching DeepSeek-V3's reported
85–90%. Kept for speculative decoding, it could give ~1.9 tokens per forward pass.

**The final base model** (§8) puts MoE and MTP on the big recipe:
val loss **1.1666**, against 1.2147 for the dense m5_big_muon (−0.048,
perplexity 3.37 → 3.21). It is the best model of the project so far.

**Where it comes from.** DeepSeek-V3 technical report (Dec 2024), section
2.2 "Multi-Token Prediction", and its ablation in section 4.5.1. Everything
below follows that design: sequential modules that keep the causal chain,
a shared embedding and output head, and loss weight λ = 0.3 (DeepSeek-V3 uses
0.3 for the first 10T tokens and 0.1 after). DeepSeek-V3 uses depth 1.

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/mtp.py](../llm/mtp.py) | `MTPModule` (two norms, a 2d → d projection, one block, a final norm); `mtp_logits`, `mtp_losses`, `total_mtp_loss` |
| [llm/config.py](../llm/config.py#L72) | new flags: `--mtp-depth` (0 = off), `--mtp-loss-weight` (λ, default 0.3) |
| [llm/model.py](../llm/model.py#L102) | `GPT` builds the modules; `last_hidden_states` split out of `forward`; `forward` stores `mtp_losses` when given targets; parameter and FLOP counts include MTP |
| [llm/optimizers.py](../llm/optimizers.py#L53) | the modules' matrices → Muon, their norms → AdamW |
| [train.py](../train.py#L344) | adds λ · mean(MTP losses) before backward; logs `mtp_loss` and `val_mtp_loss` |
| [scripts/mtp_acceptance.py](../scripts/mtp_acceptance.py) | how often module 1's guess is right: accuracy, and the speculative-decoding acceptance rate |
| [scripts/run_experiments.py](../scripts/run_experiments.py#L155) | sets `m8` and `big` (the final base model, §8) |
| [scripts/benchmark_speed.py](../scripts/benchmark_speed.py) | variants `m8_mtp1`, `m8_mtp2`, `m8_moe_mtp1`, and the big `m8_final_moe`, `m8_final_moe_mtp1` |
| [tests/test_mtp.py](../tests/test_mtp.py) | 15 new tests |

`--mtp-depth 0` (the default) builds no modules and changes nothing: every
earlier run and checkpoint is reproduced exactly.

---

## 2. The idea

### 2.1 The problem: one lesson per token

Every model so far learns one thing at each position: predict the next
token. A training sequence of 512 tokens gives 512 next-token lessons, and
each lesson is about a single step ahead.

Language has structure further out. After "Once upon a" the next token is
almost certainly " time", and the token after that is very likely ",". A model
that only practices one step ahead never has to keep such plans in its
hidden state explicitly. MTP adds a second lesson at every position:
*also* predict the token after next. The hope (DeepSeek-V3's words) is that it
"densifies the training signals" and lets the model "pre-plan its
representations for better prediction of future tokens".

### 2.2 How DeepSeek-V3 does it

After the main model's last block, attach D small modules. Module k predicts
the token k+1 steps ahead. For module 1, at every position i:

```
h_i          = main model's hidden state at i (output of the last block)    "everything up to t(i)"
e            = token_embedding( t(i+1) )                                     the REAL next token
combined     = W_proj · [ RMSNorm(h_i) ; RMSNorm(e) ]                        2d -> d
h'_i         = TransformerBlock(combined)                                    one extra, causal block
P(t(i+2))    = softmax( lm_head( RMSNorm(h'_i) ) )                           shared output head
loss_1       = cross-entropy against the real t(i+2)
```

Module 2 does the same with h' as its input and t(i+2)'s embedding, and
predicts t(i+3). And so on. The training loss:

```
L = L_main + λ · (1/D) · (loss_1 + ... + loss_D)
```

Three design choices matter:

1. **The module is given the real next token.** It never guesses two tokens
   blindly. It answers "given everything so far *and* the next token, what
   comes after?" That keeps each prediction causal: module k at position i
   uses tokens up to t(i+k) and predicts t(i+k+1).
   [test_module_k_sees_exactly_the_next_k_tokens](../tests/test_mtp.py) checks
   exactly this boundary.
2. **Sequential, not parallel.** Module 2 builds on module 1's output, so the
   chain of predictions stays connected. Some earlier MTP designs used
   independent heads in parallel. DeepSeek-V3's version keeps "the complete
   causal chain at each prediction depth".
3. **Shared embedding and output head.** The module adds only its
   projection, its block and two norms. It reuses the main model's vocabulary
   matrices (which, with weight tying, are one matrix).

### 2.3 What happens after training

The modules are **dropped**. `GPT.forward` without targets (what generation
calls) never runs them, so the model used for sampling is exactly the
size of a model trained without MTP. MTP only changes *how the main model was
trained*.

Or they're kept for **speculative decoding** (DeepSeek-V3 section 5.4.3).
At each generation step the main model predicts t(i+1), and module 1 guesses
t(i+2) almost for free. The next forward pass computes the main model's own
prediction for t(i+2) anyway. If it matches the guess, that token was gained
without its own pass. DeepSeek reports 85–90% of guesses accepted, about
1.8× the tokens per second. We'll measure our acceptance rate in section 5.
The KV-cache-based generation loop that would actually exploit it comes in
milestone 9.

### 2.4 What to expect at our size (before running)

- **DeepSeek-V3's ablation** (Table 4) shows MTP helping on most benchmarks
  for MoE models of 15.7B and 228.7B total parameters, trained on 1.33T and
  540B tokens. Nothing smaller is reported.
- **Smaller models may not benefit.** The extra objective competes for the
  same hidden state. A 15M model has little spare capacity, and other
  published work on multi-token prediction found benefits only appear at
  billions of parameters.
- **It costs compute.** One more block, one more projection and one more
  pass through the lm_head per step: +21% FLOPs per token for depth 1
  (113 → 137 MFLOPs), measured −17% tokens per second.

So my prediction is a tie or a small loss on the main head's val loss at
equal tokens. Either way the val loss we compare is **only the main head's
next-token loss**, the same number as every earlier run.

---

## 3. The code

### 3.1 One module ([mtp.py:46](../llm/mtp.py#L46))

```python
class MTPModule(nn.Module):
    def __init__(self, config, block):
        self.hidden_norm = make_norm(config)
        self.embedding_norm = make_norm(config)
        self.projection = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.block = block
        self.final_norm = make_norm(config)
```

Two separate norms because the hidden state and the embedding come from
different places with different scales: normalized, neither one drowns out
the other in the concatenation. The block is passed in by `GPT`
([model.py:102](../llm/model.py#L102)) and built like the main blocks, with
layer index `n_layer + k`. With `--mlp moe` that makes it an MoE block, as in
DeepSeek-V3 (`test_mtp_block_follows_the_main_blocks_design`).

### 3.2 Running the chain ([mtp.py:74](../llm/mtp.py#L74))

```python
for depth, module in enumerate(model.mtp_modules, start=1):
    length = seq_len - depth
    next_tokens = token_ids[:, depth:]            # t(i+depth)
    hidden, normalized = module(hidden[:, :length], model.token_embedding(next_tokens))
    all_logits.append(model.lm_head(normalized))
```

and the targets ([mtp.py:97](../llm/mtp.py#L97)) are `targets[:, depth:]`,
which is t(i+depth+1).

**Why the sequence gets shorter.** A training window has inputs t(0)..t(511)
and targets t(1)..t(512). Module 1 at position i needs t(i+2) as its target.
That exists for i = 0..510, so module 1 works on 511 positions; module 2 on
510. The truncated hidden states keep their positions (position 5 is still
position 5), so RoPE inside the extra block sees the right positions.

### 3.3 A worked example with the real shapes

m8_mtp1, one batch of 32 windows, d = 384, vocabulary 4096:

| step | tensor | shape |
|---|---|---|
| main model's last block | `main_hidden` | (32, 512, 384) |
| main loss | `lm_head(final_norm(main_hidden))` vs t(1..512) | (32, 512, 4096) → one number |
| module 1's inputs | `main_hidden[:, :511]`, `token_embedding(x[:, 1:])` | (32, 511, 384) each |
| concatenate the normalized pair | `combined` | (32, 511, 768) |
| projection | 768 → 384 | (32, 511, 384) |
| extra block, final norm, shared lm_head | `logits` | (32, 511, 4096) |
| loss_1 | vs `y[:, 1:]` = t(2..512) | one number |
| what backward sees | `L_main + 0.3 · loss_1` | |

At position 0, module 1 combines "the main model's state after `<|endoftext|>`"
with the embedding of the story's first word (say "Once"), and must predict
the second word (" upon").

### 3.4 Keeping the logged loss clean

Like MoE's balance loss in milestone 7, the MTP losses are computed inside
`forward` (they need the hidden states) but **not added to `loss`**
([model.py:190](../llm/model.py#L190)). The model stores them in
`self.mtp_losses`, and train.py adds `total_mtp_loss(model)` = λ · mean
before backward ([train.py:344](../train.py#L344)). So the `loss` and
`val_loss` columns stay the plain next-token cross-entropy, comparable with
every earlier run, and two new columns log the MTP modules' own loss
(`mtp_loss` in training, `val_mtp_loss` at each evaluation, averaged over
depths). `test_main_loss_is_untouched` checks that attaching MTP modules
doesn't change the main loss by a single bit.

### 3.5 Parameters, FLOPs, optimizer

One module at d = 384:

| part | parameters |
|---|---|
| projection 768 → 384 | 294,912 |
| block: attention (QKV 442,368 + output 147,456) | 589,824 |
| block: SwiGLU MLP (3 × 384 × 1024) | 1,179,648 |
| norms (and biases with `--bias`) | ~2,000 |
| **total** | **2.07M** (13% of the 15.8M model) |

`count_parameters()` now reports `"mtp"` separately
([model.py:220](../llm/model.py#L220)), and train.py prints "of which 2.07M in
1 MTP module(s), used only in training". The table's `params` column
includes them, because they cost memory and compute during training.

`flops_per_token` ([model.py:241](../llm/model.py#L241)) adds the extra
block's attention and one more lm_head pass per module (6 × 4096 × 384 =
9.4M). Total for depth 1: 137 MFLOPs per token instead of 113.

Optimizer ([optimizers.py:53](../llm/optimizers.py#L53)): the projection and
the block's matrices are hidden matrices, so they go to Muon. The norms go
to AdamW. The shared embedding/lm_head stays on AdamW as before.

### 3.6 Speed

`python scripts/benchmark_speed.py --variants all_modern_muon m8_mtp1 m8_mtp2 m7_moe m8_moe_mtp1`
(compiled, bf16, Muon, batch 32 × 512):

| variant | tok/s | vs dense | peak memory | params |
|---|---|---|---|---|
| dense (m5_muon) | 116k | | 2.78 GB | 15.77M |
| + MTP depth 1 | 96k | −17% | 2.97 GB | 17.84M |
| + MTP depth 2 | 82k | −29% | 3.75 GB | 19.91M |
| MoE (m7_moe) | 68k | −42% | 4.02 GB | 40.61M |
| MoE + MTP depth 1 | 58k | −50% | 4.61 GB | 46.23M |

Depth 1 costs about what its FLOPs predict (+21% FLOPs, −17% speed). With
MoE the extra block is an MoE block (5.6M parameters), so MoE + MTP is the
slowest combination so far.

---

## 4. Tests

`tests/test_mtp.py`, 15 tests:

| test | what it proves |
|---|---|
| `test_mtp_is_off_by_default_and_old_checkpoints_still_load` | depth 0 = no modules, no new checkpoint keys, MTP loss 0 |
| `test_depth_must_be_sensible` | config validation |
| `test_one_loss_per_depth_and_logits_get_shorter` | one loss per depth, ~ln(64) at init; logits for T-1, T-2, T-3 positions |
| `test_no_targets_means_no_mtp_work` | generation never runs the modules |
| `test_mtp_block_follows_the_main_blocks_design` | with MoE, the extra block is MoE too |
| `test_parameter_and_flop_bookkeeping` | `"mtp"` count = the modules' parameters; FLOPs grow by more than 6 × that |
| `test_main_loss_is_untouched` | the main loss is bit-identical with and without modules |
| `test_losses_use_targets_k_plus_one_ahead` | depth k's loss = cross-entropy against t(i+k+1), from the raw token window |
| `test_total_is_weight_times_mean` | λ · mean |
| `test_module_k_sees_exactly_the_next_k_tokens` (×2) | changing t(i+k) moves depth k's prediction at i; changing anything later doesn't |
| `test_mtp_gradient_reaches_the_main_model` | the MTP loss trains the main blocks and the embedding too (that's the point) |
| `test_mtp_cannot_learn_random_tokens` | on fresh random tokens the MTP loss stays at ln(vocab) |
| `test_mtp_learns_a_pattern_two_tokens_ahead` | on a repeating pattern it falls to ~0 |
| `test_mtp_matrices_go_to_muon_and_norms_to_adamw` | optimizer assignment, every parameter once |

**Breaking it on purpose.** Two deliberate bugs, each caught:
- Targets off by one (the module predicts t(i+1), the token it is *given*):
  `test_losses_use_targets_k_plus_one_ahead` fails, and so does
  `test_mtp_cannot_learn_random_tokens`. The module learns to copy its input
  and its loss on pure noise falls from 2.77 to 0.05.
- The module sees its own target (input shifted one further):
  `test_module_k_sees_exactly_the_next_k_tokens` fails at both depths.

**Overfit one batch** on the GPU (`train.py --overfit-batch`, full recipe, Muon):

| variant | main loss after 600 steps | MTP loss |
|---|---|---|
| MTP depth 1 | 0.0004, PASS | 0.0003 |
| MoE + MTP depth 2 | 0.0007, PASS | 0.0010 |

---

## 5. Experiment

### 5.1 The runs

```
python scripts/run_experiments.py m8          # ~2h; --table to only print
```

All runs: the M5 recipe (Muon, RoPE, RMSNorm, SwiGLU, QK-norm, tied
embeddings, warmup + cosine), clean data, seed 1. **val loss is the main
head's next-token loss only**, the same number as every earlier run.

| run | change | tokens | val loss | vs reference | MTP val loss | tok/s | memory | time |
|---|---|---|---|---|---|---|---|---|
| m5_muon | (reference) | 100M | 1.4605 | | | 112k | 2.65 GB | 15 min |
| **m8_mtp1** | 1 module, λ 0.3 | 100M | **1.4496** | **−0.011** | 1.583 | 93k | 3.04 GB | 19 min |
| m8_mtp1_w01 | 1 module, λ 0.1 | 100M | 1.4502 | −0.010 | 1.637 | 93k | 3.04 GB | 19 min |
| m8_mtp2 | 2 modules, λ 0.3 | 100M | 1.4486 | −0.012 | 1.629 | 79k | 3.75 GB | 22 min |
| m8_dense_121m | no MTP, **21% more tokens** | 121M | **1.4383** | **−0.022** | | 112k | 2.65 GB | 19 min |
| m7_moe | MoE (reference for the next row) | 100M | 1.4054 | | | 69k | 4.06 GB | 25 min |
| **m8_moe_mtp1** | MoE + 1 module, λ 0.3 | 100M | **1.3924** | **−0.013** | 1.505 | 58k | 4.74 GB | 30 min |

"MTP val loss" is the modules' own loss (predicting 2 tokens ahead, given the
next one), averaged over depths. For m8_mtp2 it averages the 2-ahead and the
harder 3-ahead predictions, hence higher.

The `params`/`active` columns of `run_experiments.py --table` count the MTP
modules (17.84M for depth 1). For generation they're dropped: the model you
sample from is 15.77M, the same as m5_muon.

![MTP gap vs no MTP](../plots/m8_gap.png)

`python scripts/plot_loss_gap.py --reference m5_muon --runs m8_mtp1 m8_mtp1_w01 m8_mtp2 m6_mha_seed2 --out plots/m8_gap.png --skip-first 5`

- **The gain is consistent.** Three dense MTP runs, three different settings,
  all at −0.010 to −0.012 at the end. The pink line (a second seed of the
  reference) shows what "no effect" looks like.
- **It's biggest early and shrinks slowly.** m8_mtp1 is −0.017 at 30M tokens
  and −0.011 at 100M. Depth 2 starts even further ahead (−0.025) and converges
  to depth 1. The denser signal speeds up early learning most, which is what
  "densifying the training signal" predicts.
- **λ barely matters.** 0.1 starts slower (it's barely ahead at 8M tokens) but
  ends equal to 0.3.
- **On MoE it adds up.** MoE + MTP is −0.013 vs MoE alone
  ([plots/m8_moe_gap.png](../plots/m8_moe_gap.png)), so the two gains stack:
  −0.068 vs the dense model, the best 15M-active model so far.

### 5.2 Per token vs. per FLOP: the fair comparison

MTP depth 1 costs +21% FLOPs per token (section 3.5). The fair rival at
equal compute is the plain model trained on 21% more tokens: **m8_dense_121m**,
which took the same 19 minutes as m8_mtp1.

| | tokens | compute | val loss | vs m5_muon |
|---|---|---|---|---|
| m5_muon | 100M | 1× | 1.4605 | |
| m8_mtp1 | 100M | 1.21× | 1.4496 | −0.011 |
| m8_dense_121m | 121M | 1.21× | **1.4383** | **−0.022** |

At equal compute, more data beats MTP by 2×. So which one counts depends on
what's scarce:
- **Time/compute is scarce, data is plentiful** (our 100M-token experiments,
  where TinyStories has 4× more data unused): skip MTP, train longer.
- **Data is scarce** (each token can only be seen once or a few times): MTP
  squeezes more out of every token. That's our final big run, which uses all
  484M clean training tokens, and it is DeepSeek-V3's situation at frontier
  scale, where high-quality text is the limit.

(The 121M run isn't in the gap plot: at 100M tokens it is still mid-schedule,
with a higher learning rate, so its curve isn't comparable point by point.)

### 5.3 The MTP module as a draft model

```
python scripts/mtp_acceptance.py --run m8_mtp1 --show 60
```

| | m8_mtp1 | m8_moe_mtp1 |
|---|---|---|
| main head: next token right (real text) | 62.9% | 63.8% |
| MTP module: token after next right (real text) | 60.5% | 61.6% |
| MTP's guess = main head's next answer (real text) | 80.8% | 81.9% |
| **acceptance rate, own greedy text** | **88.5%** | **88.2%** |
| tokens per main-model pass with one draft | 1.88 | 1.88 |

The last two rows are the speculative-decoding numbers. On text the model
generates itself with greedy decoding, the main model's next choice *is*
the next token, so "MTP's guess matches it" is exactly "the draft would be
accepted". 88% matches DeepSeek-V3's 85–90%. A caveat: TinyStories is very
formulaic, and greedy text from a small model even more so. On harder text
both numbers would drop.

The sample, with `[token]` = MTP guessed it one step early:

> Once upon a time, in a big forest[,][ there][ was][ a][ little][ girl][ named][ Lily][.][ She][ loved][ to][ play][ with][ her] friends[ and] have[ fun][.][ One][ day][,][ Lily][ found][ a][ shiny][ rock] on[ the][ ground][.] ...

Almost every token is guessed. The misses are the real choices: what she
plays with ("friends"), what she does ("have"), where the rock was ("on").
The predictable glue ("named Lily.", "One day,") is free.

We don't build the speculative decoding loop here; it needs the KV cache
from milestone 9, and it's a candidate "thing to try" there.

---

## 6. Honest interpretation

**What we confirmed:**
- **MTP improves the main model at equal tokens**, even at 15M parameters:
  −0.011 dense, −0.013 on MoE, consistent across four runs.
- **The gain is from training, not from the modules at inference.** The
  modules are dropped, and the main head alone is better. Some of the extra
  objective's lessons ended up in the shared trunk.
- **The MTP module is a good draft model** for speculative decoding: 88%
  acceptance, as DeepSeek-V3 reports.

**What I got wrong:** I predicted a tie or a small loss, because the
second objective competes for a small model's capacity. It didn't. On
TinyStories the token after next is often very predictable, so the extra
objective may be teaching useful structure rather than competing.

**What we did not see:** a reason to use MTP when compute is the limit. At
equal FLOPs, plain training on more data gains twice as much. DeepSeek-V3's
setting is different: they train each token once, at a scale where the
data, not the compute, is what runs out.

**So, would I use it?** Yes for the final big run (data-limited: it uses all
the clean data), and depth 1 with λ 0.3, as DeepSeek-V3 does. No for the
fast 100M-token experiments, where it only slows things down.

---

## 7. Things to try

1. **Watch the drafts:** `python scripts/mtp_acceptance.py --run m8_mtp2 --show 80`.
   Where does the module miss? Then compare the acceptance of m8_mtp1 with
   m8_mtp1_w01: does a lower λ make a worse draft model?
2. **Push λ up:** add `("m8_mtp1_w1", ["--mtp-depth", "1", "--mtp-loss-weight", "1.0"], "MTP, weight 1.0")`
   to the `m8` set. λ 0.1 and 0.3 tie; at 1.0 the second objective counts as much as the
   main one. Does the main head start paying for it?

---

## 8. The final base model (after M8)

With M8 done, we trained one last base model that uses every technique that
won its ablation. This run is not an ablation: it changes two things at once,
so it can't say how much of the gain comes from MoE and how much from MTP. The
small-scale runs above (§5) answer that question.

**Recipe:** the m5_big_muon setup (d_model 512, 12 layers, 8 heads, RoPE,
RMSNorm, SwiGLU, QK-norm, tied weights, warmup + cosine, Muon, all 480M clean
tokens), plus:
- **DeepSeekMoE** (M7): 2 shared and 6 of 30 routed experts, 176 wide, with
  aux-loss-free bias balancing.
- **One MTP module** (M8), λ 0.3.

We kept standard attention and skipped MLA, because MLA tied on quality (M6)
and its benefit is cache memory at inference, which M9 measures.

```
python scripts/run_experiments.py big            # trains it (~5 h on the 3060)
python scripts/run_experiments.py big --table
python scripts/plot_loss_gap.py --reference m5_big_muon --runs big_moe_mtp --out plots/big_gap.png
python scripts/plot_expert_usage.py --runs big_moe_mtp --out-prefix plots/big
python scripts/mtp_acceptance.py --run big_moe_mtp --show 60
python sample.py --run big_moe_mtp
```

### 8.1 Results

| | m5_big_muon (dense) | **big_moe_mtp** |
|---|---|---|
| parameters stored | 40.7M | 122.5M (112.2M without the MTP module) |
| parameters used per token | 40.7M | 44.6M (including the MTP module) |
| val loss | 1.2147 | **1.1666 (−0.048)** |
| perplexity (e^loss) | 3.37 | **3.21** |
| train loss (last interval) | 1.203 | 1.144 |
| MTP val loss (token after next) | | 1.264 |
| speed | 44k tok/s | 27k tok/s |
| peak memory | 5.0 GB | 9.3 GB |
| time | 198 min (~173 without games) | 300 min |
| busiest expert at the end | | 1.05× its fair share (average over layers) |
| draft acceptance (greedy) | | 87.4%, so 1.87 tokens per main-model pass |

- **The gain is 12× the seed noise:** −0.048, against the 0.004 noise measured
  at small scale.
- **The gap holds all the way:** it starts near −0.06 in the first few million
  tokens, drifts to −0.050 by 200M and ends at −0.048
  ([plots/big_gap.png](../plots/big_gap.png)). It is not a head start that the
  dense model catches up on.
- **Routing stays balanced:** the busiest expert starts at 1.71× its fair share
  and is down to about 1.05× by 30M tokens
  ([plots/big_expert_balance.png](../plots/big_expert_balance.png)).
- **Accuracy:** the main head gets 68.4% of next tokens right on validation
  text (the 15M m8_mtp1 got 62.9%). The MTP module gets 66.3% of
  tokens-after-next right.

### 8.2 Honest interpretation

- **The combined gain is smaller than at small scale:** −0.048 here, against
  −0.068 for m8_moe_mtp1 vs dense at 15M active and 100M tokens. The likely
  reason is that the 40M dense model sees 480M tokens, so it is less
  capacity-starved, and extra stored parameters help less. The slowly
  shrinking gap fits that explanation. With only one run per arm, this stays
  a guess.
- **It cost 1.7× the wall-clock time,** even though the compute per token is
  about the same (plus ~20% for the MTP module). Most of the slowdown is
  routing overhead, which a production MoE kernel would mostly remove. On our
  setup, a dense model trained for 300 minutes would see more tokens, but we
  have no more clean tokens to give it. That is exactly the data-limited case
  where MoE and MTP are worth it (§5.2).
- **The writing improved, but the model still makes mistakes.** Stories are
  fluent and on topic. They still slip on logic: in one sample a girl climbs a
  tree with her daddy and then "her grandpa said". In another, to build a
  robot, Tom and his dad go and buy "apples, carrots, and cheese". The loss is
  lower, and the model's grasp of meaning is still shallow. More data and
  scale would fix that, not another technique.
- **Same model, fewer tokens per pass:** keeping the MTP module as a drafter
  would give about 1.87 tokens per forward pass, at no cost to output quality.
  M9 could try that.

### 8.3 Things to try

1. **Same seed, both models:** `python sample.py --run m5_big_muon --seed 1`,
   then the same with `--run big_moe_mtp`. Can you tell the 0.048 apart?
2. **Hard prompt:** `python sample.py --run big_moe_mtp --prompt "Tom wanted to build a robot, but he did not have any tools."`.
   Where does the story lose the thread?
