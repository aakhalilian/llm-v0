# Milestone 5: the Muon optimizer

**Goal:** train the 2D weight matrices with Muon instead of AdamW, keep AdamW
for everything else, and compare against AdamW alone on the same data and
token budget.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-5-the-muon-optimizer).

> **One sentence to remember:** AdamW gives each *number* in a matrix its own
> step size. Muon looks at the matrix as a whole and gives each *direction*
> an equal step. On our model that was worth 0.05 nats at equal tokens, ten
> times the seed noise, at 11–13% more time per step.

**Where Muon comes from.** Muon is not from DeepSeek's or Anthropic's papers.
It comes from Keller Jordan's NanoGPT speedrun work (blog post, Dec 2024).
Moonshot AI's "Muon is Scalable for LLM Training" (2025) added weight decay
and the update scaling we use, and they trained their Kimi models with it.
We use exactly what those two sources publish.

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/muon.py](../llm/muon.py) | `newton_schulz_orthogonalize` and the `Muon` optimizer |
| [llm/optimizers.py](../llm/optimizers.py) | decides which parameter goes to Muon and which to AdamW; builds both |
| [llm/config.py](../llm/config.py#L84) | new flags: `--optimizer muon`, `--muon-learning-rate`, `--muon-momentum`, `--muon-ns-steps` |
| [llm/lr_schedule.py](../llm/lr_schedule.py#L32) | `lr_multiplier_at`: the schedule as a factor, so two optimizers with different peaks share one shape |
| [train.py](../train.py#L215) | a *list* of optimizers instead of one |
| [scripts/show_muon.py](../scripts/show_muon.py) | singular values of one real gradient, before and after Muon |
| [scripts/plot_loss_gap.py](../scripts/plot_loss_gap.py) | plots val loss *minus* a reference run (the gaps here are too small for an ordinary loss plot) |
| [scripts/run_experiments.py](../scripts/run_experiments.py) | sets `m5`, `m5_tokens`, `m5_big` |
| [tests/test_muon.py](../tests/test_muon.py) | 20 new tests, 130 in total, all passing |

The default is still `--optimizer adamw`, so every earlier run reproduces
unchanged. Old run configs (without an `optimizer` key) load as AdamW.

---

## 2. The problem Muon solves

Every weight matrix `W` (say 1024 × 384) gets a gradient `G` of the same shape.
Any matrix can be written as a **singular value decomposition**:

```
G = U · S · Vᵀ        U: output directions, V: input directions,
                      S: diagonal, one "strength" per direction pair, largest first
```

Think of `G` as a sum of 384 rank-one pieces, `s₁·u₁v₁ᵀ + s₂·u₂v₂ᵀ + …`, each a
"direction" the gradient wants to push `W` in, with strength `sᵢ`.

Here is a **real** gradient. `scripts/show_muon.py` loads the trained
`m4_modern_clean` model, runs 8 validation sequences through it, and looks at
one matrix's gradient:

```
python scripts/show_muon.py
python scripts/show_muon.py --parameter blocks.4.attention.output_projection.weight
```

| matrix | update | largest ÷ median singular value | directions holding 90% of the energy (of 384) |
|---|---|---|---|
| layer 4 MLP up-projection | gradient G (SGD) | 7.3 | 165 |
| | sign(G) (≈ Adam) | 4.2 | 238 |
| | **Newton–Schulz(G) (Muon)** | **1.3** | **320** |
| layer 4 attention output | gradient G (SGD) | 14.0 | 90 |
| | sign(G) (≈ Adam) | 5.6 | 161 |
| | **Newton–Schulz(G) (Muon)** | **1.4** | **300** |

![singular values of one real gradient](../plots/m5_singular_values.png)

What the numbers mean:

- **"Energy"** is the sum of squared singular values, the total size of the
  update. In the attention gradient, the top 90 of 384 directions carry 90% of
  it. Plain SGD would spend almost all of its step on those 90.
- **sign(G) stands in for Adam.** On its first step Adam's update is
  `m/√v = g/|g|`, exactly the sign of each entry. Later steps aren't exactly
  sign(G), but they behave similarly: Adam rescales each entry separately.
  That spreads the update somewhat (161 directions instead of 90), but
  only as a side effect. Adam never looks at directions at all.
- **Muon flattens the spectrum on purpose.** Largest ÷ median goes from 14 to
  1.4. Almost every direction gets the same step size. The weak directions
  that would barely move under SGD or Adam move as much as the strong ones.

**Why this should help.** The strong directions of a gradient are usually the
ones the model has already been pushing on for many steps: momentum keeps
reinforcing them. The weak directions are often new, rarer features. Muon's
bet is that they're under-trained, and giving them equal steps learns them
faster. Bernstein & Newhouse (2024) give the formal version: `UVᵀ` is the
steepest-descent direction when you measure step size by the **spectral
norm** (the most a matrix can stretch any vector). That measure fits
weights that transform vectors better than "each number separately" does.

---

## 3. The algorithm, step by step

For each 2D matrix inside the blocks, at each step
([muon.py:127-166](../llm/muon.py#L127)):

```
M = μ·M + (1 − μ)·G                          1. momentum           μ = 0.95
U = (1 − μ)·G + μ·M                          2. Nesterov look-ahead
O = NewtonSchulz(U)          ≈ U·Vᵀ          3. orthogonalize
W = W − lr·λ·W                               4. weight decay       λ = 0.1
W = W − lr · 0.2·√max(rows, cols) · O        5. step
```

### 3.1 Momentum and Nesterov ([muon.py:145-151](../llm/muon.py#L145))

`buffer.lerp_(grad, 1 − μ)` is the running average `M = μM + (1−μ)G`
(`lerp` = linear interpolation). It's the same idea as Adam's `m`, which
averages out batch-to-batch noise. **Nesterov** steps along
`(1−μ)G + μM`, which mixes the fresh gradient back in. That gives a slightly
better estimate of where the momentum is about to move. Both Keller
Jordan's and PyTorch's Muon do this by default.

Muon has no `v` (no squared-gradient average). It doesn't need one: step 3
throws away all size information anyway. So it keeps **one** state tensor
per matrix where AdamW keeps two. That's why Muon runs use slightly *less*
memory (2.65 GB vs 2.70 GB small, 5.0 vs 5.15 GB big).

### 3.2 Newton–Schulz: orthogonalizing without an SVD ([muon.py:58-94](../llm/muon.py#L58))

Computing the SVD every step would be exact but slow, and SVD is awkward
on GPUs. Instead, repeat this 5 times:

```
X ← a·X + b·(XXᵀ)·X + c·(XXᵀ)²·X          (a, b, c) = (3.4445, −4.7750, 2.0315)
```

**Why it works.** If `X = U S Vᵀ`, then `XXᵀX = U S³ Vᵀ`: the same directions, with
every singular value cubed. So one round leaves `U` and `V` alone and maps
each singular value `s` through the polynomial

```
p(s) = 3.4445·s − 4.7750·s³ + 2.0315·s⁵
```

| s | 0.01 | 0.1 | 0.5 | 0.8 | 1.0 | 1.2 |
|---|---|---|---|---|---|---|
| p(s) | 0.034 | 0.34 | 1.19 | 0.98 | 0.70 | 0.94 |

Small values get multiplied by about 3.4 each round. Values near 1 get
pulled into the 0.7–1.2 band. Two practical details:

- **Start below 1** ([muon.py:86-87](../llm/muon.py#L86)): first divide by the
  Frobenius norm `√(Σ s²)`, which is always ≥ the largest singular value, so
  every `s` starts in (0, 1].
- **Work wide** ([muon.py:83-85](../llm/muon.py#L83)): if the matrix is tall
  (1024 × 384), transpose it so `XXᵀ` is 384 × 384 instead of 1024 × 1024.

**Worked example, through the real function.** A 3 × 3 matrix with singular
values 1, 0.1 and 0.01 (100× spread):

| round | singular values |
|---|---|
| 0 (after normalizing) | 0.999, 0.100, 0.010 |
| 1 | 0.704, 0.341, 0.034 |
| 2 | 1.109, 0.992, 0.119 |
| 3 | 0.714, 0.707, 0.403 |
| 4 | 1.103, 1.093, 1.090 |
| **5** | **0.714, 0.694, 0.688** |

The values don't converge to exactly 1. They bounce between ~0.7 and ~1.1,
because the coefficients were tuned to lift *small* values as fast as
possible, not to land exactly. After 5 rounds the spread is 1.04× instead
of 100×. Keller Jordan found the inexact result trains just as well as
the exact `UVᵀ`, at a fraction of the cost.

**A limit (tested in `test_newton_schulz_cannot_lift_the_tiniest_directions`):**
5 rounds multiply a small value by at most ~3.4⁵ ≈ 450. A direction 1000×
weaker than the strongest doesn't reach 1. That's fine in practice. Our real
gradients' spread is ~10–30× (the plot above), well within range.

All of this runs in **bf16**: the result is approximate anyway, and it's
just matmuls.

### 3.3 The step size: `0.2 · √max(rows, cols)` ([muon.py:165-166](../llm/muon.py#L165))

An orthogonal `rows × cols` matrix has `min(rows, cols)` singular values of 1,
so the sum of its squared entries is `min(rows, cols)`. Its entries
have RMS `1/√max(rows, cols)`. Multiplying by `√max(rows, cols)` makes the RMS 1
for every shape. The factor 0.2 comes from Moonshot: it's the RMS they measured
for typical AdamW updates. Net effect: **each entry moves about 0.2 × lr per
step**, for every matrix shape. `test_update_rms_is_point_two_times_lr` checks this.

Moonshot's claim is that this lets you reuse AdamW's learning rate and weight
decay. We tested that claim (section 5).

(Keller Jordan's original scaling is `√max(1, rows/cols)` with lr ≈ 0.02. It's the
same idea in different units. In those units, our lr 1e-3 corresponds to about
0.005 for a 384-wide matrix.)

### 3.4 Weight decay ([muon.py:161-162](../llm/muon.py#L161))

Weight decay is decoupled, exactly as in AdamW: `W ← W·(1 − lr·λ)`. Moonshot found
that without it, Muon's weights and outputs keep growing in long runs.

### 3.5 Who gets Muon, who keeps AdamW ([optimizers.py:30-50](../llm/optimizers.py#L30))

| parameter | optimizer | why |
|---|---|---|
| qkv, output projection, MLP gate/up/down (inside `blocks.`) | **Muon** | hidden-layer matrices: 14.2M of 15.8M params (small), 40.0M of 40.7M (big) |
| token embedding (= lm_head, tied) | AdamW | rows are *looked up*, not multiplied. A row only gets a gradient when its token appears, so orthogonalizing would push on rows of tokens that weren't in the batch |
| untied lm_head, learned position table | AdamW | both reference implementations keep them on AdamW |
| biases, RMSNorm gains, QK-norm gains | AdamW | 1D vectors have no directions to equalize |

The AdamW part keeps exactly the settings it had before (lr 1e-3, decay on
matrices only). Both optimizers follow the same warmup + cosine schedule: each
param group stores its `peak_lr`, and every step `train.py` sets
`lr = peak_lr × lr_multiplier_at(step)` ([optimizers.py:95](../llm/optimizers.py#L95),
[train.py:278](../train.py#L278)).

**Q, K and V are orthogonalized separately** ([optimizers.py:72](../llm/optimizers.py#L72),
[muon.py:155-157](../llm/muon.py#L155)). Our attention stores them as one
`(3·384) × 384` matrix, but they're three different matrices doing three
different jobs. Orthogonalizing the stack would force them to share
directions, and the strongest of the three would take most of the step.
`split=3` views the matrix as a `(3, 384, 384)` stack, with no copy, and
Newton–Schulz handles a stack matrix by matrix. A test feeds blocks of very
different sizes (100×, 1×, 0.01×): with `split=3` all three get about equal
updates (within 1.3×); without it, the biggest block gets over 10× more than
the smallest.

### 3.6 Speed: why `torch.compile` helps here ([muon.py:112-118](../llm/muon.py#L112))

Newton–Schulz costs 15 small matmuls plus element-wise ops per matrix, and
the small model has 56 matrices. Run one by one, each is a separate GPU
kernel launch, and at these sizes the launch overhead costs more than the
arithmetic. Optimizer step alone, measured:

| | small model | big model |
|---|---|---|
| AdamW (ours) | 9.7 ms | 19.8 ms |
| Muon, plain | 43.4 ms | 76.9 ms |
| Muon, Newton–Schulz compiled | 27.2 ms | 63.0 ms |

Compiling Newton–Schulz fuses the element-wise ops. The math is the same,
so results don't change. It's only done on the GPU: on the CPU (in tests),
torch.compile would need a C++ compiler.

Full training step, controlled benchmark (`scripts/benchmark_speed.py --variants all_modern all_modern_muon`):

| | AdamW | Muon | cost |
|---|---|---|---|
| small (15.8M) | 130k tok/s | 114k tok/s | **−13%** |
| big (40.7M) | 55k tok/s | 48k tok/s | **−11%** |

The relative cost shrinks as the model grows: the forward/backward pass grows
with tokens × parameters, while Newton–Schulz grows only with parameters (it runs
once per step, however many tokens are in the batch). At Moonshot's scale
they report under 1% overhead. A further speed-up we didn't do: stack every
same-shaped matrix across all layers and orthogonalize them in one batched
call, cutting kernel launches by 8–12×. That's a good exercise (section 8).

---

## 4. Tests ([tests/test_muon.py](../tests/test_muon.py))

- **Newton–Schulz:** flattens a 100× spread of singular values into
  [0.5, 1.25], for square, wide and tall matrices. Keeps the directions (cosine
  > 0.95 with the exact SVD's `UVᵀ`). A stack equals one-by-one. Ignores the
  input's scale. Can't fully lift a 1000×-weaker direction (the limit above).
- **The step:** matches **PyTorch's own `torch.optim.Muon`** (with Moonshot's
  scaling) to within 2% after 10 steps. Both use bf16, with slightly different
  operation order, so they agree to ~1%, not bit for bit. Update RMS is
  0.2 × lr for three shapes. `split=3` orthogonalizes each block separately.
  Weight decay alone shrinks by `1 − lr·λ`. 1D params are rejected.
- **Assignment:** every parameter is in exactly one optimizer (baseline and
  all-modern models). Muon only gets `blocks.*` matrices. The tied embedding,
  untied lm_head and position table stay on AdamW. `--optimizer adamw` is
  unchanged. Each optimizer's lr follows the schedule from its own peak.
- **End to end:** a tiny model with Muon overfits a batch.

**Overfit one batch (real model, real data):**

```
python train.py --overfit-batch --optimizer muon --position rope --norm rmsnorm --mlp swiglu --qk-norm --tie-weights --data-dir data/tinystories_clean_bpe4096
```

| step | 0 | 50 | 100 | 150 | 200 | 600 |
|---|---|---|---|---|---|---|
| AdamW | 8.39 | 3.82 | 1.26 | 0.029 | 0.005 | 0.0003 |
| Muon | 8.39 | **0.057** | 0.026 | 0.001 | 0.0004 | 0.0003 |

Both pass. Muon memorizes the batch in 50 steps where AdamW needs ~150: an
early hint of what the real runs show.

---

## 5. The experiment

**Setup:** the `m4_modern_clean` recipe: 15.8M parameters, all six M4
changes, cleaned data, **100M tokens**, warmup + cosine, seed 1337. Only the
optimizer settings change. `m4_modern_clean` itself is the AdamW reference,
and `m5_adamw_seed2` repeats it with another seed to measure noise in this setup.

```powershell
python scripts/run_experiments.py m5           # 5 runs, ~75 min
python scripts/run_experiments.py m5 --table
python scripts/plot_loss_gap.py --reference m4_modern_clean --runs m5_adamw_seed2 m5_adamw_lr2e-3 m5_muon m5_muon_lr2e-3 m5_muon_lr4e-3 --out plots/m5_gap.png
```

**Why a learning-rate sweep:** "Muon can reuse AdamW's lr" is Moonshot's claim,
and a comparison where one optimizer gets a bad lr says nothing. So Muon got
three learning rates (1e-3, 2e-3, 4e-3). AdamW got one higher lr too, to check
that our 1e-3, carried over from M3, wasn't leaving AdamW under-tuned.

### 5.1 Results at equal tokens (100M)

| run | optimizer (matrices) | lr | val loss | vs AdamW (mean 1.513) | tok/s | mem |
|---|---|---|---|---|---|---|
| m4_modern_clean | AdamW | 1e-3 | 1.511 | −0.002 | 128k | 2.70 GB |
| m5_adamw_seed2 | AdamW | 1e-3 | 1.515 | +0.002 | 126k | 2.70 GB |
| m5_adamw_lr2e-3 | AdamW | 2e-3 | 1.508 | −0.005 | 127k | 2.70 GB |
| **m5_muon** | **Muon** | **1e-3** | **1.461** | **−0.052** | 112k | 2.65 GB |
| m5_muon_lr2e-3 | Muon | 2e-3 | 1.459 | −0.054 | 111k | 2.65 GB |
| m5_muon_lr4e-3 | Muon | 4e-3 | 1.462 | −0.051 | 112k | 2.65 GB |

**Seed noise here is 0.004**, much lower than M4's 0.018. M4 measured it
with a constant LR, where the final weights are still jittering. The
cosine cooldown lets each run settle, so two seeds end much closer. Muon's
gain is **13× the noise**.

![val loss minus AdamW](../plots/m5_gap.png)

![loss curves](../plots/m5_muon_vs_adamw.png)

### 5.2 Token efficiency

How many tokens does Muon need to match AdamW's 100M-token result? Each run
below has its **own** full schedule (warmup, then cosine decay ending at its
own budget). Reading the 100M Muon run's curve at 70M would be unfair,
because its LR hasn't cooled down yet at that point.

```powershell
python scripts/run_experiments.py m5_tokens     # 50M and 70M, ~20 min
```

| run | tokens | val loss | vs AdamW at 100M (1.513) | time |
|---|---|---|---|---|
| m5_muon_50M | 50M | 1.567 | +0.055 (worse) | 7.8 min |
| **m5_muon_70M** | **70M** | **1.512** | **−0.001 (equal)** | **10.8 min** |
| m5_muon | 100M | 1.461 | −0.052 | 15.4 min |
| AdamW (2 seeds) | 100M | 1.513 | | 13.5 min |

**Muon matches AdamW with 30% fewer tokens.** In wall-clock time, 10.8 min vs
13.5 min is **20% less time**, because each Muon step costs 13% more.
Moonshot reported about half the compute at their scale; we get about a
third fewer tokens at ours.

### 5.3 The big model with Muon

The M4 big model (40.7M parameters, d_model 512, 12 layers, 480M tokens,
about one pass over the data) retrained with Muon. Everything else is
identical, including the schedule. That makes mid-run comparisons fair here:
both runs are at the same LR at every step.

```powershell
python scripts/run_experiments.py m5_big        # ~3 hours on the RTX 3060
python sample.py --run m5_big_muon
```

| | m4_big_clean (AdamW) | **m5_big_muon (Muon)** |
|---|---|---|
| val loss | 1.254 | **1.215 (−0.039)** |
| perplexity (e^loss) | 3.50 | **3.37** |
| train loss | 1.247 | 1.203 |
| speed (controlled benchmark) | 55k tok/s | 48k tok/s (−11%) |
| memory | 5.2 GB | 5.0 GB |
| time | 156 min | 198 min* |
| overfit-one-batch check | 0.0003 | 0.0026 (pass) |

\* Video games shared the GPU during steps 14,000-18,000 (speed fell to
22-29k tok/s there, 47-48k everywhere else). Without that it would have
taken about 173 min. Loss isn't affected: the run sees the same tokens however
long it takes. The "MFU" column in the run log also reads lower for Muon (48% vs 59%):
MFU counts only the model's own FLOPs, not the extra Newton-Schulz matmuls.

| step | 2,000 | 5,000 | 10,000 | 15,000 | 20,000 | 25,000 | 29,296 (end) |
|---|---|---|---|---|---|---|---|
| AdamW | 1.750 | 1.565 | 1.456 | 1.385 | 1.322 | 1.275 | 1.254 |
| Muon | 1.664 | 1.509 | 1.409 | 1.343 | 1.282 | 1.237 | 1.215 |
| gap | −0.086 | −0.056 | −0.047 | −0.042 | −0.040 | −0.038 | **−0.039** |

![big model: Muon minus AdamW](../plots/m5_big_gap.png)

Same shape as the small model: a big early lead (−0.13 at 12M tokens) that
settles. At 40.7M parameters it settles at about **0.04** and stays there,
dead flat from ~200M tokens to the end. Muon hasn't just reached the same
place sooner. It's still ahead after a full pass over the data.

Train vs val: 1.203 vs 1.215. The gap is 0.012, slightly wider than AdamW's
0.007. It's still tiny: neither model is memorizing, since each story was seen
about once.

---

## 6. What the results mean (the honest version)

**Muon clearly helps at our size, 0.05 nats at equal tokens.** That's smaller
than the M4 wins from the LR schedule (−0.24) and RoPE (−0.12), but it's real.
It's 13× the seed noise and holds at every learning rate we tried.

**Moonshot's "reuse AdamW's lr" held up.** Muon at 1e-3, 2e-3 and 4e-3 all
landed within 0.003 of each other, which is within noise. With the
`0.2·√max` scaling, Muon is very forgiving about lr, and that is a large part of its
appeal: lr tuning is expensive. AdamW was also flat between 1e-3 and 2e-3
(0.005 apart), so the comparison is fair. Muon didn't win because
AdamW was badly tuned.

**The gap is biggest early and shrinks** (the gap plot). At 8M tokens Muon is
0.15 ahead. By ~50M tokens the lead has settled at ~0.05, where it stays.
This fits the explanation in section 2: early on, almost every direction
is unlearned, and equal steps for all of them pay off most. Later, AdamW
catches up on the easy part. The 4e-3 run shows another pattern: its lead
shrinks more mid-run (too-large steps bounce around), then recovers in the
cooldown, when the LR falls. Same lesson as M4: **compare final numbers,
not mid-run ones.**

**Why the published gains (~2× compute) are bigger than ours.** Three reasons,
the first being the most likely:
1. **Our matrices are small.** A 384 × 384 gradient has at most 384 directions to
   equalize. At width 4096+ there are ten times more, and the spread between
   strong and weak directions tends to be wider.
2. **Our task is easy.** TinyStories has a small vocabulary and simple grammar.
   With less to learn in the weak directions, there's less gain from
   learning them faster.
3. **The embeddings stay on AdamW,** and in our small model they're 10% of
   the parameters. At Moonshot's scale they're under 1%.

**The cost is 11–13% speed per step, and Muon still wins per minute.**
Matching AdamW takes 30% fewer tokens and 20% less wall-clock time (5.2).

**The gain held at 2.6× the parameters and 4.8× the tokens.** It went from 0.052
(small, 100M tokens) to 0.039 (big, 480M tokens). That's slightly smaller, but
flat for the last 280M tokens, and it's not something AdamW makes up given
more data. One seed per big run, though: the small-model noise of 0.004 suggests
0.039 is well clear of chance, but we didn't measure noise at the big size.

---

## 7. Samples

**Does it ramble less?** After milestone 4 we measured 48 stories per model
against real TinyStories (same script and seed for both):

| | median length | ended on its own | repeated 4-token phrases |
|---|---|---|---|
| real stories | 185 tokens | | 2.3% |
| m4_big_clean (AdamW), temperature 0.8 | 198 | 47 / 48 | 3.2% |
| **m5_big_muon (Muon)**, temperature 0.8 | **180** | **48 / 48** | **2.6%** |
| m4_big_clean, temperature 0.5 | 174 | 48 / 48 | 2.6% |
| m5_big_muon, temperature 0.5 | 182 | 48 / 48 | 3.0% |

At the default temperature, the Muon model's stories are closer to real ones in
length and repetition. At 0.5 the two swap places. With 48 samples, these
differences are within sampling noise. Honest summary: both models already
end their stories about like real ones, and Muon doesn't change that
measurably. The loss difference shows up in *what happens* in a story, not
in how long it runs.

Same prompt and seed for both, temperature 0.7, top-k 50
(`python sample.py --run <run> --prompt "Tom found a tiny dragon" --temperature 0.7`):

**m4_big_clean (AdamW, 1.254):**
> Tom found a tiny dragon toy in the park. [...] She said yes, but he had to
> surrender it to the park ranger. [...] Tom said, "OK, I will surrender it to
> the park runsger." [...] Tom was happy. He had a new toy and a new friend.

It contradicts itself: Tom hands the toy over, then "had a new toy". And it
misspells a word it used correctly two sentences earlier ("runsger").

**m5_big_muon (Muon, 1.215):**
> Tom found a tiny dragon in his garden. He was so excited and wanted to show
> it to everyone. He ran inside to get his mom. "Mom, look! I found a dragon!"
> [...] Mom smiled. "That's a very special dragon. [...] We should put it back
> in the garden." So Tom and Mom went back outside and put the dragon back in
> the garden.

More consistent, but not perfect: asked where he found it, Tom points to
the garden and says "Inside!". Two samples per model are anecdotes, not
measurements. The val loss (3.50 → 3.37 perplexity) is the measurement.
The model still slips on logic; 0.04 nats doesn't fix that.

---

## 8. Things to try

1. **Look at other gradients:** `python scripts/show_muon.py --parameter blocks.0.attention.qkv_projection.weight`.
   Is the first layer's gradient more or less skewed than layer 4's? And the
   last layer's?
2. **Fewer Newton–Schulz rounds:** `--muon-ns-steps 3`. Faster, but rounder
   singular values. Does the loss notice?
3. **No Nesterov, or a different momentum:** `--muon-momentum 0.9`.
4. **Batch the orthogonalization:** in `Muon.step`, group all same-shaped
   matrices across layers into one `torch.stack` and call Newton–Schulz once per
   shape. That's 8 calls instead of 56 (small model). Measure with
   `scripts/benchmark_speed.py`.
