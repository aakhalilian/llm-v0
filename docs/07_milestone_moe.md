# Milestone 7: DeepSeekMoE (mixture of experts)

**Goal:** replace the MLP with DeepSeek's mixture of experts: fine-grained
routed experts plus shared experts, top-k routing, and auxiliary-loss-free
load balancing with per-expert bias terms. Show expert usage over training,
and compare total vs. active parameters.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-7-deepseekmoe).

> **One sentence to remember:** an MoE layer stores many small MLPs but runs
> only a few per token, so the model can hold 4x the MLP parameters at the
> same compute per token. DeepSeek keeps the experts evenly used with one bias
> number per expert that only affects *which* experts are picked.

**The result in one paragraph.** At the same 100M tokens and the same compute
per token (15.8M active parameters), DeepSeekMoE beats the dense model by
**0.055 nats** (1.405 vs 1.461), about 14× the noise floor. That's the
largest single gain of any milestone since the M4 recipe. The bias balancing
does exactly what DeepSeek-V3 says: the busiest expert ends at **1.01×** its
fair share (aux loss: 1.06×; no balancing: 2.27×, with 13 of 30 experts in the
first MoE layer starved to almost nothing). What did **not** show up at our
size: any quality difference between the balancing methods, between
fine-grained and coarse experts, or from shared experts. All five MoE variants
finish within 0.004 of each other. The costs are real: 2.6× the parameters
(40.6M stored), 1.5× the memory, and 37% fewer tokens per second on this GPU,
so per minute of training the win is smaller than per token.

**Where it comes from.** Fine-grained and shared experts: DeepSeekMoE (Dai et
al., Jan 2024), used in DeepSeek-V2. Sigmoid affinities and the
auxiliary-loss-free bias: DeepSeek-V3 (Dec 2024), building on Wang et al.,
"Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (2024).
Everything below follows those papers.

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/moe.py](../llm/moe.py) | `DeepSeekMoE`: routing, dispatch, the two expert implementations, balance loss, bias update; helpers for train.py |
| [llm/config.py](../llm/config.py#L58) | new flags: `--mlp moe`, `--moe-routed-experts`, `--moe-shared-experts`, `--moe-top-k`, `--moe-expert-hidden`, `--moe-dense-layers`, `--moe-balance`, `--moe-bias-update-rate`, `--moe-aux-loss-weight`, `--moe-impl` |
| [llm/model.py](../llm/model.py#L53) | `make_feed_forward`: dense MLP for the first block, MoE after; `count_parameters` gains `active`; FLOPs use active parameters |
| [llm/mlp.py](../llm/mlp.py) | `SwiGLUMLP` takes an optional width (for the shared experts) |
| [llm/muon.py](../llm/muon.py#L162) | 3D parameters = stacks of matrices: each expert orthogonalized separately, all in one batched call |
| [llm/optimizers.py](../llm/optimizers.py#L48) | experts → Muon, router → AdamW |
| [train.py](../train.py#L334) | bias update after every step; balance loss added before backward; `expert_load.csv` |
| [scripts/plot_expert_usage.py](../scripts/plot_expert_usage.py) | balance over training + per-expert heatmaps |
| [scripts/show_expert_tokens.py](../scripts/show_expert_tokens.py) | which tokens each expert receives in a trained model |
| [scripts/run_experiments.py](../scripts/run_experiments.py#L142) | set `m7`; the table gains an `active` column |
| [tests/test_moe.py](../tests/test_moe.py) | 22 new tests, 185 in total, all passing |

The default (`--mlp gelu`/`swiglu`) reproduces every earlier run; dense
checkpoints have no new buffers and still load.

---

## 2. The idea

### 2.1 Total vs. active parameters

Two thirds of each block's parameters sit in the MLP, and every token goes
through all of them. An MoE layer replaces the one MLP with many small ones,
"experts", plus a **router** that picks a few experts per token. Only the
picked experts run.

Our MoE layout (the defaults in [config.py:58](../llm/config.py#L58)):

```
dense SwiGLU MLP:   1 MLP, 1024 hidden units                    every token uses 1024
DeepSeekMoE:        2 shared experts x 128 units  (always on)
                  + 30 routed experts x 128 units (6 chosen)    every token uses 2x128 + 6x128 = 1024
                    stored: 32 x 128 = 4096 units                = 4x the dense MLP
```

Same compute per token, 4x the MLP parameters. For the small model
(`train.py` prints this):

```
model: 40.61M parameters (40.61M non-embedding, 15.84M active per token), 114 MFLOPs per training token
```

vs. 15.77M (and 113.5 MFLOPs) for the dense model. Where 40.61M comes from:
each expert has 3 matrices of 128 × 384 = 147,456 parameters; 30 routed
experts × 7 MoE layers = 31.0M, versus 1.18M × 7 = 8.3M for the dense MLPs
they replace. The first block keeps its dense MLP, as in DeepSeek (V3 keeps 3
of 61 dense): the DeepSeekMoE paper reports that the first layer's load balance
converges especially slowly. Active = total minus the 24 unchosen experts per layer:
24 × 147,456 × 7 = 24.8M; 40.61 − 24.77 = 15.84M. The 0.07M over dense
is the router (30 × 384 per layer).

At DeepSeek-V3's scale: 671B total, 37B active.

### 2.2 Routing (DeepSeek-V3's version)

For a token vector `u`, the router (one row `e_i` per expert,
[moe.py:102](../llm/moe.py#L102)) gives each expert an **affinity**
([moe.py:141](../llm/moe.py#L141)):

```
s_i      = sigmoid(u · e_i)                        between 0 and 1
chosen   = top-k of (s_i + b_i)                    b_i = the expert's bias (2.4)
g_i      = s_i / Σ_{j in chosen} s_j               mixing weights, sum to 1
output   = shared(u) + Σ_{i in chosen} g_i · expert_i(u)
```

A worked example through the real `route()` (4 experts, top-2; the router
rows give logits 2.0, 0.5, 1.0, −1.0):

```
affinities  [0.881, 0.622, 0.731, 0.269]   ->  chosen experts 0 and 2
gates       0.881 / (0.881 + 0.731) = 0.546,   0.731 / 1.612 = 0.454

now expert 0 has been overloaded (bias -0.3) and expert 1 underloaded (+0.2):
scores      [0.581, 0.822, 0.731, 0.269]   ->  chosen experts 1 and 2
gates       0.622 / (0.622 + 0.731) = 0.460,   0.731 / 1.353 = 0.540
```

The bias changed **which** experts run, but the gates are still computed from
the plain affinities (0.622, 0.731), not the biased scores. That's the whole
trick: balancing never distorts how much each chosen expert counts.
`test_bias_changes_which_experts_run_but_not_their_weights` checks it.

### 2.3 Fine-grained and shared experts

- **Fine-grained.** With the same 1024 active units, you can run 2 of 8 big
  experts (512 wide) or 6 of 30 small ones (128 wide). There are 28 ways to
  choose 2 of 8 and 593,775 ways to choose 6 of 30, so small experts can
  combine much more flexibly and each can specialize more narrowly.
  DeepSeekMoE's claim; tested in 5.3.
- **Shared experts.** Some knowledge (grammar, punctuation, common words) is
  needed by every token. Without shared experts, many routed experts each
  learn a copy. Two always-on experts take it instead. Two shared experts
  128 wide summed are exactly one SwiGLU 256 wide (the sum over experts is a
  sum over hidden units), so one `SwiGLUMLP` does it
  ([moe.py:98](../llm/moe.py#L98)), as in DeepSeek's code.

### 2.4 Load balancing

Left alone, routing **collapses**: experts that happen to get more tokens
early train faster, so the router likes them more, so they get even more
tokens. The rest become wasted parameters. Three options (`--moe-balance`):

- **`aux_loss`, the classic** ([moe.py:240](../llm/moe.py#L240)): add
  `α Σ_i f_i · P_i` to the loss, where `f_i` = expert i's share of routed pairs
  (scaled so a fair share is 1) and `P_i` = its average normalized affinity.
  It's smallest when both are uniform, and with perfect balance it equals α.
  It works, but its gradient pushes the router towards balance rather than
  towards predicting text well, so it competes with the real objective.
- **`bias`, DeepSeek-V3's auxiliary-loss-free method**
  ([moe.py:256](../llm/moe.py#L256)). After every optimizer step
  ([train.py:334](../train.py#L334)):

  ```
  b_i  ←  b_i + γ · sign(mean load − load_i)          γ = 0.001
  ```

  Overloaded experts' biases go down by 0.001, underloaded ones' go up. The
  bias is a **buffer** ([moe.py:121](../llm/moe.py#L121)): saved in the
  checkpoint (routing at inference needs it), but no gradient and no
  optimizer touches it. Nothing is added to the loss.
- **`none`**: no balancing, to see the collapse.

`test_bias_balancing_evens_out_a_lopsided_router` starts with a router that
sends every token to experts 0 and 1 (busiest expert: 4x its fair share) and
applies only the bias updates, no training: after 300 steps the busiest
expert is 1.03x its fair share. With `none` it stays at 4x.

One logging detail that mattered: the balance loss is added in `train.py`
([train.py:319](../train.py#L319)), not inside the model, so the logged
training loss is pure cross-entropy for every run. My first version added it
inside the model; the overfit check then "failed" at 0.072, which was
0.002 of cross-entropy plus 7 layers × 0.01 of balance loss.

---

## 3. Running the experts (no custom kernels)

Every token picks k experts, so a batch of N tokens has N × k
(token, expert) **pairs**. [forward](../llm/moe.py#L193):

1. **Sort the pairs by expert** ([moe.py:201](../llm/moe.py#L201)), so each
   expert's tokens sit together. Worked example, 3 tokens, top-2:

   ```
   chosen experts per token     [[2, 0], [1, 2], [0, 2]]
   flattened (pair -> expert)   [2, 0, 1, 2, 0, 2]
   stable argsort               [1, 4, 2, 0, 3, 5]
   token of each sorted pair    order // 2 = [0, 2, 1, 0, 1, 2]
   their experts                [0, 0, 1, 2, 2, 2]
   tokens per expert            [2, 1, 3]      (scatter_add, line 208)
   ```

2. **Run each expert on its slice.** Two implementations, same numbers
   (`--moe-impl`, like SDPA vs. the manual formula in milestone 3):
   - `loop` ([moe.py:157](../llm/moe.py#L157)): cut the sorted tokens into
     slices of [2, 1, 3] and loop over experts in Python. Readable, and what
     DeepSeek's reference inference code does. Python must copy the counts
     from the GPU to know where to cut, once per layer.
   - `grouped` ([moe.py:172](../llm/moe.py#L172)): `torch._grouped_mm` takes
     the running totals [2, 3, 6] ("slice i ends here") and multiplies every
     slice by its expert's matrix in one call. It's PyTorch's built-in op for
     MoE (the leading underscore means "not a stable public API yet"), not a
     custom kernel. On a realistic batch it gave **bit-identical** outputs and
     gradients and ran 2x faster (3.5 vs 6.7 ms per expert matrix, forward
     plus backward). `test_grouped_and_loop_give_the_same_gradients` checks
     the two agree.
3. **Weight and combine** ([moe.py:219](../llm/moe.py#L219)): multiply each
   pair's output by its gate and add it back to its token with `index_add_`.

`test_moe_matches_a_token_by_token_reference` compares the whole layer with
the slowest, most obvious version: for each token, for each of its chosen
experts, compute the expert and add `g × output`. Both implementations
match. Breaking the dispatch on purpose (`order % k` instead of `order // k`)
makes it fail.

**Muon and the experts.** The 30 experts' matrices are stored as one
`(30, 128, 384)` tensor per kind. Muon now treats a 3D parameter as a stack
of independent matrices ([muon.py:162](../llm/muon.py#L162)) and
orthogonalizes all 30 in one batched Newton-Schulz call. With 30 separate
Linear layers it would have been 630 tiny calls per step.
`test_muon_orthogonalizes_each_stacked_expert_separately` checks that a step
on the stack equals separate steps on each matrix. The **router stays on
AdamW** ([optimizers.py:48](../llm/optimizers.py#L48)): like the lm_head it
is a classifier (over experts instead of words), and both Muon sources keep
classifier heads on AdamW.

### Speed

`benchmark_speed.py`, compiled, bf16, Muon, batch 32 × 512:

| variant | tok/s | vs dense | peak memory |
|---|---|---|---|
| dense (m5_muon) | 117k | | 2.8 GB |
| MoE, expert loop | 61k | −47% | 4.6 GB |
| MoE, grouped matmul | **73k** | **−37%** | 4.0 GB |
| coarse MoE (8 experts, top-2), grouped | 83k | −29% | 3.2 GB |

Same FLOPs, 37% slower. Timing the pieces: forward + backward 186 ms vs
116 ms, optimizer 38 vs 30 ms. The extra time is the dispatch (sorting,
gathering 98k token copies, `index_add_` back), and grouped matmuls running
less efficiently than one big dense matmul with the same FLOPs. Real MoE
systems fuse dispatch and experts into custom kernels; we may not.
Memory grows because 4x the MLP parameters need weights, gradients and
optimizer state (40.6M vs 15.8M parameters).

---

## 4. Tests

`tests/test_moe.py`, 22 tests:

| test | what it proves |
|---|---|
| `test_top_k_must_fit_the_experts`, `test_first_layers_stay_dense`, `test_dense_models_are_unchanged` | config and structure; dense models untouched |
| `test_expert_bias_is_saved_but_not_trained` | the bias is in the checkpoint, not in the parameters |
| `test_active_parameters` | total − active = the unchosen experts exactly |
| `test_gates_are_normalized_affinities_of_the_chosen_experts` | top-k and normalized gates |
| `test_bias_changes_which_experts_run_but_not_their_weights` | the core of aux-loss-free balancing |
| `test_moe_matches_a_token_by_token_reference` (×2) | the batched dispatch = the obvious per-token loop, for both implementations |
| `test_grouped_and_loop_give_the_same_gradients` | `_grouped_mm` and the loop agree on gradients too |
| `test_an_expert_with_no_tokens_is_fine` | empty slices don't break anything |
| `test_load_is_counted_only_in_training` | validation doesn't move the biases |
| `test_bias_update_moves_against_the_load` | ±γ in the right direction, zero for a fair share |
| `test_bias_balancing_evens_out_a_lopsided_router` (×2) | bias updates alone fix a collapsed router (4x → 1.03x); `none` doesn't |
| `test_aux_loss_is_alpha_when_balanced_and_trains_the_router` | the balance loss's value and gradient |
| `test_aux_loss_is_separate_from_the_language_modeling_loss` | logged loss stays pure cross-entropy |
| `test_usage_fractions_and_max_violation` | the usage numbers in `expert_load.csv` |
| `test_muon_orthogonalizes_each_stacked_expert_separately` | Muon on 3D stacks |
| `test_routed_experts_go_to_muon_and_the_router_to_adamw` | optimizer assignment, nothing twice or forgotten |
| `test_moe_overfits_a_tiny_batch` (×2) | MoE with bias / aux-loss balancing can memorize a batch |

**Overfit one batch** on the GPU (`train.py --overfit-batch`, Muon, full recipe):

| variant | loss after 600 steps |
|---|---|
| MoE, bias balancing | 0.0016, PASS |
| MoE, aux-loss balancing | 0.0014, PASS |

---

## 5. Experiment

### 5.1 The runs

```
python scripts/run_experiments.py m7          # ~2h; --table to only print
```

All runs use the M5 recipe (Muon, RoPE, RMSNorm, SwiGLU, QK-norm, warmup +
cosine), the cleaned data, 100M tokens, seed 1. The MoE runs replace the MLP in
blocks 2–8 (block 1 stays dense, as in DeepSeek-V3). Each MoE layer is sized
so a token uses exactly as many MLP numbers as the dense model's MLP
(hidden 1024):

| run | MoE layer | active hidden per token | stored hidden |
|---|---|---|---|
| m5_muon (dense) | one SwiGLU, hidden 1024 | 1024 | 1024 |
| m7_moe | 2 shared (256) + 6 of 30 routed × 128 | 256 + 6·128 = 1024 | 4096 |
| m7_moe_aux | same, aux-loss balancing (α = 0.01) | 1024 | 4096 |
| m7_moe_none | same, no balancing at all | 1024 | 4096 |
| m7_moe_noshared | 8 of 32 routed × 128, no shared | 1024 | 4096 |
| m7_moe_coarse | 2 of 8 routed × 512, no shared | 1024 | 4096 |

Results ([RESULTS.md](../RESULTS.md) has them too):

| run | val loss | vs dense | params | active | tok/s | memory |
|---|---|---|---|---|---|---|
| m5_muon (dense) | 1.4605 | | 15.77M | 15.77M | 112k | 2.65 GB |
| **m7_moe** (bias) | **1.4054** | **−0.055** | 40.61M | 15.84M | 69k | 4.06 GB |
| m7_moe_aux | 1.4077 | −0.053 | 40.61M | 15.84M | 69k | 4.07 GB |
| m7_moe_none | 1.4057 | −0.055 | 40.61M | 15.84M | 69k* | 4.06 GB |
| m7_moe_noshared | 1.4038 | −0.057 | 40.61M | 15.84M | 70k | 4.32 GB |
| m7_moe_coarse | 1.4050 | −0.056 | 40.55M | 15.77M | 81k | 3.25 GB |

\* m7_moe_none's summary says 41k tok/s. Its log shows why: it ran at 67–70k
like the others until step ~2250, then at ~22k until step ~5900, then back at
68k. Imbalance doesn't change the FLOPs, and the grouped matmul doesn't care
how uneven the groups are, so the slowdown was something else using the GPU
during that window. The 69k in the table is from the clean parts.

**Noise.** From milestone 6: two seeds of the same run end 0.0006 apart, but
wander by up to ~0.004 along the way, so anything under 0.004 is a tie.

![loss gap vs dense](../plots/m7_gap.png)

`python scripts/plot_loss_gap.py --reference m5_muon --runs m7_moe m7_moe_aux m7_moe_none m7_moe_noshared m7_moe_coarse m6_mha_seed2 --out plots/m7_gap.png --skip-first 5`

The gap opens early (−0.03 at 8M tokens) and keeps growing until ~60M tokens,
then holds at −0.055. The purple line is the dense model's second seed: that's
what "no difference" looks like. The five MoE lines are bundled together. No
balancing method, expert size or shared-expert choice separates from the
others by more than noise.

### 5.2 Total vs. active parameters

Where m7_moe's parameters are (`count_parameters()` in
[model.py](../llm/model.py#L167)):

| part | stored | used by one token |
|---|---|---|
| embedding (tied with lm_head) | 1.57M | 1.57M |
| attention, 8 layers | 4.74M | 4.74M |
| dense MLP, block 1 | 1.18M | 1.18M |
| shared experts, 7 layers × hidden 256 | 2.07M | 2.07M |
| routers, 7 × (30 × 384) | 0.08M | 0.08M |
| routed experts, 7 × 30 × 3 × 128 × 384 | **30.97M** | **6.19M** (6 of 30) |
| norms | 0.003M | 0.003M |
| **total** | **40.61M** | **15.84M** |

The dense model is 15.77M. The extra 0.07M active is the routers. So the
MoE model stores 2.6× the parameters, runs the same matmul FLOPs per token
(114 MFLOPs), and the 25M extra parameters are where the 0.055 comes from.
DeepSeek-V3 is the same idea at full scale: 671B stored, 37B active (18×).

What the extra parameters cost here:
- **Memory: 4.06 vs 2.65 GB.** Weights, gradients and Muon/AdamW state for
  40.6M parameters instead of 15.8M. At inference you also have to keep all
  40.6M in memory even though each token uses 15.8M.
- **Speed: 69k vs 112k tok/s (−38%).** Same FLOPs, but dispatch (sort, gather,
  scatter back) and smaller matmuls (section 3, Speed). The runs took 25 min
  instead of 15.
- **Coarse is cheaper to run:** 81k tok/s and 3.25 GB, because 8 big experts
  mean bigger, more efficient matmuls and fewer pairs to move (2 per token,
  not 6).

### 5.3 Expert usage over training

```
python scripts/plot_expert_usage.py --runs m7_moe_none m7_moe_aux m7_moe
```

train.py writes every expert's share of the routed tokens, per MoE layer, to
`runs/<name>/expert_load.csv` at every evaluation (every 250 steps ≈ 4M
tokens). The first plot shows the busiest expert's share relative to a fair
share (1/30), averaged over the 7 MoE layers:

![routing balance over training](../plots/m7_expert_balance.png)

- **Bias (m7_moe):** starts the worst of the three in the first interval
  (1.85×: the biases start at zero and move only 0.001 per step), is below
  1.1× by 12M tokens, and ends at **1.01×**. No gradient involved: just ±0.001
  per expert per step.
- **Aux loss (m7_moe_aux):** balanced from the start (the loss pushes from
  step 1), but settles at **1.06×**. It's a trade-off inside the gradient:
  α = 0.01 is large enough to balance, not large enough to balance perfectly.
  A larger α would balance better and cost more language-modeling quality.
  That's exactly the dilemma DeepSeek-V3 wanted out of.
- **None (m7_moe_none):** 2.27×, and it never improves. Nothing pushes back,
  so a router that slightly prefers some experts gives them more tokens, they
  get better at those tokens, and the router prefers them even more.

The second plot shows every expert of the first MoE layer (block 2), sorted
busiest first. Red = more than its fair share, blue = less:

![each expert's share over training](../plots/m7_expert_usage.png)

Without balancing, the top 11 experts get 1.5–3× their share and the bottom
13 get **under ¼**, some practically nothing (0.000 of the tokens at the end). Those 13 experts are dead weight:
stored, trained on almost nothing, never used. With the bias, the first
interval shows the collapse starting (the same red/blue pattern), and the
biases have erased it by ~15M tokens. With aux loss it never starts.

Exact numbers at the end of training, per MoE layer (busiest / fair, quietest / fair):

| layer | none | aux loss | bias |
|---|---|---|---|
| 0 | 3.01 / 0.00 (13 experts < ¼) | 1.04 / 0.96 | 1.01 / 0.99 |
| 1 | 2.71 / 0.02 | 1.04 / 0.95 | 1.02 / 0.99 |
| 3 | 1.67 / 0.25 | 1.06 / 0.95 | 1.01 / 0.99 |
| 6 | 2.60 / 0.15 | 1.10 / 0.94 | 1.01 / 0.99 |

**A caveat about "1.01×".** That number is measured on the training batches
while the biases are adapting to them. It's a feedback controller judged on
the signal it controls. Freeze the final biases and route 2M tokens you
choose: training data gives min 0.87× / max 1.06× for MoE layer 3, validation
data 0.75× / 1.12×. Still well balanced, just not 1.01×. For DeepSeek's use
(keeping GPUs evenly busy *during training*), the training number is the one
that matters.

### 5.4 What did the experts learn?

```
python scripts/show_expert_tokens.py --run m7_moe              # first MoE layer
python scripts/show_expert_tokens.py --run m7_moe --layer 3
```

The script ([show_expert_tokens.py](../scripts/show_expert_tokens.py)) routes
validation text through the trained model and lists, per expert, the tokens
it gets most often relative to chance. "5.0" is the maximum (E/k = 30/6): that
token goes to this expert *every* time. Excerpts:

| layer | expert | its tokens |
|---|---|---|
| 0 | 0 | `The`, ` the`, ` a`, `.`, `\n`, ` and`, ` there` (the most common words) |
| 0 | 15 | ` yellow`, ` green`, ` dark`, ` cool`, ` tired`, ` lost`, ` favorite` (adjectives) |
| 0 | 22 | ` stayed`, ` ate`, ` jumped`, ` realized`, ` making`, ` having` (verbs) |
| 3 | 19 | ` the`, ` her`, ` his`, ` their`, ` your`, ` my` (determiners and possessives) |
| 3 | 13 | `,`, `Once`, ` when`, ` because`, ` if`, ` until`, ` Then` (clause starters) |
| 3 | 26 | `<\|endoftext\|>`, `\n`, `"`, `So`, `You` (story and dialogue structure) |

So yes, they specialize, mostly by **word type**, and in the first MoE layer
mostly by the token itself (many tokens reach the same expert 100% of the
time). That's what DeepSeekMoE's "fine-grained experts can specialize more
precisely" means at our scale. Deeper layers mix in context. Without balancing
(`--run m7_moe_none`), the overloaded experts are simply the ones that took
the most frequent words (`,` ` and` ` the` ` to` ` he` ` she`) early on.

### 5.5 Samples

`python sample.py --run m7_moe --prompt "Tom found a tiny dragon" --temperature 0.7`
works unchanged (the checkpoint's config rebuilds the MoE, and the bias is
saved with the weights):

> Tom found a tiny dragon in the yard. He was very happy and ran to show his
> mom. But she did not know where the dragon was. [...] "Go away, dragon! You
> are not my friend! You are a bad dragon!" [...] Tom was scared and
> surprised. He did not want to lose his friend.

Still a 15M-active model: grammatical, story-shaped, and the plot logic
wanders (the mom says the dragon is big, then small). A 0.055 loss gain makes
text a little more consistent, not suddenly clever.

---

## 6. Honest interpretation

**What we confirmed:**
- **More parameters at the same compute help.** 2.6× the parameters for the
  same FLOPs per token gave −0.055, the biggest gain since M4. This is the
  core MoE bet, and it reproduces at 15M active.
- **Aux-loss-free balancing works exactly as described.** One bias per expert,
  ±0.001 per step, no gradient: 1.01× after training, tighter than the aux
  loss (1.06×), with no extra term in the loss.
- **Without balancing, routing collapses.** 13 of 30 experts dead in one
  layer, and the imbalance never fixed itself.
- **Experts specialize** by word type, visibly, with no one telling them to.

**What we did not see:**
- **Balancing didn't change quality.** Bias, aux loss and *none* ended at
  1.4054 / 1.4077 / 1.4057. DeepSeek-V3 reports the bias method slightly
  better than aux loss. Our 0.002 is in that direction but within noise. Why
  even "none" is fine: at 100M tokens the model doesn't need all its capacity
  in every layer, and on one GPU an unbalanced layer costs no extra time. The
  real reason DeepSeek balances is **many GPUs**: with experts spread across
  machines, the busiest expert's GPU sets the pace for everyone, and an
  overloaded one runs out of memory. We have one GPU, so that payoff doesn't
  exist here.
- **Fine-grained and shared experts didn't beat coarse ones.** 6-of-30 + 2
  shared, 8-of-32, and 2-of-8 all tie. The DeepSeekMoE paper's advantage
  appears at 2B+ parameters, with far more data and more diverse text.
  TinyStories is simple enough that 8 experts can cover its variety.
- **Not free on this GPU.** Per token MoE wins; per minute it's less clear.
  The dense model trains 1.6× faster, so in the 25 minutes an MoE run takes, it
  could have seen ~165M tokens instead of 100M. Whether that closes a 0.055
  gap is the first thing to try below.

**So, would I use it?** For our next milestones I'd keep m7_moe as an option,
not the default: −0.055 is a real gain, but it costs 1.5× memory and 1.6×
training time, and milestones 8–12 run many experiments. For a model like
DeepSeek-V3 the trade is overwhelming: 671B parameters of knowledge for the
compute of 37B.

---

## 7. Things to try

1. **Is MoE worth it per minute?** Train the dense model for the same *time*
   the MoE took. Add one line to the `m7` set in
   [run_experiments.py](../scripts/run_experiments.py#L145):
   `("m7_dense_165m", ["--max-tokens", "165e6"], "dense, same minutes as MoE"),`
   then `python scripts/run_experiments.py m7` (finished runs are skipped, ~25 min).
   If it reaches 1.405, MoE paid off per token but not per minute on this GPU.
2. **More experts, same compute:** `--mlp moe --moe-routed-experts 62` stores
   about 74M parameters and still uses 15.8M per token. Does doubling the stored
   parameters again give another gain, and what does it cost in memory and speed?
3. **Watch a collapse happen:** `python scripts/show_expert_tokens.py --run m7_moe_none`
   and compare its busiest experts with m7_moe's. Or try `--moe-bias-update-rate 1e-2`
   (10× faster bias): does it balance sooner, and does it start oscillating?
