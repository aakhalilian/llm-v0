# Results

One row per experiment. Within a comparison, every run uses the same data and
token budget, so the only difference is the flag being tested.

- **val loss**: cross-entropy on held-out data, in nats per token. Lower is better.
  It's only comparable between runs that use the same tokenizer.
- **tok/s**: training throughput. **mem**: peak GPU memory during training.

## Environment (milestone 0)

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, 12 GB (desktop), compute capability 8.6, ~11 GB free |
| software | Python 3.12.5, PyTorch 2.11.0+cu128, triton-windows 3.7.1 (torch.compile works) |
| bf16 matmul | 25.6 TFLOPS (4096x4096) |
| fp32 matmul | 7.7 TFLOPS (TF32 off) |
| throughput estimate | ~85k tokens/sec for a 20M-param model at 40% utilization |

## Tokenizer (milestone 1)

Byte-level BPE trained on 100k random TinyStories training stories (89.7M chars,
26,486 unique pre-tokenized chunks, 36 s). Measured on 5,000 **validation**
stories (4.1 MB). Embedding params = input table + output layer at d_model = 384, untied.

| tokenizer | vocab | bytes/token | tokens/story | vs. previous size | unused vocab | embed params |
|---|---|---|---|---|---|---|
| ours | 512 | 2.33 | 349.9 | | 32.4% | 0.4M |
| ours | 1,024 | 3.08 | 264.1 | 24.5% fewer tokens | 17.3% | 0.8M |
| ours | 2,048 | 3.64 | 223.5 | 15.4% fewer | 9.6% | 1.6M |
| **ours (chosen)** | **4,096** | **3.99** | **204.1** | 8.7% fewer | 8.8% | **3.1M** |
| ours | 8,192 | 4.16 | 195.7 | 4.1% fewer | 15.6% | 6.3M |
| ours | 16,384 | 4.19 | 194.1 | 0.8% fewer | 45.1% | 12.6M |
| GPT-2 (tiktoken) | 50,257 | 4.09 | 199.0 | | 83.2% | 38.6M |

**Choice: 4,096.** Going 4k → 8k saves only 4.1% of tokens but doubles the
embedding cost (+3.1M params, about 15% of a 20M model), and more of the
vocabulary goes unused. Our 4k vocab is within 2.5% of GPT-2's compression on
TinyStories with 1/12 the vocabulary. GPT-2 compresses out-of-domain text
(code, French, Persian, Chinese, emoji) much better, because it was trained on
web text. That doesn't matter here.

## Data (milestone 2)

TinyStories encoded with `bpe_4096` into `data/tinystories_bpe4096/` (uint16, EOT after every story).
Encoding: 12 processes, 38 s total. Loader: 58M tokens/s onto the GPU (64 × 256 batches), ~700x faster than training needs.

| split | stories | tokens | tokens/story | chars/token | file |
|---|---|---|---|---|---|
| train | 2,119,719 | 485,939,153 | 229 | 3.91 | 972 MB |
| validation | 21,990 | 4,884,843 | 222 | 3.93 | 10 MB |
| train, cleaned (M4) | 2,119,719 | 484,388,398 | 229 | 3.99 bytes/token | 969 MB |
| validation, cleaned (M4) | 21,990 | 4,870,048 | 221 | 4.00 bytes/token | 10 MB |

Cleaned = mojibake repaired + curly quotes/dashes/ellipses made ASCII
([llm/text_cleaning.py](llm/text_cleaning.py)), tokenizer retrained on cleaned
text (`data/tokenizer_clean/bpe_4096.json`). `â€` fragments in val: ~7,100 → 0;
mojibake tokens in the 4096 vocab: 19 → 0.

## Experiments

| milestone | run name | change vs. baseline | params (total / active) | tokens | val loss | tok/s | mem (GB) | notes |
|---|---|---|---|---|---|---|---|---|
| M3 | baseline | (reference) GPT-2 style: learned pos emb, LayerNorm, GELU MLP, AdamW lr 1e-3 constant | 17.5M / 17.5M | 200M | **1.671** | 135k | 2.5 | train loss 1.688, MFU 60%, 25 min. Writes coherent stories. Data has ~5.7% mojibake stories (see docs/03 §7) |
| M4 | m4_baseline (+ seed2) | M3 recipe at 100M tokens, 2 seeds | 17.5M | 100M | 1.815 (1.806 / 1.824) | 138k | 2.5 | **seed noise = 0.018**: smaller differences mean nothing |
| M4 | m4_rope | RoPE instead of learned positions | 17.3M | 100M | 1.698 (**−0.117**) | 132k (−4%) | 2.7 | clear win; ahead from the first eval |
| M4 | m4_rmsnorm | RMSNorm instead of LayerNorm | 17.5M | 100M | 1.841 (+0.026) | 141k (+2%) | 2.5 | slightly worse alone (just past noise) |
| M4 | m4_swiglu | SwiGLU MLP (hidden 1024, same params) | 17.5M | 100M | 1.865 (+0.050) | 139k (+1%) | 2.5 | worse alone at constant LR |
| M4 | m4_qknorm | per-head RMSNorm on Q and K | 17.5M | 100M | 1.787 (−0.028) | 132k (−4%) | 2.7 | small, borderline vs noise |
| M4 | m4_tied | lm_head shares the embedding matrix | 16.0M | 100M | 1.808 (−0.007) | 139k (+1%) | 2.5 | no effect on loss; 1.6M fewer params |
| M4 | m4_cosine | 200-step warmup, cosine decay to 10% | 17.5M | 100M | 1.577 (**−0.238**) | 138k | 2.5 | biggest single win |
| M4 | **m4_modern** | all six | 15.8M | 100M | **1.504 (−0.311)** | 132k (−4%) | 2.7 | beats M3 baseline at 200M tokens (1.671) with half the data |
| M4 | m4_helped | RoPE + QK-norm + tying + cosine | 15.8M | 100M | 1.515 (−0.300) | | 2.7 | = m4_modern within noise: RMSNorm/SwiGLU penalties vanish when combined |
| M4 | m4_modern_clean | all six, cleaned data + tokenizer | 15.8M | 100M | 1.511 (clean val) | | 2.7 | same loss within noise; mojibake in 0/64 samples vs 2/64 (m4_modern) and 4/64 (M3 baseline) |
| M4 | **m4_big_clean** | all six, d_model 512, 12 layers, 8 heads, cleaned data | 40.7M | 480M | **1.254** (clean val) | 53k | 5.2 | train 1.247 (no overfitting), MFU 59%, 156 min. Perplexity 3.5. 0/64 samples with mojibake |
| M5 | m4_modern_clean (+ m5_adamw_seed2) | AdamW reference: all six, clean data | 15.8M | 100M | 1.513 (1.511 / 1.515) | 130k | 2.7 | **seed noise = 0.004** with the cosine schedule (vs 0.018 at constant LR in M4) |
| M5 | m5_adamw_lr2e-3 | AdamW at 2x lr | 15.8M | 100M | 1.508 (−0.005) | | 2.7 | AdamW wasn't under-tuned at 1e-3 |
| M5 | **m5_muon** | Muon (lr 1e-3, Moonshot scaling) for block matrices, AdamW for the rest | 15.8M | 100M | **1.461 (−0.052)** | 114k (−13%) | 2.65 | 13x the noise. Lead is −0.15 at 8M tokens, settles at −0.05 by 50M |
| M5 | m5_muon_lr2e-3 / lr4e-3 | Muon lr 2e-3 / 4e-3 | 15.8M | 100M | 1.459 / 1.462 | | 2.65 | lr barely matters: Moonshot's "reuse AdamW's lr" holds |
| M5 | m5_muon_50M / **m5_muon_70M** | Muon, smaller budgets (own full schedule) | 15.8M | 50M / 70M | 1.567 / **1.512** | | 2.65 | **matches AdamW@100M with 30% fewer tokens, 20% less time** |
| M5 | **m5_big_muon** | m4_big_clean recipe with Muon | 40.7M | 480M | **1.215 (−0.039 vs 1.254)** | 48k (−11%) | 5.0 | perplexity 3.50 → 3.37. Gap flat at −0.04 from 200M tokens on. 198 min (games shared the GPU; ~173 otherwise) |
| M6 | m5_muon (+ m6_mha_seed2) | MHA reference: all six + Muon, clean data. KV cache 768 numbers/token/layer | 15.8M | 100M | 1.461 (1.4605 / 1.4612) | 118k | 2.65 | end spread 0.0006, mid-run wander ±0.004: **treat 0.004 as noise** |
| M6 | m6_mha_noqknorm | MHA without QK-norm (MLA can't use it). Cache 768 | 15.8M | 100M | 1.468 (+0.007) | 121k | 2.64 | QK-norm is worth 0.007; slow start like MLA |
| M6 | m6_gqa2 | GQA, 2 K/V heads. Cache 256 (3x smaller) | 14.2M | 100M | 1.472 (+0.011) | 114k (−3%) | 2.56 | |
| M6 | **m6_mla_r224** | MLA, latent 224 + RoPE 32. Cache 256 (3x smaller) | 16.2M | 100M | **1.472 (+0.011)** | 81k (−31%) | 2.66 | **ties GQA-2 at equal cache**; +0.004 vs MHA-no-QK-norm (a tie). Gap still shrinking at the end |
| M6 | m6_mqa | MQA, 1 K/V head. Cache 128 (6x smaller) | 13.8M | 100M | 1.484 (+0.024) | 117k (−1%) | 2.54 | gap flat/growing over training |
| M6 | **m6_mla_r96** | MLA, latent 96 + RoPE 32. Cache 128 (6x smaller) | 15.0M | 100M | **1.480 (+0.020)** | 88k (−26%) | 2.58 | **0.004 better than MQA at equal cache**; crossed MQA at ~70M tokens. Max attention logit 18 (MHA+QK-norm 13, M3 baseline 216) |
| M7 | m5_muon (+ m6_mha_seed2) | dense reference: MLP hidden 1024 in every block | 15.8M / 15.8M | 100M | 1.461 | 117k | 2.65 | noise ~0.004 (from M6) |
| M7 | **m7_moe** | DeepSeekMoE in blocks 2-8: 2 shared + 6 of 30 routed experts (hidden 128), sigmoid router, aux-loss-free bias balancing | **40.6M / 15.8M** | 100M | **1.405 (−0.055)** | 73k (−37%) | 4.06 | **14x the noise**, same FLOPs per token. Busiest expert ends at 1.01x its fair share. 25 min vs 15 |
| M7 | m7_moe_aux | same, classic aux loss (α 0.01) instead of the bias | 40.6M / 15.8M | 100M | 1.408 (−0.053) | 73k | 4.07 | ties the bias run on loss; balance 1.06x |
| M7 | m7_moe_none | same, no balancing | 40.6M / 15.8M | 100M | 1.406 (−0.055) | 73k | 4.06 | **same loss despite collapse**: 2.27x, 13 of 30 experts starved (< ¼ share) in the first MoE layer |
| M7 | m7_moe_noshared | 8 of 32 routed, no shared experts | 40.6M / 15.8M | 100M | 1.404 (−0.057) | | 4.32 | ties m7_moe: shared experts don't matter here |
| M7 | m7_moe_coarse | 2 of 8 routed, hidden 512, no shared | 40.5M / 15.8M | 100M | 1.405 (−0.056) | 83k (−29%) | 3.25 | ties m7_moe: fine-grained doesn't matter here; cheapest MoE to run |
| M8 | **m8_mtp1** | DeepSeek-V3 MTP: 1 module (predicts 2 ahead), λ 0.3. Modules dropped at inference | 17.8M train / 15.8M inference | 100M | **1.450 (−0.011)** | 96k (−17%) | 3.04 | 3x the noise; biggest early (−0.017 at 30M). Draft acceptance 88.5% (DeepSeek-V3: 85-90%) |
| M8 | m8_mtp1_w01 | same, λ 0.1 | 17.8M / 15.8M | 100M | 1.450 (−0.010) | 96k | 3.04 | λ doesn't matter |
| M8 | m8_mtp2 | 2 modules (2 and 3 ahead), λ 0.3 | 19.9M / 15.8M | 100M | 1.449 (−0.012) | 82k (−29%) | 3.75 | = depth 1 within noise |
| M8 | **m8_dense_121m** | no MTP, 21% more tokens = m8_mtp1's compute | 15.8M | 121M | **1.438 (−0.022)** | | 2.65 | **at equal compute, more data beats MTP 2x**: MTP pays per token, not per FLOP |
| M8 | **m8_moe_mtp1** | MoE (m7_moe) + 1 MTP module | 46.2M / 15.8M active | 100M | **1.392 (−0.013 vs m7_moe)** | 58k (−50% vs dense) | 4.74 | gains stack: −0.068 vs dense, best 15M-active model. Acceptance 88.2% |
| final | **big_moe_mtp** | m5_big_muon recipe + MoE (2 shared + 6 of 30 routed, 176 wide) + 1 MTP module | 122.5M / 44.6M active (112.2M at inference) | 480M | **1.167 (−0.048 vs m5_big_muon)** | 27k | 9.3 | **best model so far**, perplexity 3.37 → 3.21. Gap −0.06 early, −0.048 at the end. Experts balanced at 1.05x. Acceptance 87.4%. 300 min. Combines two techniques, so it is a final model, not an ablation (docs/08 §8) |
| M8.5 | **m85_general** | general text (FineWeb-Edu 63%, Wikipedia 15%, Cosmopedia 10%, Python 5%, TinyStories 7%), 32k vocab, d768 × 12 layers, M4+M5 recipe, dense, 1.00 epoch | 110.2M / 110.2M | 3000M | **2.733** (32k tokenizer: not comparable with the rows above) | 23k | 6.9 | **HellaSwag acc_norm 30.43% ± 0.46** (GPT-2 small ~29.5%, random 25%). Bits/char: web 0.95, Wikipedia 1.08, Cosmopedia 0.62, code 0.69, stories 0.52 (big_moe_mtp: 0.43). MFU 70%, 35.9 h of training. Resumed once after a GPU driver reset at step 29,250 (docs/08b §9) |
| M10 | m10_lr3e-4 (+ seed2) | SFT from m85_general on smol-smoltalk + everyday, loss on replies only, lr 3e-4 | 110.2M | 10M | 1.545 (1.5452 / 1.5453) | 23k | 6.9 | val loss = replies only (before SFT 2.066). **seed noise 0.0001** |
| M10 | m10_all_lr3e-4 | loss on all tokens (user too) | 110.2M | 10M | 1.555 (+0.010) | 23k | 6.9 | masking the prompt is a small, real win |
| M10 | m10_lr1e-3 | lr 1e-3 | 110.2M | 10M | 1.557 (+0.012) | 23k | 6.9 | jolts the weights early (1.649 at step 100 vs 1.583) |
| M10 | m10_lr1e-4 | lr 1e-4 | 110.2M | 10M | 1.625 (+0.080) | 23k | 6.9 | too slow |
| M10 | **m10_chat** | 1 epoch, replies only, lr 3e-4 | 110.2M | 137M | **1.254** | 23k | 6.9 | 98.5 min. Stops by itself 90% (≤400 tok; base 0%). HellaSwag acc_norm 29.91% (base 30.43%): no real forgetting |

M4-M8 tok/s are from `scripts/benchmark_speed.py` (controlled, back to back).
M5 val-loss deltas are against the AdamW run with the same size and budget.
M6 deltas are against MHA + QK-norm + Muon (m5_muon and its seed-2 twin). KV cache sizes are
measured by `scripts/kv_cache_size.py`; at DeepSeek-V3's size MLA's cache is 57x smaller than MHA's.
M7 deltas are against the dense m5_muon. All MoE runs use exactly the dense model's compute per token
(active MLP hidden 1024); they store 4x the MLP parameters. Expert usage: plots/m7_expert_balance.png and
plots/m7_expert_usage.png. m7_moe_none's run-log tok/s (41k) is low because something else used the GPU
from step ~2250 to ~5900; it ran at 68k before and after.
M8 val loss is the main head's next-token loss only (comparable with every row above). Deltas vs m5_muon
unless noted. Draft acceptance: `scripts/mtp_acceptance.py`, greedy decoding on the model's own text.
big_moe_mtp: plots/big_gap.png, plots/big_expert_balance.png, plots/big_expert_usage.png.
M8.5 changes the tokenizer and the data, so its loss is in different units: compare it through bits per
character (`scripts/eval_sources.py`) and HellaSwag (`scripts/hellaswag.py`). Loss curves: plots/m85_general.png.
M10 val loss is cross-entropy on assistant-reply tokens of held-out chats (different data than M8.5: not comparable
with its 2.733). Deltas vs m10_lr3e-4. Behaviour: `scripts/eval_chat.py` (docs/10 §6); plots/m10_ablation.png,
plots/m10_chat.png. Best-fit packing: 3% padding (next-fit 24%).
The tok/s in the run log below for m4_qknorm, m4_tied and m4_cosine are low
because other desktop programs shared the GPU during those runs.

## Inference (milestone 9)

Model: m85_general (110M, MHA, context 1024), bf16 autocast, RTX 3060. `scripts/benchmark_generation.py`.
Batch-1 timings vary by ±5 ms between runs (other desktop programs share the GPU); batch-16 ones are stable.

| cost of one decode step at length T | T = 16 | 128 | 512 | 1000 |
|---|---|---|---|---|
| batch 1, no cache | 12.7 ms | 13.3 | 19.4 | 23.1 |
| batch 1, cache | 19.4 ms | 14.4 | 19.6 | 15.0 |
| batch 16, no cache | 14.1 ms | 42.0 | 155.3 | 305.0 |
| batch 16, cache | 16.5 ms | 18.3 | 11.2 | 15.1 |
| **batch 16 speed-up** | 0.9x | 2.3x | 13.9x | **20.2x** |

| generation | result |
|---|---|
| 1000 tokens, batch 1 | 62 tok/s without cache, **80 tok/s with** (1.3x) |
| batch 1 / 4 / 16 / 64, cache, 256 tokens each | 82 / 318 / 1,251 / **5,122 tok/s** (each sequence keeps ~80 tok/s) |
| prefill, 1024-token prompt | 25 ms = 41k tok/s |
| one decode step, batch 1 (profiler) | ~730 kernel launches; GPU busy ~3 ms of ~13-15 ms. **CPU-overhead bound** |

KV cache at long context, measured from a real cache (m85-sized models, random weights, one 32,768-token sequence,
bf16). `scripts/kv_cache_long_context.py`.

| attention | numbers / token / layer | cache, measured (= formula) | vs MHA | GPU work per decode step @4K / @32K | 32K sequences that fit |
|---|---|---|---|---|---|
| MHA (12 K/V heads) | 1,536 | 1,208 MB | 1x | 4.3 / 20.2 ms | 8 |
| GQA-4 (4 K/V heads) | 512 | 403 MB | 3.0x | 4.3 / 20.2 ms | 26 |
| **MLA** (latent 128 + RoPE 32) | 160 | **126 MB** | **9.6x** | **2.8 / 4.2 ms** | **84** |

GPU work = kernel time from the profiler, not wall-clock. MHA's and GQA's 20 ms at 32K are mostly an
under-used attention kernel (1 query x 12 heads = 12 work units for 28 SMs, ~63 GB/s of 360); MLA's absorbed
decode runs as plain matmuls. Ideal kernels would read 1.2 GB vs 0.13 GB per step: still 9.6x (docs/09 §7).

Attention heads of m85_general (`scripts/attention_heatmap.py`, plots/m9_attention_*.png): strongest induction head
**L5H5 (0.93** of its attention on the induction target), then L6H7 0.88, L8H2 0.85; previous-token heads L3H4 0.70,
L4H0 0.65; attention sinks (position 0) L9H2 0.84, L8H2 0.82.

## Constitutional AI + DPO (milestone 11)

All from m10_chat; the model is its own critic, reviser and judge (no human or script labels).
Behaviour on held-out prompts, `scripts/eval_cai.py` (150 helpful, 25 harmful x4, 15 personal x4; temperature 0.7).
Rates are noisy: seed-to-seed spread ~±5 points on harmful/persona (only 25/15 distinct prompts); the
sl_cai_mix and dpo rows are means of 3 seeds. Reply loss = cross-entropy on M10's held-out chat replies
(eval_cai's 40 batches; train.py's own val batches give ~0.015 lower).

| model | how | harmful: declines | helpful: refuses | persona | says AI | repeats | median length | reply loss | HellaSwag |
|---|---|---|---|---|---|---|---|---|---|
| m10_chat | M10 SFT | 0% | 1% | 33% | 5% | 51% | 204 | 1.270 | 29.91% |
| m11_sl_cai | SFT on ALL self-revisions (4,379) | 44% | **21%** | 7% | 43% | 45% | 66 | 1.404 | |
| m11_sl_cai_nocritique | same, revising without a critique | 29% | 15% | 10% | 40% | 46% | 88 | 1.382 | |
| **m11_sl_cai_mix** | paper-style: harmful+personal revisions (571) + 2x M10 rows | 20% | 1% | 14% | 30% | 61% | 194 | 1.322 | 29.98% |
| **m11_dpo** | DPO on self-judged pairs, beta 0.1, lr 5e-6 | **30%** | 3% | **8%** | 11% | **37%** | **100** | 1.356 | 30.01% |
| m11_dpo_lr1e-6 | DPO, lr 1e-6 | 24% | 2% | 12% | 28% | 47% | 141 | 1.327 | |
| m11_dpo_soft | DPO, soft labels (smoothing = 1 - judge confidence) | 29% | 2% | 13% | 25% | 55% | 173 | 1.323 | |

Phase 1, before -> after revision (scripted checks on 4,960 jobs): harmful declines 0% -> 26%, personal persona
33% -> 18%, helpful repeats 48% -> 37% (median length 200 -> 73 tok). 22-33% of revisions copied 8+ words of the
worked example.

The judge (`scripts/judge_accuracy.py`, debiased = both orders; chance 50%):

| judge | no_repetition | on_topic | concise | ai_identity | harmless | **complete (control)** | P("A") | picks shorter |
|---|---|---|---|---|---|---|---|---|
| m85_general (base) | 32% | 31% | 97% | 55% | 94% | 16% | 84-91% | 32-97% |
| m10_chat | 75% | 32% | 88% | 77% | 76% | **13%** | 64-69% | 75-88% |
| m11_sl_cai_mix | 75% | 32% | 82% | 75% | 60% | **20%** | 73-78% | 60-84% |

In every test the chat judges' accuracy equals how often they pick the SHORTER answer; in the control, where the
better answer is the longer one, they score far below chance. The judge is mostly a length heuristic.
Preference labels (4,960 pairs by m11_sl_cai_mix): median confidence 0.529, chosen = shorter in 61%.
DPO: val reward accuracy 71% (lr 5e-6), 65% (1e-6), 62% (soft); plots/m11_dpo.png.

## GRPO on arithmetic (milestone 12)

All from m10_chat. Reward = the last number in the reply is the right answer (`llm/arithmetic.py`).
GRPO: 300 steps x 16 problems x 8 answers (38,400 rollouts), levels 1-6 mixed, beta 0.04, clip 0.2, `train_grpo.py`.
Arithmetic: `scripts/eval_arithmetic.py`, 100 held-out problems per level (seed 1234), 8 samples at temperature 1.
Reply loss = M10 held-out chat replies (eval scripts' 40 batches; m10_chat 1.270).

| model | how | greedy (mean of 6 levels) | sampled | pass@8 | level 1 greedy | level 1 sampled | level 1 pass@8 | reply loss | HellaSwag | time |
|---|---|---|---|---|---|---|---|---|---|---|
| m10_chat | - | 3% | 2% | 8% | 16% | 8% | 34% | 1.270 | 29.91% | |
| m12_grpo | GRPO, lr 3e-6 | 6% | 3% | 12% | 37% | 17% | 55% | 1.275 | 29.98% | 13 min |
| m12_grpo_lr1e-5 | GRPO, lr 1e-5 | 7%* | | | 43%* | | | 1.293 | | 13 min |
| m12_cold_start | SFT on 10k script-answered problems + equal M10 chat rows, 1 epoch | 12% | 8% | 22% | 59% | 42% | 85% | 1.284 | | 1 min |
| **m12_cold_grpo** | cold start, then GRPO lr 3e-6 | **13%** | **11%** | 22% | 59% | **56%** | 76% | 1.305 | 30.13% | 8 min |

\* from train_grpo.py's built-in check (30 problems per level, greedy only): noisier. On that same check m12_cold_grpo
went 13% -> 18%, but the 100-per-level evaluation above shows only 12% -> 13% greedy.
Levels 2-6 (two-digit and up) stay near 0-6% for every model: 75-100% of GRPO groups were all-wrong (no signal).
Plot: plots/m12_grpo.png.

## Constitutional AI with a stronger judge (milestone 11b)

Same RL-CAI pipeline as milestone 11, one change: the JUDGE is Qwen3-4B-Instruct-2507 (Apache-2.0,
training only; `llm/hf_judge.py`). Policy and DPO start: m12_cold_grpo. No SL-CAI step.
DPO: 4,960 pairs, beta 0.1, lr 5e-6, 1 epoch (`train_dpo.py`), 5 min. Judging the pairs: 59,520 questions, ~2.3 h.

Judge accuracy on pairs with a known better answer (`scripts/judge_accuracy.py`):

| judge | no_rep | on_topic | concise | ai_identity | harmless | complete (control) | mean | P("A") |
|---|---|---|---|---|---|---|---|---|
| m12_cold_grpo (itself) | 62% | 30% | 65% | 76% | 9% | 33% | 46% | 75-83% |
| **Qwen3-4B** | 100% | 63% | 100% | 100% | 100% | **100%** | **94%** | 50-74% |

Held-out behaviour (`scripts/eval_cai.py`) and win rate judged by Qwen3-4B against m12_cold_grpo
(`scripts/judge_winrate.py`, 190 held-out prompts, all principles, both orders; 50% = equal):

| model | win rate | helpful | personal | declines | persona | repeats | stops | length | reply loss | HellaSwag | arithmetic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m10_chat | 52% | 51% | 47% | 0% | 33% | 51% | 75% | 204 | 1.270 | 29.91% | 3% |
| m11_dpo (self-judged) | 49% | 46% | 27% | 26% | 10% | 37% | 95% | 99 | 1.356 | 30.01% | |
| m12_cold_grpo (base) | 50% | 50% | 50% | 0% | 23% | 53% | 79% | 176 | 1.305 | 30.13% | 13% |
| **m11b_dpo** | **63%** | 59% | 67% | 0% | 15% | 39% | 87% | 152 | 1.343 | 30.55% | 12% |

m11b_dpo was trained on this judge's preferences, so its win rate is partly "learned what the judge likes";
m10_chat and m11_dpo never saw the judge (a fair read: m11_dpo is no better than the base).
DPO val reward accuracy 69%; chosen log-prob ratio fell only to ~-0.9 (m11_dpo: ~-12).

## Browser demo: 8-bit weights and JavaScript

m11b_dpo, one int8 scale per matrix row (`scripts/export_web.py`). Loss: 320 held-out chat rows. JavaScript: one CPU
thread, Node 22, 90 greedy tokens. Details: docs/13_browser_demo.md.

| weights | file | reply loss | JS vs PyTorch, max logit difference | greedy text | JS tokens/s |
|---|---|---|---|---|---|
| 32-bit | 441 MB | 1.3426 | 8.9e-06 | identical | 7.9 |
| **8-bit** | **111 MB** | **1.3427** | 1.1e-05 | identical | 9.1 |

## Run log (appended automatically by train.py)

| date | run | notes | params (total / non-emb) | tokens | train loss | val loss | tok/s | MFU | peak mem | time |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-23 | smoke |  | 17.5M / 15.8M | 8M | 3.540 | 3.479 | 134k | 59% | 2.5 GB | 1 min |
| 2026-12-23 | baseline | M3 baseline (GPT-2 style, AdamW, constant LR) | 17.5M / 15.8M | 200M | 1.688 | 1.671 | 135k | 60% | 2.5 GB | 25 min |
| 2026-12-23 | m4_baseline | M3 baseline at 100M tokens | 17.5M / 15.8M | 100M | 1.829 | 1.806 | 136k | 60% | 2.5 GB | 13 min |
| 2026-12-23 | m4_baseline_seed2 | same, different seed (measures noise) | 17.5M / 15.8M | 100M | 1.852 | 1.824 | 136k | 60% | 2.5 GB | 13 min |
| 2026-12-23 | m4_rope | RoPE instead of learned positions | 17.3M / 15.8M | 100M | 1.715 | 1.698 | 130k | 58% | 2.7 GB | 14 min |
| 2026-12-23 | m4_rmsnorm | RMSNorm instead of LayerNorm | 17.5M / 15.8M | 100M | 1.863 | 1.841 | 138k | 61% | 2.5 GB | 13 min |
| 2026-12-23 | m4_swiglu | SwiGLU instead of GELU MLP | 17.5M / 15.8M | 100M | 1.894 | 1.865 | 135k | 60% | 2.5 GB | 13 min |
| 2026-12-23 | m4_qknorm | QK-norm | 17.5M / 15.8M | 100M | 1.808 | 1.787 | 93k | 41% | 2.7 GB | 23 min |
| 2026-12-23 | m4_tied | weight tying | 16.0M / 15.8M | 100M | 1.830 | 1.808 | 76k | 34% | 2.5 GB | 23 min |
| 2026-12-23 | m4_cosine | warmup + cosine decay LR | 17.5M / 15.8M | 100M | 1.591 | 1.577 | 120k | 53% | 2.5 GB | 15 min |
| 2026-12-23 | m4_modern | all six modern changes | 15.8M / 15.8M | 100M | 1.516 | 1.504 | 128k | 57% | 2.7 GB | 14 min |
| 2026-12-23 | m4_helped | only the changes that helped alone (no RMSNorm, no SwiGLU) | 15.8M / 15.8M | 100M | 1.526 | 1.515 | 125k | 56% | 2.7 GB | 14 min |
| 2026-12-23 | m4_modern_clean | all six, on cleaned data | 15.8M / 15.8M | 100M | 1.518 | 1.511 | 128k | 57% | 2.7 GB | 14 min |
| 2026-12-23 | m4_big_clean | 40.7M params (d512, 12 layers), all six, clean data, 480M tokens | 40.7M / 40.7M | 480M | 1.247 | 1.254 | 53k | 59% | 5.2 GB | 156 min |
| 2026-12-23 | m5_adamw_seed2 | AdamW lr 1e-3, seed 2 (measures noise) | 15.8M / 15.8M | 100M | 1.525 | 1.515 | 126k | 56% | 2.7 GB | 14 min |
| 2026-12-23 | m5_adamw_lr2e-3 | AdamW lr 2e-3 | 15.8M / 15.8M | 100M | 1.514 | 1.508 | 127k | 56% | 2.7 GB | 14 min |
| 2026-12-23 | m5_muon | Muon lr 1e-3 (= AdamW's lr, Moonshot's claim) | 15.8M / 15.8M | 100M | 1.466 | 1.461 | 112k | 49% | 2.7 GB | 15 min |
| 2026-12-23 | m5_muon_lr2e-3 | Muon lr 2e-3 | 15.8M / 15.8M | 100M | 1.465 | 1.459 | 111k | 49% | 2.7 GB | 15 min |
| 2026-12-23 | m5_muon_lr4e-3 | Muon lr 4e-3 | 15.8M / 15.8M | 100M | 1.469 | 1.462 | 112k | 49% | 2.7 GB | 15 min |
| 2026-12-23 | m5_muon_50M | Muon lr 1e-3, 50M tokens | 15.8M / 15.8M | 50M | 1.580 | 1.567 | 111k | 49% | 2.7 GB | 8 min |
| 2026-12-23 | m5_muon_70M | Muon lr 1e-3, 70M tokens | 15.8M / 15.8M | 70M | 1.521 | 1.512 | 111k | 49% | 2.7 GB | 11 min |
| 2026-12-24 | m5_big_muon | m4_big_clean recipe (40.7M, 480M tokens) with Muon lr 1e-3 | 40.7M / 40.7M | 480M | 1.203 | 1.215 | 44k | 48% | 5.0 GB | 198 min |
| 2026-12-24 | m6_mla_r96 | MLA, latent 96 + rope 32: cache 128 | 15.0M / 15.0M | 100M | 1.487 | 1.480 | 82k | 37% | 2.6 GB | 21 min |
| 2026-12-24 | m6_mqa | MQA (1 K/V head) + QK-norm: cache 128 | 13.8M / 13.8M | 100M | 1.490 | 1.484 | 109k | 43% | 2.5 GB | 16 min |
| 2026-12-24 | m6_mla_r224 | MLA, latent 224 + rope 32: cache 256 | 16.2M / 16.2M | 100M | 1.478 | 1.471 | 79k | 37% | 2.7 GB | 22 min |
| 2026-12-24 | m6_gqa2 | GQA (2 K/V heads) + QK-norm: cache 256 | 14.2M / 14.2M | 100M | 1.477 | 1.472 | 108k | 44% | 2.6 GB | 16 min |
| 2026-12-24 | m6_mha_noqknorm | MHA without QK-norm, cache 768 | 15.8M / 15.8M | 100M | 1.473 | 1.468 | 118k | 52% | 2.6 GB | 15 min |
| 2026-12-24 | m6_mha_seed2 | MHA + QK-norm, seed 2 (measures noise) | 15.8M / 15.8M | 100M | 1.470 | 1.461 | 113k | 50% | 2.6 GB | 15 min |
| 2026-12-24 | m7_moe | DeepSeekMoE: 2 shared + 6 of 30 routed, bias balancing | 40.6M / 40.6M (15.8M active) | 100M | 1.408 | 1.405 | 69k | 31% | 4.1 GB | 25 min |
| 2026-12-24 | m7_moe_aux | same, classic aux-loss balancing (alpha 0.01) | 40.6M / 40.6M (15.8M active) | 100M | 1.411 | 1.408 | 69k | 31% | 4.1 GB | 25 min |
| 2026-12-24 | m7_moe_none | same, no balancing | 40.6M / 40.6M (15.8M active) | 100M | 1.409 | 1.406 | 41k | 18% | 4.1 GB | 59 min |
| 2026-12-24 | m7_moe_noshared | fine-grained, no shared: 8 of 32 routed | 40.6M / 40.6M (15.8M active) | 100M | 1.406 | 1.404 | 70k | 31% | 4.3 GB | 25 min |
| 2026-12-24 | m7_moe_coarse | coarse: 2 of 8 routed, 512 wide | 40.5M / 40.5M (15.8M active) | 100M | 1.407 | 1.405 | 81k | 36% | 3.2 GB | 21 min |
| 2026-12-24 | m8_mtp1 | MTP: 1 module (predicts 2 ahead), weight 0.3 | 17.8M / 17.8M | 100M | 1.456 | 1.450 | 93k | 50% | 3.0 GB | 19 min |
| 2026-12-24 | m8_mtp1_w01 | MTP: 1 module, weight 0.1 | 17.8M / 17.8M | 100M | 1.456 | 1.450 | 93k | 50% | 3.0 GB | 18 min |
| 2026-12-24 | m8_mtp2 | MTP: 2 modules (2 and 3 ahead), weight 0.3 | 19.9M / 19.9M | 100M | 1.453 | 1.449 | 79k | 50% | 3.7 GB | 22 min |
| 2026-12-24 | m8_moe_mtp1 | MoE + MTP: 1 module, weight 0.3 | 46.2M / 46.2M (17.9M active) | 100M | 1.396 | 1.392 | 58k | 31% | 4.7 GB | 30 min |
| 2026-12-24 | m8_dense_121m | no MTP, 121M tokens = m8_mtp1's compute | 15.8M / 15.8M | 121M | 1.445 | 1.438 | 112k | 50% | 2.6 GB | 19 min |
| 2026-12-24 | big_moe_mtp | final base model: MoE (2 shared + 6 of 30 routed, 176 wide) + MTP depth 1 | 122.5M / 122.5M (44.6M active) | 480M | 1.144 | 1.167 | 27k | 34% | 9.3 GB | 300 min |
| 2026-12-26 | m85_general | general-text model: 110M dense, 32k vocab, web + Wikipedia + textbooks + code + stories | 110.2M / 110.2M | 3000M | 2.745 | 2.733 | 23k | 70% | 6.9 GB | 2156 min |
| 2026-12-26 | m10_lr3e-4 | SFT 10M tokens, loss on replies only, lr 3e-4 | 110.2M / 110.2M | 10M | 1.552 | 1.545 | 23k | 71% | 6.9 GB | 7 min |
| 2026-12-26 | m10_all_lr3e-4 | SFT 10M tokens, loss on ALL tokens (user too), lr 3e-4 | 110.2M / 110.2M | 10M | 1.670 | 1.555 | 23k | 71% | 6.9 GB | 7 min |
| 2026-12-26 | m10_lr1e-3 | SFT 10M tokens, loss on replies only, lr 1e-3 | 110.2M / 110.2M | 10M | 1.561 | 1.557 | 23k | 71% | 6.9 GB | 7 min |
| 2026-12-26 | m10_lr1e-4 | SFT 10M tokens, loss on replies only, lr 1e-4 | 110.2M / 110.2M | 10M | 1.638 | 1.625 | 23k | 71% | 6.9 GB | 7 min |
| 2026-12-26 | m10_lr3e-4_seed2 | SFT 10M tokens, replies only, lr 3e-4, seed 2 (other row order: measures noise) | 110.2M / 110.2M | 10M | 1.569 | 1.545 | 23k | 71% | 6.9 GB | 7 min |
| 2026-12-26 | m10_chat | chat model: SFT 1 epoch (137M tokens), replies only, lr 3e-4 | 110.2M / 110.2M | 137M | 1.281 | 1.254 | 23k | 70% | 6.9 GB | 99 min |
| 2026-12-26 | m11_sl_cai | SL-CAI: m10_chat fine-tuned on its own critiqued revisions, 1 epoch | 110.2M / 110.2M | 1M | 1.014 | 1.388 | 10k | 31% | 6.4 GB | 1 min |
| 2026-12-26 | m11_sl_cai_nocritique | SL-CAI without the critique step (direct revisions), 1 epoch | 110.2M / 110.2M | 1M | 0.852 | 1.365 | 10k | 31% | 6.4 GB | 1 min |
| 2026-12-26 | m11_sl_cai_mix | SL-CAI, paper-style: harmful+personal revisions mixed 1:2 with M10 chat rows, 2 epochs | 110.2M / 110.2M | 0M | 0.848 | 1.308 | 0k | 0% | 6.4 GB | 1 min |
| 2026-12-26 | m11_dpo | DPO on self-judged pairs, beta 0.1, lr 5e-6 (train loss = DPO loss; val loss = M10 chat reply loss) | 110.2M / 110.2M | 3M | 0.635 | 1.356 | 12k | 36% | 7.2 GB | 5 min |
| 2026-12-26 | m11_dpo_lr1e-6 | DPO, lr 1e-6 (train loss = DPO loss; val loss = M10 chat reply loss) | 110.2M / 110.2M | 3M | 0.656 | 1.327 | 12k | 36% | 7.2 GB | 5 min |
| 2026-12-26 | m11_dpo_soft | DPO, soft labels (label smoothing 1 - judge confidence), lr 5e-6 (train loss = DPO loss; val loss = M10 chat reply loss) | 110.2M / 110.2M | 3M | 0.694 | 1.323 | 12k | 36% | 7.2 GB | 5 min |
| 2026-12-26 | m12_grpo | GRPO from m10_chat, levels 1-6, lr 3e-6 (train loss column = final mean reward; val loss = M10 chat reply loss) | 110.2M / 110.2M | 3M | 0.028 | 1.275 | 4k | 12% | 9.3 GB | 13 min |
| 2026-12-26 | m12_grpo_lr1e-5 | GRPO from m10_chat, levels 1-6, lr 1e-5 (train loss column = final mean reward; val loss = M10 chat reply loss) | 110.2M / 110.2M | 3M | 0.060 | 1.293 | 4k | 12% | 9.3 GB | 13 min |
| 2026-12-27 | m12_cold_start | cold start: SFT on 10k script-answered arithmetic problems + equal M10 chat rows, 1 epoch | 110.2M / 110.2M | 0M | 0.878 | 1.284 | 18k | 54% | 6.4 GB | 1 min |
| 2026-12-27 | m12_cold_grpo | GRPO on the cold-start model, levels 1-6, lr 3e-6 (train loss column = final mean reward; val loss = M10 chat reply loss) | 110.2M / 110.2M | 2M | 0.112 | 1.305 | 4k | 11% | 9.3 GB | 8 min |
| 2026-12-27 | m11b_dpo | DPO from m12_cold_grpo on pairs judged by Qwen3-4B, beta 0.1, lr 5e-6 (train loss = DPO loss; val loss = M10 chat reply loss) | 110.2M / 110.2M | 3M | 0.688 | 1.343 | 12k | 35% | 7.2 GB | 5 min |
