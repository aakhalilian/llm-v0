# Milestone 12: GRPO (reinforcement learning with a checkable reward)

**Goal:** DeepSeek-R1's RL method at 110M. The model tries several answers to
generated arithmetic problems, a script checks them, and GRPO makes the
better-than-average answers more likely. Then we're honest about how much a
model this small gains.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-12-grpo-reinforcement-learning-with-verifiable-rewards).

> **One sentence to remember:** RL can only reinforce what the model already
> sometimes does. m10_chat sometimes gets one-digit sums right, and GRPO more
> than doubled that (16% → 37%). It almost never gets two-digit sums right, so
> there was nothing to reinforce, and those stayed near zero. One minute of
> SFT on correct examples did more than 13 minutes of RL, as DeepSeek reported
> for small models.

**Status:** done. 17 new tests (336 in total, all passing).

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/arithmetic.py](../llm/arithmetic.py) | 6 difficulty levels, phrasing templates, `last_number`, `reward` |
| [llm/grpo.py](../llm/grpo.py) | `group_advantages`, `token_log_probs`, `kl_estimate`, `grpo_loss`; the derivation |
| [train_grpo.py](../train_grpo.py) | rollouts → rewards → advantages → clipped loss + KL → AdamW, with held-out checks |
| [scripts/eval_arithmetic.py](../scripts/eval_arithmetic.py) | per level: greedy, sampled and pass@8 accuracy, reply length |
| [scripts/prepare_arithmetic_sft.py](../scripts/prepare_arithmetic_sft.py) | cold-start data: 10k script-answered problems + equal M10 chat rows |
| [scripts/plot_grpo.py](../scripts/plot_grpo.py) | reward and held-out accuracy curves |
| [tests/test_grpo.py](../tests/test_grpo.py) | 17 tests, including a tiny model learning a rewarded token |

---

## 2. The idea

**RL instead of SFT.** SFT copies answers someone wrote. RL lets the model *try*:
it samples answers, a reward scores them, and training makes the high-reward ones
more likely. The model can in principle find answers nobody showed it, but only
among answers it is able to sample.

**The reward is verifiable.** In milestone 11 the reward was the model's own
judgment, mostly a preference for short answers. Here a script checks whether the
**last number** in the reply equals the right answer. It can't be talked round:
the answer is right or it isn't. ("Last number" lets the model show steps first and
still be graded on its conclusion; listing several candidates is graded on the last.)

**GRPO** (Shao et al. 2024, DeepSeekMath; used for DeepSeek-R1):

1. Sample G = 8 answers to the same problem at temperature 1.
2. Score each: r_i ∈ {0, 1}.
3. **Advantage relative to the group:** A_i = (r_i − mean r) / std r. An answer is
   good if it beat its siblings. If all 8 got the same score, all A_i = 0.
4. Loss per answer token, the same A_i for all of answer i's tokens:

   **loss = −(1/G) Σ_i (1/|o_i|) Σ_t [ min(ρ·A_i, clip(ρ, 1−ε, 1+ε)·A_i) − β·KL_t ]**

   ρ = π/π_old is the probability ratio, and KL_t = x − log x − 1 with
   x = π_ref/π (DeepSeekMath's estimator, never negative).

**Why groups?** The classic RLHF algorithm, PPO, estimates "how good was this answer
compared with what we expected" with a **critic**, a second network as big as the
policy. GRPO uses the other answers to the same question as that baseline. There's no
critic to train or store, which is why DeepSeek used it for large models.

**About the ratio:** we do one update per batch of samples, so at that moment
π = π_old and ρ = 1. Its gradient is still ∇log π, which is plain REINFORCE with a
group baseline. Clipping only matters with `--inner-updates > 1`. It's implemented
and tested, but not needed here.

---

## 3. Tokenizer check and the starting point

Numbers split into **single digits** ("1234" → 1 2 3 4), a choice made in M8.5
after DeepSeek and LLaMA. That's good for arithmetic, since the same digit is always
the same token.

**How good is m10_chat at arithmetic?** 100 held-out problems per level (seed 1234),
8 samples each:

| level | greedy | sampled | pass@8 |
|---|---|---|---|
| 1 one digit + one digit | 16% | 8% | **34%** |
| 2 two digits + two digits | 1% | 0% | 1% |
| 3 two digits − two digits | 1% | 1% | 7% |
| 4 three digits + three digits | 0% | 0% | 1% |
| 5 one digit × two digits | 2% | 0% | 2% |
| 6 two digits × two digits | 0% | 0% | 0% |

It answers "What is 7 + 1?" with "add 1 to both sides of the equation… 7 + 1 = 11",
fake algebra copied from smol-smoltalk's maths answers, and never stops within 100
tokens. **pass@8 shows where RL can learn.** Only level 1 has problems where some
samples are right and some wrong. Elsewhere every group is all-wrong, and GRPO gets
no signal.

---

## 4. Tests ([test_grpo.py](../tests/test_grpo.py))

- Problems: correct answers, non-negative subtraction, reproducible by seed.
- `last_number`: "1,234", "-5", "…so 85.", "85 or 86" → 86; the reward is 1 only
  for the right last number.
- Advantages: zero mean and unit std within a group; all-right and all-wrong
  groups get 0.
- KL estimate: 0 when equal, never negative.
- Loss: with ρ = 1 it equals −mean(A); the gradient raises good answers and lowers
  bad ones; clipping zeroes the gradient past 1 + ε; masked tokens don't count.
- **The RL version of "overfit one batch":** a tiny model rewarded for generating
  token 7 goes from P(7) < 0.2 to > 0.9 in 30 GRPO steps.

---

## 5. Pure GRPO from m10_chat

300 steps × 16 problems × 8 answers = 38,400 rollouts, levels 1-6 mixed, up to 64
new tokens, β = 0.04, ε = 0.2, about 2.5 s per step (13 minutes). Plot: `plots/m12_grpo.png`.

| run | level 1 greedy | mean greedy | reply loss |
|---|---|---|---|
| m12_grpo (lr 3e-6) | 16% → **37%** | 3% → 6% | 1.275 |
| m12_grpo_lr1e-5 | 13% → 43%* | 2% → 7%* | 1.293 |

\*train_grpo.py's built-in check (30 per level); the rest is from eval_arithmetic (100 per level).

- **Level 1 more than doubled.** The model learned the *format*: stop and give the
  number ("7 + 1 = 8."). Level-1 replies shrank from 100 tokens to 44.
- **Levels 2-6 didn't move.** Across training, 75-100% of groups were all-wrong, so
  most of the compute taught nothing. The training reward never rose above ~5%.
- The higher learning rate reached the same place with 4x the KL and more drift in
  chat (1.293 vs 1.275). **The gentle run is the better one.**

---

## 6. Cold start: show examples first (as R1 does)

DeepSeek-R1 doesn't start RL from the raw model. It first fine-tunes on a few thousand
well-formatted examples. Our cold start is 10,000 problems with **correct answers
written by script** ("47 + 38 = 85.", "The answer is 85.", …), mixed 1:1 with M10 chat
rows: 486 rows, one epoch, **1 minute**. Then the same GRPO on top (8 min: answers are
short now).

| model | greedy (mean) | sampled | pass@8 | L1 greedy | L1 sampled | L1 pass@8 | reply loss |
|---|---|---|---|---|---|---|---|
| m10_chat | 3% | 2% | 8% | 16% | 8% | 34% | 1.270 |
| m12_grpo (RL only, 13 min) | 6% | 3% | 12% | 37% | 17% | 55% | 1.275 |
| m12_cold_start (SFT only, 1 min) | 12% | 8% | 22% | 59% | 42% | 85% | 1.284 |
| **m12_cold_grpo** (SFT then RL) | **13%** | **11%** | 22% | 59% | **56%** | 76% | 1.305 |

Three findings:

1. **Examples beat RL at this size, by far.** One minute of SFT on correct answers
   (12%) did twice what 13 minutes of GRPO did (6%). The R1 paper reports the same
   for small models: distilling from a stronger teacher beats RL on their own. Our
   "teacher" is a perfect one, the script.
2. **RL on top sharpens; it doesn't add.** GRPO raised **sampled** accuracy (8% → 11%;
   level 1 42% → 56%): the model is right more often on a random try. But pass@8 stayed
   at 22%, and for level 1 it *fell* (85% → 76%). RL concentrated probability on answers
   the model already produced, at the cost of variety. This matches published analyses
   of RL with verifiable rewards: it mostly improves pass@1, not what the model can reach
   with many tries.
3. **The built-in check overstated the gain.** On 30 problems per level it showed
   13% → 18%; the 100-per-level evaluation shows 12% → 13% greedy. Small evaluation
   sets need large differences.

What the models write (greedy):

| problem | m10_chat | m12_grpo | m12_cold_start | m12_cold_grpo |
|---|---|---|---|---|
| What is 7 + 1? | "add 1 to both sides of the equation… 7 + 1 = 11…" | "…So, 7 + 1 = 8." ✓ | "7 + 1 = 8." ✓ | "7 + 1 = 8." ✓ |
| Calculate 71 + 73. | "the formula for the sum of an arithmetic series…" | "71 + 73 = 111" | "71 + 73 = 133" | "71 + 73 = 107" |
| What is 765 + 631? | "…S = a / (1 − r)…" | (arithmetic-series formula) | "1076" | "1076" (right: 1396) |
| Compute 22 x 42. | "the greatest common divisor…" | (GCD again) | "184" | "1242" (right: 924) |

The cold-start models give answers of roughly the right *size*: four digits for
765 + 631, three or four for 22 × 42. They learned the shape of an answer, not how
to carry digits.

---

## 7. Did it break anything?

| model | reply loss | HellaSwag | chat behaviour (eval_chat, 60 held-out prompts) |
|---|---|---|---|
| m10_chat | 1.270 | 29.91% | stops 32% (≤150 tok), median 100 tok |
| m12_grpo | 1.275 | 29.98% | stops 28%, median 76 tok, answers look the same |
| m12_cold_grpo | 1.305 | 30.13% | stops 37%, median 78 tok, answers look the same |

No forgetting, and chatting is intact: "What is the capital of France?" still gets
Paris and a paragraph, not just a number. The KL penalty and the chat rows in the
cold start did their job. Unlike milestone 11, nothing here pushed toward vague or
evasive answers, because the reward only ever fired on arithmetic.

---

## 8. What to take away

1. **GRPO = REINFORCE with the group as baseline**, plus PPO's clipping and a KL
   leash. No critic, no reward model: just samples, a checker and one loss.
2. **A verifiable reward is the honest kind.** It can't be gamed the way a judge can.
   The only "hack" open to the model is the format, and the right format is exactly
   what it learned.
3. **RL reinforces; it doesn't invent.** Where pass@8 was 0, nothing was learned.
   Where it was 34%, accuracy doubled. With a cold start, RL raised pass@1 but not
   pass@8.
4. **For a small model, showing beats trying.** SFT on correct examples was 13x
   cheaper and twice as effective. DeepSeek drew the same conclusion: R1's small
   models were distilled, not trained with RL.
5. **What R1's "aha moments" need is scale.** A 671B model trained with RL discovered
   long step-by-step reasoning. Ours learned to stop rambling and say a number.
   That's the same algorithm at a very different size.

---

## 9. Commands

```
python scripts/eval_arithmetic.py --runs m10_chat                      # baseline, ~3 min
python train_grpo.py --run-name m12_grpo --init-from m10_chat           # 13 min
python scripts/prepare_arithmetic_sft.py                               # 10 s
python scripts/run_experiments.py m12                                  # cold start, 1 min
python train_grpo.py --run-name m12_cold_grpo --init-from m12_cold_start   # 8 min
python scripts/eval_arithmetic.py --runs m10_chat m12_grpo m12_cold_start m12_cold_grpo
python scripts/plot_grpo.py --runs m12_grpo m12_grpo_lr1e-5 m12_cold_grpo
python chat.py --run m12_cold_grpo --prompt "What is 7 + 5?" --prompt "What is the capital of France?"
python -m pytest tests/test_grpo.py -v
```

---

## 10. Things to try

1. **A curriculum:** `--levels 1,2` until level 2 starts getting right answers, then
   add 3, and so on. Fewer no-signal groups should mean more learning per step.
2. **Let it show its work:** add worked carrying steps to the cold-start answers
   ("47 + 38: 7 + 8 = 15, write 5 carry 1; 4 + 3 + 1 = 8; so 85") and see whether GRPO
   can then push levels 2-4 up. This is R1's idea in miniature: reasoning steps make
   hard answers reachable, and RL then reinforces the steps that work.
