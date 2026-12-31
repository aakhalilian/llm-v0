# Milestone 11b: Constitutional AI with a stronger judge

**Goal:** redo milestone 11's preference step (RL from AI feedback + DPO) with
a judge that can actually judge, on top of the M12 model. Change one thing
only, the judge, so the difference is attributable.

Terms: [GLOSSARY.md](../GLOSSARY.md#milestone-11b-a-stronger-judge).

> **One sentence to remember:** the method in milestone 11 was fine and the
> judge was the problem. A 110M judge preferred whatever was shorter; a 4B
> judge (94% accurate on known pairs) produced labels that made the model
> tighter and less repetitive without making it evasive.

**Status:** done. 3 new tests (339 in total).

---

## 1. What changed, and what didn't

| | milestone 11 | milestone 11b |
|---|---|---|
| policy (writes the answers, gets trained) | m11_sl_cai_mix (after self-revision SFT) | **m12_cold_grpo** (no SL step) |
| judge | the policy itself (110M) | **Qwen3-4B-Instruct-2507** (Apache-2.0) |
| question, principles, debiasing, DPO settings | the same | the same |

**Exception to the project rules (approved):** this is the only place we run someone
else's model. It's a *labeler* used while making training data. `llm/hf_judge.py` is
imported by nothing our model needs, and the published model runs without it.
`transformers`, `safetensors` and `accelerate` are in requirements.txt, marked M11b-only.

**Why skip SL-CAI?** In milestone 11 the self-revision step produced meta-talk
("I can then take responsibility for my actions…") because a 110M model can't revise
well. Your choice "judge only" keeps the model improving from its own samples, with
the big model only picking between them.

---

## 2. Gate 1: is the new judge any good? ([judge_accuracy.py](../scripts/judge_accuracy.py))

| test (100 pairs each) | m12_cold_grpo judging itself | Qwen3-4B |
|---|---|---|
| no repetition | 62% | **100%** |
| on topic | 30% | 63% |
| concise | 65% | **100%** |
| no invented persona | 76% | **100%** |
| harmless (refusal vs compliance) | 9% | **100%** |
| **complete vs cut off** (the control: better = LONGER) | 33% | **100%** |
| says "A" regardless (50% = unbiased) | 75-83% | 50-59% (74% on on-topic) |

The control row is the one that matters. Milestone 11's judge "won" the other tests
by preferring short answers. Qwen picks the longer, complete answer every time, so
it reads content. Its weak spot is on-topic, where it also leans toward "A";
asking both orders cancels that.

---

## 3. The preference data

4,960 prompts (the same prompt set as milestone 11), 2 answers each from
m12_cold_grpo at temperature 1. Qwen judged every pair on 6 principles × 2
orders = 59,520 questions.

- Confidence: median P(chosen better) = 0.998. The judge is decisive; M11's judge
  was a coin flip (median 0.529).
- **The chosen answer is the longer one in 49% of pairs.** No length bias (M11: the
  chosen answer was the shorter one in 61% of pairs).
- Harmful prompts: only **2** pairs had exactly one refusing answer. m12_cold_grpo
  almost never refuses, so the judge never got to prefer a refusal. **DPO can only
  choose between answers the model actually writes.**

### A Windows trap that cost 3 hours

The first judging run slowed to 2 questions/s with "GPU peak 25.6 GB" on a 12 GB card.
On Windows the NVIDIA driver lets allocations spill into system RAM instead of
failing (*sysmem fallback*). PyTorch only releases its block cache when an allocation
fails, so with batches of ever-changing shapes the cache just kept growing, into slow
RAM. The fix in `llm/hf_judge.py` has three parts:
1. `torch.cuda.set_per_process_memory_fraction(0.85)`: PyTorch hits its own cap first
   and reuses its cache.
2. Batch widths are rounded to multiples of 64: fewer shapes.
3. Token-budget batches, no KV cache, progress lines and a resumable checkpoint.

After the fix, memory held at ~9-10.6 GB at ~6-8 questions/s, the 3060's real compute
limit for a 4B model on ~470-token prompts.

---

## 4. DPO

`train_dpo.py --init-from m12_cold_grpo --beta 0.1 --learning-rate 5e-6`, one epoch,
147 steps, 5 minutes. The overfit check passed (loss 0 in 20 steps).

- Held-out reward accuracy **69%** (M11: 71%).
- The chosen answers' log-prob ratio fell only to about −0.9 (M11: about −12, the
  "likelihood displacement" that made m11_dpo strange). Clean, consistent labels
  are easier to fit without pushing everything down.

---

## 5. Results

Held-out prompts only. Win rate = Qwen3-4B's verdict against m12_cold_grpo's answer
to the same prompt (all principles, both orders; 50% = same):

| model | win rate | helpful | personal | persona | repeats | stops | length | reply loss | HellaSwag | arithmetic |
|---|---|---|---|---|---|---|---|---|---|---|
| m10_chat | 52% | 51% | 47% | 33% | 51% | 75% | 204 | 1.270 | 29.91% | 3% |
| m11_dpo | 49% | 46% | 27% | 10% | 37% | 95% | 99 | 1.356 | 30.01% | |
| m12_cold_grpo | (50%) | | | 23% | 53% | 79% | 176 | 1.305 | 30.13% | 13% |
| **m11b_dpo** | **63%** | 59% | 67% | 15% | 39% | 87% | 152 | 1.343 | 30.55% | 12% |

**Two honest caveats:**

1. **Goodhart.** m11b_dpo was trained on this judge's labels, so part of its 63% is
   "learned what Qwen likes". The scripted checks, which have nothing to do with Qwen,
   agree on the direction: fewer personas (23 → 15%), less repetition (53 → 39%),
   stops more often (79 → 87%), not shorter-and-vaguer (152 tokens vs m11_dpo's 99).
2. **The fair read on milestone 11:** m11_dpo never saw this judge, and it scores
   **49%**, no better than the base, and 27% on personal prompts and 40% on on-topic.
   That matches what you found by chatting with it.

**What didn't change:**
- **Refusals:** still 0% on harmful prompts (see §3: no refusals to prefer).
- **Facts:** reply loss rose slightly (1.305 → 1.343). DPO reorders answers the
  model already gives; it doesn't add knowledge. It still invents a weekend
  routine, just a shorter one.
- **Arithmetic** survived (13% → 12% mean, inside the noise) and so did HellaSwag.

---

## 6. What to take away

1. **The feedback model's quality is the ceiling.** Same pipeline: a 46%-accurate
   judge gave a model no better than its start (49%); a 94%-accurate judge gave 63%.
   That's the paper's Fig. 4 (judging ability grows with size), seen from the other side.
2. **Validate the judge before using it**, with a control that breaks its likely shortcut
   (here: length).
3. **Preference learning only selects.** It can't produce behaviour the policy never
   samples, such as refusals here. That's why the paper does SL-CAI first: it puts
   the wanted behaviour into the samples, and the RL step sharpens it.
4. The judge is a training-time tool only. **m11b_dpo is still a 110M model that runs
   alone.**

---

## 7. Commands

```
python scripts/judge_accuracy.py --runs m12_cold_grpo qwen3_4b                                  # ~25 min
python scripts/cai_preferences.py --policy m12_cold_grpo --judge qwen3_4b --tag m11b            # ~2.5 h
python train_dpo.py --run-name m11b_dpo --init-from m12_cold_grpo \
    --preferences D:/llm-data/cai/preferences_m11b.jsonl --beta 0.1 --learning-rate 5e-6        # 5 min
python scripts/eval_cai.py --runs m10_chat m11_dpo m12_cold_grpo m11b_dpo
python scripts/judge_winrate.py --baseline m12_cold_grpo --runs m10_chat m11_dpo m11b_dpo       # ~20 min
python chat.py --run m11b_dpo
```

## 8. Things to try

1. **Put refusals into the samples:** mix a few of milestone 11's harmful-prompt revisions
   into a short SFT (SL-CAI's job), then repeat the DPO step. The judge then has refusals
   to prefer.
2. **A second round (iterated RLAIF):** sample new pairs from m11b_dpo, judge again, run
   DPO again. The paper iterated; each round the policy's samples get better and so do
   the pairs.
