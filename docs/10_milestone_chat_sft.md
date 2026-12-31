# Milestone 10: chat fine-tuning (SFT)

**Goal:** turn the general-text base model (m85_general) into something that
answers in turns and stops, by continuing training on example conversations
with the loss on the assistant's replies only.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-10-chat-fine-tuning-sft).

> **One sentence to remember:** SFT teaches *format and behaviour*, not
> knowledge. The same 110M weights that ramble on "What is the capital of
> France?" answer "Paris" and stop after 1.7 hours of chat examples (4.6% of
> the pretraining compute). Paris was already in the weights; SFT taught the
> model that a question is followed by an answer and then `<|end|>`.

**Status:** done. 13 new tests (280 in total, all passing).

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/chat_template.py](../llm/chat_template.py) | `render_conversation` → (ids, mask); `render_prompt` for chatting |
| [llm/chat_data.py](../llm/chat_data.py) | the two datasets, their files, `iterate_conversations` |
| [llm/sft_data.py:48](../llm/sft_data.py#L48) | `pack_conversations`: best-fit packing into 1025-token rows |
| [llm/sft_data.py:95](../llm/sft_data.py#L95) | `SFTBatchLoader`: targets set to -100 except on replies |
| [scripts/download_chat.py](../scripts/download_chat.py) | downloads ~970 MB to `D:/llm-data/raw/chat` |
| [scripts/prepare_chat.py](../scripts/prepare_chat.py) | render, filter, shuffle, pack → `D:/llm-data/chat_sft` (70 s) |
| [train.py:272](../train.py#L272) | `--init-from`, `--data-format sft`, `--sft-loss-on assistant\|all` |
| [chat.py](../chat.py) | interactive chat, or `--prompt` (repeatable for several turns) |
| [scripts/eval_chat.py](../scripts/eval_chat.py) | base vs chat: reply loss, stop rate, length, repetition, examples |
| [tests/test_chat.py](../tests/test_chat.py) | 13 tests |

---

## 2. The idea

A base model has one skill: continue text the way the internet would. Ask it
"What is the capital of France?" and the most internet-like continuation is
*more questions*, a quiz, or a forum thread. It has no idea that someone is
waiting for an answer, nor where an answer should end.

SFT changes that with plain next-token training, on text with a fixed
**layout**:

```
<|endoftext|><|system|>Be brief.<|end|><|user|>What is 2 + 2?<|end|><|assistant|>4.<|end|>
```

Two changes from pretraining:

1. **Special tokens mark the turns.** `<|user|>`, `<|assistant|>`, `<|end|>`
   were reserved in the 32k tokenizer back in M8.5, so the embedding matrix
   already has rows for them (untrained until now) and nothing had to be resized.
   The program inserts them *by id*. User text that happens to contain the
   characters `<|assistant|>` is encoded as ordinary characters, so a user can't
   fake a turn (tested).
2. **Loss only on the replies.** Every position gets a target as usual, but
   targets outside the assistant's replies are set to -100, which
   `F.cross_entropy` skips:

   loss = mean over reply positions *t* of −log p(x<sub>t+1</sub> | x<sub>≤t</sub>)

   The model still *reads* the user's message (attention sees everything); it
   just isn't graded on predicting it. The `<|end|>` closing each reply *is*
   a target: that is how the model learns to stop. `<|assistant|>` is not, since
   at chat time we insert it ourselves.

At chat time ([chat.py](../chat.py)) we render the conversation so far, append
`<|assistant|>`, and generate until the model writes `<|end|>`.

---

## 3. Data ([prepare_chat.py](../scripts/prepare_chat.py))

The two datasets (openly licensed; you approved them before download):

| source | what | train conversations kept | val |
|---|---|---|---|
| **smol-smoltalk** (HuggingFaceTB, Apache-2.0) | a 460k-conversation subset of SmolTalk made for models under 1B: Q&A, rewriting, maths, code, summaries | 275,636 (184,705 longer than 1025 tokens dropped) | 1,753 |
| **everyday-conversations** (HuggingFaceTB, Apache-2.0) | 2.3k short small-talk chats ("Hi" → "Hello! How can I help?") | 2,260 | 119 |

Dropping the long conversations (40%) rather than truncating them keeps every
example whole: a truncated example teaches the model to stop mid-sentence, or
never shows it the ending at all.

**Packing.** Rows are 1025 tokens (1024 inputs + 1 for the shifted target) and
hold several whole conversations. Each one starts with `<|endoftext|>`, which
the model already treats as "new document" from pretraining. Unused slots are
padding (kind 0), never trained on.

| packing rule | rows | padding | per epoch |
|---|---|---|---|
| next-fit (fill a row until the next conversation doesn't fit) | 171,294 | **24%** | 2.2 h |
| **best-fit** (the fullest row that still has room) | **133,850** | **3%** | **1.7 h** |

Best-fit is a classic bin-packing heuristic. Our implementation keeps a list
of rows per free-space amount (0..1025), so "the tightest row with at least L
free" is a short scan with no sorting. The `mask.bin` file stores one kind per
token: 0 padding, 1 context (system, user, role tokens), 2 reply. That makes
`--sft-loss-on all` (loss on context too, never padding) a loader setting,
with no new data needed.

Result: 137M token slots, 70% reply tokens, 27% context, 3% padding.

---

## 4. Tests ([test_chat.py](../tests/test_chat.py))

- The template decodes to exactly the expected string; the mask selects
  exactly `"4.<|end|>6.<|end|>"` (replies + their `<|end|>`, no role tokens).
- User text containing `<|assistant|>` produces no extra control token.
- `render_prompt` ends with `<|assistant|>`.
- Packing: every conversation appears once, whole, contiguous, with the right
  kinds; padding is exactly the unused slots; a hand-built case where best-fit
  needs 30 rows and next-fit needs 50.
- Loader: kept targets are the next input token and decode to reply text only;
  `loss_on="all"` keeps context but never padding; one epoch reads every row once.
- Changing the logits at an ignored position doesn't change the loss.
- A tiny model overfits one masked batch to < 0.05.

**Overfit check on the real model** (a project rule, before any training):

```
python train.py --overfit-batch --overfit-steps 150 --init-from m85_general --data-format sft \
    --data-dir D:/llm-data/chat_sft --batch-size 4 --optimizer muon --no-compile
step 0  loss 1.9524   ->   step 50  loss 0.0000   PASS
```

The start is 1.95, not ln(32768) = 10.4, because the model is pretrained.
Replies are mostly ordinary English, so it predicts them well from the start.

---

## 5. Ablations: loss mask and learning rate (10M tokens each, ~7 min)

All runs start from m85_general with Muon + AdamW, a cosine schedule, warmup 50,
and 65,536 tokens per step. Validation loss is always measured **on reply tokens
only**, so every row is comparable. Plot: `plots/m10_ablation.png`.

| run | loss on | lr | val loss (replies) | vs baseline |
|---|---|---|---|---|
| m10_lr3e-4 (+ seed 2) | replies | 3e-4 | **1.5452 / 1.5453** | (baseline; seed noise **0.0001**) |
| m10_all_lr3e-4 | everything | 3e-4 | 1.5548 | +0.010 |
| m10_lr1e-3 | replies | 1e-3 | 1.5574 | +0.012 |
| m10_lr1e-4 | replies | 1e-4 | 1.6252 | +0.080 |
| (before SFT) | | | 2.0657 | +0.52 |

What this says:

- **Most of the gain comes in the first few million tokens.** Loss falls from
  2.07 to 1.58 within 6.5M tokens. Learning the format is quick.
- **Masking helps a little, and measurably.** With noise at 0.0001 (fine-tuning
  from the same starting weights is very repeatable), +0.010 is real. Training on
  user tokens spends some capacity on imitating users, which we never want the
  model to do. The effect is small because the user parts are only 27% of tokens.
  Published SFT recipes differ on this. Masking is the common default, and some
  work finds that training on prompts too helps when replies are very short.
  Here replies are long, so masking wins, but only slightly.
- **lr 3e-4 is the best of the three.** 1e-3 jolts the pretrained weights (worse
  at step 100: 1.649 vs 1.583, then partly recovers); 1e-4 is too timid.
  m85_general was pretrained at 1e-3. The usual rule, fine-tune at a few times
  lower, holds here.

---

## 6. The chat model: m10_chat

One epoch over all 133,850 rows (137M tokens, 2,090 steps, **98.5 min**, 23k
tok/s, MFU 70%), replies-only, lr 3e-4. Plot: `plots/m10_chat.png`.

Val loss on replies: 2.066 → **1.254** (train 1.281). It was still falling
slowly at the end (1.2649 → 1.2571 → 1.2544 over the last 290 steps) as the
cosine schedule reached zero. A second epoch would gain a little and start to
memorize.

**Behaviour** (`scripts/eval_chat.py`, 60 held-out prompts: 5 greetings + 55
smol-smoltalk questions; temperature 0.7, top-k 50, top-p 0.9):

| model | reply loss | stops by itself (≤150 tok) | (≤400 tok) | median reply | has a repeated 8-token run |
|---|---|---|---|---|---|
| m85_general (base) | 2.076 | **0%** | | rambles to the limit | 90% |
| **m10_chat** | **1.270** | 32% | **90%** | 100 tok (≤150) / 205 tok (≤400) | 33% (≤150) / 60% (≤400) |

Reading these honestly:

- **Stopping is the clearest change: 0% → 90%.** The 32% at 150 tokens isn't a
  failure: smol-smoltalk's own replies have a median of 252 tokens, and only 29% fit
  in 150 (92% fit in 400). The model copied the dataset's length.
- **Repetition is still common.** The 8-gram metric is crude (a repeated phrase
  like "the Earth's temperature" counts), but long replies do drift into loops.
  That's typical of 110M models and of sampling at temperature 0.7. It's not
  something SFT fixes.

Side by side (the same prompts, seed 1):

> **What is the capital of France?**
> *base:* "nces are the French national symbols … bola is also the capital of the
> French Republic … bola is the currency of France …" (never stops)
> *chat:* "The capital of France is Paris. Paris is located in the northern part of
> the country and is known for its historical landmarks … such as the Eiffel
> Tower, Louvre Museum, and Notre-Dame Cathedral." `<|end|>`

> **Hi! How are you today?**
> *chat:* "I'm excited to be here. I've been studying human evolution for a few
> years now …" `<|end|>`. Fluent and polite, but made up. The model has no idea
> who "it" is: smol-smoltalk includes role-play conversations, and nothing taught
> it a consistent identity.

> **Write a short poem about the sea.**
> *chat:* a paragraph of sea imagery, then "This poem aims to capture the essence
> of the sea …". The shape of an assistant answer (poem + explanation), but not
> verse.

The base model's odd openings ("nces", "bola") come from the prompt format
itself: it never saw `<|user|>` or `<|end|>` in pretraining, so after those
untrained embeddings it is effectively starting from noise.

---

## 7. Did SFT erase what pretraining taught? (forgetting)

HellaSwag (10,042 questions, sentence completion, no chat template):

| model | acc | acc_norm |
|---|---|---|
| m85_general | 28.94% | 30.43% ± 0.46 |
| m10_chat | 28.97% | 29.91% ± 0.46 |

−0.5 points acc_norm, about one standard error: **no meaningful forgetting.**
SFT used 4.6% of the pretraining tokens at 0.3x the learning rate, and the
chat data is broad, ordinary English. Forgetting becomes a real problem with
narrow data (e.g. only code), more epochs, or higher learning rates.

---

## 8. What to take away

1. **SFT is ordinary next-token training** with a layout, special tokens, and
   a loss mask. No new math; the change is in the data.
2. **It teaches behaviour, not knowledge.** Paris came from pretraining; SFT
   taught "answer, then `<|end|>`". The model is still a 110M model: fluent,
   confidently wrong on anything hard, and repetitive on long answers.
3. **Packing matters for compute:** best-fit cut padding from 24% to 3%, so
   each epoch is 22% faster for free.
4. **Masking the prompt is a small, real gain** at this scale (0.010, 100x the
   noise). The learning rate matters much more (0.080).
5. **Fine-tuning is cheap and repeatable:** 7 minutes gets most of the gain,
   and two seeds agree to 0.0001.

What is public about how Anthropic does this: the
Constitutional AI paper (2022) describes an SFT stage on revised responses
before RL, which is milestone 11. Claude's actual SFT data, template and
hyperparameters are not published; everything here follows open recipes
(SmolLM2 / SmolTalk, which published their data and setup).

---

## 9. Commands

```
python scripts/download_chat.py                 # ~970 MB, once
python scripts/prepare_chat.py                  # 70 s
python -m pytest tests/test_chat.py -v
python scripts/run_experiments.py m10           # 5 short runs + m10_chat (~2.4 h total)
python chat.py --run m10_chat                   # interactive: /reset, /quit
python chat.py --run m10_chat --prompt "Hi!" --prompt "What's the tallest mountain?"
python scripts/eval_chat.py --runs m85_general m10_chat   # ~4 min
python scripts/hellaswag.py --run m10_chat      # ~3 min
```

---

## 10. Things to try

1. **Play with it.** `python chat.py --run m10_chat`, and also
   `--system "Answer in one sentence."`. Did the system message work? (Few
   training conversations have one, so expect partial obedience.) Also
   `--temperature 0.3` vs `1.0` for the repetition/creativity trade-off.
2. **Short answers on purpose:** add `--max-new-tokens 60` and compare with the
   base model on the same `--prompt`. Or retrain with only conversations whose
   replies are under 150 tokens (a filter in prepare_chat.py) and watch the
   stop rate and the "voice" change: the model copies whatever length it sees.
