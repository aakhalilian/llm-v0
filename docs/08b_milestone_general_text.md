# Milestone 8.5: a general-text model (web, Wikipedia, textbooks, code)

**Goal:** train a GPT-2-small-sized model on real, varied text instead of
children's stories, so it knows a little about the world. This milestone wasn't
in the original plan. It builds the data pipeline that milestone 13 will reuse
at full scale, and gives milestones 10-12 (chat, Constitutional AI, GRPO) a base
model that knows general English.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-85-a-general-text-model).

> **One sentence to remember:** what a model knows is bounded by what it read.
> TinyStories made the model fluent about a tiny world. To know about
> photosynthesis, Python or the French Revolution, it has to read about them,
> and that needs a new tokenizer, a new data pipeline, and ~35 hours of GPU.

**Status:** done. The 3.0B-token run `m85_general` finished on 2026-12-26
with validation loss 2.733 and **HellaSwag 30.4%**, slightly above GPT-2
small. Results are in §9.

---

## 1. Where everything lives

| file | what it does |
|---|---|
| [llm/data_mix.py](../llm/data_mix.py) | the 5 sources: repo, files, license, token budget, how to read and filter them |
| [scripts/download_mix.py](../scripts/download_mix.py) | downloads just the files we use (~11 GB) to `D:/llm-data/raw/` |
| [llm/tokenizer.py:65](../llm/tokenizer.py#L65) | `MIX_SPLIT_PATTERN`: GPT-4-style pre-tokenization with single digits |
| [llm/bpe_trainer.py:112](../llm/bpe_trainer.py#L112) | the BPE trainer now finds the top pair with a heap (lazy deletion) |
| [scripts/train_tokenizer_mix.py](../scripts/train_tokenizer_mix.py) | 32k tokenizer from a 300 MB sample of the mix |
| [scripts/prepare_mix.py](../scripts/prepare_mix.py) | tokenizes every source into one `train.bin` + `val.bin`, records per-source ranges |
| [llm/data.py:78](../llm/data.py#L78) | `BatchLoader(sampling="epoch")`: every window once per pass; `state_dict` for resuming |
| [train.py:426](../train.py#L426) | gradient accumulation; `--resume` ([train.py:250](../train.py#L250)); `--save-resume` |
| [scripts/hellaswag.py](../scripts/hellaswag.py) | HellaSwag accuracy, a yardstick that doesn't depend on the tokenizer |
| [scripts/eval_sources.py](../scripts/eval_sources.py) | validation loss and bits per character, per source |
| [scripts/run_experiments.py:198](../scripts/run_experiments.py#L198) | set `m85`: the run's exact flags |
| [tests/test_tokenizer_mix.py](../tests/test_tokenizer_mix.py), [tests/test_data_mix.py](../tests/test_data_mix.py) | 17 new tests |

---

## 2. The idea

### 2.1 Why TinyStories hit a wall

TinyStories (Eldan & Li, 2023) is a clever trick: it limits the *world* the
text describes (a 3-year-old's vocabulary) so that a tiny model can master it.
The big model from milestone 8 writes fluent stories, but ask it about
anything outside that world and it has nothing. It never saw the word
"photosynthesis", and its 4,096-token vocabulary can't even spell it
efficiently.

### 2.2 What changes

Four things, each explained below:

1. **Data:** 3.0B tokens from five openly licensed sources instead of 0.5B of
   stories (§3).
2. **Tokenizer:** 32,768 tokens learned from that mix, with a pre-tokenizer
   that handles code and numbers (§4).
3. **Loading:** every token read exactly once, in shuffled order (§5).
4. **Training:** a 110M model (GPT-2 small's size), bigger batches through
   gradient accumulation, and checkpoints that survive a reboot (§6).

And one new way to measure: HellaSwag, because the old validation loss can't
compare models that use different tokenizers (§7).

### 2.3 What to expect (honest, before running)

- **Knowledge:** small. Research on knowledge capacity (Allen-Zhu & Li,
  "Physics of Language Models 3.3", 2024) estimates about 2 bits of facts per
  parameter, and only after each fact has been seen many times. 110M parameters
  read 3B tokens *once*. The model will know very common facts and invent the
  rest, fluently.
- **Writing:** fluent general English in an encyclopedia/textbook style, Python
  that looks like Python and rarely runs, and stories slightly worse than the
  TinyStories specialist (its capacity is now shared with everything else).
- **Loss:** much higher than 1.17. That's not a regression: harder text and a
  different tokenizer make the numbers incomparable. My guess for the mixed
  validation loss is 2.7–3.1.
- **HellaSwag:** random is 25%, GPT-2 small (2019, ~10B tokens) gets ~29.5%.
  My guess is 28–31%.

---

## 3. The data

### 3.1 The sources ([data_mix.py:80](../llm/data_mix.py#L80))

| source | what | license | train tokens | share |
|---|---|---|---|---|
| FineWeb-Edu (10B sample) | web pages a classifier rated as educational | ODC-By 1.0 | 1,900M | 63% |
| Wikipedia (2023-11-01, English) | encyclopedia articles | CC BY-SA 3.0 / GFDL | 450M | 15% |
| Cosmopedia v2 (SmolLM corpus) | synthetic textbooks and stories written by an LLM | ODC-By 1.0 | 300M | 10% |
| codeparrot-clean | Python files from GitHub, **permissive licenses only** | per file | 150M | 5% |
| TinyStories (cleaned) | the old data, so it can still tell a story | CDLA-Sharing 1.0 | 200M | 7% |

- **Only the files we need are downloaded:** 3 of FineWeb-Edu's 14 files, 5 of
  Wikipedia's 41, 2 of Cosmopedia's 104 and 2 of codeparrot's 54. That's 11 GB
  at about 30 MB/s, roughly 6 minutes.
- **The data lives on D:** because C: had 24 GB free. The location can be
  changed with `LLM_DATA_DIR`.
- **Code filter ([data_mix.py:69](../llm/data_mix.py#L69)):** we checked the
  license column of the first code file. By characters it is Apache-2.0 23%,
  GPL-3.0 18%, MIT 16%, BSD-3 16%, GPL-2.0 12%, AGPL 8%, and smaller others. We
  keep MIT, Apache, BSD, ISC, CC0 and Unlicense (about 57%), and drop copyleft
  licenses and files marked autogenerated.
- **Why the first Wikipedia files:** the dump is split by article id, and the
  lowest ids are the oldest articles, mostly major topics ("Anarchism",
  "Abbot", ...).

### 3.2 Turning it into token files ([prepare_mix.py:97](../scripts/prepare_mix.py#L97))

For each source, in order:

1. Read documents from its files a few thousand rows at a time (`pyarrow`
   reads only the `text` column of the parquet files).
2. Group them into ~2 MB batches and send them to 18 worker processes, which
   encode each batch with our tokenizer and append `<|endoftext|>` after every
   document.
3. Split the results at document boundaries
   ([line 112](../scripts/prepare_mix.py#L112)). The first documents fill the
   source's validation budget (0.4% of its training budget), and the next ones
   fill its training budget. Then reading stops: we never tokenize more than we
   use.
4. Everything goes into **one** `train.bin` and **one** `val.bin`. `meta.json`
   records where each source starts and ends in both files.

Real numbers from the run (8.1 minutes in total, about 7M tokens/s):

| source | train tokens | documents | chars/token | time |
|---|---|---|---|---|
| fineweb_edu | 1,900.0M | 1,801,477 | 4.50 | 212 s |
| wikipedia | 450.0M | 452,564 | 3.93 | 111 s |
| cosmopedia | 300.0M | 418,023 | 5.22 | 71 s |
| code | 150.0M | 53,536 | 3.56 | 49 s |
| tinystories | 200.0M | 939,071 | 4.22 | 44 s |
| **total** | **3,000M (6.0 GB)** | | | 8.1 min |

Validation: 12.0M tokens, in the same proportions, so the mixed validation loss
weights the sources the way training does.

**Why one file is enough for mixing:** the loader reads windows from random
places in the whole file. A source with 15% of the tokens therefore supplies
15% of the windows. No interleaving is needed.

**Verification ([line 148](../scripts/prepare_mix.py#L148)):** the script
checks that the file sizes match meta.json, that every id is below 32,768, and
that every source range starts right after an EOT. It then prints the start of
each range so you can read it. Wikipedia's validation text begins with
"Anarchism is a political philosophy…", and the code range begins with
`from __future__ import print_function`.

---

## 4. The tokenizer

### 4.1 Why 32,768 tokens

A bigger vocabulary compresses better: more text fits in each 1024-token
window, and each document takes fewer steps. The cost is the embedding table.
Every token adds a row of 768 numbers, so 32,768 × 768 = **25.2M parameters**,
23% of the model. (With tied weights that one table is also the output layer.)
GPT-2 uses 50,257 tokens at the same width. 32k is a common middle ground for
a model this size, and it fits in uint16 on disk (maximum 65,536).

### 4.2 The pre-tokenizer: GPT-4's pattern with single digits ([tokenizer.py:65](../llm/tokenizer.py#L65))

Before BPE, text is cut into chunks, and merges never cross a chunk boundary.
We start from GPT-4's published pattern (tiktoken's `cl100k_base`) and change
one thing:

```
'(?i:[sdmt]|ll|ve|re)        contractions, also "DON'T"
[^\r\n\p{L}\p{N}]?+\p{L}+    a word, with ONE optional leading non-letter
\p{N}                        ONE digit per chunk    <- the change (GPT-4: up to 3)
 ?[^\s\p{L}\p{N}]++[\r\n]*   punctuation, with the line breaks after it
\s*[\r\n]                    line breaks
\s+(?!\S) | \s+              other whitespace
```

**Why single digits:** DeepSeek LLM (and LLaMA) split numbers into individual
digits. Then "1234" is always `1 2 3 4`, never an arbitrary split like
`12 34` or `123 4` that depends on which digit pairs happened to be common.
Place value becomes consistent, which matters for milestone 12's arithmetic.

What it does to real text (output of the trained tokenizer):

```
"The year 1889 had 365 days"     -> The | year | ␣ | 1 | 8 | 8 | 9 | had | ␣ | 3 | 6 | 5 | days
"def add(a, b):\n    return a + b\n"
                                 -> def | add | (a | , | b | ):\n | ␣␣␣ | return | a | + | b | \n
```

(Here `␣` marks a token that is only a space.) The space before a number becomes
its own token, because the digit rule takes no leading space. That costs one
token per number. The 4-space indent becomes a 3-space token plus " return",
exactly like the space before an ordinary word.

### 4.3 Training it fast: a heap with lazy deletion ([bpe_trainer.py:112](../llm/bpe_trainer.py#L112))

Milestone 1's trainer found the most frequent pair with `max(pair_counts)`,
which scans every distinct pair, once per merge. TinyStories has about 100k
distinct pairs, so that was fine. The mix's 300 MB sample has
**782,251 distinct chunks** and millions of pairs. 32,507 merges × millions of
pairs would take hours of Python.

**The fix is a heap.** It always holds the largest count on top (Python's
`heapq` keeps the smallest, so we store negative counts). When a merge changes
a pair's count, we push a *new* entry and leave the old one where it is
([line 163](../llm/bpe_trainer.py#L163)). When an entry reaches the top, we
check it against the current count ([line 122](../llm/bpe_trainer.py#L122)).
If they differ, the entry is stale, and we throw it away and look again. This
is called *lazy deletion*: removing an entry from the middle of a heap is
expensive, while ignoring it later is free.

**The tie rule is unchanged.** On equal counts, the pair with larger ids wins,
encoded as `(-count, (-a, -b))`. A test trains with the heap and with a
brute-force recount-everything trainer and checks the merges are identical, in
the same order, for both split patterns.

**Result:** 61M chunks pre-tokenized in 26 s, 32,507 merges in about 70 s,
**97 s in total**.

### 4.4 Compression: ours vs GPT-2

Characters per token on 300 documents of each source (higher is better):

| source | ours (32k) | GPT-2 (50k) | milestone 1 (4k) |
|---|---|---|---|
| fineweb_edu | 4.41 | 4.56 | 2.69 |
| wikipedia | 4.25 | 4.49 | 2.52 |
| cosmopedia | 5.19 | 5.06 | 2.84 |
| code | **3.60** | 2.26 | 1.57 |
| tinystories | 4.32 | 4.12 | 3.98 |

- **Within 3–5% of GPT-2 on prose,** with 35% fewer tokens. Part of the gap is
  the single-digit rule, which makes numbers cost more.
- **59% better on code,** because we learned indentation and Python tokens and
  GPT-2's training text had little code.
- **Milestone 1's tokenizer would make every web page 64% longer**
  (4.41 / 2.69).

---

## 5. Reading every token once ([data.py:78](../llm/data.py#L78))

Milestones 3–8 picked each window at a uniformly random position. That samples
*with replacement*. Draw N windows from N possible ones, and the chance that a
given window is never picked is

```
(1 - 1/N)^N  ->  1/e ≈ 36.8%
```

So "one epoch" of random batches skips about 37% of the data and reads some of
it two or three times. With 0.5B tokens of TinyStories and runs of about one
pass, this didn't matter much. Here, every token is new information, so wasting
a third of it would hurt.

**`sampling="epoch"`:**
1. Cut `train.bin` into non-overlapping 1024-token windows: 2,929,701 of them.
2. Shuffle their order. The shuffle depends only on (seed, epoch), so a
   resumed run can rebuild it from those two numbers instead of saving 3M
   indices.
3. Serve windows in that order. At the end, reshuffle for the next epoch.

The run takes 45,776 steps × 64 windows = 2,929,664 windows: **every token read
exactly once** (1.00 epochs), with 37 windows left over. The default stays
`"random"`, so every earlier run is reproducible.

---

## 6. Training changes

### 6.1 The model

| | value | why |
|---|---|---|
| width / layers / heads | 768 / 12 / 12 (head dim 64) | GPT-2 small's shape |
| vocab / context | 32,768 / 1024 | §4; real documents are long |
| recipe | RoPE, RMSNorm, SwiGLU (hidden 2048), QK-norm, tied weights, warmup + cosine, Muon | every M4–M5 winner |
| MoE / MTP / MLA | no | see below |

**Parameters: 110.2M.** Each block has attention 4 × 768² = 2.36M and SwiGLU
3 × 768 × 2048 = 4.72M, so 7.08M per block and **84.9M** for 12 blocks; those
are exactly the matrices Muon trains. The embedding adds 25.2M, trained by
AdamW together with the norm weights. GPT-2 small has the same 85M outside its
embedding; its total is 124M because its vocabulary is bigger and it has a
learned position table.

**Why dense, with no MoE and no MTP:** milestones 7 and 8 found both help *per
token*, but here the limit is GPU time, not data.
- **MoE:** at this size it runs **30% slower** (12k vs 18k tok/s, measured
  with `benchmark_speed.py --variants m85_dense m85_moe`) and needs 9.2 GB.
- **MTP:** costs 21% more compute per token, and milestone 8 showed that
  compute spent on more tokens gains twice as much.
- **MLA:** tied on quality in milestone 6. Its benefit is a smaller cache at
  inference.

**FLOPs:** 775M per training token. That's 6 × 110M for the matrix multiplies
(including the output layer) plus 12 × layers × context × width = 113M for
attention.

### 6.2 Gradient accumulation ([train.py:426](../train.py#L426))

A batch of 16 windows × 1024 tokens needs 10.6 GB. That's too close to 12 GB
once evaluation and sampling also need memory. 8 windows need 6.4 GB. But a
110M model trains better with bigger batches. GPT-2 small used 0.5M tokens per
step; we use 65,536.

The fix: run 8 forward/backward passes of 8 windows, then **one** optimizer
step. `backward()` *adds* into each parameter's `.grad`, so after 8 passes
`.grad` holds the sum of 8 gradients. Divide each loss by 8 first, and the sum
becomes the gradient of the average loss:

```
∇ (1/8 Σ L_i) = 1/8 Σ ∇L_i       (the gradient of an average is the average of gradients)
```

That's the same as one batch of 64 windows, at the memory cost of 8. A bonus
on this GPU: Muon's Newton-Schulz step now runs once per 65k tokens instead of
once per 8k. Measured speed rose from 18k tok/s (benchmark, one batch per
step) to **24k tok/s** in the real run.

### 6.3 Surviving a reboot: `--save-resume` and `--resume`

`model.pt` holds the weights, but restarting from weights alone would lose
three things:
- **Optimizer state:** AdamW's moving averages and Muon's momentum. Without
  them the first steps after a restart are wrong.
- **The data position:** we'd re-read the same windows.
- **The learning-rate schedule's position.**

At every evaluation, `--save-resume` also writes `resume.pt` with the optimizer
states, the loader's `state_dict` (seed, epoch, position) and the step
([train.py:144](../train.py#L144)). It writes to a temporary name and then
renames, so a crash during the write can't destroy the previous copy.

`python train.py --run-name m85_general --resume`:
- reloads the run's own saved configs and ignores the command line;
- restores everything;
- removes log rows written after that checkpoint (they will be redone);
- continues from the next step.

**Tested for real:** we killed a small run after step 200 and resumed it. Its
validation losses at steps 250 and 300 were 6.8696 and 6.8328, the same to the
last digit as an uninterrupted run with the same settings.

---

## 7. Measuring a general model

### 7.1 Why the old validation loss stops working

The loss is measured *per token*. A 32k tokenizer packs more characters into
each token than a 4k one, so each prediction is harder. The loss per token
goes up even if the model understands the text better. Two fixes:

- **Bits per character** ([eval_sources.py](../scripts/eval_sources.py)):
  loss / ln 2 / (characters per token). This is comparable across tokenizers,
  and it is reported per source.
- **HellaSwag** ([hellaswag.py](../scripts/hellaswag.py)): a benchmark scored by
  accuracy, so the tokenizer drops out entirely.

### 7.2 HellaSwag in one example ([hellaswag.py:58](../scripts/hellaswag.py#L58))

```
context: "A man is sitting on a roof. He"
  a) is using wrap to wrap a pair of skis.
  b) is ripping level tiles off.             <- correct
  c) is holding a rubik's cube.
  d) starts pulling up roofing on a roof.
```

1. Build 4 rows: `[EOT] + context + ending`, and run them through the model
   as one batch.
2. For each row, add up the log-probabilities of the **ending's** tokens. The
   context is the same in all four rows, so it can't change which one wins.
3. **acc** picks the highest total. That favours short endings, because fewer
   tokens means fewer chances to lose probability. **acc_norm** picks the
   highest *average per token*, which removes the length bias. acc_norm is the
   number usually quoted for small models.

| reference | acc_norm |
|---|---|
| random guessing | 25% |
| GPT-2 small (124M, ~10B tokens of WebText) | ~29.5% |
| GPT-3 small (125M, 300B tokens) | ~33.7% |

There are 10,042 questions, so the standard error is about ±0.45%.

---

## 8. Tests

17 new tests, plus all the earlier ones (217 in total, all passing).

**test_tokenizer_mix.py (9):**
- The heap trainer gives merges identical to a brute-force trainer, for both
  split patterns.
- It stops cleanly when there's nothing left to merge.
- Pre-tokenization: digits come out single, contractions are matched
  case-insensitively, code gets its own chunks (line breaks, indentation, `(x`,
  `._`), and splitting never loses or adds a character.
- A tokenizer trained with the new pattern round-trips mixed text.

**test_data_mix.py (8):**
- Epoch mode reads every window exactly once, reshuffles each epoch, and
  handles a batch that straddles two epochs.
- `"random"` mode is unchanged.
- A resumed loader continues the exact batch sequence, in both modes.
- Resuming with a different seed is refused.
- `prepare_source` on a fake code source writes validation first, then train,
  splits only at document boundaries, drops GPL files and stops at its budget.

**Overfit one batch** with the full 110M recipe: 10.53 → **0.0006** in 50
steps. The start is ln 32,768 = 10.40, a uniform guess, as expected.

---

## 9. Results

```
python scripts/run_experiments.py m85 --table
python scripts/eval_sources.py --run m85_general       # ~1 min
python scripts/hellaswag.py --run m85_general          # ~3 min
python sample.py --run m85_general --prompt "Photosynthesis is"
python scripts/plot_runs.py --runs m85_general --out plots/m85_general.png
```

### 9.1 The run

| | value |
|---|---|
| tokens | 3,000M (45,776 steps × 65,536), every training token read exactly once |
| final validation loss | **2.733** (train 2.745) |
| speed | 23.2k tok/s on average, **MFU 70%** |
| peak memory | 6.9 GB |
| training time | 2,156 min = **35.9 h**, from 2026-12-24 22:30 to 2026-12-26 11:30 |

**Predictions vs. reality (§2.3):** validation loss guessed 2.7–3.1, got 2.733.
HellaSwag guessed 28–31%, got 30.4%. Both are at the good end of the guess.

**The interruption, and the resume that worked.** On 2026-12-25 at 21:32, after
23 hours, Windows logged an NVIDIA driver error (`nvlddmkm`, event 153) and the
training process died. The PC didn't reboot. The last checkpoint was step
29,250, written 9 minutes earlier. `train.py --resume` reloaded the weights,
both optimizers, the loader's position and the elapsed time, and the run
continued:

```
step 29000  val 2.8638
step 29250  val 2.8640    <- checkpoint; the crash came ~9 min later
step 29500  val 2.8561    <- first evaluation after the resume
```

The run lost 9 minutes of compute and showed no jump in the curve. That's the
whole reason §6.3 exists: weights alone would have restarted Muon's momentum
and AdamW's averages from zero, and re-read data the model had already seen.

### 9.2 The learning curve ([plots/m85_general.png](../plots/m85_general.png))

| tokens | 0.25B | 0.5B | 1.0B | 1.5B | 2.0B | 2.5B | 3.0B |
|---|---|---|---|---|---|---|---|
| val loss | 3.279 | 3.142 | 3.011 | 2.928 | 2.844 | 2.771 | **2.733** |
| drop per 0.5B | | 0.137 | 0.065 | 0.083 | 0.084 | 0.073 | 0.038 |

- **Most of the drop comes early.** By 0.25B tokens the model has learned spelling,
  grammar and common phrases. After that it gains slowly, because the remaining
  gains are about facts and long-range structure, and each of those is rare in
  the data.
- **The middle stays steady,** at about 0.08 per 0.5B tokens. Every token is new
  (one epoch), so there is no memorizing; the curve is still clearly falling at
  2.5B. **More data would still help.** The last 0.5B gains less partly because
  the learning rate is decaying to its floor, which is the cosine schedule
  "cashing in", not the model running out of room.
- **Validation is slightly below training loss** (2.733 vs 2.745). With one
  epoch that's expected: the training loss is also on unseen text, and it's
  averaged over the last few hundred steps, at slightly older weights.

### 9.3 Loss per source ([eval_sources.py](../scripts/eval_sources.py))

160 windows of 1024 tokens from each source's validation range:

| source | share of training | val loss | perplexity | chars/token | **bits/char** |
|---|---|---|---|---|---|
| fineweb_edu | 63% | 2.974 | 19.6 | 4.50 | 0.953 |
| wikipedia | 15% | 2.933 | 18.8 | 3.93 | **1.078** |
| cosmopedia | 10% | 2.249 | 9.5 | 5.22 | 0.621 |
| code | 5% | 1.707 | 5.5 | 3.56 | 0.692 |
| tinystories | 7% | 1.513 | 4.5 | 4.22 | 0.517 |

**Checking the numbers:** weight each loss by its share:
0.633 × 2.974 + 0.15 × 2.933 + 0.10 × 2.249 + 0.05 × 1.707 + 0.067 × 1.513 =
**2.734**, matching the overall validation loss of 2.733.

What each row says:

- **Wikipedia is the hardest per character.** It's dense with names, dates and
  numbers that can't be guessed from context ("born in 1847 in …"). Every fact
  the model doesn't know costs bits, and a 110M model knows few facts.
- **Cosmopedia is easy (0.62).** It was written by an LLM (Mixtral), and LLM text
  is predictable by design: common words, standard structure, no typos. A small
  model imitating a big one finds it easier than human writing.
- **Code looks easy, but the samples (§9.5) show the model can't code.** Much of
  Python is predictable: indentation, `self.`, closing brackets, names repeated
  from a few lines up. Those tokens are nearly free, so the average is low. The
  hard tokens (the actual logic) are a small fraction. **Low loss doesn't mean
  correct programs.**
- **Stories: the specialist still wins.** `big_moe_mtp` (milestone 8) scored
  1.167 on TinyStories with the 4k tokenizer, at 3.94 characters per token:
  1.167 / ln 2 / 3.94 = **0.43 bits/char**, against 0.52 here. That's 17%
  fewer bits, from a model that read only TinyStories and spent all its capacity
  on it. Here stories got 7% of the data. (The two validation sets are both
  cleaned TinyStories, but not the same stories, so treat this as approximate.)

### 9.4 HellaSwag ([hellaswag.py](../scripts/hellaswag.py))

All 10,042 validation questions, in 3 minutes:

| model | parameters | training tokens | acc_norm |
|---|---|---|---|
| random guessing | | | 25% |
| GPT-2 small (2019) | 124M | ~10B (WebText) | ~29.5% |
| **m85_general** | **110M** | **3B** | **30.43% ± 0.46** (acc 28.94%) |
| GPT-3 small | 125M | 300B | ~33.7% |

- **Slightly better than GPT-2 small, with 3x fewer tokens.** The difference
  (0.9 points, two standard errors) is small, but the direction is clear. Two
  likely reasons: **better data** (FineWeb-Edu was filtered for educational
  value; its authors showed that raises benchmark scores at equal tokens, most
  strongly on knowledge tests like MMLU and ARC), and **a better recipe** (RoPE, SwiGLU, QK-norm, Muon, cosine
  schedule: every M4–M5 gain applies here too).
- **The progress lines fell from 34.9% to 30.4%** while it ran (2,000 questions:
  34.9%, 10,000: 30.5%). That isn't the model changing (it's frozen). The questions
  aren't in random order, so the first few thousand are probably a different,
  easier mix of topics. Only the full-set number counts.
- **Why only 5 points above random:** HellaSwag's wrong endings were picked
  *because* they fool language models (adversarial filtering). They're
  grammatical and on topic; choosing the right one needs common sense about how
  scenes unfold. GPT-3 small needed 100x our data to get 3 more points.

### 9.5 What it writes

Temperature 0.8, top-k 50, the model's first two tries:

**"The capital of France is"** → *"…Paris. It is the central administrative
centre… It also houses the national museum of France…"* The second try:
*"…the largest city in the world. It is also the third-largest city in the
European Union, after Amsterdam and Paris."* **It knows the common fact,
sometimes, and contradicts itself within two sentences.**

**"Photosynthesis is"** → *"a process in which plants use sunlight to fuel
their growth"* (right), then *"chemical compounds called photophores are
released into the environment, including carbon dioxide"* (invented). The
other try invents "animal photosynthesis". **Right gist, invented details.**

**"Water boils at"** → *"120°C"*. Wrong, stated confidently, with a
plausible-looking °F conversion that doesn't match.

**"The French Revolution"** → *"…resulted in the deaths of over 11 million
people…"* and *"a political leader, like Louis XIV… Napoleon Bonaparte was
attempting to suppress the popular vote"*. **The style of a history essay,
with the right cast of names and made-up facts.**

**"Once upon a time, a little rabbit"** → *"…named Bun Bun loved to count. He
counted everything he saw in his garden. One day…"* **Fluent TinyStories-style
writing,** as good as earlier milestones to the eye.

**Python** (prompt: `def fibonacci(n):` + a docstring, temperature 0.5) →
```python
    return (n - 1) * (n - 1) / (n - 1)

def fibonacci(n):
    """Return the n-th Fibonacci number."""
```
**Python-shaped and wrong.** Correct indentation, syntax and docstrings, then the
same function repeated. Repetition is the classic sign of a small model with
nothing more to say.

This is exactly what §2.3 predicted: fluent everywhere, a handful of very
common facts, and confident invention for the rest. It's also why milestones
10–12 matter. A chat fine-tune teaches *format*, not facts, so the chat model
will be exactly as knowledgeable as this one and will need to be judged that
way.

### 9.6 What to take away

1. **Data decides what a model knows.** Same recipe, same size class: the
   TinyStories model can't say "Paris"; this one can, because it read about Paris.
2. **Loss per token can't compare tokenizers or domains.** Code has the second-
   lowest loss and the worst samples. Use bits per character and a benchmark.
3. **Small models are fluent long before they're right.** Grammar and style are
   learned in the first 10% of training; facts trickle in at the rate they
   appear in the data.
4. **Resumable checkpoints are not optional for long runs.** This one crashed
   once in 36 hours and lost 9 minutes.

---

## 10. Things to try

1. **Find the edge of its knowledge.** Try facts from very common to rare:
   `--prompt "The largest planet in the solar system is"`, then a country's
   capital, then a minor historical figure. Run each 3 times: a fact it really
   knows comes out the same every time; an invented one changes.
2. **Probe what it knows:** `--prompt "The capital of France is"`,
   `--prompt "def fibonacci(n):"`, `--prompt "Water boils at"`. Then compare
   with the TinyStories model: `python sample.py --run big_moe_mtp --prompt "Water boils at"`.
