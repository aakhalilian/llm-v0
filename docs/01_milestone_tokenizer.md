# Milestone 1: The tokenizer (byte-level BPE)

**Goal:** turn text into integers and back, using a byte-level BPE tokenizer
written from scratch and trained on TinyStories.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-1-tokenization).
In examples, `·` stands for a space.

> **One sentence to remember:** a tokenizer is a frequency-sorted dictionary of
> text pieces, learned by gluing together the most common neighbours. Its size
> is a trade-off between shorter sequences and a bigger, more sparsely trained
> embedding table.

---

## 1. What problem it solves

A neural network only works with numbers, so text has to become a sequence of
integers (**tokens**), and each integer gets its own learned vector (its
**embedding**). There are two obvious options, and both are bad:

- **One token per character:** a tiny vocabulary, but very long sequences.
  Attention cost grows with length squared, and the model has to spend its
  capacity learning to spell before it learns meaning.
- **One token per word:** short sequences, but a huge vocabulary (every name,
  typo and plural), and any word it never saw becomes "unknown".

**BPE (byte-pair encoding)** sits in between. Common words become one token,
and rare words are built from pieces.

**Byte-level** means we start from the 256 possible byte values, not from
characters. All text in any language is a sequence of UTF-8 bytes, so every
input can be encoded and there's never an "unknown" token. An unseen emoji
simply costs 4 tokens (its 4 bytes).

---

## 2. Where everything lives

| file | role |
|---|---|
| [llm/tokenizer.py](../llm/tokenizer.py) | `Tokenizer`: encode, decode, save, load, truncate |
| [llm/bpe_trainer.py](../llm/bpe_trainer.py) | `train_bpe`: learns the merges |
| [llm/tinystories.py](../llm/tinystories.py) | loads TinyStories through `datasets` |
| [scripts/train_tokenizer.py](../scripts/train_tokenizer.py) | trains once at 16k, saves 1k / 2k / 4k / 8k / 16k |
| [scripts/compare_tokenizers.py](../scripts/compare_tokenizers.py) | compression vs. vocab size and vs. GPT-2 |
| [scripts/show_tokens.py](../scripts/show_tokens.py) | how one sentence gets split; `--trace` shows each merge |
| [tests/test_tokenizer.py](../tests/test_tokenizer.py) | 35 tests: round-trips, determinism, special tokens, save/load |

How token ids are laid out (top of [llm/tokenizer.py](../llm/tokenizer.py)):

```
0 .. 255            raw byte values       (every input can be written with these)
256 .. 4090         learned merges        (merge #r creates id 256 + r)
4091 .. 4095        special tokens        <|endoftext|> <|system|> <|user|> <|assistant|> <|end|>
```

The four chat tokens are unused until milestone 10. We reserve them now so their
ids never change and we won't have to resize the model's embedding table later.

---

## 3. How we trained it

The key point: **training a tokenizer is just counting.** No neural network, no
loss, no gradients. The output is an ordered list of "glue these two pieces
together" rules.

### Step 1: Pick the training text
[scripts/train_tokenizer.py:45](../scripts/train_tokenizer.py#L45) picks
**100,000 random stories** out of 2.1M (89.7M characters). We use a random sample
rather than the first 100k in case the file has some ordering. More data would
barely change anything: TinyStories reuses the same simple words constantly.

### Step 2: Cut the text into chunks (pre-tokenization)
`count_chunks` ([llm/bpe_trainer.py:36](../llm/bpe_trainer.py#L36)) runs GPT-2's
regex ([llm/tokenizer.py:42](../llm/tokenizer.py#L42)) over every story:

```
"the cat sat. the cat ate. the hat."
  → [the] [·cat] [·sat] [.] [·the] [·cat] [·ate] [.] [·the] [·hat] [.]
```

The space attaches to the **front** of the next word. Merges never cross a chunk
boundary, so we never learn junk tokens like `"t. th"`.

Then identical chunks are **counted** ([line 54](../llm/bpe_trainer.py#L54)):

```
{'the': 1, '·cat': 2, '·sat': 1, '.': 3, '·the': 2, '·ate': 1, '·hat': 1}
```

This is the first big speed win. The 100k stories contain **21.7M chunks**, but
only **26,486 distinct ones**. Each distinct chunk is stored once, with its count.

### Step 3: Turn every chunk into bytes
[Lines 74-78](../llm/bpe_trainer.py#L74): each chunk becomes a list of byte
values, e.g. `"·cat"` → `[32, 99, 97, 116]`. These are ids 0-255, our starting vocabulary.

### Step 4: Count every adjacent pair, once
[Lines 87-92](../llm/bpe_trainer.py#L87): for each word, each pair of neighbouring
tokens gets the word's frequency added to its count. We also record which words
contain each pair (`pair_to_words`). That index is what makes step 5 fast.

### Step 5: Merge the most frequent pair, repeat
The main loop, [lines 106-131](../llm/bpe_trainer.py#L106). Here is the toy
sentence stepped through by our real trainer:

```
step 0: top pairs  a+t:5   t+h:3   h+e:3   ·+c:2      → merge a+t   = "at"    (new id 256)
        words:     [t][h][e]  [·][c][at]  [·][s][at]  [·][at][e]  [·][h][at] ...

step 1: top pairs  t+h:3   h+e:3   ·+c:2   c+at:2     → merge t+h   = "th"    (id 257)
step 2: top pairs  th+e:3  ·+c:2   c+at:2  ·+th:2     → merge th+e  = "the"   (id 258)
step 3: top pairs  ·+c:2   c+at:2  ·+the:2            → merge c+at  = "cat"   (id 259)
step 4: top pairs  ·+cat:2 ·+the:2                    → merge ·+cat = "·cat"  (id 260)
```

- `a+t` scored 5 because it appears in ·c**at** ×2, ·s**at**, **at**e and ·h**at**.
- **Merged tokens can merge again**: `t+h` → `th`, then `th+e` → `the`. That's
  how whole words get built.
- Step 3 was a **three-way tie**. [Line 106](../llm/bpe_trainer.py#L106) breaks
  ties by comparing the pairs' ids. The rule itself is arbitrary, but having one
  makes training **deterministic**: the same data always gives the same
  tokenizer (`test_training_is_deterministic`).

On the real data this runs **16,123 times**: 16,384 target vocab − 256 bytes − 5 special tokens.

**The speed trick:** recounting every pair in the corpus after each merge would
take hours. Instead, [lines 111-131](../llm/bpe_trainer.py#L111):

1. `pair_to_words.pop(best_pair)` finds only the words containing the merged pair.
2. For each of those words: subtract all its old pair counts, apply the merge,
   add the new pair counts back.

Merging `a+t` only touches words containing "at"; everything else stays as it
was. Result: 16k merges in ~26 seconds of pure Python.

### Step 6: Save
The whole tokenizer is the **ordered merges list** plus the **special tokens**
(`save`, [llm/tokenizer.py:257](../llm/tokenizer.py#L257)). Open
`data/tokenizer/bpe_4096.json`: it's just `[[104, 101], [32, 116], ...]`, which
reads as "h+e, ·+t, ...". The `.vocab.txt` files next to it list every token readably.

**Why one training run gives every size:** each merge depends only on the merges
before it, so "stop after 3,835 merges" is exactly what training a 4,096-vocab
tokenizer would produce. `truncated()` ([llm/tokenizer.py:243](../llm/tokenizer.py#L243))
just cuts the list short; `test_truncating_equals_training_smaller` checks that
this matches a real smaller training run.

---

## 4. How encoding and decoding use the merges

**Building the vocabulary** ([llm/tokenizer.py:111](../llm/tokenizer.py#L111)):
each merged token's bytes are its two parents' bytes joined.
id 258 = bytes(257) + bytes(101) = `"th"` + `"e"` = `"the"`.

**Encoding** (`_encode_chunk`, [llm/tokenizer.py:160](../llm/tokenizer.py#L160)):
start from raw bytes, then **repeatedly apply whichever available merge was
learned earliest** (lowest rank, [line 178](../llm/tokenizer.py#L178)). This
replays training's order. From `show_tokens.py " grumpy" --trace`:

```
·grumpy  [·][g][r][u][m][p][y]
#34      [·g][r][u][m][p][y]      ← "·g" is very common, learned early
#227     [·g][r][um][p][y]
#401     [·gr][um][p][y]
#493     [·gr][ump][y]
#2196    [·gr][umpy]
#2475    [·grumpy]                ← one token
```

A rarer word like `·unbelievably` runs out of merges partway through and stays as
7 pieces: `[·un][b][el][ie][v][ab][ly]`. Results are cached per chunk
([line 188](../llm/tokenizer.py#L188)), because the same few thousand words repeat endlessly.

**Decoding** ([llm/tokenizer.py:227](../llm/tokenizer.py#L227)) runs in reverse:
look up each id's bytes, join them, decode as UTF-8. `errors="replace"` exists
because one token can hold *part* of a character. 🐉 is 4 bytes, and our
tokenizer splits it into 4 byte tokens (`<f0><9f><90><89>`). Decoding only 2 of
them gives `�` instead of crashing.

**Special tokens** ([llm/tokenizer.py:198](../llm/tokenizer.py#L198)): by default
the literal text `"<|endoftext|>"` is encoded as ordinary characters, not as the
control token. Otherwise, user-typed text could fake the end of a document or a
chat turn. Our own code inserts special tokens deliberately, by id.

---

## 5. Results, and what each number means

Measured by `measure()` ([scripts/compare_tokenizers.py:47](../scripts/compare_tokenizers.py#L47))
on **5,000 validation stories the tokenizer never saw** (4.1 MB):

| tokenizer | vocab | bytes/token | tokens/story | vs. previous size | unused vocab | embed params |
|---|---|---|---|---|---|---|
| ours | 512 | 2.33 | 349.9 | | 32.4% | 0.4M |
| ours | 1,024 | 3.08 | 264.1 | 24.5% fewer tokens | 17.3% | 0.8M |
| ours | 2,048 | 3.64 | 223.5 | 15.4% fewer | 9.6% | 1.6M |
| **ours (chosen)** | **4,096** | **3.99** | **204.1** | 8.7% fewer | 8.8% | **3.1M** |
| ours | 8,192 | 4.16 | 195.7 | 4.1% fewer | 15.6% | 6.3M |
| ours | 16,384 | 4.19 | 194.1 | 0.8% fewer | 45.1% | 12.6M |
| GPT-2 | 50,257 | 4.09 | 199.0 | | 83.2% | 38.6M |

| column | formula | what it tells you |
|---|---|---|
| **bytes/token** | total UTF-8 bytes ÷ total tokens ([line 57](../scripts/compare_tokenizers.py#L57)) | **Compression.** 3.99 means one token covers ~4 characters, roughly a short word plus its space. Higher is better. |
| **tokens/story** | the same, per story | The concrete version: an average story is 204 tokens at 4k vocab. |
| **vs. previous size** | % fewer tokens than the row above | **Diminishing returns**: each doubling saves 24% → 15% → 9% → 4% → 0.8%. |
| **unused vocab** | share of ids never seen in the sample ([line 59](../scripts/compare_tokenizers.py#L59)) | Vocabulary slots that are dead weight. |
| **embed params** | 2 × vocab × 384 ([line 60](../scripts/compare_tokenizers.py#L60)) | Parameters spent on the vocabulary. |

### Why fewer tokens matters
The model reads and predicts **tokens**, not characters. With fewer tokens per story:

- each training step covers more text, so it learns more per unit of compute;
- more story fits inside the context window;
- generating a story takes fewer steps.

### Why "embed params" is 2 × vocab × 384
The model touches the vocabulary in two places:

1. **Input embedding**: one row of 384 numbers per token. Reading token 403
   (`·happy`) means fetching row 403.
2. **Output layer**: at the end, the model scores **every** token in the
   vocabulary to predict the next one. That's a 384 × vocab matrix.

At 4,096 that's 2 × 1.57M = **3.1M parameters**. At 8,192 it would be 6.3M,
about a third of a 20M model spent on a lookup table instead of on computation.
Weight tying (milestone 4) shares one matrix for both jobs and halves this.

### Why "unused vocab" is U-shaped (32% → 9% → 45%)
- **Small vocabularies:** the 256 byte tokens are a big share, and most never
  appear in English stories. Bytes 128-255 only occur *inside* multi-byte
  characters like é or emoji.
- **Large vocabularies:** the last merges are rare words (`·treadmill`,
  `·brambles`) that may not appear in 5,000 stories at all. A token that rarely
  appears rarely gets a gradient, so its embedding stays close to random noise.
- **GPT-2 at 83%:** most of its vocabulary is for web text (code, URLs, names,
  other languages), and none of that occurs in TinyStories.

### Why 4,096
It's where the curve bends. Going from 2k to 4k saves 8.7% of tokens for +1.6M
parameters, a good deal. Going from 4k to 8k saves only 4.1% for +3.1M
parameters (~15% of a 20M model), a bad one, and more of the vocabulary goes unused.

---

## 6. Why ours differs from GPT-2

The **algorithm and the regex are the same**; we use GPT-2's exact split
pattern. Every difference comes from **what it was trained on** and **how big it
was allowed to grow**.

| | GPT-2 (2019) | ours |
|---|---|---|
| training text | WebText: ~40 GB from ~8M web pages linked from Reddit | 90 MB of children's stories |
| merges | 50,000 | 3,835 (the 4k version) |
| special tokens | 1 (`<|endoftext|>`) | 5 (+4 reserved for chat) |
| vocab size | 50,257 | 4,096 |
| storage | maps bytes to stand-in Unicode characters (a space is shown as `Ġ`) | raw bytes directly; same result, less indirection |

A tokenizer **becomes a mirror of its training data**:

- **Ours:** `·Lily` is token 363, because `Lily` is one of the most frequent
  words in TinyStories.
- **GPT-2:** `·SolidGoldMagikarp` is a **single token** (checked with tiktoken).
  It was a Reddit username that appeared often in the tokenizer's training
  data. It's famous as a "glitch token": GPT-2/GPT-3 barely saw it during model
  training, so they behaved strangely when prompted with it.

That explains both halves of the comparison:

- **On TinyStories we're about even.** GPT-2 gets 4.09 bytes/token, our 4k gets
  3.99, our 8k gets 4.16. GPT-2 knows all the same simple words, but it spent
  its other ~45,000 tokens on things that never appear in children's stories.
- **Outside TinyStories, GPT-2 wins clearly:**

  | sample | bytes | ours (8k) | GPT-2 |
  |---|---|---|---|
  | English story | 80 | 19 | 19 |
  | English technical | 84 | 25 | 18 |
  | Python code | 32 | 18 | 16 |
  | French | 60 | 27 | 22 |
  | Persian | 101 | 101 | 70 |
  | Chinese | 51 | 51 | 36 |
  | Emoji | 47 | 30 | 22 |

  Persian is exactly one token per byte for us: we learned zero Persian merges.
  It still round-trips perfectly; it's just expensive.

**Honesty note:** OpenAI published GPT-2's finished merges list and encoder
code, not its training code. Details like tie-breaking may therefore differ
from ours. The method is the same.

---

## 7. Commands

```
python scripts/download_tinystories.py                      # once; ~1 GB into data/hf_cache
python scripts/train_tokenizer.py                           # ~45 s
python scripts/compare_tokenizers.py                        # the table above
python scripts/show_tokens.py "your sentence" --trace --gpt2
python -m pytest tests/test_tokenizer.py -v
```

## 8. Things to try

1. `python scripts/show_tokens.py "The tyrannosaurus was flabbergasted" --trace`:
   rare words get built from pieces. Compare the merge numbers for common and
   rare chunks. Then add `--tokenizer data/tokenizer/bpe_1024.json` to see how a
   small vocabulary chops everything up.
2. Open `data/tokenizer/bpe_4096.vocab.txt` and scroll to the end (ids
   ~4000-4090). The last tokens learned show which words were *just* frequent
   enough to earn their own token.
