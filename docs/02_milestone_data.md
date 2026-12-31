# Milestone 2: The data pipeline

**Goal:** tokenize all of TinyStories once, store it as flat uint16 files on
disk, and serve random `(x, y)` training batches from them fast enough that
the GPU never waits.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-2-data-pipeline).
In examples, `·` stands for a space.

> **One sentence to remember:** the dataset becomes one long array of token
> ids; a training example is any window of it, and the target is the same
> window shifted by one.

---

## 1. What problem it solves

Our tokenizer does ~8 MB of text per second on one CPU core. If training
tokenized text on the fly, the CPU would be the bottleneck and the GPU would sit
idle. So we **tokenize everything once, ahead of time**, and training just reads
numbers. Encoding is deterministic, so doing it once loses nothing.

---

## 2. Where everything lives

| file | role |
|---|---|
| [llm/data.py](../llm/data.py) | `encode_stories` (text → token stream), `open_tokens` (memmap), `BatchLoader` |
| [scripts/prepare_data.py](../scripts/prepare_data.py) | encodes the whole dataset on 12 processes, writes and verifies the `.bin` files |
| [scripts/inspect_data.py](../scripts/inspect_data.py) | shows the dataset, a decoded story, one batch with x/y aligned, loader speed |
| [tests/test_data.py](../tests/test_data.py) | 11 tests: EOT placement, round-trips, shift-by-one, determinism, bounds |

Output, in one folder per tokenizer so different vocabularies never mix:

```
data/tinystories_bpe4096/
├── train.bin    972 MB   485,939,153 tokens
├── val.bin       10 MB     4,884,843 tokens
└── meta.json             tokenizer path, vocab size, EOT id, counts per split
```

---

## 3. Writing the token files

### Step 1: One long stream, EOT after every story
`encode_stories` ([llm/data.py:30](../llm/data.py#L30)) encodes each story and
appends `<|endoftext|>` **by id** ([line 46](../llm/data.py#L46)):

```
[Once, ·upon, ·a, ·time, ..., ·happy, ., EOT, One, ·day, ..., EOT, ...]
```

The EOT does two jobs. During training it teaches the model where stories end.
During sampling (milestone 3) we start generation by feeding `[EOT]`, which
means "a new story starts here".

Why "by id": a story containing the *text* `<|endoftext|>` is encoded as
ordinary characters, so it can't fake a document boundary
(`test_literal_eot_text_is_not_a_boundary`).

### Step 2: Encode in parallel
[scripts/prepare_data.py](../scripts/prepare_data.py) splits the 2.1M stories
into chunks of 5,000 and hands them to a pool of 12 worker processes
([line 75](../scripts/prepare_data.py#L75)):

- **Processes, not threads.** Python's GIL lets only one thread run Python code
  at a time, so CPU-heavy work needs separate processes.
- **Each worker loads its own tokenizer** once, in `init_worker`
  ([line 43](../scripts/prepare_data.py#L43)). On Windows, worker processes
  start fresh and share nothing with the parent.
- **`pool.imap` keeps order** ([line 81](../scripts/prepare_data.py#L81)).
  Workers finish out of order, but results come back in input order, so stories
  land in the file in dataset order.
- **Results stream straight to disk**, so the whole dataset is never held in RAM.
- **Write to `.partial`, then rename** ([line 86](../scripts/prepare_data.py#L86)).
  An interrupted run can't leave a half-written file that looks finished.

Result: **486M tokens in 34 seconds**, versus ~4 minutes on a single core.

### Step 3: Verify
`verify_split` ([line 90](../scripts/prepare_data.py#L90)) reads each file
back and checks:

1. exactly one EOT per story (2,119,719 in train);
2. every id is below 4,096;
3. the first and last stories decode back to exactly the original text.

### Step 4: uint16 on disk
Each token is 2 bytes (`TOKEN_DTYPE = np.uint16`), so 486M tokens = 972 MB. As
int64, the default integer in PyTorch, it would be 3.9 GB. The file is raw
numbers with no header; `meta.json` records what's inside.

---

## 4. Reading batches

### Memory-mapping
`open_tokens` ([llm/data.py:60](../llm/data.py#L60)) calls `np.memmap`. The OS
maps the 972 MB file into memory **without reading it**. Slicing reads only the
bytes you touch, and after the first touch they sit in the OS file cache (you
have 32 GB of RAM, so the whole file fits there). Opening is instant.

### The shift-by-one
For each window, `_batch_from_starts` ([line 96](../llm/data.py#L96)) takes
**T+1** tokens and splits them ([lines 107-108](../llm/data.py#L107)):

```
window:  [·go   ·to    ·sleep ·and   ·rest  .    ]
x (in):  [·go   ·to    ·sleep ·and   ·rest ]         x = window[:-1]
y (out): [·to   ·sleep ·and   ·rest  .     ]         y = window[1:]
```

At position t the model reads `x[0..t]` and must predict `y[t]`. That's the
table `inspect_data.py` prints, from a real batch:

```
  t  x[t] (input)   y[t] (target)
  0  ·go            ·to
  1  ·to            ·sleep
  2  ·sleep         ·and
  ...
```

One window of length T gives **T predictions at once**. The causal mask
(milestone 3) stops position t from peeking at later positions, which is what
makes this legal. A batch of 64 windows × 256 tokens = **16,384 predictions per step**.

### Building the batch without a Python loop
[Line 101](../llm/data.py#L101) builds every index at once with broadcasting:

```
starts = [3, 7]          (B = 2 random start positions)
offsets = [0, 1, 2, 3, 4]  (T + 1 = 5)

starts[:, None] + offsets[None, :] =
    [[ 3,  4,  5,  6,  7],
     [ 7,  8,  9, 10, 11]]
```

`self.tokens[index_grid]` ([line 102](../llm/data.py#L102)) then reads all
B × (T+1) tokens in one numpy call.

`test_targets_are_inputs_shifted_by_one` checks this with a file holding
0, 1, 2, …, 9999, where every token's value equals its position. Then
`y == x + 1` must hold everywhere, and each row must be consecutive numbers.

### Getting it onto the GPU
- **uint16 → int64**: PyTorch's embedding lookup and loss want int64 indices.
  We convert per batch, so only the batch is ever stored as int64.
- **Pinned memory + `non_blocking=True`** ([lines 114-115](../llm/data.py#L114)):
  page-locked memory can be copied to the GPU by DMA while Python carries on.

### Random training windows vs. fixed validation windows
- **Training**, `next_batch` ([line 120](../llm/data.py#L120)): random starts
  from the loader's own seeded generator, sampled with replacement (like
  nanoGPT). Same seed, same batches: runs are reproducible.
- **Validation**, `fixed_batches` ([line 129](../llm/data.py#L129)): creates a
  *fresh* generator with a fixed seed on every call, so every evaluation, in
  every run, measures the **same windows**. That's what makes val losses
  comparable between ablations. `test_fixed_batches_repeat_exactly` checks it.

---

## 5. Results, and what each number means

From `python scripts/inspect_data.py`:

| | stories | tokens | tokens/story | chars/token | size |
|---|---|---|---|---|---|
| train | 2,119,719 | 485,939,153 | 229 | 3.91 | 972 MB |
| validation | 21,990 | 4,884,843 | 222 | 3.93 | 10 MB |

- **tokens/story** counts the EOT too. It's higher than milestone 1's 204
  because that sample was the first 5,000 validation stories, and story
  lengths vary across the dataset.
- **chars/token (3.91)** is a little below milestone 1's bytes/token (3.99):
  it counts characters instead of bytes (é is 1 character but 2 bytes), and
  every story adds one EOT token.
- **Train and validation compress the same (3.91 vs 3.93).** Validation
  looks like training data to the tokenizer, which is what we want.

**Loader speed: 3,561 batches/s = 58M tokens/s** (64 × 256 batches, onto the
GPU). Training will consume ~0.085M tokens/s, so the loader is ~**700x**
faster than needed. Reading data won't be the bottleneck; the GPU will.

**Training budget:** one epoch is 486M tokens, about **29,700 steps** at
64 × 256 and **~1.6 hours** at 85k tokens/s. Ablations will use a fixed budget
below one epoch, so no run sees the same window twice on purpose.

---

## 6. Honest notes

- **Windows cross story boundaries.** A window can hold the end of one story,
  an EOT, and the start of the next, and attention can look back across the
  EOT. GPT-2 and nanoGPT do the same; the model quickly learns that EOT means
  "start fresh". Masking attention at document boundaries is a refinement that
  doesn't matter at our scale.
- **Sampling with replacement** means some windows get seen twice and some
  never in a given budget. On average it covers the data like an epoch does,
  and it's much simpler.
- **The HF validation split's first story starts mid-sentence** ("Spot. Spot
  saw..."). That's in the source data, not a bug of ours; the verifier
  confirms it round-trips exactly.

---

## 7. Commands

```
python scripts/prepare_data.py        # ~40 s; writes data/tinystories_bpe4096/
python scripts/inspect_data.py        # look inside
python -m pytest tests/test_data.py -v
```

## 8. Things to try

1. `python scripts/inspect_data.py --context-length 1024 --batch-size 16`:
   same tokens per batch, longer windows. Count how many EOTs a window usually
   contains: with ~229 tokens per story, a 1,024-token window spans 4-5
   stories, so most of its context is "previous, unrelated stories". That's a
   hint for choosing the context length in milestone 3.
2. Rebuild with the 1k tokenizer (`--tokenizer data/tokenizer/bpe_1024.json`)
   and compare `train.bin` sizes and tokens per story with the 4k version.
   That's the milestone 1 trade-off, now measured on the whole dataset.
