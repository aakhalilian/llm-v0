# Glossary

Terms as they come up, grouped by the milestone that introduced them.
Plain-language definitions first; equations only where they help.

---

## Milestone 0: hardware and numerics

### GPU basics

- **CUDA**: NVIDIA's platform for running general-purpose code on the GPU.
  "Built for CUDA 12.8" means PyTorch was compiled against the CUDA 12.8 math
  libraries, which ship inside the PyTorch install. The driver can be newer
  (ours supports 13.3); newer drivers run older CUDA builds.
- **Kernel**: a function that runs on the GPU. Every PyTorch op (a matmul, a
  `gelu`, an add) launches one or more kernels.
- **Compute capability**: the version number of the GPU's hardware features.
  8.x = Ampere; 8.6 = consumer RTX 30 series. It's what gives us bf16 and TF32.
  FP8 needs 8.9+ (Ada / Hopper), so we skip it.
- **Streaming multiprocessor (SM)**: one of the GPU's independent processor
  blocks. The RTX 3060 has 28, each with 128 simple cores and 4 tensor cores.
  Small matmuls can't split into enough work to keep all 28 busy, which is why
  small matrices get far fewer TFLOPS.
- **VRAM (GPU memory)**: the GPU's own memory. Training must fit:
  - weights
  - gradients
  - optimizer state (AdamW stores 2 extra numbers per weight)
  - **activations**: forward-pass values that backprop needs later.

  For a ~20M-param model the first three total only ~320 MB. Activations are
  what fill the GPU; they grow with batch size x sequence length x layers x width.

### Number formats

| format | bits (sign / exponent / mantissa) | range | precision |
|---|---|---|---|
| fp32 | 1 / 8 / 23 | ~1e38 | ~7 decimal digits |
| **bf16** | 1 / 8 / 7 | same as fp32 | ~2-3 digits |
| fp16 | 1 / 5 / 10 | max 65,504 | ~3 digits |
| TF32 | 1 / 8 / 10 | same as fp32 | ~3 digits (matmul inputs only) |

- The **exponent** sets the range and the **mantissa** sets the precision.
  bf16 keeps fp32's range, so values don't overflow and there's no "loss
  scaling" trick (fp16 needs one). It gives up precision; neural nets tolerate that.
- **Why `1 + 1/256` becomes `1.0` in bf16**: with 7 mantissa bits, neighbouring
  bf16 numbers near 1.0 are 1/128 apart. 1 + 1/256 is exactly halfway, and ties
  round to the number with an even last bit, which is 1.0.
- **TF32**: Ampere's shortcut for "fp32" matmuls. It rounds inputs to 10
  mantissa bits so tensor cores can be used. Off in our benchmark.

### Mixed precision

- **Mixed precision**: weights, gradients and optimizer state stay in fp32;
  the big matmuls run in bf16.
- **Why master weights stay fp32**: an optimizer step changes a weight by
  roughly `lr x grad ~ 0.0001 x weight`. In bf16 that update rounds away to
  nothing, the same effect as 1/256 vanishing above, and learning stalls.
- **Autocast** (`torch.autocast`): chooses a precision for each op. Matmuls run
  in bf16; sensitive ops (softmax, normalization, the loss) stay in fp32.
- Gradients come out fp32 because a gradient always matches the dtype of the
  weight it belongs to.

### Speed

- **FLOP**: one floating-point operation. **TFLOPS**: a trillion per second.
- **Matmul cost**: (m x k) @ (k x n) = **2·m·k·n** FLOPs (one multiply + one add per term).
- **Tensor cores**: hardware units that multiply small matrix tiles in one step.
  They only take low-precision inputs (bf16, fp16, TF32, int8). That's why bf16
  measured 3.3x faster than fp32 on our card (25.6 vs 7.7 TFLOPS).
- **The 6N rule**: training costs about **6 x (number of parameters)** FLOPs per
  token: 2N for the forward pass (one multiply-add per weight) and 4N for the
  backward pass (gradients for both activations and weights). It ignores
  attention's own cost, which is small at short sequence lengths.
- **MFU (model FLOPs utilization)**: achieved training FLOPs / hardware peak.
  Memory traffic, small ops and Python overhead keep it well below 100%; 30-50%
  is good. Our 85k tokens/sec estimate assumed 40%.
- **Throughput (tokens/sec)**: how many training tokens we process per second.
  Our main speed metric.

### Attention

- **Attention**: `softmax(Q·Kᵀ / √d) · V`.
  - Each token makes a **query** ("what am I looking for?").
  - Each token has a **key** ("what do I contain?") and a **value** ("what do I pass along?").
  - Query · key dot products score how relevant each token is. Softmax turns
    the scores into weights that sum to 1, and the output is the weighted
    average of the values.
  - Dividing by **√d** (d = head dimension) keeps the scores from growing as d
    grows. Large scores would make softmax nearly one-hot and its gradients tiny.
- **Causal mask**: stops a token from attending to later tokens, so the model
  can't cheat by reading the answer it's supposed to predict.
- **Heads**: attention runs several times in parallel, each head with its own
  smaller Q/K/V, so different heads can track different relationships.
- **SDPA** (`F.scaled_dot_product_attention`): PyTorch's fused,
  FlashAttention-style kernel. It computes the same result in tiles and never
  builds the full seq x seq score matrix, so memory grows linearly with
  sequence length instead of quadratically.

### Compilation

- **Eager mode**: normal PyTorch; each op launches its own kernel, one after another.
- **torch.compile**: captures code as a graph and **fuses** chains of small ops
  into single kernels. That saves trips to memory between ops, usually the real
  bottleneck for small ops. The first call is slow because it compiles;
  compiled kernels are cached on disk, so later runs start faster.
- **Triton**: the GPU programming language torch.compile writes its fused
  kernels in. We never write it ourselves; `triton-windows` provides it on Windows.
- **Floating-point addition isn't associative**: `(a+b)+c` can differ from
  `a+(b+c)` in the last digits. Fused kernels add in a different order, so tiny
  differences (~1e-4) versus eager mode are normal, not bugs.

---

## Milestone 1: tokenization

- **Token**: the unit the model reads and predicts. An integer id that stands
  for a short piece of text (a byte, a word piece, or a whole word like " the").
- **Vocabulary (vocab)**: the full set of token ids. **Vocab size** is how many
  there are; ours is 4,096.
- **Embedding**: the learned vector for each token id. Stored as a table with
  `vocab_size` rows of `d_model` numbers each; looking up a token = reading its row.
- **d_model**: the width of the model, i.e. the length of every token's vector
  as it flows through the network (we'll use ~384).
- **UTF-8**: the standard way to store text as bytes. ASCII letters are 1 byte;
  é is 2; Persian and Chinese characters are 2-3; emoji are 4 (some are several
  emoji glued together with invisible joiners).
- **Byte-level**: the base vocabulary is the 256 possible byte values, so any
  text can be encoded and there's no "unknown token". Unseen characters just
  cost more tokens (an unseen emoji = 4 tokens).
- **BPE (byte-pair encoding)**: tokenizer training by repeated merging. Count
  adjacent token pairs, merge the most frequent pair into a new token, repeat
  until the vocabulary is full. The result is an ordered list of merges.
- **Merge rank**: a merge's position in that list. When encoding, the lowest
  rank (learned earliest = most frequent) is applied first.
- **Pre-tokenization**: splitting text into word-like chunks with a regex
  *before* BPE, so merges never cross word boundaries. GPT-2's pattern attaches
  a leading space to the next word, which is why " cat" and "cat" are different tokens.
- **Special token**: a reserved id that isn't made of text bytes, like
  `<|endoftext|>` (separates documents). By default, encoding treats the
  *literal string* "<|endoftext|>" as ordinary text, so user input can't inject
  control tokens.
- **Compression (bytes per token)**: average UTF-8 bytes per token. Higher means
  fewer tokens for the same text, so each training step and each context window
  covers more text.
- **Vocab-size trade-off**: a bigger vocab gives shorter sequences, but costs
  `vocab_size × d_model` parameters in both the input embedding and the output
  layer, and rare tokens get few training examples. Returns flatten quickly on
  narrow data like TinyStories.
- **Out-of-domain**: text unlike the training data. A tokenizer trained on
  children's stories compresses Python or Persian poorly (close to one token
  per byte), though it still round-trips them exactly.

---

## Milestone 2: data pipeline

- **Token stream**: the whole dataset as one long flat array of token ids, with
  `<|endoftext|>` (EOT) after every story. Training reads windows out of it.
- **EOT (end of text)**: the separator token. It tells the model a story ended,
  and later serves as the "start a new story" prompt for sampling.
- **uint16**: an unsigned 16-bit integer, values 0-65,535. Our ids fit, so each
  token costs 2 bytes on disk instead of 8 (int64).
- **.bin file**: raw numbers back to back, no header. `meta.json` next to it
  says what's inside (tokenizer, vocab size, token counts).
- **Memory-mapping (`np.memmap`)**: the OS maps the file into the program's
  address space without reading it. Slicing reads only the bytes you touch, so
  a 0.9 GB file opens instantly and RAM use stays tiny.
- **Context length (T)**: how many tokens the model sees at once, i.e. the
  length of one training window. Also called sequence length or block size.
- **Batch size (B)**: how many windows are processed together in one step.
  A batch is a `(B, T)` tensor; **tokens per batch** = B × T.
- **Inputs and targets (x, y)**: the same window shifted by one.
  `x = tokens[i : i+T]`, `y = tokens[i+1 : i+T+1]`. At position t the model reads
  `x[0..t]` and must predict `y[t]`, so one window holds T predictions.
- **Train / validation split**: training data the model learns from, and
  held-out data it never trains on. **Validation loss** measures
  generalization; if train loss keeps falling while val loss rises, the model
  is memorizing (**overfitting**).
- **Fixed validation batches**: every evaluation uses the same windows (fixed
  seed), so val losses are directly comparable across steps and across runs.
- **Epoch**: one full pass over the training data. With random windows we
  count progress in tokens rather than epochs.
- **Pinned memory**: page-locked CPU memory that the GPU can copy from directly
  (DMA). With `non_blocking=True`, Python carries on while the copy runs.
- **Multiprocessing pool**: several Python processes working in parallel.
  Python threads can't run Python code in parallel (the GIL), so CPU-heavy work
  like our tokenizer uses processes. `imap` returns results in input order.

---

## Milestone 3: the baseline GPT

### Architecture

- **Transformer**: a network built from repeated blocks of attention + MLP.
  **Decoder-only** (GPT-style) means it only predicts the next token from the
  ones before it, using a causal mask. (The original 2017 transformer also had
  an encoder for translation; LLMs dropped it.)
- **Parameters (weights)**: the learned numbers. Our baseline has 17.5M.
  **Non-embedding parameters** (15.8M) exclude the lookup tables, because
  lookups cost no FLOPs; that's the N in the 6N rule.
- **Learned position embedding**: a lookup table with one learned vector per
  position (0..511), added to the token's vector, so the model knows word
  order. Attention by itself is order-blind. (Milestone 4 replaces it with RoPE.)
- **Residual stream**: the running vector `h` for each token that flows through
  the whole network. Each sub-layer reads it and **adds** a correction:
  `h = h + f(h)`. The `+` passes gradients straight through, so deep stacks train.
- **Pre-norm**: normalize *before* each sub-layer (`h + f(LayerNorm(h))`), not
  after. The residual stream itself is never normalized, which keeps the
  gradient path clean. GPT-2 and nearly every modern LLM use pre-norm.
- **Block**: attention (tokens exchange information) followed by the MLP (each
  token processes what it gathered, independently).
- **MLP / feed-forward network**: `W_down · GELU(W_up · x)`, widening to 4×
  d_model in between. About two-thirds of each block's parameters.
- **GELU**: `x · Φ(x)` (Φ = the normal distribution's CDF). A smooth ReLU that
  lets small negative values through a little.
- **LayerNorm**: per token, `(x − mean) / std · γ + β`. Keeps activations at a
  stable scale through many layers.
- **Head dimension**: d_model / n_head = 384 / 6 = 64 numbers per head.
- **QKV projection**: one Linear layer computing queries, keys and values
  together (one big matmul is faster than three small ones).
- **lm_head (output layer)**: the final Linear from d_model to vocab_size that
  produces the logits. "LM" = language model.

### Outputs and loss

- **Logits**: the model's raw scores, one per vocabulary token, at each position.
- **Softmax**: `exp(logit_i) / Σ exp(logit_j)`. Turns logits into probabilities
  that sum to 1.
- **Cross-entropy loss**: `−log p(correct token)`, averaged over every position
  in the batch. 0 = always certain and right. At initialization the model
  guesses uniformly over 4,096 tokens, so the loss starts at **ln(4096) = 8.32**.
- **Nats**: the unit of a loss computed with the natural log (bits use log₂;
  1 nat = 1.44 bits).
- **Perplexity**: `exp(loss)`, the "effective number of choices" the model is
  torn between. A loss of 1.5 = perplexity 4.5: as unsure as picking among ~4.5 tokens.

### Training

- **Initialization**: the starting weights. GPT-2 uses normal(0, 0.02) and
  shrinks the layers that write into the residual stream by `1/√(2·n_layer)`,
  so the stream's size doesn't grow with depth.
- **Optimizer step**: one weight update. Sequence: forward pass (compute the
  loss) → `zero_grad` (clear old gradients) → `backward` (compute new ones) →
  clip → `optimizer.step()` (update the weights).
- **Learning rate (lr)**: how big each update is. Ours is a constant 1e-3
  (milestone 4 tries warmup-then-decay).
- **Adam**: keeps a running mean of each weight's gradient (`m`, momentum) and
  of its square (`v`), then steps by `lr · m / (√v + ε)`, giving every weight
  its own adaptive step size.
- **Bias correction**: `m` and `v` start at 0, so early on they're too small;
  dividing by `1 − β^t` fixes that.
- **AdamW / decoupled weight decay**: shrink weights directly,
  `w ← w − lr·λ·w`, separately from the gradient step. Applied only to 2-D
  weight matrices, not to biases or LayerNorm gains.
- **β₁, β₂**: how long Adam's running averages remember (0.9 ≈ the last ~10
  steps, 0.95 ≈ the last ~20).
- **Gradient clipping**: if the whole gradient vector is longer than 1.0, scale
  it down to length 1.0. Stops rare huge gradients from wrecking the weights.
  In our overfit test it made learning ~10× faster.
- **Overfit one batch**: train on a single batch until the loss is ~0. It
  proves the model, loss and optimizer are wired correctly before spending
  time on real training.
- **Adam spike**: when gradients are tiny for a while, `v` shrinks, so one
  slightly larger gradient causes an outsized step and the loss briefly jumps.
- **Checkpoint**: saved weights + configs, so the model can be reloaded (`model.pt`).
- **MFU**: model FLOPs utilization, achieved FLOPs ÷ hardware peak. Our
  baseline reaches ~60% of the 25.6 TFLOPS we measured.
- **Dropout**: randomly zeroing activations during training to fight
  overfitting. Not used: we see each token at most about once, so there's
  nothing to overfit to.

### Generation

- **Autoregressive generation**: predict a token, append it, feed the longer
  sequence back in, repeat.
- **Temperature**: divide logits by T before softmax. T < 1 makes choices
  safer and more repetitive; T > 1 makes them more random. T → 0 = **greedy**
  (always the most likely token).
- **Top-k sampling**: keep only the k most likely tokens and renormalize, so
  the long tail of unlikely tokens can't be picked by chance.

---

## Milestone 4: modern basics

### Techniques

- **RoPE (rotary position embeddings)**: instead of adding a position vector,
  rotate each query and key by an angle proportional to its position. Pairs of
  dimensions are 2-D points; pair i rotates by `position × θᵢ`, with
  `θᵢ = 10000^(−2i/d)` (fast to slow, like clock hands). The q·k score then
  depends only on the **distance** between the two tokens. No learned
  parameters. Used by Llama, DeepSeek, Qwen, Gemma.
- **Relative vs absolute position**: absolute = "I'm token 37"; relative =
  "you're 3 tokens before me". Language mostly cares about relative position.
- **RMSNorm**: `x / √(mean(x²) + ε) · γ`. LayerNorm without subtracting the
  mean and without β. Slightly cheaper, works as well.
- **SwiGLU**: a gated MLP, `W_down · (SiLU(W_gate·x) ⊙ W_up·x)`. Three matrices
  instead of two, so the hidden width shrinks to ⅔ × 4d to keep the parameter
  count equal.
- **SiLU / Swish**: `z · sigmoid(z)`, a smooth ReLU-like activation.
- **Gating**: multiplying one branch by another (⊙), so one decides how much
  of the other gets through.
- **⊙ (Hadamard product)**: element-wise multiplication of two equal-shaped vectors.
- **QK-norm**: RMSNorm applied to each head's queries and keys before the dot
  product. It caps how large attention scores can get, preventing softmax
  saturation and loss spikes. A stability tool for large models and high
  learning rates.
- **Softmax saturation**: when one score is far larger than the rest, softmax
  becomes one-hot (all weight on one token) and its gradients vanish.
- **Weight tying**: one matrix serves as both the input embedding and the output
  layer (lm_head). Saves `vocab × d_model` parameters; common in small models,
  usually dropped in large ones.

### Learning-rate schedules

- **Warmup**: start the learning rate near 0 and ramp it up linearly over the
  first few hundred steps, while Adam's running averages are still unreliable.
- **Cosine decay**: after warmup, lower the learning rate along half a cosine
  curve to a floor (10% of the peak here). Big steps early, small steps late.
- **Peak learning rate**: the highest rate in a schedule; `--learning-rate`
  sets it.
- **Cooldown / annealing**: the final phase where the learning rate drops. The
  loss often falls noticeably here, as the weights settle into the bottom of
  the valley instead of bouncing around it.

### Experiment method

- **Ablation**: change exactly one thing versus a reference run and measure the
  difference. Everything else (data, order, budget, validation set) stays equal.
- **Seed**: the starting number for random generators (weight init and batch
  order). Same seed = same run.
- **Seed noise**: how much the result changes from the seed alone. A technique
  "helps" only if its gain is clearly bigger than this.
- **Equal token budget**: every run sees the same number of training tokens,
  so a faster technique doesn't win just by training longer.
- **Interaction effect**: two changes that do something different together
  than the sum of what each does alone. RMSNorm and SwiGLU each looked slightly
  harmful alone at a constant LR, but cost nothing inside the full modern recipe.
  This is why we run a combined run and don't just add up single-flag deltas.
- **Combined run**: all chosen changes switched on together, compared against
  the baseline and against "all except X" (our `m4_helped`).
- **Controlled benchmark**: timing variants back to back, for a short burst, on
  identical inputs, so they all see the same machine conditions. Needed because
  a long run's tok/s is skewed by anything else using the GPU (browser, games).
- **`torch.cuda.synchronize()`**: wait until the GPU has finished all queued
  work. GPU calls return immediately (they're queued), so timing without it
  measures how fast Python queues work, not how fast the GPU does it.

### Data cleaning

- **Mojibake**: garbled text from decoding bytes with the wrong encoding. A
  UTF-8 curly quote `“` (bytes E2 80 9C) read as Windows-1252 becomes `â€œ`.
- **Windows-1252 (cp1252)**: the old Western-European Windows encoding, one
  byte per character. The usual culprit in mojibake.
- **Text normalization**: mapping different characters that mean the same
  thing to one form (curly `“ ”` → straight `"`), so the tokenizer and model
  don't waste capacity on two spellings of one idea.
- **Comparing losses across tokenizers**: loss is per *token*, so two
  tokenizers are only comparable if their tokens hold about the same number of
  bytes. Ours: 3.99 vs 4.00 bytes/token, so close enough. Otherwise compare
  **bits per byte** (loss ÷ ln 2 ÷ bytes per token).

## Milestone 5: the Muon optimizer

### Linear algebra

- **Singular value decomposition (SVD)**: any matrix can be written
  `G = U S Vᵀ`. The columns of `V` are input directions, the columns of `U`
  output directions, and the diagonal `S` holds one non-negative **singular
  value** per pair: how strongly `G` maps that input direction to that output
  direction. Sorted largest first.
- **Spectrum**: the list of a matrix's singular values. A gradient's spectrum is
  usually steep: a few large values, many small ones.
- **Orthogonal (semi-orthogonal) matrix**: one whose singular values are all 1.
  It rotates/reflects vectors without stretching any direction more than
  another. `U Vᵀ` is the closest such matrix to `G`.
- **Orthogonalization**: replacing `G = U S Vᵀ` by `U Vᵀ`. It keeps the directions
  and throws away the sizes.
- **Spectral norm**: a matrix's largest singular value, the most it can stretch
  any vector. Muon is steepest descent when step size is measured in this norm.
- **Frobenius norm**: `√(sum of all squared entries)` = `√(sum of s²)`. Always at
  least as big as the spectral norm, which is why dividing by it puts every
  singular value at or below 1.
- **Condition number**: largest singular value ÷ smallest. Large = "ill-conditioned":
  some directions are much stronger than others.
- **Energy of a matrix**: the sum of its squared singular values. "Directions for
  90% of the energy" counts how many directions hold most of an update.
- **Rank**: how many singular values are non-zero, the number of independent
  directions a matrix has.

### Muon

- **Muon** (MomentUm Orthogonalized by Newton-Schulz): an optimizer for 2D
  hidden-layer matrices. Momentum of the gradient, orthogonalized, scaled to
  AdamW's update size. Keller Jordan, 2024; scaled up by Moonshot AI, 2025.
- **Newton-Schulz iteration**: computes `U Vᵀ` approximately with only matrix
  multiplies, by repeating `X ← aX + b(XXᵀ)X + c(XXᵀ)²X`. Each round maps every
  singular value `s` to `as + bs³ + cs⁵`, pushing it towards 1. 5 rounds, in bf16.
- **Hidden-layer matrix**: a weight matrix inside the transformer blocks
  (q/k/v, output projection, MLP up/gate/down). Muon is only for these.
  Embeddings, the output head, biases and norm gains stay on AdamW.
- **Nesterov momentum**: step along "where momentum is about to go"
  (`(1−μ)·g + μ·M`), not along the momentum `M` itself. Usually a bit better.
- **Update RMS matching**: scaling Muon's update by `0.2·√max(rows, cols)` so each
  entry moves about `0.2·lr` per step, like AdamW's. With it, AdamW's learning
  rate and weight decay can be reused (Moonshot's claim, which we test).
- **Fused matrix / split**: our `qkv_projection` stores Q, K and V as one
  `(3d × d)` weight. Muon orthogonalizes the three blocks separately, because
  they are three different matrices.
- **Optimizer state**: the extra numbers an optimizer keeps per parameter.
  AdamW keeps two (`m`, `v`), Muon one (the momentum buffer), so Muon uses
  less memory for the matrices it trains.
- **Kernel launch overhead**: the fixed cost of starting each GPU operation.
  With many small matmuls it can cost more than the arithmetic itself. This is
  why `torch.compile` speeds up Newton-Schulz.
- **Learning-rate sweep**: training the same setup at several learning rates
  to find the best one. Comparing two optimizers fairly means each gets its
  best (or at least a reasonable) learning rate.
- **Token efficiency**: the loss reached per training token. "Muon reaches
  AdamW's loss with X% fewer tokens" is a token-efficiency claim.


## Milestone 6: Multi-head Latent Attention

### The KV cache

- **KV cache**: during generation, the keys and values of every earlier token,
  kept so they aren't recomputed for each new token. Its size grows with
  context length × batch size × layers, and at long context it, not the
  weights, fills GPU memory. Built for real in milestone 9; measured in M6.
- **Numbers per token per layer**: what the cache stores for one token in one
  layer. Standard attention: `2 × n_head × head_dim` (a key and a value per
  head), 768 for our small model. Multiply by layers, tokens and 2 bytes (bf16)
  for the cache size.
- **Prefill / decode**: prefill = processing the whole prompt at once (like
  training: full matrices). Decode = generating one token at a time, where
  each step reads the entire cache. Decode is limited by memory reads, so a
  smaller cache also means faster generation.

### Sharing keys and values

- **MHA (multi-head attention)**: every head has its own query, key and value.
  The standard version from milestone 3.
- **MQA (multi-query attention)**: all query heads share ONE key head and ONE
  value head (Shazeer, 2019). Cache shrinks by `n_head`.
- **GQA (grouped-query attention)**: in between. Groups of query heads share a
  key/value head (Ainslie et al., 2023; used by Llama 2/3). `n_kv_head = 2`
  with 6 query heads: heads 0-2 share one K/V pair, heads 3-5 another.
- **repeat_interleave**: copying each K/V head to all query heads in its group
  (`[a, b] → [a, a, a, b, b, b]`), only for the computation; the cache holds `[a, b]`.

### MLA

- **MLA (Multi-head Latent Attention)**: DeepSeek-V2's attention (2024).
  Instead of caching keys and values, cache one small **latent** vector per
  token and rebuild every head's key and value from it.
- **Latent (c_KV)**: the compressed vector, `c = RMSNorm(W_DKV h)`, `d_c`
  numbers (`--mla-kv-rank`; DeepSeek-V3: 512, ours: 96 or 224).
- **Down-projection / up-projection**: `W_DKV` (d_model → d_c) compresses;
  `W_UK`, `W_UV` (d_c → n_head·head_dim) decompress into keys and values.
- **Low-rank factorization**: writing a big matrix as a product of two thin
  ones, `W_UK · W_DKV`. The product has rank at most `d_c`: it can only
  produce keys inside a `d_c`-dimensional subspace.
- **Weight absorption**: since `q · (W_UK c) = (W_UKᵀ q) · c`, the key
  up-projection can be applied to the query instead, so attention runs
  directly against the cached latents and full keys are never built. Same for
  `W_UV`, which merges into the output projection. This is what makes the
  small cache usable at inference.
- **Decoupled RoPE**: RoPE's rotation sits between `W_UK` and the query and
  changes with position, which breaks absorption. So MLA keeps the content
  part un-rotated and adds a few separate rotated dimensions: a per-head RoPE
  query and ONE RoPE key shared by all heads (`d_R`, `--mla-rope-dim`, ours 32,
  DeepSeek 64). The shared RoPE key is cached alongside the latent.
- **Query compression (c_Q)**: DeepSeek also compresses queries through a
  latent (`--mla-q-rank`). Saves activation memory in training; doesn't touch
  the cache. Off by default here (as in DeepSeek-V2-Lite).
- **Equal-cache comparison**: comparing MLA against GQA/MQA configured to
  store exactly the same number of cache numbers per token, so the question is
  "which uses a given cache budget better?", not "which has the smaller cache?".
- **QK-clip / MuonClip**: Moonshot's fix (Kimi K2, 2025) for attention logits
  growing too large when training MLA with Muon. QK-norm would prevent it,
  but QK-norm can't be used with MLA because the full keys never exist at
  inference. Mentioned for context; not implemented here.

## Milestone 7: DeepSeekMoE

### Mixture of experts

- **MoE (mixture of experts)**: replacing one MLP with many smaller MLPs
  ("experts") and a router that sends each token to only a few of them.
- **Expert**: one small MLP inside an MoE layer. Ours are SwiGLU MLPs 128 units wide.
- **Router (gate)**: a small linear layer that scores every expert for every
  token. Its matrix has one row per expert.
- **Affinity (s_i)**: how well expert i suits a token: `sigmoid(router row i · token)`,
  between 0 and 1 (DeepSeek-V3; V2 used a softmax).
- **Top-k routing**: each token runs only the k experts with the highest
  scores (ours: k = 6 of 30).
- **Gate value / mixing weight (g_i)**: how much each chosen expert's output
  counts: the chosen affinities normalized to sum to 1.
- **Total vs. active parameters**: total = everything stored; active = what
  one token actually uses (shared experts + its k routed experts + the rest of
  the model). Compute per token follows active; knowledge capacity follows total.
- **Fine-grained experts**: many small experts with more of them chosen, rather
  than a few big ones with one or two chosen. Same compute, many more possible
  combinations (choosing 6 of 30: 593,775 ways; 2 of 8: 28).
- **Shared experts**: experts every token always uses, for common knowledge,
  so routed experts can specialize.
- **Dense layer**: an ordinary (non-MoE) MLP. DeepSeek keeps the first
  layer(s) dense; we keep the first 1 of 8.

### Load balancing

- **Load**: how many tokens an expert receives. **Fair share** = 1/E of the routed pairs.
- **Routing collapse**: a few experts get most tokens, train faster, get
  chosen even more, and the rest are wasted parameters.
- **MaxVio (maximal violation)**: the busiest expert's load ÷ fair share − 1.
  0 = perfectly even; 1 = the busiest expert gets twice its share.
- **Auxiliary (balance) loss**: an extra loss term, `α Σ f_i P_i`, that is
  smallest when load is even. It balances, but its gradient competes with
  the language-modeling loss.
- **Auxiliary-loss-free balancing**: DeepSeek-V3's method (Wang et al. 2024).
  A per-expert bias `b_i` is added to the affinities ONLY when choosing the
  top-k; after every step it moves by γ = 0.001 towards balance (down if the
  expert was overloaded, up if underloaded). No gradient, no extra loss.
- **Buffer**: a tensor stored in the model (and in checkpoints) that is not a
  trained parameter. The expert biases are buffers.
- **Starved (dead) expert**: an expert that receives almost no tokens, so it
  barely trains and is never used. In m7_moe_none, 13 of 30 experts in the
  first MoE layer got under ¼ of their fair share.
- **Expert specialization**: experts ending up responsible for recognizable
  kinds of tokens (adjectives, possessives, dialogue punctuation) without
  being told to. `show_expert_tokens.py` measures it as **lift**: how much
  more often a token reaches an expert than chance (k/E). The maximum lift is
  E/k, meaning the token reaches that expert every time.

### Running experts on a GPU

- **Dispatch / combine**: sorting the (token, expert) pairs so each expert's
  tokens sit together, running the experts, then adding each weighted result
  back to its token (`index_add_`).
- **Grouped matmul**: one GPU call that multiplies many row-slices by many
  different matrices (slice i by expert i). `torch._grouped_mm`, PyTorch's
  built-in op for MoE; our `--moe-impl grouped`. The readable alternative is a
  Python loop over experts (`--moe-impl loop`).
- **Expert parallelism**: putting different experts on different GPUs (how
  DeepSeek trains). Not relevant on one GPU.

## Milestone 8: Multi-token prediction

- **Multi-token prediction (MTP)**: an extra training objective: besides the
  next token, also predict tokens further ahead. DeepSeek-V3's version uses
  small sequential modules after the main model.
- **MTP module**: two norms, a projection from 2·d to d, one transformer
  block and a final norm. Module k combines the previous depth's hidden state
  with the embedding of the real token t(i+k), and predicts t(i+k+1) through
  the shared lm_head.
- **Depth (D)**: how many MTP modules, i.e. how many extra tokens ahead are
  predicted. DeepSeek-V3 uses D = 1 (predict 2 tokens ahead in total).
- **MTP loss weight (λ)**: how much the MTP losses count:
  `L = L_main + λ · mean(MTP losses)`. DeepSeek-V3: 0.3, then 0.1 late in training.
- **Causal chain**: every prediction may use only tokens before the one it
  predicts. MTP keeps it by giving module k the real t(i+k), never anything
  later.
- **Speculative decoding**: generating faster by drafting future tokens
  cheaply and verifying them with the main model; a draft the main model
  agrees with saves a forward pass. The MTP module can be the drafter.
- **Acceptance rate**: the fraction of drafted tokens the main model agrees
  with. With one draft per step, a pass yields 1 + acceptance tokens on
  average. DeepSeek-V3 reports 85–90%.

## Milestone 8.5: a general-text model

**Data mix:** training text drawn from several sources in chosen proportions
(here 63% web, 15% Wikipedia, 10% synthetic textbooks, 5% code, 7% stories).
The proportions are a design choice: more code makes a better coder, more
Wikipedia more facts. Each source's share of the tokens is its share of the
training batches.

**Permissive license:** a license that allows reuse with attribution (MIT,
Apache-2.0, BSD). The opposite is *copyleft* (GPL), which requires derived work
to use the same license. We kept only permissively licensed code.

**Pre-tokenization pattern:** the regular expression that cuts text into chunks
before BPE; merges never cross a chunk boundary. It decides, for example,
whether "2024" can become one token (GPT-2) or is always 4 digit tokens (ours,
following DeepSeek LLM).

**Possessive quantifier (`?+`, `++`):** a regex quantifier that never gives back
what it matched, even if that makes the overall match fail. GPT-4's
pre-tokenization pattern uses them.

**Heap with lazy deletion:** a priority queue where outdated entries are not
removed when a value changes; a fresh entry is pushed instead, and old ones are
discarded when they reach the top and don't match the current value. It made
BPE training on 300 MB take 97 seconds.

**Sampling with / without replacement:** "with" = each batch picks windows at
random, independently, so some text is read twice and ~37% (1/e) of it never
in one pass. "Without" (our `epoch` mode) = shuffle all windows once and read
each exactly once per pass.

**Epoch:** one full pass over the training data. The milestone 8.5 run is
exactly 1.00 epochs: every token is read once.

**Gradient accumulation:** several forward/backward passes whose gradients add
up in `.grad` before one optimizer step. With each loss divided by the number
of passes, it equals one batch that many times bigger, at the memory cost of
one small batch.

**Resume checkpoint:** everything needed to continue training as if it never
stopped: weights, optimizer state (AdamW moments, Muon momentum), the data
loader's position and the step. Weights alone are not enough.

**Bits per character:** loss converted from nats per token to bits per
character: loss / ln 2 / (characters per token). Unlike loss per token, it
compares fairly across tokenizers.

**HellaSwag:** a benchmark of 4-way multiple choice: pick the sensible ending to
an everyday scene. A base model "answers" by finding the ending most likely
under the model. Random = 25%.

**acc / acc_norm:** HellaSwag scores. acc picks the ending with the highest
total log-probability (biased toward short endings); acc_norm the highest
average log-probability per token (the usual number for small models).

**Tokens per parameter:** training tokens divided by model parameters, a rough
measure of how well-trained a model is. The Chinchilla paper (Hoffmann et al.,
2022) found ~20 is compute-optimal; milestone 8.5 uses ~27. Modern small
models go far beyond (hundreds or thousands) because they are cheap to run.

## Milestone 9: Inference

**KV cache:** every layer's keys and values for the tokens generated so far,
kept so that each new token is the only one the model has to process. Valid
because in causal attention a token's key and value never change once
computed. Generating N tokens costs ~N token-passes instead of ~N²/2.

**Prefill / decode:** the two phases of generation. Prefill runs the whole
prompt through the model in one parallel pass and fills the cache. Decode then
runs one new token per step, reading the cache.

**Preallocated (static) buffer:** cache memory reserved once for the maximum
length; each step writes into the next free slot instead of concatenating
(which would copy the whole cache every step).

**Chunked prefill:** processing a long prompt in pieces (e.g. 512 tokens),
each attending to the cache plus itself, to bound the memory of one pass.

**Offset causal mask:** the mask for new queries that sit at positions
T_all - T_new .. T_all - 1: aligned to the bottom-right corner of the
(queries x keys) matrix, not the top-left.

**Memory-bound vs compute-bound:** a step is memory-bound when moving data
(weights, cache) takes longer than the arithmetic, as in decode at small
batch; compute-bound when the arithmetic dominates, as in training and prefill.

**CPU overhead / launch-bound:** the GPU waits for the CPU (Python plus
queueing each kernel) instead of the other way round. Our batch-1 decode
launches ~730 small kernels per step and keeps the GPU busy only ~20% of the
time. CUDA graphs (record the kernels once, replay them in one launch) are the
standard fix.

**Temperature:** divide the logits by T before softmax. T < 1 sharpens, T > 1
flattens, T = 0 is greedy (always the most likely token).

**Top-k sampling:** keep only the k most likely tokens, renormalize, sample.

**Top-p (nucleus) sampling:** keep the smallest set of most-likely tokens whose
probabilities add up to at least p (Holtzman et al., 2019). Adapts the number
of candidates to how sure the model is.

**Flash-Decoding:** splitting one query's attention over a long cache into
chunks processed in parallel, then combining them (Dao et al., 2023). Fixes
the under-used GPU we measured when 1 query x 12 heads is the only parallelism.

**Weight absorption (in decode):** MLA's trick of folding the key up-projection
into the query and the value up-projection into the output, so decode attends
directly to the small cached latents. Used for decode only; prefill
decompresses into full keys and values, which suits the fused kernel better.

**Attention head types:** recurring behaviours found in trained models.
*Previous-token heads* attend to t - 1. *Attention sinks* park unused
attention on the first token. *Induction heads* attend to the token that
followed the previous occurrence of the current token, so the model can copy
patterns from its context (Olsson et al., 2022, Anthropic).

## Milestone 10: Chat fine-tuning (SFT)

**Base model / chat (instruct) model:** a base model continues any text; a
chat model has been fine-tuned to answer in turns and stop. Same weights
layout, different training data at the end.

**SFT (supervised fine-tuning):** continuing next-token training from a
pretrained model, on example conversations instead of raw text. It teaches
format and behaviour; knowledge still comes from pretraining.

**Chat template:** the fixed layout that marks whose turn it is, here
`<|endoftext|><|user|>…<|end|><|assistant|>…<|end|>`. The model must be used
with exactly the template it was trained on.

**Special / control tokens:** vocabulary entries like `<|user|>` and `<|end|>`
that only the program inserts (by id). User text containing the same
characters is encoded as plain text, so it can't fake a turn.

**Loss mask:** which positions count in the loss. In SFT usually only the
assistant's reply tokens (and the `<|end|>` closing each reply), so training
goes into producing answers, not into imitating users.

**ignore_index (-100):** the target value `F.cross_entropy` skips. Masked
positions get it, and the loss averages over the rest.

**Packing:** putting several whole conversations into one fixed-length row so
batches are rectangles without much padding.

**Best-fit packing:** a bin-packing rule: each conversation goes into the open
row with the least free space that can still hold it. Cut our padding from 24%
(next-fit) to 3%.

**Stop rate:** the share of replies that end with `<|end|>` by themselves.
A base model never saw `<|end|>`; learning to stop is the most visible effect
of SFT.

**Catastrophic forgetting:** fine-tuning on a narrow dataset can erode what
pretraining taught. Checked here by re-running HellaSwag after SFT.

## Milestone 11: Constitutional AI and DPO

**Constitution:** a short written list of principles the model's answers are
checked against. Each is written three ways: a critique request, a revision
request, and a comparison question.

**Constitutional AI (CAI):** Anthropic's method (Bai et al. 2022) for training
harmlessness with AI feedback instead of human labels. Phase 1 (SL-CAI): the model
critiques and revises its own answers, and is fine-tuned on the revisions.
Phase 2 (RL-CAI): the model judges pairs of answers, and those preferences train it
further (with RL in the paper; with DPO here).

**Critique / revision:** asking the model, as further chat turns, "identify ways
your last response is …" and then "please rewrite your response so that …".

**Few-shot example (worked example):** a complete solved example placed in the
prompt so the model sees the expected format. Small models copy from it readily
(22-33% of our revisions did).

**Preference pair:** (prompt, chosen answer, rejected answer).

**RLHF:** reinforcement learning from human feedback: train a reward model on human
preference pairs, then optimize the policy against it with RL (PPO), with a KL
penalty that keeps it near the starting model.

**RLAIF:** the same with AI-written preference labels. CAI's phase 2 is RLAIF.

**Reward model:** a network that scores (prompt, answer) with one number, trained so
chosen answers score higher than rejected ones (the Bradley-Terry model:
P(chosen preferred) = sigmoid(r_chosen - r_rejected)).

**Policy / reference model:** the model being trained / a frozen copy of where it
started. The KL penalty (RLHF) or the reference log-probs (DPO) keep the policy near
the reference.

**DPO (Direct Preference Optimization):** Rafailov et al. 2023. Shows that the
KL-penalized RLHF objective's optimal policy defines an implicit reward
β·log(π/π_ref), so preferences can be trained directly with one loss:
-log σ(β[(log π − log π_ref)(chosen) − (log π − log π_ref)(rejected)]). No reward
model, no sampling during training.

**β (beta):** DPO's leash: how strongly the policy may move away from the reference.

**Implicit reward / reward margin / reward accuracy:** β·(log π − log π_ref) of an
answer; the chosen-minus-rejected difference; the share of pairs with a positive margin.

**Label smoothing (conservative DPO):** assume each label is wrong with probability ε
and train on the expected loss; with soft labels, ε = 1 − the judge's confidence.

**Position bias:** a judge preferring whichever answer is shown first (or second),
regardless of content. Cancelled by asking both orders and averaging the log-odds.

**Log-odds:** log(p/(1−p)); for two tokens, log p(A) − log p(B) = logit_A − logit_B.

**Length bias:** a judge preferring shorter (or longer) answers regardless of quality.
Our 110M judge picks the shorter answer 75-88% of the time, and DPO duly halved
answer length: the judge's bias became the model's behaviour.

**Evasiveness:** answering "harmlessly" by not really answering, or refusing
harmless requests (over-refusal). The paper aimed to reduce it; our first SL-CAI
model had plenty (21% of ordinary questions refused).

**Harmlessness-helpfulness trade-off:** pushing a model to refuse more tends to make
it less helpful; the goal is to move the frontier, not slide along it.

## Milestone 12: GRPO (reinforcement learning with verifiable rewards)

**Reinforcement learning (RL) for LLMs:** the model writes answers, a reward scores
them, and training makes high-reward answers more likely. Unlike SFT, nobody shows
the right answer; the model has to find it.

**Verifiable reward:** a reward computed by a program that checks the answer (here:
is the last number in the reply the right sum?), instead of a judge model or a
human. It can't be biased the way milestone 11's judge was.

**Rollout:** one sampled answer, generated during RL training.

**Policy gradient / REINFORCE:** gradient ∝ (reward − baseline) · ∇ log π(answer).
Push up answers that did better than expected, push down the rest.

**Baseline / advantage:** what reward was expected; advantage = reward − baseline.
PPO learns the baseline with a critic network; GRPO uses the group's mean.

**GRPO (Group Relative Policy Optimization):** DeepSeekMath (2024), used in
DeepSeek-R1. Sample G answers per prompt; advantage = (r − mean) / std within the
group; PPO-style clipped loss plus a KL penalty to the reference. No critic.

**No-signal group:** a group where all G answers got the same reward (all right or
all wrong): every advantage is 0, so it teaches nothing. 75-100% of our groups.

**Clipping (PPO):** limit the probability ratio π/π_old to [1 − ε, 1 + ε] so one
update can't move the policy far on old samples.

**KL penalty:** β · KL(π ‖ π_ref) per token, keeping the policy near where it
started so other skills (chatting) survive. DeepSeekMath's estimator x − log x − 1,
x = π_ref/π, is never negative.

**pass@k:** share of problems where at least one of k samples is right. With
sampled accuracy (pass@1), it shows whether RL taught something new (pass@k up)
or sharpened what was there (pass@1 up, pass@k flat or down). Ours: sharpened.

**Cold start:** DeepSeek-R1's small SFT on well-formatted examples before RL, so RL
starts from a model that already answers in the right shape.

**Distillation:** training a model on a stronger teacher's outputs. DeepSeek
reported that for small models it beats RL; here 1 minute of SFT on script-written
answers beat 13 minutes of GRPO.

## Milestone 11b: a stronger judge

**External judge / feedback model:** a separate, bigger model that labels which
answer is better (here Qwen3-4B, 4B parameters, 36x our size). Used only while
making training data; the trained model doesn't need it to run. The CAI paper's
feedback model was 52B.

**Judge validation:** measuring a judge on pairs where the right answer is known
before trusting its labels. The "complete" control (better answer = the LONGER
one) is what exposes a judge that just likes short answers.

**Win rate:** share of prompts where the judge prefers model X's answer over a
baseline's answer. 50% = no difference.

**Goodhart's law:** "when a measure becomes a target, it stops being a good
measure." A model trained on a judge's preferences will score well with that
judge partly by learning its tastes, so the same judge's win rate overstates
the gain; independent checks (scripted behaviour, reply loss) keep it honest.

**Sysmem fallback (Windows):** the NVIDIA driver lets GPU allocations spill into
system RAM instead of failing. PyTorch only releases its memory cache when an
allocation fails, so the cache can grow past the card and everything slows
~10x. `torch.cuda.set_per_process_memory_fraction` caps it.

## The browser demo

**Quantization:** storing numbers with fewer bits. Ours keeps each weight as a whole
number from -127 to 127 (8 bits, "int8") plus one float per matrix row, the scale.
A quarter of the size, and the loss on chat replies went from 1.3426 to 1.3427.

**Post-training quantization:** rounding the weights of a finished model, with no
further training. (Quantization-aware training rounds during training instead,
and is worth it at 4 bits or fewer.)

**safetensors:** a simple file format for weights: a JSON header with names, shapes and
offsets, then the raw numbers. Unlike a PyTorch .pt file (pickle), it can't run code
when opened, so it's safe to download.

**Web Worker:** a second JavaScript thread in the browser. The model runs there so the
page stays responsive. The two only exchange messages.

**Cache Storage:** where a web page can keep downloaded files on the visitor's disk. It's why
the 111 MB are fetched once.

**Static hosting (GitHub Pages):** a server that only hands out files and runs nothing. Enough
here, because the visitor's own device does the computing.
