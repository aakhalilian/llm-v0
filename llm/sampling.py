"""
Generating text from a trained model.

The model outputs a score (logit) for every token in the vocabulary. Generation
is a loop: turn the scores into probabilities, pick one token, append it,
repeat.

TWO WAYS TO RUN THE MODEL (milestone 9)
  use_cache=True   (default) prefill the prompt once, then feed ONE new token
                   per step; earlier keys and values come from the KV cache
                   (kv_cache.py). N new tokens cost ~N token-passes.
  use_cache=False  milestone 3's version: re-run the whole sequence every
                   step, ~N²/2 token-passes. Kept to check the cache against
                   (same tokens with greedy decoding) and for the benchmark.

THREE WAYS TO SHAPE THE CHOICE (each a function below, applied in this order)
  temperature  divide the logits by T before softmax. T < 1 sharpens the
               distribution (safer, more repetitive); T > 1 flattens it (more
               surprising, more mistakes); T = 0 means always pick the most
               likely token (greedy).
  top_k        keep only the k most likely tokens.
  top_p        "nucleus sampling" (Holtzman et al., 2019): keep the SMALLEST
               set of most-likely tokens whose probabilities add up to at
               least p. When the model is sure, that's 1-2 tokens; when it's
               unsure, hundreds. A fixed k can't adapt like that.

Every filter works by setting removed tokens' logits to -inf, which softmax
turns into probability exactly 0; the rest are renormalized automatically.
"""

import torch


# ---------------------------------------------------------------------------
# Choosing the next token
# ---------------------------------------------------------------------------

def top_k_filter(logits, k):
    """Keep the k largest logits in each row, set the rest to -inf. logits: (B, V)."""
    kth_largest = torch.topk(logits, k, dim=-1).values[:, -1:]   # (B, 1): the k-th largest value
    return logits.masked_fill(logits < kth_largest, float("-inf"))


def top_p_filter(logits, p):
    """
    Keep the smallest set of most-likely tokens whose probabilities sum to >= p.

    Example, probabilities sorted:  0.50  0.30  0.15  0.05,  p = 0.75
      cumulative sum:               0.50  0.80  0.95  1.00
      sum of the tokens BEFORE:     0.00  0.50  0.80  0.95
      keep while "before" < p:       yes   yes    no    no
    The first two already reach 0.80 >= 0.75, so the rest go. The most likely
    token is always kept ("before" is 0 for it), whatever p is.
    """
    sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
    sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
    cumulative = sorted_probabilities.cumsum(dim=-1)
    probability_before = cumulative - sorted_probabilities
    remove_sorted = probability_before >= p                     # (B, V), in sorted order
    # Put the decisions back in vocabulary order: remove[b, sorted_indices[b, j]] = remove_sorted[b, j].
    remove = torch.zeros_like(remove_sorted).scatter(-1, sorted_indices, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def choose_next_token(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: (B, V) for the last position. Returns (B, 1) token ids."""
    logits = logits.float()   # softmax and sorting in float32
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)              # greedy
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None and top_p < 1.0:
        logits = top_p_filter(logits, top_p)
    probabilities = torch.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)       # one random draw per row


# ---------------------------------------------------------------------------
# The generation loop
# ---------------------------------------------------------------------------

def next_token_logits(model, token_ids, cache=None):
    """
    The model's logits for the position right after token_ids: (B, V).

    Without a cache: run the whole sequence (its most recent context_length
    tokens) through the model and keep the last position's logits.

    With a cache, which holds every token except (usually) the newest:
      - empty cache (the first call):  PREFILL, the whole prompt in one pass.
      - otherwise:                     DECODE, just the newest token.
      - full cache (context_length tokens stored): the model can't see more,
        so start over: empty the cache and prefill it with the most recent
        HALF a context. That leaves room for another half context of cheap
        decode steps before the next restart. (Without a cache the window
        slides by one token every step instead; the two give slightly
        different text past the context length, never before it.)
    """
    context_length = model.config.context_length
    if cache is None:
        logits, _ = model(token_ids[:, -context_length:])
        return logits[:, -1]
    if cache.length == context_length:
        cache.reset()
        return model.forward_cached(token_ids[:, -(context_length // 2):], cache)[:, -1]
    if cache.length == 0:
        return model.forward_cached(token_ids[:, -context_length:], cache)[:, -1]
    return model.forward_cached(token_ids[:, -1:], cache)[:, -1]


@torch.no_grad()
def generate(model, token_ids, max_new_tokens, temperature=1.0, top_k=None, stop_token_id=None,
             top_p=None, use_cache=True):
    """
    token_ids: (B, T) int64 prompt on the model's device.
    Returns (B, T + new) ids. Stops early once every row has produced stop_token_id.
    """
    model.eval()
    cache = model.new_cache() if use_cache else None
    finished = torch.zeros(token_ids.size(0), dtype=torch.bool, device=token_ids.device)

    logits = next_token_logits(model, token_ids, cache)   # with a cache, this is the prefill
    for step in range(max_new_tokens):
        new_token = choose_next_token(logits, temperature, top_k, top_p)   # (B, 1)
        token_ids = torch.cat([token_ids, new_token], dim=1)

        if stop_token_id is not None:
            finished = finished | (new_token.squeeze(1) == stop_token_id)
            if bool(finished.all()):
                break
        if step < max_new_tokens - 1:   # no need to predict after the last token
            logits = next_token_logits(model, token_ids, cache)
    return token_ids


# ---------------------------------------------------------------------------
# Many prompts of different lengths at once (milestone 11)
# ---------------------------------------------------------------------------

@torch.no_grad()
def prefill_batch(model, prompts, room_after=0, pad_id=0):
    """
    Run many prompts of different lengths through the model in one batch.

    prompts: list of lists of token ids. They are LEFT-padded to a common
    length, and the KV cache masks the filler slots (KVCache.set_padding),
    so each row gets exactly the result it would get alone (up to rounding).
    room_after: how many tokens will be appended afterwards (checked against
    the context length).
    Returns (logits, cache): logits (B, V) for the position after each
    prompt's last token, and the filled cache to continue from.
    Used by generate_batch, and by the AI judge (ai_feedback.py), which only
    needs these last-position logits.
    """
    if model.config.position == "learned":
        raise ValueError("left padding is only exact with RoPE (relative positions); this model uses learned ones")
    model.eval()
    device = next(model.parameters()).device
    longest = max(len(prompt) for prompt in prompts)
    if longest + room_after > model.config.context_length:
        raise ValueError(f"prompt of {longest} tokens + {room_after} new > context {model.config.context_length}")

    batch = len(prompts)
    token_ids = torch.full((batch, longest), pad_id, dtype=torch.long, device=device)
    is_padding = torch.ones(batch, longest, dtype=torch.bool, device=device)
    for row, prompt in enumerate(prompts):
        token_ids[row, longest - len(prompt):] = torch.tensor(prompt, dtype=torch.long, device=device)
        is_padding[row, longest - len(prompt):] = False

    cache = model.new_cache()
    cache.set_padding(is_padding)
    logits = model.forward_cached(token_ids, cache, last_only=True)[:, -1]
    return logits, cache


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens, temperature=1.0, top_k=None, top_p=None, stop_token_id=None,
                   pad_id=0):
    """
    Generate a reply for each prompt in one batch.

    prompts: list of lists of token ids, any lengths.
    Returns a list of (new_ids, stopped) pairs, one per prompt: the generated
    ids up to (not including) stop_token_id, and whether the stop token came
    before max_new_tokens ran out.

    Every row gets exactly the tokens generate() would give it alone (up to
    bf16 rounding): see prefill_batch. This is how milestone 11 writes
    hundreds of thousands of tokens: at batch 64 the GPU makes ~60x more
    tokens per second than at batch 1 (docs/09 §6).

    Unlike generate(), there's no sliding past the context window: every
    prompt plus max_new_tokens must fit in context_length.
    """
    logits, cache = prefill_batch(model, prompts, room_after=max_new_tokens, pad_id=pad_id)
    batch = len(prompts)
    new_tokens = []
    finished = torch.zeros(batch, dtype=torch.bool, device=logits.device)
    for step in range(max_new_tokens):
        next_token = choose_next_token(logits, temperature, top_k, top_p)    # (B, 1)
        new_tokens.append(next_token)
        if stop_token_id is not None:
            finished = finished | (next_token.squeeze(1) == stop_token_id)
            if bool(finished.all()):
                break
        if step < max_new_tokens - 1:
            logits = model.forward_cached(next_token, cache)[:, -1]          # decode, all rows in lockstep

    # Rows that finished early kept generating (the batch moves together);
    # cut each row at its first stop token.
    generated = torch.cat(new_tokens, dim=1).tolist()
    results = []
    for row_ids in generated:
        if stop_token_id is not None and stop_token_id in row_ids:
            results.append((row_ids[:row_ids.index(stop_token_id)], True))
        else:
            results.append((row_ids, False))
    return results
