"""
Multi-head Latent Attention (MLA), from DeepSeek-V2 (2024), also used in DeepSeek-V3.

THE PROBLEM
    When a model generates text, every new token attends to every earlier
    token, so the keys and values of all earlier tokens are kept in a KV
    cache. Standard attention stores 2 * n_head * head_dim numbers per token
    per layer (768 for our small model). At long context and many users,
    that cache, not the weights, is what fills GPU memory.

THE IDEA: cache a small latent, rebuild keys and values from it
    For each token, compress the hidden state h (d_model numbers) into one
    small latent vector c_KV (d_c numbers, e.g. 96), and rebuild every head's
    key and value from it with "up" projections:

        c_KV   = RMSNorm(W_DKV h)               (d_c)        <- cached
        k_C    = W_UK c_KV                      (n_head * head_dim)
        v      = W_UV c_KV                      (n_head * head_dim)

    This is a low-rank factorization: W_UK W_DKV is a (n_head*head_dim x d_model)
    matrix of rank at most d_c. The bet is that keys and values don't need
    their full 768 independent numbers per token.

WEIGHT ABSORPTION: why the cache can stay small
    A naive implementation would decompress the cached latents back into full
    keys every step, which saves memory but wastes compute. Instead, note that
    for one head (row vectors):

        q · k_C  =  q · (W_UK c)  =  (W_UKᵀ q) · c

    so W_UK can be multiplied into the QUERY once, and the scores computed
    straight against the cached latents. Likewise the output
    W_O (Σ_s a_s W_UV c_s) = (W_O W_UV)(Σ_s a_s c_s): W_UV folds into W_O.
    Full keys and values are never built at inference.
    `attention_from_cache` below does exactly this; a test checks it matches
    the ordinary forward pass.

DECOUPLED RoPE: why there are extra "rope" dimensions
    RoPE rotates each key by a position-dependent matrix R_s:
        q · (R_s W_UK c_s)
    Now R_s sits between W_UK and the query, and it's different for every
    position s, so W_UK can no longer be absorbed into the query. DeepSeek's
    fix: keep the content part free of RoPE, and carry position in a few
    extra dimensions that ARE rotated:

        q_R  = RoPE(W_QR h)       (n_head * d_R)   one per head
        k_R  = RoPE(W_KR h)       (d_R)            ONE for all heads  <- cached
        score(t, s) = [q_C ; q_R]_t · [k_C ; k_R]_s / sqrt(head_dim + d_R)

    The cache per token per layer is d_c + d_R numbers (DeepSeek-V2:
    512 + 64 = 576, vs 2 * 128 * 128 = 32768 for standard attention with its
    128 heads).

QUERY COMPRESSION (optional, mla_q_rank > 0)
    DeepSeek also compresses queries, c_Q = RMSNorm(W_DQ h), q = W_UQ c_Q.
    That saves activation memory in training, NOT cache (queries aren't
    cached). DeepSeek-V2-Lite skips it; at our size it only adds a layer.

THE NORMS
    The RMSNorm on c_KV (and on c_Q) isn't in the V2 paper's equations but is
    in DeepSeek's released code, and the V3 paper mentions "additional RMSNorm
    layers after the compressed latent vectors". The cache stores c_KV after
    this norm.

Training uses the decompressed form (full k and v, then normal attention).
That's what DeepSeek does too: absorption only pays off when generating.
"""

import torch
import torch.nn as nn

from llm.attention import attention_to_cache, causal_attention
from llm.norms import RMSNorm
from llm.rope import RotaryEmbedding


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim        # content dims per head, for q, k and v
        self.rope_dim = config.mla_rope_dim    # d_R
        self.kv_rank = config.mla_kv_rank      # d_c
        self.q_rank = config.mla_q_rank        # d_c' (0 = off)
        self.attention_impl = config.attention_impl
        d_model = config.d_model
        content_width = self.n_head * self.head_dim

        # --- queries ---
        query_source_dim = d_model
        if self.q_rank > 0:
            self.query_down = nn.Linear(d_model, self.q_rank, bias=config.bias)    # W_DQ
            self.query_latent_norm = RMSNorm(self.q_rank)
            query_source_dim = self.q_rank
        self.query_content = nn.Linear(query_source_dim, content_width, bias=config.bias)             # W_UQ (or W_Q)
        self.query_rope = nn.Linear(query_source_dim, self.n_head * self.rope_dim, bias=config.bias)  # W_QR

        # --- keys and values ---
        self.kv_down = nn.Linear(d_model, self.kv_rank, bias=config.bias)          # W_DKV
        self.kv_latent_norm = RMSNorm(self.kv_rank)
        # No bias on the up-projections, as in DeepSeek. A key bias would add
        # q·b to every score of a query equally, and softmax ignores a
        # constant shift, so it would do nothing. (A value bias could be
        # folded into the output projection's bias.) Leaving them out also
        # keeps weight absorption exact and simple.
        self.key_up = nn.Linear(self.kv_rank, content_width, bias=False)    # W_UK
        self.value_up = nn.Linear(self.kv_rank, content_width, bias=False)  # W_UV
        self.key_rope = nn.Linear(d_model, self.rope_dim, bias=config.bias)  # W_KR, shared by all heads

        self.rotary = RotaryEmbedding(self.rope_dim, config.context_length, base=config.rope_base)

        # W_O: mixes the concatenated heads back into the residual stream.
        self.output_projection = nn.Linear(content_width, d_model, bias=config.bias)

    # ------------------------------------------------------------------
    # The pieces
    # ------------------------------------------------------------------

    def compress(self, x, start_position=0):
        """
        Everything the KV cache stores for these tokens:
            latent    (B, T, d_c)       c_KV, after its RMSNorm
            rope_key  (B, 1, T, d_R)    k_R, already rotated to its position
        The 1 is a "head" axis of size one: k_R is shared by every head.
        """
        latent = self.kv_latent_norm(self.kv_down(x))
        rope_key = self.key_rope(x).unsqueeze(1)
        rope_key = self.rotary(rope_key, start_position)
        return latent, rope_key

    def queries(self, x, start_position=0):
        """Content and (rotated) RoPE queries, (B, H, T, head_dim) and (B, H, T, d_R)."""
        batch, seq_len, _ = x.shape
        source = x
        if self.q_rank > 0:
            source = self.query_latent_norm(self.query_down(x))
        q_content = self.query_content(source).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        q_rope = self.query_rope(source).view(batch, seq_len, self.n_head, self.rope_dim).transpose(1, 2)
        q_rope = self.rotary(q_rope, start_position)
        return q_content, q_rope

    # ------------------------------------------------------------------
    # Training / full-sequence path: decompress, then ordinary attention
    # ------------------------------------------------------------------

    def decompress(self, latent, rope_key):
        """
        Rebuild every head's full key and value from cached-form entries.
        latent (B, T, d_c), rope_key (B, 1, T, d_R)  ->  k (B, H, T, hd + dR), v (B, H, T, hd).
        The key is content and RoPE parts glued together, so ONE dot product
        with q = [q_C ; q_R] gives q_C·k_C + q_R·k_R. The shared k_R is
        broadcast to every head (.expand makes a view, no copy).
        """
        batch, seq_len, _ = latent.shape
        k_content = self.key_up(latent).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = self.value_up(latent).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = torch.cat([k_content, rope_key.expand(-1, self.n_head, -1, -1)], dim=-1)
        return k, v

    def _merge_heads(self, out):
        batch, _, seq_len, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.n_head * self.head_dim)
        return self.output_projection(out)

    def forward(self, x, return_weights=False):
        q_content, q_rope = self.queries(x)
        q = torch.cat([q_content, q_rope], dim=-1)          # (B, H, T, hd + dR)
        k, v = self.decompress(*self.compress(x))
        # Scale is 1/sqrt(head_dim + d_R): causal_attention uses q's width.
        out, weights = causal_attention(q, k, v, self.attention_impl, return_weights)
        out = self._merge_heads(out)
        if return_weights:
            return out, weights
        return out

    # ------------------------------------------------------------------
    # Generation path: attention straight from the cache (weight absorption)
    # ------------------------------------------------------------------

    def attention_from_cache(self, x_new, latent_cache, rope_key_cache, mask=None):
        """
        Attention output for the NEWEST tokens, using only the cache.

        x_new:          (B, T_new, d_model) hidden states of the new tokens
        latent_cache:   (B, T_all, d_c)     c_KV for every token so far, new ones included
        rope_key_cache: (B, 1, T_all, d_R)  k_R for every token so far

        The new tokens sit at positions T_all - T_new .. T_all - 1. No full
        key or value is ever built: W_UK is applied to the queries and W_UV
        after the weighted average, both in the small d_c space.
        Milestone 6 used it to prove that d_c + d_R numbers per token really
        are enough; milestone 9's forward_cached uses it to generate.
        mask: optional (B, 1, T_new, T_all) bool from KVCache.attention_mask
        (left-padded batches, milestone 11); it replaces the causal mask.
        """
        batch, new_len, _ = x_new.shape
        total_len = latent_cache.size(1)
        start = total_len - new_len

        q_content, q_rope = self.queries(x_new, start_position=start)  # (B, H, Tn, hd), (B, H, Tn, dR)

        # nn.Linear stores its weight as (out, in) = (H * head_dim, d_c).
        # Rows h*head_dim .. (h+1)*head_dim - 1 belong to head h, so a view
        # gives one (head_dim x d_c) matrix per head.
        key_up_per_head = self.key_up.weight.view(self.n_head, self.head_dim, self.kv_rank)
        value_up_per_head = self.value_up.weight.view(self.n_head, self.head_dim, self.kv_rank)

        # Absorb W_UK into the query: q_C · (W_UK c) = (W_UKᵀ q_C) · c.
        # (B, H, Tn, hd) x (H, hd, dc) -> (B, H, Tn, dc)
        q_absorbed = torch.einsum("bhtd,hdc->bhtc", q_content, key_up_per_head)

        # Scores against the cache. Content part: queries in latent space
        # against the latents (shared by all heads). RoPE part: against the
        # one shared rotated key.
        content_scores = torch.einsum("bhtc,bsc->bhts", q_absorbed, latent_cache)
        rope_scores = torch.einsum("bhtr,bsr->bhts", q_rope, rope_key_cache[:, 0])
        scores = (content_scores + rope_scores) / (self.head_dim + self.rope_dim) ** 0.5

        # Causal mask with an offset: new token i (position start + i) may see 0..start + i.
        query_positions = torch.arange(start, total_len, device=x_new.device).unsqueeze(1)  # (Tn, 1)
        key_positions = torch.arange(total_len, device=x_new.device).unsqueeze(0)          # (1, T_all)
        if mask is None:
            scores = scores.masked_fill(key_positions > query_positions, float("-inf"))
        else:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(latent_cache.dtype)

        # Weighted average of the LATENTS (d_c numbers), then W_UV per head.
        # Σ_s a_s (W_UV c_s) = W_UV (Σ_s a_s c_s): same result, fewer numbers.
        latent_out = torch.einsum("bhts,bsc->bhtc", weights, latent_cache)       # (B, H, Tn, dc)
        out = torch.einsum("bhtc,hdc->bhtd", latent_out, value_up_per_head)      # (B, H, Tn, hd)
        # (In a production kernel W_UV would be pre-multiplied into W_O once.)

        out = out.transpose(1, 2).contiguous().view(batch, new_len, self.n_head * self.head_dim)
        return self.output_projection(out)

    def forward_cached(self, x_new, cache, layer_index):
        """
        Generation path (milestone 9): compress the new tokens and store their
        latents and RoPE keys (d_c + d_R numbers per token). Then, as DeepSeek
        does, attend in one of two ways:

        DECODE (one new token): weight absorption, straight from the latents.
            Full keys and values never exist, and each step reads only the
            small cache. This is where MLA's saving pays off.
        PREFILL (several new tokens): decompress the cached latents into full
            keys and values, then use the fast fused attention kernel. With
            many queries at once, absorption would build a (queries x keys)
            score matrix per head in float32 outside any fused kernel: at a
            16K context, a 512-token chunk took 2.7 s that way (docs/09 §7).
            The full keys are temporary; the cache stays small.
        """
        start = cache.length
        mask = cache.attention_mask(x_new.size(1))   # None unless the batch is left-padded
        latent_new, rope_key_new = self.compress(x_new, start_position=start)
        latent_all, rope_key_all = cache.store(layer_index, [latent_new, rope_key_new])
        if x_new.size(1) == 1:
            return self.attention_from_cache(x_new, latent_all, rope_key_all, mask)
        q_content, q_rope = self.queries(x_new, start_position=start)
        q = torch.cat([q_content, q_rope], dim=-1)
        k, v = self.decompress(latent_all, rope_key_all)
        return self._merge_heads(attention_to_cache(q, k, v, mask))

    # ------------------------------------------------------------------
    # KV cache bookkeeping
    # ------------------------------------------------------------------

    def cache_entries(self, x):
        """What a KV cache would store for these tokens: (latent, rope_key)."""
        return self.compress(x)

    def kv_cache_numbers_per_token(self):
        """Numbers stored per token in this layer: the latent plus the shared RoPE key."""
        return self.kv_rank + self.rope_dim

    def attention_widths(self):
        """(total query/key width, total value width) over all heads, for FLOP counting."""
        return self.n_head * (self.head_dim + self.rope_dim), self.n_head * self.head_dim
