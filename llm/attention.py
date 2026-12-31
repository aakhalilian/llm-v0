"""
Causal multi-head self-attention.

For every position t, attention builds a weighted average of information
from positions 0..t. The weights come from how well t's QUERY matches each
earlier position's KEY:

    Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(head_dim) + mask) V

  - Q = x W_q   "what am I looking for?"
  - K = x W_k   "what do I contain?"
  - V = x W_v   "what do I pass along if you attend to me?"
  - mask        0 where allowed, -inf for future positions (so softmax gives them 0)

Multi-head: instead of one attention over d_model = 384 dimensions, we run
n_head = 6 smaller ones over 64 dimensions each, in parallel. Each head can
learn a different kind of relationship (e.g. "previous token", "the
character's name", "the opening quote mark"). Their outputs are concatenated
and mixed by one more linear layer, W_o.

Milestone 4 options (ModelConfig flags):
  position = "rope"  rotate Q and K by their positions (see rope.py)
  qk_norm = True     RMSNorm each head's Q and K before the dot product

Milestone 6 option:
  n_kv_head < n_head   grouped-query attention (GQA, Ainslie et al. 2023).
      Every query head still exists, but groups of n_head / n_kv_head query
      heads SHARE one key head and one value head. Only the K/V heads are
      stored in the KV cache during generation, so the cache shrinks by
      n_head / n_kv_head. n_kv_head = 1 is multi-query attention (MQA,
      Shazeer 2019). This is what Llama 2/3 use. In milestone 6 it is the
      comparison for MLA at the same cache size.

The KV cache (milestone 9): when generating, each new token needs the keys
and values of every earlier token. Recomputing them is wasteful, so
`forward_cached` stores them in a KVCache (kv_cache.py) and computes q, k, v
only for the new tokens. `kv_cache_numbers_per_token` and `cache_entries` say
exactly what is stored, so milestone 6 could measure it before the cache existed.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.norms import RMSNorm
from llm.rope import RotaryEmbedding


def causal_attention(q, k, v, attention_impl="sdpa", return_weights=False):
    """
    softmax(q kᵀ / sqrt(q's last dim) + causal mask) v, for every head at once.

    q, k: (B, H, T, d_qk)    v: (B, H, T, d_v)    ->  out (B, H, T, d_v)
    d_qk and d_v may differ (MLA uses 96 and 64). The scale always uses the
    query/key width, since that's the length of the dot products.

    Returns (out, weights); weights is (B, H, T, T) on the manual path, else None.
    Shared by standard attention and MLA (mla.py).
    """
    if attention_impl == "sdpa" and not return_weights:
        # Same math as below, fused into one memory-efficient kernel.
        return F.scaled_dot_product_attention(q, k, v, is_causal=True), None

    seq_len = q.size(-2)
    # Scores: how well each query matches each key. (B, H, T, d) @ (B, H, d, T) -> (B, H, T, T)
    scores = q @ k.transpose(-2, -1)
    # Divide by sqrt(d_qk). A dot product of two random 64-dim vectors
    # has a spread that grows like sqrt(64) = 8; without this, softmax would
    # be nearly one-hot and its gradients tiny.
    scores = scores / math.sqrt(q.size(-1))
    # Forbid looking at the future: True where position t may look at s (s <= t).
    # -inf becomes exactly 0 after softmax.
    allowed = torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~allowed, float("-inf"))
    # Softmax over the keys (last dim): each row becomes weights summing to 1.
    # Done in float32 for accuracy, then back to the working dtype.
    weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    # Weighted average of the values. (B, H, T, T) @ (B, H, T, d_v) -> (B, H, T, d_v)
    out = weights @ v
    return out, weights


def attention_to_cache(q, k, v, mask=None):
    """
    Attention for NEW queries against ALL cached keys and values (milestone 9).

    q: (B, H, T_new, d_qk)    k: (B, H, T_all, d_qk)    v: (B, H, T_all, d_v)

    The new queries are the LAST T_new positions: new query i sits at
    position T_all - T_new + i and may see keys 0 .. T_all - T_new + i.
    Three cases:
      - T_new == 1 (one decode step): the new token may see everything
        stored, so no mask is needed at all.
      - T_new == T_all (prefill of an empty cache): the ordinary causal mask.
      - otherwise (a chunk appended to a non-empty cache): an explicit mask.
        SDPA's is_causal=True would be wrong here: it aligns the triangle to
        the TOP-LEFT corner (query 0 sees key 0 only), but our query 0 sits
        at position T_all - T_new, so the triangle must align bottom-right.

    GQA/MQA (k and v have fewer heads than q): see grouped_attention_to_cache.

    mask: optional (B, 1, T_new, T_all) bool, True = may attend, from
    KVCache.attention_mask when the batch is left-padded (milestone 11). It
    already includes the causal rule, so it replaces all three cases.
    """
    if k.size(1) != q.size(1):
        return grouped_attention_to_cache(q, k, v, mask)
    if mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    new_length, total_length = q.size(-2), k.size(-2)
    if new_length == 1:
        return F.scaled_dot_product_attention(q, k, v)
    if new_length == total_length:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=offset_causal_mask(new_length, total_length, q.device))


def offset_causal_mask(new_length, total_length, device):
    """(T_new, T_all) bool, True = may attend: new query i (position T_all - T_new + i) sees keys 0..its position."""
    query_positions = torch.arange(total_length - new_length, total_length, device=device).unsqueeze(1)
    key_positions = torch.arange(total_length, device=device).unsqueeze(0)
    return key_positions <= query_positions


def grouped_attention_to_cache(q, k, v, padding_mask=None):
    """
    GQA/MQA attention against the cache WITHOUT copying the shared K/V heads.

    q: (B, n_head, T_new, d)    k, v: (B, n_kv_head, T_all, d)

    The training path copies each K/V head to its group (repeat_interleave).
    Against a cache that would rebuild full-size keys and values from ALL
    stored tokens at every step: at 32K tokens, 1.2 GB of copying per step,
    undoing the point of a smaller cache. (SDPA's enable_gqa=True avoids the
    copy, but on our PyTorch build it falls back to the slow reference
    implementation, 10x slower in prefill. Measured in docs/09 §7.)

    The trick: query heads 0..g-1 all use K/V head 0, heads g..2g-1 use K/V
    head 1, and so on (g = group size). So regroup the queries as
    n_kv_head "heads" of g * T_new queries each:
        q (B, n_head, T_new, d) -> (B, n_kv_head, g * T_new, d)
    Rows inside a group are ordered (query head, position). Every query in a
    group meets the same keys, so one ordinary attention call per K/V head
    does the job. A causal mask, when needed, is repeated once per query head.
    padding_mask: optional (B, 1, T_new, T_all), see attention_to_cache; it
    is repeated the same way.
    """
    batch, n_head, new_length, head_dim = q.shape
    n_kv_head, total_length = k.size(1), k.size(-2)
    group_size = n_head // n_kv_head
    # reshape, not view: q is a transposed (non-contiguous) tensor, so this
    # copies it, but q is only T_new tokens long, unlike the cache.
    grouped_queries = q.reshape(batch, n_kv_head, group_size * new_length, head_dim)
    mask = None
    if padding_mask is not None:
        mask = padding_mask.repeat(1, 1, group_size, 1)            # (B, 1, g * T_new, T_all)
    elif new_length > 1:
        mask = offset_causal_mask(new_length, total_length, q.device).repeat(group_size, 1)
    out = F.scaled_dot_product_attention(grouped_queries, k, v, attn_mask=mask)
    return out.reshape(batch, n_head, new_length, head_dim)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.kv_heads
        self.head_dim = config.head_dim
        self.attention_impl = config.attention_impl

        # QK-norm: one RMSNorm (over head_dim) for all query heads, one for all
        # key heads. Normalizing caps how large q·k can get, so softmax can't
        # saturate into one-hot and destabilize training.
        self.qk_norm = config.qk_norm
        if self.qk_norm:
            self.query_norm = RMSNorm(config.head_dim)
            self.key_norm = RMSNorm(config.head_dim)

        self.rotary = None
        if config.position == "rope":
            self.rotary = RotaryEmbedding(config.head_dim, config.context_length, base=config.rope_base)

        kv_width = self.n_kv_head * self.head_dim
        self.fused_qkv = self.n_kv_head == self.n_head
        if self.fused_qkv:
            # Plain MHA. One Linear computes Q, K and V together (3 * d_model
            # outputs): one big matmul is faster on a GPU than three small ones.
            # Mathematically it's identical to three separate W_q, W_k, W_v
            # matrices stacked side by side. (Kept under this name so M3-M5
            # checkpoints still load.)
            self.qkv_projection = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        else:
            # GQA/MQA: K and V are narrower than Q, so three separate Linears.
            # (Muon then treats each as its own matrix, which is what its
            # split=3 trick does for the fused MHA weight anyway.)
            self.query_projection = nn.Linear(config.d_model, config.d_model, bias=config.bias)
            self.key_projection = nn.Linear(config.d_model, kv_width, bias=config.bias)
            self.value_projection = nn.Linear(config.d_model, kv_width, bias=config.bias)
        # W_o: mixes the concatenated heads back into the residual stream.
        self.output_projection = nn.Linear(config.d_model, config.d_model, bias=config.bias)

    def _keys_and_values(self, x, start_position=0):
        """
        The keys and values exactly as a KV cache would store them: after
        QK-norm and RoPE, one per K/V head, before any sharing across query
        heads. Each (B, n_kv_head, T, head_dim). Also returns q (B, n_head, T, head_dim).
        start_position: the position of x's first token (non-zero when
        generating with a cache: RoPE must rotate each token by its TRUE position).
        """
        batch, seq_len, d_model = x.shape  # (B, T, C)

        if self.fused_qkv:
            q, k, v = self.qkv_projection(x).split(d_model, dim=2)
        else:
            q = self.query_projection(x)
            k = self.key_projection(x)
            v = self.value_projection(x)

        # Split into heads: (B, T, heads * head_dim) -> (B, T, heads, head_dim) -> (B, heads, T, head_dim).
        # Putting heads before T makes every head an independent batch of
        # (T x head_dim) matrices, which is what the matmuls want.
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Order matters: normalize first, then rotate. Rotation preserves a
        # vector's length, so the normalized size survives the rotation.
        if self.qk_norm:
            q = self.query_norm(q)
            k = self.key_norm(k)
        if self.rotary is not None:
            q = self.rotary(q, start_position)
            k = self.rotary(k, start_position)
        return q, k, v

    def _share_key_value_heads(self, k, v):
        """
        GQA: copy each K/V head to the query heads in its group.
        repeat_interleave(2) turns K/V heads [a, b] into [a, a, b, b], so
        query heads 0-1 use a and 2-3 use b. The copies are only made for
        the computation; the cache holds just [a, b].
        """
        if self.n_kv_head == self.n_head:
            return k, v
        group_size = self.n_head // self.n_kv_head
        return k.repeat_interleave(group_size, dim=1), v.repeat_interleave(group_size, dim=1)

    def _merge_heads(self, out):
        # (B, n_head, T, head_dim) -> (B, T, n_head, head_dim) -> (B, T, C).
        # .contiguous() lays the memory out in the new order so .view can reshape it.
        batch, _, seq_len, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.n_head * self.head_dim)
        return self.output_projection(out)

    def forward(self, x, return_weights=False):
        q, k, v = self._keys_and_values(x)
        k, v = self._share_key_value_heads(k, v)
        out, weights = causal_attention(q, k, v, self.attention_impl, return_weights)
        out = self._merge_heads(out)
        if return_weights:
            return out, weights
        return out

    def forward_cached(self, x_new, cache, layer_index):
        """
        Generation path (milestone 9): attention output for the NEW tokens only.

        x_new: (B, T_new, d_model), the tokens after the cache.length already
        stored. Their keys and values are computed (at their true positions),
        written to the cache, and the new queries attend to everything stored.
        Same result as forward() on the whole sequence, for these positions.
        """
        start = cache.length
        mask = cache.attention_mask(x_new.size(1))                 # None unless the batch is left-padded
        q, k_new, v_new = self._keys_and_values(x_new, start_position=start)
        k_all, v_all = cache.store(layer_index, [k_new, v_new])   # (B, n_kv_head, T_all, head_dim)
        out = attention_to_cache(q, k_all, v_all, mask)            # shares K/V heads without copying
        return self._merge_heads(out)

    # ------------------------------------------------------------------
    # KV cache bookkeeping (milestone 6)
    # ------------------------------------------------------------------

    def cache_entries(self, x):
        """What a KV cache would store for these tokens: (keys, values)."""
        _, k, v = self._keys_and_values(x)
        return k, v

    def kv_cache_numbers_per_token(self):
        """Numbers stored per token in this layer: one key and one value per K/V head."""
        return 2 * self.n_kv_head * self.head_dim

    def attention_widths(self):
        """(total query/key width, total value width) over all heads, for FLOP counting."""
        return self.n_head * self.head_dim, self.n_head * self.head_dim
