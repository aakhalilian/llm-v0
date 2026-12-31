"""
The GPT model: a decoder-only transformer.

    token ids (B, T)
      -> token embedding + position embedding          (B, T, d_model)
      -> n_layer x Block:
             h = h + Attention(LayerNorm(h))
             h = h + MLP(LayerNorm(h))
      -> final LayerNorm
      -> lm_head (Linear d_model -> vocab_size)          (B, T, vocab_size) logits
      -> cross-entropy against the targets               one number: the loss

"Pre-norm" (LayerNorm BEFORE each sub-layer, as in GPT-2) keeps the residual
stream h itself un-normalized. The `+` then passes gradients straight from the
loss back to the first layer, which is what makes deep stacks trainable.

Milestone 4 flags (ModelConfig) swap pieces without changing this structure:
  position="rope"   no position table; attention rotates Q and K instead
  norm="rmsnorm"    RMSNorm wherever LayerNorm was
  mlp="swiglu"      gated MLP with the same parameter count
  qk_norm=True      normalize Q and K inside attention
  tie_weights=True  lm_head reuses the token embedding matrix

Milestone 6 flags:
  attention="mla"   DeepSeek's Multi-head Latent Attention instead of MHA
  n_kv_head=2       grouped-query attention (fewer key/value heads)

Milestone 7 flag:
  mlp="moe"         DeepSeekMoE instead of the MLP (after the first
                    moe_dense_layers blocks, which stay dense SwiGLU)

Milestone 8 flag:
  mtp_depth=1       DeepSeek-V3 multi-token prediction: extra modules after the
                    last block that also predict 2, 3, ... tokens ahead during
                    training (mtp.py). Generation never uses them.

Milestone 9: forward_cached() runs only NEW tokens through the model, reading
earlier tokens' keys and values from a KVCache (kv_cache.py). It's what
generation uses; forward() is still what training uses.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.attention import CausalSelfAttention
from llm.kv_cache import KVCache
from llm.mla import MultiHeadLatentAttention
from llm.mlp import make_mlp
from llm.moe import DeepSeekMoE, moe_layers
from llm.mtp import MTPModule, mtp_losses
from llm.norms import make_norm


def make_attention(config):
    """Standard (or grouped-query) attention, or MLA, as the config asks."""
    if config.attention == "mla":
        return MultiHeadLatentAttention(config)
    return CausalSelfAttention(config)


def make_feed_forward(config, layer_index):
    """The block's MLP: dense, or DeepSeekMoE for every block after the first moe_dense_layers."""
    if config.mlp == "moe" and layer_index >= config.moe_dense_layers:
        return DeepSeekMoE(config)
    return make_mlp(config)


class Block(nn.Module):
    """One transformer block: communicate (attention), then compute (MLP)."""

    def __init__(self, config, layer_index=0):
        super().__init__()
        self.attention_norm = make_norm(config)
        self.attention = make_attention(config)
        self.mlp_norm = make_norm(config)
        self.mlp = make_feed_forward(config, layer_index)

    def forward(self, h):
        # Each sub-layer reads a normalized copy of h and ADDS its result back.
        h = h + self.attention(self.attention_norm(h))
        h = h + self.mlp(self.mlp_norm(h))
        return h

    def forward_cached(self, h_new, cache, layer_index):
        """Same block, for new tokens only, attending through the KV cache (milestone 9).
        The MLP works on each token by itself, so it needs no cache."""
        h_new = h_new + self.attention.forward_cached(self.attention_norm(h_new), cache, layer_index)
        h_new = h_new + self.mlp(self.mlp_norm(h_new))
        return h_new


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Lookup tables: row i is the learned vector for token id i / position i.
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        # With RoPE, position lives inside attention, so there's no table here.
        self.position_embedding = None
        if config.position == "learned":
            self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.blocks = nn.ModuleList([Block(config, index) for index in range(config.n_layer)])
        self.final_norm = make_norm(config)
        # Turns each final vector into one score (logit) per vocabulary token.
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Milestone 8: one MTP module per extra depth. Each holds one more
        # transformer block, built like the main ones (layer index n_layer + k,
        # so with MoE it gets an MoE layer, as in DeepSeek-V3). An empty
        # ModuleList when MTP is off, so older checkpoints load unchanged.
        self.mtp_modules = nn.ModuleList([
            MTPModule(config, Block(config, config.n_layer + depth)) for depth in range(config.mtp_depth)])
        # The latest forward pass's MTP losses, (mtp_depth,), or None. train.py
        # reads them through mtp.total_mtp_loss, like MoE's balance loss.
        self.mtp_losses = None

        self._init_weights()

        # Weight tying (Press & Wolf, 2017): the lm_head's weight IS the token
        # embedding table, one shared (vocab_size x d_model) matrix. Both have
        # that exact shape: nn.Linear(d, V) stores its weight as (V, d). Row i
        # is used twice: as token i's input vector, and as the "template" its
        # output score is measured against. Done after init, so the shared
        # matrix keeps the embedding's initialization.
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self):
        """
        GPT-2's initialization.

        All Linear and Embedding weights start as small random numbers,
        normal(mean=0, std=0.02); biases start at 0. Small, so the initial
        model predicts close to uniform: loss ~ ln(vocab_size).

        One special case: the two Linear layers that WRITE INTO the residual
        stream (attention's output projection, the MLP's down projection) use
        std = 0.02 / sqrt(2 * n_layer). The residual stream is a sum of
        2 * n_layer such contributions; if each adds variance, the sum grows
        with depth. Shrinking each by 1/sqrt(count) keeps the total at the
        same scale however deep the model is.
        """
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layer)
        for module_name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                is_residual_output = module_name.endswith("output_projection") or module_name.endswith("down_projection")
                std = residual_std if is_residual_output else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def last_hidden_states(self, token_ids):
        """
        Embeddings -> all blocks. Returns (B, T, C), BEFORE the final norm.
        Split out of forward() so the MTP code (milestone 8) can start from
        the same hidden states the lm_head sees.
        """
        batch, seq_len = token_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(f"sequence length {seq_len} > context_length {self.config.context_length}")

        h = self.token_embedding(token_ids)  # (B, T, C)
        if self.position_embedding is not None:
            positions = torch.arange(seq_len, device=token_ids.device)  # 0, 1, ..., T-1
            # (B, T, C) + (T, C): the position vectors broadcast across the batch.
            h = h + self.position_embedding(positions)

        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, token_ids, targets=None):
        """
        token_ids: (B, T) int64.  targets: (B, T) int64 or None.
        Returns (logits, loss). loss is None when no targets are given.
        """
        h = self.last_hidden_states(token_ids)
        main_hidden = h  # before the final norm: what the MTP modules start from

        h = self.final_norm(h)
        logits = self.lm_head(h)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # cross_entropy wants (N, classes) and (N,), so flatten B and T
            # together: every position is one classification problem.
            # It computes -log(softmax(logits)[target]) and averages over all N.
            # The .float() keeps this numerically delicate step in float32.
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        # (MoE with moe_balance="aux_loss": the balance losses are NOT added
        # here. train.py adds them before backward, via moe.total_aux_loss,
        # so the logged loss stays pure cross-entropy, comparable across runs.)

        # Milestone 8: the MTP losses are computed here (they need the hidden
        # states) but, like the balance loss, NOT added: `loss` stays the main
        # next-token loss, comparable with every earlier run.
        self.mtp_losses = None
        if targets is not None and len(self.mtp_modules) > 0:
            self.mtp_losses = mtp_losses(self, main_hidden, token_ids, targets)
        return logits, loss

    # ------------------------------------------------------------------
    # Generation with a KV cache (milestone 9)
    # ------------------------------------------------------------------

    def new_cache(self):
        """An empty KV cache with room for a full context window."""
        return KVCache(self.config.n_layer, self.config.context_length)

    @torch.no_grad()
    def forward_cached(self, new_token_ids, cache, last_only=False):
        """
        Logits for tokens that FOLLOW the ones already in the cache.

        new_token_ids: (B, T_new), at positions cache.length .. cache.length + T_new - 1.
        Returns logits (B, T_new, vocab_size): exactly what forward() gives at
        those positions for the whole sequence, but only the new tokens are
        processed. Their keys/values are added to the cache.

        Prefill = call this once with the whole prompt (empty cache).
        Decode  = then call it with one token at a time.

        last_only=True returns logits for the last position only, (B, 1, V):
        generation needs nothing else, and a batched prefill's full logits
        are big (64 prompts x 800 tokens x 32,768 x 2 bytes = 3.4 GB).
        """
        new_length = new_token_ids.size(1)
        start = cache.length
        if start + new_length > self.config.context_length:
            raise ValueError(f"{start + new_length} tokens > context_length {self.config.context_length}")

        h = self.token_embedding(new_token_ids)
        if self.position_embedding is not None:
            # Learned positions: the new tokens' TRUE positions, not 0..T_new-1.
            positions = torch.arange(start, start + new_length, device=new_token_ids.device)
            h = h + self.position_embedding(positions)
        for layer_index, block in enumerate(self.blocks):
            h = block.forward_cached(h, cache, layer_index)
        cache.advance(new_length)   # every layer has stored the new tokens now
        if last_only:
            h = h[:, -1:]
        return self.lm_head(self.final_norm(h))

    # ------------------------------------------------------------------
    # Parameter bookkeeping
    # ------------------------------------------------------------------

    def count_parameters(self):
        """
        Total parameters, the 'non-embedding' count, and (milestone 7) 'active':
        the parameters one token actually uses. They differ only with MoE,
        where each token runs top_k of the routed experts.
        """
        # parameters() lists a shared (tied) matrix only once, so tying is
        # counted correctly here.
        total = sum(p.numel() for p in self.parameters())
        # Embedding lookups cost no FLOPs (they're just reads), so they're
        # excluded from the 6N rule. The lm_head IS a real matmul and stays in;
        # when tied, the shared matrix counts as the lm_head.
        lookup_only = 0
        if not self.config.tie_weights:
            lookup_only += self.token_embedding.weight.numel()
        if self.position_embedding is not None:
            lookup_only += self.position_embedding.weight.numel()
        inactive = sum(layer.inactive_parameters() for layer in moe_layers(self))
        # Milestone 8: the MTP modules are trained but dropped at inference.
        # They are included in the counts above (they cost memory and FLOPs in
        # training) and reported separately here.
        mtp = sum(p.numel() for p in self.mtp_modules.parameters())
        return {"total": total, "non_embedding": total - lookup_only, "active": total - inactive,
                "active_non_embedding": total - lookup_only - inactive, "mtp": mtp}

    def flops_per_token(self):
        """
        Training FLOPs per token: 6N for the weight matmuls (2 forward + 4 backward),
        where N counts only the ACTIVE parameters (with MoE, a token runs k experts, not all),
        plus attention's own matmuls (QKᵀ and weights·V), which don't involve
        weights. Per layer and token, QKᵀ costs 2*T*(query/key width) and
        weights·V costs 2*T*(value width) forward; times 3 for forward + backward.
        For standard attention both widths are d_model: 12*T*d per layer.
        (MLA's query/key width is larger: it includes the RoPE dims.)
        With MTP, every module runs its block, its projection, and the shared
        lm_head once more: the module's parameters are already in N, the
        extra lm_head pass is added here (positions slightly fewer than T;
        ignored).
        """
        n = self.count_parameters()["active_non_embedding"]
        seq_len = self.config.context_length
        attention = 0
        blocks = list(self.blocks) + [module.block for module in self.mtp_modules]
        for block in blocks:
            qk_width, v_width = block.attention.attention_widths()
            attention += 6 * seq_len * (qk_width + v_width)
        extra_lm_head = 6 * self.lm_head.weight.numel() * len(self.mtp_modules)
        return 6 * n + attention + extra_lm_head

    def kv_cache_numbers_per_token(self):
        """Numbers the KV cache stores per token, summed over all layers."""
        return sum(block.attention.kv_cache_numbers_per_token() for block in self.blocks)

    def kv_cache_bytes(self, seq_len, batch_size=1, bytes_per_number=2):
        """KV cache size for batch_size sequences of seq_len tokens (bf16 = 2 bytes per number)."""
        return self.kv_cache_numbers_per_token() * seq_len * batch_size * bytes_per_number
