"""
Milestone 6 tests: Multi-head Latent Attention (MLA) and grouped-query attention (GQA).

Run with:  python -m pytest tests/test_mla.py -v

The most important one is test_attention_from_cache_matches_forward: it shows
that MLA's small cache (latent + shared RoPE key) holds everything attention
needs, using weight absorption instead of rebuilding keys and values.
"""

import pytest
import torch

from llm.attention import CausalSelfAttention
from llm.config import ModelConfig, TrainConfig, config_from_dict
from llm.mla import MultiHeadLatentAttention
from llm.model import GPT
from llm.optimizers import build_optimizers

# Small enough to run on the CPU in a blink. head_dim = 32 / 4 = 8.
TINY = dict(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4)
MODERN = dict(position="rope", norm="rmsnorm", mlp="swiglu", tie_weights=True)
MLA = dict(**MODERN, attention="mla", mla_kv_rank=12, mla_rope_dim=4)
MLA_Q = dict(**MLA, mla_q_rank=16)       # with query compression too
GQA = dict(**MODERN, qk_norm=True, n_kv_head=2)
MQA = dict(**MODERN, qk_norm=True, n_kv_head=1)


def tiny_config(**overrides):
    return ModelConfig(**{**TINY, **overrides})


def tiny_model(**overrides):
    torch.manual_seed(0)
    return GPT(tiny_config(**overrides))


def random_tokens(batch=2, seq_len=16, seed=1):
    return torch.randint(0, 64, (batch, seq_len), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_mla_needs_rope():
    with pytest.raises(ValueError, match="rope"):
        tiny_config(attention="mla", position="learned")


def test_mla_rejects_qk_norm():
    with pytest.raises(ValueError, match="qk_norm"):
        tiny_config(**MLA, qk_norm=True)


def test_kv_heads_must_divide_query_heads():
    with pytest.raises(ValueError, match="divisible"):
        tiny_config(n_kv_head=3)


def test_old_checkpoint_config_loads_as_standard_attention():
    # A config saved before milestone 6 has none of the new keys.
    old = {key: value for key, value in TINY.items()}
    config = config_from_dict(ModelConfig, old)
    assert config.attention == "mha" and config.kv_heads == config.n_head
    model = GPT(config)
    assert hasattr(model.blocks[0].attention, "qkv_projection")  # same parameter names as M3-M5


# ---------------------------------------------------------------------------
# Every variant is a working causal language model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", [MLA, MLA_Q, GQA, MQA], ids=["mla", "mla_q", "gqa", "mqa"])
def test_output_shape(variant):
    logits, loss = tiny_model(**variant)(random_tokens(), random_tokens(seed=2))
    assert logits.shape == (2, 16, 64)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("variant", [MLA, MLA_Q, GQA, MQA], ids=["mla", "mla_q", "gqa", "mqa"])
def test_no_peeking_at_the_future(variant):
    # Change only the token at position 10: positions 0..9 must not notice.
    model = tiny_model(**variant).eval()
    tokens = random_tokens()
    changed = tokens.clone()
    changed[:, 10] = (changed[:, 10] + 1) % 64
    with torch.no_grad():
        before, _ = model(tokens)
        after, _ = model(changed)
    assert torch.allclose(before[:, :10], after[:, :10], atol=1e-6)
    assert not torch.allclose(before[:, 10:], after[:, 10:], atol=1e-6)


@pytest.mark.parametrize("variant", [MLA, GQA], ids=["mla", "gqa"])
def test_sdpa_matches_manual(variant):
    sdpa = tiny_model(**variant, attention_impl="sdpa").eval()
    manual = tiny_model(**variant, attention_impl="manual").eval()
    with torch.no_grad():
        assert torch.allclose(sdpa(random_tokens())[0], manual(random_tokens())[0], atol=1e-5)


def test_mla_attention_weights_are_causal_and_sum_to_one():
    model = tiny_model(**MLA, attention_impl="manual").eval()
    x = torch.randn(2, 16, 32)
    with torch.no_grad():
        _, weights = model.blocks[0].attention(x, return_weights=True)
    assert weights.shape == (2, 4, 16, 16)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 16), atol=1e-5)
    assert torch.all(weights.triu(diagonal=1) == 0)


# ---------------------------------------------------------------------------
# GQA
# ---------------------------------------------------------------------------

def test_gqa_equals_mha_with_copied_key_value_heads():
    # GQA with K/V heads [a, b] must be exactly MHA whose K/V heads are [a, a, b, b].
    torch.manual_seed(0)
    gqa = CausalSelfAttention(tiny_config(**GQA)).eval()
    mha = CausalSelfAttention(tiny_config(**{**GQA, "n_kv_head": 0})).eval()
    head_dim, group = 8, 2

    def repeat_heads(tensor):
        # (n_kv_head * head_dim, ...) -> (n_head * head_dim, ...), each head repeated `group` times
        per_head = tensor.view(2, head_dim, *tensor.shape[1:])
        return per_head.repeat_interleave(group, dim=0).reshape(4 * head_dim, *tensor.shape[1:])

    with torch.no_grad():
        mha.qkv_projection.weight.copy_(torch.cat([gqa.query_projection.weight,
                                                   repeat_heads(gqa.key_projection.weight),
                                                   repeat_heads(gqa.value_projection.weight)]))
        mha.qkv_projection.bias.copy_(torch.cat([gqa.query_projection.bias,
                                                 repeat_heads(gqa.key_projection.bias),
                                                 repeat_heads(gqa.value_projection.bias)]))
        mha.output_projection.load_state_dict(gqa.output_projection.state_dict())
        x = torch.randn(2, 16, 32)
        assert torch.allclose(gqa(x), mha(x), atol=1e-5)


# ---------------------------------------------------------------------------
# KV cache size
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant, expected", [
    ({}, 2 * 4 * 8),       # MHA: key + value for each of 4 heads of 8 dims
    (GQA, 2 * 2 * 8),      # 2 K/V heads
    (MQA, 2 * 1 * 8),      # 1 K/V head
    (MLA, 12 + 4),         # latent + shared RoPE key
    (MLA_Q, 12 + 4),       # query compression doesn't touch the cache
], ids=["mha", "gqa", "mqa", "mla", "mla_q"])
def test_cache_entries_have_the_claimed_size(variant, expected):
    model = tiny_model(**variant)
    attention = model.blocks[0].attention
    assert attention.kv_cache_numbers_per_token() == expected
    # And the tensors a cache would actually hold have that many numbers per token.
    entries = attention.cache_entries(torch.randn(3, 10, 32))
    numbers_per_token = sum(tensor.numel() for tensor in entries) / (3 * 10)
    assert numbers_per_token == expected
    # Model level: summed over layers, 2 bytes each in bf16.
    assert model.kv_cache_bytes(seq_len=100) == 2 * expected * 100 * 2


# ---------------------------------------------------------------------------
# MLA: the cache really is enough (weight absorption)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", [MLA, MLA_Q], ids=["mla", "mla_q"])
@pytest.mark.parametrize("new_tokens", [16, 1, 5])
def test_attention_from_cache_matches_forward(variant, new_tokens):
    """
    Build the cache for a whole sequence, then compute attention for the last
    `new_tokens` positions using ONLY the cache, with W_UK absorbed into the
    queries and W_UV applied after the average. No key or value is ever
    decompressed, yet the output matches the training-time forward pass.
    new_tokens=1 is one generation step; the RoPE positions must line up.
    """
    torch.manual_seed(0)
    attention = MultiHeadLatentAttention(tiny_config(**variant)).eval()
    x = torch.randn(2, 16, 32)
    with torch.no_grad():
        expected = attention(x)[:, -new_tokens:]
        latent_cache, rope_key_cache = attention.compress(x)
        from_cache = attention.attention_from_cache(x[:, -new_tokens:], latent_cache, rope_key_cache)
    assert torch.allclose(from_cache, expected, atol=1e-5)


def test_decoupled_rope_scores_depend_only_on_distance():
    # With the same token everywhere, the RoPE part of the score between
    # positions (t, s) depends only on t - s: (5, 2) and (12, 9) must match.
    torch.manual_seed(0)
    attention = MultiHeadLatentAttention(tiny_config(**MLA)).eval()
    x = torch.randn(1, 1, 32).expand(1, 16, 32)
    with torch.no_grad():
        _, q_rope = attention.queries(x)
        _, rope_key = attention.compress(x)
    scores = q_rope @ rope_key.transpose(-2, -1)  # (1, H, T, T)
    assert torch.allclose(scores[0, :, 5, 2], scores[0, :, 12, 9], atol=1e-5)
    assert not torch.allclose(scores[0, :, 5, 2], scores[0, :, 5, 4], atol=1e-3)


# ---------------------------------------------------------------------------
# Training: optimizers and overfitting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", [MLA, MLA_Q, GQA], ids=["mla", "mla_q", "gqa"])
def test_muon_and_adamw_split_covers_every_parameter_once(variant):
    model = tiny_model(**variant)
    muon, adamw = build_optimizers(model, TrainConfig(optimizer="muon"))
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    assert not muon_ids & adamw_ids
    assert muon_ids | adamw_ids == {id(p) for p in model.parameters()}
    # Every MLA/GQA matrix is a 2D block matrix -> Muon; the latent norms -> AdamW.
    for name, param in model.named_parameters():
        if name.startswith("blocks.") and param.dim() == 2:
            assert id(param) in muon_ids, name
        if "latent_norm" in name:
            assert id(param) in adamw_ids, name


@pytest.mark.parametrize("variant", [MLA, GQA], ids=["mla", "gqa"])
def test_overfits_a_tiny_batch(variant):
    model = tiny_model(**variant)
    x, y = random_tokens(seed=3), random_tokens(seed=4)
    optimizers = build_optimizers(model, TrainConfig(optimizer="muon", learning_rate=3e-3,
                                                     muon_learning_rate=3e-2, weight_decay=0.0))
    for _ in range(200):
        _, loss = model(x, y)
        for optimizer in optimizers:
            optimizer.zero_grad()
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()
    assert loss.item() < 0.05
