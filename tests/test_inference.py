"""
Milestone 9 tests: the KV cache and the sampling filters.

Run with:  python -m pytest tests/test_inference.py -v

The most important one is test_cached_logits_match_full_forward: running a
sequence through the model piece by piece with a cache must give the same
logits as running it all at once. That's the whole correctness argument for
the cache, checked for every attention variant and position scheme we have.
"""

import pytest
import torch

from llm.config import ModelConfig
from llm.kv_cache import KVCache
from llm.model import GPT
from llm.sampling import choose_next_token, generate, top_k_filter, top_p_filter

# Tiny models on the CPU, float32, so comparisons can be tight.
TINY = dict(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4)
MODERN = dict(position="rope", norm="rmsnorm", mlp="swiglu", tie_weights=True, qk_norm=True)
VARIANTS = {
    "baseline_learned_positions": dict(),                      # M3: learned positions, LayerNorm, GELU
    "modern_mha": MODERN,                                      # M4: RoPE + QK-norm
    "gqa": dict(MODERN, n_kv_head=2),                          # M6
    "mqa": dict(MODERN, n_kv_head=1),                          # M6
    "mla": dict(MODERN, qk_norm=False, attention="mla", mla_kv_rank=12, mla_rope_dim=4),
    "mla_q": dict(MODERN, qk_norm=False, attention="mla", mla_kv_rank=12, mla_rope_dim=4, mla_q_rank=16),
    "moe": dict(MODERN, mlp="moe", moe_routed_experts=8, moe_top_k=2, moe_expert_hidden=16),
}


def tiny_model(**overrides):
    torch.manual_seed(0)
    return GPT(ModelConfig(**{**TINY, **overrides})).eval()


def random_tokens(batch=2, seq_len=16, seed=1):
    return torch.randint(0, 64, (batch, seq_len), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------
# The cache gives the same answer as the full forward pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", VARIANTS.values(), ids=VARIANTS.keys())
@pytest.mark.parametrize("chunks", [[16], [10, 1, 1, 1, 1, 1, 1], [1] * 16, [4, 5, 7]],
                         ids=["prefill_all", "prefill_then_decode", "one_at_a_time", "uneven_chunks"])
def test_cached_logits_match_full_forward(variant, chunks):
    """
    Feed the same 16 tokens in chunks (prefill, then single tokens, or uneven
    pieces) and compare every position's logits with one forward() call.
    The uneven case exercises attention_to_cache's explicit offset mask.
    """
    model = tiny_model(**variant)
    tokens = random_tokens()
    with torch.no_grad():
        expected, _ = model(tokens)
        cache = model.new_cache()
        pieces = []
        start = 0
        for size in chunks:
            pieces.append(model.forward_cached(tokens[:, start:start + size], cache))
            start += size
    cached = torch.cat(pieces, dim=1)
    assert cache.length == 16
    assert torch.allclose(cached, expected, atol=1e-5), (cached - expected).abs().max()


@pytest.mark.parametrize("variant", ["modern_mha", "gqa", "mla", "baseline_learned_positions"])
def test_greedy_generation_is_identical_with_and_without_cache(variant):
    # Within the context window, the cache must not change a single token.
    model = tiny_model(**VARIANTS[variant])
    prompt = random_tokens(batch=2, seq_len=4)
    with_cache = generate(model, prompt, max_new_tokens=12, temperature=0, use_cache=True)
    without_cache = generate(model, prompt, max_new_tokens=12, temperature=0, use_cache=False)
    assert torch.equal(with_cache, without_cache)


def test_generation_past_the_context_length_restarts_the_cache():
    # 40 new tokens with a 16-token context: the cache fills and restarts
    # (prefilling the latest 8 tokens) several times. It must not crash or
    # read past its buffers.
    model = tiny_model(**MODERN)
    output = generate(model, random_tokens(batch=1, seq_len=10), max_new_tokens=40, temperature=0)
    assert output.shape == (1, 50)


def test_prompt_longer_than_context_uses_its_most_recent_tokens():
    model = tiny_model(**MODERN)
    prompt = random_tokens(batch=1, seq_len=20)
    with_cache = generate(model, prompt, max_new_tokens=1, temperature=0, use_cache=True)
    without_cache = generate(model, prompt, max_new_tokens=1, temperature=0, use_cache=False)
    assert torch.equal(with_cache, without_cache)


# ---------------------------------------------------------------------------
# The cache's own bookkeeping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["modern_mha", "gqa", "mla"])
def test_allocated_cache_matches_the_size_formula(variant):
    # Milestone 6 predicted the cache size from a formula; now there is a real
    # cache to measure. float32 here, so 4 bytes per number.
    model = tiny_model(**VARIANTS[variant])
    cache = model.new_cache()
    with torch.no_grad():
        model.forward_cached(random_tokens(batch=3, seq_len=5), cache)
    formula = model.kv_cache_bytes(seq_len=16, batch_size=3, bytes_per_number=4)
    assert cache.allocated_bytes() == formula
    assert cache.bytes_in_use() == formula * 5 // 16


def test_cache_refuses_to_overflow():
    cache = KVCache(num_layers=1, max_length=4)
    cache.store(0, [torch.zeros(1, 2, 3, 8)])
    cache.advance(3)
    with pytest.raises(ValueError):
        cache.store(0, [torch.zeros(1, 2, 2, 8)])


def test_cache_writes_in_place_and_returns_everything_stored():
    cache = KVCache(num_layers=1, max_length=8)
    first = torch.ones(1, 1, 3, 2)
    second = torch.full((1, 1, 2, 2), 2.0)
    cache.store(0, [first])
    cache.advance(3)
    (stored,) = cache.store(0, [second])
    cache.advance(2)
    assert stored.shape == (1, 1, 5, 2)
    assert torch.equal(stored[..., :3, :], first) and torch.equal(stored[..., 3:, :], second)
    # A view, not a copy: it shares memory with the preallocated buffer.
    assert stored.data_ptr() == cache.layers[0][0].data_ptr()


def test_reset_keeps_the_buffers():
    model = tiny_model(**MODERN)
    cache = model.new_cache()
    with torch.no_grad():
        model.forward_cached(random_tokens(seq_len=6), cache)
    buffer_address = cache.layers[0][0].data_ptr()
    cache.reset()
    with torch.no_grad():
        model.forward_cached(random_tokens(seq_len=3), cache)
    assert cache.length == 3
    assert cache.layers[0][0].data_ptr() == buffer_address


def test_forward_cached_refuses_more_than_the_context():
    model = tiny_model(**MODERN)
    cache = model.new_cache()
    with pytest.raises(ValueError):
        model.forward_cached(random_tokens(seq_len=17), cache)


# ---------------------------------------------------------------------------
# Sampling filters
# ---------------------------------------------------------------------------

def probabilities_after(filtered_logits):
    return torch.softmax(filtered_logits, dim=-1)


def test_top_k_keeps_exactly_k_tokens():
    logits = torch.randn(3, 50, generator=torch.Generator().manual_seed(0))
    kept = top_k_filter(logits, 7)
    assert (kept > float("-inf")).sum(dim=-1).tolist() == [7, 7, 7]
    # The kept ones are the 7 largest.
    assert torch.equal(kept.topk(7).indices.sort().values, logits.topk(7).indices.sort().values)


@pytest.mark.parametrize("p, expected_kept", [(0.75, [0, 1]), (0.85, [0, 1, 2]), (0.3, [0]), (1e-6, [0])])
def test_top_p_keeps_the_smallest_set_reaching_p(p, expected_kept):
    # The docstring's example: probabilities 0.50, 0.30, 0.15, 0.05.
    # Shuffled order, so the filter must sort and un-sort correctly.
    probabilities = torch.tensor([[0.05, 0.50, 0.15, 0.30]])
    logits = probabilities.log()
    kept = (top_p_filter(logits, p) > float("-inf"))[0]
    vocabulary_order = {0: 1, 1: 3, 2: 2, 3: 0}  # rank -> index in the shuffled tensor
    expected = torch.zeros(4, dtype=torch.bool)
    for rank in expected_kept:
        expected[vocabulary_order[rank]] = True
    assert torch.equal(kept, expected)


def test_top_p_renormalizes_the_kept_tokens():
    probabilities = torch.tensor([[0.50, 0.30, 0.15, 0.05]])
    renormalized = probabilities_after(top_p_filter(probabilities.log(), 0.75))[0]
    assert torch.allclose(renormalized, torch.tensor([0.625, 0.375, 0.0, 0.0]))


def test_top_p_adapts_to_how_sure_the_model_is():
    # Sure: one token has 97%, so p = 0.9 keeps 1 token. Unsure: 20 equal
    # tokens, so p = 0.9 keeps 18. top_k would keep the same number for both.
    sure = torch.tensor([[0.97] + [0.03 / 19] * 19]).log()
    unsure = torch.full((1, 20), 1 / 20).log()
    assert int((top_p_filter(sure, 0.9) > float("-inf")).sum()) == 1
    assert int((top_p_filter(unsure, 0.9) > float("-inf")).sum()) == 18


def test_tiny_top_p_and_top_k_1_are_greedy():
    logits = torch.randn(4, 30, generator=torch.Generator().manual_seed(2))
    greedy = choose_next_token(logits, temperature=0)
    torch.manual_seed(0)
    assert torch.equal(choose_next_token(logits, temperature=1.0, top_p=1e-6), greedy)
    assert torch.equal(choose_next_token(logits, temperature=1.0, top_k=1), greedy)


def test_low_temperature_concentrates_samples():
    # At T = 0.1 nearly every draw is the top token; at T = 10 they spread out.
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]]).repeat(2000, 1)
    torch.manual_seed(0)
    cold = choose_next_token(logits, temperature=0.1)
    hot = choose_next_token(logits, temperature=10.0)
    assert (cold == 0).float().mean() > 0.99
    assert (hot == 0).float().mean() < 0.4
