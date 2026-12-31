"""
Milestone 11: batched generation with left padding gives every row exactly
what generating it alone would give.

Run with:  python -m pytest tests/test_generate_batch.py -v
"""

import pytest
import torch

from llm.config import ModelConfig
from llm.kv_cache import KVCache
from llm.model import GPT
from llm.sampling import generate, generate_batch

VARIANTS = {
    "mha": dict(),
    "gqa": dict(n_kv_head=2),
    "mla": dict(attention="mla", mla_kv_rank=16, mla_rope_dim=8),
}


def tiny_model(**overrides):
    torch.manual_seed(0)
    settings = dict(vocab_size=64, context_length=64, d_model=32, n_layer=2, n_head=4,
                    position="rope", norm="rmsnorm", mlp="swiglu")
    settings.update(overrides)
    return GPT(ModelConfig(**settings)).eval()


PROMPTS = [[5, 9, 2], [7, 1, 1, 3, 8, 30, 12], [4], [11, 12, 13, 14, 15]]


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_batched_greedy_matches_one_at_a_time(variant):
    model = tiny_model(**VARIANTS[variant])
    batched = generate_batch(model, PROMPTS, max_new_tokens=20, temperature=0)
    for prompt, (new_ids, stopped) in zip(PROMPTS, batched):
        alone = generate(model, torch.tensor([prompt]), max_new_tokens=20, temperature=0)[0, len(prompt):]
        assert new_ids == alone.tolist()
        assert not stopped


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_padded_logits_match_unpadded(variant):
    # Stronger than greedy tokens: the prefill logits themselves agree.
    model = tiny_model(**VARIANTS[variant])
    prompt = torch.tensor([[7, 1, 1, 3, 8]])
    reference = model.forward_cached(prompt, model.new_cache())[0, -1]
    padded = torch.cat([torch.zeros(1, 4, dtype=torch.long), prompt], dim=1)
    cache = model.new_cache()
    cache.set_padding(torch.tensor([[True] * 4 + [False] * 5]))
    logits = model.forward_cached(padded, cache)
    assert torch.isfinite(logits).all()          # the filler slots don't produce NaN
    assert torch.allclose(logits[0, -1], reference, atol=1e-4)
    # And one decode step after the padded prefill.
    next_token = torch.tensor([[3]])
    cache_alone = model.new_cache()
    model.forward_cached(prompt, cache_alone)
    expected = model.forward_cached(next_token, cache_alone)[0, -1]
    assert torch.allclose(model.forward_cached(next_token, cache)[0, -1], expected, atol=1e-4)


def test_stop_token_cuts_each_row_separately():
    model = tiny_model()
    batched = generate_batch(model, PROMPTS, max_new_tokens=20, temperature=0)
    # Pick, as the stop token, the 4th token row 0 generates: row 0 stops there.
    stop = batched[0][0][3]
    stopped_run = generate_batch(model, PROMPTS, max_new_tokens=20, temperature=0, stop_token_id=stop)
    assert stopped_run[0] == (batched[0][0][:batched[0][0].index(stop)], True)
    for (full, _), (cut, stopped) in zip(batched, stopped_run):
        if stop in full:
            assert stopped and cut == full[:full.index(stop)]
        else:
            assert not stopped and cut == full[:len(cut)]


def test_mask_shapes_and_rules():
    cache = KVCache(num_layers=1, max_length=10)
    cache.set_padding(torch.tensor([[True, True, False, False], [False, False, False, False]]))
    mask = cache.attention_mask(4)                       # prefill of 4 tokens
    assert mask.shape == (2, 1, 4, 4)
    # Row 0: real query 2 sees keys 2 only (0, 1 are filler); real query 3 sees 2 and 3.
    assert mask[0, 0, 2].tolist() == [False, False, True, False]
    assert mask[0, 0, 3].tolist() == [False, False, True, True]
    # A filler query sees itself, so its softmax is finite.
    assert mask[0, 0, 0].tolist() == [True, False, False, False]
    # Row 1 has no padding: plain causal.
    assert mask[1, 0].tolist() == torch.ones(4, 4, dtype=torch.bool).tril().tolist()


def test_learned_positions_are_rejected():
    model = tiny_model(position="learned")
    with pytest.raises(ValueError):
        generate_batch(model, PROMPTS, max_new_tokens=5)


def test_too_long_is_rejected():
    model = tiny_model()
    with pytest.raises(ValueError):
        generate_batch(model, [[1] * 60], max_new_tokens=10)
