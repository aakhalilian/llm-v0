"""
Milestone 3 tests: the GPT model, its pieces, and sampling.

They use a tiny model on the CPU (float32), so they run in a few seconds and
results are exact enough to compare tightly. Run with:
    python -m pytest tests/test_model.py -v
"""

import math

import pytest
import torch
import torch.nn.functional as F

from llm.adamw import AdamW, make_param_groups
from llm.config import ModelConfig
from llm.model import GPT
from llm.norms import LayerNorm
from llm.sampling import generate

TINY = dict(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4)


def tiny_model(**overrides):
    torch.manual_seed(0)
    return GPT(ModelConfig(**{**TINY, **overrides}))


def random_tokens(batch=4, seq_len=16, vocab=64, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (batch, seq_len), generator=generator)


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------

def test_layernorm_matches_pytorch():
    torch.manual_seed(0)
    ours = LayerNorm(32)
    with torch.no_grad():
        ours.weight.normal_()
        ours.bias.normal_()
    x = torch.randn(4, 7, 32) * 5 + 3
    expected = F.layer_norm(x, (32,), ours.weight, ours.bias, eps=1e-5)
    assert torch.allclose(ours(x), expected, atol=1e-5)


def test_head_dim_must_divide():
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_head=4)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

def test_output_shapes():
    model = tiny_model()
    tokens = random_tokens()
    logits, loss = model(tokens, tokens)
    assert logits.shape == (4, 16, 64)
    assert loss.shape == ()


def test_loss_without_targets_is_none():
    model = tiny_model()
    _, loss = model(random_tokens())
    assert loss is None


def test_initial_loss_is_close_to_uniform_guessing():
    # Small init -> near-uniform predictions -> loss ~ ln(vocab_size).
    model = tiny_model()
    tokens = random_tokens()
    _, loss = model(tokens, random_tokens(seed=2))
    assert abs(loss.item() - math.log(64)) < 0.15


def test_parameter_count_matches_formula():
    V, T, d, L, r = 64, 16, 32, 2, 4
    per_block = (
        2 * (2 * d)                      # two LayerNorms (weight + bias)
        + (d * 3 * d + 3 * d)            # qkv projection
        + (d * d + d)                    # attention output projection
        + (d * r * d + r * d)            # MLP up
        + (r * d * d + d)                # MLP down
    )
    expected = V * d + T * d + L * per_block + 2 * d + d * V
    assert tiny_model().count_parameters()["total"] == expected


def test_causality_future_tokens_do_not_affect_the_past():
    # Changing the token at position 5 may change predictions at positions
    # 5..15, but must leave positions 0..4 bit-for-bit unchanged.
    model = tiny_model().eval()
    tokens = random_tokens(batch=1)
    altered = tokens.clone()
    altered[0, 5] = (altered[0, 5] + 1) % 64
    with torch.no_grad():
        original_logits, _ = model(tokens)
        altered_logits, _ = model(altered)
    assert torch.allclose(original_logits[:, :5], altered_logits[:, :5], atol=1e-6)
    assert not torch.allclose(original_logits[:, 5:], altered_logits[:, 5:], atol=1e-6)


def test_manual_attention_matches_sdpa():
    sdpa_model = tiny_model(attention_impl="sdpa").eval()
    manual_model = tiny_model(attention_impl="manual").eval()
    manual_model.load_state_dict(sdpa_model.state_dict())
    tokens = random_tokens()
    with torch.no_grad():
        sdpa_logits, _ = sdpa_model(tokens)
        manual_logits, _ = manual_model(tokens)
    assert torch.allclose(sdpa_logits, manual_logits, atol=1e-5)


def test_attention_weights_are_causal_and_normalized():
    model = tiny_model(attention_impl="manual").eval()
    attention = model.blocks[0].attention
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        _, weights = attention(x, return_weights=True)
    assert weights.shape == (2, 4, 10, 10)                      # (B, heads, T, T)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 10), atol=1e-5)
    future = torch.ones(10, 10, dtype=torch.bool).triu(diagonal=1)
    assert torch.all(weights[..., future] == 0)                 # nothing above the diagonal


def test_sequence_longer_than_context_raises():
    with pytest.raises(ValueError):
        tiny_model()(random_tokens(seq_len=17))


def test_overfits_one_batch():
    # The milestone rule: a correct model + optimizer must memorize one batch.
    model = tiny_model()
    optimizer = AdamW(make_param_groups(model, weight_decay=0.0), lr=3e-3)
    x = random_tokens(batch=2)
    y = random_tokens(batch=2, seed=3)  # random targets: pure memorization
    for _ in range(300):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def test_generate_appends_tokens():
    model = tiny_model()
    prompt = random_tokens(batch=2, seq_len=3)
    output = generate(model, prompt, max_new_tokens=5)
    assert output.shape == (2, 8)
    assert torch.equal(output[:, :3], prompt)


def test_generate_handles_more_tokens_than_context():
    # Past context_length the model must keep only the most recent tokens.
    model = tiny_model()
    output = generate(model, random_tokens(batch=1, seq_len=10), max_new_tokens=20)
    assert output.shape == (1, 30)


def test_top_k_1_equals_greedy():
    model = tiny_model()
    prompt = random_tokens(batch=1, seq_len=4)
    torch.manual_seed(0)
    greedy = generate(model, prompt, max_new_tokens=8, temperature=0)
    torch.manual_seed(123)
    top1 = generate(model, prompt, max_new_tokens=8, temperature=1.0, top_k=1)
    assert torch.equal(greedy, top1)


def test_generate_stops_at_stop_token():
    model = tiny_model()
    prompt = random_tokens(batch=1, seq_len=4)
    greedy = generate(model, prompt, max_new_tokens=1, temperature=0)
    first_new_token = int(greedy[0, -1])
    output = generate(model, prompt, max_new_tokens=10, temperature=0, stop_token_id=first_new_token)
    assert output.shape == (1, 5)
