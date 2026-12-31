"""
Milestone 4 tests: RoPE, RMSNorm, SwiGLU, QK-norm, weight tying, LR schedule.

Run with:  python -m pytest tests/test_modern.py -v
"""

import math

import pytest
import torch
import torch.nn.functional as F

from llm.adamw import AdamW, make_param_groups
from llm.config import ModelConfig, TrainConfig, config_from_dict
from llm.lr_schedule import learning_rate_at
from llm.mlp import GeluMLP, SwiGLUMLP
from llm.model import GPT
from llm.norms import RMSNorm
from llm.rope import RotaryEmbedding

TINY = dict(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4)

# Each flag on its own, plus everything at once.
FLAG_VARIANTS = {
    "rope": dict(position="rope"),
    "rmsnorm": dict(norm="rmsnorm"),
    "swiglu": dict(mlp="swiglu"),
    "qk_norm": dict(qk_norm=True),
    "tied": dict(tie_weights=True),
    "all": dict(position="rope", norm="rmsnorm", mlp="swiglu", qk_norm=True, tie_weights=True),
}


def tiny_model(**overrides):
    torch.manual_seed(0)
    return GPT(ModelConfig(**{**TINY, **overrides}))


def random_tokens(batch=4, seq_len=16, seed=1):
    return torch.randint(0, 64, (batch, seq_len), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

def test_rope_position_zero_is_identity():
    rope = RotaryEmbedding(head_dim=8, max_positions=4)
    x = torch.randn(1, 1, 1, 8)  # one token at position 0: angle 0, no rotation
    assert torch.allclose(rope(x), x, atol=1e-6)


def test_rope_preserves_vector_length():
    # Rotations never stretch or shrink a vector.
    rope = RotaryEmbedding(head_dim=16, max_positions=32)
    x = torch.randn(2, 3, 32, 16)
    assert torch.allclose(rope(x).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_scores_depend_only_on_relative_distance():
    # The key property: q at position m and k at position n give the same dot
    # product as q at m+s and k at n+s. Only the distance m-n matters.
    rope = RotaryEmbedding(head_dim=16, max_positions=64)
    q = torch.randn(16)
    k = torch.randn(16)

    def rotated_dot(q_position, k_position):
        q_rotated = rope(q.view(1, 1, 1, 16), start_position=q_position)
        k_rotated = rope(k.view(1, 1, 1, 16), start_position=k_position)
        return (q_rotated * k_rotated).sum().item()

    assert math.isclose(rotated_dot(10, 3), rotated_dot(40, 33), rel_tol=1e-4)
    assert not math.isclose(rotated_dot(10, 3), rotated_dot(10, 4), rel_tol=1e-4)


def test_rope_removes_position_table():
    assert tiny_model(position="rope").position_embedding is None
    learned = tiny_model().count_parameters()["total"]
    rope = tiny_model(position="rope").count_parameters()["total"]
    assert learned - rope == 16 * 32  # context_length x d_model


# ---------------------------------------------------------------------------
# RMSNorm, SwiGLU
# ---------------------------------------------------------------------------

def test_rmsnorm_matches_pytorch():
    norm = RMSNorm(32)
    with torch.no_grad():
        norm.weight.normal_()
    x = torch.randn(4, 7, 32) * 3 + 1
    expected = F.rms_norm(x, (32,), norm.weight, eps=1e-6)
    assert torch.allclose(norm(x), expected, atol=1e-5)


def test_swiglu_has_same_parameter_count_as_gelu_at_our_size():
    config = ModelConfig()  # d_model 384: hidden 1536 for GELU, 1024 for SwiGLU
    gelu = sum(p.numel() for p in GeluMLP(config).parameters())
    swiglu = sum(p.numel() for p in SwiGLUMLP(config).parameters())
    weights_only_gelu = 2 * 384 * 1536
    weights_only_swiglu = 3 * 384 * 1024
    assert weights_only_gelu == weights_only_swiglu
    # Biases differ slightly (1024*2 + 384 vs 1536 + 384), weights are equal.
    assert abs(gelu - swiglu) < 1000


# ---------------------------------------------------------------------------
# Weight tying
# ---------------------------------------------------------------------------

def test_tied_weights_share_one_matrix():
    model = tiny_model(tie_weights=True)
    assert model.lm_head.weight is model.token_embedding.weight
    untied = tiny_model().count_parameters()["total"]
    tied = model.count_parameters()["total"]
    assert untied - tied == 64 * 32  # one vocab x d_model matrix saved


def test_tied_matrix_gets_gradient_from_both_uses():
    model = tiny_model(tie_weights=True)
    tokens = random_tokens()
    _, loss = model(tokens, tokens)
    loss.backward()
    # Rows for tokens that never appear in the input still get gradient,
    # because every row is used by the output layer.
    unused_ids = set(range(64)) - set(tokens.flatten().tolist())
    some_unused = next(iter(unused_ids))
    assert model.token_embedding.weight.grad[some_unused].abs().sum() > 0


# ---------------------------------------------------------------------------
# Every variant must still be a correct causal language model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", FLAG_VARIANTS)
def test_variant_is_causal(variant):
    model = tiny_model(**FLAG_VARIANTS[variant]).eval()
    tokens = random_tokens(batch=1)
    altered = tokens.clone()
    altered[0, 5] = (altered[0, 5] + 1) % 64
    with torch.no_grad():
        original, _ = model(tokens)
        changed, _ = model(altered)
    assert torch.allclose(original[:, :5], changed[:, :5], atol=1e-6)


@pytest.mark.parametrize("variant", FLAG_VARIANTS)
def test_variant_manual_attention_matches_sdpa(variant):
    sdpa = tiny_model(**FLAG_VARIANTS[variant], attention_impl="sdpa").eval()
    manual = tiny_model(**FLAG_VARIANTS[variant], attention_impl="manual").eval()
    manual.load_state_dict(sdpa.state_dict())
    tokens = random_tokens()
    with torch.no_grad():
        assert torch.allclose(sdpa(tokens)[0], manual(tokens)[0], atol=1e-5)


@pytest.mark.parametrize("variant", FLAG_VARIANTS)
def test_variant_starts_near_uniform_and_overfits(variant):
    model = tiny_model(**FLAG_VARIANTS[variant])
    x = random_tokens(batch=2)
    y = random_tokens(batch=2, seed=3)
    _, initial_loss = model(x, y)
    assert abs(initial_loss.item() - math.log(64)) < 0.2
    optimizer = AdamW(make_param_groups(model, weight_decay=0.0), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05


def test_old_checkpoint_config_loads_as_baseline():
    # An M3 checkpoint has none of the M4 fields; they must default to the baseline.
    m3_values = dict(vocab_size=4096, context_length=512, d_model=384, n_layer=8,
                     n_head=6, mlp_ratio=4, bias=True, attention_impl="sdpa")
    config = config_from_dict(ModelConfig, m3_values)
    assert (config.position, config.norm, config.mlp, config.qk_norm, config.tie_weights) == \
        ("learned", "layernorm", "gelu", False, False)


def test_unknown_flag_value_is_rejected():
    with pytest.raises(ValueError):
        ModelConfig(norm="batchnorm")


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------

def test_constant_schedule():
    config = TrainConfig(learning_rate=1e-3)
    assert learning_rate_at(0, 1000, config) == 1e-3
    assert learning_rate_at(999, 1000, config) == 1e-3


def test_cosine_schedule_shape():
    config = TrainConfig(learning_rate=1e-3, lr_schedule="cosine", warmup_steps=100, min_lr_ratio=0.1)
    total = 1000
    rates = [learning_rate_at(step, total, config) for step in range(total + 1)]
    assert math.isclose(rates[0], 1e-5)                 # warmup starts small (peak / 100)
    assert math.isclose(rates[99], 1e-3)                # reaches the peak at the end of warmup
    assert math.isclose(rates[100], 1e-3)               # decay starts at the peak
    assert math.isclose(rates[total], 1e-4)             # ends at peak * min_lr_ratio
    assert math.isclose(rates[550], 0.55e-3, rel_tol=1e-6)  # halfway: midpoint of peak and min
    warmup = rates[:100]
    decay = rates[100:]
    assert all(a < b for a, b in zip(warmup, warmup[1:]))   # rising during warmup
    assert all(a >= b for a, b in zip(decay, decay[1:]))    # never rising after it
