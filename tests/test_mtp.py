"""
Milestone 8 tests: multi-token prediction (DeepSeek-V3).

Run with:  python -m pytest tests/test_mtp.py -v

The important ones:
  - test_module_k_sees_exactly_the_next_k_tokens: the causal chain. Depth k at
    position i may use tokens up to t(i+k), and nothing after.
  - test_mtp_cannot_learn_random_tokens: the targets are really two tokens
    ahead. If they were off by one (the token the module is GIVEN), it would
    learn to copy it and its loss would collapse on pure noise.
  - test_main_loss_is_untouched: the logged loss is the plain next-token loss.
"""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.config import ModelConfig, TrainConfig
from llm.model import GPT
from llm.moe import DeepSeekMoE
from llm.mtp import mtp_logits, total_mtp_loss
from llm.optimizers import build_optimizers

TINY = dict(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4,
            position="rope", norm="rmsnorm", mlp="swiglu", tie_weights=True, qk_norm=True, bias=False)


def tiny_model(seed=0, **overrides):
    torch.manual_seed(seed)
    return GPT(ModelConfig(**{**TINY, **overrides}))


def random_tokens(batch=2, seq_len=16, seed=1, vocab=64):
    return torch.randint(0, vocab, (batch, seq_len), generator=torch.Generator().manual_seed(seed))


def inputs_and_targets(tokens):
    """A (B, T+1) window -> inputs t(0..T-1) and targets t(1..T), as the batch loader does."""
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


# ---------------------------------------------------------------------------
# Config and structure
# ---------------------------------------------------------------------------

def test_mtp_is_off_by_default_and_old_checkpoints_still_load():
    model = tiny_model()
    assert len(model.mtp_modules) == 0
    x, y = inputs_and_targets(random_tokens(seq_len=17))
    model(x, y)
    assert model.mtp_losses is None and total_mtp_loss(model) == 0.0
    assert not any(key.startswith("mtp_modules") for key in model.state_dict())


def test_depth_must_be_sensible():
    with pytest.raises(ValueError, match="mtp_depth"):
        ModelConfig(**{**TINY, "mtp_depth": -1})
    with pytest.raises(ValueError, match="mtp_loss_weight"):
        ModelConfig(**{**TINY, "mtp_depth": 1, "mtp_loss_weight": -0.1})


def test_one_loss_per_depth_and_logits_get_shorter():
    model = tiny_model(mtp_depth=3)
    x, y = inputs_and_targets(random_tokens(seq_len=17))
    model(x, y)
    assert model.mtp_losses.shape == (3,)
    # Fresh model: every depth predicts close to uniform, loss ~ ln(64).
    assert torch.allclose(model.mtp_losses, torch.full((3,), math.log(64)), atol=0.3)
    logits = mtp_logits(model, model.last_hidden_states(x), x)
    assert [tuple(l.shape) for l in logits] == [(2, 15, 64), (2, 14, 64), (2, 13, 64)]


def test_no_targets_means_no_mtp_work():
    # Generation calls model(ids) without targets: the modules must not run.
    model = tiny_model(mtp_depth=1)
    model(random_tokens())
    assert model.mtp_losses is None


def test_mtp_block_follows_the_main_blocks_design():
    # With MoE, the extra block is an MoE block too (as in DeepSeek-V3).
    model = tiny_model(mtp_depth=1, mlp="moe", moe_routed_experts=4, moe_top_k=2,
                       moe_shared_experts=1, moe_expert_hidden=16, moe_dense_layers=1)
    assert isinstance(model.mtp_modules[0].block.mlp, DeepSeekMoE)


def test_parameter_and_flop_bookkeeping():
    base, with_mtp = tiny_model(), tiny_model(mtp_depth=1)
    base_counts, mtp_counts = base.count_parameters(), with_mtp.count_parameters()
    module_size = sum(p.numel() for p in with_mtp.mtp_modules.parameters())
    assert mtp_counts["mtp"] == module_size and base_counts["mtp"] == 0
    assert mtp_counts["total"] == base_counts["total"] + module_size
    # One more block + projection + one more lm_head pass.
    extra = with_mtp.flops_per_token() - base.flops_per_token()
    assert extra > 6 * module_size


# ---------------------------------------------------------------------------
# The losses
# ---------------------------------------------------------------------------

def test_main_loss_is_untouched():
    # Same weights for the main model, with and without MTP modules attached:
    # the main loss must be identical (MTP is only added in train.py).
    with_mtp = tiny_model(mtp_depth=2)
    without = tiny_model(mtp_depth=2)
    without.mtp_modules = nn.ModuleList()
    x, y = inputs_and_targets(random_tokens(seq_len=17))
    _, loss_with = with_mtp(x, y)
    _, loss_without = without(x, y)
    assert torch.equal(loss_with, loss_without)


def test_losses_use_targets_k_plus_one_ahead():
    model = tiny_model(mtp_depth=2)
    tokens = random_tokens(seq_len=17)
    x, y = inputs_and_targets(tokens)
    model(x, y)
    logits = mtp_logits(model, model.last_hidden_states(x), x)
    for depth, depth_logits in enumerate(logits, start=1):
        # Position i of depth k predicts t(i+k+1), straight from the raw token window.
        expected = tokens[:, depth + 1:]
        manual = F.cross_entropy(depth_logits.float().reshape(-1, 64), expected.reshape(-1))
        assert torch.allclose(model.mtp_losses[depth - 1], manual)


def test_total_is_weight_times_mean():
    model = tiny_model(mtp_depth=2, mtp_loss_weight=0.3)
    x, y = inputs_and_targets(random_tokens(seq_len=17))
    model(x, y)
    assert torch.allclose(total_mtp_loss(model), 0.3 * model.mtp_losses.mean())


@pytest.mark.parametrize("depth", [1, 2])
def test_module_k_sees_exactly_the_next_k_tokens(depth):
    """
    Depth k's prediction at position i uses tokens t(0)..t(i+k), and must
    change when t(i+k) changes but not when t(i+k+1) (its own target) or
    anything later changes.
    """
    model = tiny_model(mtp_depth=depth).eval()
    x = random_tokens(batch=1)
    position = 5

    def prediction(tokens):
        return mtp_logits(model, model.last_hidden_states(tokens), tokens)[depth - 1][0, position]

    reference = prediction(x)
    last_visible = position + depth
    for changed in range(16):
        modified = x.clone()
        modified[0, changed] = (modified[0, changed] + 1) % 64
        moved = not torch.allclose(prediction(modified), reference, atol=1e-6)
        if changed <= last_visible:
            assert moved, f"depth {depth}: token {changed} should matter at position {position}"
        else:
            assert not moved, f"depth {depth}: token {changed} is in the future of position {position}"


def test_mtp_gradient_reaches_the_main_model():
    # The point of MTP: its loss shapes the main model's representations too.
    model = tiny_model(mtp_depth=1)
    x, y = inputs_and_targets(random_tokens(seq_len=17))
    model(x, y)
    total_mtp_loss(model).backward()
    assert model.blocks[0].attention.qkv_projection.weight.grad.abs().sum() > 0
    assert model.token_embedding.weight.grad.abs().sum() > 0


def test_mtp_cannot_learn_random_tokens():
    """
    Fresh uniformly random tokens every step: t(i+2) is unpredictable, so the
    MTP loss must stay near ln(vocab). If the targets were off by one (t(i+1),
    the token the module is given as input), it could just copy it and its
    loss would fall towards 0. The main loss stays near ln(vocab) too.
    """
    vocab = 16
    model = tiny_model(vocab_size=vocab, mtp_depth=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(150):
        x, y = inputs_and_targets(random_tokens(batch=8, seq_len=17, seed=step, vocab=vocab))
        _, loss = model(x, y)
        optimizer.zero_grad()
        (loss + total_mtp_loss(model)).backward()
        optimizer.step()
    assert model.mtp_losses.item() > math.log(vocab) - 0.15


def test_mtp_learns_a_pattern_two_tokens_ahead():
    """
    The positive version: a sequence where t(i+2) is predictable (a repeating
    pattern) must drive the MTP loss towards 0.
    """
    model = tiny_model(mtp_depth=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    pattern = torch.tensor([3, 17, 42, 8, 25])
    tokens = pattern.repeat(4)[:17].unsqueeze(0).repeat(4, 1)
    x, y = inputs_and_targets(tokens)
    for _ in range(200):
        _, loss = model(x, y)
        optimizer.zero_grad()
        (loss + total_mtp_loss(model)).backward()
        optimizer.step()
    assert loss.item() < 0.05
    assert model.mtp_losses.max().item() < 0.05


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def test_mtp_matrices_go_to_muon_and_norms_to_adamw():
    model = tiny_model(mtp_depth=1)
    muon, adamw = build_optimizers(model, TrainConfig(optimizer="muon"))
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    module = model.mtp_modules[0]
    assert id(module.projection.weight) in muon_ids
    assert id(module.block.mlp.down_projection.weight) in muon_ids
    assert id(module.hidden_norm.weight) in adamw_ids
    # Every parameter exactly once.
    all_ids = [id(p) for p in model.parameters()]
    assert sorted(all_ids) == sorted(muon_ids | adamw_ids) and not (muon_ids & adamw_ids)
