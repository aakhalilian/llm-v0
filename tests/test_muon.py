"""
Milestone 5 tests: Newton-Schulz orthogonalization, the Muon update, and
which parameters go to which optimizer.

Run with:  python -m pytest tests/test_muon.py -v
"""

import math

import pytest
import torch

from llm.config import ModelConfig, TrainConfig
from llm.lr_schedule import learning_rate_at, lr_multiplier_at
from llm.model import GPT
from llm.muon import Muon, newton_schulz_orthogonalize
from llm.optimizers import build_optimizers, set_learning_rates, split_parameters_for_muon

ALL_MODERN = dict(position="rope", norm="rmsnorm", mlp="swiglu", qk_norm=True, tie_weights=True)


def tiny_model(**overrides):
    torch.manual_seed(0)
    values = dict(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4)
    values.update(overrides)
    return GPT(ModelConfig(**values))


def ill_conditioned_matrix(rows, cols, seed=0, spread=100.0):
    """A matrix whose singular values span `spread` (1 down to 1/spread), like a real gradient's."""
    generator = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(rows, rows, generator=generator))
    v, _ = torch.linalg.qr(torch.randn(cols, cols, generator=generator))
    rank = min(rows, cols)
    singular_values = torch.logspace(0, -math.log10(spread), rank)
    return u[:, :rank] @ torch.diag(singular_values) @ v[:, :rank].T


# ---------------------------------------------------------------------------
# Newton-Schulz
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(64, 64), (32, 96), (96, 32)])
def test_newton_schulz_flattens_singular_values(shape):
    matrix = ill_conditioned_matrix(*shape)
    before = torch.linalg.svdvals(matrix)
    after = torch.linalg.svdvals(newton_schulz_orthogonalize(matrix).float())
    assert before.max() / before.min() > 90            # started 100x apart
    # Keller Jordan's coefficients land roughly in [0.7, 1.2] after 5 rounds.
    assert after.max() < 1.25
    assert after.min() > 0.5


def test_newton_schulz_cannot_lift_the_tiniest_directions():
    # A known limit, not a bug (PyTorch's version behaves the same): a direction
    # 1000x weaker than the strongest starts so close to 0 that 5 rounds don't
    # reach 1. Each round multiplies a small value by about a = 3.4, and
    # 3.4^5 ~ 450. Most of the spectrum is still flattened.
    after = torch.linalg.svdvals(newton_schulz_orthogonalize(ill_conditioned_matrix(64, 64, spread=1000.0)).float())
    assert after.min() < 0.3
    assert torch.median(after) > 0.7


def test_newton_schulz_keeps_the_directions():
    # The result should point the same way as U V^T from the exact SVD.
    matrix = ill_conditioned_matrix(48, 80)
    u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    exact = u @ vh
    approx = newton_schulz_orthogonalize(matrix).float()
    cosine = (exact * approx).sum() / (exact.norm() * approx.norm())
    assert cosine > 0.95


def test_newton_schulz_stack_equals_one_by_one():
    stack = torch.stack([ill_conditioned_matrix(16, 24, seed=s) for s in range(3)])
    together = newton_schulz_orthogonalize(stack)
    for index in range(3):
        alone = newton_schulz_orthogonalize(stack[index])
        assert torch.allclose(together[index].float(), alone.float(), atol=1e-2)


def test_newton_schulz_ignores_input_scale():
    # Only directions survive: a gradient 1000x bigger gives the same update.
    matrix = ill_conditioned_matrix(32, 32)
    small = newton_schulz_orthogonalize(matrix).float()
    big = newton_schulz_orthogonalize(1000 * matrix).float()
    # Not bit-identical: bf16 rounds 1000x-bigger numbers differently.
    assert (small - big).norm() / small.norm() < 0.05


# ---------------------------------------------------------------------------
# The Muon step
# ---------------------------------------------------------------------------

def run_muon(optimizer_factory, steps=10):
    """A small regression problem on one weight matrix; returns the final weight."""
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(24, 40) * 0.1)
    optimizer = optimizer_factory([weight])
    data_generator = torch.Generator().manual_seed(1)
    for _ in range(steps):
        x = torch.randn(16, 40, generator=data_generator)
        target = torch.randn(16, 24, generator=data_generator)
        loss = ((x @ weight.T - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return weight.detach()


def test_matches_pytorch_muon_with_moonshot_scaling():
    # torch.optim.Muon (PyTorch >= 2.9) implements the same algorithm; with
    # adjust_lr_fn="match_rms_adamw" it uses the same 0.2 * sqrt(max) scale.
    ours = run_muon(lambda params: Muon(params, lr=0.02, momentum=0.95, weight_decay=0.1))
    reference = run_muon(lambda params: torch.optim.Muon(
        params, lr=0.02, momentum=0.95, weight_decay=0.1, adjust_lr_fn="match_rms_adamw"))
    # Both run Newton-Schulz in bf16 (about 3 significant digits) with a slightly
    # different operation order, so they agree to ~1%, not bit for bit.
    relative_difference = (ours - reference).norm() / reference.norm()
    assert relative_difference < 0.02


def test_update_rms_is_point_two_times_lr():
    # Moonshot's scaling: every entry moves by about 0.2 * lr (RMS), any shape.
    for rows, cols in [(64, 64), (32, 128), (128, 32)]:
        weight = torch.nn.Parameter(torch.zeros(rows, cols))
        weight.grad = torch.randn(rows, cols)
        lr = 0.01
        Muon([weight], lr=lr, momentum=0.0, nesterov=False).step()
        rms = weight.detach().pow(2).mean().sqrt().item()
        assert 0.6 * 0.2 * lr < rms < 1.25 * 0.2 * lr


def test_split_orthogonalizes_each_block_separately():
    # A (3d x d) fused matrix with blocks of very different sizes: with split=3
    # each block gets its own unit-sized update; without, the big block dominates.
    d = 32
    grad = torch.cat([100 * torch.randn(d, d), torch.randn(d, d), 0.01 * torch.randn(d, d)])

    def block_update_norms(split):
        weight = torch.nn.Parameter(torch.zeros(3 * d, d))
        weight.grad = grad.clone()
        Muon([{"params": [weight], "split": split}], lr=1.0, momentum=0.0, nesterov=False).step()
        return [weight.detach()[i * d:(i + 1) * d].norm().item() for i in range(3)]

    separate = block_update_norms(split=3)
    together = block_update_norms(split=1)
    assert max(separate) / min(separate) < 1.3      # all three blocks move about equally
    assert together[0] / together[2] > 10           # the big block takes almost everything


def test_weight_decay_alone_shrinks_weights():
    weight = torch.nn.Parameter(torch.ones(4, 4))
    weight.grad = torch.zeros(4, 4)  # zero gradient: orthogonalizes to ~0, only decay acts
    Muon([weight], lr=0.1, weight_decay=0.5).step()
    assert torch.allclose(weight.detach(), torch.full((4, 4), 1 - 0.1 * 0.5), atol=1e-6)


def test_muon_rejects_vectors():
    with pytest.raises(ValueError):
        Muon([torch.nn.Parameter(torch.zeros(8))])


# ---------------------------------------------------------------------------
# Which parameter goes where
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("overrides", [{}, ALL_MODERN], ids=["baseline", "all_modern"])
def test_every_parameter_has_exactly_one_optimizer(overrides):
    model = tiny_model(**overrides)
    optimizers = build_optimizers(model, TrainConfig(optimizer="muon"))
    seen = [id(p) for optimizer in optimizers for group in optimizer.param_groups for p in group["params"]]
    assert len(seen) == len(set(seen))                                 # no parameter twice
    assert set(seen) == {id(p) for p in model.parameters()}           # none forgotten


def test_muon_gets_only_block_matrices():
    model = tiny_model(**ALL_MODERN)
    fused_qkv, other_matrices, rest = split_parameters_for_muon(model)
    names = {id(p): name for name, p in model.named_parameters()}
    for param in fused_qkv + other_matrices:
        assert param.dim() == 2 and names[id(param)].startswith("blocks.")
    assert len(fused_qkv) == model.config.n_layer
    # The (tied) embedding / lm_head is NOT on Muon.
    assert any(p is model.token_embedding.weight for p in rest)


def test_untied_lm_head_stays_on_adamw():
    model = tiny_model()
    _, _, rest = split_parameters_for_muon(model)
    assert any(p is model.lm_head.weight for p in rest)
    assert any(p is model.position_embedding.weight for p in rest)


def test_adamw_option_is_unchanged():
    model = tiny_model()
    optimizers = build_optimizers(model, TrainConfig())
    assert len(optimizers) == 1 and type(optimizers[0]).__name__ == "AdamW"


def test_schedule_scales_each_optimizer_from_its_own_peak():
    config = TrainConfig(optimizer="muon", learning_rate=1e-3, muon_learning_rate=4e-3,
                         lr_schedule="cosine", warmup_steps=10)
    optimizers = build_optimizers(tiny_model(), config)
    set_learning_rates(optimizers, lr_multiplier_at(5, 100, config))   # halfway through warmup
    muon, adamw = optimizers
    assert math.isclose(muon.param_groups[0]["lr"], 4e-3 * 0.6)
    assert math.isclose(adamw.param_groups[0]["lr"], 1e-3 * 0.6)
    assert math.isclose(learning_rate_at(5, 100, config), 1e-3 * 0.6)


def test_unknown_optimizer_is_rejected():
    with pytest.raises(ValueError):
        TrainConfig(optimizer="sgd")


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def test_muon_overfits_a_tiny_batch():
    model = tiny_model(**ALL_MODERN)
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(0, 64, (2, 16), generator=generator)
    y = torch.randint(0, 64, (2, 16), generator=generator)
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
