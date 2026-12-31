"""
Milestone 3 tests: our hand-written AdamW must match PyTorch's exactly.

Run with:  python -m pytest tests/test_adamw.py -v
"""

import torch

from llm.adamw import AdamW, make_param_groups
from llm.config import ModelConfig
from llm.model import GPT


def run_optimizer(optimizer_class, steps=25):
    """Train a small regression problem; return the final parameters."""
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(8, 4))
    bias = torch.nn.Parameter(torch.randn(4))
    optimizer = optimizer_class(
        [{"params": [weight], "weight_decay": 0.1}, {"params": [bias], "weight_decay": 0.0}],
        lr=1e-2, betas=(0.9, 0.95), eps=1e-8,
    )
    data_generator = torch.Generator().manual_seed(1)
    for _ in range(steps):
        x = torch.randn(16, 8, generator=data_generator)
        target = torch.randn(16, 4, generator=data_generator)
        loss = ((x @ weight + bias - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return weight.detach(), bias.detach()


def test_matches_torch_adamw():
    our_weight, our_bias = run_optimizer(AdamW)
    torch_weight, torch_bias = run_optimizer(torch.optim.AdamW)
    assert torch.allclose(our_weight, torch_weight, atol=1e-6)
    assert torch.allclose(our_bias, torch_bias, atol=1e-6)


def test_weight_decay_alone_shrinks_weights():
    # With a zero gradient, only decay acts: w <- w * (1 - lr * wd) each step.
    weight = torch.nn.Parameter(torch.ones(3))
    optimizer = AdamW([weight], lr=0.1, weight_decay=0.5)
    weight.grad = torch.zeros(3)
    optimizer.step()
    assert torch.allclose(weight.detach(), torch.full((3,), 1 - 0.1 * 0.5))


def test_param_groups_decay_only_matrices():
    model = GPT(ModelConfig(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4))
    decay_group, no_decay_group = make_param_groups(model, weight_decay=0.1)
    assert all(p.dim() >= 2 for p in decay_group["params"])
    assert all(p.dim() == 1 for p in no_decay_group["params"])
    total = len(decay_group["params"]) + len(no_decay_group["params"])
    assert total == len(list(model.parameters()))
