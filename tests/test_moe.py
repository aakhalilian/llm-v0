"""
Milestone 7 tests: DeepSeekMoE routing, expert computation, load balancing,
parameter counting, and Muon on stacked experts.

Run with:  python -m pytest tests/test_moe.py -v

The central one is test_moe_matches_a_token_by_token_reference: the sorted,
batched dispatch must give exactly what you'd get by running each token
through its chosen experts one at a time.
"""

import pytest
import torch
import torch.nn.functional as F

from llm.config import ModelConfig, TrainConfig
from llm.mlp import SwiGLUMLP
from llm.model import GPT
from llm.moe import DeepSeekMoE, max_violation, read_and_reset_expert_load, total_aux_loss, update_load_balancing
from llm.muon import Muon
from llm.optimizers import build_optimizers

# Tiny: d_model 32, 8 routed experts of width 16, top-2, 1 shared expert.
TINY = dict(vocab_size=64, context_length=16, d_model=32, n_layer=2, n_head=4,
            position="rope", norm="rmsnorm", tie_weights=True, qk_norm=True)
MOE = dict(mlp="moe", moe_routed_experts=8, moe_top_k=2, moe_shared_experts=1,
           moe_expert_hidden=16, moe_dense_layers=1)


def tiny_config(**overrides):
    return ModelConfig(**{**TINY, **MOE, **overrides})


def tiny_layer(**overrides):
    torch.manual_seed(0)
    return DeepSeekMoE(tiny_config(**overrides))


def random_tokens(batch=2, seq_len=16, seed=1):
    return torch.randint(0, 64, (batch, seq_len), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------
# Config and structure
# ---------------------------------------------------------------------------

def test_top_k_must_fit_the_experts():
    with pytest.raises(ValueError, match="moe_top_k"):
        tiny_config(moe_top_k=9)


def test_first_layers_stay_dense():
    model = GPT(tiny_config())
    assert isinstance(model.blocks[0].mlp, SwiGLUMLP)
    assert isinstance(model.blocks[1].mlp, DeepSeekMoE)


def test_dense_models_are_unchanged():
    # No MoE anywhere: active = total, and no bias buffers in the checkpoint.
    model = GPT(ModelConfig(**{**TINY, "mlp": "swiglu"}))
    counts = model.count_parameters()
    assert counts["active"] == counts["total"]
    assert not any("expert_bias" in key for key in model.state_dict())


def test_expert_bias_is_saved_but_not_trained():
    model = GPT(tiny_config())
    assert "blocks.1.mlp.expert_bias" in model.state_dict()                   # needed for routing at inference
    assert "expert_bias" not in {name.split(".")[-1] for name, _ in model.named_parameters()}


def test_active_parameters():
    # A token uses top_k = 2 of the 8 routed experts; the other 6 are inactive.
    model = GPT(tiny_config())
    per_expert = 3 * 32 * 16          # gate + up (16 x 32) and down (32 x 16)
    counts = model.count_parameters()
    assert counts["total"] - counts["active"] == 6 * per_expert   # one MoE layer


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def test_gates_are_normalized_affinities_of_the_chosen_experts():
    layer = tiny_layer()
    x = torch.randn(10, 32)
    chosen, gates, affinities = layer.route(x)
    assert chosen.shape == (10, 2) and gates.shape == (10, 2)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(10), atol=1e-6)
    # Without bias, the chosen experts are the 2 highest affinities.
    assert torch.equal(chosen.sort(dim=-1).values, affinities.topk(2, dim=-1).indices.sort(dim=-1).values)


def test_bias_changes_which_experts_run_but_not_their_weights():
    layer = tiny_layer()
    x = torch.randn(10, 32)
    _, _, affinities = layer.route(x)
    with torch.no_grad():
        layer.expert_bias[5] = 10.0          # far above any affinity (which is < 1)
    chosen, gates, _ = layer.route(x)
    assert (chosen == 5).any(dim=-1).all()   # expert 5 is now chosen for every token
    # ...but its gate is still computed from its affinity, not affinity + 10.
    expected = affinities.gather(-1, chosen)
    expected = expected / expected.sum(dim=-1, keepdim=True)
    assert torch.allclose(gates, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# The expert computation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("impl", ["loop", "grouped"])
def test_moe_matches_a_token_by_token_reference(impl):
    layer = tiny_layer(moe_impl=impl).eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        output = layer(x)
        tokens = x.reshape(-1, 32)
        chosen, gates, _ = layer.route(tokens)
        expected = []
        for t in range(tokens.size(0)):
            token = tokens[t]
            total = layer.shared_experts(token)
            for slot in range(layer.top_k):
                e = chosen[t, slot]
                hidden = F.silu(layer.gate_weights[e] @ token) * (layer.up_weights[e] @ token)
                total = total + gates[t, slot] * (layer.down_weights[e] @ hidden)
            expected.append(total)
    assert torch.allclose(output.reshape(-1, 32), torch.stack(expected), atol=1e-5)


def test_grouped_and_loop_give_the_same_gradients():
    loop, grouped = tiny_layer(moe_impl="loop"), tiny_layer(moe_impl="grouped")
    x = torch.randn(2, 8, 32)
    loop(x).pow(2).sum().backward()
    grouped(x).pow(2).sum().backward()
    for (name, a), (_, b) in zip(loop.named_parameters(), grouped.named_parameters()):
        assert torch.allclose(a.grad, b.grad, atol=1e-5), name


def test_an_expert_with_no_tokens_is_fine():
    layer = tiny_layer().eval()
    with torch.no_grad():
        layer.expert_bias[:] = torch.tensor([10.0, 10.0, 0, 0, 0, 0, 0, 0])  # only experts 0 and 1 get tokens
        output = layer(torch.randn(1, 4, 32))
    assert torch.isfinite(output).all()


# ---------------------------------------------------------------------------
# Load balancing
# ---------------------------------------------------------------------------

def test_load_is_counted_only_in_training():
    layer = tiny_layer()
    layer.eval()
    layer(torch.randn(2, 5, 32))
    assert layer.step_load.sum() == 0
    layer.train()
    layer(torch.randn(2, 5, 32))
    assert layer.step_load.sum() == 2 * 5 * 2          # every token counted top_k times


def test_bias_update_moves_against_the_load():
    layer = tiny_layer()
    layer.step_load.copy_(torch.tensor([10.0, 0, 5, 5, 5, 5, 5, 5]))   # mean 5
    layer.update_bias()
    rate = layer.bias_update_rate
    assert layer.expert_bias[0].item() == pytest.approx(-rate)        # overloaded: down
    assert layer.expert_bias[1].item() == pytest.approx(rate)         # underloaded: up
    assert layer.expert_bias[2].item() == 0                           # exactly fair: unchanged
    assert layer.step_load.sum() == 0                                 # reset for the next step


@pytest.mark.parametrize("balance, should_balance", [("bias", True), ("none", False)])
def test_bias_balancing_evens_out_a_lopsided_router(balance, should_balance):
    # A router that strongly prefers experts 0 and 1, and no training at all:
    # only the bias updates act. They should spread the load across all experts.
    layer = tiny_layer(moe_balance=balance, moe_bias_update_rate=0.01)
    with torch.no_grad():
        layer.router.weight[:2] += 0.5
    # Inputs with a positive mean, so rows 0 and 1 score higher for every token.
    x = torch.randn(4, 16, 32) + 1.0
    with torch.no_grad():
        layer(x)
        start = max_violation((layer.load_since_log / layer.load_since_log.sum()).tolist())
        layer.load_since_log.zero_()
        for step in range(300):
            layer.update_bias()
            # Each sign-step moves a bias by a fixed amount, so with only 64
            # tokens the loads flip back and forth a little around balance.
            # Judge the load summed over the last 50 steps.
            if step == 250:
                layer.load_since_log.zero_()
            layer(x)
        end = max_violation((layer.load_since_log / layer.load_since_log.sum()).tolist())
    assert start > 2.0                     # busiest expert got over three times its fair share
    if should_balance:
        assert end < 0.5
    else:
        assert end == pytest.approx(start)


def test_aux_loss_is_alpha_when_balanced_and_trains_the_router():
    layer = tiny_layer(moe_balance="aux_loss", moe_aux_loss_weight=0.1)
    # Perfect balance: every expert gets the same share, uniform affinities -> loss = alpha.
    counts = torch.full((8,), 4)
    uniform = torch.full((16, 8), 0.5)
    assert layer.balance_loss(counts, uniform).item() == pytest.approx(0.1)
    # In a forward pass it carries a gradient back to the router.
    layer(torch.randn(2, 8, 32))
    layer.aux_loss.backward()
    assert layer.router.weight.grad.abs().sum() > 0


def test_aux_loss_is_separate_from_the_language_modeling_loss():
    model = GPT(tiny_config(moe_balance="aux_loss", moe_aux_loss_weight=1.0))
    tokens, targets = random_tokens(), random_tokens(seed=2)
    model.train()
    _, train_loss = model(tokens, targets)
    balance = total_aux_loss(model)
    model.eval()
    _, eval_loss = model(tokens, targets)
    # The model's loss is pure cross-entropy in both modes (so logs compare
    # across runs); the balance loss (about alpha = 1 here) comes separately.
    assert train_loss.item() == pytest.approx(eval_loss.item(), abs=1e-5)
    assert balance.item() > 0.5
    assert total_aux_loss(model) == 0.0        # eval forward: no balance loss


def test_usage_fractions_and_max_violation():
    model = GPT(tiny_config())
    model.train()
    model(random_tokens())
    fractions = read_and_reset_expert_load(model)
    assert len(fractions) == 1 and sum(fractions[0]) == pytest.approx(1.0)
    assert max_violation([0.125] * 8) == pytest.approx(0.0)
    assert max_violation([0.25] + [0.75 / 7] * 7) == pytest.approx(1.0)   # twice the fair share


# ---------------------------------------------------------------------------
# Muon on stacked experts, optimizer assignment, overfitting
# ---------------------------------------------------------------------------

def test_muon_orthogonalizes_each_stacked_expert_separately():
    # One step on a (3, 16, 32) stack must equal three steps on the separate matrices.
    torch.manual_seed(0)
    stack = torch.nn.Parameter(torch.randn(3, 16, 32))
    separate = [torch.nn.Parameter(stack[i].detach().clone()) for i in range(3)]
    gradient = torch.randn(3, 16, 32) * torch.tensor([1.0, 10.0, 100.0]).view(3, 1, 1)
    stack.grad = gradient.clone()
    for i, param in enumerate(separate):
        param.grad = gradient[i].clone()
    Muon([stack], lr=0.1).step()
    Muon(separate, lr=0.1).step()
    for i in range(3):
        assert torch.allclose(stack[i], separate[i], atol=1e-6)


def test_routed_experts_go_to_muon_and_the_router_to_adamw():
    model = GPT(tiny_config())
    muon, adamw = build_optimizers(model, TrainConfig(optimizer="muon"))
    muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
    adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
    layer = model.blocks[1].mlp
    for param in (layer.gate_weights, layer.up_weights, layer.down_weights):
        assert id(param) in muon_ids
    assert id(layer.router.weight) in adamw_ids
    assert muon_ids | adamw_ids == {id(p) for p in model.parameters()}
    assert not muon_ids & adamw_ids


@pytest.mark.parametrize("overrides", [{}, {"moe_balance": "aux_loss"}], ids=["bias", "aux_loss"])
def test_moe_overfits_a_tiny_batch(overrides):
    torch.manual_seed(0)
    model = GPT(tiny_config(**overrides))
    x, y = random_tokens(seed=3), random_tokens(seed=4)
    optimizers = build_optimizers(model, TrainConfig(optimizer="muon", learning_rate=3e-3,
                                                     muon_learning_rate=3e-2, weight_decay=0.0))
    model.eval()
    for _ in range(200):
        model.train()
        _, loss = model(x, y)
        for optimizer in optimizers:
            optimizer.zero_grad()
        (loss + total_aux_loss(model)).backward()
        for optimizer in optimizers:
            optimizer.step()
        update_load_balancing(model)
    model.eval()
    _, eval_loss = model(x, y)
    assert eval_loss.item() < 0.05
