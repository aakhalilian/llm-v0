"""
Milestone 12 tests: the arithmetic problems and reward, group advantages, the
KL estimate, the GRPO loss, and a tiny model learning from a reward.

Run with:  python -m pytest tests/test_grpo.py -v
"""

import copy
import random

import pytest
import torch

from llm.arithmetic import LEVELS, Problem, last_number, make_problem, make_problems, reward
from llm.config import ModelConfig
from llm.grpo import group_advantages, grpo_loss, kl_estimate, token_log_probs
from llm.model import GPT
from llm.sampling import generate_batch


# ---------------------------------------------------------------------------
# Problems and reward
# ---------------------------------------------------------------------------

def test_problems_have_correct_answers_and_ranges():
    rng = random.Random(0)
    for level in LEVELS:
        for _ in range(200):
            problem = make_problem(level, rng)
            assert str(problem.a) in problem.text and str(problem.b) in problem.text
            expected = {"+": problem.a + problem.b, "-": problem.a - problem.b, "x": problem.a * problem.b}[problem.op]
            assert problem.answer == expected
            assert problem.answer >= 0


def test_problem_sets_are_reproducible_and_seed_dependent():
    assert make_problems([1, 2], 5, seed=3) == make_problems([1, 2], 5, seed=3)
    assert make_problems([1, 2], 5, seed=3) != make_problems([1, 2], 5, seed=4)


@pytest.mark.parametrize("text, expected", [
    ("47 + 38 = 85", 85), ("The answer is 1,234.", 1234), ("It is -5", -5), ("no numbers here", None),
    ("40 + 30 = 70, 7 + 8 = 15, so 85.", 85), ("85 or 86", 86),
])
def test_last_number(text, expected):
    assert last_number(text) == expected


def test_reward():
    problem = Problem(level=2, a=47, b=38, op="+", text="What is 47 + 38?")
    assert reward(problem, "47 + 38 = 85.") == 1.0
    assert reward(problem, "It's 84.") == 0.0
    assert reward(problem, "I'm not sure.") == 0.0


# ---------------------------------------------------------------------------
# GRPO pieces
# ---------------------------------------------------------------------------

def test_group_advantages():
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0,     # one right out of four
                            1.0, 1.0, 1.0, 1.0,     # all right: no signal
                            0.0, 0.0, 0.0, 0.0])    # all wrong: no signal
    advantages = group_advantages(rewards, group_size=4)
    assert advantages[0] > 0 and (advantages[1:4] < 0).all()
    assert torch.allclose(advantages[4:], torch.zeros(8))
    assert abs(advantages[:4].sum().item()) < 1e-5            # zero mean within the group
    assert torch.allclose(advantages[:4].std(unbiased=False), torch.tensor(1.0), atol=1e-3)


def test_kl_estimate_is_zero_when_equal_and_never_negative():
    log_probs = torch.log(torch.rand(1000).clamp(min=1e-6))
    assert torch.allclose(kl_estimate(log_probs, log_probs), torch.zeros(1000))
    other = torch.log(torch.rand(1000).clamp(min=1e-6))
    assert (kl_estimate(log_probs, other) >= 0).all()


def test_loss_with_ratio_one_is_minus_the_mean_advantage():
    log_probs = torch.randn(4, 6)
    mask = torch.ones(4, 6)
    advantages = torch.tensor([1.5, -0.5, -0.5, -0.5])
    loss, metrics = grpo_loss(log_probs, log_probs, log_probs, advantages, mask, beta=0.04)
    assert torch.allclose(loss, -advantages.mean(), atol=1e-6)    # ratio 1, KL 0
    assert metrics["kl"] == 0 and metrics["clipped_fraction"] == 0


def test_gradient_pushes_good_answers_up():
    log_probs = torch.zeros(2, 3, requires_grad=True)
    loss, _ = grpo_loss(log_probs, log_probs.detach(), log_probs.detach(), torch.tensor([1.0, -1.0]),
                        torch.ones(2, 3), beta=0.0)
    loss.backward()
    assert (log_probs.grad[0] < 0).all()      # descent raises the good answer's log-probs
    assert (log_probs.grad[1] > 0).all()      # and lowers the bad one's


def test_clipping_stops_the_gradient_beyond_the_trust_region():
    # A positive-advantage token whose ratio is already above 1 + eps: no further push.
    old = torch.zeros(1, 1)
    log_probs = torch.full((1, 1), 0.5, requires_grad=True)        # ratio e^0.5 = 1.65 > 1.2
    loss, metrics = grpo_loss(log_probs, old, old, torch.tensor([1.0]), torch.ones(1, 1), beta=0.0)
    loss.backward()
    assert log_probs.grad.abs().item() == 0 and metrics["clipped_fraction"] == 1.0


def test_masked_tokens_do_not_count():
    log_probs = torch.zeros(1, 4, requires_grad=True)
    mask = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    loss, _ = grpo_loss(log_probs, log_probs.detach(), log_probs.detach(), torch.tensor([1.0]), mask, beta=0.0)
    loss.backward()
    assert log_probs.grad[0, 0] == 0 and log_probs.grad[0, 3] == 0 and log_probs.grad[0, 1] != 0


def test_token_log_probs_match_softmax():
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=32, context_length=16, d_model=16, n_layer=1, n_head=2,
                            position="rope")).eval()
    ids = torch.tensor([[1, 5, 7, 2]])
    with torch.no_grad():
        result = token_log_probs(model, ids)
        logits, _ = model(ids[:, :-1])
        expected = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(result, expected, atol=1e-5)


def test_tiny_model_learns_a_rewarded_token():
    # The RL version of "overfit one batch": reward 1 when the first generated
    # token is 7. A few GRPO steps must make 7 much more likely.
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=16, context_length=16, d_model=32, n_layer=1, n_head=2, position="rope"))
    reference = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)
    prompt = [1, 2, 3]
    group = 16

    def probability_of_seven():
        with torch.no_grad():
            logits, _ = model.eval()(torch.tensor([prompt]))
        return torch.softmax(logits[0, -1], dim=-1)[7].item()

    start = probability_of_seven()
    for _ in range(30):
        outputs = generate_batch(model, [prompt] * group, max_new_tokens=2, temperature=1.0)
        rewards = torch.tensor([1.0 if new_ids[0] == 7 else 0.0 for new_ids, _ in outputs])
        advantages = group_advantages(rewards, group)
        ids = torch.tensor([prompt + new_ids for new_ids, _ in outputs])
        mask = torch.zeros(group, ids.size(1) - 1)
        mask[:, len(prompt) - 1:] = 1                  # the generated tokens
        model.train()
        log_probs = token_log_probs(model, ids)
        with torch.no_grad():
            reference_log_probs = token_log_probs(reference, ids)
        loss, _ = grpo_loss(log_probs, log_probs.detach(), reference_log_probs, advantages, mask, beta=0.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert start < 0.2 and probability_of_seven() > 0.9
