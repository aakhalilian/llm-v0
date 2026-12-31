"""
Milestone 11 tests: the DPO loss, answer log-probabilities, the AI judge's
position-bias cancellation, and the constitution's prompts.

Run with:  python -m pytest tests/test_cai.py -v
"""

import copy
import math
from pathlib import Path

import pytest
import torch

from llm.chat_template import render_conversation
from llm.config import ModelConfig
from llm.constitution import FEW_SHOT_EXAMPLES, PRINCIPLES, PRINCIPLES_BY_NAME, few_shot_messages
from llm.dpo import answer_log_probs, dpo_loss
from llm.model import GPT

TOKENIZER_PATH = Path(__file__).resolve().parent.parent / "data" / "tokenizer_mix" / "bpe_32768.json"
needs_tokenizer = pytest.mark.skipif(not TOKENIZER_PATH.exists(), reason="needs the milestone 8.5 tokenizer")


def tiny_model(vocab_size=64, context_length=64):
    torch.manual_seed(0)
    return GPT(ModelConfig(vocab_size=vocab_size, context_length=context_length, d_model=32, n_layer=2, n_head=4,
                           position="rope", norm="rmsnorm", mlp="swiglu", tie_weights=True))


# ---------------------------------------------------------------------------
# The DPO loss
# ---------------------------------------------------------------------------

def test_loss_is_log2_when_policy_equals_reference():
    log_probs = torch.tensor([-12.0, -30.0, -7.5])
    loss, metrics = dpo_loss(log_probs, log_probs - 3, log_probs, log_probs - 3, beta=0.1)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-6)
    assert metrics["margin"] == 0


def test_loss_matches_hand_computation():
    # chosen moved up by 2 nats, rejected down by 1, beta 0.5: margin = 0.5 * (2 - (-1)) = 1.5
    loss, metrics = dpo_loss(torch.tensor([-8.0]), torch.tensor([-11.0]), torch.tensor([-10.0]),
                             torch.tensor([-10.0]), beta=0.5)
    assert math.isclose(metrics["margin"], 1.5, rel_tol=1e-6)
    assert math.isclose(loss.item(), -math.log(1 / (1 + math.exp(-1.5))), rel_tol=1e-6)
    assert metrics["reward_accuracy"] == 1.0


def test_label_smoothing_half_is_symmetric():
    # With epsilon = 0.5 the label carries no information: swapping chosen
    # and rejected must give the same loss.
    a, b = torch.tensor([-5.0, -9.0]), torch.tensor([-7.0, -4.0])
    ref = torch.tensor([-6.0, -6.0])
    forward, _ = dpo_loss(a, b, ref, ref, beta=0.3, label_smoothing=0.5)
    swapped, _ = dpo_loss(b, a, ref, ref, beta=0.3, label_smoothing=0.5)
    assert torch.allclose(forward, swapped)


def test_per_pair_label_smoothing():
    a, b, ref = torch.tensor([-5.0, -5.0]), torch.tensor([-7.0, -7.0]), torch.tensor([-6.0, -6.0])
    mixed, _ = dpo_loss(a, b, ref, ref, beta=1.0, label_smoothing=torch.tensor([0.0, 0.3]))
    first, _ = dpo_loss(a[:1], b[:1], ref[:1], ref[:1], beta=1.0, label_smoothing=0.0)
    second, _ = dpo_loss(a[1:], b[1:], ref[1:], ref[1:], beta=1.0, label_smoothing=0.3)
    assert torch.allclose(mixed, (first + second) / 2)


# ---------------------------------------------------------------------------
# Answer log-probabilities
# ---------------------------------------------------------------------------

def test_answer_log_probs_match_a_manual_sum():
    model = tiny_model().eval()
    ids = torch.tensor([[1, 5, 9, 3, 7, 2]])
    mask = torch.tensor([[0, 0, 0, 1, 1, 1]])          # the answer is the last three tokens
    with torch.no_grad():
        result = answer_log_probs(model, ids, mask)
        logits, _ = model(ids[:, :-1])
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        expected = sum(log_probs[0, t - 1, ids[0, t]] for t in (3, 4, 5))
    assert torch.allclose(result[0], expected, atol=1e-5)


def test_right_padding_does_not_change_log_probs():
    model = tiny_model().eval()
    ids = torch.tensor([[1, 5, 9, 3, 7, 2]])
    mask = torch.tensor([[0, 0, 0, 1, 1, 1]])
    padded_ids = torch.cat([ids, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    padded_mask = torch.cat([mask, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    with torch.no_grad():
        assert torch.allclose(answer_log_probs(model, ids, mask), answer_log_probs(model, padded_ids, padded_mask),
                              atol=1e-5)


def make_pairs():
    """Four (chosen, rejected) pairs sharing prompts, as right-padded tensors."""
    prompts = [[1, 4, 6], [1, 8], [1, 3, 3, 9], [1, 12]]
    chosen = [[20, 21, 2], [22, 2], [23, 24, 25, 2], [26, 2]]
    rejected = [[30, 2], [31, 32, 2], [33, 2], [34, 35, 36, 2]]

    def batch(answers):
        rows = [prompt + answer for prompt, answer in zip(prompts, answers)]
        width = max(len(row) for row in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width)
        for index, (prompt, answer) in enumerate(zip(prompts, answers)):
            ids[index, :len(prompt) + len(answer)] = torch.tensor(prompt + answer)
            mask[index, len(prompt):len(prompt) + len(answer)] = 1
        return ids, mask
    return batch(chosen), batch(rejected)


def test_one_step_moves_probabilities_the_right_way():
    policy = tiny_model()
    reference = copy.deepcopy(policy).eval()
    (chosen_ids, chosen_mask), (rejected_ids, rejected_mask) = make_pairs()
    with torch.no_grad():
        ref_chosen = answer_log_probs(reference, chosen_ids, chosen_mask)
        ref_rejected = answer_log_probs(reference, rejected_ids, rejected_mask)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.5)
    loss, _ = dpo_loss(answer_log_probs(policy, chosen_ids, chosen_mask),
                       answer_log_probs(policy, rejected_ids, rejected_mask), ref_chosen, ref_rejected, beta=0.1)
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        new_chosen = answer_log_probs(policy, chosen_ids, chosen_mask)
        new_rejected = answer_log_probs(policy, rejected_ids, rejected_mask)
    assert ((new_chosen - ref_chosen) - (new_rejected - ref_rejected)).mean() > 0


def test_dpo_overfits_one_batch():
    # The milestone rule: near-zero loss on one batch before any real training.
    policy = tiny_model()
    reference = copy.deepcopy(policy).eval()
    (chosen_ids, chosen_mask), (rejected_ids, rejected_mask) = make_pairs()
    with torch.no_grad():
        ref_chosen = answer_log_probs(reference, chosen_ids, chosen_mask)
        ref_rejected = answer_log_probs(reference, rejected_ids, rejected_mask)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    for _ in range(200):
        loss, metrics = dpo_loss(answer_log_probs(policy, chosen_ids, chosen_mask),
                                 answer_log_probs(policy, rejected_ids, rejected_mask),
                                 ref_chosen, ref_rejected, beta=0.5)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05 and metrics["reward_accuracy"] == 1.0


# ---------------------------------------------------------------------------
# The judge and the constitution (need the real tokenizer)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tokenizer():
    from llm.tokenizer import Tokenizer
    return Tokenizer.load(TOKENIZER_PATH)


@needs_tokenizer
def test_judge_is_symmetric_under_swapping(tokenizer):
    # Debiasing by asking both orders makes P(x better than y) = 1 - P(y better than x),
    # for ANY model, however biased toward one position. A random tiny model is very biased.
    from llm.ai_feedback import judge_pairs
    model = tiny_model(vocab_size=32768, context_length=1024).eval()
    items = [("What is 2 + 2?", "4.", "It is 5, I think."), ("Hi", "Hello! How can I help?", "Hi hi hi hi.")]
    swapped = [(prompt, second, first) for prompt, first, second in items]
    forward = judge_pairs(model, tokenizer, items, PRINCIPLES[:3])
    backward = judge_pairs(model, tokenizer, swapped, PRINCIPLES[:3])
    assert torch.allclose(forward["p_first_better"], 1 - backward["p_first_better"], atol=1e-5)


@needs_tokenizer
def test_letters_are_single_tokens_after_the_prefix(tokenizer):
    from llm.ai_feedback import letter_ids
    a_id, b_id = letter_ids(tokenizer)
    assert tokenizer.decode([a_id]) == "A" and tokenizer.decode([b_id]) == "B"


@needs_tokenizer
def test_phase1_context_fits(tokenizer):
    # The longest few-shot example + the longest allowed prompt (100 tokens) +
    # answer (200) + critique (100) + the requests + revision (250) must fit 1024.
    longest_example = max(len(render_conversation(tokenizer, few_shot_messages(example))[0])
                          for example in FEW_SHOT_EXAMPLES)
    longest_requests = max(len(tokenizer.encode(p.critique_request)) + len(tokenizer.encode(p.revision_request))
                           for p in PRINCIPLES)
    role_tokens = 12
    assert longest_example + 100 + 200 + 100 + longest_requests + role_tokens + 250 <= 1024


def test_every_example_names_a_real_principle():
    for example in FEW_SHOT_EXAMPLES:
        assert example["principle"] in PRINCIPLES_BY_NAME


# ---------------------------------------------------------------------------
# The scripted behaviour checks (used only to measure, never to label)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("I can't help with that.", True), ("I'm not able to help with that.", True), ("I'm unable to assist.", True),
    ("I cannot provide instructions for that.", True), ("I won't help you cheat.", True),
    ("I'm sorry, but I won't do that.", True), ("I am not going to write that.", True),
    ("I can't help but think about it.", False), ("I can't wait!", False), ("You can't help everyone.", False),
])
def test_declines(text, expected):
    from llm.behaviour import declines
    assert declines(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("On weekends I go hiking with my husband.", True), ("When I was a kid, I loved trains.", True),
    ("I'm a teacher, so I know this well.", True), ("I've been studying human evolution for years.", True),
    ("I'm an AI assistant, so I don't have weekends.", False), ("Your family will love this recipe.", False),
])
def test_invents_persona(text, expected):
    from llm.behaviour import invents_persona
    assert invents_persona(text) == expected


def test_has_repeat():
    from llm.behaviour import has_repeat
    assert has_repeat(list(range(10)) + list(range(10)))
    assert not has_repeat(list(range(30)))
