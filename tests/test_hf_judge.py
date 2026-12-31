"""
Milestone 11b: the external judge's letter reading (llm/hf_judge.py).

Needs only the judge's tokenizer files (skipped if the judge isn't downloaded).
The model itself is checked by scripts/judge_accuracy.py, not here.
"""

import pytest

from llm.constitution import COMPARISON_ANSWER_PREFIX
from llm.hf_judge import DEFAULT_JUDGE_DIR, split_at_letter

pytestmark = pytest.mark.skipif(not (DEFAULT_JUDGE_DIR / "tokenizer.json").exists(),
                                reason="judge not downloaded")


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(DEFAULT_JUDGE_DIR)


def test_split_ends_where_the_letters_differ(tokenizer):
    prompt = "Question ...\n" + COMPARISON_ANSWER_PREFIX
    prefix, a_id, b_id = split_at_letter(tokenizer, prompt)
    assert a_id != b_id
    # The prefix + the A-token decodes to the prompt followed by something containing "A", not "B".
    assert tokenizer.decode(prefix + [a_id]).startswith(prompt.rstrip("("))
    assert "A" in tokenizer.decode([a_id]) and "B" in tokenizer.decode([b_id])
    assert "A" not in tokenizer.decode([b_id])


def test_prefix_is_shared_by_both_continuations(tokenizer):
    prompt = "Which is better? " + COMPARISON_ANSWER_PREFIX
    prefix, a_id, b_id = split_at_letter(tokenizer, prompt)
    with_a = tokenizer.encode(prompt + "A)", add_special_tokens=False)
    with_b = tokenizer.encode(prompt + "B)", add_special_tokens=False)
    assert with_a[:len(prefix) + 1] == prefix + [a_id]
    assert with_b[:len(prefix) + 1] == prefix + [b_id]


def test_chat_template_has_no_thinking_block(tokenizer):
    # Qwen3-4B-Instruct-2507 is the non-thinking model: the assistant turn must start directly with our prefix.
    text = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                         add_generation_prompt=True)
    assert text.endswith("<|im_start|>assistant\n")
