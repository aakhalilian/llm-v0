"""
Milestone 8.5 tests: the faster BPE trainer and the split pattern for general text.

Run with:  python -m pytest tests/test_tokenizer_mix.py -v
"""

from collections import Counter

import pytest
import regex

from llm.bpe_trainer import train_bpe
from llm.tokenizer import GPT2_SPLIT_PATTERN, MIX_SPLIT_PATTERN, NUM_BYTE_TOKENS, merge_pair

MIXED_CORPUS = [
    "Once upon a time, there was a little cat. The cat liked to play.",
    "The Eiffel Tower is 330 metres tall and was finished in 1889.",
    "def add_numbers(first, second):\n    total = first + second\n    return total\n",
    "for index in range(10):\n    if index % 2 == 0:\n        print(index)\n",
    "DON'T panic. It's 42, they'll say; we've known since 1979.",
    "Photosynthesis converts light energy into chemical energy in plants.",
] * 15


def reference_train(texts, num_merges, split_pattern):
    """
    The slow, obviously-correct BPE: recount EVERY pair from scratch before
    each merge, take the max with the same tie rule, apply it everywhere.
    No incremental counts, no index, no heap.
    """
    chunk_counts = Counter()
    for text in texts:
        chunk_counts.update(regex.findall(split_pattern, text))
    words = {chunk: list(chunk.encode("utf-8")) for chunk in chunk_counts}
    merges = []
    for merge_index in range(num_merges):
        pair_counts = Counter()
        for chunk, ids in words.items():
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += chunk_counts[chunk]
        if not pair_counts:
            break
        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merges.append(best_pair)
        for chunk in words:
            words[chunk] = merge_pair(words[chunk], best_pair, NUM_BYTE_TOKENS + merge_index)
    return merges


@pytest.mark.parametrize("split_pattern", [GPT2_SPLIT_PATTERN, MIX_SPLIT_PATTERN])
def test_heap_trainer_matches_brute_force(split_pattern):
    # The heap only changes HOW the most frequent pair is found, never WHICH
    # pair: the merges must be identical, in the same order, ties included.
    tokenizer = train_bpe(MIXED_CORPUS, vocab_size=NUM_BYTE_TOKENS + 5 + 150, split_pattern=split_pattern)
    assert tokenizer.merges == reference_train(MIXED_CORPUS, 150, split_pattern)


def test_heap_trainer_stops_when_nothing_is_left_to_merge():
    # "ab" repeated: after merging a+b every chunk is one token, so asking for
    # 50 merges must stop early instead of looping or crashing.
    tokenizer = train_bpe(["ab ab ab"], vocab_size=NUM_BYTE_TOKENS + 5 + 50, split_pattern=MIX_SPLIT_PATTERN)
    assert tokenizer.merges == reference_train(["ab ab ab"], 50, MIX_SPLIT_PATTERN)


def split(text):
    return regex.findall(MIX_SPLIT_PATTERN, text)


def test_numbers_split_into_single_digits():
    assert split("in 1889") == ["in", " ", "1", "8", "8", "9"]
    assert split("3.14") == ["3", ".", "1", "4"]


def test_contractions_are_case_insensitive():
    assert split("DON'T") == ["DON", "'T"]
    assert split("they'll") == ["they", "'ll"]


def test_code_keeps_indentation_and_line_breaks_apart():
    # "(x": one leading non-letter may join a word. "):\n": punctuation takes
    # the line break after it. The 4-space indent becomes 3 spaces + " return",
    # so the last space joins the word exactly as in ordinary prose.
    chunks = split("def f(x):\n    return x\n")
    assert chunks == ["def", " f", "(x", "):\n", "   ", " return", " x", "\n"]


def test_symbols_before_a_word_stay_together():
    # Only ONE leading non-letter may join a word. In "._name" there are two,
    # so the symbols form their own chunk (GPT-4's pattern behaves the same).
    assert split("self._name") == ["self", "._", "name"]
    assert split("x = [1, 22]") == ["x", " =", " [", "1", ",", " ", "2", "2", "]"]


def test_every_chunk_boundary_is_lossless():
    # Pre-tokenization must never drop or invent characters.
    for text in MIXED_CORPUS[:6] + ["  odd\t\twhitespace \r\n end ", "émoji 😀 and 中文"]:
        assert "".join(split(text)) == text


def test_mix_tokenizer_round_trips():
    tokenizer = train_bpe(MIXED_CORPUS, vocab_size=NUM_BYTE_TOKENS + 5 + 200, split_pattern=MIX_SPLIT_PATTERN)
    for text in MIXED_CORPUS[:6] + ["Unseen: naïve café, 😀, \tTabs\n\n\n", "x = [1, 22, 333]"]:
        assert tokenizer.decode(tokenizer.encode(text)) == text
