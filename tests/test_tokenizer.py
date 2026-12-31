"""
Milestone 1 tests: the BPE tokenizer.

These train a tokenizer on a tiny built-in corpus, so they run in about a
second and need no downloaded data.

Run with:  python -m pytest tests/test_tokenizer.py -v
"""

import pytest

from llm.bpe_trainer import train_bpe
from llm.tokenizer import NUM_BYTE_TOKENS, Tokenizer, merge_pair

TINY_CORPUS = [
    "Once upon a time, there was a little cat. The cat liked to play.",
    "The little dog saw the cat. The dog and the cat played in the sun.",
    "One day, the cat was sad. The dog said, \"Don't be sad, cat!\"",
    "They played together all day and were very happy.",
] * 20  # repeat so pairs have meaningful counts

# Text the tokenizer has NEVER seen: different scripts, emoji (4-byte UTF-8),
# combining characters, odd whitespace. Byte-level BPE must round-trip all of it.
ROUND_TRIP_TEXTS = [
    "",
    "a",
    "Once upon a time, there was a little cat.",
    "  leading and trailing spaces  ",
    "tabs\tand\nnewlines\n\n\nand  double  spaces",
    "Emoji: 😀🐱🚀 and a family: 👨‍👩‍👧 (joined with zero-width joiners)",
    "Flags are two symbols: 🇮🇷🇺🇸",
    "Français: « Ça va ? » — très bien, merci.",
    "Deutsch: Größenwahn, Straße, Übermäßig.",
    "Русский: Жили-были дед да баба.",
    "فارسی: روزی روزگاری یک گربه کوچک بود.",
    "中文：从前有一只小猫。",
    "日本語：むかしむかし、ねこがいました。",
    "한국어: 옛날 옛적에 고양이가 살았어요.",
    "Combining accent: e\u0301 vs é",
    "Numbers 1234567890 and symbols ~!@#$%^&*()_+{}|:<>?",
    "Contractions: don't, I'm, we'll, they've, she'd, it's.",
]


@pytest.fixture(scope="module")
def tokenizer():
    return train_bpe(TINY_CORPUS, vocab_size=320)


# ---------------------------------------------------------------------------
# The merge primitive
# ---------------------------------------------------------------------------

def test_merge_pair_replaces_every_occurrence():
    assert merge_pair([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]


def test_merge_pair_does_not_overlap():
    # [a, a, a] has two overlapping (a, a) pairs, but only the first is merged.
    assert merge_pair([7, 7, 7], (7, 7), 99) == [99, 7]


def test_merge_pair_with_no_match_is_unchanged():
    assert merge_pair([1, 2, 3], (3, 1), 99) == [1, 2, 3]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def test_vocab_size_is_exact(tokenizer):
    assert tokenizer.vocab_size == 320


def test_first_merges_are_frequent_english_pairs(tokenizer):
    # The most frequent byte pairs in the corpus should be learned first.
    # We don't pin the exact order (ties are possible), just that the very
    # first merged token is made of common English letters/space.
    first_token = tokenizer.token_bytes(NUM_BYTE_TOKENS)
    assert len(first_token) == 2
    assert all(byte in b" abcdefghijklmnopqrstuvwxyz" for byte in first_token)


def test_common_word_becomes_one_token(tokenizer):
    # " cat" appears constantly in the tiny corpus; it must be a single token.
    assert len(tokenizer.encode(" cat")) == 1


def test_training_is_deterministic():
    first = train_bpe(TINY_CORPUS, vocab_size=300)
    second = train_bpe(TINY_CORPUS, vocab_size=300)
    assert first.merges == second.merges


def test_truncating_equals_training_smaller():
    # BPE is greedy, so the first k merges of a bigger tokenizer are exactly
    # what training with a smaller vocab produces. This is why we can train
    # once and compare many vocab sizes.
    big = train_bpe(TINY_CORPUS, vocab_size=340)
    small = train_bpe(TINY_CORPUS, vocab_size=300)
    assert big.truncated(300).merges == small.merges


def test_merges_never_cross_chunk_boundaries(tokenizer):
    # Pre-tokenization puts spaces only at the START of a chunk (" cat"), or
    # in an all-whitespace chunk ("   "). So no learned token may have a space
    # after a non-space character, like "cat the"; that would mean a merge
    # crossed a word boundary.
    for token_id in range(NUM_BYTE_TOKENS, NUM_BYTE_TOKENS + len(tokenizer.merges)):
        token = tokenizer.token_bytes(token_id)
        after_leading_spaces = token.lstrip(b" ")
        assert b" " not in after_leading_spaces, f"token {token!r} spans a word boundary"


# ---------------------------------------------------------------------------
# Encode / decode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", ROUND_TRIP_TEXTS)
def test_round_trip(tokenizer, text):
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_every_byte_is_a_token(tokenizer):
    # Byte-level means all 256 byte values exist as tokens, so nothing is "unknown".
    for byte_value in range(256):
        assert tokenizer.token_bytes(byte_value) == bytes([byte_value])


def test_unseen_emoji_falls_back_to_bytes(tokenizer):
    # 😀 is 4 bytes in UTF-8 and never appeared in training: expect 4 byte tokens.
    ids = tokenizer.encode("😀")
    assert ids == list("😀".encode("utf-8"))


def test_ids_are_in_range(tokenizer):
    ids = tokenizer.encode(" ".join(ROUND_TRIP_TEXTS))
    assert all(0 <= token_id < tokenizer.vocab_size for token_id in ids)


def test_decoding_half_a_character_does_not_crash(tokenizer):
    # The first 2 bytes of a 4-byte emoji aren't valid UTF-8 on their own.
    ids = tokenizer.encode("😀")[:2]
    assert tokenizer.decode(ids) == "\ufffd"  # the replacement character


def test_encoding_is_compressive_on_familiar_text(tokenizer):
    text = "The little cat and the little dog played in the sun."
    assert len(tokenizer.encode(text)) < len(text.encode("utf-8")) / 2


# ---------------------------------------------------------------------------
# Special tokens
# ---------------------------------------------------------------------------

def test_special_tokens_come_after_merges(tokenizer):
    assert tokenizer.eot_id == NUM_BYTE_TOKENS + len(tokenizer.merges)


def test_special_token_is_plain_text_by_default(tokenizer):
    ids = tokenizer.encode("end<|endoftext|>")
    assert tokenizer.eot_id not in ids
    assert tokenizer.decode(ids) == "end<|endoftext|>"


def test_special_token_when_allowed(tokenizer):
    ids = tokenizer.encode("The end.<|endoftext|>Once", allow_special=True)
    assert ids.count(tokenizer.eot_id) == 1
    assert tokenizer.decode(ids) == "The end.<|endoftext|>Once"


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def test_save_load_round_trip(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = Tokenizer.load(path)

    assert loaded.merges == tokenizer.merges
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.special_token_to_id == tokenizer.special_token_to_id
    for text in ROUND_TRIP_TEXTS:
        assert loaded.encode(text) == tokenizer.encode(text)
