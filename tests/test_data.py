"""
Milestone 2 tests: token files and the batch loader.

They use small synthetic token files written to a temp folder, so no real data
is needed. Run with:  python -m pytest tests/test_data.py -v
"""

import numpy as np
import pytest
import torch

from llm.bpe_trainer import train_bpe
from llm.data import TOKEN_DTYPE, BatchLoader, encode_stories, open_tokens

STORIES = [
    "Once upon a time, there was a cat.",
    "The dog ran fast. 🐕",
    "They were happy.",
]


@pytest.fixture(scope="module")
def tokenizer():
    return train_bpe(STORIES * 10, vocab_size=300)


@pytest.fixture
def counting_file(tmp_path):
    """A token file holding 0, 1, 2, ..., 9999, so every value reveals its own position."""
    path = tmp_path / "counting.bin"
    np.arange(10_000, dtype=TOKEN_DTYPE).tofile(path)
    return path


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def test_encode_stories_puts_eot_after_each_story(tokenizer):
    tokens = encode_stories(tokenizer, STORIES)
    assert tokens.dtype == np.uint16
    assert (tokens == tokenizer.eot_id).sum() == len(STORIES)
    assert tokens[-1] == tokenizer.eot_id


def test_encode_stories_round_trips(tokenizer):
    tokens = encode_stories(tokenizer, STORIES).tolist()
    # Split the stream at EOTs and decode each piece.
    decoded = []
    current = []
    for token_id in tokens:
        if token_id == tokenizer.eot_id:
            decoded.append(tokenizer.decode(current))
            current = []
        else:
            current.append(token_id)
    assert decoded == STORIES


def test_literal_eot_text_is_not_a_boundary(tokenizer):
    # A story containing the TEXT "<|endoftext|>" must not create an extra EOT id.
    tokens = encode_stories(tokenizer, ["fake <|endoftext|> end"])
    assert (tokens == tokenizer.eot_id).sum() == 1


def test_file_round_trip(tokenizer, tmp_path):
    tokens = encode_stories(tokenizer, STORIES)
    path = tmp_path / "stories.bin"
    tokens.tofile(path)
    assert np.array_equal(open_tokens(path), tokens)


# ---------------------------------------------------------------------------
# Batch loader
# ---------------------------------------------------------------------------

def test_batch_shapes_and_dtype(counting_file):
    loader = BatchLoader(counting_file, batch_size=4, context_length=16, device="cpu")
    x, y = loader.next_batch()
    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    assert x.dtype == torch.int64 and y.dtype == torch.int64


def test_targets_are_inputs_shifted_by_one(counting_file):
    # In a file of 0, 1, 2, ..., every target must equal its input + 1, and each
    # row must be consecutive numbers (a contiguous window, not scattered tokens).
    loader = BatchLoader(counting_file, batch_size=8, context_length=32, device="cpu")
    x, y = loader.next_batch()
    assert torch.equal(y, x + 1)
    assert torch.equal(x[:, 1:], x[:, :-1] + 1)


def test_windows_stay_inside_the_file(counting_file):
    loader = BatchLoader(counting_file, batch_size=64, context_length=100, device="cpu")
    for _ in range(50):
        x, y = loader.next_batch()
        assert x.min() >= 0
        assert y.max() <= 9_999


def test_same_seed_same_batches(counting_file):
    first = BatchLoader(counting_file, batch_size=4, context_length=8, device="cpu", seed=7)
    second = BatchLoader(counting_file, batch_size=4, context_length=8, device="cpu", seed=7)
    assert torch.equal(first.next_batch()[0], second.next_batch()[0])


def test_fixed_batches_repeat_exactly(counting_file):
    # Validation must use identical windows every time it's called.
    loader = BatchLoader(counting_file, batch_size=4, context_length=8, device="cpu")
    first_pass = [x for x, _ in loader.fixed_batches(3)]
    loader.next_batch()  # training batches in between must not disturb it
    second_pass = [x for x, _ in loader.fixed_batches(3)]
    for a, b in zip(first_pass, second_pass):
        assert torch.equal(a, b)


def test_file_too_short_raises(tmp_path):
    path = tmp_path / "tiny.bin"
    np.arange(10, dtype=TOKEN_DTYPE).tofile(path)
    with pytest.raises(ValueError):
        BatchLoader(path, batch_size=1, context_length=10, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_batches_land_on_gpu(counting_file):
    loader = BatchLoader(counting_file, batch_size=2, context_length=8, device="cuda")
    x, y = loader.next_batch()
    assert x.is_cuda and y.is_cuda
