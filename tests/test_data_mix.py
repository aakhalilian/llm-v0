"""
Milestone 8.5 tests: epoch sampling, resumable loaders, and splitting the mix.

Run with:  python -m pytest tests/test_data_mix.py -v
"""

import gzip
import json

import numpy as np
import pytest

import llm.data_mix as data_mix
from llm.bpe_trainer import train_bpe
from llm.data import TOKEN_DTYPE, BatchLoader
from llm.tokenizer import MIX_SPLIT_PATTERN

CONTEXT = 8


@pytest.fixture
def counting_file(tmp_path):
    """Tokens 0, 1, 2, ..., 999: every value reveals its own position."""
    path = tmp_path / "counting.bin"
    np.arange(1_000, dtype=TOKEN_DTYPE).tofile(path)
    return path


def collect_window_starts(loader, num_batches):
    starts = []
    for _ in range(num_batches):
        x, y = loader.next_batch()
        assert (y[:, :-1] == x[:, 1:]).all()      # targets are inputs shifted by one
        starts.extend(x[:, 0].tolist())             # token value = its position
    return starts


def test_epoch_mode_reads_every_window_exactly_once(counting_file):
    loader = BatchLoader(counting_file, batch_size=4, context_length=CONTEXT, device="cpu", sampling="epoch")
    num_windows = (1_000 - CONTEXT) // CONTEXT   # 124
    assert loader.num_windows == num_windows
    starts = collect_window_starts(loader, num_windows // 4)
    assert sorted(starts) == [window * CONTEXT for window in range(num_windows)]
    assert loader.epochs_completed == pytest.approx(1.0)


def test_epoch_mode_reshuffles_each_epoch(counting_file):
    loader = BatchLoader(counting_file, batch_size=4, context_length=CONTEXT, device="cpu", sampling="epoch")
    first_epoch = collect_window_starts(loader, 31)
    second_epoch = collect_window_starts(loader, 31)
    assert sorted(first_epoch) == sorted(second_epoch)   # same windows...
    assert first_epoch != second_epoch                    # ...in a new order


def test_batch_can_straddle_an_epoch_boundary(counting_file):
    # 124 windows / batch 5: the 25th batch takes 4 from epoch 0 and 1 from epoch 1.
    loader = BatchLoader(counting_file, batch_size=5, context_length=CONTEXT, device="cpu", sampling="epoch")
    collect_window_starts(loader, 25)
    assert loader.epoch == 1 and loader.position == 1


def test_random_mode_is_unchanged_by_default(counting_file):
    # Milestones 3-8 must stay reproducible: the default is still "random".
    loader = BatchLoader(counting_file, batch_size=4, context_length=CONTEXT, device="cpu", seed=3)
    rng = np.random.default_rng(3)
    x, _ = loader.next_batch()
    assert x[:, 0].tolist() == rng.integers(0, 1_000 - CONTEXT, size=4).tolist()


@pytest.mark.parametrize("sampling", ["random", "epoch"])
def test_resumed_loader_continues_the_same_sequence(counting_file, sampling):
    original = BatchLoader(counting_file, batch_size=4, context_length=CONTEXT, device="cpu", seed=7, sampling=sampling)
    collect_window_starts(original, 40)               # crosses an epoch boundary in "epoch" mode
    state = original.state_dict()
    expected = collect_window_starts(original, 20)

    restarted = BatchLoader(counting_file, batch_size=4, context_length=CONTEXT, device="cpu", seed=7, sampling=sampling)
    restarted.load_state_dict(state)
    assert collect_window_starts(restarted, 20) == expected


def test_resume_refuses_a_different_seed(counting_file):
    state = BatchLoader(counting_file, 4, CONTEXT, device="cpu", seed=1, sampling="epoch").state_dict()
    with pytest.raises(ValueError):
        BatchLoader(counting_file, 4, CONTEXT, device="cpu", seed=2, sampling="epoch").load_state_dict(state)


# ---------------------------------------------------------------------------
# Splitting a source into val and train (scripts/prepare_mix.py)
# ---------------------------------------------------------------------------

class InProcessPool:
    """Stands in for multiprocessing.Pool: same imap, no processes (fast, testable)."""
    def imap(self, function, iterable):
        return map(function, iterable)


def write_code_source(raw_dir):
    """A fake 'code' source: 40 files' worth of JSON lines, every 4th one GPL (must be dropped)."""
    records = []
    for index in range(40):
        license_name = "gpl-3.0" if index % 4 == 3 else "mit"
        records.append({"content": f"def function_{index}():\n    return {index}\n", "license": license_name})
    folder = raw_dir / "code"
    folder.mkdir(parents=True)
    with gzip.open(folder / "part.json.gz", "wt", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    return records


def test_prepare_source_splits_val_then_train_at_document_boundaries(tmp_path, monkeypatch):
    from scripts import prepare_mix

    monkeypatch.setattr(data_mix, "RAW_DIR", tmp_path / "raw")
    records = write_code_source(tmp_path / "raw")
    kept = [record["content"] for record in records if record["license"] == "mit"]   # 30 documents

    tokenizer = train_bpe(kept, vocab_size=320, split_pattern=MIX_SPLIT_PATTERN)
    tokenizer_path = tmp_path / "tok.json"
    tokenizer.save(tokenizer_path)
    prepare_mix.init_worker(str(tokenizer_path))
    monkeypatch.setattr(prepare_mix, "CHARACTERS_PER_BATCH", 100)   # several batches

    tokens_per_document = [len(tokenizer.encode(text)) + 1 for text in kept]   # +1 for EOT
    source = data_mix.Source(name="code", repo="x", files=["part.json.gz"], text_field="content",
                             train_tokens=sum(tokens_per_document[5:20]), license="", description="",
                             extra_fields=["license"])
    # Validation target: whatever 1/250 of the budget is, at least one document.
    train_writer = prepare_mix.SplitWriter(tmp_path / "train.bin")
    val_writer = prepare_mix.SplitWriter(tmp_path / "val.bin")
    stats = prepare_mix.prepare_source(source, InProcessPool(), train_writer, val_writer, tokenizer.eot_id)
    train_writer.close()
    val_writer.close()

    def documents_in(path):
        ids = np.fromfile(path, dtype=TOKEN_DTYPE).tolist()
        texts, current = [], []
        for token_id in ids:
            if token_id == tokenizer.eot_id:
                texts.append(tokenizer.decode(current))
                current = []
            else:
                current.append(token_id)
        assert current == []   # the file ends exactly at a document boundary
        return texts

    val_documents = documents_in(tmp_path / "val.bin")
    train_documents = documents_in(tmp_path / "train.bin")
    # Val takes the first document(s), train continues right after, in order,
    # GPL files never appear, and train stops once its budget is filled.
    assert len(val_documents) >= 1
    assert val_documents == kept[:len(val_documents)]
    assert train_documents == kept[len(val_documents):len(val_documents) + len(train_documents)]
    assert sum(len(tokenizer.encode(text)) + 1 for text in train_documents) >= source.train_tokens
    assert len(val_documents) + len(train_documents) < len(kept)
    assert stats["train"] == [0, train_writer.position] and stats["val"] == [0, val_writer.position]
