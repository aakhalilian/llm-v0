"""
Milestone 8.5: tokenize the general-text mix into one train.bin and one val.bin.

Same idea as prepare_data.py (milestone 2), for several sources instead of one:

    for each source in llm/data_mix.py:
        read its documents in order
        the first ones, until validation_tokens are filled  -> val.bin
        the next ones, until train_tokens are filled        -> train.bin
        stop reading (we never tokenize more than we use)

Every document ends with <|endoftext|>, inserted by id. meta.json records where
each source's tokens start and end inside both files, so scripts/eval_sources.py
can measure the validation loss of each source separately.

Encoding runs on many processes in parallel: the main process reads documents
and groups them into ~2 MB batches; workers turn each batch into token ids;
pool.imap hands the results back in order, and they stream straight to disk.

Usage:
    python scripts/prepare_mix.py
    python scripts/prepare_mix.py --sources wikipedia --out-name test_wiki   # one source, for testing

Output: D:/llm-data/mix_bpe32768/{train.bin, val.bin, meta.json}
"""

import argparse
import multiprocessing
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from llm.data import TOKEN_DTYPE, encode_stories, open_tokens, write_meta  # noqa: E402
from llm.data_mix import DATA_ROOT, SOURCES, iterate_documents  # noqa: E402
from llm.tinystories import PROJECT_ROOT  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402

DEFAULT_TOKENIZER = PROJECT_ROOT / "data" / "tokenizer_mix" / "bpe_32768.json"
CHARACTERS_PER_BATCH = 2_000_000

# Each worker process loads its own tokenizer once (see prepare_data.py).
worker_tokenizer = None


def init_worker(tokenizer_path):
    global worker_tokenizer
    worker_tokenizer = Tokenizer.load(tokenizer_path)
    # Web text has far more distinct words than TinyStories; a bigger chunk
    # cache keeps more of them encoded (memory per worker: a few hundred MB).
    worker_tokenizer.max_cache_entries = 1_000_000


def encode_batch(documents):
    return encode_stories(worker_tokenizer, documents), sum(len(document) for document in documents)


def document_batches(source):
    """Group a source's documents into lists of about CHARACTERS_PER_BATCH characters."""
    batch = []
    batch_chars = 0
    for document in iterate_documents(source):
        batch.append(document)
        batch_chars += len(document)
        if batch_chars >= CHARACTERS_PER_BATCH:
            yield batch
            batch = []
            batch_chars = 0
    if batch:
        yield batch


class SplitWriter:
    """Appends token arrays to one .bin file and remembers each source's range."""

    def __init__(self, path):
        self.path = path
        self.temp_path = path.with_suffix(".bin.partial")
        self.file = open(self.temp_path, "wb")
        self.position = 0  # tokens written so far

    def write(self, token_array):
        self.file.write(token_array.astype(TOKEN_DTYPE, copy=False).tobytes())
        self.position += len(token_array)

    def close(self):
        # Rename only once complete: an interrupted run never leaves a file
        # that looks finished.
        self.file.close()
        os.replace(self.temp_path, self.path)


def prepare_source(source, pool, train_writer, val_writer, eot_id):
    """Tokenize one source into the two writers. Returns its meta entry."""
    stats = {"val": [val_writer.position, None], "train": [train_writer.position, None],
             "val_documents": 0, "train_documents": 0, "characters": 0}
    val_target = source.validation_tokens
    train_target = source.train_tokens
    val_written = 0
    train_written = 0
    start = time.perf_counter()
    last_report = start

    for token_array, num_chars in pool.imap(encode_batch, document_batches(source)):
        stats["characters"] += num_chars
        # Split the batch at document boundaries (after each EOT), so a
        # document is never cut between val and train.
        document_ends = np.flatnonzero(token_array == eot_id) + 1
        document_start = 0
        for document_end in document_ends:
            document = token_array[document_start:document_end]
            document_start = document_end
            if val_written < val_target:
                val_writer.write(document)
                val_written += len(document)
                stats["val_documents"] += 1
            elif train_written < train_target:
                train_writer.write(document)
                train_written += len(document)
                stats["train_documents"] += 1
            else:
                break
        now = time.perf_counter()
        if now - last_report > 30:
            rate = train_written / (now - start) / 1e6
            print(f"    {train_written / 1e6:,.0f}M / {train_target / 1e6:,.0f}M train tokens "
                  f"({rate:.1f}M tokens/s)", flush=True)
            last_report = now
        if train_written >= train_target:
            break  # budget filled: stop reading this source

    stats["val"][1] = val_writer.position
    stats["train"][1] = train_writer.position
    seconds = time.perf_counter() - start
    if train_written < train_target:
        print(f"  WARNING: {source.name} ran out of documents: {train_written:,} of {train_target:,} train tokens")
    characters_per_token = stats["characters"] / max(1, val_written + train_written)
    print(f"  {source.name:<12} train {train_written / 1e6:7.1f}M tokens ({stats['train_documents']:,} docs), "
          f"val {val_written / 1e6:5.2f}M, {characters_per_token:.2f} chars/token, {seconds:.0f}s", flush=True)
    stats["characters_per_token"] = characters_per_token
    return stats


def verify(out_dir, meta, tokenizer):
    """Read the files back: ids in range, and every source range starts right after an EOT."""
    for split_name, file_name in (("train", "train.bin"), ("val", "val.bin")):
        tokens = open_tokens(out_dir / file_name)
        assert len(tokens) == meta[split_name]["tokens"], f"{file_name}: size mismatch"
        # Check the maximum in pieces: a 6 GB file doesn't need to fit in RAM.
        for start in range(0, len(tokens), 200_000_000):
            assert int(tokens[start:start + 200_000_000].max()) < tokenizer.vocab_size
        assert tokens[-1] == tokenizer.eot_id, f"{file_name} doesn't end with EOT"
        for source_name, source_meta in meta["sources"].items():
            begin, end = source_meta[split_name]
            assert begin == 0 or tokens[begin - 1] == tokenizer.eot_id
            # The first document of the range decodes to readable text.
            first_end = begin + int(np.argmax(tokens[begin:end] == tokenizer.eot_id))
            preview = tokenizer.decode(tokens[begin:min(first_end, begin + 25)].tolist()).replace("\n", " ")
            print(f"  {file_name} {source_name:<12} starts: {preview!r}")
    print("  verified: sizes, id range, EOT at every source boundary")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Tokenize the milestone 8.5 data mix.")
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--sources", nargs="*", default=None, help="source names (default: all)")
    parser.add_argument("--out-name", default=None, help="output folder under the data root (default: mix_bpe<vocab>)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    tokenizer_path = Path(args.tokenizer).resolve()
    tokenizer = Tokenizer.load(tokenizer_path)
    out_dir = DATA_ROOT / (args.out_name or f"mix_bpe{tokenizer.vocab_size}")
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [source for source in SOURCES if not args.sources or source.name in args.sources]
    print(f"tokenizer: {tokenizer_path.name} (vocab {tokenizer.vocab_size}), workers: {args.workers}")
    print(f"output:    {out_dir}\n")

    train_writer = SplitWriter(out_dir / "train.bin")
    val_writer = SplitWriter(out_dir / "val.bin")
    meta = {
        "tokenizer": tokenizer_path.relative_to(PROJECT_ROOT).as_posix(),
        "vocab_size": tokenizer.vocab_size,
        "eot_id": tokenizer.eot_id,
        "dtype": np.dtype(TOKEN_DTYPE).name,
        "sources": {},
    }
    start = time.perf_counter()
    with multiprocessing.Pool(args.workers, initializer=init_worker, initargs=(str(tokenizer_path),)) as pool:
        for source in sources:
            print(f"{source.name}: {source.description}", flush=True)
            meta["sources"][source.name] = prepare_source(source, pool, train_writer, val_writer, tokenizer.eot_id)
    train_writer.close()
    val_writer.close()

    meta["train"] = {"file": "train.bin", "tokens": train_writer.position}
    meta["validation"] = {"file": "val.bin", "tokens": val_writer.position}
    meta["val"] = meta["validation"]  # verify() reads both names
    print(f"\ntrain.bin: {train_writer.position / 1e6:,.0f}M tokens ({train_writer.position * 2 / 1e9:.1f} GB), "
          f"val.bin: {val_writer.position / 1e6:.1f}M tokens, {(time.perf_counter() - start) / 60:.1f} min")
    verify(out_dir, meta, tokenizer)
    del meta["val"]
    write_meta(out_dir / "meta.json", meta)
    print(f"wrote {out_dir / 'meta.json'}")


if __name__ == "__main__":
    # Required on Windows: worker processes re-import this file.
    main()
