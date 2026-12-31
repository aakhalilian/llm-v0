"""
Tokenize all of TinyStories into train.bin / val.bin (flat uint16 token streams).

Our tokenizer is pure Python, so one CPU core does ~8 MB of text per second;
the 1.8 GB train split would take ~4 minutes on one core. We split the stories
into chunks and encode them on several processes in parallel.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --tokenizer data/tokenizer/bpe_1024.json   # another vocab
    python scripts/prepare_data.py --clean     # repair mojibake first (llm/text_cleaning.py);
                                               # uses data/tokenizer_clean/ and writes
                                               # data/tinystories_clean_bpe4096/

Output (one folder per tokenizer, so different vocabs never mix):
    data/tinystories_bpe4096/train.bin
    data/tinystories_bpe4096/val.bin
    data/tinystories_bpe4096/meta.json
"""

import argparse
import multiprocessing
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from llm.data import TOKEN_DTYPE, encode_stories, open_tokens, write_meta  # noqa: E402
from llm.text_cleaning import clean_story  # noqa: E402
from llm.tinystories import PROJECT_ROOT, load_tinystories  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402

DEFAULT_TOKENIZER = PROJECT_ROOT / "data" / "tokenizer" / "bpe_4096.json"
DEFAULT_CLEAN_TOKENIZER = PROJECT_ROOT / "data" / "tokenizer_clean" / "bpe_4096.json"
STORIES_PER_CHUNK = 5_000

# Each worker process loads its own copy of the tokenizer once, at startup.
# (On Windows, worker processes start fresh and share nothing with the parent,
# so a module-level global set by the initializer is the standard pattern.)
worker_tokenizer = None
worker_clean = False


def init_worker(tokenizer_path, clean):
    global worker_tokenizer, worker_clean
    worker_tokenizer = Tokenizer.load(tokenizer_path)
    worker_clean = clean


def maybe_clean(stories, clean):
    if not clean:
        return stories
    return [clean_story(story) for story in stories]


def encode_chunk(stories):
    return encode_stories(worker_tokenizer, maybe_clean(stories, worker_clean))


def iterate_story_chunks(dataset):
    """Yield the dataset as lists of STORIES_PER_CHUNK stories, in order."""
    for start in range(0, len(dataset), STORIES_PER_CHUNK):
        end = min(start + STORIES_PER_CHUNK, len(dataset))
        yield dataset[start:end]["text"]


def count_characters(dataset, clean):
    total = 0
    for chunk in iterate_story_chunks(dataset):
        for story in maybe_clean(chunk, clean):
            total += len(story)
    return total


def write_split(dataset, out_path, tokenizer_path, num_workers, clean):
    """Encode every story of one split and stream the ids into out_path."""
    num_chunks = (len(dataset) + STORIES_PER_CHUNK - 1) // STORIES_PER_CHUNK
    # Write to a temporary name and rename at the end, so an interrupted run
    # never leaves a half-written file that looks finished.
    temp_path = out_path.with_suffix(".bin.partial")
    total_tokens = 0

    with open(temp_path, "wb") as out_file, multiprocessing.Pool(
        num_workers, initializer=init_worker, initargs=(str(tokenizer_path), clean)
    ) as pool:
        chunks = iterate_story_chunks(dataset)
        # imap (not imap_unordered) returns results IN ORDER, so stories land
        # in the file in dataset order even though workers finish out of order.
        results = pool.imap(encode_chunk, chunks)
        for token_array in tqdm(results, total=num_chunks, desc=out_path.name, unit="chunk"):
            out_file.write(token_array.tobytes())
            total_tokens += len(token_array)

    os.replace(temp_path, out_path)
    return total_tokens


def verify_split(dataset, bin_path, tokenizer, clean):
    """Read the file back and check it against the original (or cleaned) text."""
    tokens = open_tokens(bin_path)
    eot_positions = np.flatnonzero(tokens == tokenizer.eot_id)

    # 1. Exactly one EOT per story.
    assert len(eot_positions) == len(dataset), f"{len(eot_positions)} EOTs for {len(dataset)} stories"
    # 2. Every id is inside the vocabulary.
    assert int(tokens.max()) < tokenizer.vocab_size
    # 3. The first and last stories decode back to the exact original text.
    first_story = tokenizer.decode(tokens[: eot_positions[0]].tolist())
    first_expected, last_expected = maybe_clean([dataset[0]["text"], dataset[len(dataset) - 1]["text"]], clean)
    assert first_story == first_expected, "first story doesn't round-trip"
    last_story = tokenizer.decode(tokens[eot_positions[-2] + 1 : eot_positions[-1]].tolist())
    assert last_story == last_expected, "last story doesn't round-trip"
    print(f"  verified {bin_path.name}: {len(dataset):,} EOTs, ids < {tokenizer.vocab_size}, first/last story round-trip")


def main():
    parser = argparse.ArgumentParser(description="Tokenize TinyStories into uint16 .bin files.")
    parser.add_argument("--tokenizer", default=None,
                        help="default: data/tokenizer/bpe_4096.json, or data/tokenizer_clean/ with --clean")
    parser.add_argument("--clean", action="store_true", help="repair mojibake + normalize quotes before encoding")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)),
                        help="parallel encoding processes (default: CPU threads - 2, max 12)")
    args = parser.parse_args()

    if args.tokenizer is not None:
        tokenizer_path = Path(args.tokenizer).resolve()
    elif args.clean:
        tokenizer_path = DEFAULT_CLEAN_TOKENIZER
    else:
        tokenizer_path = DEFAULT_TOKENIZER
    tokenizer = Tokenizer.load(tokenizer_path)
    folder_prefix = "tinystories_clean" if args.clean else "tinystories"
    out_dir = PROJECT_ROOT / "data" / f"{folder_prefix}_bpe{tokenizer.vocab_size}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"tokenizer: {tokenizer_path.name} (vocab {tokenizer.vocab_size}), workers: {args.workers}")
    print(f"output:    {out_dir.relative_to(PROJECT_ROOT)}\n")

    meta = {
        "tokenizer": str(tokenizer_path.relative_to(PROJECT_ROOT)),
        "vocab_size": tokenizer.vocab_size,
        "eot_id": tokenizer.eot_id,
        "dtype": np.dtype(TOKEN_DTYPE).name,
        "clean_text": args.clean,
    }
    for split, file_name in (("validation", "val.bin"), ("train", "train.bin")):
        dataset = load_tinystories(split)
        start_time = time.perf_counter()
        num_tokens = write_split(dataset, out_dir / file_name, tokenizer_path, args.workers, args.clean)
        seconds = time.perf_counter() - start_time
        num_chars = count_characters(dataset, args.clean)
        print(f"  {split}: {len(dataset):,} stories -> {num_tokens:,} tokens "
              f"({num_tokens / len(dataset):.0f}/story, {num_tokens * 2 / 1e6:.0f} MB) in {seconds:.0f}s")
        verify_split(dataset, out_dir / file_name, tokenizer, args.clean)
        meta[split] = {
            "file": file_name,
            "stories": len(dataset),
            "tokens": num_tokens,
            "characters": num_chars,
        }

    write_meta(out_dir / "meta.json", meta)
    print(f"\nwrote {(out_dir / 'meta.json').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    # Required on Windows: worker processes re-import this file, and this guard
    # stops each of them from starting its own pool.
    main()
