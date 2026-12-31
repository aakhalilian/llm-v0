"""
Milestone 8.5: train a 32k-vocab BPE tokenizer on a sample of the general-text mix.

The milestone 1 tokenizer (4,096 tokens) learned TinyStories' small vocabulary.
On Wikipedia or code it falls back to short pieces: "photosynthesis" costs many
tokens, so every document gets longer and the model sees less text per window.
A bigger vocabulary learned from the new mix fixes that.

Why 32,768: the usual trade-off. A bigger vocab compresses text better (more
text per 1024-token window, fewer steps per document), but every token adds a
row to the embedding table: 32,768 x 768 = 25M parameters, about a fifth of the
model. GPT-2 uses 50,257 with the same width; for a ~110M model, 32k is a
common middle ground. It also fits uint16 (max 65,536) on disk.

The sample: ~300 MB of text, taken from every source in proportion to its
training budget (llm/data_mix.py), so the vocabulary serves the mix we train on.
We take every 20th document rather than the first ones, to spread the sample
across each file.

Usage:
    python scripts/train_tokenizer_mix.py
    python scripts/train_tokenizer_mix.py --sample-mb 30     # quick test

Output: data/tokenizer_mix/bpe_32768.json (+ .vocab.txt to read by eye)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.bpe_trainer import train_bpe  # noqa: E402
from llm.data_mix import SOURCES, iterate_documents  # noqa: E402
from llm.tinystories import PROJECT_ROOT  # noqa: E402
from llm.tokenizer import MIX_SPLIT_PATTERN, NUM_BYTE_TOKENS, describe_token_bytes  # noqa: E402

TOKENIZER_DIR = PROJECT_ROOT / "data" / "tokenizer_mix"


def sample_source(source, char_budget, stride):
    """Every `stride`-th document of a source until char_budget characters are collected."""
    texts = []
    total_chars = 0
    for index, document in enumerate(iterate_documents(source)):
        if index % stride != 0:
            continue
        texts.append(document)
        total_chars += len(document)
        if total_chars >= char_budget:
            break
    return texts, total_chars


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Train the milestone 8.5 tokenizer on the data mix.")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--sample-mb", type=float, default=300, help="total characters to learn from, in millions")
    parser.add_argument("--stride", type=int, default=20, help="take every N-th document")
    parser.add_argument("--out-dir", default=str(TOKENIZER_DIR))
    args = parser.parse_args()

    total_budget_tokens = sum(source.train_tokens for source in SOURCES)
    texts = []
    for source in SOURCES:
        share = source.train_tokens / total_budget_tokens
        start = time.perf_counter()
        source_texts, chars = sample_source(source, share * args.sample_mb * 1e6, args.stride)
        texts.extend(source_texts)
        print(f"  {source.name:<12} {share:>5.1%} of the mix: {len(source_texts):>8,} documents, "
              f"{chars / 1e6:6.1f}M characters ({time.perf_counter() - start:.0f}s)", flush=True)

    print(f"training a {args.vocab_size:,}-token tokenizer on {sum(map(len, texts)) / 1e6:.0f}M characters", flush=True)
    start = time.perf_counter()
    tokenizer = train_bpe(texts, vocab_size=args.vocab_size, split_pattern=MIX_SPLIT_PATTERN, verbose=True)
    print(f"trained in {time.perf_counter() - start:.0f}s", flush=True)

    out_dir = Path(args.out_dir)
    json_path = out_dir / f"bpe_{tokenizer.vocab_size}.json"
    tokenizer.save(json_path)
    tokenizer.save_readable_vocab(out_dir / f"bpe_{tokenizer.vocab_size}.vocab.txt")
    print(f"saved {json_path}")

    # A peek at what was learned. Spaces are shown as '·'.
    last_merge_id = NUM_BYTE_TOKENS + len(tokenizer.merges) - 1
    first = [describe_token_bytes(tokenizer.token_bytes(NUM_BYTE_TOKENS + i)) for i in range(20)]
    last = [describe_token_bytes(tokenizer.token_bytes(last_merge_id - i)) for i in range(15)]
    print("\nfirst 20 merges:", "  ".join(first))
    print("last 15 merges: ", "  ".join(reversed(last)))


if __name__ == "__main__":
    main()
