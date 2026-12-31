"""
Train the BPE tokenizer on a random sample of TinyStories.

We train ONCE at the largest size we might want, then save smaller sizes by
truncation (the first k merges of a greedy BPE run = a k-merge tokenizer).

Usage:
    python scripts/train_tokenizer.py
    python scripts/train_tokenizer.py --num-stories 20000 --vocab-size 4096   # quicker
    python scripts/train_tokenizer.py --clean    # repair mojibake first; writes data/tokenizer_clean/

Outputs (in data/tokenizer/, or data/tokenizer_clean/ with --clean):
    bpe_<size>.json        the tokenizer (load with Tokenizer.load)
    bpe_<size>.vocab.txt   every token, one per line, for reading by eye
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.bpe_trainer import train_bpe  # noqa: E402
from llm.text_cleaning import clean_story  # noqa: E402
from llm.tinystories import PROJECT_ROOT, load_tinystories  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer on TinyStories.")
    parser.add_argument("--vocab-size", type=int, default=16384,
                        help="largest vocab to train (bytes + merges + special tokens)")
    parser.add_argument("--save-sizes", type=str, default="1024,2048,4096,8192",
                        help="smaller sizes to also save, by truncation")
    parser.add_argument("--num-stories", type=int, default=100_000,
                        help="how many random training stories to learn from")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--clean", action="store_true", help="repair mojibake + normalize quotes first")
    args = parser.parse_args()
    tokenizer_dir = PROJECT_ROOT / "data" / ("tokenizer_clean" if args.clean else "tokenizer")

    # A random sample, not the first N stories, in case the file has any
    # ordering (e.g. all GPT-3.5 stories first). Sorted indices read faster.
    train_split = load_tinystories("train")
    rng = random.Random(args.seed)
    indices = sorted(rng.sample(range(len(train_split)), args.num_stories))
    stories = train_split.select(indices)["text"]
    if args.clean:
        stories = [clean_story(story) for story in stories]
    total_chars = sum(len(story) for story in stories)
    print(f"training on {len(stories):,} stories ({total_chars / 1e6:.1f}M characters)")

    start_time = time.perf_counter()
    tokenizer = train_bpe(stories, vocab_size=args.vocab_size, verbose=True)
    print(f"trained vocab_size={tokenizer.vocab_size} in {time.perf_counter() - start_time:.1f}s")

    sizes = [int(size) for size in args.save_sizes.split(",") if size] + [tokenizer.vocab_size]
    for size in sorted(set(sizes)):
        if size > tokenizer.vocab_size:
            print(f"skipping {size}: larger than what was trained")
            continue
        sized_tokenizer = tokenizer.truncated(size)
        json_path = tokenizer_dir / f"bpe_{size}.json"
        sized_tokenizer.save(json_path)
        sized_tokenizer.save_readable_vocab(tokenizer_dir / f"bpe_{size}.vocab.txt")
        print(f"saved {json_path.relative_to(PROJECT_ROOT)}")

    # A peek at what was learned. Spaces are shown as '·'.
    from llm.tokenizer import NUM_BYTE_TOKENS, describe_token_bytes
    first = [describe_token_bytes(tokenizer.token_bytes(NUM_BYTE_TOKENS + i)) for i in range(20)]
    last_merge_id = NUM_BYTE_TOKENS + len(tokenizer.merges) - 1
    last = [describe_token_bytes(tokenizer.token_bytes(last_merge_id - i)) for i in range(10)]
    print("\nfirst 20 merges:", "  ".join(first))
    print("last 10 merges: ", "  ".join(reversed(last)))


if __name__ == "__main__":
    main()
