"""
Download TinyStories once and print a few facts about it.

Usage:
    python scripts/download_tinystories.py
"""

import sys
from pathlib import Path

# Scripts live in scripts/, but the `llm` package lives one folder up.
# Python only searches the script's own folder by default, so we add the
# project root to the search path. (Every script in scripts/ does this.)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.tinystories import CACHE_DIR, load_tinystories  # noqa: E402


def main():
    print(f"Downloading / loading TinyStories into {CACHE_DIR} ...")
    for split in ("train", "validation"):
        dataset = load_tinystories(split)
        # Measure the first 10k stories to get a feel for story length.
        sample = dataset.select(range(min(10_000, len(dataset))))["text"]
        average_chars = sum(len(story) for story in sample) / len(sample)
        print(f"{split:<11}: {len(dataset):>9,} stories, ~{average_chars:.0f} characters per story")

    print("\nFirst training story:\n")
    print(load_tinystories("train")[0]["text"])


if __name__ == "__main__":
    main()
