"""
Loading the TinyStories dataset.

TinyStories (Eldan & Li, 2023) is ~2.1M short children's stories written by
GPT-3.5 and GPT-4 using only words a 3-4 year old would know. It was made for
exactly our situation: small models (1-30M params) trained on it can write
coherent stories, which is impossible with web text at that size.

We use the Hugging Face `datasets` library only to download and cache the data.
The first call downloads ~1 GB into data/hf_cache; later calls load from disk
in about a second (the data is memory-mapped, not loaded into RAM).
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "hf_cache"
DATASET_NAME = "roneneldan/TinyStories"


def load_tinystories(split):
    """
    Return the requested split as a datasets.Dataset with one column, "text".

    split: "train" (~2.12M stories) or "validation" (~22k stories).
    """
    # Imported here so modules that don't need data don't pay the import cost.
    from datasets import load_dataset

    if split not in ("train", "validation"):
        raise ValueError(f"split must be 'train' or 'validation', got {split!r}")
    return load_dataset(DATASET_NAME, split=split, cache_dir=str(CACHE_DIR))
