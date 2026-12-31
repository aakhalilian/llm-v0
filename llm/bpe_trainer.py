"""
Training a byte-level BPE tokenizer: learning the list of merges.

The algorithm in one sentence: count every adjacent pair of tokens in the
training text, merge the most frequent pair into a new token, repeat.

The naive version recounts every pair in the whole corpus after every merge.
With ~8,000 merges that's far too slow in Python. Two tricks make it fast:

1. Count each unique chunk ONCE, with its frequency.
   After pre-tokenization, TinyStories contains millions of chunks but only a
   few tens of thousands of DIFFERENT ones (" the" appears ~a million times).
   We store each unique chunk once along with how many times it occurs, and
   every count gets multiplied by that frequency.

2. Update pair counts incrementally.
   Merging (a, b) only changes the chunks that contain a-then-b. We keep an
   index "pair -> which chunks contain it", and after each merge we fix up the
   counts for just those chunks instead of recounting everything.

3. (Milestone 8.5) Find the most frequent pair with a heap, not a scan.
   On TinyStories there are only ~100k distinct pairs, so scanning all of them
   for the maximum, once per merge, was fine. Mixed web text, Wikipedia and
   code have millions, and 32k merges x millions of pairs is hours of Python.
   A heap (Python's heapq) keeps the largest count on top. When a count changes
   we push a fresh entry and leave the old one in place; an entry whose count no
   longer matches the current count is "stale" and is thrown away when it
   reaches the top. This is called lazy deletion. Same merges, same order, as
   the scan (tests/test_tokenizer.py checks that), just much faster.
"""

import heapq
import time
from collections import Counter

import regex

from llm.tokenizer import (
    DEFAULT_SPECIAL_TOKENS,
    GPT2_SPLIT_PATTERN,
    NUM_BYTE_TOKENS,
    Tokenizer,
    merge_pair,
)


def count_chunks(texts, split_pattern=GPT2_SPLIT_PATTERN, special_tokens=None):
    """
    Pre-tokenize every text and count how often each chunk appears.

    Special tokens are cut out first, so BPE never learns merges that glue a
    special token's characters onto ordinary text.
    """
    if special_tokens is None:
        special_tokens = DEFAULT_SPECIAL_TOKENS
    compiled_pattern = regex.compile(split_pattern)
    special_pattern = None
    if special_tokens:
        special_pattern = regex.compile("|".join(regex.escape(token) for token in special_tokens))

    chunk_counts = Counter()
    for text in texts:
        pieces = special_pattern.split(text) if special_pattern else [text]
        for piece in pieces:
            chunk_counts.update(compiled_pattern.findall(piece))
    return chunk_counts


def train_bpe(texts, vocab_size, special_tokens=None, split_pattern=GPT2_SPLIT_PATTERN, verbose=False):
    """
    Learn merges from `texts` (an iterable of strings) and return a Tokenizer
    whose total vocabulary (bytes + merges + special tokens) is `vocab_size`.
    """
    if special_tokens is None:
        special_tokens = DEFAULT_SPECIAL_TOKENS
    num_merges = vocab_size - NUM_BYTE_TOKENS - len(special_tokens)
    if num_merges < 0:
        raise ValueError(f"vocab_size must be at least {NUM_BYTE_TOKENS + len(special_tokens)}")

    # --- Step 1: unique chunks and their frequencies -------------------------
    start_time = time.perf_counter()
    chunk_counts = count_chunks(texts, split_pattern, special_tokens)
    # words[i] is chunk i as a list of token ids (starting as raw bytes);
    # frequencies[i] is how many times chunk i occurred in the corpus.
    words = []
    frequencies = []
    for chunk, count in chunk_counts.items():
        words.append(list(chunk.encode("utf-8")))
        frequencies.append(count)
    if verbose:
        total_chunks = sum(frequencies)
        print(f"pre-tokenized: {total_chunks:,} chunks, {len(words):,} unique "
              f"({time.perf_counter() - start_time:.1f}s)")

    # --- Step 2: count every adjacent pair, once ----------------------------
    # pair_counts[(a, b)] = how many times a is directly followed by b, corpus-wide.
    # pair_to_words[(a, b)] = indices of the words that contain that pair.
    pair_counts = {}
    pair_to_words = {}
    for word_index, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_counts[pair] = pair_counts.get(pair, 0) + frequencies[word_index]
            pair_to_words.setdefault(pair, set()).add(word_index)

    # --- Step 3: merge the most frequent pair, repeatedly -------------------
    # The heap. heapq always keeps the SMALLEST entry on top, so we store
    # negated values: entry = (-count, (-a, -b), pair). The smallest entry is
    # then the largest count, and on a tie the pair with the larger ids, the
    # same tie rule as max(pair_counts, key=(count, pair)) would use. Any fixed
    # rule works; it just has to be deterministic so training twice gives the
    # same tokenizer.
    def heap_entry(pair):
        return (-pair_counts[pair], (-pair[0], -pair[1]), pair)

    heap = [heap_entry(pair) for pair in pair_counts]
    heapq.heapify(heap)

    merges = []
    merge_start_time = time.perf_counter()
    for merge_index in range(num_merges):
        # Throw away stale entries until the top one shows a pair's CURRENT count.
        while heap:
            negative_count, _, top_pair = heap[0]
            if pair_counts.get(top_pair) == -negative_count:
                break
            heapq.heappop(heap)
        if not heap:
            if verbose:
                print(f"stopped early: every chunk is a single token after {merge_index} merges")
            break

        best_pair = heapq.heappop(heap)[2]
        new_id = NUM_BYTE_TOKENS + merge_index
        merges.append(best_pair)
        changed_pairs = set()  # pairs whose count changed: they get a fresh heap entry

        # Fix up pair counts, but only in the words that contain best_pair.
        for word_index in pair_to_words.pop(best_pair):
            old_word = words[word_index]
            new_word = merge_pair(old_word, best_pair, new_id)
            if len(new_word) == len(old_word):
                # The index can be stale: an earlier merge may already have
                # consumed this pair inside this word. Nothing to do.
                continue
            frequency = frequencies[word_index]

            # Simplest correct update: remove ALL of the old word's pairs from
            # the counts, then add ALL of the new word's pairs. Words are short
            # (a few tokens), so this is cheap.
            for pair in zip(old_word, old_word[1:]):
                pair_counts[pair] -= frequency
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
                changed_pairs.add(pair)
            for pair in zip(new_word, new_word[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + frequency
                pair_to_words.setdefault(pair, set()).add(word_index)
                changed_pairs.add(pair)
            words[word_index] = new_word

        # One fresh heap entry per changed pair that still exists. The old
        # entries stay behind and are discarded as stale when they surface.
        for pair in changed_pairs:
            if pair in pair_counts:
                heapq.heappush(heap, heap_entry(pair))

        if verbose and (merge_index + 1) % 1000 == 0:
            elapsed = time.perf_counter() - merge_start_time
            print(f"  merge {merge_index + 1:>6,} / {num_merges:,}  ({elapsed:.1f}s)")

    return Tokenizer(merges, special_tokens, split_pattern)
