"""
Byte-level BPE tokenizer: encode, decode, save, load.

(Training, which learns the merges, lives in bpe_trainer.py. This file only
*uses* a list of merges that was learned earlier.)

How token ids are laid out:

    0 .. 255                      the 256 raw byte values. Every possible input
                                  can be written with these alone, so there is
                                  never an "unknown token".
    256 .. 256+M-1                one id per learned merge, in the order they
                                  were learned. Merge number r creates id 256+r.
    256+M .. 256+M+S-1            special tokens like <|endoftext|>. They are not
                                  made of bytes; they're control signals.

The whole tokenizer is therefore fully described by two things:
the ordered list of merges, and the list of special tokens.
"""

import json
from pathlib import Path

# `regex` is a drop-in upgrade of Python's `re` that understands Unicode
# categories like \p{L} ("any letter in any language"), which `re` doesn't.
import regex

# GPT-2's pre-tokenization pattern. Text is first split into chunks with this,
# and BPE merges never cross a chunk boundary. Reading the alternatives in order:
#
#   's|'t|'re|'ve|'m|'ll|'d    common English contractions become their own chunk
#    ?\p{L}+                   a run of letters, with an optional leading space
#    ?\p{N}+                   a run of digits, with an optional leading space
#    ?[^\s\p{L}\p{N}]+         a run of punctuation/symbols, optional leading space
#   \s+(?!\S)                  whitespace, but leave the last space for the next word
#   \s+                        any remaining whitespace
#
# Attaching the space to the FOLLOWING word is why " cat" and "cat" are
# different tokens: the first is "cat" in the middle of a sentence, the second
# is "cat" at the start of a line. That's a feature: it means spaces cost no
# extra tokens.
GPT2_SPLIT_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# Milestone 8.5: the pattern for general text and code. It starts from GPT-4's
# published pattern (tiktoken's cl100k_base) with one change, single digits:
#
#   '(?i:[sdmt]|ll|ve|re)        contractions, now also "DON'T" (case-insensitive)
#   [^\r\n\p{L}\p{N}]?+\p{L}+    a word, with ONE optional leading non-letter
#                                (a space, but also "_" in snake_case or "(" in code)
#   \p{N}                        ONE digit per chunk (GPT-2 kept runs like "2024"
#                                together; GPT-4 allows up to 3)
#    ?[^\s\p{L}\p{N}]++[\r\n]*   punctuation/symbols, with the newlines that follow
#   \s*[\r\n]                    line breaks (with any trailing spaces before them)
#   \s+(?!\S)                    whitespace, leaving the last space for the next word
#   \s+                          any remaining whitespace
#
# Why single digits: DeepSeek LLM (and LLaMA) split numbers into individual
# digits, so "1234" is always 1, 2, 3, 4 and never an arbitrary pair of chunks
# like "12" + "34" or "123" + "4". Arithmetic gets a consistent place-value
# representation, which matters for milestone 12 (GRPO on arithmetic).
# Why newlines get their own chunks: code is full of "\n" + indentation, and
# keeping line breaks apart from words lets BPE learn indentation tokens.
# ?+ and ++ are "possessive" quantifiers (they never give back what they
# matched); the `regex` module supports them, Python's `re` only since 3.11.
MIX_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

# Special tokens are reserved now so their ids never change later.
# <|endoftext|> separates stories in the training data (milestone 2).
# The other four are unused until chat fine-tuning (milestone 10), but
# reserving them now means we won't have to resize the model's embedding table.
DEFAULT_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]

NUM_BYTE_TOKENS = 256


def merge_pair(ids, pair, new_id):
    """
    Replace every occurrence of `pair` (two adjacent ids) in `ids` with `new_id`.

    Scans left to right and never overlaps: in [a, a, a] merging (a, a) gives
    [new, a], not [new, new]. Training and encoding both use this exact
    function, which guarantees they agree on how merges are applied.

    Example: merge_pair([1, 2, 3, 1, 2], (1, 2), 99) -> [99, 3, 99]
    """
    first, second = pair
    merged = []
    i = 0
    while i < len(ids):
        is_match = i + 1 < len(ids) and ids[i] == first and ids[i + 1] == second
        if is_match:
            merged.append(new_id)
            i += 2  # skip both halves of the pair
        else:
            merged.append(ids[i])
            i += 1
    return merged


class Tokenizer:
    def __init__(self, merges, special_tokens=None, split_pattern=GPT2_SPLIT_PATTERN):
        """
        merges: ordered list of (id_a, id_b) pairs. merges[r] creates id 256 + r.
        special_tokens: list of strings; they get the ids after all merges.
        """
        if special_tokens is None:
            special_tokens = DEFAULT_SPECIAL_TOKENS

        self.merges = [tuple(pair) for pair in merges]
        self.split_pattern = split_pattern
        self.compiled_split_pattern = regex.compile(split_pattern)

        # Rank = position in the merge list. Lower rank = learned earlier =
        # more frequent in the training data = applied first when encoding.
        self.merge_ranks = {}
        for rank, pair in enumerate(self.merges):
            self.merge_ranks[pair] = rank

        # Build the vocabulary: id -> the exact bytes that token stands for.
        # Each merged token's bytes are just its two parents' bytes joined,
        # and parents always have smaller ids, so one pass in order works.
        self.id_to_bytes = {}
        for byte_value in range(NUM_BYTE_TOKENS):
            self.id_to_bytes[byte_value] = bytes([byte_value])
        for rank, (first, second) in enumerate(self.merges):
            if first >= NUM_BYTE_TOKENS + rank or second >= NUM_BYTE_TOKENS + rank:
                raise ValueError(f"merge {rank} uses an id that doesn't exist yet: {(first, second)}")
            self.id_to_bytes[NUM_BYTE_TOKENS + rank] = self.id_to_bytes[first] + self.id_to_bytes[second]

        # Special tokens come after all merges.
        first_special_id = NUM_BYTE_TOKENS + len(self.merges)
        self.special_token_to_id = {}
        for offset, token in enumerate(special_tokens):
            self.special_token_to_id[token] = first_special_id + offset
        self.id_to_special_token = {}
        for token, token_id in self.special_token_to_id.items():
            self.id_to_special_token[token_id] = token

        # A regex that finds special tokens in text. The capturing group (the
        # parentheses) makes regex.split keep the special tokens in its output
        # instead of throwing them away.
        if special_tokens:
            escaped = [regex.escape(token) for token in special_tokens]
            self.special_split_pattern = regex.compile("(" + "|".join(escaped) + ")")
        else:
            self.special_split_pattern = None

        # Encoding the same chunk twice always gives the same ids, and text
        # repeats words constantly ("the", " Once", " upon"...). Caching chunk ->
        # ids makes encoding many times faster on real data.
        self.chunk_cache = {}
        self.max_cache_entries = 200_000

    # ------------------------------------------------------------------
    # Basic facts
    # ------------------------------------------------------------------

    @property
    def vocab_size(self):
        return NUM_BYTE_TOKENS + len(self.merges) + len(self.special_token_to_id)

    @property
    def eot_id(self):
        """Id of <|endoftext|>, the separator between documents."""
        return self.special_token_to_id["<|endoftext|>"]

    def token_bytes(self, token_id):
        """The raw bytes a token stands for (special tokens: their UTF-8 text)."""
        if token_id in self.id_to_special_token:
            return self.id_to_special_token[token_id].encode("utf-8")
        return self.id_to_bytes[token_id]

    # ------------------------------------------------------------------
    # Encoding: text -> ids
    # ------------------------------------------------------------------

    def _encode_chunk(self, chunk):
        """
        Encode one pre-tokenized chunk (like " happy") into token ids.

        Start from raw bytes, then repeatedly merge the adjacent pair with the
        LOWEST rank (the one learned earliest), until no adjacent pair has a
        merge. This replays the merges in the same order training learned them.
        """
        cached = self.chunk_cache.get(chunk)
        if cached is not None:
            return cached

        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Find the adjacent pair that was learned earliest.
            best_pair = None
            best_rank = None
            for pair in zip(ids, ids[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_pair = pair
                    best_rank = rank
            if best_pair is None:
                break  # no adjacent pair can be merged: we're done
            ids = merge_pair(ids, best_pair, NUM_BYTE_TOKENS + best_rank)

        if len(self.chunk_cache) >= self.max_cache_entries:
            self.chunk_cache.clear()  # crude, but keeps memory bounded
        self.chunk_cache[chunk] = ids
        return ids

    def _encode_ordinary(self, text):
        """Encode text, treating everything (even '<|endoftext|>') as plain text."""
        ids = []
        for chunk in self.compiled_split_pattern.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text, allow_special=False):
        """
        Turn text into a list of token ids.

        allow_special=False (the default): the literal string "<|endoftext|>" in
        the text is encoded as ordinary characters, NOT as the special token.
        This matters: if user-typed text could produce control tokens, a user
        could, say, fake the end of a document or a chat turn. Our own code
        inserts special tokens deliberately, by id, instead (see milestone 2).
        """
        if not allow_special or self.special_split_pattern is None:
            return self._encode_ordinary(text)

        ids = []
        # e.g. "Hi<|endoftext|>Bye" -> ["Hi", "<|endoftext|>", "Bye"]
        for piece in self.special_split_pattern.split(text):
            if piece in self.special_token_to_id:
                ids.append(self.special_token_to_id[piece])
            elif piece:
                ids.extend(self._encode_ordinary(piece))
        return ids

    # ------------------------------------------------------------------
    # Decoding: ids -> text
    # ------------------------------------------------------------------

    def decode_bytes(self, ids):
        return b"".join(self.token_bytes(token_id) for token_id in ids)

    def decode(self, ids):
        """
        Turn token ids back into text.

        errors="replace": a single token can end halfway through a multi-byte
        character (an emoji is 4 bytes and may be split across tokens). If you
        decode a slice of ids that cuts such a character in half, the broken
        bytes become the replacement character U+FFFD instead of crashing. Whole
        sequences produced by encode() always decode exactly.
        """
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Smaller vocabularies, saving, loading
    # ------------------------------------------------------------------

    def truncated(self, vocab_size):
        """
        A tokenizer with only the first merges, sized to `vocab_size` in total.

        Because BPE training is greedy (each merge depends only on the merges
        before it), the first k merges of a big tokenizer are exactly what
        training a small tokenizer on the same data would produce.
        """
        num_specials = len(self.special_token_to_id)
        num_merges = vocab_size - NUM_BYTE_TOKENS - num_specials
        if not 0 <= num_merges <= len(self.merges):
            raise ValueError(f"vocab_size {vocab_size} is outside 256+specials .. {self.vocab_size}")
        return Tokenizer(self.merges[:num_merges], list(self.special_token_to_id), self.split_pattern)

    def save(self, path):
        """Save as human-readable JSON. The merges list IS the tokenizer."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format": "llm-v0-byte-bpe",
            "version": 1,
            "vocab_size": self.vocab_size,
            "split_pattern": self.split_pattern,
            "special_tokens": list(self.special_token_to_id),
            "merges": [list(pair) for pair in self.merges],
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "llm-v0-byte-bpe":
            raise ValueError(f"{path} is not an llm-v0 tokenizer file")
        tokenizer = cls(data["merges"], data["special_tokens"], data["split_pattern"])
        if tokenizer.vocab_size != data["vocab_size"]:
            raise ValueError("vocab size in file doesn't match the merges it contains")
        return tokenizer

    def save_readable_vocab(self, path):
        """
        Write every token as one line: id, then what it looks like.
        Purely for humans; load() never reads this file.
        """
        lines = []
        for token_id in range(self.vocab_size):
            lines.append(f"{token_id}\t{describe_token_bytes(self.token_bytes(token_id))}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def describe_token_bytes(token_bytes):
    """
    Make a token's bytes printable. Spaces are shown as '·' so " the" and "the"
    look different, and bytes that aren't valid UTF-8 on their own (a piece of
    an emoji, for example) are shown as <hex>.
    """
    try:
        text = token_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "<" + token_bytes.hex(" ") + ">"
    text = text.replace(" ", "·").replace("\n", "\\n").replace("\t", "\\t")
    return text
