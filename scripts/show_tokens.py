"""
Show how a sentence gets split into tokens.

Usage:
    python scripts/show_tokens.py "Once upon a time, a dragon ate a cupcake."
    python scripts/show_tokens.py "unbelievably" --trace        # watch the merges happen
    python scripts/show_tokens.py "Hello 😀 world" --gpt2       # compare with GPT-2
    python scripts/show_tokens.py "..." --tokenizer data/tokenizer/bpe_1024.json

Spaces are shown as '·', so you can see that the space belongs to the word after it.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.tinystories import PROJECT_ROOT  # noqa: E402
from llm.tokenizer import NUM_BYTE_TOKENS, Tokenizer, describe_token_bytes, merge_pair  # noqa: E402

DEFAULT_TOKENIZER = PROJECT_ROOT / "data" / "tokenizer" / "bpe_4096.json"


def show_split(label, pieces):
    print(f"{label} ({len(pieces)}):")
    print("  " + "".join(f"[{piece}]" for piece in pieces))


def trace_chunk(tokenizer, chunk):
    """
    Print every merge step for one chunk. This mirrors Tokenizer._encode_chunk,
    but prints as it goes; at the end we check it got the same answer.
    """
    ids = list(chunk.encode("utf-8"))
    describe = lambda token_ids: "".join(f"[{describe_token_bytes(tokenizer.token_bytes(i))}]" for i in token_ids)  # noqa: E731
    print(f"\n  chunk {describe_token_bytes(chunk.encode('utf-8'))!r}")
    print(f"    start (raw bytes)  {describe(ids)}")
    while len(ids) >= 2:
        candidates = [pair for pair in zip(ids, ids[1:]) if pair in tokenizer.merge_ranks]
        if not candidates:
            break
        best_pair = min(candidates, key=lambda pair: tokenizer.merge_ranks[pair])
        rank = tokenizer.merge_ranks[best_pair]
        ids = merge_pair(ids, best_pair, NUM_BYTE_TOKENS + rank)
        print(f"    merge #{rank:<5}       {describe(ids)}")
    assert ids == tokenizer.encode(chunk), "trace disagrees with encode()"


def main():
    # Make sure emoji and non-Latin scripts print even when output is redirected.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Show how text is split into tokens.")
    parser.add_argument("text", nargs="?", default="Once upon a time, a little dragon named Zog ate a cupcake. 🐉")
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--trace", action="store_true", help="show each merge step for every chunk")
    parser.add_argument("--gpt2", action="store_true", help="also show GPT-2's split (uses tiktoken)")
    args = parser.parse_args()

    tokenizer = Tokenizer.load(args.tokenizer)
    text = args.text
    print(f"text: {text!r}")
    print(f"{len(text)} characters, {len(text.encode('utf-8'))} UTF-8 bytes, tokenizer vocab {tokenizer.vocab_size}\n")

    # Step 1: pre-tokenization (regex split). Merges never cross these boundaries.
    chunks = tokenizer.compiled_split_pattern.findall(text)
    show_split("1. pre-tokenized chunks", [describe_token_bytes(c.encode("utf-8")) for c in chunks])

    # Step 2: BPE merges inside each chunk.
    ids = tokenizer.encode(text)
    show_split("2. tokens", [describe_token_bytes(tokenizer.token_bytes(i)) for i in ids])
    print(f"   ids: {ids}")
    print(f"   {len(text.encode('utf-8')) / len(ids):.2f} bytes per token")
    print("   (<hex> = a token holding part of a multi-byte character, like a slice of an emoji)")

    if args.trace:
        print("\n3. merge trace (lower merge # = learned earlier = more frequent in training)")
        for chunk in chunks:
            trace_chunk(tokenizer, chunk)

    if args.gpt2:
        import tiktoken

        gpt2 = tiktoken.get_encoding("gpt2")
        gpt2_ids = gpt2.encode_ordinary(text)
        pieces = [describe_token_bytes(gpt2.decode_single_token_bytes(i)) for i in gpt2_ids]
        print()
        show_split("GPT-2 tokens", pieces)

    assert tokenizer.decode(ids) == text
    print("\nround-trip decode: ok")


if __name__ == "__main__":
    main()
