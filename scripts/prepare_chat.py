"""
Milestone 10: turn the chat datasets into packed training rows for SFT.

Usage:
    python scripts/prepare_chat.py                 # ~2-3 min with all CPU cores

For every conversation (llm/chat_data.py):
  1. render it with the chat template (llm/chat_template.py): token ids plus
     a mask marking the assistant's replies;
  2. drop it if it doesn't fit one row (context 1024 + 1 = 1025 tokens) or
     has no assistant reply;
then shuffle the training conversations, pack them into rows without
splitting any (llm/sft_data.py), and write to D:/llm-data/chat_sft/:

    train_tokens.bin, train_mask.bin, val_tokens.bin, val_mask.bin, meta.json

It finishes by printing one packed conversation with the trained-on tokens
in [brackets], so you can see exactly what the loss will look at.
"""

import argparse
import multiprocessing
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from llm.chat_data import CHAT_DATA_DIR, CHAT_SOURCES, iterate_conversations  # noqa: E402
from llm.chat_template import render_conversation  # noqa: E402
from llm.data import write_meta  # noqa: E402
from llm.sft_data import CONTEXT, REPLY, pack_conversations  # noqa: E402
from llm.tinystories import PROJECT_ROOT  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402

DEFAULT_TOKENIZER = PROJECT_ROOT / "data" / "tokenizer_mix" / "bpe_32768.json"
ROW_LENGTH = 1025          # context_length 1024, plus one for the shifted targets
CONVERSATIONS_PER_TASK = 500

worker_tokenizer = None


def init_worker(tokenizer_path):
    global worker_tokenizer
    worker_tokenizer = Tokenizer.load(tokenizer_path)
    worker_tokenizer.max_cache_entries = 1_000_000


def render_batch(conversations):
    return [render_conversation(worker_tokenizer, messages) for messages in conversations]


def batches_of(iterable, size, limit=None):
    batch = []
    for count, item in enumerate(iterable):
        if limit is not None and count >= limit:
            break
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def render_split(pool, source, split):
    """Render one source's split. Returns (kept (ids, mask) pairs, stats dict)."""
    limit = source.max_validation_conversations if split == "validation" else None
    kept = []
    too_long = 0
    no_reply = 0
    for rendered_batch in pool.imap(render_batch, batches_of(iterate_conversations(source, split),
                                                               CONVERSATIONS_PER_TASK, limit)):
        for ids, mask in rendered_batch:
            if len(ids) > ROW_LENGTH:
                too_long += 1
            elif sum(mask) == 0:
                no_reply += 1
            else:
                kept.append((ids, mask))
    stats = {"kept": len(kept), "dropped_too_long": too_long, "dropped_no_reply": no_reply,
             "tokens": sum(len(ids) for ids, _ in kept),
             "reply_tokens": sum(sum(mask) for _, mask in kept)}
    return kept, stats


def write_split(out_dir, split_name, rendered, pad_id):
    tokens, kinds = pack_conversations(rendered, ROW_LENGTH, pad_id)
    tokens.tofile(out_dir / f"{split_name}_tokens.bin")
    kinds.tofile(out_dir / f"{split_name}_mask.bin")
    padding = float((kinds == 0).mean())
    return {"tokens_file": f"{split_name}_tokens.bin", "mask_file": f"{split_name}_mask.bin",
            "rows": len(tokens), "conversations": len(rendered), "padding_fraction": padding,
            "reply_fraction": float((kinds == REPLY).mean()),
            "context_fraction": float((kinds == CONTEXT).mean())}, tokens, kinds


def show_example(tokenizer, tokens, kinds, row=0, max_chars=900):
    """Print the first conversation of a row; trained-on (reply) tokens in [brackets]."""
    text = ""
    in_reply = False
    for token_id, kind in zip(tokens[row].tolist(), kinds[row].tolist()):
        piece = tokenizer.decode([token_id])
        if kind == REPLY and not in_reply:
            text += "["
            in_reply = True
        elif kind != REPLY and in_reply:
            text += "]"
            in_reply = False
        text += piece
        if len(text) > max_chars:
            text += " ..."
            break
        if token_id == tokenizer.eot_id and len(text) > len(piece):   # the next conversation starts
            break
    print(text + ("]" if in_reply else ""))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Render and pack the chat datasets for SFT.")
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tokenizer_path = Path(args.tokenizer).resolve()
    tokenizer = Tokenizer.load(tokenizer_path)
    out_dir = CHAT_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"tokenizer: {tokenizer_path.name}, workers: {args.workers}, rows of {ROW_LENGTH} tokens")
    print(f"output:    {out_dir}\n")

    start = time.perf_counter()
    train, validation, source_stats = [], [], {}
    with multiprocessing.Pool(args.workers, initializer=init_worker, initargs=(str(tokenizer_path),)) as pool:
        for source in CHAT_SOURCES:
            for split, collected in (("train", train), ("validation", validation)):
                kept, stats = render_split(pool, source, split)
                collected.extend(kept)
                source_stats[f"{source.name}/{split}"] = stats
                print(f"  {source.name:<14} {split:<10} kept {stats['kept']:>7,}  "
                      f"(too long {stats['dropped_too_long']:,}, no reply {stats['dropped_no_reply']:,})  "
                      f"{stats['tokens'] / 1e6:6.1f}M tokens, {stats['reply_tokens'] / stats['tokens']:.0%} replies",
                      flush=True)

    # Shuffle so every row mixes sources and topics (the datasets come grouped).
    order = np.random.default_rng(args.seed).permutation(len(train))
    train = [train[index] for index in order]

    meta = {"format": "sft", "tokenizer": tokenizer_path.relative_to(PROJECT_ROOT).as_posix(),
            "vocab_size": tokenizer.vocab_size, "row_length": ROW_LENGTH, "pad_id": tokenizer.eot_id,
            "sources": source_stats}
    meta["train"], train_tokens, train_kinds = write_split(out_dir, "train", train, tokenizer.eot_id)
    meta["val"], _, _ = write_split(out_dir, "val", validation, tokenizer.eot_id)
    write_meta(out_dir / "meta.json", meta)

    for split in ("train", "val"):
        info = meta[split]
        print(f"\n{split}: {info['conversations']:,} conversations -> {info['rows']:,} rows "
              f"({info['rows'] * ROW_LENGTH / 1e6:.0f}M token slots): "
              f"{info['reply_fraction']:.0%} reply (trained on), {info['context_fraction']:.0%} context, "
              f"{info['padding_fraction']:.0%} padding")
    print(f"done in {time.perf_counter() - start:.0f} s\n")
    print("Example (the loss sees only the [bracketed] tokens):\n")
    show_example(tokenizer, train_tokens, train_kinds)


if __name__ == "__main__":
    main()
