"""
Milestone 8.5: validation loss on each source of the mix separately.

The mixed val loss is one number; this splits it up. Code and Wikipedia are
much harder to predict than TinyStories, so their losses differ a lot, and
watching each one tells you WHAT the model got better at.

Uses the per-source ranges that prepare_mix.py recorded in meta.json, and a
fixed set of windows inside each range (the same windows every time).

Usage:
    python scripts/eval_sources.py --run m85_general
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llm.data import open_tokens, read_meta  # noqa: E402
from sample import PROJECT_ROOT, load_model  # noqa: E402


@torch.no_grad()
def source_loss(model, tokens, begin, end, num_windows, batch_size=8):
    context = model.config.context_length
    rng = np.random.default_rng(1234)   # fixed: same windows on every call
    starts = rng.integers(begin, end - context - 1, size=num_windows)
    total = 0.0
    for batch_start in range(0, num_windows, batch_size):
        batch_starts = starts[batch_start:batch_start + batch_size]
        windows = np.stack([tokens[start:start + context + 1] for start in batch_starts]).astype(np.int64)
        windows = torch.from_numpy(windows).cuda()
        # Slicing off the first column leaves a tensor whose rows aren't next to
        # each other in memory, and the model flattens targets with .view(),
        # which needs contiguous memory. .contiguous() makes a packed copy.
        inputs = windows[:, :-1].contiguous()
        targets = windows[:, 1:].contiguous()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(inputs, targets)
        total += loss.item() * len(batch_starts)
    return total / num_windows


def main():
    parser = argparse.ArgumentParser(description="Per-source validation loss.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--windows", type=int, default=160, help="windows per source")
    args = parser.parse_args()

    model, tokenizer, step = load_model(args.run)
    run_config = json.loads((PROJECT_ROOT / "runs" / args.run / "config.json").read_text())
    data_dir = PROJECT_ROOT / run_config["train"]["data_dir"]
    meta = read_meta(data_dir)
    tokens = open_tokens(data_dir / meta["validation"]["file"])
    print(f"run '{args.run}' at step {step:,}, {args.windows} windows of {model.config.context_length} tokens per source\n")
    print(f"{'source':<12} {'val loss':>9} {'perplexity':>11} {'bits/char':>10}")
    for name, source_meta in meta["sources"].items():
        begin, end = source_meta["val"]
        loss = source_loss(model, tokens, begin, end, args.windows)
        # Bits per character: loss is nats per TOKEN; divide by ln 2 for bits
        # and by characters per token. Unlike loss per token, this compares
        # fairly across tokenizers (a bigger vocab packs more characters into
        # each token, which raises loss per token without the model being worse).
        bits_per_char = loss / math.log(2) / source_meta["characters_per_token"]
        print(f"{name:<12} {loss:>9.4f} {math.exp(loss):>11.1f} {bits_per_char:>10.3f}")


if __name__ == "__main__":
    main()
