"""
Look inside the prepared token files and the batches the model will see.

Usage:
    python scripts/inspect_data.py
    python scripts/inspect_data.py --batch-size 32 --context-length 512

Shows:
  1. what's in meta.json (stories, tokens, compression)
  2. the first validation story, decoded straight from val.bin
  3. one training batch, with x and y lined up so you can see the shift-by-one
  4. how fast the loader is, compared to how fast the GPU will consume tokens
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from llm.data import BatchLoader, open_tokens, read_meta  # noqa: E402
from llm.tinystories import PROJECT_ROOT  # noqa: E402
from llm.tokenizer import Tokenizer, describe_token_bytes  # noqa: E402

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "tinystories_bpe4096"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Inspect prepared token files.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-length", type=int, default=256)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    meta = read_meta(data_dir)
    tokenizer = Tokenizer.load(PROJECT_ROOT / meta["tokenizer"])

    # 1. Overview ------------------------------------------------------------
    print("1. Dataset\n")
    for split in ("train", "validation"):
        info = meta[split]
        size_mb = (data_dir / info["file"]).stat().st_size / 1e6
        print(f"  {split:<10} {info['stories']:>10,} stories  {info['tokens']:>12,} tokens  "
              f"{info['tokens'] / info['stories']:>5.0f} tokens/story  "
              f"{info['characters'] / info['tokens']:.2f} chars/token  {size_mb:>6.0f} MB")

    # 2. First validation story, decoded from the raw token file -------------
    val_tokens = open_tokens(data_dir / meta["validation"]["file"])
    first_eot = int(np.argmax(val_tokens == meta["eot_id"]))
    print(f"\n2. First validation story: tokens 0..{first_eot - 1}, then EOT (id {meta['eot_id']}) at {first_eot}\n")
    print("  " + tokenizer.decode(val_tokens[:first_eot].tolist()).replace("\n", "\n  "))

    # 3. One batch, x and y side by side --------------------------------------
    loader = BatchLoader(data_dir / meta["train"]["file"], args.batch_size, args.context_length, device="cpu", seed=0)
    x, y = loader.next_batch()
    print(f"\n3. One training batch: x and y are both {tuple(x.shape)} (batch_size, context_length)")
    print("   Row 0, first 12 positions. At each position the model reads x[0..t] and must predict y[t]:\n")
    print(f"   {'t':>3}  {'x[t] (input)':<20} {'y[t] (target)':<20}")
    for t in range(12):
        x_text = describe_token_bytes(tokenizer.token_bytes(int(x[0, t])))
        y_text = describe_token_bytes(tokenizer.token_bytes(int(y[0, t])))
        print(f"   {t:>3}  {x_text:<20} {y_text:<20}")
    print(f"\n   One batch = {loader.tokens_per_batch:,} next-token predictions.")

    # 4. Loader speed -----------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = BatchLoader(data_dir / meta["train"]["file"], args.batch_size, args.context_length, device=device)
    loader.next_batch()  # warm-up (first touches of the file, CUDA init)
    num_batches = 200
    start = time.perf_counter()
    for _ in range(num_batches):
        x, y = loader.next_batch()
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    tokens_per_sec = num_batches * loader.tokens_per_batch / seconds
    print(f"\n4. Loader speed ({device}): {num_batches / seconds:,.0f} batches/s = {tokens_per_sec / 1e6:.1f}M tokens/s")
    print("   Training will consume roughly 0.05-0.1M tokens/s (milestone 0 estimate),")
    print(f"   so the loader is ~{tokens_per_sec / 85_000:,.0f}x faster than needed. It won't be the bottleneck.")

    # Bonus: how long one pass over the training data takes at that rate.
    train_tokens = meta["train"]["tokens"]
    print(f"\n   One epoch = {train_tokens / 1e6:,.0f}M tokens "
          f"= {train_tokens / loader.tokens_per_batch:,.0f} steps at this batch size "
          f"= ~{train_tokens / 85_000 / 3600:.1f} h at 85k tokens/s")


if __name__ == "__main__":
    main()
