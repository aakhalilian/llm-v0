"""
Milestone 9: how fast does the model generate, with and without the KV cache?

Usage:
    python scripts/benchmark_generation.py --run m85_general       # ~1 min

Four measurements, each after a warm-up (the first CUDA calls are slow while
kernels load, and would distort a short timing):

  1. The cost of ONE new token when the sequence is already T tokens long,
     at batch 1 and batch 16. Without a cache the model re-reads all T
     tokens, so the cost grows with T. With a cache it processes 1 token and
     reads the T stored keys/values.
  2. End to end: generating 1000 tokens from a short prompt, batch 1.
  3. Batch size: B sequences at once, with the cache. Decode reads every
     weight once per step whatever B is, so extra sequences ride along almost
     for free until the GPU's compute becomes the limit.
  4. Prefill: how fast the prompt itself is processed (all tokens in parallel).

What we found (docs/09 §6): at batch 1 a decode step takes ~13 ms but the GPU
is busy for only ~3 ms of it. The rest is Python and the CPU queueing ~730
small GPU kernels per step. That overhead is the same with or without the
cache, which is why the cache barely helps at batch 1 here, and helps 20x at
batch 16 and T = 1000, where the GPU has real work to do.

Every timing calls torch.cuda.synchronize() before reading the clock: the CPU
only QUEUES work for the GPU, so without it we'd time the queueing.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from llm.sampling import generate  # noqa: E402
from sample import load_model  # noqa: E402

RTX_3060_BANDWIDTH = 360e9   # bytes/s, NVIDIA's spec for the 12 GB desktop card


def timed(function):
    """Run function() once and return (result, seconds), waiting for the GPU at both ends."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def random_prompt(model, batch, length):
    return torch.randint(0, model.config.vocab_size, (batch, length), device="cuda")


@torch.no_grad()
def one_token_cost_ms(model, sequence_length, use_cache, repeats=20, batch=1):
    """Milliseconds to produce the next token (for each of `batch` sequences) at length sequence_length."""
    tokens = random_prompt(model, batch, sequence_length + repeats)
    if use_cache:
        cache = model.new_cache()
        model.forward_cached(tokens[:, :sequence_length], cache)        # prefill (not timed)
        steps = [lambda i=i: model.forward_cached(tokens[:, sequence_length + i:sequence_length + i + 1], cache)
                 for i in range(repeats)]
    else:
        steps = [lambda i=i: model(tokens[:, :sequence_length + i + 1]) for i in range(repeats)]
    _, seconds = timed(lambda: [step() for step in steps])
    return 1000 * seconds / repeats


def tokens_per_second(model, batch, new_tokens, use_cache, prompt_length=16):
    prompt = random_prompt(model, batch, prompt_length)
    _, seconds = timed(lambda: generate(model, prompt, new_tokens, temperature=1.0, use_cache=use_cache))
    return batch * new_tokens / seconds


def main():
    parser = argparse.ArgumentParser(description="Generation speed with and without the KV cache.")
    parser.add_argument("--run", default="m85_general")
    args = parser.parse_args()

    torch.manual_seed(0)
    model, _, _ = load_model(args.run)
    config = model.config
    params = model.count_parameters()["total"]
    print(f"run '{args.run}': {params / 1e6:.1f}M parameters, context {config.context_length}, "
          f"{config.attention} attention, bf16 autocast\n")

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        # Warm-up: load kernels for every shape family we're about to time.
        generate(model, random_prompt(model, 1, 16), 32, use_cache=True)
        generate(model, random_prompt(model, 1, 16), 8, use_cache=False)
        one_token_cost_ms(model, config.context_length - 64, use_cache=False, repeats=4)
        one_token_cost_ms(model, config.context_length - 64, use_cache=False, repeats=2, batch=16)

        # --- 1. cost of one token at sequence length T --------------------
        print("1. Cost of ONE decode step when the sequences are already T tokens long")
        print(f"   {'':>6} {'---------- batch 1 ----------':>30} {'---------- batch 16 ---------':>30}")
        print(f"   {'T':>6} " + f"{'no cache':>10} {'cache':>9} {'speed-up':>9} " * 2)
        lengths = [16, 128, 512, config.context_length - 24]
        for length in lengths:
            row = f"   {length:>6} "
            for batch, repeats in ((1, 20), (16, 5)):
                without = one_token_cost_ms(model, length, use_cache=False, repeats=repeats, batch=batch)
                with_cache = one_token_cost_ms(model, length, use_cache=True, repeats=repeats, batch=batch)
                row += f"{without:>8.1f}ms {with_cache:>7.1f}ms {without / with_cache:>8.1f}x "
            print(row)

        # --- 2. end to end ---------------------------------------------------
        new_tokens = config.context_length - 24
        print(f"\n2. Generating {new_tokens} tokens from a 16-token prompt (batch 1)")
        without = tokens_per_second(model, 1, new_tokens, use_cache=False)
        with_cache = tokens_per_second(model, 1, new_tokens, use_cache=True)
        print(f"   no cache: {without:>6.0f} tokens/s")
        print(f"   cache:    {with_cache:>6.0f} tokens/s   ({with_cache / without:.1f}x)")

        # --- 3. batch size ---------------------------------------------------
        print("\n3. Batch size, with the cache (256 new tokens per sequence)")
        print(f"   {'batch':>6} {'tokens/s':>9} {'per sequence':>13} {'cache memory':>13}")
        for batch in [1, 4, 16, 64]:
            speed = tokens_per_second(model, batch, 256, use_cache=True)
            cache_mb = model.kv_cache_bytes(seq_len=config.context_length, batch_size=batch) / 1e6
            print(f"   {batch:>6} {speed:>9.0f} {speed / batch:>13.0f} {cache_mb:>10.0f} MB")

        # --- 4. prefill ------------------------------------------------------
        prompt = random_prompt(model, 1, config.context_length)
        _, seconds = timed(lambda: model.forward_cached(prompt, model.new_cache()))
        print(f"\n4. Prefill of a {config.context_length}-token prompt: {1000 * seconds:.0f} ms = "
              f"{config.context_length / seconds:,.0f} tokens/s (all positions in parallel)")

    # The memory-bandwidth limit: a decode step must read every weight once.
    # We are far below it because of per-step CPU overhead (see the docstring).
    weight_bytes_bf16 = params * 2
    print(f"\nReading {weight_bytes_bf16 / 1e6:.0f} MB of bf16 weights per step at {RTX_3060_BANDWIDTH / 1e9:.0f} GB/s "
          f"would allow ~{RTX_3060_BANDWIDTH / weight_bytes_bf16:,.0f} tokens/s at batch 1; "
          f"CPU overhead per step keeps us far below that.")


if __name__ == "__main__":
    main()
