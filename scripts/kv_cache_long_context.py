"""
Milestone 9: KV cache memory and decode speed at long context, MHA vs GQA vs MLA.

Usage:
    python scripts/kv_cache_long_context.py              # ~1-2 min, needs ~3 GB of GPU memory
    python scripts/kv_cache_long_context.py --context 16384

Milestone 6's kv_cache_size.py COMPUTED cache sizes. Now there is a real
cache, so this script MEASURES them: it builds models the size of
m85_general (d768, 12 layers, 12 heads, 32k vocab) with a long context,
fills a real KVCache with `--context` tokens, and reads how much GPU memory
the cache took (torch.cuda.memory_allocated before and after). It also
measures how much GPU work one decode step needs at 4K and 32K tokens.

The weights are random. That's fine: how much memory a cache takes, and how
long a step takes, don't depend on what the weights are. (Our trained models
only saw 1024-token contexts, so they couldn't USE 32k tokens anyway.)

The prompt is prefilled in chunks of 512 tokens ("chunked prefill"). One
32k-token pass would need a 32k x 32k score matrix per head for MLA's
absorbed attention, and logits for all 32k positions; chunks keep that small.
Each chunk exercises the cache's offset mask (kv_cache.py, attention.py).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402

M85_SIZE = dict(vocab_size=32768, d_model=768, n_layer=12, n_head=12,
                position="rope", norm="rmsnorm", mlp="swiglu", tie_weights=True)
VARIANTS = {
    "MHA": dict(qk_norm=True),                                       # what m85_general uses
    "GQA-4": dict(qk_norm=True, n_kv_head=4),                        # Llama-style, 3 heads share each K/V
    "MLA": dict(attention="mla", mla_kv_rank=128, mla_rope_dim=32),  # DeepSeek, latent 128 + RoPE key 32
}
PREFILL_CHUNK = 512


def gpu_busy_ms(function, repeats=5):
    """
    Milliseconds the GPU spends RUNNING kernels per call, from the profiler.

    Wall-clock time can't compare the variants here: at batch 1 each decode
    step spends ~13 ms in Python and kernel launches (docs/09 §6), more than
    the GPU work itself. The profiler adds up the time each kernel actually
    ran, which is the work a faster runtime (CUDA graphs, a C++ server)
    would be left with.
    """
    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
        for _ in range(repeats):
            function()
        torch.cuda.synchronize()
    kernel_microseconds = sum(event.self_device_time_total for event in profiler.key_averages())
    return kernel_microseconds / repeats / 1000


@torch.no_grad()
def measure(name, overrides, context, checkpoints):
    model = GPT(ModelConfig(**M85_SIZE, **overrides, context_length=context)).cuda().eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, context), device="cuda")
    cache = model.new_cache()
    step_ms = {}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        # Autocast keeps a bf16 copy of every weight once it has been used
        # (220 MB here). Make those copies BEFORE the "before" reading, or
        # they would be counted as cache.
        model(tokens[:, :16])
        torch.cuda.synchronize()
        memory_before = torch.cuda.memory_allocated()
        # The first forward_cached call allocates every layer's buffers, for
        # all `context` tokens, so the cache's full size shows right after it.
        model.forward_cached(tokens[:, :PREFILL_CHUNK], cache)
        torch.cuda.synchronize()
        cache_memory = torch.cuda.memory_allocated() - memory_before

        position = PREFILL_CHUNK
        for checkpoint in checkpoints:
            while position < checkpoint - 16:
                size = min(PREFILL_CHUNK, checkpoint - 16 - position)
                model.forward_cached(tokens[:, position:position + size], cache)
                position += size

            def one_decode_step():
                nonlocal position
                model.forward_cached(tokens[:, position:position + 1], cache)
                position += 1
            one_decode_step()   # warm-up for this shape
            step_ms[checkpoint] = gpu_busy_ms(one_decode_step)

    assert cache.allocated_bytes() == model.kv_cache_bytes(seq_len=context), "allocated != formula"
    result = dict(name=name, per_layer=model.kv_cache_numbers_per_token() // model.config.n_layer,
                  per_token_bytes=model.kv_cache_bytes(seq_len=1), cache_memory=cache_memory,
                  formula=model.kv_cache_bytes(seq_len=context), step_ms=step_ms,
                  weights=sum(p.numel() for p in model.parameters()) * 4)
    del model, cache
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description="Measured KV cache memory and decode speed at long context.")
    parser.add_argument("--context", type=int, default=32768)
    args = parser.parse_args()
    checkpoints = [length for length in (4096, 32768) if length <= args.context]
    if args.context not in checkpoints:
        checkpoints.append(args.context)

    torch.manual_seed(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(f"m85_general-sized models (110M, 12 layers), random weights, one sequence of {args.context:,} tokens, bf16\n")

    results = [measure(name, overrides, args.context, checkpoints) for name, overrides in VARIANTS.items()]

    mha_bytes = results[0]["cache_memory"]
    print(f"{'variant':<7} {'numbers/token/layer':>20} {'per token':>10} {'cache, measured':>16} {'formula':>9} {'vs MHA':>7}"
          + "".join(f"{f'GPU ms/step @{c // 1024}K':>17}" for c in checkpoints))
    for result in results:
        print(f"{result['name']:<7} {result['per_layer']:>20} {result['per_token_bytes'] / 1e3:>7.1f} KB "
              f"{result['cache_memory'] / 1e6:>13.0f} MB {result['formula'] / 1e6:>6.0f} MB {mha_bytes / result['cache_memory']:>6.1f}x"
              + "".join(f"{result['step_ms'][c]:>17.2f}" for c in checkpoints))

    # How many such sequences fit next to the weights? Use the memory that was
    # free when the script started, minus the bf16 weights and a 1 GB margin
    # for activations. A server's capacity is exactly this number.
    print(f"\nSequences of {args.context:,} tokens that fit in this GPU's free memory "
          f"({free_bytes / 1e9:.1f} of {total_bytes / 1e9:.1f} GB, minus weights and a 1 GB margin):")
    for result in results:
        available = free_bytes - result["weights"] // 2 - 1e9
        print(f"  {result['name']:<6} {int(available // result['cache_memory']):>4}")
    print("\nformula = n_layer x numbers/token/layer x tokens x 2 bytes (bf16).")
    print("GPU ms/step = time the GPU spends running kernels in one decode step (profiler), not wall-clock time.")


if __name__ == "__main__":
    main()
