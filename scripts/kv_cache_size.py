"""
How big is the KV cache for each attention variant? Measured, then extrapolated.

Usage:
    python scripts/kv_cache_size.py

For each variant this builds the model (random weights: cache SIZE doesn't
depend on what the weights are), runs one real 512-token sequence through it
in bf16, and collects exactly the tensors a KV cache would hold for every
layer: keys and values for MHA/GQA/MQA, latents and shared RoPE keys for MLA.
It sums their actual bytes and checks them against the formula

    bytes = n_layer * (numbers per token per layer) * tokens * 2 bytes (bf16)

then uses the formula for longer contexts. Our models were trained with a
512-token context, so the long-context columns are "what it would cost",
not something these models can do. DeepSeek-V3's row uses the sizes from its
published config, to show why MLA matters at frontier scale.

Runs on the CPU (it's tiny), so it doesn't disturb a training run on the GPU.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402

MODERN = dict(position="rope", norm="rmsnorm", mlp="swiglu", tie_weights=True)
VARIANTS = {
    "MHA": dict(qk_norm=True),
    "GQA-2": dict(qk_norm=True, n_kv_head=2),
    "MQA": dict(qk_norm=True, n_kv_head=1),
    "MLA r224": dict(attention="mla", mla_kv_rank=224),
    "MLA r96": dict(attention="mla", mla_kv_rank=96),
}
SIZES = {
    "small (d384, 8 layers, 6 heads)": dict(),
    "big (d512, 12 layers, 8 heads)": dict(d_model=512, n_layer=12, n_head=8),
}
CONTEXTS = [512, 32_768, 131_072]


@torch.no_grad()
def measured_cache_bytes(model, seq_len):
    """Run one sequence through the model and add up the bytes of every layer's cache tensors."""
    tokens = torch.randint(0, model.config.vocab_size, (1, seq_len))
    h = model.token_embedding(tokens)
    total_bytes = 0
    for block in model.blocks:
        # The attention layer sees the normalized residual stream, as in Block.forward.
        for tensor in block.attention.cache_entries(block.attention_norm(h)):
            total_bytes += tensor.numel() * tensor.element_size()
        h = block(h)
    return total_bytes


def format_bytes(count):
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if count >= size:
            return f"{count / size:.1f} {unit}"
    return f"{count} B"


def main():
    torch.manual_seed(0)
    for size_name, size in SIZES.items():
        print(f"\n{size_name}")
        header = f"{'variant':<10} {'params':>8} {'per token/layer':>16} {'per token':>10} {'512 tok measured':>17}"
        header += "".join(f"{f'{n // 1024}K tok' if n >= 1024 else f'{n} tok':>10}" for n in CONTEXTS)
        header += f"{'vs MHA':>8}"
        print(header)
        print("-" * len(header))
        mha_numbers = None
        for name, overrides in VARIANTS.items():
            model = GPT(ModelConfig(**MODERN, **size, **overrides)).to(torch.bfloat16).eval()
            per_layer = model.kv_cache_numbers_per_token() // model.config.n_layer
            mha_numbers = mha_numbers or per_layer
            measured = measured_cache_bytes(model, 512)
            formula = model.kv_cache_bytes(512)
            assert measured == formula, f"{name}: measured {measured} != formula {formula}"
            row = (f"{name:<10} {model.count_parameters()['total'] / 1e6:>7.2f}M {per_layer:>16} "
                   f"{format_bytes(model.kv_cache_bytes(1)):>10} {format_bytes(measured):>17}")
            row += "".join(f"{format_bytes(model.kv_cache_bytes(n)):>10}" for n in CONTEXTS)
            row += f"{mha_numbers / per_layer:>7.1f}x"
            print(row)

    # DeepSeek-V3 (config.json of the released model): 61 layers, 128 heads,
    # content head dim 128, kv_lora_rank 512, qk_rope_head_dim 64.
    layers, heads, head_dim, latent, rope = 61, 128, 128, 512, 64
    mla_per_token = layers * (latent + rope) * 2
    mha_per_token = layers * 2 * heads * head_dim * 2
    print("\nDeepSeek-V3 (formula only, from its published config)")
    print(f"  MLA (512 + 64 per layer):            {format_bytes(mla_per_token)} per token, "
          f"{format_bytes(mla_per_token * 131_072)} for one 128K-token sequence")
    print(f"  same model with standard MHA:        {format_bytes(mha_per_token)} per token, "
          f"{format_bytes(mha_per_token * 131_072)} for one 128K-token sequence "
          f"({mha_per_token / mla_per_token:.0f}x more)")
    print("\nAll 512-token sizes were measured from real cache tensors and match the formula exactly.")


if __name__ == "__main__":
    main()
