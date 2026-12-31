"""
How large do the attention logits (pre-softmax scores) get in trained models?

Usage:
    python scripts/show_attention_logits.py --runs m5_muon m6_mha_noqknorm m6_mla_r96

Why look: QK-norm (milestone 4) caps the size of q·k, so softmax can't
collapse into a near-one-hot "spike". MLA can't use QK-norm (the full keys
never exist at inference), and Moonshot reported that training MLA with Muon
at scale let logits grow until training became unstable; their fix was
"QK-clip" (Kimi K2, 2025). This script measures, per layer, the largest
score q·k / sqrt(d) over 8 validation sequences, to see whether our MLA
models drift that way at this scale.

A logit of 10 vs 0 already gives a softmax weight of e^10 ≈ 22,000 : 1, so
values in the tens mean attention is nearly one-hot.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.attention import CausalSelfAttention  # noqa: E402
from llm.config import ModelConfig, config_from_dict  # noqa: E402
from llm.mla import MultiHeadLatentAttention  # noqa: E402
from llm.model import GPT  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_run(run_name, device):
    checkpoint = torch.load(PROJECT_ROOT / "runs" / run_name / "model.pt", map_location=device)
    model = GPT(config_from_dict(ModelConfig, checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def attention_scores(attention, x):
    """Pre-softmax scores (B, H, T, T) for one attention layer, the same way its forward computes them."""
    if isinstance(attention, MultiHeadLatentAttention):
        batch, seq_len, _ = x.shape
        q_content, q_rope = attention.queries(x)
        latent, rope_key = attention.compress(x)
        k_content = attention.key_up(latent).view(batch, seq_len, attention.n_head, attention.head_dim).transpose(1, 2)
        q = torch.cat([q_content, q_rope], dim=-1)
        k = torch.cat([k_content, rope_key.expand(-1, attention.n_head, -1, -1)], dim=-1)
    elif isinstance(attention, CausalSelfAttention):
        q, k, _ = attention._keys_and_values(x)
        k = k.repeat_interleave(attention.n_head // attention.n_kv_head, dim=1)
    else:
        raise TypeError(type(attention))
    scores = (q.float() @ k.float().transpose(-2, -1)) / q.size(-1) ** 0.5
    seq_len = scores.size(-1)
    future = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).triu(diagonal=1)
    return scores.masked_fill(future, float("nan"))  # NaN = masked, ignored below


@torch.no_grad()
def max_logits_per_layer(model, tokens):
    h = model.token_embedding(tokens)
    maxima = []
    for block in model.blocks:
        scores = attention_scores(block.attention, block.attention_norm(h))
        maxima.append(torch.nan_to_num(scores, nan=float("-inf")).max().item())
        h = block(h)
    return maxima


def main():
    parser = argparse.ArgumentParser(description="Largest attention logit per layer in trained runs.")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--data-dir", default="data/tinystories_clean_bpe4096")
    parser.add_argument("--sequences", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.device_count() > 0 else "cpu")
    args = parser.parse_args()

    device = args.device
    val = np.memmap(PROJECT_ROOT / args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    # Fixed, evenly spaced validation windows, so every run sees the same text.
    seq_len = 512
    starts = np.linspace(0, len(val) - seq_len - 1, args.sequences).astype(np.int64)
    tokens = torch.from_numpy(np.stack([val[s : s + seq_len].astype(np.int64) for s in starts])).to(device)

    print(f"largest pre-softmax attention logit per layer, {args.sequences} val sequences of {seq_len} tokens\n")
    for run_name in args.runs:
        model = load_run(run_name, device)
        maxima = max_logits_per_layer(model, tokens)
        layers = " ".join(f"{value:6.1f}" for value in maxima)
        print(f"{run_name:<18} max {max(maxima):6.1f}   per layer: {layers}")


if __name__ == "__main__":
    main()
