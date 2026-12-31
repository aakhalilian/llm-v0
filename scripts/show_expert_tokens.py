"""
Which tokens does each routed expert receive? (Milestone 7)

Runs a trained MoE checkpoint over validation text, records which experts the
router picks for every token in one MoE layer, and prints, per expert, the
tokens it gets most often *relative to how common they are*. If the experts
specialize, you'll see themes (punctuation, names, verbs, ...).

Usage:
    python scripts/show_expert_tokens.py --run m7_moe
    python scripts/show_expert_tokens.py --run m7_moe --layer 3 --experts 10
    python scripts/show_expert_tokens.py --run m7_moe_none     # unbalanced: starved experts

How to read the output: "lift" = how much more often this token goes to this
expert than if routing ignored the token. Every token picks k of E experts, so
a token that ignored identity would reach each expert with probability k/E.
lift 5.0 = this expert gets the token five times more often than that. The
maximum is E/k (5.0 for 6 of 30): the token goes to this expert every time.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm.moe import moe_layers  # noqa: E402
from sample import load_model   # noqa: E402


def record_routing(model, layer, token_batches):
    """Run the model and return a list of (token id, chosen experts) pairs for one MoE layer."""
    moe = moe_layers(model)[layer]
    original_route = moe.route
    captured = []

    def recording_route(x):
        chosen_experts, gates, affinities = original_route(x)
        captured.append(chosen_experts.cpu())
        return chosen_experts, gates, affinities

    moe.route = recording_route   # temporary wrapper; restored below
    try:
        with torch.no_grad():
            for batch in token_batches:
                model(batch)
    finally:
        moe.route = original_route
    return torch.cat(captured)    # (N, k)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Show which tokens each MoE expert receives.")
    parser.add_argument("--run", default="m7_moe")
    parser.add_argument("--layer", type=int, default=0, help="MoE layer index (0 = first MoE layer)")
    parser.add_argument("--experts", type=int, default=8, help="how many experts to print")
    parser.add_argument("--tokens", type=int, default=200_000, help="how many tokens to route")
    parser.add_argument("--split", default="val", choices=["val", "train"], help="which data file to read")
    parser.add_argument("--min-count", type=int, default=50, help="ignore tokens rarer than this")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, tokenizer, _ = load_model(args.run, device=args.device)
    config = model.config
    if config.mlp != "moe":
        raise SystemExit(f"{args.run} is not an MoE run (mlp={config.mlp})")

    data_dir = PROJECT_ROOT / "data" / "tinystories_clean_bpe4096"
    all_tokens = np.memmap(data_dir / f"{args.split}.bin", dtype=np.uint16, mode="r")
    block = config.context_length
    n_blocks = args.tokens // block
    tokens = torch.from_numpy(all_tokens[: n_blocks * block].astype(np.int64)).view(n_blocks, block)
    batches = [tokens[i:i + 16].to(args.device) for i in range(0, n_blocks, 16)]

    chosen = record_routing(model, args.layer, batches)      # (N, k)
    token_ids = tokens.reshape(-1)                            # same order as the router saw them
    n_experts, top_k = config.moe_routed_experts, config.moe_top_k

    token_count = Counter(token_ids.tolist())
    pairs_per_expert = [Counter() for _ in range(n_experts)]
    for token_id, experts in zip(token_ids.tolist(), chosen.tolist()):
        for expert in experts:
            pairs_per_expert[expert][token_id] += 1

    def show(token_id):
        return repr(tokenizer.decode([token_id]))

    share = np.array([sum(c.values()) for c in pairs_per_expert], dtype=float)
    share = share / share.sum() * n_experts                   # 1.0 = fair share
    print(f"{args.run}, MoE layer {args.layer}: {len(token_ids):,} tokens, each to {top_k} of {n_experts} experts")
    print(f"load per expert (1.00 = fair): min {share.min():.2f}, max {share.max():.2f}\n")

    baseline = top_k / n_experts       # chance a token reaches a given expert if identity didn't matter
    for expert in np.argsort(-share)[: args.experts]:
        lifts = []
        for token_id, count in pairs_per_expert[expert].items():
            if token_count[token_id] >= args.min_count:
                lift = count / token_count[token_id] / baseline
                # Rank by lift (rounded, so ties at the maximum count as equal), then by how common the token is.
                lifts.append((round(lift, 1), token_count[token_id], token_id))
        lifts.sort(reverse=True)
        top = ", ".join(f"{show(t)} {lift:.1f}" for lift, _, t in lifts[:8])
        print(f"expert {expert:2d} (load {share[expert]:.2f}): {top}")


if __name__ == "__main__":
    main()
