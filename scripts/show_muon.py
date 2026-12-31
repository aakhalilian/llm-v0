"""
Show what Muon does to one real gradient.

Usage:
    python scripts/show_muon.py                                   # m4_modern_clean, layer 4 MLP up-projection
    python scripts/show_muon.py --run m4_big_clean --parameter blocks.6.attention.output_projection.weight

Loads a trained checkpoint, computes the gradient of the loss on a few
validation sequences, and takes one weight matrix's gradient G. Then it
compares the singular values (the "sizes" of its directions) of:
    G                 what plain SGD would step along
    sign(G)           what Adam's update looks like on its first step
                      (m / sqrt(v) = g / |g|); a rough stand-in for Adam
    NewtonSchulz(G)   what Muon steps along

and how many directions it takes to hold 90% of each update's energy
(sum of squared singular values). Runs on the CPU, so it can run while
the GPU trains. Saves a plot to plots/m5_singular_values.png.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from llm.config import ModelConfig, config_from_dict  # noqa: E402
from llm.data import BatchLoader, read_meta  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.muon import newton_schulz_orthogonalize  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def directions_for_energy(singular_values, fraction=0.9):
    """How many of the largest directions hold `fraction` of sum(s^2)."""
    energy = singular_values.pow(2)
    cumulative = energy.cumsum(0) / energy.sum()
    return int((cumulative < fraction).sum().item()) + 1


def main():
    parser = argparse.ArgumentParser(description="Singular values of a gradient before and after Muon.")
    parser.add_argument("--run", default="m4_modern_clean")
    parser.add_argument("--parameter", default="blocks.4.mlp.up_projection.weight")
    parser.add_argument("--sequences", type=int, default=8)
    parser.add_argument("--out", default="plots/m5_singular_values.png")
    args = parser.parse_args()

    checkpoint = torch.load(PROJECT_ROOT / "runs" / args.run / "model.pt", map_location="cpu")
    model = GPT(config_from_dict(ModelConfig, checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    train_config = checkpoint["train_config"]

    data_dir = PROJECT_ROOT / train_config["data_dir"]
    meta = read_meta(data_dir)
    loader = BatchLoader(data_dir / meta["validation"]["file"], args.sequences,
                         model.config.context_length, device="cpu")
    x, y = next(iter(loader.fixed_batches(1)))
    # On the CPU the loader returns slices of one array (no copy to a GPU),
    # which are not contiguous in memory; the model's .view() needs contiguous.
    x, y = x.contiguous(), y.contiguous()

    _, loss = model(x, y)
    loss.backward()
    gradient = dict(model.named_parameters())[args.parameter].grad
    print(f"run {args.run}, loss on {args.sequences} val sequences: {loss.item():.3f}")
    print(f"parameter {args.parameter}, shape {tuple(gradient.shape)}\n")

    candidates = {
        "gradient G (SGD)": gradient,
        "sign(G) (~Adam)": gradient.sign(),
        "Newton-Schulz(G) (Muon)": newton_schulz_orthogonalize(gradient).float(),
    }
    print(f"{'update':<26} {'largest/median s':>17} {'dirs for 90%':>13} {'of':>5}")
    print("-" * 64)
    spectra = {}
    for name, matrix in candidates.items():
        singular_values = torch.linalg.svdvals(matrix)
        spectra[name] = singular_values / singular_values.max()
        ratio = (singular_values.max() / singular_values.median()).item()
        print(f"{name:<26} {ratio:>17.1f} {directions_for_energy(singular_values):>13} {len(singular_values):>5}")

    # Plot: each spectrum normalized so its largest singular value is 1.
    figure, axis = plt.subplots(figsize=(8, 4.5))
    colors = ["#257de0", "#f47230", "#00b894"]
    for (name, values), color in zip(spectra.items(), colors):
        axis.plot(range(1, len(values) + 1), values.numpy(), label=name, color=color, linewidth=2)
    axis.set_yscale("log")
    axis.set_xlabel("direction (singular value index, largest first)")
    axis.set_ylabel("singular value / largest")
    axis.set_title(f"One real gradient, {args.parameter} ({args.run})", loc="left", fontsize=11)
    axis.grid(True, color="#e6e6e6")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.tight_layout()
    out_path = PROJECT_ROOT / args.out
    figure.savefig(out_path, dpi=130)
    print(f"\nsaved {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
