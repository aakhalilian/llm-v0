"""
Expert usage over training, from runs/<name>/expert_load.csv (MoE runs only).

Usage:
    python scripts/plot_expert_usage.py --runs m7_moe_none m7_moe_aux m7_moe --layer 3

Writes two figures:
  plots/m7_expert_balance.png   how lopsided the routing is over training: the
                                busiest expert's share divided by a fair share
                                (1 = perfectly balanced), averaged over the MoE layers
  plots/m7_expert_usage.png     one heatmap per run for one layer: every
                                expert's share over training, as a multiple of
                                a fair share. Blue = under-used, grey = fair,
                                red = over-used. Experts sorted by average use.

Each expert_load.csv row is one MoE layer over one evaluation interval
(250 steps): the fraction of routed (token, expert) pairs each expert got.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERIES_COLORS = ["#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17", "#f2a600", "#ec4647"]
TEXT_COLOR = "#666666"
# Diverging: blue (below a fair share) - grey (fair) - red (above).
DIVERGING = LinearSegmentedColormap.from_list("under_fair_over", ["#257de0", "#efefef", "#ec4647"])


def read_expert_load(run_name):
    """Returns (tokens in millions per row-step, {layer: (steps, shares array (steps, experts))})."""
    run_dir = PROJECT_ROOT / "runs" / run_name
    train_config = json.loads((run_dir / "config.json").read_text())["train"]
    model_config = json.loads((run_dir / "config.json").read_text())["model"]
    tokens_per_step = train_config["batch_size"] * model_config["context_length"]
    by_layer = {}
    with open(run_dir / "expert_load.csv", newline="") as file:
        for row in csv.DictReader(file):
            shares = [float(value) for key, value in row.items() if key.startswith("expert_")]
            steps, rows = by_layer.setdefault(int(row["layer"]), ([], []))
            steps.append(int(row["step"]))
            rows.append(shares)
    layers = {layer: (np.array(steps) * tokens_per_step / 1e6, np.array(rows)) for layer, (steps, rows) in by_layer.items()}
    return layers


def place_end_labels(axis, end_labels):
    """Write each line's name just right of its last point, nudging labels
    upward so lines that finish close together (e.g. 1.01x and 1.06x) don't
    overprint each other."""
    y_low, y_high = axis.get_ylim()
    x_low, x_high = axis.get_xlim()
    min_gap = 0.045 * (y_high - y_low)       # about one line of 9pt text
    x_offset = 0.015 * (x_high - x_low)
    previous_y = None
    for value, text, x in sorted(end_labels):  # bottom label first
        y = value if previous_y is None else max(value, previous_y + min_gap)
        axis.text(x + x_offset, y, text, va="center", fontsize=9, color=TEXT_COLOR, clip_on=False)
        previous_y = y


def plot_balance(runs, out_path):
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.axhline(1.0, color="#999999", linewidth=1.5)
    end_labels = []   # (final value, text, x) - placed after all lines are drawn
    for run_name, color in zip(runs, SERIES_COLORS):
        layers = read_expert_load(run_name)
        tokens = next(iter(layers.values()))[0]
        # Busiest expert / fair share, per layer, then averaged over layers.
        busiest = np.mean([shares.max(axis=1) * shares.shape[1] for _, shares in layers.values()], axis=0)
        axis.plot(tokens, busiest, color=color, linewidth=2, label=run_name)
        end_labels.append((busiest[-1], f"{run_name}  {busiest[-1]:.2f}x", tokens[-1]))
        print(f"{run_name:<18} busiest expert / fair share: first interval {busiest[0]:.2f}x, last {busiest[-1]:.2f}x")
    place_end_labels(axis, end_labels)
    axis.set_xlabel("tokens seen (millions)", color=TEXT_COLOR)
    axis.set_ylabel("busiest expert's share ÷ fair share", color=TEXT_COLOR)
    axis.set_title("Routing balance, averaged over the MoE layers (1 = perfectly even)", loc="left", fontsize=11)
    axis.set_ylim(bottom=0.9)
    axis.grid(True, color="#e6e6e6")
    axis.spines[["top", "right"]].set_visible(False)
    # Every line is named at its right end, so no legend box is needed.
    figure.subplots_adjust(right=0.8)
    figure.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"saved {out_path.relative_to(PROJECT_ROOT)}")


def plot_heatmaps(runs, layer, out_path):
    figure, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    image = None
    for axis, run_name in zip(axes, runs):
        tokens, shares = read_expert_load(run_name)[layer]
        num_experts = shares.shape[1]
        relative = shares * num_experts                       # 1 = fair share
        order = np.argsort(-relative.mean(axis=0))            # busiest experts on top
        # log2 so that 1/4x and 4x sit equally far from fair; clipped at those.
        values = np.log2(np.clip(relative[:, order].T, 0.25, 4.0))
        image = axis.imshow(values, aspect="auto", cmap=DIVERGING, vmin=-2, vmax=2, interpolation="nearest",
                            extent=[tokens[0], tokens[-1], num_experts - 0.5, -0.5])
        axis.set_title(run_name, loc="left", fontsize=10)
        axis.set_xlabel("tokens seen (millions)", color=TEXT_COLOR)
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel(f"routed experts of MoE layer {layer}, busiest first", color=TEXT_COLOR)
    colorbar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02, ticks=[-2, -1, 0, 1, 2])
    colorbar.ax.set_yticklabels(["¼x or less", "½x", "fair", "2x", "4x or more"])
    colorbar.outline.set_visible(False)
    figure.suptitle("Each expert's share of the routed tokens, relative to a fair share", x=0.01, ha="left", fontsize=11)
    figure.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"saved {out_path.relative_to(PROJECT_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Plot MoE expert usage over training.")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--layer", type=int, default=0, help="which MoE layer the heatmaps show (0 = first MoE layer)")
    parser.add_argument("--out-prefix", default="plots/m7")
    args = parser.parse_args()
    plot_balance(args.runs, PROJECT_ROOT / f"{args.out_prefix}_expert_balance.png")
    plot_heatmaps(args.runs, args.layer, PROJECT_ROOT / f"{args.out_prefix}_expert_usage.png")


if __name__ == "__main__":
    main()
