"""
Milestone 11: plot DPO runs: validation reward accuracy and the implicit
reward margin, per run.

Usage:
    python scripts/plot_dpo.py --runs m11_dpo m11_dpo_lr1e-5 --out plots/m11_dpo.png

Left:  validation reward accuracy, the share of held-out pairs where the
       policy now ranks the judge's chosen answer above the rejected one
       (relative to the reference). 50% at step 0, by definition.
Right: training implicit reward margin, beta * [(log pi - log pi_ref)(chosen) - (same)(rejected)],
       smoothed. 0 at step 0; it grows as the policy moves toward the judge's choices.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_runs import GRID_COLOR, PROJECT_ROOT, SERIES_COLORS, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, smooth  # noqa: E402


def read_dpo_log(run_name):
    pairs, margin, val_pairs, val_accuracy = [], [], [], []
    with open(PROJECT_ROOT / "runs" / run_name / "log.csv", newline="") as file:
        for row in csv.DictReader(file):
            if row["margin"]:
                pairs.append(int(row["pairs"]))
                margin.append(float(row["margin"]))
            if row["val_reward_accuracy"]:
                val_pairs.append(int(row["pairs"]))
                val_accuracy.append(float(row["val_reward_accuracy"]))
    return pairs, margin, val_pairs, val_accuracy


def style(axis, title, ylabel):
    axis.set_facecolor(SURFACE)
    axis.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    axis.set_xlabel("preference pairs seen", color=TEXT_SECONDARY, fontsize=9)
    axis.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    axis.grid(True, color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)


def main():
    parser = argparse.ArgumentParser(description="Plot DPO runs.")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="plots/m11_dpo.png")
    args = parser.parse_args()

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6))
    figure.patch.set_facecolor(SURFACE)
    style(left, "Validation reward accuracy", "pairs ranked the judge's way")
    style(right, "Training reward margin (smoothed)", "implicit reward margin")
    left.axhline(0.5, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
    left.annotate("chance", (0, 0.5), xytext=(4, 4), textcoords="offset points", color=TEXT_SECONDARY, fontsize=8)
    for index, run in enumerate(args.runs):
        color = SERIES_COLORS[index]
        pairs, margin, val_pairs, val_accuracy = read_dpo_log(run)
        left.plot(val_pairs, val_accuracy, color=color, linewidth=2, label=run)
        right.plot(pairs, smooth(margin), color=color, linewidth=2, label=run)
    left.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    if len(args.runs) > 1:
        left.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)
    figure.suptitle("DPO on the model's own preference labels", color=TEXT_PRIMARY, fontsize=13, x=0.01,
                    ha="left")
    figure.tight_layout()
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=110, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
