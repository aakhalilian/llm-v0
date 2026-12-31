"""
Milestone 12: plot GRPO runs.

Usage:
    python scripts/plot_grpo.py --runs m12_grpo m12_grpo_lr1e-5 m12_cold_grpo --out plots/m12_grpo.png

Left:  training reward (share of sampled answers that were right), smoothed.
Right: held-out greedy accuracy, mean over the six difficulty levels.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_dpo import style  # noqa: E402
from plot_runs import PROJECT_ROOT, SERIES_COLORS, SURFACE, TEXT_PRIMARY, smooth  # noqa: E402


def read_grpo_log(run_name):
    steps, rewards, eval_steps, eval_accuracy = [], [], [], []
    with open(PROJECT_ROOT / "runs" / run_name / "log.csv", newline="") as file:
        for row in csv.DictReader(file):
            if row["reward"]:
                steps.append(int(row["step"]))
                rewards.append(float(row["reward"]))
            if row["eval_mean"]:
                eval_steps.append(int(row["step"]))
                eval_accuracy.append(float(row["eval_mean"]))
    return steps, rewards, eval_steps, eval_accuracy


def main():
    parser = argparse.ArgumentParser(description="Plot GRPO runs.")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="plots/m12_grpo.png")
    args = parser.parse_args()

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6))
    figure.patch.set_facecolor(SURFACE)
    style(left, "Training reward (smoothed)", "share of sampled answers right")
    style(right, "Held-out accuracy (greedy, mean of 6 levels)", "accuracy")
    for axis in (left, right):
        axis.set_xlabel("GRPO step (128 answers each)")
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for index, run in enumerate(args.runs):
        color = SERIES_COLORS[index]
        steps, rewards, eval_steps, eval_accuracy = read_grpo_log(run)
        left.plot(steps, smooth(rewards), color=color, linewidth=2, label=run)
        right.plot(eval_steps, eval_accuracy, color=color, linewidth=2, marker="o", markersize=5, label=run)
    if len(args.runs) > 1:
        right.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY)
    figure.suptitle("GRPO on generated arithmetic (reward = the answer is right)", color=TEXT_PRIMARY,
                    fontsize=13, x=0.01, ha="left")
    figure.tight_layout()
    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=110, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
