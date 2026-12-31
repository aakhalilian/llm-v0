"""
Plot each run's validation loss MINUS a reference run's, step by step.

Usage:
    python scripts/plot_loss_gap.py --reference m4_modern_clean --runs m5_muon m5_adamw_lr2e-3 --out plots/m5_gap.png

Why: in milestone 5 the runs differ by ~0.05 on a loss that falls from 8.3
to 1.5, so on an ordinary loss plot the curves sit on top of each other.
Subtracting the reference makes the gap itself the picture. Below zero =
better than the reference at that point. The runs must share the
reference's eval steps (same batch size and eval interval) and token budget.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Same palette and order as plot_runs.py, starting from its second color
# (the reference is the zero line, drawn in grey).
SERIES_COLORS = ["#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def read_val_losses(run_name):
    """{tokens (millions): val loss} from runs/<name>/log.csv."""
    losses = {}
    with open(PROJECT_ROOT / "runs" / run_name / "log.csv", newline="") as file:
        for row in csv.DictReader(file):
            if row["val_loss"]:
                losses[int(row["tokens"]) / 1e6] = float(row["val_loss"])
    return losses


def main():
    parser = argparse.ArgumentParser(description="Val-loss difference from a reference run.")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-first", type=float, default=5.0,
                        help="leave out the first N million tokens (huge early gaps squash the plot)")
    args = parser.parse_args()

    reference = read_val_losses(args.reference)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.axhline(0, color="#999999", linewidth=1.5, label=f"{args.reference} (reference)")
    for run_name, color in zip(args.runs, SERIES_COLORS):
        losses = read_val_losses(run_name)
        tokens = [t for t in sorted(losses) if t in reference and t >= args.skip_first]
        gaps = [losses[t] - reference[t] for t in tokens]
        axis.plot(tokens, gaps, color=color, linewidth=2, label=run_name)
        print(f"{run_name:<20} final gap {gaps[-1]:+.4f}")
    axis.set_xlabel("tokens seen (millions)", color="#666666")
    axis.set_ylabel(f"val loss − {args.reference}", color="#666666")
    axis.set_title("Validation loss relative to the reference (below 0 = better)", loc="left", fontsize=11)
    axis.grid(True, color="#e6e6e6")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(PROJECT_ROOT / args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
