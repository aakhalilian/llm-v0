"""
Plot loss curves from one or more runs' log.csv files.

Usage:
    python scripts/plot_runs.py --runs baseline
    python scripts/plot_runs.py --runs baseline rope rmsnorm --out plots/m4_ablation.png

Two panels sharing one y-scale: training loss (smoothed) and validation loss,
both against tokens seen, so runs with different batch sizes line up fairly.
The y-axis is logarithmic: loss falls from ~8.3 to ~1.5, and on a linear axis
the first few percent of training would squash everything else flat.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Categorical palette (validated default order; assigned in order, never cycled).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
SURFACE = "#ffffff"


def read_log(run_name):
    """Return (train_tokens, train_loss, val_tokens, val_loss) lists from runs/<name>/log.csv."""
    train_tokens, train_loss, val_tokens, val_loss = [], [], [], []
    with open(PROJECT_ROOT / "runs" / run_name / "log.csv", newline="") as file:
        for row in csv.DictReader(file):
            tokens_millions = int(row["tokens"]) / 1e6
            if row["loss"]:
                train_tokens.append(tokens_millions)
                train_loss.append(float(row["loss"]))
            if row["val_loss"]:
                val_tokens.append(tokens_millions)
                val_loss.append(float(row["val_loss"]))
    return train_tokens, train_loss, val_tokens, val_loss


def smooth(values):
    """
    Centered moving average: each point = mean of its neighbours on BOTH sides
    (fewer at the edges). Unlike an exponential moving average, it doesn't lag
    behind a falling curve, so the final smoothed value isn't biased upward.
    """
    half_window = max(1, len(values) // 100)
    smoothed = []
    for index in range(len(values)):
        start = max(0, index - half_window)
        end = min(len(values), index + half_window + 1)
        window = values[start:end]
        smoothed.append(sum(window) / len(window))
    return smoothed


def style_axis(axis, title):
    axis.set_facecolor(SURFACE)
    axis.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    axis.set_xlabel("tokens seen (millions)", color=TEXT_SECONDARY, fontsize=9)
    axis.set_yscale("log")
    # Plain-number ticks on the log axis, instead of 10^0 notation.
    ticks = [1.0, 1.25, 1.5, 2, 3, 4, 6, 8]
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.grid(True, color=GRID_COLOR, linewidth=0.8, linestyle="-")
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)


def label_line_end(axis, x, y, text, color):
    """Direct label at the end of a line: a colored dot (identity) + text in text ink."""
    axis.plot([x], [y], "o", color=color, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
    axis.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                  va="center", fontsize=8, color=TEXT_PRIMARY)


def main():
    parser = argparse.ArgumentParser(description="Plot loss curves.")
    parser.add_argument("--runs", nargs="+", required=True, help="run names under runs/")
    parser.add_argument("--out", default=None, help="output PNG (default: plots/<first run>.png)")
    args = parser.parse_args()
    if len(args.runs) > len(SERIES_COLORS):
        raise SystemExit(f"at most {len(SERIES_COLORS)} runs per plot; split them into several plots")

    out_path = Path(args.out) if args.out else PROJECT_ROOT / "plots" / f"{args.runs[0]}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    figure, (train_axis, val_axis) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    figure.patch.set_facecolor(SURFACE)
    style_axis(train_axis, "Training loss (smoothed)")
    style_axis(val_axis, "Validation loss")
    train_axis.set_ylabel("cross-entropy loss (nats/token, log scale)", color=TEXT_SECONDARY, fontsize=9)

    lowest = 10.0
    for index, run_name in enumerate(args.runs):
        color = SERIES_COLORS[index]
        train_tokens, train_loss, val_tokens, val_loss = read_log(run_name)
        smoothed = smooth(train_loss)
        train_axis.plot(train_tokens, smoothed, color=color, linewidth=2, solid_capstyle="round", label=run_name)
        val_axis.plot(val_tokens, val_loss, color=color, linewidth=2, solid_capstyle="round", label=run_name)
        lowest = min(lowest, min(smoothed), min(val_loss))

        # Selective direct labels: just the final value of each line (only if few runs).
        if len(args.runs) <= 4:
            label = f"{run_name} {smoothed[-1]:.3f}" if len(args.runs) > 1 else f"{smoothed[-1]:.3f}"
            label_line_end(train_axis, train_tokens[-1], smoothed[-1], label, color)
            label = f"{run_name} {val_loss[-1]:.3f}" if len(args.runs) > 1 else f"{val_loss[-1]:.3f}"
            label_line_end(val_axis, val_tokens[-1], val_loss[-1], label, color)

    train_axis.set_ylim(max(0.8, lowest * 0.9), 9)
    for axis in (train_axis, val_axis):
        axis.margins(x=0.12)  # room for the end labels
        axis.set_xlim(left=0)

    if len(args.runs) >= 2:  # a legend only when there's more than one series
        val_axis.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="upper right")

    title = "Loss curves: " + ", ".join(args.runs)
    figure.suptitle(title, x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=12)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150, facecolor=SURFACE)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
