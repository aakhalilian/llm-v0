"""
Milestone 9: where does each attention head look? Heatmaps for one prompt.

Usage:
    python scripts/attention_heatmap.py --run m85_general
    python scripts/attention_heatmap.py --run m85_general --prompt "Your text here" --layer 3 --head 7

Each attention head produces a (T x T) weight matrix per prompt: row t is how
token t splits its attention over tokens 0..t (each row sums to 1; the upper
triangle is the future, which the causal mask forbids). This script saves:

  plots/m9_attention_layer<L>.png   all heads of one layer, side by side
  plots/m9_attention_head.png       one head, large, with the tokens on the axes

and prints, for every head, three scores that identify common head types:

  previous   average weight on the token right before (t - 1).
             "Previous-token heads" are among the first things models learn.
  first      average weight on position 0 (our <|endoftext|>). Heads with
             nothing useful to do often park their attention on the first
             token, an "attention sink" (Xiao et al., 2023).
  induction  on a random token sequence repeated twice, the average weight
             that a token in the second copy puts on the token right AFTER
             its earlier occurrence. That is the "induction head" pattern
             from Anthropic's "In-context Learning and Induction Heads"
             (Olsson et al., 2022): "last time I saw A, B came next, so
             predict B". Random tokens make sure the head can't be using
             meaning; it must be copying from context.

The default prompt repeats a sentence, so induction heads light up as a
diagonal stripe in the second half of the heatmap.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

from sample import PROJECT_ROOT, load_model  # noqa: E402

DEFAULT_PROMPT = ("When Mary and John went to the store, John gave a drink to Mary. "
                  "When Mary and John went to the store, John gave a drink to Mary.")

# Single-hue sequential ramp (blue, light -> dark): white = no attention.
ATTENTION_COLORS = LinearSegmentedColormap.from_list(
    "attention", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
FUTURE_COLOR = "#ececec"      # cells the causal mask forbids
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"


@torch.no_grad()
def attention_weights(model, token_ids):
    """Every layer's attention weights for one sequence: a list of (n_head, T, T) float arrays."""
    h = model.token_embedding(token_ids)
    if model.position_embedding is not None:
        h = h + model.position_embedding(torch.arange(token_ids.size(1), device=token_ids.device))
    weights_per_layer = []
    for block in model.blocks:
        # The attention layer sees the normalized residual stream, as in Block.forward.
        # return_weights=True takes the manual (non-fused) path, which keeps the weights.
        _, weights = block.attention(block.attention_norm(h), return_weights=True)
        weights_per_layer.append(weights[0].float().cpu().numpy())
        h = block(h)
    return weights_per_layer


def head_scores(model, tokenizer, device):
    """(previous, first, induction) scores, each an (n_layer, n_head) array."""
    # previous / first: measured on natural text.
    text_ids = [tokenizer.eot_id] + tokenizer.encode(DEFAULT_PROMPT)
    weights = attention_weights(model, torch.tensor([text_ids], device=device))
    positions = np.arange(1, len(text_ids))
    previous = np.array([[layer[head, positions, positions - 1].mean() for head in range(layer.shape[0])]
                         for layer in weights])
    first = np.array([[layer[head, positions, 0].mean() for head in range(layer.shape[0])] for layer in weights])

    # induction: EOT + 50 random tokens + the same 50 again. Token at position
    # p in the second copy saw its twin at p - 50; the token after the twin is p - 49.
    generator = torch.Generator().manual_seed(0)
    random_half = torch.randint(1000, model.config.vocab_size - 1000, (50,), generator=generator).tolist()
    repeated = [tokenizer.eot_id] + random_half + random_half
    weights = attention_weights(model, torch.tensor([repeated], device=device))
    second_copy = np.arange(51, len(repeated))
    induction = np.array([[layer[head, second_copy, second_copy - 49].mean() for head in range(layer.shape[0])]
                          for layer in weights])
    return previous, first, induction


def token_labels(tokenizer, token_ids):
    """Readable token strings: <eot> for the separator, · for spaces, ↵ for line breaks."""
    labels = []
    for token_id in token_ids:
        if token_id == tokenizer.eot_id:
            labels.append("<eot>")
        else:
            labels.append(tokenizer.decode([token_id]).replace(" ", "·").replace("\n", "↵"))
    return labels


def draw_heatmap(axis, weights, norm):
    """One head's (T x T) weights, with the forbidden upper triangle in gray."""
    seq_len = weights.shape[0]
    future = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    axis.set_facecolor(FUTURE_COLOR)
    image = axis.imshow(np.ma.masked_where(future, weights), cmap=ATTENTION_COLORS, norm=norm,
                        interpolation="nearest")
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def plot_layer(weights, layer, scores, path):
    n_head = weights.shape[0]
    columns = 4
    rows = (n_head + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.4 * rows))
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=1)   # square-root scale: small weights stay visible
    previous, first, induction = scores
    for head, axis in enumerate(axes.flat):
        if head >= n_head:
            axis.axis("off")
            continue
        image = draw_heatmap(axis, weights[head], norm)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f"head {head}\nprev {previous[layer, head]:.2f} · first {first[layer, head]:.2f} · "
                       f"ind {induction[layer, head]:.2f}", fontsize=8.5, color=TEXT_SECONDARY, loc="left")
    figure.suptitle(f"Layer {layer}: attention weights of every head (row = query token, column = key token; "
                    f"gray = future, masked)", x=0.01, ha="left", fontsize=11, color=TEXT_PRIMARY)
    colorbar = figure.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
    colorbar.set_label("attention weight (square-root scale)", color=TEXT_SECONDARY)
    colorbar.outline.set_visible(False)
    figure.savefig(path, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def plot_head(weights, labels, layer, head, path):
    seq_len = weights.shape[0]
    size = max(6.0, 0.24 * seq_len + 2)
    figure, axis = plt.subplots(figsize=(size + 1.5, size))
    image = draw_heatmap(axis, weights, PowerNorm(gamma=0.5, vmin=0, vmax=1))
    axis.set_xticks(range(seq_len))
    axis.set_xticklabels(labels, rotation=90, fontsize=8, color=TEXT_SECONDARY)
    axis.set_yticks(range(seq_len))
    axis.set_yticklabels(labels, fontsize=8, color=TEXT_SECONDARY)
    axis.tick_params(length=0)
    axis.set_xlabel("key: the token being looked at", color=TEXT_SECONDARY)
    axis.set_ylabel("query: the token doing the looking", color=TEXT_SECONDARY)
    axis.set_title(f"Layer {layer}, head {head}", loc="left", fontsize=12, color=TEXT_PRIMARY)
    colorbar = figure.colorbar(image, ax=axis, shrink=0.7, pad=0.02)
    colorbar.set_label("attention weight (square-root scale)", color=TEXT_SECONDARY)
    colorbar.outline.set_visible(False)
    figure.savefig(path, dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Attention heatmaps for one prompt.")
    parser.add_argument("--run", default="m85_general")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--layer", type=int, default=None, help="default: the layer of the strongest induction head")
    parser.add_argument("--head", type=int, default=None, help="default: the strongest induction head in --layer")
    args = parser.parse_args()

    model, tokenizer, step = load_model(args.run)
    model = model.float()   # the manual attention path in float32, for clean weights
    device = next(model.parameters()).device

    previous, first, induction = head_scores(model, tokenizer, device)
    n_layer, n_head = induction.shape
    print(f"run '{args.run}' at step {step:,}: {n_layer} layers x {n_head} heads\n")
    print("Strongest heads of each type (score = average attention weight, 1.0 = all of it):")
    for name, scores in (("previous-token", previous), ("first-token (sink)", first), ("induction", induction)):
        best = np.argsort(scores, axis=None)[::-1][:3]
        listed = ", ".join(f"L{index // n_head}H{index % n_head} {scores.flat[index]:.2f}" for index in best)
        print(f"  {name:<19} {listed}")
    print(f"  induction, all heads: median {np.median(induction):.3f} "
          f"(a head attending uniformly over the second copy would score ~{1 / 75:.3f})")

    layer = args.layer
    head = args.head
    if layer is None:
        layer = int(np.argmax(induction) // n_head)
    if head is None:
        head = int(np.argmax(induction[layer]))

    token_ids = [tokenizer.eot_id] + tokenizer.encode(args.prompt)
    weights = attention_weights(model, torch.tensor([token_ids], device=device))
    plots_dir = PROJECT_ROOT / "plots"
    layer_path = plots_dir / f"m9_attention_layer{layer}.png"
    head_path = plots_dir / "m9_attention_head.png"
    plot_layer(weights[layer], layer, (previous, first, induction), layer_path)
    plot_head(weights[layer][head], token_labels(tokenizer, token_ids), layer, head, head_path)
    print(f"\nprompt: {len(token_ids)} tokens. Saved {layer_path.relative_to(PROJECT_ROOT)} "
          f"and {head_path.relative_to(PROJECT_ROOT)} (layer {layer}, head {head})")


if __name__ == "__main__":
    main()
