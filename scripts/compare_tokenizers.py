"""
Compare our tokenizers (several vocab sizes) against GPT-2's tokenizer.

Everything is measured on VALIDATION stories, which the tokenizer never saw
during training, so we measure how well it generalizes, not how well it memorized.

Metrics:
  bytes/token   compression. Higher = fewer tokens for the same text.
  tokens/story  the same thing in a more concrete unit.
  unused vocab  share of token ids that never appear in the sample. Those rows of
                the embedding table would barely ever get a gradient.
  embed params  parameters spent on the vocabulary: one input embedding table plus
                one output layer, each vocab_size x d_model (d_model = 384 here,
                roughly our milestone-3 width). Weight tying (milestone 4) halves this.

tiktoken is used ONLY here, as a reference point.

Usage:
    python scripts/compare_tokenizers.py
    python scripts/compare_tokenizers.py --num-stories 22000   # whole validation split
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.tinystories import PROJECT_ROOT, load_tinystories  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402

D_MODEL_FOR_PARAM_ESTIMATE = 384

# Not TinyStories at all: shows what happens outside the training distribution.
OUT_OF_DOMAIN_SAMPLES = {
    "English (story)": "Once upon a time, there was a little girl named Lily. She loved to play outside.",
    "English (technical)": "The gradient of the loss with respect to the weights is computed by backpropagation.",
    "Python code": "def add(a, b):\n    return a + b\n",
    "French": "Il était une fois une petite fille qui aimait jouer dehors.",
    "Persian": "روزی روزگاری دختر کوچکی بود که دوست داشت بیرون بازی کند.",
    "Chinese": "从前有一个小女孩，她喜欢在外面玩。",
    "Emoji": "I love my cat 🐱 and pizza 🍕! 🎉🎉🎉",
}


def measure(encode, stories, vocab_size):
    total_bytes = 0
    total_tokens = 0
    used_ids = set()
    for story in stories:
        ids = encode(story)
        total_bytes += len(story.encode("utf-8"))
        total_tokens += len(ids)
        used_ids.update(ids)
    return {
        "bytes_per_token": total_bytes / total_tokens,
        "tokens_per_story": total_tokens / len(stories),
        "unused_share": 1 - len(used_ids) / vocab_size,
        "embed_params": 2 * vocab_size * D_MODEL_FOR_PARAM_ESTIMATE,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare tokenizer compression.")
    parser.add_argument("--tokenizer", default=str(PROJECT_ROOT / "data" / "tokenizer" / "bpe_16384.json"),
                        help="our largest trained tokenizer; smaller sizes are made by truncation")
    parser.add_argument("--sizes", default="512,1024,2048,4096,8192,16384")
    parser.add_argument("--num-stories", type=int, default=5000)
    args = parser.parse_args()

    import tiktoken  # only for comparison

    stories = load_tinystories("validation").select(range(args.num_stories))["text"]
    print(f"measuring on {len(stories):,} validation stories "
          f"({sum(len(s.encode('utf-8')) for s in stories) / 1e6:.1f} MB)\n")

    largest = Tokenizer.load(args.tokenizer)
    candidates = {}
    for size in [int(s) for s in args.sizes.split(",")]:
        candidates[f"ours {size}"] = largest.truncated(size)
    gpt2 = tiktoken.get_encoding("gpt2")

    header = f"{'tokenizer':<12} {'vocab':>7} {'bytes/token':>12} {'tokens/story':>13} {'gain vs prev':>13} {'unused vocab':>13} {'embed params':>13}"
    print(header)
    print("-" * len(header))
    previous_tokens = None
    for name, tokenizer in candidates.items():
        start = time.perf_counter()
        result = measure(tokenizer.encode, stories, tokenizer.vocab_size)
        if previous_tokens is None:
            gain = ""
        else:
            gain = f"{(1 - result['tokens_per_story'] / previous_tokens) * 100:.1f}% fewer"
        previous_tokens = result["tokens_per_story"]
        print(f"{name:<12} {tokenizer.vocab_size:>7,} {result['bytes_per_token']:>12.2f} "
              f"{result['tokens_per_story']:>13.1f} {gain:>13} {result['unused_share'] * 100:>12.1f}% "
              f"{result['embed_params'] / 1e6:>12.1f}M   ({time.perf_counter() - start:.1f}s)")

    # GPT-2's encode treats "<|endoftext|>" in text as an error by default;
    # TinyStories text doesn't contain it, so encode_ordinary is the fair match.
    result = measure(gpt2.encode_ordinary, stories, gpt2.n_vocab)
    print(f"{'GPT-2':<12} {gpt2.n_vocab:>7,} {result['bytes_per_token']:>12.2f} "
          f"{result['tokens_per_story']:>13.1f} {'':>13} {result['unused_share'] * 100:>12.1f}% "
          f"{result['embed_params'] / 1e6:>12.1f}M")

    # Out-of-domain text: token counts per sample (fewer = better compression).
    ours = candidates.get("ours 8192", largest)
    print(f"\nOut-of-domain text (token counts; fewer is better), ours = vocab {ours.vocab_size}:\n")
    print(f"{'sample':<22} {'bytes':>6} {'ours':>6} {'GPT-2':>6}")
    for label, text in OUT_OF_DOMAIN_SAMPLES.items():
        our_ids = ours.encode(text)
        assert ours.decode(our_ids) == text  # round-trip, even for scripts we never trained on
        print(f"{label:<22} {len(text.encode('utf-8')):>6} {len(our_ids):>6} {len(gpt2.encode_ordinary(text)):>6}")


if __name__ == "__main__":
    main()
