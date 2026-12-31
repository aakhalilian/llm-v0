"""
How good is the MTP module's guess for the token AFTER next? (Milestone 8)

DeepSeek-V3 drops the MTP modules after training, or keeps them for
speculative decoding: at each step the main model predicts the next token and
the MTP module guesses the one after it for free. The next forward pass
checks the guess, and if the main model agrees, you got two tokens for the
price of one pass. DeepSeek reports 85-90% of second-token guesses accepted
(about 1.8x the tokens per second).

This script measures that for our models, with greedy decoding:

  1. On real validation text:
       main accuracy   main head's top-1 = the real next token t(i+1)
       MTP accuracy    module 1's top-1  = the real token after next t(i+2)
       agreement       module 1's top-1 at i = the main head's top-1 at i+1
  2. On the model's OWN greedy text (generated here): agreement on that text
     is exactly the speculative-decoding acceptance rate, because in greedy
     decoding the main head's top-1 at i+1 IS the token that comes next.

Usage:
    python scripts/mtp_acceptance.py --run m8_mtp1
    python scripts/mtp_acceptance.py --run m8_mtp1 --show 60     # mark accepted guesses in a sample
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm.mtp import mtp_logits      # noqa: E402
from llm.sampling import generate   # noqa: E402
from sample import load_model       # noqa: E402


@torch.no_grad()
def main_and_mtp_predictions(model, tokens):
    """
    tokens: (B, T). Returns (main_top1 (B, T), mtp_top1 (B, T-1)).
    main_top1[:, i] guesses t(i+1); mtp_top1[:, i] guesses t(i+2).
    """
    with torch.autocast(device_type=tokens.device.type, dtype=torch.bfloat16):
        hidden = model.last_hidden_states(tokens)
        main_logits = model.lm_head(model.final_norm(hidden))
        first_module_logits = mtp_logits(model, hidden, tokens)[0]
    return main_logits.argmax(-1), first_module_logits.argmax(-1)


def rates_on_real_text(model, windows):
    main_top1, mtp_top1 = main_and_mtp_predictions(model, windows)
    main_accuracy = (main_top1[:, :-1] == windows[:, 1:]).float().mean().item()
    # Module 1 at position i guesses t(i+2); the last position's target is outside the window.
    mtp_accuracy = (mtp_top1[:, :-1] == windows[:, 2:]).float().mean().item()
    agreement = (mtp_top1 == main_top1[:, 1:]).float().mean().item()
    return main_accuracy, mtp_accuracy, agreement


def acceptance_on_own_text(model, prompts, new_tokens):
    """Greedy-generate, then check module 1's guesses against what the model actually produced."""
    generated = generate(model, prompts, new_tokens, temperature=0)
    main_top1, mtp_top1 = main_and_mtp_predictions(model, generated)
    start = prompts.size(1) - 1   # guesses made from the last prompt position onwards
    # Module 1 at position i guessed t(i+2); in greedy text t(i+2) is the main model's own choice.
    accepted = mtp_top1[:, start:-1] == generated[:, start + 2:]
    return accepted.float().mean().item(), generated, accepted


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Measure how often MTP's second-token guess is right.")
    parser.add_argument("--run", default="m8_mtp1")
    parser.add_argument("--windows", type=int, default=64, help="validation windows of context_length tokens")
    parser.add_argument("--prompts", type=int, default=32, help="greedy generations for the acceptance rate")
    parser.add_argument("--new-tokens", type=int, default=200)
    parser.add_argument("--show", type=int, default=0, help="print this many generated tokens, [accepted] marked")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, tokenizer, step = load_model(args.run, device=args.device)
    if model.config.mtp_depth < 1:
        raise SystemExit(f"{args.run} has no MTP module (mtp_depth = 0)")

    data = np.memmap(PROJECT_ROOT / "data" / "tinystories_clean_bpe4096" / "val.bin", dtype=np.uint16, mode="r")
    length = model.config.context_length
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(data) - length, size=args.windows)
    windows = torch.from_numpy(np.stack([data[s:s + length] for s in starts]).astype(np.int64)).to(args.device)

    main_accuracy, mtp_accuracy, agreement = rates_on_real_text(model, windows)
    print(f"{args.run} (step {step:,}), {args.windows} validation windows of {length} tokens:")
    print(f"  main head guesses the next token correctly:            {main_accuracy:6.1%}")
    print(f"  MTP module guesses the token after next correctly:     {mtp_accuracy:6.1%}")
    print(f"  MTP's guess = what the main head says one step later:  {agreement:6.1%}")

    # Prompts: the first 8 tokens of stories (each starts after an end-of-text token).
    story_starts = np.flatnonzero(np.asarray(data[:2_000_000]) == tokenizer.eot_id)[: args.prompts]
    prompts = torch.from_numpy(np.stack([data[s:s + 9] for s in story_starts]).astype(np.int64)).to(args.device)
    acceptance, generated, accepted = acceptance_on_own_text(model, prompts, args.new_tokens)
    print(f"\non its own greedy text ({args.prompts} stories x {args.new_tokens} tokens):")
    print(f"  speculative-decoding acceptance rate:                  {acceptance:6.1%}")
    print(f"  -> tokens per main-model pass with one MTP draft:      {1 + acceptance:.2f}  (DeepSeek-V3: ~1.8)")

    if args.show:
        start = prompts.size(1) - 1
        ids = generated[0].tolist()
        pieces = [tokenizer.decode(ids[: start + 2])]
        for offset in range(min(args.show, accepted.size(1))):
            piece = tokenizer.decode([ids[start + 2 + offset]])
            pieces.append(f"[{piece}]" if accepted[0, offset] else piece)
        print("\nsample ([token] = MTP guessed it one step early):\n" + "".join(pieces).replace("\n", " "))


if __name__ == "__main__":
    main()
