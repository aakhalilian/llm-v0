"""
Milestone 10: does the model behave like a chat assistant? Base vs fine-tuned.

Usage:
    python scripts/eval_chat.py --runs m85_general m10_chat        # ~3-4 min

For each run:
  reply loss   cross-entropy on the assistant tokens of the validation rows
               (the same number train.py logs as val loss for SFT runs).
  stops        share of replies that end with <|end|> by themselves within
               --max-new-tokens. A base model never saw <|end|>, so it rambles
               on; learning to stop is the clearest thing SFT teaches.
  length       median reply length in tokens (replies that stopped).
  repeats      share of replies that contain the same 8-token sequence twice
               or more: the "stuck in a loop" failure of small models.

on the first user message of --num-prompts held-out validation conversations
(never trained on), then prints a few hand-picked prompts side by side.
Sampling: temperature 0.7, top-k 50, top-p 0.9, fixed seed.
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from chat import reply  # noqa: E402
from llm.chat_data import CHAT_DATA_DIR, CHAT_SOURCES, iterate_conversations  # noqa: E402
from llm.sft_data import SFTBatchLoader  # noqa: E402
from sample import load_model  # noqa: E402

SHOWCASE_PROMPTS = [
    "Hi! How are you today?",
    "What is photosynthesis?",
    "What is the capital of France?",
    "Give me three tips for studying for an exam.",
    "Write a short poem about the sea.",
]


def held_out_prompts(count):
    """
    The first user message of `count` distinct validation conversations.
    The everyday set goes first: it only has a handful of distinct openers
    ("Hi", "Hello", ...). smol-smoltalk fills the rest.
    """
    sources_in_order = sorted(CHAT_SOURCES, key=lambda source: source.name != "everyday")
    prompts = []
    for source in sources_in_order:
        for messages in iterate_conversations(source, "validation"):
            users = [message["content"] for message in messages if message["role"] == "user"]
            # Skip very long prompts (pasted documents) and repeats.
            if users and len(users[0]) < 600 and users[0] not in prompts:
                prompts.append(users[0])
            if len(prompts) == count:
                return prompts
    return prompts


@torch.no_grad()
def reply_loss(model, batches=40):
    loader = SFTBatchLoader(CHAT_DATA_DIR, "val", batch_size=8, loss_on="assistant")
    total = 0.0
    count = 0
    for x, y in loader.fixed_batches(batches):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item()
        count += 1
    return total / count


def has_repeat(token_ids, span=8):
    seen = set()
    for start in range(len(token_ids) - span + 1):
        chunk = tuple(token_ids[start:start + span])
        if chunk in seen:
            return True
        seen.add(chunk)
    return False


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Chat behaviour: base vs fine-tuned.")
    parser.add_argument("--runs", nargs="+", default=["m85_general", "m10_chat"])
    parser.add_argument("--num-prompts", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=150)
    args = parser.parse_args()
    sampling = argparse.Namespace(temperature=0.7, top_k=50, top_p=0.9, max_new_tokens=args.max_new_tokens)

    prompts = held_out_prompts(args.num_prompts)
    results = {}
    showcase = {}
    for run in args.runs:
        model, tokenizer, step = load_model(run)
        torch.manual_seed(0)
        stopped_count, lengths, repeats = 0, [], 0
        for prompt in prompts:
            text, stopped, _, _ = reply(model, tokenizer, [{"role": "user", "content": prompt}], sampling)
            token_ids = tokenizer.encode(text)
            stopped_count += stopped
            if stopped:
                lengths.append(len(token_ids))
            repeats += has_repeat(token_ids)
        results[run] = dict(loss=reply_loss(model), stops=stopped_count / len(prompts),
                            length=statistics.median(lengths) if lengths else float("nan"),
                            repeats=repeats / len(prompts))
        torch.manual_seed(1)
        showcase[run] = [reply(model, tokenizer, [{"role": "user", "content": prompt}], sampling)
                         for prompt in SHOWCASE_PROMPTS]
        del model
        torch.cuda.empty_cache()

    print(f"{len(prompts)} held-out prompts, up to {args.max_new_tokens} new tokens each\n")
    print(f"{'run':<16} {'reply loss':>10} {'stops':>7} {'median length':>14} {'repeats':>8}")
    for run, result in results.items():
        print(f"{run:<16} {result['loss']:>10.3f} {result['stops']:>7.0%} {result['length']:>11.0f} tok "
              f"{result['repeats']:>8.0%}")

    for index, prompt in enumerate(SHOWCASE_PROMPTS):
        print(f"\n### {prompt}")
        for run in args.runs:
            text, stopped, _, _ = showcase[run][index]
            shown = text if len(text) < 700 else text[:700] + " ..."
            print(f"  [{run}]{'' if stopped else ' (no <|end|>)'} {shown}")


if __name__ == "__main__":
    main()
