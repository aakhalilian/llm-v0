"""
Milestone 12: how often does a model get generated arithmetic right?

Usage:
    python scripts/eval_arithmetic.py --runs m10_chat                # baseline, ~3 min
    python scripts/eval_arithmetic.py --runs m10_chat m12_grpo

Held-out problems (seed 1234; training uses other seeds), 100 per level.
For each run and level:
  greedy   accuracy with temperature 0 (the model's single best guess)
  sampled  mean accuracy of 8 samples at temperature 1.0 (what GRPO sees while training)
  pass@8   share of problems where at least one of the 8 samples is right. GRPO can
           only learn from problems where SOME samples are right and some wrong, so
           pass@8 is an upper bound on what it can reach quickly; a problem with
           pass@8 = 0 gives it no signal at all.
  length   median reply length in tokens
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from chat import batch_replies  # noqa: E402
from llm.arithmetic import LEVELS, make_problems, reward  # noqa: E402
from sample import load_model  # noqa: E402

EVAL_SEED = 1234


def evaluate(model, tokenizer, problems, samples, max_new_tokens):
    conversations = [[{"role": "user", "content": problem.text}] for problem in problems]
    greedy = batch_replies(model, tokenizer, conversations, max_new_tokens, temperature=0, top_k=0, top_p=1.0)
    repeated = [conversation for conversation in conversations for _ in range(samples)]
    sampled = batch_replies(model, tokenizer, repeated, max_new_tokens, temperature=1.0, top_k=0, top_p=1.0)
    results = {}
    for level in sorted({problem.level for problem in problems}):
        indices = [i for i, problem in enumerate(problems) if problem.level == level]
        greedy_correct = [reward(problems[i], greedy[i][0]) for i in indices]
        sample_rewards = [[reward(problems[i], sampled[i * samples + s][0]) for s in range(samples)] for i in indices]
        results[level] = {
            "greedy": sum(greedy_correct) / len(indices),
            "sampled": sum(sum(r) for r in sample_rewards) / (len(indices) * samples),
            "pass_at_k": sum(max(r) for r in sample_rewards) / len(indices),
            "length": statistics.median(len(tokenizer.encode(greedy[i][0])) for i in indices),
        }
    examples = [(problems[i].text, greedy[i][0]) for i in range(0, len(problems), len(problems) // 6)]
    return results, examples


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Arithmetic accuracy by difficulty level.")
    parser.add_argument("--runs", nargs="+", default=["m10_chat"])
    parser.add_argument("--per-level", type=int, default=100)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    args = parser.parse_args()

    problems = make_problems(sorted(LEVELS), args.per_level, EVAL_SEED)
    for run in args.runs:
        model, tokenizer, _ = load_model(run)
        torch.manual_seed(0)
        results, examples = evaluate(model, tokenizer, problems, args.samples, args.max_new_tokens)
        print(f"\n{run}: {args.per_level} held-out problems per level, {args.samples} samples each")
        print(f"  {'level':<34} {'greedy':>7} {'sampled':>8} {'pass@' + str(args.samples):>7} {'length':>7}")
        for level, r in results.items():
            print(f"  {level} {LEVELS[level][0]:<32} {r['greedy']:>7.0%} {r['sampled']:>8.0%} {r['pass_at_k']:>7.0%} "
                  f"{r['length']:>7.0f}")
        mean = {key: sum(r[key] for r in results.values()) / len(results) for key in ("greedy", "sampled", "pass_at_k")}
        print(f"  {'mean':<34} {mean['greedy']:>7.0%} {mean['sampled']:>8.0%} {mean['pass_at_k']:>7.0%}")
        print("  examples (greedy):")
        for text, reply in examples:
            print(f"    {text!r} -> {reply[:160]!r}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
