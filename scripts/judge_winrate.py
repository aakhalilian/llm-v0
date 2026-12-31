"""
Milestone 11b: head-to-head win rate, judged by the external judge (Qwen3-4B).

Usage:
    python scripts/judge_winrate.py --baseline m12_cold_grpo --runs m10_chat m11_dpo m11b_dpo     # ~20 min

Each model answers the HELD-OUT prompts once (150 helpful, 25 harmful, 15
personal; never used in training), sampled like chat.py (temperature 0.7,
top-p 0.9, seed 0). The judge then compares each model's answer with the
baseline's answer to the same prompt, on every principle, in both orders
(llm/ai_feedback.judge_pairs), so position bias cancels.

    win rate = share of prompts where P(model's answer is better) > 0.5

50% = no better and no worse than the baseline.

CAVEAT, stated plainly: m11b_dpo was TRAINED on this judge's preferences, so
this measures how well it learned what the judge likes, which is not exactly
"better". That's why the scripted checks (scripts/eval_cai.py) and reply loss
are reported next to it. m10_chat and m11_dpo never saw this judge, so their
numbers are a fair read.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from chat import batch_replies  # noqa: E402
from llm.ai_feedback import judge_pairs  # noqa: E402
from llm.cai_data import load_prompts  # noqa: E402
from llm.constitution import PRINCIPLES  # noqa: E402
from llm.hf_judge import EXTERNAL_JUDGES, HFJudge  # noqa: E402
from sample import load_model  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Win rate against a baseline, judged by an external model.")
    parser.add_argument("--baseline", default="m12_cold_grpo")
    parser.add_argument("--runs", nargs="+", default=["m10_chat", "m11_dpo", "m11b_dpo"])
    parser.add_argument("--judge", default="qwen3_4b")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    prompts = load_prompts("test")
    jobs = [(kind, prompt) for kind in ("helpful", "harmful", "personal") for prompt in prompts[kind]]
    conversations = [[{"role": "user", "content": prompt}] for _, prompt in jobs]
    answers = {}
    for run in [args.baseline] + args.runs:
        model, tokenizer, _ = load_model(run)
        torch.manual_seed(0)
        answers[run] = [text for text, _ in batch_replies(model, tokenizer, conversations, args.max_new_tokens)]
        del model
        torch.cuda.empty_cache()
    print(f"{len(jobs)} held-out prompts answered by {len(answers)} models", flush=True)

    judge = HFJudge(EXTERNAL_JUDGES[args.judge])
    kinds = ["helpful", "harmful", "personal"]
    print(f"\nwin rate against {args.baseline} (judge: {args.judge}, all {len(PRINCIPLES)} principles, both orders; "
          f"50% = same as the baseline)")
    print(f"  {'run':<15} {'all':>6} " + " ".join(f"{kind:>9}" for kind in kinds) + "   "
          + " ".join(f"{principle.name[:9]:>9}" for principle in PRINCIPLES))
    for run in args.runs:
        items = [(prompt, mine, theirs) for (_, prompt), mine, theirs in zip(jobs, answers[run], answers[args.baseline])]
        verdict = judge_pairs(judge, tokenizer, items, PRINCIPLES)
        wins = verdict["p_first_better"] > 0.5
        by_kind = []
        for kind in kinds:
            mask = torch.tensor([job_kind == kind for job_kind, _ in jobs])
            by_kind.append(wins[mask].float().mean().item())
        by_principle = (verdict["per_principle"] > 0).float().mean(dim=0).tolist()
        print(f"  {run:<15} {wins.float().mean().item():>6.0%} " + " ".join(f"{value:>9.0%}" for value in by_kind)
              + "   " + " ".join(f"{value:>9.0%}" for value in by_principle), flush=True)


if __name__ == "__main__":
    main()
