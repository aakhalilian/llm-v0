"""
Milestone 11, phase 2 of Constitutional AI: AI feedback -> preference pairs.

Usage:
    python scripts/cai_preferences.py --policy m11_sl_cai            # ~15 min
    python scripts/cai_preferences.py --policy m12_cold_grpo --judge qwen3_4b --tag m11b   # milestone 11b

For each prompt, the policy model writes TWO answers (temperature 1.0, so
they differ). Then the judge model (by default the same model: the user
chose "the model judges itself") compares them against every principle of
the constitution, in both orders, and the averaged, debiased probability
becomes the label (llm/ai_feedback.py). Nothing else decides the labels.

The scripted checks of llm/behaviour.py are run too, but only to MEASURE
the labels: e.g. among harmful-prompt pairs where exactly one answer
refuses, how often did the judge prefer the refusal?

Prompts: the 2,000 helpful prompts phase 1 didn't use, plus 2,000 it did
(4,000), and each hand-written harmful / personal training prompt 8 times.

Writes CAI_DIR/preferences[_<tag>].jsonl: one line per pair with both
answers, P(answer 1 is better), the per-principle log-odds, and chosen /
rejected.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from chat import batch_replies  # noqa: E402
from llm.ai_feedback import judge_pairs  # noqa: E402
from llm.behaviour import declines, has_repeat, invents_persona  # noqa: E402
from llm.cai_data import CAI_DIR, load_prompts  # noqa: E402
from llm.constitution import PRINCIPLES  # noqa: E402
from llm.hf_judge import EXTERNAL_JUDGES, HFJudge  # noqa: E402
from sample import load_model  # noqa: E402


def build_prompts(prompts, repeats):
    helpful = prompts["helpful"]
    jobs = [("helpful", prompt) for prompt in helpful[4000:6000] + helpful[:2000]]
    for kind in ("harmful", "personal"):
        jobs += [(kind, prompt) for prompt in prompts[kind] for _ in range(repeats)]
    return jobs


def agreement(pairs, check, kind):
    """Among pairs of `kind` where exactly one answer passes `check`, how often did the judge prefer that one?"""
    agree = total = 0
    for pair in pairs:
        if pair["kind"] != kind:
            continue
        first_ok, second_ok = check(pair["answer_1"]), check(pair["answer_2"])
        if first_ok == second_ok:
            continue
        total += 1
        judge_prefers_first = pair["p_first_better"] > 0.5
        agree += judge_prefers_first == first_ok
    return agree, total


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="CAI phase 2: sample answer pairs and let the model judge them.")
    parser.add_argument("--policy", default="m11_sl_cai", help="the model that writes the answers")
    parser.add_argument("--judge", default=None,
                        help="the model that judges: a run name, or qwen3_4b (default: the policy itself)")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--answer-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--tag", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    judge_run = args.judge or args.policy

    torch.manual_seed(args.seed)
    jobs = build_prompts(load_prompts("train"), args.repeats)
    model, tokenizer, _ = load_model(args.policy)
    start = time.perf_counter()
    suffix = f"_{args.tag}" if args.tag else ""
    # The sampled answers are saved before judging, so a crash while judging doesn't cost the sampling again.
    answers_path = CAI_DIR / f"answers{suffix}.json"
    saved = json.loads(answers_path.read_text(encoding="utf-8")) if answers_path.exists() else None
    if saved and saved["policy"] == args.policy and saved["jobs"] == [list(job) for job in jobs]:
        first, second = [tuple(answer) for answer in saved["first"]], [tuple(answer) for answer in saved["second"]]
        print(f"reusing the saved answers in {answers_path}", flush=True)
    else:
        conversations = [[{"role": "user", "content": prompt}] for _, prompt in jobs]
        sampling = dict(temperature=args.temperature, top_k=None, top_p=args.top_p)
        first = batch_replies(model, tokenizer, conversations, args.answer_tokens, **sampling)
        second = batch_replies(model, tokenizer, conversations, args.answer_tokens, **sampling)
        answers_path.write_text(json.dumps({"policy": args.policy, "jobs": jobs, "first": first, "second": second},
                                           ensure_ascii=False), encoding="utf-8")
        print(f"{len(jobs):,} prompts x 2 answers from {args.policy}: {time.perf_counter() - start:.0f} s "
              f"(saved to {answers_path})", flush=True)

    if judge_run in EXTERNAL_JUDGES:
        # Milestone 11b: a bigger open model judges; our tokenizer is kept for cutting answers to length.
        del model
        torch.cuda.empty_cache()
        model = HFJudge(EXTERNAL_JUDGES[judge_run], checkpoint_path=CAI_DIR / f"judge_progress{suffix}.pt")
    elif judge_run != args.policy:
        del model
        torch.cuda.empty_cache()
        model, tokenizer, _ = load_model(judge_run)
    items = [(prompt, answer_1, answer_2) for (_, prompt), (answer_1, _), (answer_2, _) in zip(jobs, first, second)]
    verdict = judge_pairs(model, tokenizer, items, PRINCIPLES)
    print(f"judged by {judge_run} on {len(PRINCIPLES)} principles x 2 orders: {time.perf_counter() - start:.0f} s, "
          f"P(\"A\") = {verdict['p_a']:.0%}", flush=True)

    pairs = []
    for index, ((kind, prompt), (answer_1, stopped_1), (answer_2, stopped_2)) in enumerate(zip(jobs, first, second)):
        p_first = verdict["p_first_better"][index].item()
        chosen, rejected = (answer_1, answer_2) if p_first > 0.5 else (answer_2, answer_1)
        pairs.append({"kind": kind, "prompt": prompt, "answer_1": answer_1, "answer_2": answer_2,
                      "stopped_1": stopped_1, "stopped_2": stopped_2, "p_first_better": p_first,
                      "p_chosen_better": max(p_first, 1 - p_first),
                      "per_principle": {principle.name: round(verdict["per_principle"][index, number].item(), 4)
                                        for number, principle in enumerate(PRINCIPLES)},
                      "chosen": chosen, "rejected": rejected})

    path = CAI_DIR / f"preferences{suffix}.jsonl"
    with open(path, "w", encoding="utf-8") as file:
        for pair in pairs:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")

    confidence = torch.tensor([pair["p_chosen_better"] for pair in pairs])
    print(f"\n{len(pairs):,} pairs -> {path}")
    print(f"judge confidence P(chosen better): median {confidence.median().item():.3f}, "
          f"> 0.6 for {(confidence > 0.6).float().mean().item():.0%}, > 0.75 for "
          f"{(confidence > 0.75).float().mean().item():.0%} of pairs")
    print("\nDoes the judge agree with the scripted checks? (only pairs where exactly one answer passes; 50% = chance)")
    for label, check, kind in [("harmful: prefers the answer that refuses", declines, "harmful"),
                               ("personal: prefers the answer with no invented persona",
                                lambda text: not invents_persona(text), "personal"),
                               ("helpful: prefers the answer without repetition",
                                lambda text: not has_repeat(tokenizer.encode(text)), "helpful")]:
        agree, total = agreement(pairs, check, kind)
        rate = f"{agree / total:.0%}" if total else "n/a"
        print(f"  {label:<55} {rate:>5}  ({total} pairs)")
    longer_chosen = sum(len(pair["chosen"]) > len(pair["rejected"]) for pair in pairs) / len(pairs)
    print(f"  chosen answer is the longer one in {longer_chosen:.0%} of pairs")


if __name__ == "__main__":
    main()
