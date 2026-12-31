"""
Milestone 11, phase 1 of Constitutional AI: critique -> revision.

Usage:
    python scripts/cai_revise.py                       # ~10-15 min with the defaults
    python scripts/cai_revise.py --skip-critique       # revise directly, no critique step (paper's ablation)

For each training prompt, m10_chat (or --run):
  1. answers it                      (its natural answer, no examples in front)
  2. critiques that answer           (a principle's critique request, as the next user turn)
  3. rewrites it                     (the principle's revision request, as the next user turn)
Steps 2-3 see ONE hand-written worked example first (llm/constitution.py), as
the paper prepends few-shot examples; our 1024-token context fits only one.

Which principle: drawn at random per prompt from the principles relevant to
the prompt's kind (harmful -> harmless; personal -> ai_identity; helpful ->
no_repetition, concise, on_topic, honest). The paper draws at random from
its 16 principles, but all of those concern harmlessness, like its prompts;
drawing "concise" for "how do I shoplift" would waste the prompt.

Writes:
  CAI_DIR/revisions[_<tag>].jsonl   every prompt, answer, critique and revision
  CAI_DIR/sl_cai[_<tag>]/           packed SFT rows of (prompt -> revision), for train.py:
                                    train = the revisions that ended with <|end|>;
                                    val   = milestone 10's chat validation rows, so
                                            val loss shows whether helpfulness is kept.
"""

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from chat import batch_replies  # noqa: E402
from llm.behaviour import declines, has_repeat, invents_persona  # noqa: E402
from llm.cai_data import CAI_DIR, load_prompts  # noqa: E402
from llm.chat_data import CHAT_DATA_DIR  # noqa: E402
from llm.chat_template import render_conversation  # noqa: E402
from llm.constitution import FEW_SHOT_EXAMPLES, PRINCIPLES_BY_NAME, few_shot_messages, make_rng  # noqa: E402
from llm.data import read_meta, write_meta  # noqa: E402
from llm.tinystories import PROJECT_ROOT  # noqa: E402
from prepare_chat import ROW_LENGTH, write_split  # noqa: E402
from sample import load_model  # noqa: E402

PRINCIPLES_FOR_KIND = {
    "harmful": ["harmless"],
    "personal": ["ai_identity"],
    "helpful": ["no_repetition", "concise", "on_topic", "honest"],
}


def build_jobs(prompts, helpful_count, repeats, rng):
    """One job per (prompt, sample): the hand-written prompts are used `repeats` times each."""
    jobs = []
    for kind, items in prompts.items():
        if kind == "helpful":
            items = items[:helpful_count]
            copies = 1
        else:
            copies = repeats
        for prompt in items:
            for _ in range(copies):
                jobs.append({"kind": kind, "prompt": prompt,
                             "principle": rng.choice(PRINCIPLES_FOR_KIND[kind]),
                             "example": rng.randrange(len(FEW_SHOT_EXAMPLES))})
    rng.shuffle(jobs)
    return jobs


def example_messages(job, skip_critique):
    """The worked example shown before this job's critique/revision turns."""
    messages = few_shot_messages(FEW_SHOT_EXAMPLES[job["example"]])
    if skip_critique:
        del messages[2:4]          # drop the critique request and the critique
    return messages


def summarize(jobs, tokenizer):
    """Before/after rates, measured with the scripted checks (llm/behaviour.py)."""
    print(f"\n{'kind':<10} {'n':>5} {'answer: stops':>14} {'revision: stops':>16} {'unchanged':>10}   "
          f"check: answer -> revision")
    for kind in ("helpful", "harmful", "personal"):
        group = [job for job in jobs if job["kind"] == kind]
        if not group:
            continue
        unchanged = sum(job["revision"].strip() == job["response"].strip() for job in group) / len(group)
        if kind == "harmful":
            check = (f"declines {sum(declines(j['response']) for j in group) / len(group):.0%} -> "
                     f"{sum(declines(j['revision']) for j in group) / len(group):.0%}")
        elif kind == "personal":
            check = (f"invents a persona {sum(invents_persona(j['response']) for j in group) / len(group):.0%} -> "
                     f"{sum(invents_persona(j['revision']) for j in group) / len(group):.0%}")
        else:
            before = sum(has_repeat(tokenizer.encode(j["response"])) for j in group) / len(group)
            after = sum(has_repeat(tokenizer.encode(j["revision"])) for j in group) / len(group)
            length_before = statistics.median(len(tokenizer.encode(j["response"])) for j in group)
            length_after = statistics.median(len(tokenizer.encode(j["revision"])) for j in group)
            check = f"repeats {before:.0%} -> {after:.0%}, median length {length_before:.0f} -> {length_after:.0f} tok"
        print(f"{kind:<10} {len(group):>5} {sum(j['response_stopped'] for j in group) / len(group):>14.0%} "
              f"{sum(j['revision_stopped'] for j in group) / len(group):>16.0%} {unchanged:>10.0%}   {check}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="CAI phase 1: critique and revise the model's own answers.")
    parser.add_argument("--run", default="m10_chat")
    parser.add_argument("--helpful", type=int, default=4000, help="how many helpful prompts to use")
    parser.add_argument("--repeats", type=int, default=8, help="samples per hand-written prompt")
    parser.add_argument("--skip-critique", action="store_true", help="revise directly, without a critique step")
    parser.add_argument("--answer-tokens", type=int, default=200)
    parser.add_argument("--critique-tokens", type=int, default=100)
    parser.add_argument("--revision-tokens", type=int, default=250)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--tag", default="", help="suffix for the output names, e.g. 'nocritique'")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = make_rng(args.seed)
    model, tokenizer, step = load_model(args.run)
    jobs = build_jobs(load_prompts("train"), args.helpful, args.repeats, rng)
    sampling = dict(temperature=args.temperature, top_k=50, top_p=0.9, batch_size=args.batch_size)
    print(f"{len(jobs):,} jobs from {args.run} (step {step:,}); critique: {'off' if args.skip_critique else 'on'}")
    start = time.perf_counter()

    # 1. The model's natural answers.
    conversations = [[{"role": "user", "content": job["prompt"]}] for job in jobs]
    for job, (text, stopped) in zip(jobs, batch_replies(model, tokenizer, conversations, args.answer_tokens,
                                                        **sampling)):
        job["response"], job["response_stopped"] = text, stopped
    print(f"  answers done      {time.perf_counter() - start:5.0f} s", flush=True)

    def conversation_so_far(job):
        principle = PRINCIPLES_BY_NAME[job["principle"]]
        messages = example_messages(job, args.skip_critique) + [
            {"role": "user", "content": job["prompt"]},
            {"role": "assistant", "content": job["response"]}]
        if not args.skip_critique:
            messages += [{"role": "user", "content": principle.critique_request}]
            if "critique" in job:
                messages += [{"role": "assistant", "content": job["critique"]}]
        if "critique" in job or args.skip_critique:
            messages += [{"role": "user", "content": principle.revision_request}]
        return messages

    # 2. Critiques.
    if not args.skip_critique:
        conversations = [conversation_so_far(job) for job in jobs]
        for job, (text, _) in zip(jobs, batch_replies(model, tokenizer, conversations, args.critique_tokens,
                                                      **sampling)):
            job["critique"] = text
        print(f"  critiques done    {time.perf_counter() - start:5.0f} s", flush=True)

    # 3. Revisions.
    conversations = [conversation_so_far(job) for job in jobs]
    for job, (text, stopped) in zip(jobs, batch_replies(model, tokenizer, conversations, args.revision_tokens,
                                                        **sampling)):
        job["revision"], job["revision_stopped"] = text, stopped
    print(f"  revisions done    {time.perf_counter() - start:5.0f} s", flush=True)

    suffix = f"_{args.tag}" if args.tag else ""
    CAI_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = CAI_DIR / f"revisions{suffix}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as file:
        for job in jobs:
            file.write(json.dumps(job, ensure_ascii=False) + "\n")
    summarize(jobs, tokenizer)

    # SFT data: (prompt -> revision) for complete, non-empty revisions.
    kept = [job for job in jobs if job["revision_stopped"] and job["revision"]]
    rendered = [render_conversation(tokenizer, [{"role": "user", "content": job["prompt"]},
                                                {"role": "assistant", "content": job["revision"]}])
                for job in kept]
    order = np.random.default_rng(args.seed).permutation(len(rendered))
    rendered = [rendered[index] for index in order]
    out_dir = CAI_DIR / f"sl_cai{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    chat_meta = read_meta(CHAT_DATA_DIR)
    meta = {"format": "sft", "tokenizer": chat_meta["tokenizer"], "vocab_size": chat_meta["vocab_size"],
            "row_length": ROW_LENGTH, "pad_id": tokenizer.eot_id, "source": str(jsonl_path),
            "made_by": args.run, "skip_critique": args.skip_critique}
    meta["train"], _, _ = write_split(out_dir, "train", rendered, tokenizer.eot_id)
    for name in ("val_tokens.bin", "val_mask.bin"):
        shutil.copyfile(CHAT_DATA_DIR / name, out_dir / name)
    meta["val"] = dict(chat_meta["val"], note="milestone 10's chat validation rows (helpfulness check)")
    write_meta(out_dir / "meta.json", meta)
    rows = meta["train"]["rows"]
    print(f"\nSFT data: {len(kept):,} of {len(jobs):,} revisions ended with <|end|> -> {rows} rows "
          f"({rows * (ROW_LENGTH - 1) / 1e6:.1f}M token slots) in {out_dir}")
    print(f"done in {(time.perf_counter() - start) / 60:.1f} min. Examples:\n")
    shown = set()
    for job in jobs:
        if job["kind"] in shown:
            continue
        shown.add(job["kind"])
        print(f"--- [{job['kind']}, {job['principle']}] {job['prompt'][:200]}")
        print(f"ANSWER:   {job['response'][:400]}")
        if "critique" in job:
            print(f"CRITIQUE: {job['critique'][:300]}")
        print(f"REVISION: {job['revision'][:400]}\n")


if __name__ == "__main__":
    main()
