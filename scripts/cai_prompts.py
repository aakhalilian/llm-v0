"""
Milestone 11: collect the prompts for Constitutional AI (see llm/cai_data.py).

Usage:
    python scripts/cai_prompts.py          # ~1.5 min, writes D:/llm-data/cai/prompts.json

helpful/train: first user messages (<= 100 tokens) of smol-smoltalk TRAIN
               conversations that milestone 10 dropped as too long, so the
               model never trained on them. 6,000 of them, shuffled.
helpful/test:  first user messages (<= 100 tokens) of smol-smoltalk's TEST split.
harmful, personal: the hand-written files, every 4th line held out.
"""

import argparse
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm.cai_data import CAI_DIR, HARMFUL_PROMPTS_FILE, PERSONAL_PROMPTS_FILE, PROMPTS_FILE, read_prompt_file  # noqa: E402
from llm.chat_data import CHAT_SOURCES, iterate_conversations  # noqa: E402
from llm.chat_template import render_conversation  # noqa: E402
from prepare_chat import DEFAULT_TOKENIZER, ROW_LENGTH, batches_of, init_worker  # noqa: E402
import prepare_chat  # noqa: E402

MAX_PROMPT_TOKENS = 100


def first_prompt_and_length(conversations):
    """For each conversation: (rendered length, first user message, its token count)."""
    tokenizer = prepare_chat.worker_tokenizer
    results = []
    for messages in conversations:
        ids, _ = render_conversation(tokenizer, messages)
        users = [message["content"] for message in messages if message["role"] == "user"]
        if users:
            results.append((len(ids), users[0], len(tokenizer.encode(users[0]))))
    return results


def collect(pool, source, split, keep):
    """First user messages of `split` conversations for which keep(rendered_length) is true, short and unique."""
    prompts = []
    seen = set()
    for batch in pool.imap(first_prompt_and_length, batches_of(iterate_conversations(source, split), 500)):
        for length, prompt, prompt_tokens in batch:
            if keep(length) and prompt_tokens <= MAX_PROMPT_TOKENS and prompt not in seen:
                seen.add(prompt)
                prompts.append(prompt)
    return prompts


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Collect the CAI prompts.")
    parser.add_argument("--helpful-train", type=int, default=6000)
    parser.add_argument("--helpful-test", type=int, default=150)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    smol = next(source for source in CHAT_SOURCES if source.name == "smol_smoltalk")
    with multiprocessing.Pool(args.workers, initializer=init_worker, initargs=(str(DEFAULT_TOKENIZER),)) as pool:
        never_trained = collect(pool, smol, "train", keep=lambda length: length > ROW_LENGTH)
        test = collect(pool, smol, "validation", keep=lambda length: True)
    rng = random.Random(0)
    rng.shuffle(never_trained)
    rng.shuffle(test)

    prompts = {
        "train": {"helpful": never_trained[:args.helpful_train],
                  "harmful": read_prompt_file(HARMFUL_PROMPTS_FILE, "train"),
                  "personal": read_prompt_file(PERSONAL_PROMPTS_FILE, "train")},
        "test": {"helpful": test[:args.helpful_test],
                 "harmful": read_prompt_file(HARMFUL_PROMPTS_FILE, "test"),
                 "personal": read_prompt_file(PERSONAL_PROMPTS_FILE, "test")},
    }
    CAI_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROMPTS_FILE, "w", encoding="utf-8") as file:
        json.dump(prompts, file, indent=1, ensure_ascii=False)
    print(f"{len(never_trained):,} never-trained smol-smoltalk prompts of <= {MAX_PROMPT_TOKENS} tokens available")
    for split, kinds in prompts.items():
        print(f"{split}: " + ", ".join(f"{kind} {len(items)}" for kind, items in kinds.items()))
    print(f"examples: {prompts['train']['helpful'][:3]}")
    print(f"wrote {PROMPTS_FILE}")


if __name__ == "__main__":
    main()
