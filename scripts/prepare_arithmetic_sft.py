"""
Milestone 12: a "cold start" SFT set of correctly answered arithmetic problems.

Usage:
    python scripts/prepare_arithmetic_sft.py            # ~10 s -> D:/llm-data/arithmetic_sft

DeepSeek-R1 does not start RL from the raw model: it first fine-tunes on a
few thousand well-formatted examples ("cold start"), so RL begins from a
model that already answers in the right shape. Here the examples are
generated problems with their correct answers, written by script:

    user:      What is 47 + 38?
    assistant: 47 + 38 = 85.

This also answers DeepSeek's own question for small models: is it better
to SHOW the right answers (supervised, here from a perfect teacher: the
script) or to let the model find them by trial and error (RL)? The R1
paper reports that for small models, distillation from a stronger model
beats RL on their own.

The arithmetic conversations are mixed 1:1 (by rows) with milestone 10's
chat rows, so the model keeps chatting. Validation = milestone 10's chat
validation rows (reply loss).
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from llm.arithmetic import LEVELS, make_problem  # noqa: E402
from llm.chat_data import CHAT_DATA_DIR  # noqa: E402
from llm.chat_template import render_conversation  # noqa: E402
from llm.data import read_meta, write_meta  # noqa: E402
from llm.data_mix import DATA_ROOT  # noqa: E402
from llm.sft_data import CONTEXT, PADDING, REPLY, pack_conversations  # noqa: E402
from llm.tinystories import PROJECT_ROOT  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402
from prepare_chat import ROW_LENGTH  # noqa: E402

ANSWER_TEMPLATES = [
    "{a} {op} {b} = {answer}.",
    "{a} {op} {b} = {answer}",
    "The answer is {answer}.",
    "{a} {op} {b} equals {answer}.",
]
OUT_DIR = DATA_ROOT / "arithmetic_sft"
TRAIN_SEED = 777          # different from GRPO's training seeds and the evaluation seed (1234)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Cold-start SFT data: arithmetic with correct answers.")
    parser.add_argument("--problems", type=int, default=10000)
    parser.add_argument("--chat-ratio", type=float, default=1.0, help="M10 chat rows per arithmetic row")
    args = parser.parse_args()

    chat_meta = read_meta(CHAT_DATA_DIR)
    tokenizer = Tokenizer.load(PROJECT_ROOT / chat_meta["tokenizer"])
    rng = random.Random(TRAIN_SEED)
    rendered = []
    for _ in range(args.problems):
        problem = make_problem(rng.choice(sorted(LEVELS)), rng)
        answer = rng.choice(ANSWER_TEMPLATES).format(a=problem.a, op=problem.op, b=problem.b, answer=problem.answer)
        rendered.append(render_conversation(tokenizer, [{"role": "user", "content": problem.text},
                                                        {"role": "assistant", "content": answer}]))
    arithmetic_tokens, arithmetic_kinds = pack_conversations(rendered, ROW_LENGTH, tokenizer.eot_id)

    chat_tokens = np.fromfile(CHAT_DATA_DIR / "train_tokens.bin", dtype=np.uint16).reshape(-1, ROW_LENGTH)
    chat_kinds = np.fromfile(CHAT_DATA_DIR / "train_mask.bin", dtype=np.uint8).reshape(-1, ROW_LENGTH)
    numpy_rng = np.random.default_rng(TRAIN_SEED)
    chat_count = int(round(len(arithmetic_tokens) * args.chat_ratio))
    chosen = numpy_rng.choice(len(chat_tokens), size=chat_count, replace=False)
    tokens = np.concatenate([arithmetic_tokens, chat_tokens[chosen]])
    kinds = np.concatenate([arithmetic_kinds, chat_kinds[chosen]])
    order = numpy_rng.permutation(len(tokens))
    tokens, kinds = tokens[order], kinds[order]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokens.tofile(OUT_DIR / "train_tokens.bin")
    kinds.tofile(OUT_DIR / "train_mask.bin")
    for name in ("val_tokens.bin", "val_mask.bin"):
        shutil.copyfile(CHAT_DATA_DIR / name, OUT_DIR / name)
    write_meta(OUT_DIR / "meta.json", {
        "format": "sft", "tokenizer": chat_meta["tokenizer"], "vocab_size": chat_meta["vocab_size"],
        "row_length": ROW_LENGTH, "pad_id": tokenizer.eot_id,
        "train": {"tokens_file": "train_tokens.bin", "mask_file": "train_mask.bin", "rows": len(tokens),
                  "arithmetic_problems": args.problems, "arithmetic_rows": len(arithmetic_tokens),
                  "chat_rows": chat_count, "padding_fraction": float((kinds == PADDING).mean()),
                  "reply_fraction": float((kinds == REPLY).mean()),
                  "context_fraction": float((kinds == CONTEXT).mean())},
        "val": dict(chat_meta["val"], note="milestone 10's chat validation rows (helpfulness check)"),
    })
    print(f"{args.problems:,} problems -> {len(arithmetic_tokens)} rows, + {chat_count} M10 chat rows = {len(tokens)} "
          f"rows ({len(tokens) * (ROW_LENGTH - 1):,} tokens per epoch) -> {OUT_DIR}")
    print(f"example: {tokenizer.decode(rendered[0][0])!r}")


if __name__ == "__main__":
    main()
