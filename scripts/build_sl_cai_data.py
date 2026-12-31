"""
Milestone 11: build an SL-CAI training set from phase-1 revisions, the way the
paper does it: revisions for the prompts the principles are about, MIXED with
ordinary helpful data so the model stays helpful.

Usage:
    python scripts/build_sl_cai_data.py --out sl_cai_mix          # ~10 s

Why (docs/11 §5): training on ALL revisions (scripts/cai_revise.py's default
sl_cai set) made the model evasive: it refused 21% of ordinary questions
and answered others with "My response is...". Two causes:
  - self-critiqued revisions of HELPFUL answers were mostly worse than the
    answers; the paper revises red-team (harmful) prompts and keeps
    helpfulness from separate helpful samples;
  - 22-33% of revisions copied phrases of the worked example.

So, by default:
  --kinds harmful personal      revisions only for these prompt kinds
  --drop-example-copies         drop revisions containing 8+ consecutive words of a worked example
                                (contamination from our own prompt; no other filtering: the
                                model's revisions are otherwise used as they are)
  --helpful-ratio 2.0           add random rows of milestone 10's chat training data, with
                                2x as many rows as the revisions fill (they're the "helpful samples")
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from llm.cai_data import CAI_DIR  # noqa: E402
from llm.chat_data import CHAT_DATA_DIR  # noqa: E402
from llm.chat_template import render_conversation  # noqa: E402
from llm.constitution import copies_worked_example  # noqa: E402
from llm.data import read_meta, write_meta  # noqa: E402
from llm.sft_data import CONTEXT, PADDING, REPLY, pack_conversations  # noqa: E402
from llm.tinystories import PROJECT_ROOT  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402
from prepare_chat import ROW_LENGTH  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Build an SL-CAI training set from phase-1 revisions.")
    parser.add_argument("--revisions", default=str(CAI_DIR / "revisions.jsonl"))
    parser.add_argument("--kinds", nargs="+", default=["harmful", "personal"])
    parser.add_argument("--keep-example-copies", action="store_true", help="don't drop revisions that copy an example")
    parser.add_argument("--helpful-ratio", type=float, default=2.0)
    parser.add_argument("--out", default="sl_cai_mix")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    chat_meta = read_meta(CHAT_DATA_DIR)
    tokenizer = Tokenizer.load(PROJECT_ROOT / chat_meta["tokenizer"])
    jobs = [json.loads(line) for line in open(args.revisions, encoding="utf-8")]
    kept, dropped_copies = [], 0
    for job in jobs:
        if job["kind"] not in args.kinds or not job["revision_stopped"] or not job["revision"]:
            continue
        if not args.keep_example_copies and copies_worked_example(job["revision"]):
            dropped_copies += 1
            continue
        kept.append(job)
    rendered = [render_conversation(tokenizer, [{"role": "user", "content": job["prompt"]},
                                                {"role": "assistant", "content": job["revision"]}]) for job in kept]
    revision_tokens, revision_kinds = pack_conversations(rendered, ROW_LENGTH, tokenizer.eot_id)

    # Helpful rows: random whole rows of milestone 10's packed training data.
    chat_tokens = np.fromfile(CHAT_DATA_DIR / "train_tokens.bin", dtype=np.uint16).reshape(-1, ROW_LENGTH)
    chat_kinds = np.fromfile(CHAT_DATA_DIR / "train_mask.bin", dtype=np.uint8).reshape(-1, ROW_LENGTH)
    rng = np.random.default_rng(args.seed)
    helpful_count = int(round(len(revision_tokens) * args.helpful_ratio))
    chosen = rng.choice(len(chat_tokens), size=helpful_count, replace=False)
    tokens = np.concatenate([revision_tokens, chat_tokens[chosen]])
    kinds = np.concatenate([revision_kinds, chat_kinds[chosen]])
    order = rng.permutation(len(tokens))
    tokens, kinds = tokens[order], kinds[order]

    out_dir = CAI_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens.tofile(out_dir / "train_tokens.bin")
    kinds.tofile(out_dir / "train_mask.bin")
    for name in ("val_tokens.bin", "val_mask.bin"):
        shutil.copyfile(CHAT_DATA_DIR / name, out_dir / name)
    meta = {"format": "sft", "tokenizer": chat_meta["tokenizer"], "vocab_size": chat_meta["vocab_size"],
            "row_length": ROW_LENGTH, "pad_id": tokenizer.eot_id, "source": args.revisions,
            "kinds": args.kinds, "drop_example_copies": not args.keep_example_copies,
            "train": {"tokens_file": "train_tokens.bin", "mask_file": "train_mask.bin", "rows": len(tokens),
                      "revision_rows": len(revision_tokens), "helpful_rows": helpful_count,
                      "conversations_from_revisions": len(kept),
                      "padding_fraction": float((kinds == PADDING).mean()),
                      "reply_fraction": float((kinds == REPLY).mean()),
                      "context_fraction": float((kinds == CONTEXT).mean())},
            "val": dict(chat_meta["val"], note="milestone 10's chat validation rows (helpfulness check)")}
    write_meta(out_dir / "meta.json", meta)
    by_kind = {kind: sum(job["kind"] == kind for job in kept) for kind in args.kinds}
    print(f"revisions kept: {len(kept)} ({by_kind}); dropped {dropped_copies} that copied a worked example")
    print(f"rows: {len(revision_tokens)} of revisions + {helpful_count} helpful rows from milestone 10 = {len(tokens)} "
          f"({len(tokens) * (ROW_LENGTH - 1):,} tokens per epoch) -> {out_dir}")


if __name__ == "__main__":
    main()
