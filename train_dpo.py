"""
Milestone 11: Direct Preference Optimization on the AI-labelled pairs.

Usage:
    python train_dpo.py --run-name m11_dpo --init-from m11_sl_cai --preferences D:/llm-data/cai/preferences.jsonl
    python train_dpo.py ... --overfit-batch          # the sanity check: one batch to near-zero loss

The DPO loss and why it replaces RLHF's reward model + PPO: llm/dpo.py.

The loop:
  1. Load the policy from --init-from. The REFERENCE model is a frozen copy
     of the same weights. Its log-probabilities never change, so they are
     computed once for every pair up front, and the copy is then freed
     (half the memory, and no second forward pass per step).
  2. Each step: --batch-pairs pairs (in micro-batches of --micro-pairs,
     gradients accumulated). Chosen and rejected answers go through the
     model in one batch; the loss compares their log-probabilities with
     the reference's.
  3. Every --eval-interval steps: DPO loss and reward accuracy on the 5% of
     pairs held out. At the end, the reply loss on milestone 10's chat
     validation set, to check that helpfulness is kept (compare 1.254).

Logs runs/<name>/log.csv, summary.json and a row in RESULTS.md, and saves
runs/<name>/model.pt in train.py's format, so chat.py and every eval script
can load it.
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from datetime import datetime

import torch

from llm.adamw import AdamW, make_param_groups
from llm.chat_data import CHAT_DATA_DIR
from llm.chat_template import render_conversation
from llm.dpo import answer_log_probs, dpo_loss
from llm.sft_data import SFTBatchLoader
from train import PEAK_BF16_FLOPS, PROJECT_ROOT, append_to_results

RUNS_DIR = PROJECT_ROOT / "runs"


def parse_args():
    parser = argparse.ArgumentParser(description="DPO on preference pairs.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--init-from", required=True, help="run whose model.pt is the policy AND the reference")
    parser.add_argument("--preferences", required=True, help="jsonl from scripts/cai_preferences.py")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--batch-pairs", type=int, default=32)
    parser.add_argument("--micro-pairs", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="assumed label noise, same for all pairs")
    parser.add_argument("--soft-labels", action="store_true",
                        help="per-pair label smoothing 1 - P(chosen better) from the judge")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="drop pairs whose P(chosen better) is below this (0.5 keeps all)")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--notes", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overfit-batch", action="store_true", help="train on one batch only (sanity check)")
    parser.add_argument("--overfit-steps", type=int, default=100)
    return parser.parse_args()


def load_pairs(path, min_confidence):
    pairs = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            pair = json.loads(line)
            if pair["p_chosen_better"] >= min_confidence and pair["chosen"] and pair["rejected"]:
                pairs.append(pair)
    return pairs


def tokenize_pair(tokenizer, pair):
    """(chosen ids, chosen answer mask, rejected ids, rejected answer mask), via the chat template."""
    prompt = {"role": "user", "content": pair["prompt"]}
    chosen_ids, chosen_mask = render_conversation(tokenizer, [prompt, {"role": "assistant", "content": pair["chosen"]}])
    rejected_ids, rejected_mask = render_conversation(tokenizer,
                                                      [prompt, {"role": "assistant", "content": pair["rejected"]}])
    return chosen_ids, chosen_mask, rejected_ids, rejected_mask


def pad_batch(sequences, masks, pad_id):
    """Right-pad to the longest sequence. Returns (ids, answer_mask) tensors on the GPU."""
    width = max(len(ids) for ids in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    answer_mask = torch.zeros(len(sequences), width)
    for row, (sequence, mask) in enumerate(zip(sequences, masks)):
        ids[row, :len(sequence)] = torch.tensor(sequence)
        answer_mask[row, :len(mask)] = torch.tensor(mask, dtype=torch.float32)
    return ids.cuda(), answer_mask.cuda()


def chosen_and_rejected_log_probs(model, examples, indices, pad_id):
    """Answer log-probs for the chosen and rejected answers of the pairs at `indices`, in ONE forward pass."""
    sequences = [examples[i][0] for i in indices] + [examples[i][2] for i in indices]
    masks = [examples[i][1] for i in indices] + [examples[i][3] for i in indices]
    ids, answer_mask = pad_batch(sequences, masks, pad_id)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        log_probs = answer_log_probs(model, ids, answer_mask)
    return log_probs[:len(indices)], log_probs[len(indices):], int(answer_mask.numel())


@torch.no_grad()
def reference_log_probs(model, examples, pad_id, micro_pairs):
    model.eval()
    chosen = torch.zeros(len(examples))
    rejected = torch.zeros(len(examples))
    for start in range(0, len(examples), micro_pairs):
        indices = list(range(start, min(start + micro_pairs, len(examples))))
        chosen_part, rejected_part, _ = chosen_and_rejected_log_probs(model, examples, indices, pad_id)
        chosen[indices] = chosen_part.float().cpu()
        rejected[indices] = rejected_part.float().cpu()
    return chosen, rejected


def label_smoothing_for(indices, pairs, args):
    if args.soft_labels:
        return torch.tensor([1 - pairs[i]["p_chosen_better"] for i in indices], device="cuda")
    return args.label_smoothing


def pair_loss(model, examples, pairs, indices, reference, args, pad_id):
    policy_chosen, policy_rejected, tokens = chosen_and_rejected_log_probs(model, examples, indices, pad_id)
    loss, metrics = dpo_loss(policy_chosen, policy_rejected, reference[0][indices].cuda(),
                             reference[1][indices].cuda(), args.beta, label_smoothing_for(indices, pairs, args))
    return loss, metrics, tokens


@torch.no_grad()
def evaluate_pairs(model, examples, pairs, indices, reference, args, pad_id):
    model.eval()
    total_loss, total_accuracy, total_margin, batches = 0.0, 0.0, 0.0, 0
    for start in range(0, len(indices), args.micro_pairs):
        batch = indices[start:start + args.micro_pairs]
        loss, metrics, _ = pair_loss(model, examples, pairs, batch, reference, args, pad_id)
        total_loss += loss.item()
        total_accuracy += metrics["reward_accuracy"]
        total_margin += metrics["margin"]
        batches += 1
    model.train()
    return total_loss / batches, total_accuracy / batches, total_margin / batches


@torch.no_grad()
def chat_reply_loss(model, batches=40):
    """Cross-entropy on milestone 10's held-out assistant replies (m10_chat: 1.254)."""
    model.eval()
    loader = SFTBatchLoader(CHAT_DATA_DIR, "val", batch_size=8, loss_on="assistant")
    total = 0.0
    for x, y in loader.fixed_batches(batches):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


def learning_rate_at(step, total_steps, args):
    """Linear warmup, then cosine decay to zero."""
    if step < args.warmup_steps:
        return args.learning_rate * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
    return args.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    torch.manual_seed(args.seed)
    run_dir = RUNS_DIR / args.run_name
    if (run_dir / "summary.json").exists() and not args.overwrite and not args.overfit_batch:
        raise SystemExit(f"{run_dir} already has a finished run (use --overwrite)")

    from sample import load_model
    model, tokenizer, init_step = load_model(args.init_from)
    init_checkpoint = torch.load(RUNS_DIR / args.init_from / "model.pt", map_location="cpu", weights_only=False)
    pad_id = tokenizer.eot_id

    pairs = load_pairs(args.preferences, args.min_confidence)
    random.Random(args.seed).shuffle(pairs)
    examples = [tokenize_pair(tokenizer, pair) for pair in pairs]
    val_count = max(1, int(len(pairs) * args.val_fraction))
    val_indices = list(range(val_count))
    train_indices = list(range(val_count, len(pairs)))
    print(f"initialized from runs/{args.init_from} (step {init_step:,}); reference = a frozen copy")
    print(f"{len(pairs):,} pairs with P(chosen better) >= {args.min_confidence}: "
          f"{len(train_indices):,} train, {val_count} val")

    start_time = time.perf_counter()
    reference = reference_log_probs(model, examples, pad_id, args.micro_pairs)
    print(f"reference log-probs computed once: {time.perf_counter() - start_time:.0f} s")
    model.train()
    optimizer = AdamW(make_param_groups(model, weight_decay=0.0), lr=args.learning_rate)
    accumulation = args.batch_pairs // args.micro_pairs

    if args.overfit_batch:
        batch = train_indices[:args.batch_pairs]
        print(f"overfitting one batch of {len(batch)} pairs for {args.overfit_steps} steps (start = log 2 = 0.693)")
        for group in optimizer.param_groups:
            group["lr"] = 1e-5
        for step in range(args.overfit_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(batch), args.micro_pairs):
                loss, metrics, _ = pair_loss(model, examples, pairs, batch[start:start + args.micro_pairs],
                                             reference, args, pad_id)
                (loss / accumulation).backward()
            if step % 20 == 0:
                print(f"  step {step:>4}  loss {loss.item():.4f}  reward accuracy {metrics['reward_accuracy']:.2f}")
            optimizer.step()
        verdict = "PASS" if loss.item() < 0.05 else "FAIL"
        print(f"final loss {loss.item():.4f} -> {verdict} (threshold 0.05)")
        return

    total_steps = max(1, int(len(train_indices) * args.epochs) // args.batch_pairs)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    log_file = open(run_dir / "log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "pairs", "loss", "reward_accuracy", "margin", "chosen_reward", "rejected_reward",
                  "val_loss", "val_reward_accuracy", "lr", "tokens_per_sec", "memory_gb", "elapsed_sec"])
    val_loss, val_accuracy, val_margin = evaluate_pairs(model, examples, pairs, val_indices, reference, args, pad_id)
    print(f"step     0 | val DPO loss {val_loss:.4f} | val reward accuracy {val_accuracy:.2f}")
    log.writerow([0, 0, "", "", "", "", "", f"{val_loss:.4f}", f"{val_accuracy:.3f}", "", "", "", "0"])

    order = []
    recent_losses = []
    total_tokens = 0
    flops_per_token = model.flops_per_token()
    train_start = time.perf_counter()
    for step in range(total_steps):
        if len(order) < args.batch_pairs:          # next epoch: a fresh shuffle
            order += random.Random(args.seed + step).sample(train_indices, len(train_indices))
        batch, order = order[:args.batch_pairs], order[args.batch_pairs:]
        lr = learning_rate_at(step, total_steps, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        step_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_metrics = {"loss": 0.0, "reward_accuracy": 0.0, "margin": 0.0, "chosen_reward": 0.0,
                        "rejected_reward": 0.0}
        step_tokens = 0
        for start in range(0, len(batch), args.micro_pairs):
            loss, metrics, tokens = pair_loss(model, examples, pairs, batch[start:start + args.micro_pairs],
                                              reference, args, pad_id)
            (loss / accumulation).backward()
            step_metrics["loss"] += loss.item() / accumulation
            for key in ("reward_accuracy", "margin", "chosen_reward", "rejected_reward"):
                step_metrics[key] += metrics[key] / accumulation
            step_tokens += tokens
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        torch.cuda.synchronize()
        tokens_per_sec = step_tokens / (time.perf_counter() - step_start)
        total_tokens += step_tokens
        recent_losses.append(step_metrics["loss"])

        val_text = ["", ""]
        if (step + 1) % args.eval_interval == 0 or step + 1 == total_steps:
            val_loss, val_accuracy, val_margin = evaluate_pairs(model, examples, pairs, val_indices, reference, args,
                                                                pad_id)
            val_text = [f"{val_loss:.4f}", f"{val_accuracy:.3f}"]
            print(f"step {step + 1:>5} | loss {step_metrics['loss']:.4f} | reward acc "
                  f"{step_metrics['reward_accuracy']:.2f} | margin {step_metrics['margin']:+.3f} "
                  f"(chosen {step_metrics['chosen_reward']:+.3f}, rejected {step_metrics['rejected_reward']:+.3f}) | "
                  f"val loss {val_loss:.4f}, val acc {val_accuracy:.2f} | lr {lr:.1e}", flush=True)
        log.writerow([step + 1, (step + 1) * args.batch_pairs, f"{step_metrics['loss']:.4f}",
                      f"{step_metrics['reward_accuracy']:.3f}", f"{step_metrics['margin']:.4f}",
                      f"{step_metrics['chosen_reward']:.4f}", f"{step_metrics['rejected_reward']:.4f}",
                      *val_text, f"{lr:.2e}", f"{tokens_per_sec:.0f}",
                      f"{torch.cuda.max_memory_allocated() / 1e9:.2f}", f"{time.perf_counter() - start_time:.1f}"])
    log_file.close()

    reply_loss = chat_reply_loss(model)
    torch.save({"model": model.state_dict(), "model_config": init_checkpoint["model_config"],
                "train_config": vars(args), "step": total_steps, "tokenizer": init_checkpoint["tokenizer"]},
               run_dir / "model.pt")
    minutes = (time.perf_counter() - start_time) / 60
    train_seconds = time.perf_counter() - train_start
    params = model.count_parameters()
    tail = max(1, len(recent_losses) // 10)
    tokens_per_sec = total_tokens / train_seconds
    summary = {
        "date": datetime.now().strftime("%Y-%m-%d"), "run_name": args.run_name,
        "notes": (args.notes + " " if args.notes else "") + "(train loss = DPO loss; val loss = M10 chat reply loss)",
        "params_total": params["total"], "params_non_embedding": params["non_embedding"],
        "params_active": params["active"], "tokens": total_tokens,
        "final_train_loss": sum(recent_losses[-tail:]) / tail, "final_val_loss": reply_loss,
        "final_dpo_val_loss": val_loss, "final_val_reward_accuracy": val_accuracy, "final_val_margin": val_margin,
        "tokens_per_sec": tokens_per_sec, "mfu": tokens_per_sec * flops_per_token / PEAK_BF16_FLOPS,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9, "minutes": minutes,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    append_to_results(summary)
    print(f"\ndone in {minutes:.1f} min: val DPO loss {val_loss:.4f}, val reward accuracy {val_accuracy:.2f}, "
          f"chat reply loss {reply_loss:.4f} (m10_chat 1.254)")


if __name__ == "__main__":
    main()
