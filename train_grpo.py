"""
Milestone 12: GRPO on generated arithmetic problems (reward = the answer is right).

Usage:
    python train_grpo.py --run-name m12_grpo --init-from m10_chat            # ~15-20 min with the defaults

Each step:
  1. draw --prompts-per-step problems (levels from --levels, training seeds,
     never the evaluation seed);
  2. ROLLOUTS: the policy writes --group-size answers to each, at temperature
     1.0 (batched generation, llm/sampling.generate_batch);
  3. REWARDS from the checker (llm/arithmetic.reward), then group-relative
     advantages (llm/grpo.group_advantages);
  4. log-probs of every answer token under the policy (with gradients) and
     under the frozen reference (m10_chat, no gradients); the GRPO loss with
     clipping and the KL penalty (llm/grpo.grpo_loss); one AdamW step
     (or --inner-updates steps on the same rollouts, the clipped-ratio case).
Every --eval-interval steps: greedy accuracy per level on held-out problems.
At the end: milestone 10's chat reply loss (did chatting survive? m10_chat 1.254
on train.py's batches, 1.270 on eval scripts' 40 batches).

Logs runs/<name>/log.csv, summary.json and a row in RESULTS.md, and saves
runs/<name>/model.pt in train.py's format (chat.py and all eval scripts load it).
"""

import argparse
import copy
import csv
import json
import random
import sys
import time
from datetime import datetime

import torch

from chat import clean_reply
from llm.adamw import AdamW, make_param_groups
from llm.arithmetic import LEVELS, make_problem, make_problems, reward
from llm.chat_template import END_TOKEN, render_prompt, special_id
from llm.grpo import group_advantages, grpo_loss, token_log_probs
from llm.sampling import generate_batch
from train import PEAK_BF16_FLOPS, PROJECT_ROOT, append_to_results
from train_dpo import chat_reply_loss

RUNS_DIR = PROJECT_ROOT / "runs"
EVAL_SEED = 1234      # the same held-out problems as scripts/eval_arithmetic.py


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO on arithmetic.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--init-from", default="m10_chat", help="run whose model.pt is the policy AND the reference")
    parser.add_argument("--levels", default="1,2,3,4,5,6", help="difficulty levels to train on (llm/arithmetic.py)")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=3e-6)
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty weight")
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--inner-updates", type=int, default=1, help="optimizer steps per batch of rollouts")
    parser.add_argument("--loss-norm", default="sequence", choices=["sequence", "token"])
    parser.add_argument("--micro-batch", type=int, default=64, help="sequences per forward/backward pass")
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-per-level", type=int, default=30)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--notes", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def rollout(model, tokenizer, problems, group_size, max_new_tokens, temperature):
    """
    group_size answers per problem. Returns (sequences, answer_masks, rewards, stopped, lengths):
    each sequence = prompt + answer (+ <|end|> if the model stopped), with a mask
    marking the answer tokens (the stop token included: stopping is a choice too).
    """
    end_id = special_id(tokenizer, END_TOKEN)
    prompts = [render_prompt(tokenizer, [{"role": "user", "content": problem.text}]) for problem in problems]
    repeated_prompts = [prompt for prompt in prompts for _ in range(group_size)]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = generate_batch(model, repeated_prompts, max_new_tokens, temperature=temperature,
                                 stop_token_id=end_id)
    sequences, masks, rewards, stopped_flags, lengths = [], [], [], [], []
    for index, (new_ids, stopped) in enumerate(outputs):
        problem = problems[index // group_size]
        answer = new_ids + ([end_id] if stopped else [])
        prompt = repeated_prompts[index]
        sequences.append(prompt + answer)
        masks.append([0] * len(prompt) + [1] * len(answer))
        rewards.append(reward(problem, clean_reply(tokenizer, new_ids)))
        stopped_flags.append(stopped)
        lengths.append(len(new_ids))
    return sequences, masks, torch.tensor(rewards), stopped_flags, lengths


def pad(sequences, masks, pad_id):
    """Right-pad. Returns ids (B, T) and the answer mask shifted to targets, (B, T - 1)."""
    width = max(len(sequence) for sequence in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros(len(sequences), width)
    for row, (sequence, row_mask) in enumerate(zip(sequences, masks)):
        ids[row, :len(sequence)] = torch.tensor(sequence)
        mask[row, :len(row_mask)] = torch.tensor(row_mask, dtype=torch.float32)
    return ids.cuda(), mask[:, 1:].cuda()


@torch.no_grad()
def log_probs_no_grad(model, ids, micro_batch):
    parts = []
    for start in range(0, ids.size(0), micro_batch):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            parts.append(token_log_probs(model, ids[start:start + micro_batch]))
    return torch.cat(parts)


@torch.no_grad()
def greedy_accuracy(model, tokenizer, problems, max_new_tokens):
    """Greedy accuracy per level on held-out problems, batched."""
    end_id = special_id(tokenizer, END_TOKEN)
    prompts = [render_prompt(tokenizer, [{"role": "user", "content": problem.text}]) for problem in problems]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = generate_batch(model, prompts, max_new_tokens, temperature=0, stop_token_id=end_id)
    by_level = {}
    for problem, (new_ids, _) in zip(problems, outputs):
        by_level.setdefault(problem.level, []).append(reward(problem, clean_reply(tokenizer, new_ids)))
    return {level: sum(values) / len(values) for level, values in sorted(by_level.items())}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    torch.manual_seed(args.seed)
    run_dir = RUNS_DIR / args.run_name
    if (run_dir / "summary.json").exists() and not args.overwrite:
        raise SystemExit(f"{run_dir} already has a finished run (use --overwrite)")

    from sample import load_model
    model, tokenizer, init_step = load_model(args.init_from)
    init_checkpoint = torch.load(RUNS_DIR / args.init_from / "model.pt", map_location="cpu", weights_only=False)
    reference = copy.deepcopy(model).eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    optimizer = AdamW(make_param_groups(model, weight_decay=0.0), lr=args.learning_rate)
    levels = [int(level) for level in args.levels.split(",")]
    eval_problems = make_problems(sorted(LEVELS), args.eval_per_level, EVAL_SEED)
    rng = random.Random(args.seed + 1)          # training problems; the eval seed is never used here
    pad_id = tokenizer.eot_id
    rollouts_per_step = args.prompts_per_step * args.group_size
    print(f"initialized from runs/{args.init_from} (step {init_step:,}); reference = a frozen copy")
    print(f"{args.steps} steps x {args.prompts_per_step} problems x {args.group_size} answers = "
          f"{args.steps * rollouts_per_step:,} rollouts; levels {levels}; lr {args.learning_rate}, beta {args.beta}")

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    log_file = open(run_dir / "log.csv", "w", newline="")
    log = csv.writer(log_file)
    level_columns = [f"eval_level{level}" for level in sorted(LEVELS)]
    log.writerow(["step", "rollouts", "reward", "no_signal_groups", "answer_length", "stop_rate", "kl",
                  "clipped_fraction", "loss", "grad_norm", "eval_mean", *level_columns, "seconds_per_step",
                  "memory_gb", "elapsed_sec"])

    def evaluate_and_log(step, train_row):
        accuracy = greedy_accuracy(model, tokenizer, eval_problems, args.max_new_tokens)
        mean = sum(accuracy.values()) / len(accuracy)
        print(f"step {step:>4} | held-out greedy accuracy {mean:.0%}: "
              + " ".join(f"L{level} {value:.0%}" for level, value in accuracy.items()), flush=True)
        log.writerow(train_row[:10] + [f"{mean:.3f}"] + [f"{accuracy[level]:.3f}" for level in sorted(LEVELS)]
                     + train_row[10:])
        return accuracy

    start_time = time.perf_counter()
    first_accuracy = evaluate_and_log(0, [0, 0, "", "", "", "", "", "", "", "", "", "", "0"])
    recent_rewards = []
    total_tokens = 0
    flops_per_token = model.flops_per_token()
    for step in range(1, args.steps + 1):
        step_start = time.perf_counter()
        problems = [make_problem(rng.choice(levels), rng) for _ in range(args.prompts_per_step)]
        model.eval()
        sequences, masks, rewards, stopped, lengths = rollout(model, tokenizer, problems, args.group_size,
                                                              args.max_new_tokens, args.temperature)
        advantages = group_advantages(rewards, args.group_size).cuda()
        grouped = rewards.view(-1, args.group_size)
        no_signal = (grouped.max(dim=1).values == grouped.min(dim=1).values).float().mean().item()
        ids, answer_mask = pad(sequences, masks, pad_id)
        reference_log_probs = log_probs_no_grad(reference, ids, args.micro_batch)
        old_log_probs = log_probs_no_grad(model, ids, args.micro_batch) if args.inner_updates > 1 else None

        model.train()
        batch_size = ids.size(0)
        total_answer_tokens = answer_mask.sum().clamp(min=1)
        for _ in range(args.inner_updates):
            optimizer.zero_grad(set_to_none=True)
            step_loss, step_kl, step_clipped = 0.0, 0.0, 0.0
            for start in range(0, batch_size, args.micro_batch):
                end = min(start + args.micro_batch, batch_size)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    log_probs = token_log_probs(model, ids[start:end])
                old = old_log_probs[start:end] if old_log_probs is not None else log_probs.detach()
                loss, metrics = grpo_loss(log_probs, old, reference_log_probs[start:end], advantages[start:end],
                                          answer_mask[start:end], args.clip_eps, args.beta, args.loss_norm)
                # Weight each micro-batch so the sum equals the loss over the whole batch.
                if args.loss_norm == "sequence":
                    weight = (end - start) / batch_size
                else:
                    weight = (answer_mask[start:end].sum() / total_answer_tokens).item()
                (loss * weight).backward()
                step_loss += loss.item() * weight
                step_kl += metrics["kl"] * weight
                step_clipped += metrics["clipped_fraction"] * weight
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
            optimizer.step()

        torch.cuda.synchronize()
        seconds = time.perf_counter() - step_start
        total_tokens += int(ids.numel())
        mean_reward = rewards.mean().item()
        recent_rewards.append(mean_reward)
        train_row = [step, step * rollouts_per_step, f"{mean_reward:.4f}", f"{no_signal:.3f}",
                     f"{sum(lengths) / len(lengths):.1f}", f"{sum(stopped) / len(stopped):.3f}", f"{step_kl:.5f}",
                     f"{step_clipped:.4f}", f"{step_loss:.5f}", f"{grad_norm:.4f}",
                     f"{seconds:.2f}", f"{torch.cuda.max_memory_allocated() / 1e9:.2f}",
                     f"{time.perf_counter() - start_time:.1f}"]
        if step % 10 == 0:
            window = recent_rewards[-10:]
            print(f"step {step:>4} | reward {sum(window) / len(window):.3f} | no-signal groups {no_signal:.0%} | "
                  f"length {sum(lengths) / len(lengths):5.1f} | stops {sum(stopped) / len(stopped):.0%} | "
                  f"KL {step_kl:.4f} | {seconds:.1f} s/step", flush=True)
        if step % args.eval_interval == 0 or step == args.steps:
            final_accuracy = evaluate_and_log(step, train_row)
        else:
            log.writerow(train_row[:10] + [""] * (1 + len(LEVELS)) + train_row[10:])
    log_file.close()

    reply_loss = chat_reply_loss(model)
    torch.save({"model": model.state_dict(), "model_config": init_checkpoint["model_config"],
                "train_config": vars(args), "step": args.steps, "tokenizer": init_checkpoint["tokenizer"]},
               run_dir / "model.pt")
    minutes = (time.perf_counter() - start_time) / 60
    params = model.count_parameters()
    tail = max(1, len(recent_rewards) // 10)
    tokens_per_sec = total_tokens / (minutes * 60)
    summary = {
        "date": datetime.now().strftime("%Y-%m-%d"), "run_name": args.run_name,
        "notes": (args.notes + " " if args.notes else "")
                 + "(train loss column = final mean reward; val loss = M10 chat reply loss)",
        "params_total": params["total"], "params_non_embedding": params["non_embedding"],
        "params_active": params["active"], "tokens": total_tokens,
        "final_train_loss": sum(recent_rewards[-tail:]) / tail, "final_val_loss": reply_loss,
        "eval_accuracy_start": first_accuracy, "eval_accuracy_end": final_accuracy,
        "tokens_per_sec": tokens_per_sec, "mfu": tokens_per_sec * flops_per_token / PEAK_BF16_FLOPS,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9, "minutes": minutes,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    append_to_results(summary)
    start_mean = sum(first_accuracy.values()) / len(first_accuracy)
    end_mean = sum(final_accuracy.values()) / len(final_accuracy)
    print(f"\ndone in {minutes:.1f} min: held-out greedy accuracy {start_mean:.0%} -> {end_mean:.0%}, "
          f"chat reply loss {reply_loss:.4f} (m10_chat 1.270 on these batches)")


if __name__ == "__main__":
    main()
