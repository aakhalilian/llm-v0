"""
Train a GPT: pretraining (TinyStories, milestone 8.5's general text) or chat fine-tuning (milestone 10).

Usage:
    python train.py --overfit-batch                 # sanity check first: must reach ~0 loss
    python train.py --run-name baseline --notes "M3 baseline"
    python train.py --run-name small --d-model 256 --n-layer 4 --max-tokens 50e6
    python train.py --run-name with_muon --optimizer muon   # milestone 5
    python train.py --run-name moe --mlp moe --optimizer muon   # milestone 7
    python train.py --run-name mtp --mtp-depth 1 --optimizer muon   # milestone 8
    python scripts/run_experiments.py m85           # milestone 8.5: the general-text model
    python train.py --run-name m85_general --resume   # continue a run after a crash or reboot
                                                      # (needs --save-resume when it was started)
    python scripts/run_experiments.py m10           # milestone 10: chat fine-tuning (SFT) from m85_general

Every field of ModelConfig and TrainConfig (llm/config.py) is a flag:
underscores become dashes, booleans get --flag / --no-flag.

Each run writes to runs/<run_name>/:
    config.json   both configs, exactly as used
    log.csv       step, tokens, loss, val_loss, lr, tokens/sec, MFU, memory
                  (+ mtp_loss, val_mtp_loss: the MTP modules' own loss, milestone 8)
    model.pt      checkpoint (weights + configs), updated at every evaluation
    resume.pt     (with --save-resume) optimizer + data-loader state, for --resume
    summary.json  final numbers
    expert_load.csv   (MoE only) each expert's share of the routed tokens, per layer, per eval interval
and appends one row to the run log at the bottom of RESULTS.md.
"""

import argparse
import csv
import json
import math
import shutil
import sys
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import torch

from llm.config import ModelConfig, TrainConfig, config_from_dict, config_to_dict
from llm.chat_template import END_TOKEN, render_prompt, special_id
from llm.data import BatchLoader, read_meta
from llm.lr_schedule import learning_rate_at, lr_multiplier_at
from llm.model import GPT
from llm.moe import max_violation, moe_layers, read_and_reset_expert_load, total_aux_loss, update_load_balancing
from llm.mtp import total_mtp_loss
from llm.optimizers import build_optimizers, set_learning_rates
from llm.sampling import generate
from llm.sft_data import SFTBatchLoader
from llm.tokenizer import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent
# Measured by check_env.py (bf16 4096x4096 matmul). Used only for MFU.
PEAK_BF16_FLOPS = 25.6e12


# ---------------------------------------------------------------------------
# Command line: one flag per config field
# ---------------------------------------------------------------------------

def add_dataclass_flags(parser, config_class):
    """Add --field-name for every field of a config dataclass, with its default."""
    for field in fields(config_class):
        flag = "--" + field.name.replace("_", "-")
        if field.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            parser.add_argument(flag, type=field.type, default=field.default)


def build_configs(args):
    model_values = {}
    for field in fields(ModelConfig):
        model_values[field.name] = getattr(args, field.name)
    train_values = {}
    for field in fields(TrainConfig):
        train_values[field.name] = getattr(args, field.name)
    return ModelConfig(**model_values), TrainConfig(**train_values)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a GPT on TinyStories.")
    add_dataclass_flags(parser, ModelConfig)
    add_dataclass_flags(parser, TrainConfig)
    parser.add_argument("--overfit-batch", action="store_true",
                        help="sanity check: train on ONE batch until the loss is ~0, then stop")
    parser.add_argument("--overfit-steps", type=int, default=600)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing runs/<run_name>")
    parser.add_argument("--resume", action="store_true",
                        help="continue runs/<run_name> from its resume.pt (its saved configs are used; "
                             "other flags are ignored)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_val_loss(model, raw_model, val_loader, num_batches):
    """
    Average loss over the FIXED validation batches (same windows every call).
    Returns (main next-token loss, MTP loss averaged over depths or None).
    The main loss is the number every run is compared on.
    """
    model.eval()
    total = 0.0
    total_mtp = 0.0
    for x, y in val_loader.fixed_batches(num_batches):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item()
        if raw_model.mtp_losses is not None:
            total_mtp += raw_model.mtp_losses.mean().item()
    model.train()
    mtp = total_mtp / num_batches if raw_model.mtp_losses is not None else None
    return total / num_batches, mtp


def sample_text(raw_model, tokenizer, prompt_text, max_new_tokens=60, chat=False):
    """
    A short sample, to watch the model learn during training.
    chat=True (milestone 10): prompt_text is a user message, rendered with the
    chat template; the sample is the assistant's reply, up to <|end|>.
    """
    if chat:
        prompt_ids = render_prompt(tokenizer, [{"role": "user", "content": prompt_text}])
        stop_id = special_id(tokenizer, END_TOKEN)
    else:
        prompt_ids = [tokenizer.eot_id] + tokenizer.encode(prompt_text)
        stop_id = tokenizer.eot_id
    prompt = torch.tensor([prompt_ids], device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = generate(raw_model, prompt, max_new_tokens, temperature=0.8, top_k=50, stop_token_id=stop_id)
    raw_model.train()
    new_ids = output[0, len(prompt_ids):].tolist() if chat else output[0, 1:].tolist()
    if stop_id in new_ids:
        new_ids = new_ids[: new_ids.index(stop_id)]
    return tokenizer.decode(new_ids).replace("\n", " ")


def save_checkpoint(path, raw_model, model_config, train_config, step, tokenizer_path):
    torch.save({
        "model": raw_model.state_dict(),
        "model_config": config_to_dict(model_config),
        "train_config": config_to_dict(train_config),
        "step": step,
        "tokenizer": tokenizer_path,
    }, path)


def save_resume_state(path, optimizers, train_loader, step, elapsed_seconds):
    """
    Milestone 8.5: what model.pt lacks to continue training exactly where it
    stopped: each optimizer's state (AdamW's moment estimates, Muon's
    momentum), the data loader's position, and the time spent so far.
    Written to a temporary name first, so a crash mid-write can't destroy
    the previous good copy.
    """
    temp_path = path.with_suffix(".pt.partial")
    torch.save({
        "optimizers": [optimizer.state_dict() for optimizer in optimizers],
        "train_loader": train_loader.state_dict(),
        "step": step,
        "elapsed_seconds": elapsed_seconds,
    }, temp_path)
    temp_path.replace(path)


def truncate_csv_after_step(path, last_step):
    """Drop log rows written after the checkpoint we resume from (they will be redone)."""
    with open(path, newline="") as file:
        rows = list(csv.reader(file))
    kept = [rows[0]] + [row for row in rows[1:] if int(row[0]) <= last_step]
    with open(path, "w", newline="") as file:
        csv.writer(file).writerows(kept)


def format_params(summary):
    """'total / non-embedding', plus the active count when it differs (MoE)."""
    text = f"{summary['params_total'] / 1e6:.1f}M / {summary['params_non_embedding'] / 1e6:.1f}M"
    active = summary.get("params_active", summary["params_total"])
    if active != summary["params_total"]:
        text += f" ({active / 1e6:.1f}M active)"
    return text


def append_to_results(summary):
    """Append one row to the machine-written run log at the bottom of RESULTS.md."""
    results_path = PROJECT_ROOT / "RESULTS.md"
    header = "## Run log (appended automatically by train.py)"
    text = results_path.read_text(encoding="utf-8") if results_path.exists() else "# Results\n"
    if header not in text:
        text = text.rstrip("\n") + "\n\n" + header + "\n\n"
        text += "| date | run | notes | params (total / non-emb) | tokens | train loss | val loss | tok/s | MFU | peak mem | time |\n"
        text += "|---|---|---|---|---|---|---|---|---|---|---|\n"
    row = (
        f"| {summary['date']} | {summary['run_name']} | {summary['notes']} "
        f"| {format_params(summary)} "
        f"| {summary['tokens'] / 1e6:.0f}M | {summary['final_train_loss']:.3f} | {summary['final_val_loss']:.3f} "
        f"| {summary['tokens_per_sec'] / 1e3:.0f}k | {summary['mfu'] * 100:.0f}% "
        f"| {summary['peak_memory_gb']:.1f} GB | {summary['minutes']:.0f} min |\n"
    )
    results_path.write_text(text.rstrip("\n") + "\n" + row, encoding="utf-8")


# ---------------------------------------------------------------------------
# Sanity check: overfit a single batch
# ---------------------------------------------------------------------------

def overfit_one_batch(model, optimizers, train_loader, steps, grad_clip):
    """
    Train on the same batch over and over. A correct model + optimizer can
    memorize 16k tokens easily, so the loss must fall to ~0. If it doesn't,
    something is broken (masking, shapes, the optimizer, the loss), and
    training longer on real data would only hide the bug.
    """
    x, y = train_loader.next_batch()
    print(f"overfitting one batch of {x.numel():,} tokens for {steps} steps "
          f"(from random weights the start should be ~ln(vocab) = {math.log(model.config.vocab_size):.2f}; "
          f"lower with --init-from)")
    for step in range(steps + 1):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        balance_loss = total_aux_loss(model)  # MoE "aux_loss" mode only, else 0
        mtp_loss = total_mtp_loss(model)      # milestone 8, else 0
        if step % 50 == 0:
            extra = f"  (MTP {model.mtp_losses.mean().item():.4f})" if model.mtp_losses is not None else ""
            print(f"  step {step:>4}  loss {loss.item():.4f}{extra}")
        if step == steps:
            break
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        (loss + balance_loss + mtp_loss).backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        for optimizer in optimizers:
            optimizer.step()
        update_load_balancing(model)  # MoE bias update (no-op for dense models)
    final = loss.item()
    passed = final < 0.05
    print(f"final loss {final:.4f} -> {'PASS' if passed else 'FAIL'} (threshold 0.05)")
    return passed


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    # Print each line as soon as it's written, even when output goes to a file
    # or pipe (Python otherwise buffers it, and progress appears only at the end).
    # Also force UTF-8: when output is redirected to a file, Windows defaults
    # to cp1252, and an early sample containing a broken byte ("\ufffd")
    # would crash the run on its first print.
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
    args = parse_args()
    model_config, train_config = build_configs(args)
    if args.resume:
        # The run's own saved configs, not the command line: a resumed run
        # must continue with exactly the settings it started with.
        saved = json.loads((PROJECT_ROOT / "runs" / train_config.run_name / "config.json").read_text())
        model_config = config_from_dict(ModelConfig, saved["model"])
        train_config = config_from_dict(TrainConfig, saved["train"])

    # Milestone 10: fine-tuning starts from a trained model, so the model's
    # shape must be that model's, whatever the command line said.
    init_checkpoint = None
    if train_config.init_from:
        init_checkpoint = torch.load(PROJECT_ROOT / "runs" / train_config.init_from / "model.pt", map_location="cuda")
        model_config = config_from_dict(ModelConfig, init_checkpoint["model_config"])

    torch.manual_seed(train_config.seed)
    # Allow TF32 for the few float32 matmuls outside autocast (free speed on Ampere).
    torch.set_float32_matmul_precision("high")

    # --- Data -------------------------------------------------------------
    # (An absolute path like D:/llm-data/mix_bpe32768 works too: joining a
    # path with an absolute one gives the absolute one.)
    data_dir = PROJECT_ROOT / train_config.data_dir
    meta = read_meta(data_dir)
    if meta["vocab_size"] != model_config.vocab_size:
        raise ValueError(f"data has vocab {meta['vocab_size']} but model expects {model_config.vocab_size}")
    tokenizer = Tokenizer.load(PROJECT_ROOT / meta["tokenizer"])
    is_sft = train_config.data_format == "sft"
    if is_sft:
        # Milestone 10: packed chat rows. Validation always scores the replies
        # only, so runs with --sft-loss-on all and assistant compare fairly.
        if meta["row_length"] != model_config.context_length + 1:
            raise ValueError(f"SFT rows hold {meta['row_length']} tokens; model context is {model_config.context_length}")
        train_loader = SFTBatchLoader(data_dir, "train", train_config.batch_size, seed=train_config.seed,
                                      loss_on=train_config.sft_loss_on)
        val_loader = SFTBatchLoader(data_dir, "val", train_config.batch_size, loss_on="assistant")
    else:
        train_loader = BatchLoader(data_dir / meta["train"]["file"], train_config.batch_size,
                                   model_config.context_length, device="cuda", seed=train_config.seed,
                                   sampling=train_config.sampling)
        val_loader = BatchLoader(data_dir / meta["validation"]["file"], train_config.batch_size,
                                 model_config.context_length, device="cuda")

    # --- Model and optimizer ------------------------------------------------
    raw_model = GPT(model_config).cuda()
    if init_checkpoint is not None and not args.resume:
        raw_model.load_state_dict(init_checkpoint["model"])
        print(f"initialized from runs/{train_config.init_from} (step {init_checkpoint['step']:,})")
    params = raw_model.count_parameters()
    print(f"model: {params['total'] / 1e6:.2f}M parameters "
          f"({params['non_embedding'] / 1e6:.2f}M non-embedding, {params['active'] / 1e6:.2f}M active per token), "
          f"{raw_model.flops_per_token() / 1e6:.0f} MFLOPs per training token")
    if params["mtp"] > 0:
        print(f"       of which {params['mtp'] / 1e6:.2f}M in {model_config.mtp_depth} MTP module(s), "
              f"used only in training")

    # A list: [AdamW] by default, or [Muon, AdamW] with --optimizer muon
    # (each parameter belongs to exactly one of them; see llm/optimizers.py).
    optimizers = build_optimizers(raw_model, train_config)
    for optimizer in optimizers:
        count = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
        print(f"optimizer: {type(optimizer).__name__} for {count / 1e6:.2f}M parameters")

    # torch.compile returns a wrapper that shares the same parameters, so
    # training the compiled model trains raw_model too. We keep raw_model for
    # saving and sampling (variable-length inputs would trigger recompiles).
    model = torch.compile(raw_model) if train_config.compile else raw_model

    if args.overfit_batch:
        passed = overfit_one_batch(model, optimizers, train_loader, args.overfit_steps, train_config.grad_clip)
        sys.exit(0 if passed else 1)

    # --- Run directory --------------------------------------------------------
    run_dir = PROJECT_ROOT / "runs" / train_config.run_name
    start_step = 0
    elapsed_before = 0.0  # seconds spent before a resume
    if args.resume:
        # Restore the weights (model.pt) and everything else (resume.pt). Both
        # are written at the same evaluation, so they belong to the same step.
        checkpoint = torch.load(run_dir / "model.pt", map_location="cuda")
        resume_state = torch.load(run_dir / "resume.pt", map_location="cuda", weights_only=False)
        if checkpoint["step"] != resume_state["step"]:
            raise SystemExit("model.pt and resume.pt are from different steps; can't resume safely")
        raw_model.load_state_dict(checkpoint["model"])
        for optimizer, state in zip(optimizers, resume_state["optimizers"]):
            optimizer.load_state_dict(state)
        train_loader.load_state_dict(resume_state["train_loader"])
        start_step = resume_state["step"]
        elapsed_before = resume_state["elapsed_seconds"]
        for csv_name in ("log.csv", "expert_load.csv"):
            if (run_dir / csv_name).exists():
                truncate_csv_after_step(run_dir / csv_name, start_step)
        print(f"resuming {train_config.run_name} from step {start_step:,} "
              f"({elapsed_before / 3600:.1f} h already trained)")
    else:
        if run_dir.exists():
            if not args.overwrite:
                raise SystemExit(f"{run_dir} exists; pick another --run-name or pass --overwrite")
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps({
            "model": config_to_dict(model_config), "train": config_to_dict(train_config)}, indent=2))

    # One optimizer step = grad_accum_steps batches (milestone 8.5; 1 before).
    tokens_per_step = train_config.batch_size * model_config.context_length * train_config.grad_accum_steps
    total_steps = int(train_config.max_tokens // tokens_per_step)
    print(f"training {total_steps:,} steps x {tokens_per_step:,} tokens = {total_steps * tokens_per_step / 1e6:.0f}M tokens"
          + (f" ({train_config.grad_accum_steps} batches of {train_config.batch_size} per step)"
             if train_config.grad_accum_steps > 1 else ""))
    if is_sft:
        print(f"SFT: {train_loader.num_windows:,} packed rows, this run reads "
              f"{total_steps * train_config.batch_size * train_config.grad_accum_steps / train_loader.num_windows:.2f} epochs, "
              f"loss on {train_config.sft_loss_on} tokens")
    elif train_config.sampling == "epoch":
        print(f"epoch sampling: {train_loader.num_windows:,} windows in train.bin, "
              f"this run reads {total_steps * tokens_per_step / (train_loader.num_windows * model_config.context_length):.2f} epochs")
    print(f"logging to {run_dir.relative_to(PROJECT_ROOT)}\n")

    # Resuming appends to the existing logs; a new run starts them with a header.
    log_mode = "a" if args.resume else "w"
    log_file = open(run_dir / "log.csv", log_mode, newline="")
    log = csv.writer(log_file)
    if not args.resume:
        log.writerow(["step", "tokens", "loss", "val_loss", "lr", "tokens_per_sec", "mfu", "memory_gb", "elapsed_s",
                      "mtp_loss", "val_mtp_loss"])
    has_mtp = model_config.mtp_depth > 0

    # MoE: each expert's share of the routed (token, expert) pairs since the
    # previous row, one row per MoE layer per evaluation. Shares sum to 1 per row.
    has_moe = len(moe_layers(raw_model)) > 0
    if has_moe:
        expert_log_file = open(run_dir / "expert_load.csv", log_mode, newline="")
        expert_log = csv.writer(expert_log_file)
        if not args.resume:
            expert_log.writerow(["step", "layer", "max_violation"] +
                                [f"expert_{i}" for i in range(model_config.moe_routed_experts)])

    torch.cuda.reset_peak_memory_stats()
    flops_per_token = raw_model.flops_per_token()
    # Shifting the start back by the time already spent keeps "elapsed" and
    # the final minutes correct across a resume.
    start_time = time.perf_counter() - elapsed_before
    interval_start = time.perf_counter()
    # Sum of losses since the last log line, kept ON THE GPU. Calling
    # loss.item() every step would force Python to wait for the GPU each step.
    interval_loss_sum = torch.zeros((), device="cuda")
    interval_mtp_loss_sum = torch.zeros((), device="cuda")   # milestone 8: MTP modules' own loss
    interval_steps = 0
    recent_tokens_per_sec = []
    recent_train_losses = []
    val_loss = float("nan")

    for step in range(start_step, total_steps + 1):
        is_last_step = step == total_steps
        # A resumed run already evaluated and checkpointed its first step
        # (except at the very end, where the summary needs a fresh val loss).
        just_resumed = args.resume and step == start_step and not is_last_step

        # --- Evaluate, sample, checkpoint ---------------------------------
        if (step % train_config.eval_interval == 0 or is_last_step) and not just_resumed:
            val_loss, val_mtp_loss = estimate_val_loss(model, raw_model, val_loader, train_config.eval_batches)
            elapsed = time.perf_counter() - start_time
            memory_gb = torch.cuda.max_memory_allocated() / 1e9
            val_mtp_text = f"{val_mtp_loss:.4f}" if val_mtp_loss is not None else ""
            log.writerow([step, step * tokens_per_step, "", f"{val_loss:.4f}", "", "", "", f"{memory_gb:.2f}",
                          f"{elapsed:.1f}", "", val_mtp_text])
            log_file.flush()
            mtp_text = f" | MTP val loss {val_mtp_loss:.4f}" if val_mtp_loss is not None else ""
            print(f"step {step:>6} | val loss {val_loss:.4f}{mtp_text} | {elapsed / 60:.1f} min")
            if has_moe and step > 0:
                violations = []
                for layer_number, shares in enumerate(read_and_reset_expert_load(raw_model)):
                    violation = max_violation(shares)
                    violations.append(violation)
                    expert_log.writerow([step, layer_number, f"{violation:.4f}"] + [f"{share:.5f}" for share in shares])
                expert_log_file.flush()
                print(f"            expert load: busiest expert gets {1 + max(violations):.2f}x its fair share "
                      f"(worst layer), {1 + sum(violations) / len(violations):.2f}x on average")
            print(f"            sample: {sample_text(raw_model, tokenizer, train_config.sample_prompt, chat=is_sft)!r}")
            save_checkpoint(run_dir / "model.pt", raw_model, model_config, train_config, step, meta["tokenizer"])
            if train_config.save_resume:
                save_resume_state(run_dir / "resume.pt", optimizers, train_loader, step,
                                  time.perf_counter() - start_time)
        if is_last_step:
            break

        # --- One training step -------------------------------------------
        # Every group's lr = its peak lr x the schedule's factor for this step.
        set_learning_rates(optimizers, lr_multiplier_at(step, total_steps, train_config))
        lr = learning_rate_at(step, total_steps, train_config)  # AdamW's lr, for the log

        # Clear old gradients (set_to_none frees memory instead of zeroing it).
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        # grad_accum_steps forward/backward passes (1 before milestone 8.5).
        # backward() ADDS into .grad, so after the loop .grad holds the sum of
        # the micro-batches' gradients. Dividing each loss by grad_accum_steps
        # makes that sum the gradient of the AVERAGE loss, exactly what one big
        # batch would give.
        step_loss = torch.zeros((), device="cuda")
        step_mtp_loss = torch.zeros((), device="cuda")
        for _ in range(train_config.grad_accum_steps):
            x, y = train_loader.next_batch()
            # Forward pass in bf16 mixed precision (weights stay fp32).
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            # MoE with --moe-balance aux_loss: the balance loss joins the gradient,
            # but `loss` (what we log) stays pure cross-entropy. 0 otherwise.
            balance_loss = total_aux_loss(raw_model)
            # Milestone 8: the multi-token prediction term, weight * mean over
            # depths (0 when MTP is off). Also kept out of `loss`.
            mtp_loss = total_mtp_loss(raw_model)
            # Backpropagate: every parameter's .grad now holds d(loss)/d(param).
            ((loss + balance_loss + mtp_loss) / train_config.grad_accum_steps).backward()
            step_loss += loss.detach() / train_config.grad_accum_steps
            if has_mtp:
                step_mtp_loss += raw_model.mtp_losses.detach().mean() / train_config.grad_accum_steps
        # Gradient clipping: if the combined gradient vector is longer than
        # grad_clip, scale it down to that length. Guards against the rare
        # huge gradient that would throw the weights far off course.
        if train_config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_config.grad_clip)
        for optimizer in optimizers:
            optimizer.step()
        # MoE: nudge each expert's routing bias towards balance (DeepSeek-V3's
        # auxiliary-loss-free method). Does nothing for dense models.
        update_load_balancing(raw_model)

        interval_loss_sum += step_loss
        interval_mtp_loss_sum += step_mtp_loss
        interval_steps += 1

        # --- Log ------------------------------------------------------------
        if (step + 1) % train_config.log_interval == 0:
            average_loss = (interval_loss_sum / interval_steps).item()  # .item() waits for the GPU
            average_mtp_text = f"{(interval_mtp_loss_sum / interval_steps).item():.4f}" if has_mtp else ""
            now = time.perf_counter()
            tokens_per_sec = interval_steps * tokens_per_step / (now - interval_start)
            mfu = tokens_per_sec * flops_per_token / PEAK_BF16_FLOPS
            memory_gb = torch.cuda.max_memory_allocated() / 1e9
            log.writerow([step + 1, (step + 1) * tokens_per_step, f"{average_loss:.4f}", "", f"{lr:.2e}",
                          f"{tokens_per_sec:.0f}", f"{mfu:.3f}", f"{memory_gb:.2f}", f"{now - start_time:.1f}",
                          average_mtp_text, ""])
            # Skip the first intervals in the speed average: they include
            # torch.compile's one-time compilation.
            if step + 1 > start_step + 5 * train_config.log_interval:
                recent_tokens_per_sec.append(tokens_per_sec)
            recent_train_losses.append(average_loss)
            if (step + 1) % (train_config.log_interval * 10) == 0:
                epoch_text = (f" | epoch {train_loader.epochs_completed:.2f}"
                              if train_config.sampling == "epoch" or is_sft else "")
                print(f"step {step + 1:>6} | loss {average_loss:.4f} | lr {lr:.1e} | "
                      f"{tokens_per_sec / 1e3:.0f}k tok/s | MFU {mfu * 100:.0f}% | {memory_gb:.1f} GB{epoch_text}")
            interval_loss_sum.zero_()
            interval_mtp_loss_sum.zero_()
            interval_steps = 0
            interval_start = now

    log_file.close()
    if has_moe:
        expert_log_file.close()

    # --- Summary ----------------------------------------------------------------
    minutes = (time.perf_counter() - start_time) / 60
    # Train loss = average over the last ~10% of logged intervals (single steps are noisy).
    tail = max(1, len(recent_train_losses) // 10)
    tokens_per_sec = sum(recent_tokens_per_sec) / max(1, len(recent_tokens_per_sec))
    summary = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "run_name": train_config.run_name,
        "notes": train_config.notes,
        "params_total": params["total"],
        "params_non_embedding": params["non_embedding"],
        "params_active": params["active"],
        "tokens": total_steps * tokens_per_step,
        "final_train_loss": sum(recent_train_losses[-tail:]) / tail,
        "final_val_loss": val_loss,
        "final_val_mtp_loss": val_mtp_loss,
        "params_mtp": params["mtp"],
        "tokens_per_sec": tokens_per_sec,
        "mfu": tokens_per_sec * flops_per_token / PEAK_BF16_FLOPS,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "minutes": minutes,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    append_to_results(summary)
    print(f"\ndone in {minutes:.1f} min: train loss {summary['final_train_loss']:.4f}, "
          f"val loss {val_loss:.4f}, {tokens_per_sec / 1e3:.0f}k tok/s, MFU {summary['mfu'] * 100:.0f}%")


if __name__ == "__main__":
    main()
