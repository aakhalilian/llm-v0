"""
Measure training speed (tokens/sec) and peak memory for model variants, under
identical, controlled conditions.

Why this exists: the tokens/sec column from a 13-minute training run is only
honest if nothing else touched the GPU during those 13 minutes. On a desktop
that also runs a browser, Steam, etc., it often isn't. This script times each
variant for a short burst, back to back, so they all see the same conditions.
Loss is not measured here - only speed.

Usage:
    python scripts/benchmark_speed.py              # all milestone 4 variants
    python scripts/benchmark_speed.py --steps 100  # longer timing window
    python scripts/benchmark_speed.py --variants all_modern all_modern_muon   # milestone 5
    python scripts/benchmark_speed.py --variants all_modern all_modern_muon --d-model 512 --n-layer 12 --n-head 8
    python scripts/benchmark_speed.py --variants all_modern_muon m6_mha_noqknorm m6_gqa2 m6_mqa m6_mla_r224 m6_mla_r96   # milestone 6
    python scripts/benchmark_speed.py --variants all_modern_muon m7_moe m7_moe_coarse   # milestone 7
    python scripts/benchmark_speed.py --variants all_modern_muon m8_mtp1 m8_mtp2 m7_moe m8_moe_mtp1   # milestone 8
    python scripts/benchmark_speed.py --variants m85_dense m85_moe --d-model 768 --n-layer 12 --n-head 12 --batch-size 16   # milestone 8.5

Each variant runs the exact training step from train.py (compiled model, bf16
autocast, backward, grad clipping, the optimizer step(s)) on random tokens.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm.config import ModelConfig, TrainConfig
from llm.model import GPT
from llm.moe import total_aux_loss, update_load_balancing
from llm.mtp import total_mtp_loss
from llm.optimizers import build_optimizers

ALL_MODERN = {"position": "rope", "norm": "rmsnorm", "mlp": "swiglu", "qk_norm": True, "tie_weights": True}

# name -> ModelConfig overrides. The learning-rate schedule is not here:
# it changes one number per step and costs nothing.
VARIANTS = {
    "baseline": {},
    "rope": {"position": "rope"},
    "rmsnorm": {"norm": "rmsnorm"},
    "swiglu": {"mlp": "swiglu"},
    "qk_norm": {"qk_norm": True},
    "tied": {"tie_weights": True},
    "all_modern": ALL_MODERN,
    # Milestone 5: same model, Muon for the block matrices. The extra cost is
    # the Newton-Schulz matmuls in every optimizer step.
    "all_modern_muon": ALL_MODERN,
    # Milestone 6: attention variants, all trained with Muon (the M5 default).
    # MLA can't use QK-norm (see config.py), hence the MHA-without-it variant.
    "m6_mha_noqknorm": {**ALL_MODERN, "qk_norm": False},
    "m6_gqa2": {**ALL_MODERN, "n_kv_head": 2},
    "m6_mqa": {**ALL_MODERN, "n_kv_head": 1},
    "m6_mla_r224": {**ALL_MODERN, "qk_norm": False, "attention": "mla", "mla_kv_rank": 224},
    "m6_mla_r96": {**ALL_MODERN, "qk_norm": False, "attention": "mla", "mla_kv_rank": 96},
    # Milestone 7: DeepSeekMoE, same active compute as the dense MLP (see config.py).
    "m7_moe": {**ALL_MODERN, "mlp": "moe"},
    "m7_moe_coarse": {**ALL_MODERN, "mlp": "moe", "moe_routed_experts": 8, "moe_top_k": 2,
                      "moe_shared_experts": 0, "moe_expert_hidden": 512},
    "m8_mtp1": {**ALL_MODERN, "mtp_depth": 1},
    "m8_mtp2": {**ALL_MODERN, "mtp_depth": 2},
    "m8_moe_mtp1": {**ALL_MODERN, "mlp": "moe", "mtp_depth": 1},
    # The final big model (run with --d-model 512 --n-layer 12 --n-head 8): experts
    # 176 wide, so 2 shared + 6 routed = 8 x 176 = 1408 hidden units per token,
    # exactly the dense SwiGLU's width at d_model 512.
    "m8_final_moe": {**ALL_MODERN, "mlp": "moe", "moe_expert_hidden": 176},
    "m8_final_moe_mtp1": {**ALL_MODERN, "mlp": "moe", "moe_expert_hidden": 176, "mtp_depth": 1},
    # Milestone 8.5 (run with --d-model 768 --n-layer 12 --n-head 12): the
    # general-text model, 32k vocab and 1024-token windows. The MoE variant uses
    # 8 x 256 = 2048 hidden units per token, the dense SwiGLU's width at d768.
    "m85_dense": {**ALL_MODERN, "vocab_size": 32768, "context_length": 1024},
    "m85_moe": {**ALL_MODERN, "vocab_size": 32768, "context_length": 1024, "mlp": "moe", "moe_expert_hidden": 256},
}
# Variants that use an optimizer other than AdamW.
VARIANT_OPTIMIZER = {name: "muon" for name in VARIANTS
                     if name == "all_modern_muon" or name.startswith(("m6_", "m7_", "m8_", "m85_"))}


def time_variant(overrides, optimizer_name, batch_size, warmup_steps, timed_steps):
    torch.manual_seed(0)
    config = ModelConfig(**overrides)
    raw_model = GPT(config).cuda()
    optimizers = build_optimizers(raw_model, TrainConfig(optimizer=optimizer_name, learning_rate=1e-4,
                                                         muon_learning_rate=1e-4))
    model = torch.compile(raw_model)

    x = torch.randint(0, config.vocab_size, (batch_size, config.context_length), device="cuda")
    y = torch.randint(0, config.vocab_size, (batch_size, config.context_length), device="cuda")

    def train_step():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        (loss + total_aux_loss(raw_model) + total_mtp_loss(raw_model)).backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        for optimizer in optimizers:
            optimizer.step()
        update_load_balancing(raw_model)  # MoE bias update; does nothing for dense models

    # Warmup: the first steps include torch.compile's compilation and CUDA's
    # one-time setup; timing them would measure the compiler, not the model.
    for _ in range(warmup_steps):
        train_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # synchronize() before reading the clock: GPU work is queued asynchronously,
    # so without it we would time how fast Python *queues* work, not how fast
    # the GPU *does* it.
    start = time.perf_counter()
    for _ in range(timed_steps):
        train_step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    tokens_per_sec = timed_steps * batch_size * config.context_length / elapsed
    peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9
    params = raw_model.count_parameters()["total"]

    del model, raw_model, optimizers
    torch.cuda.empty_cache()
    return tokens_per_sec, peak_memory_gb, params


def main():
    parser = argparse.ArgumentParser(description="Benchmark training speed of model variants.")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--steps", type=int, default=50)
    # Model size (defaults = the small M3/M4 model).
    parser.add_argument("--d-model", type=int, default=ModelConfig.d_model)
    parser.add_argument("--n-layer", type=int, default=ModelConfig.n_layer)
    parser.add_argument("--n-head", type=int, default=ModelConfig.n_head)
    args = parser.parse_args()
    size = {"d_model": args.d_model, "n_layer": args.n_layer, "n_head": args.n_head}

    torch.set_float32_matmul_precision("high")  # same as train.py
    print(f"{'variant':<16} {'tok/s':>8} {'vs first':>8} {'mem GB':>7} {'params':>8}")
    print("-" * 52)
    baseline_speed = None
    for name in args.variants:
        tokens_per_sec, memory_gb, params = time_variant(
            {**VARIANTS[name], **size}, VARIANT_OPTIMIZER.get(name, "adamw"),
            args.batch_size, args.warmup_steps, args.steps)
        if baseline_speed is None:
            baseline_speed = tokens_per_sec
        relative = tokens_per_sec / baseline_speed - 1
        print(f"{name:<16} {tokens_per_sec / 1e3:>7.0f}k {relative:>+8.1%} {memory_gb:>7.2f} {params / 1e6:>7.2f}M",
              flush=True)


if __name__ == "__main__":
    main()
