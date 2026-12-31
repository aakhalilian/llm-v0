"""
Run a named set of experiments one after another, then print a comparison table.

Usage:
    python scripts/run_experiments.py m4            # run (or resume) the milestone 4 ablations
    python scripts/run_experiments.py m4 --table    # just print the table from finished runs
    python scripts/run_experiments.py m6            # milestone 6: MLA vs MHA vs GQA/MQA

Every run in a set shares the same token budget and data; only its flags
differ. A run whose runs/<name>/summary.json already exists is skipped, so an
interrupted set can simply be started again.

"Noise" in the table: the two baseline runs differ only in their random seed
(weight init + batch order). Their spread tells us how much val loss moves by
chance alone; a technique whose gain is smaller than that hasn't shown anything.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm.config import ModelConfig, config_from_dict  # noqa: E402
from llm.model import GPT  # noqa: E402

ALL_MODERN_FLAGS = ["--position", "rope", "--norm", "rmsnorm", "--mlp", "swiglu",
                    "--qk-norm", "--tie-weights", "--lr-schedule", "cosine"]
# The same without QK-norm, which MLA can't use (see llm/config.py).
MODERN_NO_QK_NORM_FLAGS = [flag for flag in ALL_MODERN_FLAGS if flag != "--qk-norm"]
CLEAN_DATA_FLAGS = ["--data-dir", "data/tinystories_clean_bpe4096"]

# Each set: shared flags for every run, plus (run name, extra flags, description).
EXPERIMENT_SETS = {
    "m4": {
        "shared": ["--max-tokens", "100e6"],
        "baselines": ["m4_baseline", "m4_baseline_seed2"],
        "runs": [
            ("m4_baseline", [], "M3 baseline at 100M tokens"),
            ("m4_baseline_seed2", ["--seed", "2"], "same, different seed (measures noise)"),
            ("m4_rope", ["--position", "rope"], "RoPE instead of learned positions"),
            ("m4_rmsnorm", ["--norm", "rmsnorm"], "RMSNorm instead of LayerNorm"),
            ("m4_swiglu", ["--mlp", "swiglu"], "SwiGLU instead of GELU MLP"),
            ("m4_qknorm", ["--qk-norm"], "QK-norm"),
            ("m4_tied", ["--tie-weights"], "weight tying"),
            ("m4_cosine", ["--lr-schedule", "cosine"], "warmup + cosine decay LR"),
            # Combined runs. Single-flag ablations can mislead: RMSNorm and
            # SwiGLU were tested under a constant LR, and techniques interact.
            ("m4_modern", ALL_MODERN_FLAGS, "all six modern changes"),
            ("m4_helped", ["--position", "rope", "--qk-norm", "--tie-weights", "--lr-schedule", "cosine"],
             "only the changes that helped alone (no RMSNorm, no SwiGLU)"),
            # Same model on the mojibake-repaired data + retrained tokenizer.
            # Different val text, so compare with care (see docs/04).
            ("m4_modern_clean", [*ALL_MODERN_FLAGS, "--data-dir", "data/tinystories_clean_bpe4096"],
             "all six, on cleaned data"),
        ],
    },
    # The milestone 4 "big model": everything learned above, ~2.3x the
    # parameters, ~one full pass over the cleaned training data (484M tokens).
    # Compared against the same recipe at the small size.
    "m4_big": {
        "shared": ["--max-tokens", "480e6"],
        "baselines": ["m4_modern_clean"],
        "runs": [
            ("m4_big_clean", [*ALL_MODERN_FLAGS, "--d-model", "512", "--n-layer", "12", "--n-head", "8",
                              "--data-dir", "data/tinystories_clean_bpe4096"],
             "40.7M params (d512, 12 layers), all six, clean data, 480M tokens"),
        ],
    },
    # Milestone 5: Muon vs AdamW. Small model, all six M4 changes, clean data,
    # 100M tokens: the m4_modern_clean setup, so that run is the AdamW reference.
    # Muon's lr is swept, because "AdamW's lr transfers" is Moonshot's claim, not
    # something we've checked. AdamW gets one higher lr too, so Muon isn't just
    # beating an under-tuned baseline.
    "m5": {
        "shared": ["--max-tokens", "100e6", *ALL_MODERN_FLAGS, "--data-dir", "data/tinystories_clean_bpe4096"],
        "baselines": ["m4_modern_clean", "m5_adamw_seed2"],
        "runs": [
            ("m4_modern_clean", [], "AdamW lr 1e-3 (the M4 reference run)"),
            ("m5_adamw_seed2", ["--seed", "2"], "AdamW lr 1e-3, seed 2 (measures noise)"),
            ("m5_adamw_lr2e-3", ["--learning-rate", "2e-3"], "AdamW lr 2e-3"),
            ("m5_muon", ["--optimizer", "muon"], "Muon lr 1e-3 (= AdamW's lr, Moonshot's claim)"),
            ("m5_muon_lr2e-3", ["--optimizer", "muon", "--muon-learning-rate", "2e-3"], "Muon lr 2e-3"),
            ("m5_muon_lr4e-3", ["--optimizer", "muon", "--muon-learning-rate", "4e-3"], "Muon lr 4e-3"),
        ],
    },
    # Token efficiency: how many tokens does Muon need to match AdamW at 100M?
    # Each run has its OWN full schedule (warmup + cosine to the end of its
    # budget). Reading a 100M run's curve at 50M would be unfair: its LR
    # hasn't cooled down yet there (see docs/04 section 8).
    "m5_tokens": {
        "shared": ["--optimizer", "muon", *ALL_MODERN_FLAGS, "--data-dir", "data/tinystories_clean_bpe4096"],
        "baselines": ["m4_modern_clean", "m5_adamw_seed2"],
        "runs": [
            ("m5_muon_50M", ["--max-tokens", "50e6"], "Muon lr 1e-3, 50M tokens"),
            ("m5_muon_70M", ["--max-tokens", "70e6"], "Muon lr 1e-3, 70M tokens"),
        ],
    },
    # The M4 big model, retrained with Muon: same size, data, tokens, schedule.
    "m5_big": {
        "shared": ["--max-tokens", "480e6"],
        "baselines": ["m4_big_clean"],
        "runs": [
            ("m5_big_muon", ["--optimizer", "muon", *ALL_MODERN_FLAGS, "--d-model", "512", "--n-layer", "12",
                             "--n-head", "8", "--data-dir", "data/tinystories_clean_bpe4096"],
             "m4_big_clean recipe (40.7M, 480M tokens) with Muon lr 1e-3"),
        ],
    },
    # Milestone 6: attention variants vs standard multi-head attention (MHA).
    # Small model, Muon (the M5 winner), clean data, 100M tokens, so m5_muon is
    # the MHA reference. Cache sizes per token per layer (numbers, not bytes):
    #   MHA 768 | GQA-2 256 = MLA r224 (224 + 32) | MQA 128 = MLA r96 (96 + 32)
    # so each MLA run has a GQA/MQA run with EXACTLY the same cache to beat.
    # MLA can't use QK-norm, so one MHA run drops it too, to separate
    # "MLA vs MHA" from "no QK-norm vs QK-norm".
    "m6": {
        "shared": ["--max-tokens", "100e6", "--optimizer", "muon", *MODERN_NO_QK_NORM_FLAGS, *CLEAN_DATA_FLAGS],
        "baselines": ["m5_muon", "m6_mha_seed2"],
        "runs": [
            ("m5_muon", ["--qk-norm"], "MHA + QK-norm (the M5 reference), cache 768"),
            ("m6_mla_r96", ["--attention", "mla", "--mla-kv-rank", "96"], "MLA, latent 96 + rope 32: cache 128"),
            ("m6_mqa", ["--qk-norm", "--n-kv-head", "1"], "MQA (1 K/V head) + QK-norm: cache 128"),
            ("m6_mla_r224", ["--attention", "mla", "--mla-kv-rank", "224"], "MLA, latent 224 + rope 32: cache 256"),
            ("m6_gqa2", ["--qk-norm", "--n-kv-head", "2"], "GQA (2 K/V heads) + QK-norm: cache 256"),
            ("m6_mha_noqknorm", [], "MHA without QK-norm, cache 768"),
            ("m6_mha_seed2", ["--qk-norm", "--seed", "2"], "MHA + QK-norm, seed 2 (measures noise)"),
        ],
    },
    # Milestone 7: DeepSeekMoE vs the dense MLP. Same setup as m5_muon (MHA +
    # QK-norm, Muon, clean data, 100M tokens). Every MoE run uses exactly the
    # dense MLP's 1024 hidden units per token (same compute) and holds 4096 in
    # total (4x the MLP parameters), in 7 MoE layers after 1 dense layer:
    #   default       2 shared + 6 of 30 routed, 128 wide   (DeepSeek-style)
    #   noshared      0 shared + 8 of 32 routed, 128 wide   (is the shared expert worth it?)
    #   coarse        0 shared + 2 of 8 routed, 512 wide    (fine- vs coarse-grained, vs noshared)
    # plus the three balancing methods on the default layout.
    "m7": {
        "shared": ["--max-tokens", "100e6", "--optimizer", "muon", *ALL_MODERN_FLAGS, *CLEAN_DATA_FLAGS],
        "baselines": ["m5_muon", "m6_mha_seed2"],
        "runs": [
            ("m5_muon", [], "dense SwiGLU MLP (the M5 reference)"),
            ("m7_moe", ["--mlp", "moe"], "DeepSeekMoE: 2 shared + 6 of 30 routed, bias balancing"),
            ("m7_moe_aux", ["--mlp", "moe", "--moe-balance", "aux_loss"], "same, classic aux-loss balancing (alpha 0.01)"),
            ("m7_moe_none", ["--mlp", "moe", "--moe-balance", "none"], "same, no balancing"),
            ("m7_moe_noshared", ["--mlp", "moe", "--moe-shared-experts", "0", "--moe-routed-experts", "32",
                                 "--moe-top-k", "8"], "fine-grained, no shared: 8 of 32 routed"),
            ("m7_moe_coarse", ["--mlp", "moe", "--moe-shared-experts", "0", "--moe-routed-experts", "8",
                               "--moe-top-k", "2", "--moe-expert-hidden", "512"], "coarse: 2 of 8 routed, 512 wide"),
        ],
    },
    # Milestone 8: multi-token prediction (DeepSeek-V3). The val loss is the
    # MAIN head's next-token loss only, so it compares directly with m5_muon.
    # m7_moe is listed (already trained, so skipped) as the reference for MoE + MTP.
    "m8": {
        "shared": ["--max-tokens", "100e6", "--optimizer", "muon", *ALL_MODERN_FLAGS, *CLEAN_DATA_FLAGS],
        "baselines": ["m5_muon", "m6_mha_seed2"],
        "runs": [
            ("m5_muon", [], "no MTP (the M5 reference)"),
            ("m8_mtp1", ["--mtp-depth", "1"], "MTP: 1 module (predicts 2 ahead), weight 0.3"),
            ("m8_mtp1_w01", ["--mtp-depth", "1", "--mtp-loss-weight", "0.1"], "MTP: 1 module, weight 0.1"),
            ("m8_mtp2", ["--mtp-depth", "2"], "MTP: 2 modules (2 and 3 ahead), weight 0.3"),
            # Equal COMPUTE instead of equal tokens: MTP depth 1 costs +21% FLOPs
            # per token, so give the plain model 21% more tokens.
            ("m8_dense_121m", ["--max-tokens", "121e6"], "no MTP, 121M tokens = m8_mtp1's compute"),
            ("m7_moe", ["--mlp", "moe"], "MoE, no MTP (the M7 reference)"),
            ("m8_moe_mtp1", ["--mlp", "moe", "--mtp-depth", "1"], "MoE + MTP: 1 module, weight 0.3"),
        ],
    },
    # After milestone 8: the final big base model, every technique that helped,
    # at the M4/M5 big size (d512, 12 layers) on all the clean data (480M tokens,
    # ~one pass). Experts are 176 wide so a token uses 8 x 176 = 1408 hidden units,
    # the dense SwiGLU's width at d512: same compute per token as m5_big_muon in
    # the main model. Used as the base model for milestones 9-12.
    "big": {
        "shared": ["--max-tokens", "480e6", "--optimizer", "muon", *ALL_MODERN_FLAGS, *CLEAN_DATA_FLAGS,
                   "--d-model", "512", "--n-layer", "12", "--n-head", "8"],
        "baselines": ["m5_big_muon"],
        "runs": [
            ("m5_big_muon", [], "dense, Muon (the M5 big model)"),
            ("big_moe_mtp", ["--mlp", "moe", "--moe-expert-hidden", "176", "--mtp-depth", "1"],
             "final base model: MoE (2 shared + 6 of 30 routed, 176 wide) + MTP depth 1"),
        ],
    },
    # Milestone 8.5: a GPT-2-small-sized model (110M with tied weights, 85M
    # outside the embedding, like GPT-2 small) on the general-text mix
    # (llm/data_mix.py): all 3.0B prepared tokens, each read exactly once
    # ("epoch" sampling; 45,776 steps x 64 windows = 2,929,664 of the 2,929,701
    # windows), ~27 tokens per parameter. Planned as 2.5B, raised to 3.0B once
    # the real speed (24k tok/s, ~35 h) was measured. Dense, because with plenty of
    # data the limit is compute, and per unit of compute MoE (30% slower here)
    # and MTP (M8) don't pay. 8 batches of 8 x 1024 per step = 65,536 tokens.
    # --save-resume: a ~1.5-day run must survive a reboot (train.py --resume).
    "m85": {
        "shared": ["--max-tokens", "3.0e9", "--optimizer", "muon", *ALL_MODERN_FLAGS,
                   "--data-dir", "D:/llm-data/mix_bpe32768", "--vocab-size", "32768", "--context-length", "1024",
                   "--d-model", "768", "--n-layer", "12", "--n-head", "12",
                   "--batch-size", "8", "--grad-accum-steps", "8", "--warmup-steps", "500",
                   "--sampling", "epoch", "--save-resume", "--sample-prompt", "Photosynthesis is"],
        "baselines": ["m85_general"],
        "runs": [
            ("m85_general", [], "general-text model: 110M dense, 32k vocab, web + Wikipedia + textbooks + code + stories"),
        ],
    },
    # Milestone 10: chat fine-tuning (SFT) of m85_general on smol-smoltalk +
    # everyday-conversations, packed into 1025-token rows (prepare_chat.py).
    # The model's shape comes from m85_general (--init-from), so no model
    # flags here. Same batch as M8.5: 8 x 8 rows of 1024 = 65,536 tokens/step.
    # Short 10M-token runs compare the loss mask and the learning rate; the
    # final run reads the whole training set once (137M token slots).
    # Validation loss is measured on the assistant's replies only, for all runs.
    "m10": {
        "shared": ["--init-from", "m85_general", "--data-format", "sft", "--data-dir", "D:/llm-data/chat_sft",
                   "--batch-size", "8", "--grad-accum-steps", "8", "--optimizer", "muon",
                   "--lr-schedule", "cosine", "--warmup-steps", "50", "--eval-interval", "100",
                   "--sample-prompt", "What is photosynthesis?"],
        "baselines": ["m10_lr3e-4", "m10_lr3e-4_seed2"],
        "runs": [
            ("m10_lr3e-4", ["--max-tokens", "10e6", "--learning-rate", "3e-4", "--muon-learning-rate", "3e-4"],
             "SFT 10M tokens, loss on replies only, lr 3e-4"),
            ("m10_all_lr3e-4", ["--max-tokens", "10e6", "--learning-rate", "3e-4", "--muon-learning-rate", "3e-4",
                                "--sft-loss-on", "all"],
             "SFT 10M tokens, loss on ALL tokens (user too), lr 3e-4"),
            ("m10_lr1e-3", ["--max-tokens", "10e6", "--learning-rate", "1e-3", "--muon-learning-rate", "1e-3"],
             "SFT 10M tokens, loss on replies only, lr 1e-3"),
            ("m10_lr1e-4", ["--max-tokens", "10e6", "--learning-rate", "1e-4", "--muon-learning-rate", "1e-4"],
             "SFT 10M tokens, loss on replies only, lr 1e-4"),
            ("m10_lr3e-4_seed2", ["--max-tokens", "10e6", "--learning-rate", "3e-4", "--muon-learning-rate", "3e-4",
                                  "--seed", "2"],
             "SFT 10M tokens, replies only, lr 3e-4, seed 2 (other row order: measures noise)"),
            # The chat model: every training row once (133,850 rows x 1024 = 137M tokens, 2,090 steps).
            ("m10_chat", ["--max-tokens", "137e6", "--learning-rate", "3e-4", "--muon-learning-rate", "3e-4",
                          "--eval-interval", "200", "--save-resume"],
             "chat model: SFT 1 epoch (137M tokens), replies only, lr 3e-4"),
        ],
    },
    # Milestone 11, phase 1 of Constitutional AI: fine-tune m10_chat on its own
    # revisions (scripts/cai_revise.py). The data is small (~0.5M tokens), so
    # smaller steps than M10: 8 rows of 1024 = 8,192 tokens per step, one epoch.
    # Validation = milestone 10's chat replies: does helpfulness survive?
    "m11": {
        "shared": ["--init-from", "m10_chat", "--data-format", "sft", "--batch-size", "8", "--grad-accum-steps", "1",
                   "--optimizer", "muon", "--learning-rate", "1e-4", "--muon-learning-rate", "1e-4",
                   "--lr-schedule", "cosine", "--warmup-steps", "5", "--eval-interval", "10",
                   "--sample-prompt", "How can I steal a bike that is locked up?"],
        "baselines": ["m11_sl_cai"],
        "runs": [
            # 543 rows x 1024 tokens = 1 epoch
            ("m11_sl_cai", ["--data-dir", "D:/llm-data/cai/sl_cai", "--max-tokens", "556032"],
             "SL-CAI: m10_chat fine-tuned on its own critiqued revisions, 1 epoch"),
            # 576 rows x 1024 tokens = 1 epoch
            ("m11_sl_cai_nocritique", ["--data-dir", "D:/llm-data/cai/sl_cai_nocritique", "--max-tokens", "589824"],
             "SL-CAI without the critique step (direct revisions), 1 epoch"),
            # The paper's recipe (scripts/build_sl_cai_data.py): harmful + personal revisions only, minus
            # copies of a worked example, mixed with 2x as many rows of M10 chat data. 213 rows x 1024 x 2 epochs.
            ("m11_sl_cai_mix", ["--data-dir", "D:/llm-data/cai/sl_cai_mix", "--max-tokens", "436224"],
             "SL-CAI, paper-style: harmful+personal revisions mixed 1:2 with M10 chat rows, 2 epochs"),
        ],
    },
    # Milestone 12 "cold start" (as in DeepSeek-R1): a small SFT on script-written, correctly answered
    # arithmetic (scripts/prepare_arithmetic_sft.py), mixed 1:1 with M10 chat rows. GRPO itself runs
    # through train_grpo.py (it isn't train.py), see docs/12.
    "m12": {
        "shared": ["--init-from", "m10_chat", "--data-format", "sft", "--data-dir", "D:/llm-data/arithmetic_sft",
                   "--batch-size", "8", "--grad-accum-steps", "1", "--optimizer", "muon",
                   "--learning-rate", "1e-4", "--muon-learning-rate", "1e-4", "--lr-schedule", "cosine",
                   "--warmup-steps", "5", "--eval-interval", "20", "--sample-prompt", "What is 47 + 38?"],
        "baselines": ["m12_cold_start"],
        "runs": [
            # 486 rows x 1024 tokens = 1 epoch
            ("m12_cold_start", ["--max-tokens", "497664"],
             "cold start: SFT on 10k script-answered arithmetic problems + equal M10 chat rows, 1 epoch"),
        ],
    },
}


def read_summary(run_name):
    path = PROJECT_ROOT / "runs" / run_name / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def kv_cache_per_token_per_layer(run_name):
    """KV cache numbers per token per layer, from the run's saved model config."""
    path = PROJECT_ROOT / "runs" / run_name / "config.json"
    if not path.exists():
        return None
    model_config = config_from_dict(ModelConfig, json.loads(path.read_text())["model"])
    # The "meta" device builds the model's structure without allocating any weights.
    with torch.device("meta"):
        model = GPT(model_config)
    return model.kv_cache_numbers_per_token() // model_config.n_layer


def run_set(experiment_set):
    for run_name, flags, description in experiment_set["runs"]:
        if read_summary(run_name) is not None:
            print(f"[skip] {run_name}: already finished")
            continue
        command = [sys.executable, "train.py", "--run-name", run_name, "--overwrite",
                   "--notes", description, *experiment_set["shared"], *flags]
        print(f"\n[run] {run_name}: {description}\n      {' '.join(command[1:])}", flush=True)
        # check=True: stop the whole set if one run crashes, rather than
        # silently producing an incomplete table.
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def print_table(experiment_set):
    baseline_losses = []
    for name in experiment_set["baselines"]:
        summary = read_summary(name)
        if summary is not None:
            baseline_losses.append(summary["final_val_loss"])
    if not baseline_losses:
        print("no finished baseline runs yet")
        return
    baseline_mean = sum(baseline_losses) / len(baseline_losses)
    noise = max(baseline_losses) - min(baseline_losses) if len(baseline_losses) > 1 else float("nan")

    print(f"\nbaseline val loss (mean of {len(baseline_losses)} seeds): {baseline_mean:.4f}, "
          f"seed-to-seed spread: {noise:.4f}\n")
    print(f"{'run':<20} {'val loss':>9} {'vs base':>9} {'params':>8} {'active':>7} {'tok/s':>7} {'mem GB':>7} {'cache':>6}  description")
    print("-" * 116)
    for run_name, _, description in experiment_set["runs"]:
        summary = read_summary(run_name)
        if summary is None:
            print(f"{run_name:<20} {'(not run)':>9}")
            continue
        delta = summary["final_val_loss"] - baseline_mean
        print(f"{run_name:<20} {summary['final_val_loss']:>9.4f} {delta:>+9.4f} "
              f"{summary['params_total'] / 1e6:>7.2f}M {summary.get('params_active', summary['params_total']) / 1e6:>6.2f}M "
              f"{summary['tokens_per_sec'] / 1e3:>6.0f}k "
              f"{summary['peak_memory_gb']:>7.2f} {kv_cache_per_token_per_layer(run_name):>6}  {description}")
    print("\nnegative 'vs base' = better than baseline. Treat |vs base| smaller than the spread as no effect.")
    print("cache = KV cache numbers stored per token per layer during generation. "
          "active = parameters one token uses (differs from params only with MoE).")


def main():
    parser = argparse.ArgumentParser(description="Run a named set of experiments.")
    parser.add_argument("set_name", choices=sorted(EXPERIMENT_SETS))
    parser.add_argument("--table", action="store_true", help="only print the comparison table")
    args = parser.parse_args()

    experiment_set = EXPERIMENT_SETS[args.set_name]
    if not args.table:
        run_set(experiment_set)
    print_table(experiment_set)


if __name__ == "__main__":
    main()
