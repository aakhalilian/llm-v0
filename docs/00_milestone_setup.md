# Milestone 0: Setup

**Goal:** confirm the machine can train a model in bf16 on the GPU, pin the
software versions, and lay out the project.

Terms used here are defined in [GLOSSARY.md](../GLOSSARY.md#milestone-0-hardware-and-numerics).

---

## 1. The plan in one paragraph

Every LLM, from this one to Claude, does the same core job: read a sequence of
tokens and predict the next one. Training shows it billions of
"given this text, what comes next?" examples and nudges the weights with
backprop. The milestones build that up in layers:

| milestones | what | why |
|---|---|---|
| 1-3 | tokenizer → data pipeline → plain GPT-2-style baseline | the foundation, and the reference every later change is measured against |
| 4-8 | RoPE, RMSNorm, SwiGLU, Muon, then DeepSeek's MLA, MoE, MTP | modern architecture, each as a flag with an ablation |
| 9-12 | fast inference, chat fine-tuning, Constitutional AI + DPO, GRPO | using and aligning the model |

---

## 2. The environment

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, **12 GB** desktop, compute capability 8.6 (Ampere) |
| free VRAM | ~11 GB (Windows and open apps use the rest) |
| Python | 3.12.5, in a project-local `.venv` |
| PyTorch | 2.11.0+cu128 (CUDA 12.8 build) |
| torch.compile | works, via `triton-windows` 3.7.1 |

**One thing we had to fix:** the system Python had `torch 2.4.1+cpu`, the
CPU-only build that pip installs by default on Windows. We left it alone and
created `.venv` with the CUDA build instead. `requirements.txt` has an
`--extra-index-url` line pointing at PyTorch's CUDA wheels so this can't
happen again.

---

## 3. What `check_env.py` checks, and what the output means

Each section of the output maps to one function in [check_env.py](../check_env.py):

| section | function | what it proves |
|---|---|---|
| Python packages | `check_python_packages` | everything in requirements.txt imports |
| CUDA and GPU | `check_cuda` | PyTorch sees the GPU; reports memory and compute capability |
| bf16 mixed precision | `check_bf16` | autocast runs matmuls in bf16 but keeps weights and grads in fp32 |
| Matmul speed | `check_speed` / `benchmark_matmul` | the hardware ceiling for training speed |
| Fused attention | `check_sdpa` | `F.scaled_dot_product_attention` matches attention written by hand |
| torch.compile | `check_compile` | kernel fusion works on Windows |

### The numbers we got

```
fp32 matmul        :    7.7 TFLOPS
bf16 matmul        :   25.6 TFLOPS  (3.3x faster)
rough estimate     : a 20M-param model should train at ~85k tokens/sec
```

- **bf16 is 3.3x faster** because it runs on tensor cores; plain fp32 doesn't.
  That's the whole reason we train in bf16.
- **The 85k tokens/sec estimate** comes from the **6N rule**. Training costs
  about 6 x params FLOPs per token (2 forward + 4 backward), so:
  `25.6e12 x 40% / (6 x 20e6) ≈ 85,000`. The 40% is an assumed MFU (how much of
  the peak we actually reach). Milestone 3 measures the real number.
- **What that means in time:** a 100M-token ablation takes ~20-30 minutes, and
  all of TinyStories (~470M tokens) takes a few hours.

### The bf16 demo, and why it matters

```
1 + 1/256 in fp32  : 1.003906
1 + 1/256 in bf16  : 1.000000  (precision lost)
```

bf16 has only 7 mantissa bits, so near 1.0 its numbers are 1/128 apart, and
1/256 rounds away. An optimizer update is often this small relative to the
weight (`lr × grad ≈ 0.0001 × weight`). If the weights were stored in bf16,
updates would vanish and learning would stall. So **weights stay fp32; only the
matmuls run in bf16**. That's what "mixed precision" means.

### Small differences that are not bugs

- **Fused attention differs by ~0.007** from the hand-written version: that's
  normal bf16 rounding. The inputs are random (no fixed seed), so the exact
  number changes every run.
- **torch.compile differs by ~2e-4**: the fused kernel adds numbers in a
  different order, and floating-point addition isn't associative.
- **Compile time 2.8 s → 0.6 s** on the second run: compiled kernels are cached on disk.

---

## 4. Project layout and conventions

See [README.md](../README.md#project-layout) for the full tree. The rules every
milestone follows:

1. One concept per file in `llm/`; runnable entry points in `scripts/`.
2. Every technique is a config flag, compared against the baseline at the same
   data and token budget.
3. Overfit one batch to near-zero loss before any real training run.
4. Every run logs a CSV to `runs/<name>/log.csv`; results go in [RESULTS.md](../RESULTS.md).
5. Each milestone gets a doc like this one in `docs/` (`NN_milestone_<name>.md`),
   and new terms go in the glossary.

---

## 5. Commands

```powershell
.\.venv\Scripts\Activate.ps1      # every new terminal
python check_env.py               # ~15 seconds
python -m pytest -q               # all tests
```

## 6. Things to try

1. In `check_env.py`, change `size=4096` in `benchmark_matmul` to 512 and run
   it again. TFLOPS drop sharply because small matmuls can't keep all 28 SMs
   busy. That's a reason to prefer wider layers later.
2. Close Chrome and the game launchers, then compare "free memory now". They
   hold about 1 GB of VRAM, which will matter when we push batch sizes.
