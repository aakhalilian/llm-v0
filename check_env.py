"""
Milestone 0: environment check.

Run this before anything else. It answers four questions:
  1. Is PyTorch installed WITH CUDA support (not the CPU-only build)?
  2. Which GPU do we have and how much memory is free?
  3. Does the GPU support bf16, the 16-bit float format we'll train in?
  4. Do the two speed features we plan to use actually work here:
     F.scaled_dot_product_attention (fused attention) and torch.compile?

It also measures raw matmul speed. That number is the ceiling for how fast
training can ever go, so it's useful to know when we later report tokens/sec.

Usage:
    python check_env.py              # full check, including torch.compile
    python check_env.py --no-compile # skip the compile test (it's slow the first time)
"""

import argparse
import importlib
import platform
import sys
import time


def print_header(title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def check_python_packages():
    """Make sure every library in requirements.txt is importable."""
    print_header("Python packages")
    print(f"Python      : {sys.version.split()[0]}  ({platform.system()} {platform.release()})")

    # (import name, why we need it)
    packages = [
        ("torch", "the deep learning framework"),
        ("numpy", "memory-mapped token files, small math"),
        ("datasets", "downloading TinyStories (data only, no models)"),
        ("tiktoken", "ONLY to compare against our own tokenizer"),
        ("matplotlib", "loss curves and plots"),
        ("pytest", "running the tests"),
        ("tqdm", "progress bars"),
    ]
    all_ok = True
    for import_name, purpose in packages:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "?")
            print(f"  [ok]      {import_name:<11} {version:<14} {purpose}")
        except ImportError:
            print(f"  [MISSING] {import_name:<11} {'':<14} {purpose}")
            all_ok = False
    return all_ok


def check_cuda():
    """Confirm CUDA works and report what GPU we're on."""
    import torch

    print_header("CUDA and GPU")
    print(f"torch version      : {torch.__version__}")
    print(f"built for CUDA     : {torch.version.cuda}")

    if not torch.cuda.is_available():
        # The most common cause on Windows: pip installed the CPU-only wheel.
        # The version string then ends in "+cpu" instead of "+cu128".
        print("CUDA available     : NO")
        print("  -> Reinstall torch from the CUDA index; see requirements.txt.")
        return False

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    gib = 1024**3

    print("CUDA available     : yes")
    print(f"GPU                : {props.name}")
    # Compute capability 8.6 = Ampere consumer cards (RTX 30xx).
    # 8.0+ is what gives us bf16 tensor cores.
    print(f"compute capability : {props.major}.{props.minor}")
    print(f"streaming MPs      : {props.multi_processor_count}")
    print(f"total memory       : {total_bytes / gib:.2f} GiB")
    # "Free" is less than total because Windows, your browser, etc. also
    # use the GPU. This free number is what our training runs can really use.
    print(f"free memory now    : {free_bytes / gib:.2f} GiB")
    return True


def check_bf16():
    """
    bf16 ("brain float 16") keeps float32's 8 exponent bits but only 7 mantissa
    bits. Same RANGE as float32 (so no overflow/underflow headaches, no loss
    scaling needed, unlike fp16) but less PRECISION. Neural nets tolerate the
    lower precision fine, and tensor cores run bf16 matmuls far faster.

    Mixed precision means: weights and optimizer state stay in float32,
    but the big matmuls in the forward/backward pass run in bf16.
    torch.autocast does that switch for us automatically.
    """
    import torch

    print_header("bf16 mixed precision")
    supported = torch.cuda.is_bf16_supported()
    print(f"bf16 supported     : {supported}")
    if not supported:
        return False

    # A tiny end-to-end check: a linear layer under autocast, plus backward.
    layer = torch.nn.Linear(256, 256).cuda()  # weights are float32
    x = torch.randn(32, 256, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = layer(x)
    loss = y.float().pow(2).mean()
    loss.backward()

    print(f"weight dtype       : {layer.weight.dtype}  (master copy stays fp32)")
    print(f"output dtype       : {y.dtype}  (matmul ran in bf16)")
    print(f"grad dtype         : {layer.weight.grad.dtype}  (grads land in fp32)")

    # Show the precision trade-off concretely: 1 + 1/256 is NOT representable
    # in bf16 (only 7 mantissa bits), so it rounds back to 1.0.
    one_plus_small = torch.tensor(1.0 + 1.0 / 256)
    print(f"1 + 1/256 in fp32  : {one_plus_small.item():.6f}")
    print(f"1 + 1/256 in bf16  : {one_plus_small.bfloat16().item():.6f}  (precision lost)")
    return True


def benchmark_matmul(dtype, size=4096, repeats=20):
    """Time a square matmul and return achieved TFLOPS (trillion float ops/sec)."""
    import torch

    a = torch.randn(size, size, device="cuda", dtype=dtype)
    b = torch.randn(size, size, device="cuda", dtype=dtype)

    # Warm up: the first calls include one-time setup (kernel selection, etc).
    for _ in range(3):
        a @ b
    # GPU work is asynchronous: Python returns before the GPU finishes.
    # synchronize() waits, so our timer measures the real GPU time.
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(repeats):
        a @ b
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    # An (n x n) @ (n x n) matmul does n^3 multiply-adds = 2 * n^3 flops.
    flops = 2 * size**3 * repeats
    return flops / elapsed / 1e12


def check_speed():
    import torch

    print_header("Matmul speed (the ceiling for training throughput)")
    # TF32 is a lower-precision mode for "float32" matmuls on Ampere.
    # Turn it off here so the fp32 number is true fp32.
    torch.backends.cuda.matmul.allow_tf32 = False
    fp32 = benchmark_matmul(torch.float32)
    bf16 = benchmark_matmul(torch.bfloat16)
    print(f"fp32 matmul        : {fp32:6.1f} TFLOPS")
    print(f"bf16 matmul        : {bf16:6.1f} TFLOPS  ({bf16 / fp32:.1f}x faster)")

    # Training a transformer costs about 6 * (number of parameters) flops per
    # token: 2 for the forward pass, 4 for the backward pass. Real training
    # reaches maybe 30-50% of peak matmul speed, so this is a rough estimate.
    params = 20e6
    realistic_flops = bf16 * 1e12 * 0.4
    tokens_per_sec = realistic_flops / (6 * params)
    print(f"rough estimate     : a 20M-param model should train at ~{tokens_per_sec / 1000:.0f}k tokens/sec")


def check_sdpa():
    """
    F.scaled_dot_product_attention computes softmax(Q K^T / sqrt(d)) V in one
    fused kernel (FlashAttention-style) without materializing the full
    (seq x seq) attention matrix. We'll write attention by hand first for
    understanding, then switch to this for speed. Here we check they agree.
    """
    import math

    import torch
    import torch.nn.functional as F

    print_header("Fused attention (scaled_dot_product_attention)")
    batch, heads, seq, head_dim = 2, 4, 128, 64
    q = torch.randn(batch, heads, seq, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # The same thing written out by hand, in float32 for a clean reference.
    scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(head_dim)
    causal_mask = torch.ones(seq, seq, device="cuda", dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal_mask, float("-inf"))
    manual = scores.softmax(dim=-1) @ v.float()

    max_diff = (fused.float() - manual).abs().max().item()
    # bf16 has ~3 significant decimal digits, so ~1e-2 differences are normal.
    ok = max_diff < 5e-2
    print(f"fused vs manual    : max difference {max_diff:.4f}  -> {'ok' if ok else 'MISMATCH'}")
    return ok


def check_compile():
    """
    torch.compile traces the model and fuses many small GPU operations into
    fewer, bigger kernels. On Linux it uses Triton under the hood; on Windows
    it needs the 'triton-windows' package. It's optional for us: everything
    works without it, just slower.
    """
    import torch

    print_header("torch.compile")

    def small_block(x):
        # A few elementwise ops in a row: a typical fusion opportunity.
        return torch.nn.functional.gelu(x * 2.0 + 1.0).sum(dim=-1)

    x = torch.randn(1024, 1024, device="cuda")
    try:
        compiled = torch.compile(small_block)
        start = time.perf_counter()
        result = compiled(x)
        torch.cuda.synchronize()
        compile_seconds = time.perf_counter() - start
        max_diff = (result - small_block(x)).abs().max().item()
        print(f"torch.compile      : works (first call took {compile_seconds:.1f}s, max diff {max_diff:.2e})")
        return True
    except Exception as error:  # compile failures come in many types
        first_line = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        print("torch.compile      : NOT available")
        print(f"  reason: {first_line[:200]}")
        print("  -> Fine for now. Training will run in eager mode (slower but identical results).")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check the training environment.")
    parser.add_argument("--no-compile", action="store_true", help="skip the torch.compile test")
    args = parser.parse_args()

    packages_ok = check_python_packages()
    cuda_ok = check_cuda()
    if not cuda_ok:
        sys.exit(1)
    bf16_ok = check_bf16()
    check_speed()
    sdpa_ok = check_sdpa()
    compile_ok = None if args.no_compile else check_compile()

    print_header("Summary")
    print(f"packages : {'ok' if packages_ok else 'MISSING SOME'}")
    print(f"cuda     : {'ok' if cuda_ok else 'FAIL'}")
    print(f"bf16     : {'ok' if bf16_ok else 'FAIL'}")
    print(f"sdpa     : {'ok' if sdpa_ok else 'FAIL'}")
    if compile_ok is None:
        print("compile  : skipped")
    else:
        print(f"compile  : {'ok' if compile_ok else 'unavailable (optional)'}")

    if not (packages_ok and bf16_ok and sdpa_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
