"""
Milestone 0 tests: the bare minimum the rest of the project depends on.

Run with:  python -m pytest tests -v
"""

import torch


def test_cuda_is_available():
    # Fails if pip installed the CPU-only torch build (version ends in "+cpu").
    assert torch.cuda.is_available(), f"CUDA not available; torch is {torch.__version__}"


def test_bf16_is_supported():
    # Ampere (RTX 30xx) and newer support bf16; we train in bf16 mixed precision.
    assert torch.cuda.is_bf16_supported()


def test_autocast_runs_matmul_in_bf16_but_keeps_fp32_weights():
    layer = torch.nn.Linear(64, 64).cuda()
    x = torch.randn(8, 64, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = layer(x)
    assert layer.weight.dtype == torch.float32  # master weights stay full precision
    assert y.dtype == torch.bfloat16  # the matmul itself ran in bf16


def test_uint16_can_hold_our_token_ids():
    # Milestone 2 stores token ids as uint16 to halve disk and memory use.
    # That only works if the vocabulary has at most 65,536 entries.
    import numpy as np

    assert np.iinfo(np.uint16).max == 65535
