"""
Normalization layers.

Milestone 3: LayerNorm, as in GPT-2.
Milestone 4: RMSNorm, as in Llama and DeepSeek. Chosen with ModelConfig.norm.

Why normalize at all: each block adds its output to the residual stream, so
without normalization the vectors' sizes can drift up or down layer after
layer. A norm layer rescales each token's vector to a standard size before
it goes into attention or the MLP, which keeps training stable.
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    For each token's vector x (length d_model), independently:

        x_hat = (x - mean(x)) / sqrt(var(x) + eps)     center to 0, scale to 1
        out   = x_hat * weight + bias                    learned per-feature rescale

    `weight` (gamma) starts at 1 and `bias` (beta) at 0, so at initialization
    the layer is a pure standardization, and training can undo it per feature
    if that helps.

    This is the same math as torch.nn.LayerNorm (a test checks that); it's
    written out so every step is visible.
    """

    def __init__(self, dim, bias=True, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x):
        # Statistics in float32 even under bf16 autocast: variance of small
        # numbers is exactly where bf16's 7-bit mantissa would hurt.
        input_dtype = x.dtype
        x = x.float()
        mean = x.mean(dim=-1, keepdim=True)
        # Biased variance (divide by d, not d-1), matching the original paper.
        variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(variance + self.eps)
        out = x_hat * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out.to(input_dtype)


class RMSNorm(nn.Module):
    """
    Root-mean-square norm (Zhang & Sennrich, 2019):

        out = x / sqrt(mean(x²) + eps) * weight

    LayerNorm without the mean subtraction and without the bias. The paper's
    finding: re-centering contributes almost nothing; re-SCALING is what
    stabilizes training. Dropping the mean saves a reduction per call and
    makes the layer slightly simpler. Used by Llama, DeepSeek, Qwen, Gemma.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()  # statistics in float32, as in LayerNorm
        root_mean_square = torch.sqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        return (x / root_mean_square * self.weight).to(input_dtype)


def make_norm(config, dim=None):
    """Build the norm layer the config asks for (dim defaults to d_model)."""
    if dim is None:
        dim = config.d_model
    if config.norm == "layernorm":
        return LayerNorm(dim, bias=config.bias)
    if config.norm == "rmsnorm":
        return RMSNorm(dim)
    raise ValueError(f"unknown norm {config.norm!r}")
