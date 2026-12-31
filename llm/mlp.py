"""
The feed-forward network (MLP) inside each transformer block.

Milestone 3: GELU MLP, as in GPT-2.
Milestone 4: SwiGLU, as in Llama and DeepSeek. Chosen with ModelConfig.mlp.

Attention moves information BETWEEN positions; the MLP then processes each
position on its own (the same weights applied to every token). It widens the
vector 4x, applies a non-linearity, and projects back:

    MLP(x) = W_down · GELU(W_up · x)

Two-thirds of each block's parameters are here. A common interpretation is
that the MLP stores much of what the model "knows" (e.g. that after "Once
upon a" comes " time"), while attention decides what to look up.
"""

import torch.nn as nn
import torch.nn.functional as F


class GeluMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config.mlp_ratio * config.d_model
        self.up_projection = nn.Linear(config.d_model, hidden, bias=config.bias)
        self.down_projection = nn.Linear(hidden, config.d_model, bias=config.bias)

    def forward(self, x):
        # GELU(x) = x * Phi(x), where Phi is the standard normal CDF: a smooth
        # version of ReLU that lets small negative values through a little.
        # GPT-2 used the tanh approximation of it, so we do too.
        return self.down_projection(F.gelu(self.up_projection(x), approximate="tanh"))


def swiglu_hidden_size(config):
    """
    SwiGLU has THREE matrices (gate, up, down) instead of two. To keep the
    parameter count equal to the GELU MLP, the hidden width shrinks by 2/3:
        GELU:   2 * d * (4d)          = 8d²
        SwiGLU: 3 * d * (2/3 * 4d)    = 8d²
    Rounded up to a multiple of 64, which GPU matmuls like.
    For d_model = 384: 2/3 * 1536 = 1024 exactly.
    """
    target = int(2 * config.mlp_ratio * config.d_model / 3)
    return 64 * ((target + 63) // 64)


class SwiGLUMLP(nn.Module):
    """
    Gated MLP (Shazeer, 2020, "GLU Variants Improve Transformer"):

        MLP(x) = W_down · ( SiLU(W_gate · x)  ⊙  (W_up · x) )

    SiLU(z) = z * sigmoid(z), the "swish" in Swi-GLU. The gate branch decides,
    per hidden feature, how much of the up branch passes through (⊙ is
    element-wise multiplication). Multiplying two learned projections lets the
    MLP express interactions a single non-linearity can't easily express.
    """

    def __init__(self, config, hidden=None):
        super().__init__()
        # hidden defaults to the dense size; MoE's shared experts pass their own.
        if hidden is None:
            hidden = swiglu_hidden_size(config)
        self.gate_projection = nn.Linear(config.d_model, hidden, bias=config.bias)
        self.up_projection = nn.Linear(config.d_model, hidden, bias=config.bias)
        self.down_projection = nn.Linear(hidden, config.d_model, bias=config.bias)

    def forward(self, x):
        gate = F.silu(self.gate_projection(x))
        content = self.up_projection(x)
        return self.down_projection(gate * content)


def make_mlp(config):
    """A dense MLP. (mlp="moe" is handled in model.py: its first layers are dense SwiGLU.)"""
    if config.mlp == "gelu":
        return GeluMLP(config)
    if config.mlp in ("swiglu", "moe"):
        return SwiGLUMLP(config)
    raise ValueError(f"unknown mlp {config.mlp!r}")
