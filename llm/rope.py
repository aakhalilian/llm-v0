"""
RoPE: rotary position embeddings (Su et al., 2021, "RoFormer").

Instead of ADDING a learned position vector to each token, RoPE ROTATES the
query and key vectors by an angle that depends on the token's position.

Picture each head's 64-dim vector as 32 pairs of numbers, i.e. 32 points in a
2-D plane. For a token at position m, pair i is rotated by the angle m * θ_i:

    θ_i = base^(-2i / head_dim)        i = 0 .. head_dim/2 - 1,  base = 10000

    [x1']   [cos(mθ)  -sin(mθ)] [x1]
    [x2'] = [sin(mθ)   cos(mθ)] [x2]

Pair 0 spins fastest (θ = 1 radian per position); the last pair spins very
slowly (θ ≈ 1/10000). Like the hands of a clock: fast hands tell nearby
positions apart, slow hands tell far-apart positions apart.

Why it works: rotating q by angle a and k by angle b changes their dot product
to depend on (a - b) only. So the attention score between positions m and n
depends on the DISTANCE m - n, not on where in the sequence they are. The model
gets relative position for free, with zero learned parameters.

Only Q and K are rotated, never V: position should affect WHICH tokens are
attended to, not the content that's passed along.

Layout note: we pair dimension i with dimension i + head_dim/2 (the
"rotate-half" layout used by GPT-NeoX and Llama in Hugging Face). The original
paper pairs neighbours (0,1), (2,3), ... Both are the same math with the
dimensions shuffled.
"""

import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Precomputes cos and sin of every angle once, for every position up to max_positions."""

    def __init__(self, head_dim, max_positions, base=10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE needs an even head_dim (it rotates pairs of dimensions)")
        half = head_dim // 2
        # θ_i for each pair: base^(-2i/head_dim), i = 0..half-1.
        pair_indices = torch.arange(half, dtype=torch.float32)
        frequencies = base ** (-2.0 * pair_indices / head_dim)            # (half,)
        positions = torch.arange(max_positions, dtype=torch.float32)       # (T,)
        # The angle for position m and pair i is m * θ_i: an outer product.
        angles = torch.outer(positions, frequencies)                       # (T, half)
        # Buffers: move to the GPU with the model, not learned, not saved.
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x, start_position=0):
        """
        Rotate x, shaped (B, n_head, T, head_dim), for positions
        start_position .. start_position + T - 1. (start_position lets the KV
        cache in milestone 9 rotate a new token at its true position.)
        """
        seq_len = x.size(-2)
        cos = self.cos[start_position : start_position + seq_len]  # (T, half)
        sin = self.sin[start_position : start_position + seq_len]
        return apply_rotation(x, cos, sin)


def apply_rotation(x, cos, sin):
    """
    Rotate pairs (x1[i], x2[i]) by angle with the given cos/sin, where x1 is the
    first half of the last dimension and x2 the second half.
    cos/sin are (T, half) and broadcast over batch and heads.
    """
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    # Do the rotation in float32: angles at large positions need the precision.
    x1_float = x1.float()
    x2_float = x2.float()
    rotated_1 = x1_float * cos - x2_float * sin
    rotated_2 = x1_float * sin + x2_float * cos
    return torch.cat([rotated_1, rotated_2], dim=-1).to(x.dtype)
