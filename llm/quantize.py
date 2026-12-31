"""
8-bit weights, for the browser demo (web/).

A trained weight is a 32-bit float, but the model doesn't need that much
precision to RUN. We store each weight matrix as whole numbers from -127 to
127, with one float per row, its scale:

    scale[row]     = max |weight[row]| / 127
    int8[row][col] = round(weight[row][col] / scale[row])
    weight[row][col] ≈ scale[row] * int8[row][col]

The largest weight of a row becomes ±127 and everything else falls in between,
so the rounding error is at most half a step: scale / 2.

Why one scale per ROW and not one per matrix: a single unusually large weight
stretches the scale, and with it the rounding error, of everything that
shares it. Per row, the damage stays in that row. The cost is one extra float
per 768 or 2,048 weights.

What stays in 32-bit floats: vectors (norm weights, biases). They're 0.1% of
the parameters, so shrinking them would save nothing.

This is "post-training quantization", the simplest kind: no retraining. It is
used for the download size only; the activations are still floats.
"""

import torch

SCALE_SUFFIX = ".scale"


def quantize_rows(weight):
    """(rows, columns) float -> (int8 matrix of the same shape, float32 scale per row)."""
    largest = weight.abs().amax(dim=1)
    # An all-zero row would give scale 0 and a division by zero; any scale works for it.
    scale = torch.where(largest > 0, largest / 127, torch.ones_like(largest))
    rounded = torch.round(weight / scale.unsqueeze(1)).clamp(-127, 127)
    return rounded.to(torch.int8), scale.float()


def quantize_state(state):
    """A model's {name: tensor}: every matrix becomes int8 plus "<name>.scale", vectors are kept."""
    quantized = {}
    for name, tensor in state.items():
        if tensor.dim() == 2:
            quantized[name], quantized[name + SCALE_SUFFIX] = quantize_rows(tensor)
        else:
            quantized[name] = tensor.float()
    return quantized


def dequantize_state(quantized):
    """Back to plain float matrices: what the 8-bit model effectively computes with."""
    state = {}
    for name, tensor in quantized.items():
        if name.endswith(SCALE_SUFFIX):
            continue
        if tensor.dtype == torch.int8:
            tensor = tensor.float() * quantized[name + SCALE_SUFFIX].unsqueeze(1)
        state[name] = tensor
    return state
