"""
Muon: momentum + orthogonalization, for the 2D weight matrices of hidden layers.

Sources (both published, neither from DeepSeek or Anthropic):
  - Keller Jordan, "Muon: An optimizer for hidden layers in neural networks"
    (blog post, Dec 2024). Muon was developed in the NanoGPT speedrun.
  - Liu et al. (Moonshot AI), "Muon is Scalable for LLM Training" (2025):
    adds weight decay and the update scale that matches AdamW's, so AdamW's
    learning rate and weight decay can be reused.

THE PROBLEM
A weight matrix W (out x in) has a gradient G of the same shape. Write its
singular value decomposition  G = U S V^T. In transformers, a few singular
values of G (and of its momentum average) are usually much bigger than the
rest. An update proportional to G, or to Adam's elementwise-rescaled G,
mostly moves W along those few big directions; the many small directions
barely move, even though they can matter for learning.

THE IDEA
Keep the directions, drop the sizes: replace  M = U S V^T  by  O = U V^T.
O is the "orthogonalized" momentum: every singular value set to 1, so every
direction gets an equally large step. (Equivalently, O is the steepest-descent
direction when step size is measured by the spectral norm, the largest
amount a matrix can stretch a vector. Bernstein & Newhouse, 2024.)

THE UPDATE, per matrix, each step:
    M = momentum * M + (1 - momentum) * G         running average of the gradient
    U = (1 - momentum) * G + momentum * M         Nesterov: look one step further ahead
    O = NewtonSchulz(U)                           ~ U V^T, all singular values ~ 1
    W = W - lr * weight_decay * W                 decoupled weight decay (as in AdamW)
    W = W - lr * 0.2 * sqrt(max(rows, cols)) * O

Why 0.2 * sqrt(max(rows, cols)): an orthogonal (rows x cols) matrix has
min(rows, cols) singular values of 1, so its entries have RMS 1/sqrt(max(...)).
Multiplying by sqrt(max(...)) makes the RMS 1, and 0.2 brings it to the size
Moonshot measured for typical AdamW updates. The result: one learning rate
means the same per-entry step size for every matrix shape, and for AdamW.

Muon only makes sense for hidden-layer matrices. Embedding rows are looked
up, not multiplied (a row's gradient is only non-zero when its token
appears), and the output head and 1D gains/biases are not "hidden layers".
Those stay on AdamW; see llm/optimizers.py.
"""

import math

import torch

# Coefficients of the quintic Newton-Schulz polynomial, from Keller Jordan's
# implementation (also PyTorch's torch.optim.Muon). They were tuned to push
# small singular values up as fast as possible in 5 rounds.
NEWTON_SCHULZ_COEFFICIENTS = (3.4445, -4.7750, 2.0315)

# Update-size factor from Moonshot's paper (matches AdamW's typical update RMS).
ADAMW_MATCHING_SCALE = 0.2


def newton_schulz_orthogonalize(matrix, steps=5, eps=1e-7):
    """
    Approximate U V^T for  matrix = U S V^T, without computing an SVD.

    Works on one matrix (rows, cols) or a stack (batch, rows, cols); a stack
    is orthogonalized matrix by matrix.

    How it works. Each round computes, with A = X X^T,
        X <- a X + b A X + c A A X
    In SVD terms, X = U S V^T gives X X^T X = U S^3 V^T, so every round maps
    each singular value s to  p(s) = a s + b s^3 + c s^5  and leaves U and V
    untouched. p pushes any s in (0, 1] towards 1. After 5 rounds the singular
    values land roughly between 0.7 and 1.2, not exactly at 1. Keller Jordan
    found that this does not hurt training, while being much faster than
    iterating until they converge.

    The first division makes the largest singular value at most 1 (the
    Frobenius norm is always >= the largest singular value), so the
    iteration starts inside the range where it works.
    """
    a, b, c = NEWTON_SCHULZ_COEFFICIENTS
    # bf16: these are only matmuls, and the result is approximate anyway.
    x = matrix.bfloat16()
    # Work with the wide orientation (rows <= cols): X X^T is then the smaller
    # (rows x rows) matrix, which is cheaper.
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    norm = x.norm(dim=(-2, -1), keepdim=True)  # one norm per matrix in a stack
    x = x / norm.clamp(min=eps)
    for _ in range(steps):
        gram = x @ x.mT                         # A = X X^T     (rows x rows)
        polynomial = b * gram + c * (gram @ gram)  # b A + c A^2
        x = a * x + polynomial @ x              # a X + (b A + c A^2) X
    if transposed:
        x = x.mT
    return x


class Muon(torch.optim.Optimizer):
    """
    Muon for 2D parameters. Each param group may set "split": a fused matrix
    that is really several matrices stacked along the rows (our attention's
    qkv_projection is Q, K and V in one (3d x d) weight). With split=3, Q, K and
    V are orthogonalized separately. Orthogonalizing the stack as a whole
    would give them a shared set of directions and couple their step sizes.

    Milestone 7: a 3D parameter (n, rows, cols) is a stack of n independent
    matrices, such as the MoE's routed experts. Each is orthogonalized on its
    own, all n in one batched call.
    """

    def __init__(self, params, lr=1e-3, momentum=0.95, nesterov=True, weight_decay=0.0, ns_steps=5,
                 compile=False):
        defaults = {"lr": lr, "momentum": momentum, "nesterov": nesterov,
                    "weight_decay": weight_decay, "ns_steps": ns_steps, "split": 1}
        super().__init__(params, defaults)
        # Newton-Schulz is 15 small matmuls plus element-wise ops per matrix.
        # Run one by one, each is a separate GPU kernel launch, and launch
        # overhead dominates at our matrix sizes. torch.compile fuses the
        # element-wise ops, which cut the optimizer step from 43 to 27 ms
        # (small model). Same math, so results don't change.
        self.orthogonalize = newton_schulz_orthogonalize
        if compile:
            self.orthogonalize = torch.compile(newton_schulz_orthogonalize)
        for group in self.param_groups:
            for param in group["params"]:
                if param.dim() not in (2, 3):
                    raise ValueError(f"Muon is for 2D matrices (or 3D stacks of them); got shape {tuple(param.shape)}")
                if param.dim() == 3 and group["split"] != 1:
                    raise ValueError("a 3D stack is already split into its matrices; use split=1")
                if param.size(0) % group["split"] != 0:
                    raise ValueError(f"{param.size(0)} rows can't be split into {group['split']} matrices")

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            split = group["split"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad

                state = self.state[param]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buffer = state["momentum_buffer"]

                # 1. Momentum: M = momentum * M + (1 - momentum) * G   (lerp = linear interpolation)
                buffer.lerp_(grad, 1 - momentum)
                # 2. Nesterov: step along (1 - momentum) * G + momentum * M, the direction
                #    the momentum is about to move in. Plain momentum steps along M.
                if group["nesterov"]:
                    update = grad.lerp(buffer, momentum)
                else:
                    update = buffer

                # 3. Orthogonalize. A split matrix (k*r, c) is viewed as a stack (k, r, c)
                #    of k separate matrices; the view shares memory, no copy.
                #    A 3D parameter already is such a stack.
                if param.dim() == 3:
                    rows_per_matrix, columns = param.size(1), param.size(2)
                    stacked = update
                else:
                    rows_per_matrix, columns = param.size(0) // split, param.size(1)
                    stacked = update.view(split, rows_per_matrix, columns)
                orthogonal = self.orthogonalize(stacked, steps=group["ns_steps"])
                orthogonal = orthogonal.view_as(param).to(param.dtype)

                # 4. Decoupled weight decay, exactly as in AdamW.
                if weight_decay != 0:
                    param.mul_(1 - lr * weight_decay)

                # 5. Step, scaled so the per-entry RMS is 0.2 * lr whatever the shape.
                shape_scale = ADAMW_MATCHING_SCALE * math.sqrt(max(rows_per_matrix, columns))
                param.add_(orthogonal, alpha=-lr * shape_scale)
