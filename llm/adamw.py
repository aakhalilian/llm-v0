"""
AdamW, written out by hand.

Plain gradient descent moves every weight by lr * gradient. That works badly
when different weights have gradients of very different sizes, or gradients
that are noisy. Adam keeps two running averages per weight:

    m = beta1 * m + (1 - beta1) * g        "momentum": the average gradient direction
    v = beta2 * v + (1 - beta2) * g²       the average squared gradient (its typical size)

and steps by   lr * m / (sqrt(v) + eps).

Dividing by sqrt(v) gives every weight its own step size: a weight with big
gradients takes proportionally smaller steps, and one with tiny gradients
takes bigger ones. Roughly, each weight moves ~lr per step, whatever its
gradient's scale.

Bias correction: m and v start at 0, so for the first steps they're too
small (biased towards 0). Dividing by (1 - beta^t) fixes that exactly.

The "W" (Loshchilov & Hutter, 2019): weight decay pulls weights towards 0,

    w = w - lr * weight_decay * w

and AdamW applies it DIRECTLY to the weight, separate from the gradient. The
older "Adam + L2" added it to the gradient instead, where the 1/sqrt(v)
scaling distorted it. Decoupling makes the decay behave as intended.

Only the update math is ours. We inherit from torch.optim.Optimizer just for
the plumbing: param_groups, state_dict save/load and zero_grad.
"""

import math

import torch


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()  # the update itself must not be tracked by autograd
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad

                # Per-parameter state, created on the first step.
                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(param)  # first moment (mean)
                    state["v"] = torch.zeros_like(param)  # second moment (uncentered variance)
                state["step"] += 1
                step = state["step"]
                m = state["m"]
                v = state["v"]

                # 1. Decoupled weight decay: shrink the weight directly.
                if weight_decay != 0:
                    param.mul_(1 - lr * weight_decay)

                # 2. Update the running averages (in place, to save memory).
                m.mul_(beta1).add_(grad, alpha=1 - beta1)              # m = b1*m + (1-b1)*g
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)    # v = b2*v + (1-b2)*g*g

                # 3. Bias-corrected step: lr * m_hat / (sqrt(v_hat) + eps),
                #    where m_hat = m / (1 - b1^t) and v_hat = v / (1 - b2^t).
                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                denominator = (v.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                step_size = lr / bias_correction1
                param.addcdiv_(m, denominator, value=-step_size)       # w -= step_size * m / denom


def make_param_groups(model, weight_decay):
    """
    Split parameters into "decay" and "no decay" groups.

    Weight decay is for the big weight MATRICES (Linear weights, embeddings),
    where it discourages any single weight from growing huge. Biases and
    LayerNorm gains are 1-D vectors that set offsets and scales; pulling them
    toward 0 would just fight their job. Rule of thumb, as in nanoGPT:
    decay if param.dim() >= 2.
    """
    decay = []
    no_decay = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
