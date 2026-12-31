"""
Which optimizer trains which parameter.

--optimizer adamw   (default, the M3/M4 recipe)
    One AdamW for everything, matrices with weight decay, vectors without.

--optimizer muon    (milestone 5)
    Muon for the 2D weight matrices inside the transformer blocks: attention's
    qkv and output projections, the MLP's up/gate/down projections. These are
    most of the model (40.0M of the big model's 40.7M parameters).
    AdamW for everything else:
      - the token embedding (and the lm_head, which is the same matrix when
        tied): its rows are looked up, not multiplied, so a row only gets a
        gradient when its token appears. Orthogonalizing would spread an update
        over rows whose tokens weren't even in the batch.
      - an untied lm_head: it maps to vocabulary scores; Keller Jordan and
        Moonshot both keep it on AdamW, which worked better empirically.
      - biases and norm gains: 1D vectors, which have no "directions" to
        orthogonalize.
      - (milestone 7) the MoE router: like the lm_head it's a classifier,
        scoring experts instead of words, so it gets the lm_head's treatment.
    The MoE's routed experts are 3D stacks (experts, rows, cols); Muon
    orthogonalizes each expert's matrix separately. The per-expert bias is a
    buffer, not a parameter: no optimizer touches it (moe.py updates it).
    (Milestone 8) the MTP modules' matrices (their block and their 2d -> d
    projection) are hidden matrices too, so they go to Muon.

Both cases return a LIST of optimizers; train.py calls step() on each.
Every param group stores "peak_lr", its learning rate at the top of the
schedule; train.py multiplies it by the schedule's factor at each step.
"""

from llm.adamw import AdamW, make_param_groups
from llm.muon import Muon


def split_parameters_for_muon(model):
    """
    Return (fused_qkv_matrices, other_block_matrices, adamw_parameters).
    The first two go to Muon, the third to AdamW.
    named_parameters() lists a tied matrix only once (as token_embedding.weight),
    so tied weights land on AdamW exactly once.
    """
    fused_qkv_matrices = []
    other_block_matrices = []
    adamw_parameters = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_router = name.endswith("router.weight")
        # Hidden matrices live in the main blocks and (milestone 8) in the MTP
        # modules: their extra block and the 2d -> d projection.
        is_hidden_matrix = (param.dim() in (2, 3) and name.startswith(("blocks.", "mtp_modules."))
                            and not is_router)
        if is_hidden_matrix and name.endswith("qkv_projection.weight"):
            fused_qkv_matrices.append(param)
        elif is_hidden_matrix:
            other_block_matrices.append(param)
        else:
            adamw_parameters.append(param)
    return fused_qkv_matrices, other_block_matrices, adamw_parameters


class _ParameterList:
    """Lets make_param_groups (which calls model.parameters()) work on a plain list."""

    def __init__(self, parameters):
        self._parameters = parameters

    def parameters(self):
        return iter(self._parameters)


def build_optimizers(model, train_config):
    if train_config.optimizer == "adamw":
        groups = make_param_groups(model, train_config.weight_decay)
        optimizers = [AdamW(groups, lr=train_config.learning_rate,
                            betas=(train_config.beta1, train_config.beta2))]
    elif train_config.optimizer == "muon":
        fused_qkv, other_matrices, rest = split_parameters_for_muon(model)
        muon_groups = [
            # Q, K and V are three matrices stored as one: orthogonalize each separately.
            {"params": fused_qkv, "split": 3},
            {"params": other_matrices, "split": 1},
        ]
        muon = Muon(muon_groups, lr=train_config.muon_learning_rate,
                    momentum=train_config.muon_momentum,
                    weight_decay=train_config.weight_decay,
                    ns_steps=train_config.muon_ns_steps,
                    # Compile only on the GPU; on the CPU (tests) inductor needs a C++ compiler.
                    compile=train_config.compile and any(p.is_cuda for p in other_matrices))
        # The leftovers get exactly the AdamW treatment they had before.
        adamw_groups = make_param_groups(_ParameterList(rest), train_config.weight_decay)
        adamw = AdamW(adamw_groups, lr=train_config.learning_rate,
                      betas=(train_config.beta1, train_config.beta2))
        optimizers = [muon, adamw]
    else:
        raise ValueError(f"unknown optimizer {train_config.optimizer!r}")

    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["peak_lr"] = group["lr"]
    return optimizers


def set_learning_rates(optimizers, multiplier):
    """Scale every group's peak learning rate by the schedule's factor for this step."""
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["peak_lr"] * multiplier
