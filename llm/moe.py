"""
DeepSeekMoE: a mixture-of-experts MLP (DeepSeekMoE, Dai et al. 2024; DeepSeek-V2 and V3).

THE PROBLEM
    Most of a transformer's parameters live in its MLPs, and every token goes
    through all of them. More parameters = more knowledge, but also more
    compute for every single token.

THE IDEA: many small MLPs, and each token uses only a few
    Replace the one MLP with many "experts" (small MLPs) and a router. The
    router scores every expert for every token; only the k best-scoring
    experts run. Total parameters grow with the number of experts, but the
    compute per token depends only on k. DeepSeek-V3: 671B parameters, 37B
    active per token.

DEEPSEEK'S CHOICES (all implemented here)
    1. Fine-grained experts: many SMALL experts, several chosen per token
       (V3: 256 experts, 8 chosen, each 1/9 the width of a dense MLP), instead
       of a few big ones. More possible combinations, more specialized experts.
    2. Shared experts: a few experts that EVERY token uses (V3: 1, V2: 2).
       They hold common knowledge, so the routed experts don't each relearn it.
    3. Sigmoid affinities (V3): s_i = sigmoid(u · e_i) for expert i, where u is
       the token's vector and e_i is the expert's row of the router matrix.
       The chosen experts' affinities are normalized to sum to 1 and used as
       mixing weights:

           chosen  = top-k of (s_i + b_i)
           g_i     = s_i / Σ_{j in chosen} s_j          (for i in chosen)
           output  = shared(u) + Σ_{i in chosen} g_i · expert_i(u)

    4. Auxiliary-loss-free load balancing (Wang et al. 2024, used in V3):
       b_i is a per-expert BIAS that only affects WHICH experts are chosen,
       never the mixing weights g_i. After every training step:

           b_i ← b_i + γ · sign(mean load − load_i)

       an overloaded expert's bias goes down (it gets picked less), an
       underloaded one's goes up. No gradient, no extra loss term competing
       with the language-modeling loss. γ = 0.001 (DeepSeek-V3).

    For comparison, the classic method (moe_balance = "aux_loss") adds
       L_balance = α Σ_i f_i · P_i
    to the loss, where f_i is expert i's share of the routed tokens (scaled so
    that 1 = its fair share) and P_i its average normalized affinity. The
    product is smallest when both are uniform. It works, but its gradient
    pulls the router away from what's best for predicting text.

    And DeepSeek keeps the first layer(s) dense (V3: the first 3 of 61), which
    is ModelConfig.moe_dense_layers; see mlp.py.

NOT IMPLEMENTED (multi-GPU only): device- and node-limited routing, expert
parallelism, and V3's small sequence-wise balance loss (a safety net next to
the bias; we compare the bias against the classic loss instead).

HOW THE EXPERTS RUN (no custom kernels)
    Every token picks k experts, so there are N*k (token, expert) pairs. Sort
    the pairs by expert, so each expert's tokens sit next to each other in
    one long list. Then two ways to run them (ModelConfig.moe_impl):
      "loop"     cut the list into one slice per expert and loop over the
                 experts in Python. Easy to read; DeepSeek's reference
                 inference code does the same. Slow: 3 small matmuls per
                 expert, and Python must wait for the GPU to learn the slice sizes.
      "grouped"  torch._grouped_mm: one call that multiplies slice i by
                 expert i's matrix, for all experts at once, given only
                 where each slice ends. Same numbers (a test checks), about
                 2x faster on this GPU. It's a built-in PyTorch op made for
                 MoE, though still "private" (the leading underscore), so the
                 loop stays as the readable reference.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.mlp import SwiGLUMLP


class DeepSeekMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.moe_routed_experts
        self.top_k = config.moe_top_k
        self.balance = config.moe_balance
        self.bias_update_rate = config.moe_bias_update_rate
        self.aux_loss_weight = config.moe_aux_loss_weight
        self.impl = config.moe_impl
        d_model = config.d_model
        hidden = config.moe_expert_hidden

        # Shared experts. n SwiGLU experts that every token uses, with outputs
        # summed, are exactly ONE SwiGLU with n times the hidden width (the
        # sum over experts is a sum over hidden units). So one module does it,
        # as in DeepSeek's code.
        self.shared_experts = None
        if config.moe_shared_experts > 0:
            self.shared_experts = SwiGLUMLP(config, hidden=config.moe_shared_experts * hidden)

        # Router: one row e_i per routed expert. Its scores are like a tiny
        # classifier "which experts suit this token?". Kept on AdamW (see optimizers.py).
        self.router = nn.Linear(d_model, self.num_experts, bias=False)

        # Routed experts, stored as stacks: expert i's matrices are
        # gate_weights[i], up_weights[i], down_weights[i]. One tensor per kind
        # (instead of 30 separate Linear layers) lets Muon orthogonalize all
        # experts in one batched call. Shapes follow nn.Linear: (out, in).
        self.gate_weights = nn.Parameter(torch.empty(self.num_experts, hidden, d_model))
        self.up_weights = nn.Parameter(torch.empty(self.num_experts, hidden, d_model))
        self.down_weights = nn.Parameter(torch.empty(self.num_experts, d_model, hidden))
        # The model's GPT-2 init only touches nn.Linear layers, so these are
        # initialized here with the same rule: std 0.02, and the residual-
        # writing down projection scaled by 1/sqrt(2 * n_layer).
        nn.init.normal_(self.gate_weights, std=0.02)
        nn.init.normal_(self.up_weights, std=0.02)
        nn.init.normal_(self.down_weights, std=0.02 / math.sqrt(2 * config.n_layer))

        # Per-expert bias b_i for choosing experts. A buffer, not a Parameter:
        # it is never trained by gradients, only nudged by update_bias().
        # Persistent, so it's saved in checkpoints: routing at inference needs it.
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))
        # Tokens routed to each expert during the current training step (for
        # the bias update), and since the last log line (for the usage plots).
        self.register_buffer("step_load", torch.zeros(self.num_experts), persistent=False)
        self.register_buffer("load_since_log", torch.zeros(self.num_experts), persistent=False)
        # The balance loss of the latest training forward ("aux_loss" mode only); GPT.forward adds it.
        self.aux_loss = None

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route(self, x):
        """
        x: (N, d_model) tokens.
        Returns (chosen_experts (N, k) int, gates (N, k), affinities (N, E)).
        """
        # Router math in float32: tiny matmul, and close scores decide the top-k.
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x.float(), self.router.weight.float())   # (N, E)
        affinities = torch.sigmoid(logits)                               # s_i in (0, 1)

        # The bias changes the RANKING only. No gradient flows through topk's
        # indices, and the bias doesn't appear in the gates below.
        selection_scores = affinities + self.expert_bias
        chosen_experts = selection_scores.topk(self.top_k, dim=-1).indices   # (N, k)

        # Mixing weights: the chosen experts' own affinities, normalized to sum to 1.
        chosen_affinities = affinities.gather(-1, chosen_experts)            # (N, k)
        gates = chosen_affinities / chosen_affinities.sum(dim=-1, keepdim=True)
        return chosen_experts, gates, affinities

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def run_experts_loop(self, sorted_tokens, tokens_per_expert):
        """
        The readable version. sorted_tokens: (N*k, d), grouped by expert.
        Each routed expert is a SwiGLU MLP: W_down (SiLU(W_gate x) * (W_up x)).
        """
        # .tolist() copies the counts to the CPU, so Python knows where to cut.
        # Python has to wait for the GPU here, once per layer.
        slices = sorted_tokens.split(tokens_per_expert.tolist())
        outputs = []
        for index, tokens in enumerate(slices):
            gate = F.silu(F.linear(tokens, self.gate_weights[index]))
            content = F.linear(tokens, self.up_weights[index])
            outputs.append(F.linear(gate * content, self.down_weights[index]))
        return torch.cat(outputs)

    def run_experts_grouped(self, sorted_tokens, tokens_per_expert):
        """
        The same computation with grouped matmuls. offsets[i] = where expert
        i's slice ENDS in sorted_tokens (a running total of the counts), so
        rows offsets[i-1]..offsets[i]-1 are multiplied by expert i's matrix.
        Nothing is copied to the CPU.
        """
        # Under autocast, compute in its dtype (bf16), like F.linear would.
        dtype = torch.get_autocast_dtype(sorted_tokens.device.type) \
            if torch.is_autocast_enabled(sorted_tokens.device.type) else sorted_tokens.dtype
        offsets = tokens_per_expert.cumsum(0).to(torch.int32)
        tokens = sorted_tokens.to(dtype)

        def grouped_linear(inputs, weights):
            # weights are stored (experts, out, in) like nn.Linear; the op wants (experts, in, out).
            return torch._grouped_mm(inputs, weights.to(dtype).transpose(-2, -1), offs=offsets)

        gate = F.silu(grouped_linear(tokens, self.gate_weights))
        content = grouped_linear(tokens, self.up_weights)
        return grouped_linear(gate * content, self.down_weights)

    def forward(self, x):
        batch, seq_len, d_model = x.shape
        tokens = x.reshape(-1, d_model)                       # (N, d), N = B * T
        chosen_experts, gates, affinities = self.route(tokens)

        # --- Dispatch: group the N*k (token, expert) pairs by expert ---------
        flat_experts = chosen_experts.reshape(-1)             # (N*k,) expert of each pair
        # Stable sort keeps tokens in order within each expert.
        order = flat_experts.argsort(stable=True)
        token_of_pair = order // self.top_k                   # pair p belongs to token p // k
        gate_of_pair = gates.reshape(-1)[order]
        # How many pairs each expert got: count the 1s per expert. (scatter_add
        # rather than bincount: its output size is fixed at E, which
        # torch.compile prefers.)
        tokens_per_expert = torch.zeros(self.num_experts, dtype=torch.long, device=x.device)
        tokens_per_expert.scatter_add_(0, flat_experts, torch.ones_like(flat_experts))

        sorted_tokens = tokens[token_of_pair]                 # (N*k, d), each expert's tokens together
        if self.impl == "grouped":
            expert_outputs = self.run_experts_grouped(sorted_tokens, tokens_per_expert)
        else:
            expert_outputs = self.run_experts_loop(sorted_tokens, tokens_per_expert)
        expert_outputs = expert_outputs * gate_of_pair.unsqueeze(-1).to(expert_outputs.dtype)

        # --- Combine: add each pair's weighted output back to its token -------
        routed = torch.zeros_like(tokens)
        routed.index_add_(0, token_of_pair, expert_outputs.to(tokens.dtype))

        output = routed
        if self.shared_experts is not None:
            output = output + self.shared_experts(tokens)

        self.aux_loss = None
        if self.training:
            # Bookkeeping for load balancing and usage plots (no gradients).
            counts = tokens_per_expert.detach().float()
            self.step_load += counts
            self.load_since_log += counts
            if self.balance == "aux_loss":
                self.aux_loss = self.balance_loss(tokens_per_expert, affinities)

        return output.view(batch, seq_len, d_model)

    # ------------------------------------------------------------------
    # Load balancing
    # ------------------------------------------------------------------

    def balance_loss(self, tokens_per_expert, affinities):
        """
        The classic auxiliary balance loss (DeepSeekMoE's expert-level loss):
            α Σ_i f_i · P_i
        f_i = expert i's share of the N*k routed pairs, times E (so a fair share is 1).
        P_i = expert i's affinity, normalized over all experts, averaged over tokens.
        With perfect balance it equals α. Only P carries a gradient (counts
        aren't differentiable); it pushes affinities of busy experts down.
        """
        num_tokens = affinities.size(0)
        share = tokens_per_expert.float() * self.num_experts / (num_tokens * self.top_k)   # f_i
        normalized = affinities / affinities.sum(dim=-1, keepdim=True)
        mean_affinity = normalized.mean(dim=0)                                               # P_i
        return self.aux_loss_weight * (share * mean_affinity).sum()

    @torch.no_grad()
    def update_bias(self):
        """
        DeepSeek-V3's auxiliary-loss-free balancing, called once per training
        step after the optimizer: each expert's bias moves by a fixed small
        amount towards balance. Then the step's load is reset.
        """
        if self.balance == "bias":
            mean_load = self.step_load.mean()
            # sign(+) for underloaded experts (raise the bias), sign(-) for overloaded ones.
            self.expert_bias += self.bias_update_rate * torch.sign(mean_load - self.step_load)
        self.step_load.zero_()

    def inactive_parameters(self):
        """Routed-expert parameters a single token does NOT use: (E - k) of the E experts."""
        per_expert = self.gate_weights[0].numel() + self.up_weights[0].numel() + self.down_weights[0].numel()
        return (self.num_experts - self.top_k) * per_expert


# ----------------------------------------------------------------------
# Helpers for train.py: act on every MoE layer of a model
# ----------------------------------------------------------------------

def moe_layers(model):
    return [module for module in model.modules() if isinstance(module, DeepSeekMoE)]


def update_load_balancing(model):
    """After each optimizer step: nudge every MoE layer's biases (if "bias" balancing) and reset step loads."""
    for layer in moe_layers(model):
        layer.update_bias()


def total_aux_loss(model):
    """
    Sum of the balance losses from the latest training forward ("aux_loss"
    mode); 0 otherwise. train.py adds it to the cross-entropy before backward.
    """
    total = 0.0
    for layer in moe_layers(model):
        if layer.aux_loss is not None:
            total = total + layer.aux_loss
    return total


def read_and_reset_expert_load(model):
    """Per MoE layer, the fraction of routed pairs each expert got since the last call."""
    fractions = []
    for layer in moe_layers(model):
        load = layer.load_since_log
        fractions.append((load / load.sum().clamp(min=1)).tolist())
        load.zero_()
    return fractions


def max_violation(fractions):
    """
    MaxVio (Wang et al. 2024): how far the busiest expert is above a fair
    share, as a fraction of the fair share. 0 = perfectly balanced; 1 = the
    busiest expert gets twice its share.
    """
    fair_share = 1.0 / len(fractions)
    return max(fractions) / fair_share - 1.0
