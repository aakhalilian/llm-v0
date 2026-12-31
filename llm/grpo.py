"""
Group Relative Policy Optimization (GRPO), milestone 12.

From DeepSeekMath (Shao et al. 2024), the RL algorithm of DeepSeek-R1 (2025).

THE SETTING: reinforcement learning on a language model. The model (the
"policy" π) writes an answer o to a prompt q; a reward r(q, o) says how good
it was. We want answers with high reward to become more likely.

THE SIMPLEST VERSION (REINFORCE): sample an answer, then
    gradient ∝ (r − b) · ∇ log π(o | q)
i.e. push up the log-probability of the answer's tokens if its reward beat
a baseline b, push it down otherwise. Without a baseline every answer with
positive reward gets pushed up (just less for worse ones), which is very noisy.

PPO (used for RLHF) learns the baseline with a second network, a "critic"
or value model, as big as the policy. GRPO's idea: sample a GROUP of G
answers to the same prompt and use THEIR average as the baseline:

    advantage A_i = (r_i − mean(r_1..r_G)) / std(r_1..r_G)

An answer is good if it beat its siblings. No critic needed. If all G
answers got the same reward (all right or all wrong), every A_i is 0 and
that prompt teaches nothing.

THE LOSS (per token t of answer i; the same advantage for all its tokens):

    ρ = π(o_t | q, o_<t) / π_old(o_t | q, o_<t)              probability ratio
    objective = min(ρ · A_i, clip(ρ, 1 − ε, 1 + ε) · A_i) − β · KL_t
    loss = −(1/G) Σ_i (1/|o_i|) Σ_t objective

  - π_old is the policy that SAMPLED the answers. With one update per batch
    of samples (our default), π = π_old at the moment of the update, so ρ = 1;
    its gradient is still ∇ log π, which is all REINFORCE needs. The ratio and
    clipping (from PPO) matter when the same samples are reused for several
    updates: they stop the policy from moving far on stale samples.
  - KL_t keeps the policy near the reference (m10_chat), so chatting doesn't
    break while it learns arithmetic. DeepSeekMath's unbiased, always
    non-negative estimator, with x = π_ref(o_t)/π(o_t):
        KL_t = x − log x − 1      (0 exactly when the two agree)

Every answer's tokens are averaged within the answer (1/|o_i|), as in the
paper. (Later work, "Dr. GRPO", points out that this favours short wrong
answers slightly; --loss-norm token averages over all tokens instead.)
"""

import torch
import torch.nn.functional as F


def group_advantages(rewards, group_size, eps=1e-4):
    """
    rewards: (N,) with N = prompts * group_size, each prompt's G answers next to each other.
    Returns (N,) advantages: reward minus its group's mean, divided by the group's std.
    """
    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, keepdim=True, unbiased=False)
    return ((grouped - mean) / (std + eps)).view(-1)


def token_log_probs(model, token_ids):
    """
    log π(token t | tokens < t) for every position t >= 1.
    token_ids: (B, T). Returns (B, T - 1) float32: column t-1 scores token t.
    """
    logits, _ = model(token_ids[:, :-1])
    targets = token_ids[:, 1:]
    return -F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1),
                            reduction="none").view(targets.shape)


def kl_estimate(log_probs, reference_log_probs):
    """Per-token KL(π || π_ref) estimate x − log x − 1 with x = π_ref/π (DeepSeekMath, eq. 4). >= 0."""
    log_ratio = reference_log_probs - log_probs
    return torch.exp(log_ratio) - log_ratio - 1


def grpo_loss(log_probs, old_log_probs, reference_log_probs, advantages, answer_mask, clip_eps=0.2, beta=0.04,
              loss_norm="sequence"):
    """
    All per-token tensors are (B, T - 1), aligned with token_log_probs' output.
    answer_mask: (B, T - 1) float, 1 where the token belongs to the answer (the
                 generated tokens, including the stop token when there is one).
    advantages:  (B,).
    loss_norm:   "sequence" = average within each answer, then over answers (GRPO);
                 "token"    = average over all answer tokens of the batch.
    Returns (loss, metrics).
    """
    ratio = torch.exp(log_probs - old_log_probs)
    advantage = advantages.unsqueeze(1)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantage
    kl = kl_estimate(log_probs, reference_log_probs)
    per_token = -(torch.minimum(unclipped, clipped) - beta * kl)

    if loss_norm == "sequence":
        lengths = answer_mask.sum(dim=1).clamp(min=1)
        loss = ((per_token * answer_mask).sum(dim=1) / lengths).mean()
    elif loss_norm == "token":
        loss = (per_token * answer_mask).sum() / answer_mask.sum().clamp(min=1)
    else:
        raise ValueError(f"loss_norm must be 'sequence' or 'token', not {loss_norm!r}")

    tokens = answer_mask.sum().clamp(min=1)
    metrics = {
        "kl": ((kl * answer_mask).sum() / tokens).item(),
        "clipped_fraction": ((((ratio - 1).abs() > clip_eps).float() * answer_mask).sum() / tokens).item(),
    }
    return loss, metrics
