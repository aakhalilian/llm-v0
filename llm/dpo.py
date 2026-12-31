"""
Direct Preference Optimization (Rafailov et al. 2023), milestone 11.

THE DATA: preference pairs (prompt x, chosen answer y_w, rejected answer y_l).
Here the AI judge (ai_feedback.py) decided which is which.

HOW RLHF USES SUCH PAIRS (Christiano et al. 2017; Ouyang et al. 2022; Bai et al. 2022)
    1. Train a separate REWARD MODEL r(x, y) so that r(x, y_w) > r(x, y_l)
       (the Bradley-Terry model: P(y_w preferred) = sigmoid(r_w - r_l)).
    2. Run reinforcement learning (PPO): sample answers from the policy,
       score them with r, and push the policy toward high reward, with a
       penalty β·KL(policy || reference) so it can't drift far from the
       starting model (which would let it exploit the reward model's flaws).
    RLAIF / Constitutional AI is exactly this with AI-written labels
    instead of human ones.

WHAT DPO NOTICES
    For that KL-penalized objective the best possible policy has a closed form:
        π*(y|x) ∝ π_ref(y|x) · exp(r(x, y) / β)
    Turn it around and the reward is hidden inside the policy itself:
        r(x, y) = β · log(π(y|x) / π_ref(y|x)) + (a term that depends only on x)
    Put that into the Bradley-Terry loss; the x-only term cancels between
    y_w and y_l. What's left needs no reward model and no sampling at all:

        loss = -log sigmoid( β · [ (log π(y_w|x) - log π_ref(y_w|x))
                                 - (log π(y_l|x) - log π_ref(y_l|x)) ] )

    In words: raise the chosen answer's probability and lower the rejected
    one's, RELATIVE to the frozen reference model. β sets how strongly it
    may move away from the reference (small β = a looser leash).
    The bracket times β is called the "implicit reward margin". When the
    policy equals the reference, it is 0 and the loss is log 2 = 0.693.

    log π(y|x) is the sum of the log-probabilities of the answer's tokens,
    given the prompt: next-token prediction, scored only on the answer
    (the same reply mask as SFT, chat_template.py).

NOISY LABELS (label smoothing, "conservative DPO", Mitchell 2023)
    If a label is wrong with probability ε, the expected loss is
        (1 - ε) · loss(chosen over rejected) + ε · loss(rejected over chosen).
    With an AI judge that's only sometimes right, this stops DPO from
    pushing the margin to infinity on pairs that may be mislabeled.
    ε can be one number for all pairs, or per pair: 1 - P(chosen is better)
    from the judge ("soft labels").
"""

import torch
import torch.nn.functional as F


def answer_log_probs(model, token_ids, answer_mask):
    """
    Sum of log p(token) over each row's answer tokens.

    token_ids:   (B, T) a rendered conversation (chat_template.render_conversation),
                 right-padded; padding has answer_mask 0.
    answer_mask: (B, T) 1 where the token belongs to the answer (reply + its <|end|>).
    Returns (B,) float32.

    The token at position t is predicted from positions < t, so the logits
    at position t - 1 score token t: inputs are token_ids[:, :-1], targets
    token_ids[:, 1:], and the mask is shifted the same way.
    """
    logits, _ = model(token_ids[:, :-1])
    targets = token_ids[:, 1:]
    token_log_probs = -F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1),
                                       reduction="none").view(targets.shape)
    return (token_log_probs * answer_mask[:, 1:]).sum(dim=-1)


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta, label_smoothing=0.0):
    """
    All four inputs: (B,) summed answer log-probabilities.
    label_smoothing: a float or a (B,) tensor, the probability that each label is wrong.
    Returns (loss, metrics) where loss is the batch mean and metrics holds
    detached batch means for logging.
    """
    chosen_reward = beta * (policy_chosen - reference_chosen)        # implicit rewards
    rejected_reward = beta * (policy_rejected - reference_rejected)
    margin = chosen_reward - rejected_reward
    per_pair = -(1 - label_smoothing) * F.logsigmoid(margin) - label_smoothing * F.logsigmoid(-margin)
    metrics = {
        "reward_accuracy": (margin > 0).float().mean().item(),      # share of pairs ranked the judge's way
        "margin": margin.mean().item(),
        "chosen_reward": chosen_reward.mean().item(),
        "rejected_reward": rejected_reward.mean().item(),
    }
    return per_pair.mean(), metrics
