"""
Multi-token prediction (MTP), as in DeepSeek-V3 (section 2.2 of the paper).

The main model predicts the next token, t(i+1), at every position i. MTP adds
D small modules that predict further ahead. Module k (k = 1..D) predicts
t(i+k+1), and it gets help: the hidden state of the depth before it, plus
the embedding of the real token t(i+k). So module 1 answers "given the main
model's understanding of everything up to t(i), AND the actual next token
t(i+1), what comes after that?"

One module, for depth k:

    h_prev   = hidden states from depth k-1 (depth 0 = the main model's last block)
    e        = token_embedding(t(i+k))                 shared with the main model
    combined = projection( [RMSNorm(h_prev) ; RMSNorm(e)] )    2d -> d
    h_k      = TransformerBlock(combined)               one extra block, causal
    logits   = lm_head( final_norm(h_k) )               lm_head shared with the main model

    loss_k   = cross-entropy(logits at i, t(i+k+1))

Total training loss (train.py adds the MTP part, like MoE's balance loss):

    L = L_main + mtp_loss_weight * mean(loss_1, ..., loss_D)

Why the chain is still causal: at position i, module k sees tokens up to
t(i+k) and predicts t(i+k+1). Nothing it uses comes from the future of what
it predicts.

The sequence gets shorter with depth: a sequence of T tokens has targets
t(1)..t(T). Depth k at position i needs t(i+k+1), which exists only for
i < T-k. So depth k works on the first T-k positions.

At inference the modules are simply dropped: generation uses only the main
model (GPT.forward without targets skips them). They could instead drive
speculative decoding (scripts/mtp_acceptance.py measures how often module
1's guess matches what the main model would say next).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm.norms import make_norm


class MTPModule(nn.Module):
    def __init__(self, config, block):
        super().__init__()
        # Two separate norms: the hidden state and the embedding come from
        # different places and have different scales. Normalizing each first
        # means neither one drowns out the other in the concatenation.
        self.hidden_norm = make_norm(config)
        self.embedding_norm = make_norm(config)
        # [h ; e] (2d numbers) -> d. No bias, as in DeepSeek-V3.
        self.projection = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        # One ordinary transformer block (passed in by GPT, so it's built the
        # same way as the main blocks: same attention, same MLP or MoE).
        self.block = block
        # Its own final norm before the shared lm_head, like the main model's.
        self.final_norm = make_norm(config)

    def forward(self, previous_hidden, next_token_embeddings):
        """
        previous_hidden: (B, L, d) hidden states of the previous depth, positions 0..L-1.
        next_token_embeddings: (B, L, d) embedding of the token k steps after each position.
        Returns (hidden (B, L, d) for the next depth, normalized hidden for the lm_head).
        """
        combined = torch.cat([self.hidden_norm(previous_hidden),
                              self.embedding_norm(next_token_embeddings)], dim=-1)   # (B, L, 2d)
        hidden = self.block(self.projection(combined))                               # (B, L, d)
        return hidden, self.final_norm(hidden)


def mtp_logits(model, main_hidden, token_ids):
    """
    Run every MTP module. Returns a list with one (B, T-k, vocab) logits
    tensor per depth k = 1..D. Position i of depth k's logits predicts t(i+k+1).

    main_hidden: (B, T, d) output of the main model's last block, BEFORE its final norm
                 (DeepSeek-V3 feeds the module the un-normalized stream and normalizes inside).
    token_ids:   (B, T) the input tokens t(0)..t(T-1).
    """
    seq_len = token_ids.size(1)
    hidden = main_hidden
    all_logits = []
    for depth, module in enumerate(model.mtp_modules, start=1):
        length = seq_len - depth                      # positions that still have a target
        # The token `depth` steps after position i is token_ids[i + depth]
        # (always inside the input, because i + depth <= T-1 for i < length).
        next_tokens = token_ids[:, depth:]            # (B, length): t(i+depth)
        # Depth k continues from depth k-1's hidden states, cut to the positions that are left.
        hidden, normalized = module(hidden[:, :length], model.token_embedding(next_tokens))
        all_logits.append(model.lm_head(normalized))  # (B, length, vocab)
    return all_logits


def mtp_losses(model, main_hidden, token_ids, targets):
    """
    The MTP modules' cross-entropy losses, one per depth, as a (D,) tensor.
    targets: (B, T) the next tokens t(1)..t(T), i.e. token_ids shifted by one.
    Depth k's targets are t(i+k+1) = targets[i + k].
    """
    losses = []
    for depth, logits in enumerate(mtp_logits(model, main_hidden, token_ids), start=1):
        depth_targets = targets[:, depth:]            # (B, T-depth): t(i+depth+1)
        losses.append(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                      depth_targets.reshape(-1)))
    return torch.stack(losses)


def total_mtp_loss(model):
    """
    The MTP term to add to the main loss before backward:
    mtp_loss_weight * mean over depths. 0 when MTP is off.
    Uses the losses the latest forward pass stored on the model.
    """
    if model.mtp_losses is None:
        return 0.0
    return model.config.mtp_loss_weight * model.mtp_losses.mean()
