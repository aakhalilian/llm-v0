"""
Milestone 10: packing conversations into fixed-size rows, and the SFT batch loader.

THE PROBLEM
    Conversations have every length from 30 to 1000+ tokens, but a batch must
    be a rectangle. Two common fixes:
      padding: one conversation per row, filled up with dummy tokens. Simple,
               but most of the GPU's work is spent on padding when lengths vary.
      packing: put SEVERAL whole conversations into each row.
    We pack, without ever splitting a conversation. The unused tail of each
    row is padding: <|endoftext|> tokens marked PADDING, so it costs compute
    but never affects the loss.

    Which row gets which conversation is "bin packing". The simplest rule,
    next-fit (fill the current row; when the next conversation doesn't fit,
    close it and start a new one), left 24% of our token slots as padding:
    a quarter of the training compute wasted. We use BEST-FIT instead: put
    each conversation into the open row with the LEAST free space that can
    still hold it, or a new row if none can. Small conversations then fill
    the gaps that big ones leave. Measured on our data: padding fell from
    24% to 3% (171,294 rows -> 133,850 for the same conversations).

    Conversations in one row can attend to each other, exactly like documents
    in pretraining. Each starts with <|endoftext|>, which the model already
    treats as "a new, unrelated text begins".

THE FILES (written by scripts/prepare_chat.py)
    train_tokens.bin  (rows, T+1) uint16   token ids
    train_mask.bin    (rows, T+1) uint8    what each token is:
                                             0 = padding, 1 = context (system/user/role
                                             tokens), 2 = assistant reply (train on it)
    val_tokens.bin, val_mask.bin           the same for validation
    Rows are T+1 long so that one row gives T inputs and T targets.
"""

import json
from pathlib import Path

import numpy as np
import torch

from llm.data import TOKEN_DTYPE

IGNORE_INDEX = -100   # F.cross_entropy's default ignore_index: these targets add nothing to the loss
PADDING, CONTEXT, REPLY = 0, 1, 2   # the values stored in the mask files


def pack_conversations(rendered, row_length, pad_id):
    """
    rendered: list of (ids, mask) pairs from chat_template.render_conversation
              (mask 1 = reply, 0 = context), each at most row_length tokens long.
    Returns (tokens, kinds): two (rows, row_length) arrays, uint16 and uint8,
    where kinds is PADDING, CONTEXT or REPLY for every position.
    Every conversation appears exactly once, whole (best-fit packing).
    """
    rows = []   # rows[r] = indices of the conversations packed into row r, in order
    # rows_with_free[f] = rows that currently have exactly f free slots. Looking
    # up "the tightest row with at least L free" is then a scan of f = L, L+1, ...
    # until a non-empty list: no sorting needed.
    rows_with_free = [[] for _ in range(row_length + 1)]
    for index, (ids, _) in enumerate(rendered):
        needed = len(ids)
        if needed > row_length:
            raise ValueError(f"conversation of {needed} tokens doesn't fit a row of {row_length}")
        chosen_row = None
        free = needed
        while free < row_length:      # (no existing row has row_length free: new rows aren't listed)
            if rows_with_free[free]:
                chosen_row = rows_with_free[free].pop()
                break
            free += 1
        if chosen_row is None:        # nothing fits: open a new row
            chosen_row = len(rows)
            rows.append([])
            free = row_length
        rows[chosen_row].append(index)
        rows_with_free[free - needed].append(chosen_row)

    tokens = np.full((len(rows), row_length), pad_id, dtype=TOKEN_DTYPE)
    kinds = np.full((len(rows), row_length), PADDING, dtype=np.uint8)
    for row, conversation_indices in enumerate(rows):
        position = 0
        for index in conversation_indices:
            ids, mask = rendered[index]
            tokens[row, position:position + len(ids)] = ids
            kinds[row, position:position + len(ids)] = [REPLY if is_reply else CONTEXT for is_reply in mask]
            position += len(ids)
    return tokens, kinds


def read_sft_meta(data_dir):
    return json.loads((Path(data_dir) / "meta.json").read_text(encoding="utf-8"))


class SFTBatchLoader:
    """
    Serves packed rows as (x, y) batches, with y = -100 wherever the model
    shouldn't learn the token.

        x = row[:-1]        what the model reads
        y = row[1:]         what it must predict, except masked positions

    The mask belongs to the token being PREDICTED, so it's shifted with y:
    y[t] is kept only if position t + 1 is a REPLY token.

    Same interface as data.BatchLoader (next_batch, fixed_batches,
    state_dict, ...), so train.py can use either. Rows are served in a
    shuffled order, each once per epoch ("epoch" sampling).

    loss_on="all" keeps every real token as a target (CONTEXT and REPLY;
    only padding is dropped): the baseline for the masking ablation.
    """

    def __init__(self, data_dir, split, batch_size, device="cuda", seed=0, loss_on="assistant"):
        if loss_on not in ("assistant", "all"):
            raise ValueError(f"loss_on must be 'assistant' or 'all', got {loss_on!r}")
        meta = read_sft_meta(data_dir)
        row_length = meta["row_length"]
        self.tokens = np.memmap(Path(data_dir) / meta[split]["tokens_file"], dtype=TOKEN_DTYPE,
                                mode="r").reshape(-1, row_length)
        self.masks = np.memmap(Path(data_dir) / meta[split]["mask_file"], dtype=np.uint8,
                               mode="r").reshape(-1, row_length)
        self.batch_size = batch_size
        self.context_length = row_length - 1
        self.device = torch.device(device)
        self.seed = seed
        self.loss_on = loss_on
        self.num_windows = len(self.tokens)   # "windows" = rows, the name data.BatchLoader uses
        self.sampling = "epoch"
        self.epoch = 0
        self.position = 0
        self._shuffle_epoch()

    def _shuffle_epoch(self):
        self.row_order = np.random.default_rng([self.seed, self.epoch]).permutation(self.num_windows)

    @property
    def tokens_per_batch(self):
        return self.batch_size * self.context_length

    def _batch_from_rows(self, rows):
        rows = np.sort(rows)   # memmap reads are faster in file order; batch order doesn't matter
        tokens = torch.from_numpy(self.tokens[rows].astype(np.int64))
        kinds = torch.from_numpy(self.masks[rows].astype(np.int64))
        if self.loss_on == "assistant":
            keep = kinds == REPLY
        else:
            keep = kinds != PADDING
        x = tokens[:, :-1]
        y = tokens[:, 1:].clone()
        y[~keep[:, 1:]] = IGNORE_INDEX
        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y

    def next_batch(self):
        rows = []
        while len(rows) < self.batch_size:
            if self.position == self.num_windows:
                self.epoch += 1
                self.position = 0
                self._shuffle_epoch()
            take = min(self.batch_size - len(rows), self.num_windows - self.position)
            rows.extend(self.row_order[self.position:self.position + take])
            self.position += take
        return self._batch_from_rows(np.array(rows))

    @property
    def epochs_completed(self):
        return self.epoch + self.position / max(1, self.num_windows)

    def state_dict(self):
        return {"sampling": "epoch", "seed": self.seed, "epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state):
        if state["seed"] != self.seed:
            raise ValueError("resume state was saved with a different seed")
        self.epoch = state["epoch"]
        self.position = state["position"]
        self._shuffle_epoch()

    def fixed_batches(self, num_batches, seed=1234):
        """The same rows every call: for validation."""
        rng = np.random.default_rng(seed)
        count = min(self.num_windows, num_batches * self.batch_size)
        chosen = rng.choice(self.num_windows, size=count, replace=False)
        for start in range(0, count, self.batch_size):
            yield self._batch_from_rows(chosen[start:start + self.batch_size])
