"""
Token files on disk, and the batch loader that feeds the model.

The pipeline:
    stories (text) --tokenizer--> one long stream of uint16 ids --> train.bin / val.bin
    train.bin --memmap--> random windows --> (x, y) batches on the GPU

Why uint16: our vocab (4,096) fits in 16 bits, so each token costs 2 bytes on
disk instead of 8 for int64. ~465M training tokens = ~0.9 GB.

Why memmap: np.memmap maps the file into memory without reading it. Slicing
tokens[i:i+T] reads just those bytes (usually from the OS file cache), so
opening is instant and RAM use stays tiny no matter how big the file is.
"""

import json
from pathlib import Path

import numpy as np
import torch

TOKEN_DTYPE = np.uint16
MAX_VOCAB_FOR_UINT16 = np.iinfo(TOKEN_DTYPE).max + 1  # 65,536


# ---------------------------------------------------------------------------
# Writing: stories -> token stream
# ---------------------------------------------------------------------------

def encode_stories(tokenizer, stories):
    """
    Encode a list of stories into ONE flat uint16 array, with <|endoftext|>
    after every story:

        [story 1 tokens..., EOT, story 2 tokens..., EOT, ...]

    The EOT is inserted by id, never by text, so a story that happens to contain
    the literal string "<|endoftext|>" can't fake a document boundary.
    """
    if tokenizer.vocab_size > MAX_VOCAB_FOR_UINT16:
        raise ValueError(f"vocab_size {tokenizer.vocab_size} doesn't fit in uint16")

    all_ids = []
    for story in stories:
        all_ids.extend(tokenizer.encode(story))
        all_ids.append(tokenizer.eot_id)
    return np.array(all_ids, dtype=TOKEN_DTYPE)


def write_meta(path, meta):
    Path(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(data_dir):
    return json.loads((Path(data_dir) / "meta.json").read_text(encoding="utf-8"))


def open_tokens(bin_path):
    """Memory-map a .bin token file read-only. Nothing is loaded into RAM yet."""
    return np.memmap(bin_path, dtype=TOKEN_DTYPE, mode="r")


# ---------------------------------------------------------------------------
# Reading: token stream -> (x, y) batches
# ---------------------------------------------------------------------------

class BatchLoader:
    """
    Serves random training windows from a token file.

    Each batch is a pair of int64 tensors, both shaped (batch_size, context_length):
        x[b] = tokens[start : start + T]        what the model reads
        y[b] = tokens[start + 1 : start + T + 1] what it must predict at each position

    y is x shifted left by one, so one window holds T next-token predictions.
    """

    def __init__(self, bin_path, batch_size, context_length, device="cuda", seed=0, sampling="random"):
        """
        sampling (milestone 8.5):
          "random": every window starts at a uniformly random token (nanoGPT's
                    way, used in milestones 3-8). Simple, but it samples WITH
                    replacement: in one pass's worth of batches, about 37% of
                    the text is never read and some is read twice or more.
          "epoch":  cut the file into non-overlapping windows, shuffle their
                    order once per epoch, and serve them in that order. Every
                    token is read exactly once per epoch. This matters when the
                    budget is about one pass over the data, as in milestone 8.5.
        """
        if sampling not in ("random", "epoch"):
            raise ValueError(f"sampling must be 'random' or 'epoch', got {sampling!r}")
        self.tokens = open_tokens(bin_path)
        self.batch_size = batch_size
        self.context_length = context_length
        self.device = torch.device(device)
        self.sampling = sampling
        self.seed = seed
        # Our own random generator: training batches are reproducible from the
        # seed, and don't interfere with any other randomness (like dropout).
        self.rng = np.random.default_rng(seed)

        # The last valid start leaves room for T+1 tokens (x plus the extra target).
        self.num_start_positions = len(self.tokens) - context_length
        if self.num_start_positions <= 0:
            raise ValueError(f"{bin_path} has only {len(self.tokens)} tokens; need more than {context_length}")

        # "epoch" mode: window w covers tokens[w*T : w*T + T + 1]. The +1 target
        # token overlaps the next window's first token, which is fine: it is a
        # target here and an input there.
        self.num_windows = self.num_start_positions // context_length
        self.epoch = 0
        self.position = 0  # how many windows of this epoch were served
        self.window_order = None
        if sampling == "epoch":
            self._shuffle_epoch()

    def _shuffle_epoch(self):
        # The order depends only on (seed, epoch), so a resumed run can rebuild
        # it exactly from those two numbers instead of saving 3M indices.
        epoch_rng = np.random.default_rng([self.seed, self.epoch])
        self.window_order = epoch_rng.permutation(self.num_windows)

    @property
    def tokens_per_batch(self):
        return self.batch_size * self.context_length

    def _batch_from_starts(self, starts):
        # Build a (B, T+1) grid of indices: row b is start_b, start_b+1, ..., start_b+T.
        # Broadcasting a column (B, 1) against a row (1, T+1) gives the grid
        # without a Python loop.
        offsets = np.arange(self.context_length + 1)
        index_grid = starts[:, None] + offsets[None, :]
        windows = self.tokens[index_grid]  # reads B*(T+1) tokens from the memmap

        # uint16 -> int64: PyTorch's embedding lookup and cross-entropy targets
        # want int64 ("long") indices.
        windows = torch.from_numpy(windows.astype(np.int64))
        x = windows[:, :-1]
        y = windows[:, 1:]

        if self.device.type == "cuda":
            # Pinned ("page-locked") CPU memory can be copied to the GPU by
            # DMA, and non_blocking=True lets Python carry on while the copy
            # happens. A small win, but it's free.
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y

    def next_batch(self):
        """The next training batch: random windows, or the next windows of the shuffled epoch."""
        if self.sampling == "random":
            starts = self.rng.integers(0, self.num_start_positions, size=self.batch_size)
            return self._batch_from_starts(starts)

        windows = []
        while len(windows) < self.batch_size:
            if self.position == self.num_windows:  # epoch finished: reshuffle
                self.epoch += 1
                self.position = 0
                self._shuffle_epoch()
            take = min(self.batch_size - len(windows), self.num_windows - self.position)
            windows.extend(self.window_order[self.position:self.position + take])
            self.position += take
        starts = np.array(windows, dtype=np.int64) * self.context_length
        return self._batch_from_starts(starts)

    @property
    def epochs_completed(self):
        """Fraction of the data read so far ("epoch" mode), e.g. 0.83."""
        return self.epoch + self.position / max(1, self.num_windows)

    def state_dict(self):
        """Everything needed to continue the exact same batch sequence after a restart."""
        return {"sampling": self.sampling, "seed": self.seed, "rng": self.rng.bit_generator.state,
                "epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state):
        if state["sampling"] != self.sampling or state["seed"] != self.seed:
            raise ValueError("resume state was saved with a different sampling mode or seed")
        self.rng.bit_generator.state = state["rng"]
        self.epoch = state["epoch"]
        self.position = state["position"]
        if self.sampling == "epoch":
            self._shuffle_epoch()

    def fixed_batches(self, num_batches, seed=1234):
        """
        The SAME batches every time it's called (it uses its own fresh rng).
        Use this for validation: every evaluation, in every run, measures loss
        on identical windows, so val losses are directly comparable.
        """
        rng = np.random.default_rng(seed)
        for _ in range(num_batches):
            starts = rng.integers(0, self.num_start_positions, size=self.batch_size)
            yield self._batch_from_starts(starts)
