"""
The KV cache (milestone 9): remember every layer's keys and values so that
generating a token only has to process that one token.

WHY IT WORKS
    In causal attention, token s's key and value depend only on tokens 0..s.
    Tokens that come later can't change them. So once computed, they are
    final, and recomputing them at every step (what milestone 3's generate()
    did) is pure waste. Generating N tokens that way costs about N²/2
    token-passes; with a cache it costs N.

WHAT IS STORED (per layer; each attention class decides):
    standard / GQA / MQA attention   keys (B, n_kv_head, T, head_dim) and values (same shape)
    MLA                              latents (B, T, d_c) and shared RoPE keys (B, 1, T, d_R)

    In every case the TIME axis is the second-to-last one (dim -2). That's
    the only thing this class needs to know; it doesn't care which attention
    it serves.

PREALLOCATION
    The obvious implementation, torch.cat([old_keys, new_key]) at each step,
    copies the whole cache every step, which brings back an O(N²) cost (just
    a smaller one). Instead, each buffer is allocated ONCE for max_length
    tokens, and each step writes the new token into the next free slot.
    Attention then reads a view of the filled part: buffer[..., :length, :].
    A view is a window onto the same memory, not a copy.

    Buffers are created lazily, on a layer's first store, with that tensor's
    dtype: bf16 under autocast, float32 in the CPU tests.

ONE LENGTH FOR ALL LAYERS
    Every layer stores the same tokens, so the cache keeps one `length`.
    Layers write at slots length .. length + T_new - 1 during a forward pass,
    and the model calls advance(T_new) once at the end, after the last layer.

LEFT PADDING (milestone 11: generating for many prompts at once)
    Rows of a batch must have the same length, but prompts don't. So shorter
    prompts get filler tokens at the FRONT (left padding): every row's prompt
    then ends at the same slot and new tokens are appended in lockstep.
    set_padding() records which slots are filler; attention_mask() then
    builds the mask every attention layer uses:
        a query may see key s  if  s is not later than the query (causal)
                               and s is not filler.
    Exception: a filler query may see ITSELF. A filler token at the very
    front has no real key before it; with every key masked, softmax would
    divide 0 by 0 and give NaN, which would spread everywhere. Filler
    outputs are never used, so what they attend to doesn't matter, as long
    as it's finite.
    With RoPE this is EXACT: attention scores depend only on the distance
    between two positions, and shifting a whole row right by p slots keeps
    every distance. (With learned absolute positions it wouldn't be exact.)
"""

import torch


class KVCache:
    def __init__(self, num_layers, max_length):
        self.max_length = max_length
        # layers[i] is None until layer i first stores something, then a list
        # of preallocated buffers (2 for every attention variant we have).
        self.layers = [None] * num_layers
        self.length = 0   # tokens stored so far (the same in every layer)
        # (B, max_length) bool, True at filler (left-padding) slots, or None
        # when every row is real (the usual case): see set_padding.
        self.padding = None

    def store(self, layer_index, new_entries):
        """
        Write this layer's entries for the new tokens into the cache, and
        return views of everything stored so far, new tokens included.

        new_entries: list of tensors, each with T_new tokens on dim -2.
        Returns: list of views, each with length + T_new tokens on dim -2.
        """
        new_length = new_entries[0].size(-2)
        start = self.length
        end = start + new_length
        if end > self.max_length:
            raise ValueError(f"KV cache full: {end} tokens > max_length {self.max_length}")

        if self.layers[layer_index] is None:
            # First use: a buffer per entry, shaped like the entry but with room
            # for max_length tokens on the time axis.
            buffers = []
            for entry in new_entries:
                shape = list(entry.shape)
                shape[-2] = self.max_length
                buffers.append(torch.zeros(shape, dtype=entry.dtype, device=entry.device))
            self.layers[layer_index] = buffers

        filled = []
        for buffer, entry in zip(self.layers[layer_index], new_entries):
            buffer[..., start:end, :] = entry          # write into the free slots (no reallocation)
            filled.append(buffer[..., :end, :])        # a view of the filled part
        return filled

    def set_padding(self, is_padding):
        """
        is_padding: (B, T_prompt) bool, True at the filler slots of a left-padded
        prompt batch. Call before the prefill. Slots after the prompt (the
        generated tokens) are always real.
        """
        batch, prompt_length = is_padding.shape
        self.padding = torch.zeros(batch, self.max_length, dtype=torch.bool, device=is_padding.device)
        self.padding[:, :prompt_length] = is_padding

    def attention_mask(self, new_length):
        """
        The mask for new_length new queries against everything stored after
        this forward pass, or None when there's no padding (each attention
        class then uses its usual causal shortcut).
        Returns (B, 1, T_new, T_all) bool, True = may attend. The 1 broadcasts over heads.
        """
        if self.padding is None:
            return None
        total_length = self.length + new_length
        query_positions = torch.arange(self.length, total_length, device=self.padding.device).unsqueeze(1)
        key_positions = torch.arange(total_length, device=self.padding.device).unsqueeze(0)
        causal = key_positions <= query_positions                       # (T_new, T_all)
        is_self = key_positions == query_positions                      # (T_new, T_all)
        key_is_real = ~self.padding[:, None, None, :total_length]       # (B, 1, 1, T_all)
        return (causal & key_is_real) | is_self                         # (B, 1, T_new, T_all)

    def advance(self, new_length):
        """Called once per forward pass, after all layers stored their new tokens."""
        self.length += new_length

    def reset(self):
        """Forget every token but keep the buffers, so they can be refilled without reallocating."""
        self.length = 0

    def allocated_bytes(self):
        """Bytes actually allocated by the buffers (for all max_length tokens, filled or not)."""
        total = 0
        for buffers in self.layers:
            if buffers is not None:
                total += sum(buffer.numel() * buffer.element_size() for buffer in buffers)
        return total

    def bytes_in_use(self):
        """Bytes holding the stored tokens: allocated_bytes scaled to the filled length."""
        return self.allocated_bytes() * self.length // self.max_length
