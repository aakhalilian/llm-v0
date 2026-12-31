"""
Every setting for a run, in two dataclasses.

ModelConfig  = the shape of the network (and, from milestone 4 on, which
               techniques it uses). Saved inside checkpoints, so sample.py can
               rebuild exactly the same model.
TrainConfig  = how we train it: batch size, learning rate, token budget, logging.

train.py turns every field into a command-line flag automatically, e.g.
    python train.py --d-model 512 --n-layer 6 --max-tokens 100e6

Rule for later milestones: every new technique is a new field here with a
default that reproduces the baseline, so old runs stay reproducible and every
technique can be compared against the baseline.
"""

from dataclasses import asdict, dataclass, fields


@dataclass
class ModelConfig:
    vocab_size: int = 4096          # must match the tokenizer (bpe_4096)
    context_length: int = 512       # max tokens the model sees at once (T)
    d_model: int = 384              # width of the residual stream
    n_layer: int = 8                # number of transformer blocks
    n_head: int = 6                 # attention heads; head_dim = d_model / n_head = 64
    mlp_ratio: int = 4              # MLP hidden width = mlp_ratio * d_model
    bias: bool = True               # GPT-2 has biases in Linear layers and LayerNorm
    # "sdpa" = PyTorch's fused kernel (fast); "manual" = the formula written out
    # (slow, but readable, and it can return the attention weights).
    attention_impl: str = "sdpa"

    # --- Milestone 4: modern basics. Defaults reproduce the M3 baseline. ---
    position: str = "learned"       # "learned" table (GPT-2) or "rope" (rotary)
    rope_base: float = 10000.0      # RoPE's slowest-rotation scale
    norm: str = "layernorm"         # "layernorm" (GPT-2) or "rmsnorm"
    mlp: str = "gelu"               # "gelu" (GPT-2), "swiglu", or (milestone 7) "moe"
    qk_norm: bool = False           # RMSNorm on queries and keys before attention
    tie_weights: bool = False       # share the token embedding with the lm_head

    # --- Milestone 6: attention variants. Defaults reproduce M3-M5. ---
    # "mha": standard multi-head attention (attention.py). With n_kv_head
    #        smaller than n_head it becomes grouped-query attention (GQA), and
    #        with n_kv_head = 1 multi-query attention (MQA).
    # "mla": DeepSeek's Multi-head Latent Attention (mla.py).
    attention: str = "mha"
    n_kv_head: int = 0              # mha only: key/value heads. 0 means n_head (plain MHA)
    mla_kv_rank: int = 128          # mla only: size of the cached latent c_KV (d_c)
    mla_q_rank: int = 0             # mla only: size of the query latent c_Q; 0 = no query compression
    mla_rope_dim: int = 32          # mla only: decoupled RoPE dims per head (d_h^R), shared key part is cached

    # --- Milestone 7: DeepSeekMoE (used when mlp = "moe"). ---
    # Every expert is a small SwiGLU MLP with moe_expert_hidden hidden units.
    # Defaults: 2 shared + 6 of 30 routed experts, 128 wide each, so every token
    # uses 8 x 128 = 1024 hidden units, exactly the dense SwiGLU's width at
    # d_model 384 (same compute per token), while the MLP holds 32 x 128 =
    # 4096 units in total (4x the parameters).
    moe_routed_experts: int = 30    # experts the router chooses from
    moe_shared_experts: int = 2     # experts every token always uses
    moe_top_k: int = 6              # routed experts per token
    moe_expert_hidden: int = 128    # hidden width of ONE expert (fine-grained = small)
    moe_dense_layers: int = 1       # the first N blocks keep a dense SwiGLU MLP (DeepSeek does this too)
    # Load balancing: "bias" = DeepSeek-V3's auxiliary-loss-free per-expert
    # bias; "aux_loss" = the classic balance loss; "none" = no balancing.
    moe_balance: str = "bias"
    moe_bias_update_rate: float = 1e-3   # "bias": how far each bias moves per step (DeepSeek-V3's gamma)
    moe_aux_loss_weight: float = 0.01    # "aux_loss": the loss's weight (alpha)
    # How the routed experts run: "grouped" (torch._grouped_mm, all experts in
    # one call) or "loop" (one expert at a time, the readable reference). Same math.
    moe_impl: str = "grouped"

    # --- Milestone 8: multi-token prediction (DeepSeek-V3), see mtp.py. ---
    # mtp_depth extra modules, module k predicting the token k+1 steps ahead.
    # 0 = off (every earlier run). Training loss = main + weight * mean(MTP losses).
    mtp_depth: int = 0
    mtp_loss_weight: float = 0.3    # DeepSeek-V3's lambda: 0.3 early in training, 0.1 later

    def __post_init__(self):
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_head ({self.n_head})")
        allowed = {
            "attention_impl": ("sdpa", "manual"),
            "position": ("learned", "rope"),
            "norm": ("layernorm", "rmsnorm"),
            "mlp": ("gelu", "swiglu", "moe"),
            "attention": ("mha", "mla"),
            "moe_balance": ("bias", "aux_loss", "none"),
            "moe_impl": ("grouped", "loop"),
        }
        for name, options in allowed.items():
            value = getattr(self, name)
            if value not in options:
                raise ValueError(f"{name} must be one of {options}, got {value!r}")
        if self.n_head % self.kv_heads != 0:
            raise ValueError(f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.kv_heads})")
        if self.attention == "mla":
            # MLA's whole design is "decoupled RoPE"; with a learned position
            # table there is nothing to decouple.
            if self.position != "rope":
                raise ValueError("attention='mla' needs position='rope' (MLA carries position in decoupled RoPE dims)")
            # QK-norm would normalize each head's full key, k = W_UK c. That
            # key is never built at inference (weight absorption, see mla.py),
            # so DeepSeek doesn't use QK-norm in MLA, and neither do we.
            if self.qk_norm:
                raise ValueError("attention='mla' can't use qk_norm: the full keys never exist at inference")
            if self.n_kv_head != 0:
                raise ValueError("n_kv_head is for attention='mha' (GQA); MLA has its own latent instead")
            if self.mla_kv_rank <= 0 or self.mla_q_rank < 0:
                raise ValueError("mla_kv_rank must be > 0 and mla_q_rank >= 0")
            if self.mla_rope_dim <= 0 or self.mla_rope_dim % 2 != 0:
                raise ValueError("mla_rope_dim must be a positive even number (RoPE rotates pairs)")

        if self.mlp == "moe":
            if not 1 <= self.moe_top_k <= self.moe_routed_experts:
                raise ValueError(f"moe_top_k ({self.moe_top_k}) must be between 1 and moe_routed_experts ({self.moe_routed_experts})")
            if self.moe_expert_hidden <= 0 or self.moe_shared_experts < 0:
                raise ValueError("moe_expert_hidden must be > 0 and moe_shared_experts >= 0")
            if not 0 <= self.moe_dense_layers < self.n_layer:
                raise ValueError(f"moe_dense_layers must leave at least one MoE layer (n_layer = {self.n_layer})")

        if self.mtp_depth < 0 or self.mtp_depth >= self.context_length - 1:
            raise ValueError(f"mtp_depth must be between 0 and context_length - 2, got {self.mtp_depth}")
        if self.mtp_loss_weight < 0:
            raise ValueError("mtp_loss_weight must be >= 0")

    @property
    def head_dim(self):
        return self.d_model // self.n_head

    @property
    def kv_heads(self):
        """Number of key/value heads for attention='mha': n_kv_head, or n_head when it is 0."""
        return self.n_kv_head if self.n_kv_head > 0 else self.n_head


@dataclass
class TrainConfig:
    run_name: str = "baseline"
    data_dir: str = "data/tinystories_bpe4096"
    seed: int = 1337

    # Batch: tokens per optimizer step = batch_size * context_length.
    batch_size: int = 32
    max_tokens: float = 200e6       # total training budget, in tokens

    # AdamW
    learning_rate: float = 1e-3     # the PEAK learning rate when a schedule is used
    lr_schedule: str = "constant"   # "constant" or "cosine" (warmup, then cosine decay)
    warmup_steps: int = 200         # cosine only: linear ramp from 0 to the peak
    min_lr_ratio: float = 0.1       # cosine only: final lr = peak * min_lr_ratio
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1       # used by AdamW and (milestone 5) by Muon
    grad_clip: float = 1.0          # max gradient norm; 0 disables clipping

    # --- Milestone 5: Muon. The default reproduces the M3/M4 runs. ---
    # "adamw": AdamW for every parameter.
    # "muon":  Muon for the 2D matrices inside the blocks, AdamW (with the
    #          settings above) for embeddings, norms and biases.
    optimizer: str = "adamw"
    # Peak lr for the Muon matrices. Muon scales its update so this means the
    # same per-entry step size as AdamW's learning_rate (Moonshot's scaling),
    # so 1e-3 is a like-for-like starting point. It follows the same schedule.
    muon_learning_rate: float = 1e-3
    muon_momentum: float = 0.95     # Keller Jordan's and Moonshot's default
    muon_ns_steps: int = 5          # Newton-Schulz rounds per step

    # Logging and evaluation
    log_interval: int = 10          # steps between CSV rows
    eval_interval: int = 250        # steps between validation-loss measurements
    eval_batches: int = 20          # fixed validation batches per measurement

    # Speed
    compile: bool = True            # torch.compile the model

    # A free-text note for the results table, e.g. "M3 baseline".
    notes: str = ""

    # --- Milestone 8.5: training on the general-text mix. Defaults reproduce M3-M8. ---
    # Gradient accumulation: run grad_accum_steps forward/backward passes of
    # batch_size windows, adding up their gradients, then take ONE optimizer
    # step. Same math as one batch that is grad_accum_steps times bigger, but
    # it only needs the memory of one small batch.
    # Tokens per optimizer step = batch_size * context_length * grad_accum_steps.
    grad_accum_steps: int = 1
    # How training windows are drawn (llm/data.py): "random" positions with
    # replacement, or "epoch" = every window once per pass, in shuffled order.
    sampling: str = "random"
    # The prompt for the samples printed at every evaluation.
    sample_prompt: str = "Once upon a time"
    # Also save the optimizer and data-loader state at every evaluation
    # (runs/<name>/resume.pt), so `train.py --resume` can continue after a
    # crash or a reboot. Off by default: the file is ~3x the model's size.
    save_resume: bool = False

    # --- Milestone 10: supervised fine-tuning (SFT). Defaults reproduce M3-M8.5. ---
    # Start from a trained run's weights (runs/<init_from>/model.pt) instead of
    # random ones. The model's shape then comes from that checkpoint; the
    # model flags on the command line are ignored.
    init_from: str = ""
    # "tokens": one long token stream (data.BatchLoader), as in pretraining.
    # "sft":    packed chat rows with a loss mask (sft_data.SFTBatchLoader).
    data_format: str = "tokens"
    # SFT only: which tokens are training targets. "assistant" = only the
    # replies (and their closing <|end|>); "all" = every token of the
    # conversation, the baseline for the masking ablation. Validation loss
    # is always measured on the replies only, so the two are comparable.
    sft_loss_on: str = "assistant"

    def __post_init__(self):
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        allowed = {
            "lr_schedule": ("constant", "cosine"),
            "optimizer": ("adamw", "muon"),
            "sampling": ("random", "epoch"),
            "data_format": ("tokens", "sft"),
            "sft_loss_on": ("assistant", "all"),
        }
        for name, options in allowed.items():
            value = getattr(self, name)
            if value not in options:
                raise ValueError(f"{name} must be one of {options}, got {value!r}")


def config_to_dict(config):
    return asdict(config)


def config_from_dict(config_class, values):
    """Rebuild a config, ignoring keys the class doesn't know (e.g. old checkpoints)."""
    known = {field.name for field in fields(config_class)}
    return config_class(**{key: value for key, value in values.items() if key in known})
