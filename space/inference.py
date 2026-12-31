"""
Run the published model on a CPU: load the weights, chat, or continue text.

This is a thin wrapper over the project's own code (the llm/ package, copied
unchanged into the Space by scripts/export_for_hub.py): the same model,
tokenizer, chat template and sampling functions that were used in training.

Model repo layout (made by scripts/export_for_hub.py):
    config.json                       model architecture + which tokenizer
    tokenizer.json                    our byte-level BPE (llm/tokenizer.py format, not HF's)
    model.safetensors                 the final chat model (milestone 11b, m11b_dpo)
    variants/chat-sft/model.safetensors   after chat fine-tuning only (milestone 10, m10_chat)
    variants/base/model.safetensors       the pretrained base model (milestone 8.5, m85_general)
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from llm.chat_template import render_prompt
from llm.config import ModelConfig, config_from_dict
from llm.model import GPT
from llm.sampling import choose_next_token, next_token_logits
from llm.tokenizer import Tokenizer

VARIANT_FILES = {
    "final": "model.safetensors",
    "chat-sft": "variants/chat-sft/model.safetensors",
    "base": "variants/base/model.safetensors",
}


def resolve_model_dir(location):
    """A local folder, or a Hugging Face model repo id (downloaded once and cached)."""
    if Path(location).is_dir():
        return Path(location)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=location))


def load_tokenizer(model_dir):
    return Tokenizer.load(Path(model_dir) / "tokenizer.json")


def load_variant(model_dir, variant="final", device="cpu"):
    """One of the three training stages as a ready GPT (eval mode, float32)."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = GPT(config_from_dict(ModelConfig, config["model"]))
    state = load_file(str(model_dir / VARIANT_FILES[variant]))
    # The output layer shares its weights with the token embedding ("weight tying"), so the file stores
    # that matrix once; lm_head.weight is the same tensor inside the model and gets filled with it.
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"lm_head.weight"}:
        raise ValueError(f"weights don't match the model: missing {missing}, unexpected {unexpected}")
    if model.lm_head.weight.data_ptr() != model.token_embedding.weight.data_ptr():
        raise ValueError("expected the output layer to be tied to the token embedding")
    return model.to(device).eval()


def fit_conversation(tokenizer, messages, budget):
    """Drop the oldest exchanges until the prompt fits in `budget` tokens (the context is 1024)."""
    messages = list(messages)
    while len(messages) > 1 and len(render_prompt(tokenizer, messages)) > budget:
        messages = messages[2:] if len(messages) > 2 else messages[1:]
    return messages


@torch.no_grad()
def stream_tokens(model, tokenizer, prompt_ids, max_new_tokens, temperature, top_k, top_p, stop_ids):
    """Yield the decoded text generated so far, one token at a time (with the KV cache)."""
    token_ids = torch.tensor([prompt_ids])
    cache = model.new_cache()
    new_ids = []
    for _ in range(max_new_tokens):
        logits = next_token_logits(model, token_ids, cache)
        next_id = choose_next_token(logits, temperature, top_k or None, top_p)
        token = next_id.item()
        if token in stop_ids:
            break
        new_ids.append(token)
        token_ids = torch.cat([token_ids, next_id], dim=1)
        yield tokenizer.decode(new_ids)


def stream_reply(model, tokenizer, messages, max_new_tokens=300, temperature=0.7, top_k=50, top_p=0.9):
    """Chat: messages = [{"role": "user"|"assistant", "content": str}, ...] ending with a user turn."""
    budget = model.config.context_length - max_new_tokens
    prompt_ids = render_prompt(tokenizer, fit_conversation(tokenizer, messages, budget))
    # Stop at <|end|> or at any other special token (e.g. the base model writing <|endoftext|>).
    stop_ids = set(tokenizer.id_to_special_token)
    yield from stream_tokens(model, tokenizer, prompt_ids, max_new_tokens, temperature, top_k, top_p, stop_ids)


def stream_continuation(model, tokenizer, text, max_new_tokens=200, temperature=0.7, top_k=50, top_p=0.9):
    """The base model has no chat template: it just continues the text, like in pretraining."""
    prompt_ids = [tokenizer.eot_id] + tokenizer.encode(text)
    prompt_ids = prompt_ids[-(model.config.context_length - max_new_tokens):]
    stop_ids = set(tokenizer.id_to_special_token)
    yield from stream_tokens(model, tokenizer, prompt_ids, max_new_tokens, temperature, top_k, top_p, stop_ids)

