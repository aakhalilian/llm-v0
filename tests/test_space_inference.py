"""
The published demo's inference code (space/inference.py), on a tiny random model.

The full check against the real checkpoints is scripts/export_for_hub.py (it compares
outputs in a separate CPU-only Python); these tests cover the pieces on their own.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))

from inference import fit_conversation, load_variant, stream_reply  # noqa: E402
from llm.chat_template import END_TOKEN, render_prompt, special_id  # noqa: E402
from llm.config import ModelConfig  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402

TOKENIZER_PATH = Path(__file__).resolve().parent.parent / "data" / "tokenizer_mix" / "bpe_32768.json"
pytestmark = pytest.mark.skipif(not TOKENIZER_PATH.exists(), reason="needs the milestone 8.5 tokenizer")
CONFIG = dict(vocab_size=32768, context_length=64, d_model=32, n_layer=1, n_head=2, position="rope",
              norm="rmsnorm", mlp="swiglu", qk_norm=True, tie_weights=True)


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.load(TOKENIZER_PATH)


@pytest.fixture
def exported(tmp_path):
    """A tiny model saved the way export_for_hub.py saves it: no lm_head (tied), config.json alongside."""
    torch.manual_seed(0)
    model = GPT(ModelConfig(**CONFIG)).eval()
    state = {name: tensor for name, tensor in model.state_dict().items() if name != "lm_head.weight"}
    save_file(state, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model": CONFIG}))
    shutil.copyfile(TOKENIZER_PATH, tmp_path / "tokenizer.json")
    return model, tmp_path


def test_loaded_model_matches_and_stays_tied(exported):
    original, directory = exported
    loaded = load_variant(directory, "final")
    ids = torch.randint(0, 32000, (1, 10))
    with torch.no_grad():
        assert torch.equal(original(ids)[0], loaded(ids)[0])
    assert loaded.lm_head.weight.data_ptr() == loaded.token_embedding.weight.data_ptr()


def test_long_conversations_are_trimmed_from_the_oldest_turn(tokenizer):
    messages = []
    for turn in range(20):
        messages += [{"role": "user", "content": f"question {turn} " * 5},
                     {"role": "assistant", "content": f"answer {turn} " * 5}]
    messages.append({"role": "user", "content": "last question"})
    kept = fit_conversation(tokenizer, messages, budget=60)
    assert len(render_prompt(tokenizer, kept)) <= 60
    assert kept[-1]["content"] == "last question" and kept[0]["role"] == "user"


def test_stream_stops_at_the_end_token(tokenizer):
    torch.manual_seed(0)
    model = GPT(ModelConfig(**CONFIG)).eval()
    end_id = special_id(tokenizer, END_TOKEN)
    original_forward = model.forward_cached

    def forward_preferring_end(*args, **kwargs):     # make <|end|> by far the most likely next token
        logits = original_forward(*args, **kwargs)
        logits[..., end_id] = 1e4
        return logits
    model.forward_cached = forward_preferring_end
    outputs = list(stream_reply(model, tokenizer, [{"role": "user", "content": "hi"}], max_new_tokens=20,
                                temperature=0))
    assert outputs == []                        # stopped before producing any text


def test_stream_yields_growing_text(tokenizer):
    torch.manual_seed(0)
    model = GPT(ModelConfig(**CONFIG)).eval()
    outputs = list(stream_reply(model, tokenizer, [{"role": "user", "content": "hi"}], max_new_tokens=8,
                                temperature=1.0))
    assert 0 < len(outputs) <= 8
