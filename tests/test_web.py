"""
The browser demo's JavaScript (web/) must do exactly what the Python code does.

These tests run the page's own modules in Node (no browser) on a tiny random model and compare
with PyTorch. The same comparison on the real 110M weights is scripts/export_web.py.
"""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from llm.config import ModelConfig, config_to_dict
from llm.model import GPT
from llm.quantize import dequantize_state, quantize_rows, quantize_state
from llm.sampling import top_k_filter, top_p_filter
from llm.tokenizer import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = PROJECT_ROOT / "data" / "tokenizer_mix" / "bpe_32768.json"
needs_node = pytest.mark.skipif(shutil.which("node") is None or not TOKENIZER_PATH.exists(),
                                reason="needs Node.js and the milestone 8.5 tokenizer")

TEXTS = [
    "", " ", "Hello, world!", "I'M don't WE'LL they've 'Tis", "price: $1,234.56 in 2024",
    "def f(x):\n    return x_1 + 2\n\n\n\tend  ", "tabs\t\tand   spaces \r\n\r\n next", "line\u2028sep\u00a0nbsp\u3000wide",
    "naïve café – “quotes” … ¿qué?", "Привет, мир! 你好世界 こんにちは مرحبا שלום हिन्दी", "👩‍👩‍👧‍👦 🏳️‍🌈 é e\u0301 ½ ² Ⅷ ٣",
    "\ufeffbyte order mark", "\x1c\x1d\x85\x0b\x0c control", "it'\u017f long s", "<|endoftext|><|user|>not special<|end|>",
    "a" * 300, "!!!???...\n\n---\n",
]


def run_javascript(weights, config, request):
    completed = subprocess.run(["node", str(PROJECT_ROOT / "web" / "check.js"), str(weights), str(config),
                                str(TOKENIZER_PATH)],
                               input=json.dumps(request), capture_output=True, text=True, encoding="utf-8")
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


@needs_node
def test_tokenizer_matches_python():
    tokenizer = Tokenizer.load(TOKENIZER_PATH)
    # Random mixes of characters that the split pattern treats differently.
    rng = random.Random(0)
    alphabet = list("abSTlrve'’ \t\n\r0123_-.,(){}é你😀\u0301\u00a0\u2003\u200b\x85\x1c\x00") + ["'ll", "'S", "  ", "\r\n"]
    texts = TEXTS + ["".join(rng.choices(alphabet, k=rng.randint(1, 40))) for _ in range(3000)]
    answer = run_javascript("-", "-", {"texts": texts, "prompts": []})
    for text, ids, decoded in zip(texts, answer["ids"], answer["decoded"]):
        assert ids == tokenizer.encode(text), repr(text)
        assert decoded == text


@needs_node
@pytest.mark.parametrize("bits", [32, 8])
def test_model_matches_pytorch(tmp_path, bits):
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=500, context_length=48, d_model=32, n_layer=2, n_head=4, position="rope",
                         norm="rmsnorm", mlp="swiglu", qk_norm=True, tie_weights=True)
    model = GPT(config).eval()
    with torch.no_grad():   # fresh weights are tiny; make them big enough that every part matters
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.2)
    state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items() if name != "lm_head.weight"}
    if bits == 8:
        state = quantize_state(state)
        model.load_state_dict(dequantize_state(state), strict=False)
    save_file(state, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model": config_to_dict(config)}))

    # Lengths 1 and 40; the second prompt also checks that the cache is emptied between prompts.
    prompts = [torch.randint(0, 500, (length,)).tolist() for length in (40, 1, 17)]
    answer = run_javascript(tmp_path / "model.safetensors", tmp_path / "config.json",
                            {"texts": [], "prompts": prompts, "greedy": 5})
    for prompt, logits, greedy in zip(prompts, answer["logits"], answer["greedy"]):
        ids = prompt + greedy
        with torch.no_grad():
            expected = model(torch.tensor([ids]))[0][0]
        assert torch.allclose(torch.tensor(logits), expected[len(prompt) - 1], atol=1e-3)
        assert greedy == expected[len(prompt) - 1:-1].argmax(dim=-1).tolist()


@needs_node
@pytest.mark.parametrize("temperature, top_k, top_p", [(0.7, 50, 0.9), (1.3, 0, 0.5), (1.0, 5, 1.0)])
def test_sampling_choices_match_python(temperature, top_k, top_p):
    logits = torch.randn(1, 400, generator=torch.Generator().manual_seed(1)) * 3
    answer = run_javascript("-", "-", {"texts": [], "prompts": [], "sampling": [
        {"logits": logits[0].tolist(), "temperature": temperature, "topK": top_k, "topP": top_p}]})
    expected = logits / temperature
    if top_k:
        expected = top_k_filter(expected, top_k)
    if top_p < 1:
        expected = top_p_filter(expected, top_p)
    expected = torch.softmax(expected, dim=-1)[0]
    actual = torch.zeros(400)
    for choice in answer["choices"][0]:
        actual[choice["id"]] = choice["probability"]
    assert torch.equal(actual > 0, expected > 0)
    assert torch.allclose(actual, expected, atol=1e-5)


def test_quantization_error_is_at_most_half_a_step():
    weight = torch.randn(20, 64)
    weight[3] = 0          # an all-zero row must not divide by zero
    weight[5, 7] = 50.0    # an outlier may only hurt its own row
    rounded, scale = quantize_rows(weight)
    error = (rounded.float() * scale.unsqueeze(1) - weight).abs()
    assert rounded.dtype == torch.int8
    assert torch.all(error <= scale.unsqueeze(1) * 0.5001)
    assert error[4].max() < 0.02
    assert torch.all(error[3] == 0)
