"""
Build the browser demo's model files (8-bit weights) and check them.

Usage:
    python scripts/export_for_hub.py ...     # first: makes publish/hub_model
    python scripts/export_web.py             # ~1 min -> publish/hub_web

Nothing is uploaded. Steps:
  1. publish/hub_model's final weights -> int8 (llm/quantize.py) -> publish/hub_web/model-int8.safetensors,
     next to copies of config.json and tokenizer.json.
  2. QUALITY: loss on held-out chat replies, 32-bit vs 8-bit weights (PyTorch, GPU).
  3. CORRECTNESS: run web/*.js in Node on the real weights, 32-bit and 8-bit, and compare the logits and
     the greedy text with PyTorch. Any difference beyond rounding is a bug in the JavaScript.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

from llm.chat_data import CHAT_DATA_DIR  # noqa: E402
from llm.chat_template import render_prompt  # noqa: E402
from llm.config import ModelConfig, config_from_dict  # noqa: E402
from llm.model import GPT  # noqa: E402
from llm.quantize import dequantize_state, quantize_state  # noqa: E402
from llm.sampling import generate  # noqa: E402
from llm.tokenizer import Tokenizer  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "publish" / "hub_model"
OUT = PROJECT_ROOT / "publish" / "hub_web"
WEIGHTS_NAME = "model-int8.safetensors"
CHECK_PROMPTS = ["What is photosynthesis?", "Give me three tips for a job interview.", "What is 7 + 5?"]
GREEDY_TOKENS = 30


def build_model(config, state):
    model = GPT(config_from_dict(ModelConfig, config["model"]))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"lm_head.weight"}:   # lm_head is tied to the embedding
        raise ValueError(f"weights don't match the model: missing {missing}, unexpected {unexpected}")
    return model.eval()


def run_javascript(weights_path, request):
    """web/check.js in Node: the page's own code, no browser."""
    completed = subprocess.run(["node", str(PROJECT_ROOT / "web" / "check.js"), str(weights_path),
                                str(OUT / "config.json"), str(OUT / "tokenizer.json")],
                               input=json.dumps(request), capture_output=True, text=True, encoding="utf-8")
    if completed.returncode != 0:
        raise SystemExit(f"node failed:\n{completed.stderr[-3000:]}")
    return json.loads(completed.stdout)


@torch.no_grad()
def compare_with_javascript(label, model, weights_path, prompts):
    answer = run_javascript(weights_path, {"texts": [], "prompts": prompts, "greedy": GREEDY_TOKENS})
    worst, same_text = 0.0, True
    for number, prompt in enumerate(prompts):
        ids = torch.tensor([prompt])
        logits = model(ids)[0][0, -1]
        worst = max(worst, (logits - torch.tensor(answer["logits"][number])).abs().max().item())
        greedy = generate(model, ids, GREEDY_TOKENS, temperature=0)[0, len(prompt):].tolist()
        same_text &= greedy == answer["greedy"][number]
    ok = worst < 1e-2 and same_text
    print(f"  {label:<7} max logit difference {worst:.1e}, greedy text identical: {same_text}, "
          f"{answer['tokensPerSecond']:.1f} tokens/s in Node -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    config = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
    state = load_file(str(SOURCE / "model.safetensors"))

    OUT.mkdir(parents=True, exist_ok=True)
    quantized = quantize_state(state)
    save_file(quantized, str(OUT / WEIGHTS_NAME), metadata={"format": "pt", "weights": "int8, one scale per row"})
    for name in ("config.json", "tokenizer.json", "LICENSE"):
        shutil.copyfile(SOURCE / name, OUT / name)
    print(f"{WEIGHTS_NAME}: {(OUT / WEIGHTS_NAME).stat().st_size / 1e6:.0f} MB "
          f"(32-bit: {(SOURCE / 'model.safetensors').stat().st_size / 1e6:.0f} MB)")

    models = {"32-bit": build_model(config, state), "8-bit": build_model(config, dequantize_state(quantized))}

    if torch.cuda.is_available() and CHAT_DATA_DIR.exists():
        from scripts.eval_chat import reply_loss
        print("quality (loss on held-out chat replies, lower is better):")
        for label, model in models.items():
            print(f"  {label:<7} {reply_loss(model.cuda()):.4f}")
            model.cpu()

    tokenizer = Tokenizer.load(OUT / "tokenizer.json")
    prompts = [render_prompt(tokenizer, [{"role": "user", "content": prompt}]) for prompt in CHECK_PROMPTS]
    print("JavaScript vs PyTorch, same weights:")
    results = [compare_with_javascript("32-bit", models["32-bit"], SOURCE / "model.safetensors", prompts),
               compare_with_javascript("8-bit", models["8-bit"], OUT / WEIGHTS_NAME, prompts)]
    if not all(results):
        raise SystemExit("CHECK FAILED")


if __name__ == "__main__":
    main()
