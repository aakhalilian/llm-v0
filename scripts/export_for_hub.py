"""
Build the publish package: a Hugging Face model repo and a Gradio Space, ready to upload.

Usage:
    python scripts/export_for_hub.py            # ~1 min -> publish/hub_model, publish/hub_space
    python scripts/export_for_hub.py --hf-user NAME --github-user NAME   # fill in the account names

Nothing is uploaded. Steps:
  1. For each of the three training stages, the checkpoint's weights -> model.safetensors (float32).
     The output layer is tied to the token embedding, so that matrix is stored once.
  2. config.json (the model config), tokenizer.json (our format), LICENSE, the model card
     (hub/MODEL_CARD.md) and the inference code: space/inference.py plus an UNCHANGED copy of the
     llm/ modules the model needs.
  3. The Space: space/app.py, requirements.txt, README.md (Space settings) and the same code.
  4. VERIFY: in a separate Python (by default the clean CPU-only venv), load the exported weights
     through the Space's own code and compute logits for a few prompts; they must equal the logits
     of the original checkpoint run with the project code, and greedy text must be identical.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from llm.chat_template import render_prompt  # noqa: E402
from sample import PROJECT_ROOT, load_model  # noqa: E402

STAGES = {"final": "m11b_dpo", "chat-sft": "m10_chat", "base": "m85_general"}
WEIGHT_PATHS = {"final": "model.safetensors", "chat-sft": "variants/chat-sft/model.safetensors",
                "base": "variants/base/model.safetensors"}
# The llm/ modules the model imports (model.py imports the MLA/MoE/MTP classes even when they are off).
LLM_MODULES = ["__init__", "config", "model", "attention", "mla", "moe", "mtp", "mlp", "norms", "rope",
               "kv_cache", "sampling", "tokenizer", "chat_template"]
OUT = PROJECT_ROOT / "publish"
CHECK_PROMPTS = ["What is photosynthesis?", "Give me three tips for a job interview.", "What is 7 + 5?"]

VERIFY_SCRIPT = """
import json, sys, torch
sys.path.insert(0, ".")
from inference import load_tokenizer, load_variant
from llm.chat_template import render_prompt
from llm.sampling import generate
tokenizer = load_tokenizer(".")
prompts = json.loads(sys.argv[1])
results = {}
for variant in ("final", "chat-sft", "base"):
    model = load_variant(".", variant)
    logits, greedy = [], []
    for prompt in prompts:
        ids = torch.tensor([render_prompt(tokenizer, [{"role": "user", "content": prompt}])])
        with torch.no_grad():
            logits.append(model(ids)[0][0, -1].tolist())
            greedy.append(generate(model, ids, 40, temperature=0)[0, ids.size(1):].tolist())
    results[variant] = {"logits": logits, "greedy": greedy}
json.dump(results, open(sys.argv[2], "w"))
print("torch", torch.__version__)
"""


def copy_code(destination):
    (destination / "llm").mkdir(parents=True, exist_ok=True)
    for module in LLM_MODULES:
        shutil.copyfile(PROJECT_ROOT / "llm" / f"{module}.py", destination / "llm" / f"{module}.py")
    shutil.copyfile(PROJECT_ROOT / "space" / "inference.py", destination / "inference.py")


def export_model_repo(directory):
    tokenizer_path = None
    for stage, run in STAGES.items():
        checkpoint = torch.load(PROJECT_ROOT / "runs" / run / "model.pt", map_location="cpu", weights_only=False)
        state = {name: tensor.contiguous() for name, tensor in checkpoint["model"].items() if name != "lm_head.weight"}
        if not torch.equal(checkpoint["model"]["lm_head.weight"], checkpoint["model"]["token_embedding.weight"]):
            raise ValueError(f"{run}: lm_head is not tied to the embedding")
        path = directory / WEIGHT_PATHS[stage]
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(state, str(path), metadata={"run": run, "step": str(checkpoint["step"]), "format": "pt"})
        if stage == "final":
            config = {"model": checkpoint["model_config"], "architecture": "llm-v0 GPT (see llm/model.py)",
                      "chat_template": "<|endoftext|><|user|>{user}<|end|><|assistant|>{assistant}<|end|>",
                      "stages": STAGES}
            (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            tokenizer_path = checkpoint["tokenizer"]
        print(f"  {stage:<9} {run:<12} -> {path.relative_to(OUT)} ({path.stat().st_size / 1e6:.0f} MB)")
    shutil.copyfile(PROJECT_ROOT / tokenizer_path, directory / "tokenizer.json")
    shutil.copyfile(PROJECT_ROOT / "LICENSE", directory / "LICENSE")
    shutil.copyfile(PROJECT_ROOT / "hub" / "MODEL_CARD.md", directory / "README.md")
    copy_code(directory)


def export_space(directory, model_dir):
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copyfile(PROJECT_ROOT / "space" / name, directory / name)
    shutil.copyfile(PROJECT_ROOT / "LICENSE", directory / "LICENSE")
    copy_code(directory)


def fill_names(directories, hf_user, github_user):
    """Replace the account-name placeholders in the cards and the app (left as-is when not given)."""
    replacements = {"YOUR_HF_USERNAME": hf_user, "YOUR_GITHUB_USERNAME": github_user}
    for directory in directories:
        for path in [directory / "README.md", directory / "app.py"]:
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            for placeholder, name in replacements.items():
                if name:
                    text = text.replace(placeholder, name)
            path.write_text(text, encoding="utf-8", newline="\n")   # Windows would write CRLF
    missing = [placeholder for placeholder, name in replacements.items() if not name]
    if missing:
        print(f"  note: {', '.join(missing)} left as placeholders (pass --hf-user / --github-user)")


def remove_bytecode(directories):
    """Delete __pycache__: .pyc files store the full local path of their source (user name included),
    and `hf upload` would publish them with the rest of the folder."""
    for directory in directories:
        for cache in list(directory.rglob("__pycache__")):
            shutil.rmtree(cache)


def verify(model_dir, python):
    """The exported model, run by the Space's code in a separate Python, must match the original exactly."""
    result_path = OUT / "verify_result.json"
    completed = subprocess.run([python, "-c", VERIFY_SCRIPT, json.dumps(CHECK_PROMPTS), str(result_path)],
                               cwd=model_dir, capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"verification failed to run:\n{completed.stderr[-3000:]}")
    exported = json.loads(result_path.read_text())
    result_path.unlink()
    all_ok = True
    for stage, run in STAGES.items():
        model, tokenizer, _ = load_model(run, device="cpu")
        worst, same_text = 0.0, True
        for number, prompt in enumerate(CHECK_PROMPTS):
            ids = torch.tensor([render_prompt(tokenizer, [{"role": "user", "content": prompt}])])
            with torch.no_grad():
                original = model(ids)[0][0, -1]
            worst = max(worst, (original - torch.tensor(exported[stage]["logits"][number])).abs().max().item())
            from llm.sampling import generate
            original_greedy = generate(model, ids, 40, temperature=0)[0, ids.size(1):].tolist()
            same_text &= original_greedy == exported[stage]["greedy"][number]
        ok = worst < 1e-4 and same_text
        all_ok &= ok
        print(f"  {stage:<9} max logit difference {worst:.2e}, greedy text identical: {same_text} -> "
              f"{'PASS' if ok else 'FAIL'}")
    print(f"  (exported side: {completed.stdout.strip()}, original side: torch {torch.__version__}, both on CPU)")
    return all_ok


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Build the Hugging Face model repo and Space folders.")
    parser.add_argument("--verify-python", default=str(OUT / ".venv-space" / "Scripts" / "python.exe"),
                        help="the Python that runs the exported code for the check (a clean CPU-only venv)")
    parser.add_argument("--hf-user", default="", help="Hugging Face user or organization name")
    parser.add_argument("--github-user", default="", help="GitHub user name (for the link in the model card)")
    args = parser.parse_args()

    model_dir, space_dir = OUT / "hub_model", OUT / "hub_space"
    for directory in (model_dir, space_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    print("model repo:")
    export_model_repo(model_dir)
    export_space(space_dir, model_dir)
    print(f"space: {sorted(path.name for path in space_dir.iterdir())}")
    fill_names([model_dir, space_dir], args.hf_user, args.github_user)
    print("verify (exported weights + Space code in a separate Python vs. the original checkpoints):")
    passed = verify(model_dir, args.verify_python)
    remove_bytecode([model_dir, space_dir])   # verifying imported the exported code, which wrote .pyc files
    if not passed:
        raise SystemExit("VERIFY FAILED")
    print("all stages PASS")


if __name__ == "__main__":
    main()
