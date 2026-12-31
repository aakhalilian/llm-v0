"""
Generate stories from a trained checkpoint.

Usage:
    python sample.py --run baseline
    python sample.py --run baseline --prompt "Tom found a tiny dragon" --num-samples 3
    python sample.py --run baseline --temperature 0.3      # safer, more repetitive
    python sample.py --run baseline --temperature 1.3      # wilder, more mistakes
    python sample.py --run m85_general --top-p 0.9 --top-k 0   # nucleus sampling (milestone 9)
    python sample.py --run m85_general --no-cache          # milestone 3's slow loop, to compare speed

Generation always starts with <|endoftext|>, the token that separated
stories in training, so the model "knows" a new story begins here.
Then the prompt (if any) follows, and the model continues until it
produces <|endoftext|> again or hits --max-new-tokens.

Since milestone 9 generation uses a KV cache (llm/kv_cache.py), and the
script prints how fast it generated.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

from llm.config import ModelConfig, config_from_dict
from llm.model import GPT
from llm.sampling import generate
from llm.tokenizer import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent


def load_model(run_name, device="cuda"):
    checkpoint = torch.load(PROJECT_ROOT / "runs" / run_name / "model.pt", map_location=device)
    model_config = config_from_dict(ModelConfig, checkpoint["model_config"])
    model = GPT(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = Tokenizer.load(PROJECT_ROOT / checkpoint["tokenizer"])
    return model, tokenizer, checkpoint["step"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Generate stories from a checkpoint.")
    parser.add_argument("--run", default="baseline", help="folder name under runs/")
    parser.add_argument("--prompt", default="", help="text to start the story with")
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50, help="0 disables top-k")
    parser.add_argument("--top-p", type=float, default=1.0, help="nucleus sampling; 1.0 disables it")
    parser.add_argument("--no-cache", action="store_true", help="re-run the whole sequence every step (slow)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model, tokenizer, step = load_model(args.run)
    params = model.count_parameters()["total"]
    print(f"run '{args.run}' at step {step:,} ({params / 1e6:.1f}M params), "
          f"temperature {args.temperature}, top-k {args.top_k or 'off'}, top-p {args.top_p if args.top_p < 1 else 'off'}, "
          f"KV cache {'off' if args.no_cache else 'on'}\n")

    prompt_ids = [tokenizer.eot_id] + tokenizer.encode(args.prompt)
    # The same prompt in every row: one batched generate call makes all samples at once.
    prompt = torch.tensor([prompt_ids] * args.num_samples, device="cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = generate(model, prompt, args.max_new_tokens, temperature=args.temperature,
                          top_k=args.top_k or None, top_p=args.top_p, stop_token_id=tokenizer.eot_id,
                          use_cache=not args.no_cache)
    torch.cuda.synchronize()   # the GPU works asynchronously: wait for it before stopping the clock
    seconds = time.perf_counter() - start

    for index in range(args.num_samples):
        new_ids = output[index, 1:].tolist()  # drop the leading EOT
        if tokenizer.eot_id in new_ids:
            new_ids = new_ids[: new_ids.index(tokenizer.eot_id)]  # stop at the end of the story
        print(f"--- sample {index + 1} ({len(new_ids)} tokens) ---")
        print(tokenizer.decode(new_ids).strip())
        print()
    generated = (output.size(1) - prompt.size(1)) * args.num_samples
    print(f"{generated} tokens in {seconds:.2f} s = {generated / seconds:.0f} tokens/s "
          f"({args.num_samples} samples in parallel, including the prompt's prefill)")


if __name__ == "__main__":
    main()
