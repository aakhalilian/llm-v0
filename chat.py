"""
Chat with a fine-tuned model (milestone 10).

Usage:
    python chat.py --run m10_chat                          # interactive; /reset clears, /quit leaves
    python chat.py --run m10_chat --prompt "What is photosynthesis?"
    python chat.py --run m10_chat --prompt "Hi!" --prompt "What's your favourite colour?"   # two turns
    python chat.py --run m85_general --prompt "Hi!"        # the base model, for comparison
    python chat.py --run m10_chat --system "Answer in one sentence."

Each turn renders the whole conversation with the chat template
(llm/chat_template.py), ends it with <|assistant|>, and generates until the
model produces <|end|>. That stop token is the thing SFT taught it: a base
model never saw <|end|>, so it rarely stops by itself.

The model sees at most 1024 tokens. When the conversation grows longer, the
oldest turns are dropped (the system message is always kept).
"""

import argparse
import sys
import time

import torch

from llm.chat_template import END_TOKEN, render_prompt, special_id
from llm.sampling import generate, generate_batch
from sample import load_model


def fit_to_context(tokenizer, messages, budget):
    """Drop the oldest non-system messages until the prompt fits in `budget` tokens."""
    messages = list(messages)
    while len(render_prompt(tokenizer, messages)) > budget:
        first_droppable = 1 if messages[0]["role"] == "system" else 0
        if len(messages) - first_droppable <= 1:
            raise ValueError("the last message alone doesn't fit in the context")
        del messages[first_droppable]
    return messages


def reply(model, tokenizer, messages, args):
    """Generate the assistant's next reply. Returns (text, stopped_by_itself, tokens, seconds)."""
    end_id = special_id(tokenizer, END_TOKEN)
    budget = model.config.context_length - args.max_new_tokens
    prompt_ids = render_prompt(tokenizer, fit_to_context(tokenizer, messages, budget))
    prompt = torch.tensor([prompt_ids], device="cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = generate(model, prompt, args.max_new_tokens, temperature=args.temperature,
                          top_k=args.top_k or None, top_p=args.top_p, stop_token_id=end_id)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    new_ids = output[0, len(prompt_ids):].tolist()
    stopped = end_id in new_ids
    if stopped:
        new_ids = new_ids[:new_ids.index(end_id)]
    # Any other special token (e.g. a base model writing <|endoftext|>) also ends the text.
    for index, token_id in enumerate(new_ids):
        if token_id in tokenizer.id_to_special_token:
            new_ids = new_ids[:index]
            break
    return tokenizer.decode(new_ids).strip(), stopped, len(new_ids), seconds


def clean_reply(tokenizer, new_ids):
    """Decode generated ids, cutting at the first special token (a base model may write <|endoftext|>)."""
    for index, token_id in enumerate(new_ids):
        if token_id in tokenizer.id_to_special_token:
            new_ids = new_ids[:index]
            break
    return tokenizer.decode(new_ids).strip()


def batch_replies(model, tokenizer, conversations, max_new_tokens, temperature=0.7, top_k=50, top_p=0.9,
                  batch_size=64):
    """
    The assistant's next reply for MANY conversations (milestone 11), batched.
    conversations: list of message lists (each ending with a user turn).
    Returns a list of (text, stopped) pairs in the same order.
    Conversations are sorted by length before batching, so each batch pads
    its prompts to similar lengths (less wasted work), then put back in order.
    If a batch's longest prompt leaves less than max_new_tokens of room in the
    context, that batch gets only the room there is (its replies may then be
    cut off: stopped = False).
    """
    end_id = special_id(tokenizer, END_TOKEN)
    prompts = [render_prompt(tokenizer, messages) for messages in conversations]
    order = sorted(range(len(prompts)), key=lambda index: len(prompts[index]))
    results = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        room = model.config.context_length - max(len(prompts[index]) for index in indices)
        if room <= 0:
            raise ValueError(f"a prompt fills the whole {model.config.context_length}-token context")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = generate_batch(model, [prompts[index] for index in indices], min(max_new_tokens, room),
                                     temperature=temperature, top_k=top_k or None, top_p=top_p,
                                     stop_token_id=end_id)
        for index, (new_ids, stopped) in zip(indices, outputs):
            results[index] = (clean_reply(tokenizer, new_ids), stopped)
    return results


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Chat with a fine-tuned model.")
    parser.add_argument("--run", default="m10_chat")
    parser.add_argument("--prompt", action="append", default=None,
                        help="a user message (repeat for several turns); without it, chat interactively")
    parser.add_argument("--system", default=None, help="an optional system message")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50, help="0 disables top-k")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model, tokenizer, step = load_model(args.run)
    print(f"run '{args.run}' at step {step:,}, temperature {args.temperature}, top-k {args.top_k or 'off'}, "
          f"top-p {args.top_p}\n")
    messages = [{"role": "system", "content": args.system}] if args.system else []

    def take_turn(user_text):
        messages.append({"role": "user", "content": user_text})
        text, stopped, tokens, seconds = reply(model, tokenizer, messages, args)
        messages.append({"role": "assistant", "content": text})
        print(f"assistant> {text}")
        note = "" if stopped else f"  (no <|end|>: cut off at {args.max_new_tokens} tokens)"
        print(f"           [{tokens} tokens, {tokens / max(seconds, 1e-9):.0f} tok/s]{note}\n")

    if args.prompt:
        for user_text in args.prompt:
            print(f"you> {user_text}")
            take_turn(user_text)
        return

    print("Type a message. /reset starts a new conversation, /quit leaves.\n")
    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_text == "/quit":
            break
        if user_text == "/reset":
            del messages[(1 if args.system else 0):]
            print("(new conversation)\n")
            continue
        if user_text:
            take_turn(user_text)


if __name__ == "__main__":
    main()
