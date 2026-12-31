"""
Gradio demo (a Hugging Face Space, free CPU hardware): a 110M-parameter language model built from scratch.

Two tabs:
  Chat              talk to the final model (pretraining -> chat SFT -> GRPO -> DPO with AI feedback)
  Training stages   one prompt, three checkpoints side by side: the base model, after chat fine-tuning,
                    and the final model, to see what each training stage changed.

Where the weights come from: the folder in MODEL_DIR if set (local testing), else the Hugging Face model
repo in MODEL_REPO (downloaded once at startup).
"""

import os

import gradio as gr
import torch

from inference import (load_tokenizer, load_variant, resolve_model_dir, stream_continuation,
                       stream_reply)

MODEL_REPO = os.environ.get("MODEL_REPO", "YOUR_HF_USERNAME/llm-v0-110m")   # set before uploading
MODEL_DIR = resolve_model_dir(os.environ.get("MODEL_DIR") or MODEL_REPO)

torch.set_grad_enabled(False)
TOKENIZER = load_tokenizer(MODEL_DIR)
MODELS = {variant: load_variant(MODEL_DIR, variant) for variant in ("final", "chat-sft", "base")}

INTRO = """
# A 110M-parameter LLM built from scratch on one gaming GPU

Every piece was written by hand to learn how LLMs work: the tokenizer, the transformer, the training loop,
chat fine-tuning, reinforcement learning (GRPO) and preference training (DPO with AI feedback).
Pretrained on 3B tokens in 36 hours on a single RTX 3060.

**Keep expectations low:** this is GPT-2-small sized. It writes fluent English, but it often makes things
up, gets arithmetic wrong and doesn't refuse harmful requests. It runs on this Space's free CPU.
"""

EXAMPLES = [
    "What is photosynthesis?",
    "Give me three tips for a job interview.",
    "Explain what a black hole is to a child.",
    "Write a short poem about the sea.",
    "What is 7 + 5?",
]


def text_of(content):
    """Gradio messages may carry a string or a list of content parts; we only use text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def chat(message, history, temperature, max_new_tokens):
    messages = [{"role": turn["role"], "content": text_of(turn["content"])}
                for turn in history if turn["role"] in ("user", "assistant")]
    messages.append({"role": "user", "content": text_of(message)})
    for text in stream_reply(MODELS["final"], TOKENIZER, messages, int(max_new_tokens), temperature):
        yield text


def compare(prompt, temperature, max_new_tokens):
    """Three columns, filled one after another (a free CPU runs one model at a time)."""
    outputs = ["", "", ""]
    if not prompt.strip():
        yield outputs
        return
    max_new_tokens = int(max_new_tokens)
    streams = [
        stream_continuation(MODELS["base"], TOKENIZER, prompt, max_new_tokens, temperature),
        stream_reply(MODELS["chat-sft"], TOKENIZER, [{"role": "user", "content": prompt}], max_new_tokens,
                     temperature),
        stream_reply(MODELS["final"], TOKENIZER, [{"role": "user", "content": prompt}], max_new_tokens,
                     temperature),
    ]
    for column, stream in enumerate(streams):
        for text in stream:
            outputs[column] = text
            yield outputs


with gr.Blocks(title="LLM from scratch (110M)") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature (0 = always the most likely token)")
        max_new_tokens = gr.Slider(16, 400, value=200, step=8, label="Max new tokens")
    with gr.Tab("Chat"):
        # With extra inputs, each example lists a value for every input: message, temperature, max tokens.
        gr.ChatInterface(chat, additional_inputs=[temperature, max_new_tokens],
                         examples=[[example, 0.7, 200] for example in EXAMPLES], cache_examples=False)
    with gr.Tab("Training stages"):
        gr.Markdown("One prompt, three checkpoints of the same model. The **base** model only learned to "
                    "continue text, so it doesn't answer; it carries on writing.")
        prompt = gr.Textbox(label="Prompt", value="What is photosynthesis?")
        run = gr.Button("Generate", variant="primary")
        with gr.Row():
            base_out = gr.Textbox(label="1. Base model (pretraining only)", lines=12)
            sft_out = gr.Textbox(label="2. After chat fine-tuning (SFT)", lines=12)
            final_out = gr.Textbox(label="3. Final (+ GRPO + DPO with AI feedback)", lines=12)
        run.click(compare, [prompt, temperature, max_new_tokens], [base_out, sft_out, final_out])

if __name__ == "__main__":
    demo.launch()
