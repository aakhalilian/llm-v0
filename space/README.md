---
title: LLM From Scratch (110M)
emoji: 🧠
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: A 110M LLM built from scratch on one RTX 3060
models:
  - YOUR_HF_USERNAME/llm-v0-110m
---

# LLM from scratch (110M parameters)

A chat demo for a GPT-2-small-sized model where every part was written by hand as a learning project:
byte-level BPE tokenizer, transformer (RoPE, RMSNorm, SwiGLU, QK-norm), Muon optimizer, pretraining on
3B tokens, chat fine-tuning, GRPO and DPO with AI feedback.

- **Chat** tab: the final model.
- **Training stages** tab: the same prompt through the base model, the chat-tuned model and the final model.

Model card, evaluation and limitations: [YOUR_HF_USERNAME/llm-v0-110m](https://huggingface.co/YOUR_HF_USERNAME/llm-v0-110m).
The `llm/` folder is an unchanged copy of the project's own model code.
