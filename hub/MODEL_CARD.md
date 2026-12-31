---
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
tags:
  - from-scratch
  - educational
  - gpt
  - grpo
  - dpo
  - constitutional-ai
datasets:
  - HuggingFaceFW/fineweb-edu
  - wikimedia/wikipedia
  - HuggingFaceTB/smollm-corpus
  - codeparrot/codeparrot-clean
  - roneneldan/TinyStories
  - HuggingFaceTB/smol-smoltalk
  - HuggingFaceTB/everyday-conversations-llama3.1-2k
---

# llm-v0-110m: a language model built from scratch, for learning

A 110M-parameter decoder-only transformer (GPT-2-small sized) where every core piece was written by
hand, as a learning project: the byte-level BPE tokenizer, the model, attention, the Muon and AdamW
optimizers, the training loop, KV-cache sampling, chat fine-tuning, GRPO and DPO. It was trained on
one RTX 3060 (12 GB).

**This is an educational model, not a useful assistant.** It writes fluent English, but it often
states made-up facts, gets arithmetic wrong, and does not refuse harmful requests. Don't rely on
anything it says.

**[Try it in your browser](https://YOUR_GITHUB_USERNAME.github.io/llm-v0/)**: it runs on your own device (111 MB download).
Code and write-ups for each milestone: [GitHub](https://github.com/YOUR_GITHUB_USERNAME/llm-v0)

## What's in this repo

| file | training stage |
|---|---|
| `model.safetensors` | **final chat model**: base → chat SFT → arithmetic cold start + GRPO → DPO with AI feedback |
| `variants/chat-sft/model.safetensors` | after chat fine-tuning only |
| `variants/base/model.safetensors` | the pretrained base model (continues text, doesn't chat) |
| `config.json`, `tokenizer.json` | architecture and tokenizer (shared by all three) |
| `llm/`, `inference.py` | the project's own model code, needed to run it |
| `web/` | the final model with 8-bit weights, for the browser demo |

The architecture is a standard dense transformer, but it has bias terms together with QK-norm,
which no standard `transformers` class supports exactly, so it runs with its own small code rather
than `AutoModel`.

## How to run it (CPU is fine)

```bash
pip install torch safetensors regex huggingface_hub
git clone https://huggingface.co/YOUR_HF_USERNAME/llm-v0-110m && cd llm-v0-110m
```

```python
from inference import load_tokenizer, load_variant, stream_reply

tokenizer = load_tokenizer(".")
model = load_variant(".", "final")          # or "chat-sft", "base"
for text in stream_reply(model, tokenizer, [{"role": "user", "content": "What is photosynthesis?"}]):
    pass
print(text)
```

Chat format: `<|endoftext|><|user|>…<|end|><|assistant|>…<|end|>`. The model stops by writing `<|end|>`.

## Model details

| | |
|---|---|
| parameters | 110.2M (tied input and output embeddings) |
| layers / width / heads | 12 / 768 / 12 (multi-head attention) |
| context | 1,024 tokens |
| position encoding | RoPE (base 10,000) |
| normalization | RMSNorm (pre-norm) + QK-norm |
| MLP | SwiGLU |
| tokenizer | byte-level BPE, 32,768 tokens, trained from scratch; digits split one per token |
| precision | trained in bf16 mixed precision; weights stored in float32 |

## Training

1. **Pretraining** (milestone 8.5): 3.0B tokens, 35.9 hours, Muon + AdamW. Data mix: FineWeb-Edu
   (1.9B tokens), English Wikipedia (0.45B), Cosmopedia v2 (0.3B), permissively licensed Python
   (0.15B), TinyStories (0.2B).
2. **Chat SFT** (milestone 10): smol-smoltalk + everyday-conversations, loss only on assistant
   replies, 137M tokens, 99 minutes.
3. **Arithmetic** (milestone 12): a "cold start" SFT on 10,000 script-answered problems (as in
   DeepSeek-R1), then GRPO with a verifiable reward (the answer checked by a script).
4. **Preference training** (milestone 11b): RL from AI feedback after Anthropic's Constitutional
   AI paper. The model wrote two answers to each of 4,960 prompts; **Qwen3-4B-Instruct-2507**
   (Apache-2.0) judged them on six written principles (harmless, no repetition, concise, honest
   about being an AI, on topic, truthful), asked in both orders to cancel position bias. DPO then
   trained on those preferences. The judge was used only to label training data; it is not needed
   to run this model.

## Evaluation

| | base | chat SFT | **final** |
|---|---|---|---|
| HellaSwag acc_norm (10,042 items; random 25%, GPT-2 small ~29.5%) | 30.4% | 29.9% | 30.6% |
| arithmetic, greedy, mean of 6 levels (1-digit + 1-digit … 2-digit × 2-digit) | – | 3% | 12% |
| invents a personal life when asked personal questions | – | 33% | 15% |
| repeats a sentence (helpful prompts) | – | 51% | 39% |
| win rate judged by Qwen3-4B, vs the model before DPO (50% = same) | – | 52% | 63%* |

\*The final model was trained on this judge's preferences, so its win rate partly measures what
the judge likes. The other rows are scripted checks on held-out prompts.

## Limitations

- **Makes things up.** At this size, fluent text and true text are different skills. Preference
  training made answers tidier, not more accurate.
- **Weak arithmetic:** about 53% on one-digit sums, near 0% on two-digit multiplication.
- **No safety training that works:** it does not refuse harmful requests (0% in our tests).
- **English only**, 1,024-token context, knowledge limited to its training data.
- Not evaluated for bias or toxicity. Not for any real-world use.

## Training data and licences

| dataset | licence | use |
|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (10BT sample) | ODC-By 1.0 | pretraining |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (English, 2023-11-01) | CC BY-SA 3.0 / GFDL | pretraining |
| [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | ODC-By 1.0 | pretraining |
| [codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) (permissive licences only) | MIT, Apache-2.0, BSD, ISC, CC0, Unlicense (per file) | pretraining |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | CDLA-Sharing 1.0 | pretraining |
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | Apache-2.0 | chat SFT, prompts |
| [everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) | Apache-2.0 | chat SFT |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Apache-2.0 | preference labels (judge) |
| hand-written prompts and principles | Apache-2.0 (this project) | preference training |

## Techniques and papers

GPT-2 / nanoGPT-style training; RoPE (Su et al. 2021); SwiGLU (Shazeer 2020); Muon (Jordan et al. 2024);
DeepSeek-V2/V3 ideas explored in the project (MLA, DeepSeekMoE, multi-token prediction) but not used in
this checkpoint; Constitutional AI (Bai et al. 2022, Anthropic); DPO (Rafailov et al. 2023);
GRPO (Shao et al. 2024, DeepSeekMath) and the R1 cold start (DeepSeek-AI 2025).

## Licence

Apache-2.0 for the weights and code. Please credit the datasets above.
