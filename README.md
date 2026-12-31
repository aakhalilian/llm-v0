# llm-v0: a small LLM from scratch

A learning project: build a small GPT-style language model by hand on one
RTX 3060 (12 GB), then add modern techniques from DeepSeek's papers and
Anthropic's published research, one at a time, each as a config flag with an
ablation against the baseline.

The goal is understanding, not a strong model.

**Try it in your browser:** [aakhalilian.github.io/llm-v0](https://aakhalilian.github.io/llm-v0/). The model runs
on your own device, in plain JavaScript (a 111 MB download, once). How it works:
[docs/13_browser_demo.md](docs/13_browser_demo.md).

**Weights and model card:** [k3ntaki/llm-v0-110m](https://huggingface.co/k3ntaki/llm-v0-110m) on
Hugging Face. To compare the three training stages, see [Run the demo](#run-the-demo).

**Where it ended up:** a 110M-parameter chat model (GPT-2-small sized), pretrained on 3B tokens in
36 hours, then chat-tuned, trained on arithmetic with GRPO and on AI-judged preferences with DPO.
It writes fluent English and makes plenty of things up. Every milestone has a plain-language write-up
in [docs/](docs/); the results are in [RESULTS.md](RESULTS.md). To publish the model and a demo, see
[docs/publishing.md](docs/publishing.md).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python check_env.py
```

`requirements.txt` points pip at PyTorch's CUDA 12.8 wheel index. Without it,
pip on Windows installs the CPU-only build (`torch.__version__` ending in
`+cpu`), and `check_env.py` will say CUDA is unavailable.

The big downloads (milestone 8.5 onwards: ~11 GB, plus the token files made from them) go to `D:/llm-data` by default. To put them
somewhere else, set `LLM_DATA_DIR` first: `$env:LLM_DATA_DIR = "E:/my-folder"`. A few commands in
`docs/` and `scripts/run_experiments.py` spell out `D:/llm-data`; change those to match.

## Run the demo

A small web app to chat with the final model, or compare the three training stages side by side. It
runs on the CPU, in its own environment. The first start downloads the weights (1.3 GB).

```powershell
python -m venv .venv-demo
.\.venv-demo\Scripts\pip install -r space/requirements.txt gradio==6.34.0
$env:PYTHONPATH = "."; $env:MODEL_REPO = "k3ntaki/llm-v0-110m"
.\.venv-demo\Scripts\python space/app.py        # then open http://127.0.0.1:7860
```

## Quick start: train a small story model

No weights are stored in this repo (the final models are on
[Hugging Face](https://huggingface.co/k3ntaki/llm-v0-110m)). This trains the milestone 3 baseline (about 25 minutes on an
RTX 3060, after a ~1 GB dataset download) and writes stories with it:

```powershell
python scripts/download_tinystories.py
python scripts/train_tokenizer.py
python scripts/prepare_data.py
python train.py --overfit-batch                              # sanity check: loss must reach ~0
python train.py --run-name baseline --notes "M3 baseline"
python sample.py --run baseline --prompt "Tom found a tiny dragon"
```

`python -m pytest` runs the tests. Those in `tests/test_environment.py` need a CUDA GPU, and
the judge tests are skipped unless the milestone 11b judge is downloaded. The browser demo's tests need
[Node.js](https://nodejs.org) and are skipped without it.

New to this? Read [docs/](docs/) in order, starting with
[00_milestone_setup.md](docs/00_milestone_setup.md), with [GLOSSARY.md](GLOSSARY.md) open next to it.

## Project layout

Files appear as the milestones add them. One concept per file.

```
llm-v0/
├── README.md            this file
├── RESULTS.md           results table, updated after every experiment
├── requirements.txt
├── check_env.py         milestone 0: CUDA / bf16 / speed check
│
├── GLOSSARY.md          every term, grouped by milestone
├── docs/                one write-up per milestone: idea, code walkthrough, results
│   ├── 00_milestone_setup.md
│   ├── 01_milestone_tokenizer.md
│   ├── 02_milestone_data.md
│   ├── 03_milestone_baseline_gpt.md
│   ├── 04_milestone_modern_basics.md
│   ├── 05_milestone_muon.md
│   ├── 06_milestone_mla.md
│   ├── 07_milestone_moe.md
│   ├── 08_milestone_mtp.md
│   ├── 08b_milestone_general_text.md
│   ├── 09_milestone_inference.md
│   ├── 10_milestone_chat_sft.md
│   ├── 11_milestone_constitutional_ai.md
│   ├── 12_milestone_grpo.md
│   ├── 11b_milestone_strong_judge.md
│   ├── 13_browser_demo.md     the model in plain JavaScript, and 8-bit weights
│   └── publishing.md          how to upload the model and the demo Space
├── pyproject.toml       pytest configuration only
│
├── llm/                 the library: every core piece, written by hand
│   ├── tinystories.py     (M1)  download/load TinyStories via `datasets`
│   ├── tokenizer.py       (M1)  byte-level BPE: encode, decode, save, load
│   ├── bpe_trainer.py     (M1)  learning the merges
│   ├── data.py            (M2)  memmap .bin files + batch loader
│   ├── config.py          (M3)  one dataclass holding every flag
│   ├── model.py           (M3)  the transformer, assembling the pieces below
│   ├── attention.py       (M3)  causal self-attention (+ QK-norm in M4, GQA/MQA in M6)
│   ├── rope.py            (M4)  rotary position embeddings
│   ├── norms.py           (M4)  LayerNorm vs RMSNorm
│   ├── mlp.py             (M4)  GELU MLP vs SwiGLU (dense; MoE's first layer and shared experts reuse SwiGLU)
│   ├── lr_schedule.py     (M4)  warmup-then-decay
│   ├── text_cleaning.py   (M4)  repair mojibake (â€œ → ") in the raw stories
│   ├── adamw.py           (M3)  AdamW optimizer, by hand
│   ├── muon.py            (M5)  Muon optimizer (Newton-Schulz orthogonalization; 3D expert stacks in M7)
│   ├── optimizers.py      (M5)  which parameter goes to Muon, which to AdamW
│   ├── mla.py             (M6)  Multi-head Latent Attention (latent KV cache, decoupled RoPE, weight absorption)
│   ├── moe.py             (M7)  DeepSeekMoE: shared + fine-grained routed experts, bias load balancing
│   ├── mtp.py             (M8)  DeepSeek-V3 multi-token prediction modules (training only; drafts for speculative decoding)
│   ├── data_mix.py        (M8.5) the general-text sources (web, Wikipedia, textbooks, code, stories) and their budgets
│   ├── sampling.py        (M3)  generation loop; (M9) KV cache path, temperature / top-k / top-p
│   ├── kv_cache.py        (M9)  preallocated per-layer KV cache (keys/values, or MLA latents)
│   ├── chat_template.py   (M10) <|user|>/<|assistant|>/<|end|> layout + the reply-only loss mask
│   ├── chat_data.py       (M10) the chat datasets (smol-smoltalk, everyday-conversations) and their files
│   ├── sft_data.py        (M10) best-fit packing of conversations into rows + the SFT batch loader
│   ├── constitution.py    (M11) the principles: critique / revision / comparison wording + worked examples
│   ├── cai_data.py        (M11) the CAI prompts (never-trained smol-smoltalk, hand-written harmful + personal)
│   ├── ai_feedback.py     (M11) the model as judge: log-odds of (A) vs (B), both orders, averaged over principles
│   ├── dpo.py             (M11) answer log-probs + the DPO loss (with label smoothing)
│   ├── behaviour.py       (M11) scripted checks used only to MEASURE: declines, invented persona, repetition
│   ├── arithmetic.py      (M12) generated arithmetic problems (6 levels) + the checker (reward)
│   ├── grpo.py            (M12) group advantages, per-token log-probs, KL estimate, the GRPO loss
│   ├── quantize.py        (web) 8-bit weights, one scale per row
│   └── hf_judge.py        (M11b) external judge (Qwen3-4B) for AI feedback; training only
│
├── scripts/             small runnable entry points
│   ├── download_tinystories.py   (M1)
│   ├── train_tokenizer.py        (M1)  writes data/tokenizer/bpe_<size>.json (--clean: data/tokenizer_clean/)
│   ├── compare_tokenizers.py     (M1)  compression vs. vocab size and vs. GPT-2
│   ├── show_tokens.py            (M1)  how one sentence gets split
│   ├── prepare_data.py           (M2)  writes data/tinystories_bpe4096/{train,val}.bin (--clean: tinystories_clean_bpe4096)
│   ├── inspect_data.py           (M2)  look inside the token files and one batch
│   ├── plot_runs.py              (M3)  loss curves for one or more runs
│   ├── run_experiments.py        (M4)  run a named set of ablations, print the comparison table
│   ├── benchmark_speed.py        (M4)  controlled tokens/sec + memory per model variant
│   ├── show_muon.py              (M5)  singular values of one real gradient, before and after Muon
│   ├── plot_loss_gap.py          (M5)  val loss minus a reference run, for small gaps
│   ├── kv_cache_size.py          (M6)  measured KV cache size per attention variant, up to 128K tokens
│   ├── show_attention_logits.py  (M6)  largest attention score per layer in trained runs
│   ├── plot_expert_usage.py      (M7)  expert usage over training: balance curve + per-expert heatmaps
│   ├── show_expert_tokens.py     (M7)  which tokens each expert receives in a trained MoE
│   ├── mtp_acceptance.py         (M8)  how often the MTP module's second-token guess is right
│   ├── download_mix.py           (M8.5) download the general-text sources to D:/llm-data/raw
│   ├── train_tokenizer_mix.py    (M8.5) 32k BPE on a 300 MB sample of the mix
│   ├── prepare_mix.py            (M8.5) tokenize the mix into one train.bin / val.bin with per-source ranges
│   ├── hellaswag.py              (M8.5) HellaSwag accuracy (tokenizer-independent yardstick)
│   ├── eval_sources.py           (M8.5) validation loss and bits per character, per source
│   ├── benchmark_generation.py   (M9)  tokens/sec with and without the KV cache, by length and batch
│   ├── kv_cache_long_context.py  (M9)  measured cache memory + GPU work per step at 32K: MHA vs GQA vs MLA
│   ├── attention_heatmap.py      (M9)  attention heatmaps for one prompt + previous/sink/induction head scores
│   ├── download_chat.py          (M10) download the two chat datasets to D:/llm-data/raw/chat
│   ├── prepare_chat.py           (M10) render + pack them into D:/llm-data/chat_sft
│   ├── eval_chat.py              (M10) base vs chat model: reply loss, stop rate, length, repetition, examples
│   ├── cai_prompts.py            (M11) collect the prompts -> D:/llm-data/cai/prompts.json
│   ├── cai_revise.py             (M11) phase 1: answer -> critique -> revision, + SFT data
│   ├── build_sl_cai_data.py      (M11) paper-style SL-CAI data: harmful/personal revisions + M10 rows
│   ├── judge_accuracy.py         (M11) how good is the model as a judge? pairs with known answers
│   ├── cai_preferences.py        (M11) phase 2: two answers per prompt, the model judges them
│   ├── eval_cai.py               (M11) behaviour before/after CAI and DPO on held-out prompts
│   ├── plot_dpo.py               (M11) DPO reward accuracy and margin curves
│   ├── eval_arithmetic.py        (M12) accuracy per level: greedy, sampled, pass@8
│   ├── prepare_arithmetic_sft.py (M12) cold-start SFT data: script-answered problems + M10 rows
│   ├── plot_grpo.py              (M12) GRPO reward and held-out accuracy curves
│   ├── judge_winrate.py          (M11b) head-to-head win rate vs a baseline, judged by Qwen3-4B
│   ├── export_web.py             (web) 8-bit weights for the browser demo, checked against PyTorch
│   ├── serve_web.py              (web) try the browser demo on this machine
│   └── export_for_hub.py         (publish) model repo + Space folders, verified against the checkpoints
├── train.py             (M3) training loop, logs a CSV per run
├── sample.py            (M3) generate text from a checkpoint
├── chat.py              (M10) chat with a fine-tuned model (interactive or --prompt); batch_replies (M11)
├── train_dpo.py         (M11) DPO training on preference pairs
├── train_grpo.py        (M12) GRPO on arithmetic
├── web/                 (web) the browser demo: tokenizer, model, sampling and page in plain JavaScript
├── .github/workflows/   (web) publishes web/ to GitHub Pages
├── space/               (publish) the Gradio demo: app.py, inference.py (CPU), requirements, Space card
├── hub/MODEL_CARD.md    (publish) the model card for the Hugging Face model repo
├── LICENSE              Apache-2.0
├── tests/               pytest tests: round-trips, shapes, cache equivalence, routing
│
├── data/                downloaded and tokenized data      (not committed), except data/cai/*.txt (the hand-written M11
│                        prompts) and data/tokenizer_mix/bpe_32768.json (the 32k tokenizer)
│                        (M8.5's big data lives on D:/llm-data; set LLM_DATA_DIR to move it)
├── publish/             built by scripts/export_for_hub.py: hub_model/, hub_space/; hub_web/ by export_web.py (not committed)
├── runs/                one folder per run: config, CSV log, checkpoints (not committed)
└── plots/               loss curves and figures
```

## How every experiment works

1. Every technique is a flag in the config dataclass (`--position rope`, `--norm rmsnorm`, ...).
2. Before any real run, the model must overfit a single batch to near-zero loss.
   If it can't, there's a bug, and training longer won't fix it.
3. Ablations compare against the baseline at the **same data and token budget**.
4. Each run writes `runs/<name>/log.csv` with `step, loss, val_loss, tokens_per_sec, memory_gb`.
5. The final numbers go into `RESULTS.md`.

## Honesty notes

- At ~20M parameters some techniques will make no measurable difference, or
  will make things worse. They were designed for models 1,000x bigger. When
  that happens we'll say so and explain why, rather than tune until a number
  looks good.
- Anthropic hasn't published Claude's training recipe. We use only what they
  *have* published, mainly the Constitutional AI paper (Bai et al., 2022).
- DeepSeek techniques follow the DeepSeek-V2 / V3 / R1 papers. FP8 training
  is skipped: this GPU (Ampere) has no FP8 hardware.

## Licence

Code: Apache-2.0 ([LICENSE](LICENSE)). The training datasets have their own licences, listed in
[hub/MODEL_CARD.md](hub/MODEL_CARD.md).
