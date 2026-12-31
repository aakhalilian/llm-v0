# Publishing the model and a demo

Three places. The model repo and GitHub are free; a Gradio Space needs a paid Hugging Face PRO
subscription (checked 2026-12-31: creating one on a free account fails with "402 Payment Required").
Without PRO, skip the Space: the browser demo (section 4) is free, and the README explains how to run the
Gradio demo locally.

| where | what | from |
|---|---|---|
| Hugging Face **model repo** `<you>/llm-v0-110m` | weights for 3 training stages, model card, tokenizer, inference code | `publish/hub_model/` |
| Hugging Face **Space** `<you>/llm-v0-110m-demo` | the Gradio chat demo on basic CPU hardware (needs PRO) | `publish/hub_space/` |
| **GitHub** repo `<you>/llm-v0` | the whole project: code, tests, docs, plots | this folder (git) |

The Space downloads the weights from the model repo when it starts, so upload the model repo first.

## 1. Build the package (local, nothing is uploaded)

```powershell
python scripts/export_for_hub.py --hf-user <your-hf-name> --github-user <your-github-name>
```

This writes `publish/hub_model` (3 × 441 MB float32 safetensors + card + code) and `publish/hub_space`.
It then checks the export: the weights are loaded by the Space's own code in a separate, CPU-only
Python (`publish/.venv-space`, made with the Space's `requirements.txt`), and for all three stages
the greedy text must match the original checkpoints. (Logits agree to ~1e-5; the small difference
comes from different PyTorch versions.)

Why our own code instead of `transformers`: the model has bias terms together with QK-norm, a
combination no standard `transformers` architecture has. Mapping it onto, say, Qwen3 would change
its outputs. Shipping the 14 small `llm/` files unchanged keeps it exact.

## 2. Hugging Face: model repo, then Space

You need a Hugging Face account and a **write** token (huggingface.co → Settings → Access Tokens).

```powershell
publish\.venv-space\Scripts\hf auth login                 # paste the token; it's stored locally, never in the repo
publish\.venv-space\Scripts\hf repos create <you>/llm-v0-110m --public
publish\.venv-space\Scripts\hf upload <you>/llm-v0-110m publish/hub_model . --exclude "*__pycache__*" --commit-message "llm-v0 110M: base, chat SFT, final"
publish\.venv-space\Scripts\hf repos create <you>/llm-v0-110m-demo --type space --space-sdk gradio --public
publish\.venv-space\Scripts\hf upload <you>/llm-v0-110m-demo publish/hub_space . --type space --exclude "*__pycache__*" --commit-message "demo"
```

Keep the `--exclude`: running the demo locally writes `__pycache__` folders into the package, and
compiled `.pyc` files contain full local paths, including your Windows user name.

The Space builds for a few minutes, then shows the Chat and Training stages tabs. CPU Spaces go to
sleep after a while without visitors and wake up (about a minute) on the next visit.

## 3. GitHub

`.gitignore` leaves out `runs/`, `publish/`, `.venv/`, all weights, and `data/` except the hand-written
prompts (`data/cai/`) and the 32k tokenizer (0.4 MB, so the tests run in a fresh clone). The committed
project is ~155 files, ~4 MB. It was checked for secrets and personal details. The project brief is kept
private via `.gitignore`.

Every commit publishes its author name and email. To keep your address private, turn on "Keep my email
addresses private" (github.com → Settings → Emails), which shows a `...@users.noreply.github.com`
address, then use it in this repo before pushing:

```powershell
git config user.email "<the noreply address>"
git commit --amend --reset-author --no-edit     # rewrites the last commit with the new address
```

The repository already exists locally, on branch `main`. Create an empty repo on github.com (no README,
licence or .gitignore), then:

```powershell
git log --format="%h %an <%ae> %s"      # check the author line first
git remote add origin https://github.com/<you>/llm-v0.git
git push -u origin main
```

## 4. The browser demo (GitHub Pages)

The page is `web/`; its weights go into the model repo, because GitHub refuses files over 100 MB.

```powershell
python scripts/export_web.py          # after export_for_hub.py: makes and checks publish/hub_web
python scripts/serve_web.py           # try it: http://127.0.0.1:8000
publish\.venv-space\Scripts\hf upload <you>/llm-v0-110m publish/hub_web web --commit-message "8-bit weights for the browser demo"
```

Then on github.com: repo → Settings → Pages → Source: **GitHub Actions**, and push. The workflow in
`.github/workflows/pages.yml` publishes `web/` to `https://<github-name>.github.io/llm-v0/`. For another
account, change the weights address in `web/download.js`. When you publish new weights, raise the number in
`CACHE_NAME` there too, or returning visitors keep the old ones.

## Licences

Code and weights: Apache-2.0 (`LICENSE`). The training data licences (ODC-By, CC BY-SA, CDLA-Sharing,
Apache-2.0 and permissive code licences) are listed in the model card, which credits each dataset.
The judge used in milestone 11b (Qwen3-4B-Instruct-2507) is Apache-2.0; only its preference labels
were used, and it's not included or needed.
