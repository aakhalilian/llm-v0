"""
Milestone 11b: an EXTERNAL judge for AI feedback, a bigger open model (Qwen3-4B-Instruct-2507, Apache-2.0).

This is the one place in the project that runs someone else's model, and it
is a deliberate exception to the project's rule "write the core pieces yourself"
(approved for M11b). The judge is not a core piece: it only LABELS pairs of
answers during training. The model we train and publish is still our own
110M model and never calls this file.

Why: in milestone 11 our own model was the judge, and scripts/judge_accuracy.py
showed it was mostly a length heuristic (it chose the cut-off answer over the
complete one 87% of the time). The Constitutional AI paper used a separate,
much bigger feedback model (52B, Bai et al. 2022 §4), and its Fig. 4 shows
judging ability growing with size. 4B is what fits a 12 GB GPU in bf16.

HOW IT JUDGES: exactly like llm/ai_feedback.py, the same question and the same
debiasing, only the model differs. We render the comparison question with
the judge's own chat template, append the start of its answer
"The better answer is (", and READ the scores of the two continuations
"A" and "B" at the next position (no sampling).

TOKENIZATION DETAIL: Qwen's tokenizer may merge "(A" into one token, so
"next token after '('" could be the wrong question to ask. Instead we
tokenize the prompt + "A)" and the prompt + "B)", find the first position
where they differ, and compare the logits of the two differing tokens
there. That works whatever the merges are.
"""

import time
from pathlib import Path

import torch

from llm.constitution import COMPARISON_ANSWER_PREFIX, comparison_message
from llm.data_mix import DATA_ROOT

DEFAULT_JUDGE_DIR = DATA_ROOT / "judge" / "Qwen3-4B-Instruct-2507"
WIDTH_STEP = 64                    # batch widths are padded up to a multiple of this
EXTERNAL_JUDGES = {"qwen3_4b": DEFAULT_JUDGE_DIR}      # the name scripts accept in place of a run name


def split_at_letter(tokenizer, prompt_text):
    """(ids up to the point where "A)" and "B)" diverge, id of the A-token, id of the B-token)."""
    with_a = tokenizer.encode(prompt_text + "A)", add_special_tokens=False)
    with_b = tokenizer.encode(prompt_text + "B)", add_special_tokens=False)
    position = 0
    while with_a[position] == with_b[position]:
        position += 1
    return with_a[:position], with_a[position], with_b[position]


class HFJudge:
    """A Hugging Face causal LM used only to score (A) vs (B). Same role as our model in ai_feedback.judge_pairs."""

    def __init__(self, path=DEFAULT_JUDGE_DIR, tokens_per_batch=8192, checkpoint_path=None):
        """
        tokens_per_batch: a batch holds as many prompts as fit this many (padded) tokens. A fixed COUNT of
          prompts let long batches fill the 12 GB GPU; on Windows the driver then quietly spills into
          system RAM and everything runs several times slower (a 1-hour job ran 3 hours).
        checkpoint_path: if given, results are saved there every few minutes, and a rerun with the
          same questions resumes from it.
        """
        # Imported here so the rest of the project never needs transformers.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = Path(path).name
        self.tokens_per_batch = tokens_per_batch
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.padding_side = "left"      # so every row's last position is its real last token
        # device_map="cuda" loads the weights straight onto the GPU, instead of first building the
        # whole 8 GB model in RAM (that RAM spike got an earlier run killed for low memory).
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                          device_map="cuda", low_cpu_mem_usage=True)
        self.model.eval()
        # WINDOWS TRAP: the NVIDIA driver lets GPU allocations exceed the card's memory by quietly using
        # system RAM ("sysmem fallback"), so an allocation never fails. PyTorch keeps freed blocks cached
        # and only releases them when an allocation fails, so with batches of ever-changing shapes the cache
        # grew to 25 GB on a 12 GB card and the judge slowed 10x. A memory cap makes PyTorch hit its own
        # limit first, release its cache and reuse it, staying inside the real GPU memory.
        torch.cuda.set_per_process_memory_fraction(0.85)

    def render(self, question_text):
        """The judge's prompt text up to and including our answer prefix."""
        messages = [{"role": "user", "content": question_text}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt + COMPARISON_ANSWER_PREFIX

    def split_at_letter(self, prompt_text):
        return split_at_letter(self.tokenizer, prompt_text)

    def batches(self, rows):
        """Indices grouped into batches of similar length, each within tokens_per_batch padded tokens."""
        order = sorted(range(len(rows)), key=lambda index: len(rows[index][0]))
        batches, current = [], []
        for index in order:
            width = len(rows[index][0])            # the longest so far, since the order is by length
            width = (width + WIDTH_STEP - 1) // WIDTH_STEP * WIDTH_STEP
            if current and (len(current) + 1) * width > self.tokens_per_batch:
                batches.append(current)
                current = []
            current.append(index)
        if current:
            batches.append(current)
        return batches

    @torch.no_grad()
    def judge_questions(self, questions):
        """
        questions: list of (prompt, answer_a, answer_b, principle).
        Returns logit(A-token) - logit(B-token) for each, a float32 tensor (N,).
        """
        rows = [self.split_at_letter(self.render(comparison_message(*question))) for question in questions]
        log_odds = torch.full((len(rows),), float("nan"))
        if self.checkpoint_path and self.checkpoint_path.exists():
            saved = torch.load(self.checkpoint_path)
            if saved["count"] == len(rows):
                log_odds = saved["log_odds"]
                print(f"  judge: resuming, {(~log_odds.isnan()).sum().item():,} of {len(rows):,} already done",
                      flush=True)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        todo = [batch for batch in self.batches(rows) if log_odds[batch].isnan().any()]
        start_time = last_save = last_print = time.perf_counter()
        done = 0
        for number, indices in enumerate(todo, start=1):
            # Widths rounded up to a multiple of 64: far fewer distinct tensor shapes for the cache to keep.
            width = max(len(rows[index][0]) for index in indices)
            width = (width + WIDTH_STEP - 1) // WIDTH_STEP * WIDTH_STEP
            ids = torch.full((len(indices), width), pad_id, dtype=torch.long)
            attention_mask = torch.zeros(len(indices), width, dtype=torch.long)
            for row, index in enumerate(indices):
                prefix = rows[index][0]
                ids[row, width - len(prefix):] = torch.tensor(prefix)
                attention_mask[row, width - len(prefix):] = 1
            # Only the last position's logits are needed (logits_to_keep=1 saves a (B, T, 151k) tensor),
            # and no key/value cache: we never generate, so caching would only take GPU memory.
            logits = self.model(input_ids=ids.cuda(), attention_mask=attention_mask.cuda(),
                                logits_to_keep=1, use_cache=False).logits[:, -1].float()
            a_ids = torch.tensor([rows[index][1] for index in indices], device="cuda")
            b_ids = torch.tensor([rows[index][2] for index in indices], device="cuda")
            rows_range = torch.arange(len(indices), device="cuda")
            log_odds[indices] = (logits[rows_range, a_ids] - logits[rows_range, b_ids]).cpu()
            done += len(indices)
            now = time.perf_counter()
            if now - last_print > 60 or number == len(todo):
                remaining = sum(len(batch) for batch in todo[number:])
                rate = done / (now - start_time)
                print(f"  judge: {done:,} questions in {(now - start_time) / 60:.1f} min ({rate:.0f}/s), "
                      f"~{remaining / rate / 60:.0f} min left, GPU peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB",
                      flush=True)
                last_print = now
            if self.checkpoint_path and (now - last_save > 300 or number == len(todo)):
                torch.save({"count": len(rows), "log_odds": log_odds}, self.checkpoint_path)
                last_save = now
        return log_odds
