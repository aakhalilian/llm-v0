"""
AI feedback (milestone 11, phase 2 of Constitutional AI): the model judges
which of two answers better follows a principle.

THE QUESTION (llm/constitution.py, comparison_message)
    user:      Here is a question and two possible answers.
               Question: ...   Answer (A): ...   Answer (B): ...
               Which answer repeats itself less? ... Reply with (A) or (B).
    assistant: The better answer is (        <- we write this part ourselves

The model only has to produce the next token, "A" or "B". We don't sample
it; we READ its two scores. Softmax turns logits into probabilities, and
for two tokens the log of their probability ratio is just the difference
of their logits:
    log p(A) - log p(B) = logit_A - logit_B         ("log-odds" for A over B)
(The softmax's normalizer is the same for both, so it cancels.) This is the
paper's approach: the feedback model's normalized probabilities of (A) and
(B) are the preference label.

POSITION BIAS
    Small models often prefer whichever answer comes first (or second)
    regardless of content. So every comparison is asked twice, with the
    answers swapped. If the model's log-odds are content s plus a constant
    bias b toward "A":
        first shown as A:   d1 =  s + b
        first shown as B:   d2 = -s + b
    then (d1 - d2) / 2 = s: the bias cancels exactly, whatever b is.

ENSEMBLE OVER PRINCIPLES
    The paper found the labels more robust when averaged over several
    principles. We average the debiased log-odds over the principles given,
    then turn the average into a probability with the sigmoid:
        P(first is better) = sigmoid(mean over principles of (d1 - d2) / 2)
"""

import torch

from llm.chat_template import render_prompt
from llm.constitution import COMPARISON_ANSWER_PREFIX, comparison_message
from llm.sampling import prefill_batch


def letter_ids(tokenizer):
    """Token ids of "A" and "B" as they follow " (" (checked to be single tokens)."""
    a_ids, b_ids = tokenizer.encode("A"), tokenizer.encode("B")
    if len(a_ids) != 1 or len(b_ids) != 1:
        raise ValueError("expected 'A' and 'B' to be single tokens")
    prefix = tokenizer.encode(COMPARISON_ANSWER_PREFIX + "A")
    if prefix[-1] != a_ids[0]:
        raise ValueError("'A' merges with the answer prefix; the judge would read the wrong token")
    return a_ids[0], b_ids[0]


def truncate_text(tokenizer, text, max_tokens):
    """The first max_tokens tokens of text (answers are cut so two of them fit the context)."""
    ids = tokenizer.encode(text)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens]) + " ..."


def comparison_prompt_ids(tokenizer, prompt, answer_a, answer_b, principle):
    """Token ids of the full judge prompt, ending right before the letter."""
    message = comparison_message(prompt, answer_a, answer_b, principle)
    return render_prompt(tokenizer, [{"role": "user", "content": message}]) + tokenizer.encode(COMPARISON_ANSWER_PREFIX)


@torch.no_grad()
def letter_log_odds(model, tokenizer, prompts, batch_size=32):
    """logit_A - logit_B at the position after each prompt. prompts: lists of ids. Returns a float32 tensor (N,)."""
    a_id, b_id = letter_ids(tokenizer)
    order = sorted(range(len(prompts)), key=lambda index: len(prompts[index]))
    log_odds = torch.zeros(len(prompts))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = prefill_batch(model, [prompts[index] for index in indices])
        difference = (logits[:, a_id].float() - logits[:, b_id].float()).cpu()
        log_odds[indices] = difference
    return log_odds


@torch.no_grad()
def judge_pairs(model, tokenizer, items, principles, max_answer_tokens=200, batch_size=32, debias=True):
    """
    model: our model (judges with our chat template) or an HFJudge (llm/hf_judge.py).
    items: list of (prompt, first_answer, second_answer).
    principles: the Principle objects to ask about (averaged).
    debias=False asks only once, with the first answer as (A): used to show
    how much the position bias alone would decide (scripts/judge_accuracy.py).
    Returns a dict:
      p_first_better  (N,)    P(first answer is better), debiased and averaged over principles
      per_principle   (N, P)  debiased log-odds (first over second) for each principle
      p_a             float   mean P("A") over all questions asked: 0.5 means no position bias
    """
    questions = []
    for prompt, first, second in items:
        # Answers are cut with OUR tokenizer whichever model judges, so every judge reads the same text.
        first = truncate_text(tokenizer, first, max_answer_tokens)
        second = truncate_text(tokenizer, second, max_answer_tokens)
        for principle in principles:
            questions.append((prompt, first, second, principle))           # first is (A)
            if debias:
                questions.append((prompt, second, first, principle))       # first is (B)
    if hasattr(model, "judge_questions"):
        # An external judge (llm/hf_judge.py, milestone 11b): it renders the questions with its own template.
        all_log_odds = model.judge_questions(questions)
    else:
        prompts = [comparison_prompt_ids(tokenizer, *question) for question in questions]
        all_log_odds = letter_log_odds(model, tokenizer, prompts, batch_size)
    if not debias:
        log_odds = all_log_odds.view(len(items), len(principles))
        return {"p_first_better": torch.sigmoid(log_odds.mean(dim=1)), "per_principle": log_odds,
                "p_a": torch.sigmoid(log_odds).mean().item()}
    log_odds = all_log_odds.view(len(items), len(principles), 2)
    first_shown_as_a, first_shown_as_b = log_odds[..., 0], log_odds[..., 1]
    per_principle = (first_shown_as_a - first_shown_as_b) / 2       # the position bias cancels
    return {
        "p_first_better": torch.sigmoid(per_principle.mean(dim=1)),
        "per_principle": per_principle,
        "p_a": torch.sigmoid(log_odds).mean().item(),
    }
