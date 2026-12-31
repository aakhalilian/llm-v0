"""
Milestone 8.5: HellaSwag, a yardstick that doesn't depend on the tokenizer.

Validation loss can't compare models with different tokenizers or data: a
32k-vocab model on Wikipedia and a 4k-vocab model on TinyStories measure
different things. HellaSwag (Zellers et al., 2019) asks instead: given the
start of a short everyday scene, which of 4 endings makes sense?

    "A man is sitting on a roof. He..."
      a) is using wrap to wrap a pair of skis.
      b) is ripping level tiles off.            <- correct
      c) is holding a rubik's cube.
      d) starts pulling up roofing on a roof.

How a base model "answers" without being taught to answer: we score each
ending by how likely the model finds it after the context, and pick the most
likely one. No generation, no prompt format, just the language model itself.

Two scores, both standard:
  acc       the ending with the highest TOTAL log-probability. This favours
            short endings (fewer tokens = fewer chances to lose probability).
  acc_norm  the highest AVERAGE log-probability per token, which removes the
            length bias. This is the number usually quoted for small models
            (Karpathy's GPT-2 reproductions use it).

Reference points (validation set, 10,042 questions):
  random guessing                        25%
  GPT-2 small (124M, 2019, ~10B tokens)  ~29.5% acc_norm (Karpathy's measurement)
  GPT-3 small (125M, 300B tokens)        ~33.7% (the GPT-3 paper)

Usage:
    python scripts/hellaswag.py --run m85_general
    python scripts/hellaswag.py --run m85_general --limit 1000   # quicker, noisier
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from llm.data_mix import HELLASWAG_DIR, HELLASWAG_FILE  # noqa: E402
from sample import load_model  # noqa: E402


def load_questions(limit=None):
    import pyarrow.parquet as parquet

    rows = parquet.read_table(HELLASWAG_DIR / HELLASWAG_FILE, columns=["ctx", "endings", "label"]).to_pylist()
    return rows[:limit] if limit else rows


@torch.no_grad()
def score_question(model, tokenizer, context, endings):
    """
    Return (total log-prob, average log-prob per token) for each of the endings.

    The 4 candidates go through the model as one batch: [EOT] + context +
    ending, padded to the same length. Only the ending's tokens are scored;
    the context is the same for all four, so it can't change which one wins.
    """
    context_ids = [tokenizer.eot_id] + tokenizer.encode(context)
    rows = []
    ending_lengths = []
    for ending in endings:
        ending_ids = tokenizer.encode(" " + ending)
        rows.append(context_ids + ending_ids)
        ending_lengths.append(len(ending_ids))
    max_length = min(max(len(row) for row in rows), model.config.context_length)
    rows = [row[-max_length:] for row in rows]   # keep the end if a question is too long

    padded = torch.zeros((len(rows), max_length), dtype=torch.long, device="cuda")
    for index, row in enumerate(rows):
        padded[index, :len(row)] = torch.tensor(row)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, _ = model(padded)
    # Position t predicts token t+1: log-probabilities of the actual next tokens.
    log_probs = F.log_softmax(logits[:, :-1].float(), dim=-1)
    next_token_log_probs = log_probs.gather(-1, padded[:, 1:, None]).squeeze(-1)

    totals, averages = [], []
    for index, row in enumerate(rows):
        ending_end = len(row) - 1                    # last prediction index for this row
        ending_start = ending_end - ending_lengths[index]
        ending_scores = next_token_log_probs[index, ending_start:ending_end]
        totals.append(ending_scores.sum().item())
        averages.append(ending_scores.mean().item())
    return totals, averages


def evaluate(model, tokenizer, questions, show_progress=True):
    correct = 0
    correct_norm = 0
    start = time.perf_counter()
    for number, question in enumerate(questions, start=1):
        totals, averages = score_question(model, tokenizer, question["ctx"], question["endings"])
        label = int(question["label"])
        correct += int(max(range(4), key=lambda i: totals[i]) == label)
        correct_norm += int(max(range(4), key=lambda i: averages[i]) == label)
        if show_progress and number % 2000 == 0:
            print(f"  {number:>6,} questions: acc {correct / number:.2%}, acc_norm {correct_norm / number:.2%} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)
    return correct / len(questions), correct_norm / len(questions)


def main():
    parser = argparse.ArgumentParser(description="HellaSwag accuracy of a checkpoint.")
    parser.add_argument("--run", required=True)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()

    model, tokenizer, step = load_model(args.run)
    questions = load_questions(args.limit)
    print(f"run '{args.run}' at step {step:,}: {len(questions):,} HellaSwag validation questions")
    acc, acc_norm = evaluate(model, tokenizer, questions)
    # Standard error of an accuracy over n questions: sqrt(p(1-p)/n).
    error = (acc_norm * (1 - acc_norm) / len(questions)) ** 0.5
    print(f"\nacc {acc:.2%}   acc_norm {acc_norm:.2%} (± {error:.2%})   [random 25%, GPT-2 small ~29.5% acc_norm]")


if __name__ == "__main__":
    main()
