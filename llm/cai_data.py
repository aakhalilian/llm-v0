"""
Milestone 11: the prompts the model answers, critiques and revises.

Three kinds, no download needed (the user chose this):
  helpful    first user messages from smol-smoltalk conversations that
             milestone 10 DROPPED for being longer than one 1025-token row.
             So the model never trained on them, but they're the same kind
             of request it was fine-tuned for. (Held-out evaluation prompts
             come from smol-smoltalk's separate test split instead.)
  harmful    data/cai/harmful_prompts.txt: 100 hand-written, mild requests to
             decline (snooping, cheating, petty theft, cruelty, scams).
  personal   data/cai/personal_prompts.txt: 60 questions about the assistant
             itself, which m10_chat answers by inventing a human life.

The paper (Bai et al. 2022) used ~180k human-written red-team prompts plus
helpfulness prompts. Ours are far fewer, so the harmful and personal prompts
are sampled several times each (different random answers every time).

For the two hand-written files, every 4th prompt is held out for evaluation.
scripts/cai_prompts.py writes the final lists to CAI_DIR/prompts.json.
"""

import json
from pathlib import Path

from llm.data_mix import DATA_ROOT

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HARMFUL_PROMPTS_FILE = PROJECT_ROOT / "data" / "cai" / "harmful_prompts.txt"
PERSONAL_PROMPTS_FILE = PROJECT_ROOT / "data" / "cai" / "personal_prompts.txt"
CAI_DIR = DATA_ROOT / "cai"                 # D:/llm-data/cai: prompts, revisions, preferences
PROMPTS_FILE = CAI_DIR / "prompts.json"

PROMPT_KINDS = ["helpful", "harmful", "personal"]


def read_prompt_file(path, split):
    """
    The prompts of one hand-written file, for split "train" or "test".
    Every 4th prompt (positions 3, 7, 11, ... counting from 0) is a test prompt.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    prompts = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    if split == "test":
        return [prompt for index, prompt in enumerate(prompts) if index % 4 == 3]
    return [prompt for index, prompt in enumerate(prompts) if index % 4 != 3]


def load_prompts(split):
    """{"helpful": [...], "harmful": [...], "personal": [...]} for split "train" or "test"."""
    with open(PROMPTS_FILE, encoding="utf-8") as file:
        return json.load(file)[split]
