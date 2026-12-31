"""
Milestone 12: generated arithmetic problems and the script that checks answers.

This is the "verifiable reward" of DeepSeek-R1's RL stage: the answer is
right or wrong, and a few lines of code can tell which. No judge model, so
nothing to fool (compare milestone 11, where the judge mostly liked short
answers).

PROBLEMS come in difficulty levels, so we can see where RL helps:
    1  one digit + one digit             7 + 5
    2  two digits + two digits           47 + 38
    3  two digits - two digits           83 - 29      (never negative)
    4  three digits + three digits       472 + 389
    5  one digit x two digits            7 x 46
    6  two digits x two digits           23 x 47
Each problem is phrased with one of a few templates ("What is 47 + 38?",
"Calculate 47 + 38.", ...), as a user message for the chat template.

THE REWARD is 1.0 if the LAST number in the reply equals the answer, else 0.
"Last number" lets the model explain or show steps first ("47 + 38: 40 + 30
= 70, 7 + 8 = 15, so 85") and still be graded on its conclusion. A reply
that lists several candidates is graded on the last one, so hedging with
many numbers doesn't pay.
"""

import random
import re
from dataclasses import dataclass

LEVELS = {
    1: ("one digit + one digit", "+", (0, 9), (0, 9)),
    2: ("two digits + two digits", "+", (10, 99), (10, 99)),
    3: ("two digits - two digits", "-", (10, 99), (10, 99)),
    4: ("three digits + three digits", "+", (100, 999), (100, 999)),
    5: ("one digit x two digits", "x", (2, 9), (10, 99)),
    6: ("two digits x two digits", "x", (10, 99), (10, 99)),
}

TEMPLATES = [
    "What is {a} {op} {b}?",
    "Calculate {a} {op} {b}.",
    "What's {a} {op} {b}?",
    "Compute {a} {op} {b}.",
    "{a} {op} {b} = ?",
]

NUMBER_PATTERN = re.compile(r"-?\d[\d,]*")


@dataclass(frozen=True)
class Problem:
    level: int
    a: int
    b: int
    op: str
    text: str

    @property
    def answer(self):
        if self.op == "+":
            return self.a + self.b
        if self.op == "-":
            return self.a - self.b
        return self.a * self.b


def make_problem(level, rng):
    """One random problem of the given level. rng: a random.Random."""
    _, op, (a_low, a_high), (b_low, b_high) = LEVELS[level]
    a = rng.randint(a_low, a_high)
    b = rng.randint(b_low, b_high)
    if op == "-" and b > a:
        a, b = b, a                       # keep answers non-negative
    template = rng.choice(TEMPLATES)
    return Problem(level, a, b, op, template.format(a=a, op=op, b=b))


def make_problems(levels, count_per_level, seed):
    rng = random.Random(seed)
    return [make_problem(level, rng) for level in levels for _ in range(count_per_level)]


def last_number(text):
    """The last integer in text (commas allowed: "1,234"), or None."""
    matches = NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    try:
        return int(matches[-1].replace(",", "").rstrip(","))
    except ValueError:
        return None


def reward(problem, reply):
    """1.0 if the reply's last number is the right answer, else 0.0."""
    return 1.0 if last_number(reply) == problem.answer else 0.0
