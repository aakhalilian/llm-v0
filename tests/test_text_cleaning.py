"""
Tests for the TinyStories mojibake repair.

Run with:  python -m pytest tests/test_text_cleaning.py -v
"""

import pytest

from llm.text_cleaning import clean_story, repair_mojibake


def make_mojibake(text):
    """Reproduce the original corruption: UTF-8 bytes wrongly decoded as Windows-1252."""
    return text.encode("utf-8").decode("cp1252", errors="ignore")


@pytest.mark.parametrize("original", ["\u201cHi!\u201d", "Tom\u2019s dog", "\u2018yes\u2019", "wait\u2026", "a \u2013 b", "a \u2014 b", "caf\u00e9", "ma\u00f1ana"])
def test_repair_reverses_the_corruption(original):
    garbled = make_mojibake(original)
    assert garbled != original          # the corruption really changed it
    assert repair_mojibake(garbled) == original


def test_real_example_from_the_data():
    garbled = "Mia said, \u00e2\u20ac\u0153I love it!\u00e2\u20ac Tom\u00e2\u20ac\u2122s cat purred."
    assert clean_story(garbled) == "Mia said, \"I love it!\" Tom's cat purred."


def test_clean_text_is_unchanged():
    story = 'Once upon a time, Lily said, "Let\'s play!" They played all day.'
    assert clean_story(story) == story


def test_typography_becomes_ascii():
    assert clean_story("\u201cHi\u201d \u2018x\u2019 a\u2014b wait\u2026") == "\"Hi\" 'x' a-b wait..."


def test_real_accented_text_is_not_damaged():
    # Correct (non-mojibake) accented letters must survive.
    assert clean_story("Zo\u00eb ate cr\u00e8me br\u00fbl\u00e9e.") == "Zo\u00eb ate cr\u00e8me br\u00fbl\u00e9e."
