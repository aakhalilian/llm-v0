"""
Repairing "mojibake" in TinyStories, and normalizing typography.

What went wrong in the source data: about 6% of stories contain curly quotes
that were saved as UTF-8 bytes, later DECODED as Windows-1252 (the old Western
Windows encoding), and saved again. Each UTF-8 byte became its own character:

    “  =  bytes E2 80 9C  --read as cp1252-->  â  €  œ      ("â€œ")
    ’  =  bytes E2 80 99  --read as cp1252-->  â  €  ™      ("â€™")
    ”  =  bytes E2 80 9D  --read as cp1252-->  â  €  (9D is undefined in cp1252,
                                                        so the third byte was LOST)

Most sequences can be reversed exactly: encode the garbled characters back to
cp1252 bytes, then decode those bytes as UTF-8. The closing quote can't (its
third byte is gone), but a bare "â€" in this data is always a closing quote:
the survey found 270,752 bare "â€" against 270,580 opening "â€œ".

After repairing, we also NORMALIZE typography to plain ASCII:
    “ ” -> "      ‘ ’ -> '      … -> ...      – — -> -
94% of the stories already use straight quotes. Mapping everything to one
style means the tokenizer doesn't spend vocabulary on two spellings of the
same quote mark, and the model never has to guess which style a story uses.

Measured on the full training split (survey in docs/04, section 7).
"""

import regex

# Exact reversals, longest first (so "â€œ" is handled before the bare "â€").
# Each entry: garbled text -> what it originally was.
MOJIBAKE_REPAIRS = [
    ("\u00e2\u20ac\u0153", "\u201c"),   # â€œ -> “  left double quote
    ("\u00e2\u20ac\u2122", "\u2019"),   # â€™ -> ’  right single quote / apostrophe
    ("\u00e2\u20ac\u02dc", "\u2018"),   # â€˜ -> ‘  left single quote
    ("\u00e2\u20ac\u201c", "\u2013"),   # â€“ -> –  en dash
    ("\u00e2\u20ac\u201d", "\u2014"),   # â€” -> —  em dash
    ("\u00e2\u20ac\u00a6", "\u2026"),   # â€¦ -> …  ellipsis
    ("\u00e2\u20ac\u2039", "\u200b"),   # â€‹ -> zero-width space
    ("\u00e2\u20ac\u0160", "\u200a"),   # â€Š -> hair space
    ("\u00e2\u20ac", "\u201d"),         # â€  -> ”  right double quote (third byte was lost)
]

# Two-character mojibake of accented Latin letters, e.g. "Ã©" -> "é", "Â´" -> "´".
# A lead character Â or Ã followed by one character from cp1252's upper half.
LATIN_MOJIBAKE = regex.compile(r"[\u00c2\u00c3][\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013\u2014\u2018-\u201e\u2020-\u2022\u2026\u2030\u2039\u203a\u20ac\u2122]")

# Typography -> plain ASCII, applied after the repair.
TYPOGRAPHY_TO_ASCII = [
    ("\u201c", '"'), ("\u201d", '"'),   # “ ”
    ("\u2018", "'"), ("\u2019", "'"),   # ‘ ’
    ("\u2026", "..."),                  # …
    ("\u2013", "-"), ("\u2014", "-"),   # – —
    ("\u00a0", " "),                    # non-breaking space
    ("\u200b", ""), ("\u200a", ""),     # zero-width / hair space
    ("\u00ad", ""),                     # soft hyphen (invisible)
]


def _reverse_latin_mojibake(match):
    garbled = match.group(0)
    try:
        return garbled.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return garbled  # not actually mojibake; leave it alone


def repair_mojibake(text):
    for garbled, original in MOJIBAKE_REPAIRS:
        text = text.replace(garbled, original)
    return LATIN_MOJIBAKE.sub(_reverse_latin_mojibake, text)


def normalize_typography(text):
    for fancy, plain in TYPOGRAPHY_TO_ASCII:
        text = text.replace(fancy, plain)
    return text


def clean_story(text):
    """Repair mojibake, then normalize quotes/dashes/spaces to ASCII."""
    return normalize_typography(repair_mojibake(text))
