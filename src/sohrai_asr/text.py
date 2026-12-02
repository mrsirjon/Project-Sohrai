"""Text handling for Santali (Ol Chiki) transcripts.

Three scoring views are used everywhere, so every number in results/ is comparable:
  raw               NFC + whitespace collapsed
  norm              raw + zero-width chars removed, punctuation -> space, ASCII lower-cased
  norm+spelling-v1  norm + 12 word-level spelling rules (common Ol Chiki variants in IndicVoices)
"""
from __future__ import annotations

import unicodedata

SPELLING_V1_VERSION = "spelling-v1-2cae0b331e"

# (variant, canonical): applied word by word, never inside a word.
SPELLING_V1: list[tuple[str, str]] = [
    ("ᱟᱰᱤ", "ᱟᱹᱰᱤ"), ("ᱡᱟᱸᱦᱟ", "ᱡᱟᱦᱟᱸ"), ("ᱛᱟᱸᱦᱮᱱᱟ", "ᱛᱟᱦᱮᱱᱟ"), ("ᱠᱟᱢᱤ", "ᱠᱟᱹᱢᱤ"),
    ("ᱡᱟᱸᱦᱟᱭ", "ᱡᱟᱦᱟᱭ"), ("ᱡᱟᱦᱟ", "ᱡᱟᱦᱟᱸ"), ("ᱵᱷᱟᱹᱜᱮ", "ᱵᱷᱟᱜᱮ"), ("ᱥᱮᱹᱨᱮᱹᱧ", "ᱥᱮᱨᱮᱧ"),
    ("ᱠᱟᱴᱤᱡ", "ᱠᱟᱹᱴᱤᱡ"), ("ᱛᱟᱦᱮᱫ", "ᱛᱟᱦᱮᱸᱫ"), ("ᱠᱚᱸᱦᱚ", "ᱠᱚᱦᱚᱸ"), ("ᱱᱤᱭᱟ", "ᱱᱤᱭᱟᱹ"),
]
SPELLING = {unicodedata.normalize("NFC", a): unicodedata.normalize("NFC", b) for a, b in SPELLING_V1}

ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿"))
OL_CHIKI = ("᱐", "᱿")  # Unicode block U+1C50–U+1C7F


def norm_space(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(t)).split())


def norm_strict(t: str) -> str:
    t = norm_space(t).translate(ZERO_WIDTH)
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    return " ".join("".join(c.lower() if c.isascii() else c for c in t).split())


def norm_spelling(t: str) -> str:
    return " ".join(SPELLING.get(w, w) for w in norm_strict(t).split())


VIEWS = {"raw": norm_space, "norm": norm_strict, "norm+spelling-v1": norm_spelling}


def clean_training_text(t: str) -> str:
    """Normalisation applied to extra training corpora (Rasa) before the leak check."""
    t = unicodedata.normalize("NFC", str(t)).translate(ZERO_WIDTH)
    t = "".join(" " if unicodedata.category(c).startswith("P") else c for c in t)
    return " ".join(SPELLING.get(w, w) for w in t.split())


def olchiki_share(t: str) -> float:
    """Share of letters/marks that are Ol Chiki. Used to drop transcripts in other scripts."""
    letters = [c for c in t if c.isalpha() or unicodedata.category(c).startswith("M")]
    if not letters:
        return 0.0
    return sum(OL_CHIKI[0] <= c <= OL_CHIKI[1] for c in letters) / len(letters)


def ngrams(words: list[str], n: int = 6) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
