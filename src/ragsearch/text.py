"""Korean-friendly tokenisation without a morphological analyser.

Korean glues particles onto words: 해수욕장은, 해수욕장에서, 해수욕장이 are all the same place.
Exact word matching misses that, and a full analyser (KoNLPy) needs Java. Overlapping
character bigrams are the standard workaround: 해수욕장에서 -> 해수 수욕 욕장 장에 에서, so the
first three bigrams still match a query for 해수욕장.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN = re.compile(r"[0-9a-z]+|[가-힣]+|[一-鿿]+")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def words(text: str) -> list[str]:
    """Runs of Hangul, Latin/digits or Hanja; punctuation and spaces are separators."""
    return _TOKEN.findall(normalize(text))


def tokenize(text: str) -> list[str]:
    """Whole words plus character bigrams of every word longer than two characters.

    Whole words keep exact matches (a place name) worth more than partial ones;
    bigrams let 해수욕장에서 still match 해수욕장.
    """
    out: list[str] = []
    for w in words(text):
        out.append(w)
        if len(w) > 2:
            out.extend(w[i : i + 2] for i in range(len(w) - 1))
    return out
