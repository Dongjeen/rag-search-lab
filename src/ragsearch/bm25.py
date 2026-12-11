"""BM25 keyword search, written out in full.

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

- tf saturates: the 10th mention of a word adds far less than the 1st (k1 controls how fast).
- Long documents are penalised, because they mention everything a little (b controls how much).
- Rare words count more than common ones (idf).
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .text import tokenize


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75, idf: str = "lucene", epsilon: float = 0.25):
        """idf="lucene" (default) is always positive.

        idf="okapi" reproduces the classic formula used by the rank_bm25 package, including its
        trick of replacing negative idf (words in more than half the documents) with
        epsilon * mean idf. It exists so the tests can check this code against that package.
        """
        self.k1, self.b = k1, b
        self.docs = [tokenize(t) for t in texts]
        self.tf = [Counter(d) for d in self.docs]
        self.doc_len = np.array([len(d) for d in self.docs], dtype=float)
        self.avgdl = float(self.doc_len.mean())
        n_docs = len(self.docs)

        df = Counter(term for d in self.tf for term in d)
        if idf == "lucene":
            self.idf = {t: math.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        elif idf == "okapi":
            raw = {t: math.log(n_docs - n + 0.5) - math.log(n + 0.5) for t, n in df.items()}
            floor = epsilon * (sum(raw.values()) / len(raw))
            self.idf = {t: (v if v >= 0 else floor) for t, v in raw.items()}
        else:
            raise ValueError(f"unknown idf variant: {idf}")

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for the query (0 when no term matches)."""
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for term in tokenize(query):  # a repeated query term counts again, as in rank_bm25
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.tf], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out
