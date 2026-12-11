"""Hybrid search: run keyword and vector search, then merge with Reciprocal Rank Fusion.

BM25 scores (0 to ~40) and cosine similarities (-1 to 1) are on different scales, so adding
them is meaningless. RRF ignores the scores and uses only each document's *rank* in each list:

    RRF(d) = sum over lists of 1 / (k + rank(d))

A document ranked near the top by either method gets a high fused score; one ranked well by
both gets the highest. k=60 is the value from the original paper (Cormack et al., 2009) and the
default in Azure AI Search's hybrid mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .data import Doc
from .dense import VectorIndex


def ranking(scores: np.ndarray, only_positive: bool = False) -> list[int]:
    """Document indices from best to worst. Ties keep dataset order (a stable sort)."""
    order = np.argsort(-scores, kind="stable")
    if only_positive:
        order = order[scores[order] > 0]
    return order.tolist()


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[int]:
    weights = weights or [1.0] * len(rankings)
    fused: dict[int, float] = {}
    for w, r in zip(weights, rankings):
        for rank, idx in enumerate(r, start=1):
            fused[idx] = fused.get(idx, 0.0) + w / (k + rank)
    # sort by fused score, then by index so the result is deterministic
    return [i for i, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]


@dataclass
class Hit:
    doc: Doc
    rank: int


class SearchEngine:
    METHODS = ("keyword", "vector", "hybrid")

    def __init__(self, docs: list[Doc], vectors: VectorIndex | None = None, rrf_k: int = 60):
        self.docs = docs
        texts = [d.text for d in docs]
        self.bm25 = BM25(texts)
        self.vectors = vectors or VectorIndex.lsa(texts)
        self.rrf_k = rrf_k

    def rank(self, query: str, method: str = "hybrid") -> list[int]:
        """Indices into self.docs, best first."""
        if method == "keyword":
            # documents with no matching term are not results at all
            return ranking(self.bm25.scores(query), only_positive=True)
        if method == "vector":
            return ranking(self.vectors.scores(query))
        if method == "hybrid":
            return rrf([self.rank(query, "keyword"), self.rank(query, "vector")], k=self.rrf_k)
        raise ValueError(f"method must be one of {self.METHODS}")

    def search(self, query: str, method: str = "hybrid", top_k: int = 5) -> list[Hit]:
        return [Hit(self.docs[i], r) for r, i in enumerate(self.rank(query, method)[:top_k], start=1)]


def e5_index(docs: list[Doc], live: bool = False, variant: str = "all_fields") -> VectorIndex:
    """Vector index from the committed E5 embeddings.

    live=False: queries must be in the cache (evaluation, CI: no model download).
    live=True: any query is embedded on the fly with the downloaded model (the demo app).
    """
    from .embed import E5Embedder, load_cache

    cache = load_cache(variant=variant)
    if cache is None:
        raise FileNotFoundError(f"E5 vectors ({variant}) not in data/embeddings_e5.npz: run  python -m ragsearch.embed")
    doc_ids, doc_vectors, query_vectors = cache
    if list(doc_ids) != [d.id for d in docs]:
        raise ValueError("embedding cache does not match the dataset: rebuild it with python -m ragsearch.embed")
    if not live:
        return VectorIndex.from_cache(doc_vectors, query_vectors)
    model = E5Embedder()

    def embed(texts):
        known = [query_vectors.get(t) for t in texts]
        if all(v is not None for v in known):
            return np.stack(known)
        return model.embed_queries(texts)

    return VectorIndex(doc_vectors, embed)
