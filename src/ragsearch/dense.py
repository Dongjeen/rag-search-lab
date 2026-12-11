"""Vector (embedding) search.

Each document and query becomes a vector; relevance is the cosine similarity between them.

Two embedders share one interface:
- LSAEmbedder (default, offline): TF-IDF over character 2-4-grams, compressed with truncated SVD
  (latent semantic analysis). Words that appear in similar documents end up near each other, so
  it can match related wording that shares no exact term. It needs no download and no key.
- Precomputed vectors (e.g. Azure OpenAI embeddings) loaded from data/embeddings_*.npz, so the
  results stay reproducible without calling the API again. See embed_azure.py.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import normalize


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


class LSAEmbedder:
    def __init__(self, texts: list[str], dim: int = 128, seed: int = 0):
        self.tfidf = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), preprocessor=normalize, sublinear_tf=True, min_df=1
        )
        x = self.tfidf.fit_transform(texts)
        dim = min(dim, x.shape[1] - 1, x.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)
        self.doc_vectors = _unit(self.svd.fit_transform(x))

    def embed(self, texts: list[str]) -> np.ndarray:
        return _unit(self.svd.transform(self.tfidf.transform(texts)))


class VectorIndex:
    """Cosine-similarity search over fixed document vectors."""

    def __init__(self, doc_vectors: np.ndarray, embed_query):
        self.doc_vectors = _unit(doc_vectors)
        self.embed_query = embed_query

    def scores(self, query: str) -> np.ndarray:
        q = self.embed_query([query])[0]
        return self.doc_vectors @ q

    @classmethod
    def lsa(cls, texts: list[str], dim: int = 128) -> VectorIndex:
        emb = LSAEmbedder(texts, dim=dim)
        return cls(emb.doc_vectors, emb.embed)

    @classmethod
    def from_cache(cls, doc_vectors: np.ndarray, query_vectors: dict[str, np.ndarray]) -> VectorIndex:
        """Vectors computed earlier for a fixed list of queries (no API call at search time)."""

        def lookup(texts):
            missing = [t for t in texts if t not in query_vectors]
            if missing:
                raise KeyError(f"no cached embedding for query: {missing[0]!r}")
            return np.stack([query_vectors[t] for t in texts])

        return cls(doc_vectors, lookup)
