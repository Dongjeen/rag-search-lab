"""Semantic embeddings from an open multilingual model, run with ONNX Runtime (no PyTorch).

Model: intfloat/multilingual-e5-small (MIT licence, 384-dim, ~100 languages including Korean).
E5 models expect a prefix: "query: " for questions and "passage: " for documents.

Run once to build the cache that the evaluation and the CI use:

    python -m ragsearch.embed          # downloads the model (~470 MB) from Hugging Face

It writes data/embeddings_e5.npz: one vector per place for each way of writing the place as text
(see DOC_VARIANTS), and one vector per evaluation query. Because the
vectors are committed, anyone can reproduce every number without downloading the model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import DATA_DIR, load_docs

MODEL_REPO = "intfloat/multilingual-e5-small"
# The same weights exported to ONNX; used if the original repository has no ONNX file.
ONNX_FALLBACK_REPO = "Xenova/multilingual-e5-small"
CACHE_PATH = DATA_DIR / "embeddings_e5.npz"

# Which text of a place is embedded. all_fields is the default; name_desc is the ablation in the README.
DOC_VARIANTS = {
    "all_fields": lambda d: d.text,  # name, address, category, themes, description
    "name_desc": lambda d: d.embed_text,  # name and description only
}


class E5Embedder:
    """Tokenise -> transformer (ONNX) -> mean of the token vectors -> unit length."""

    def __init__(self, repo: str = MODEL_REPO, max_length: int = 512):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(
            hf_hub_download(repo, "onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def _encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[start : start + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feeds)[0]  # (batch, tokens, dim)
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)  # ignore padding tokens
            out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        return np.vstack(out)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"query: {t}" for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])


def load_cache(path: Path = CACHE_PATH, variant: str = "all_fields"):
    """(doc_ids, doc_vectors, {query text: vector}) or None when the cache (or variant) is missing."""
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    key = f"doc_vectors_{variant}"
    if key not in z.files:
        return None
    queries = {str(q): v for q, v in zip(z["query_texts"], z["query_vectors"])}
    return z["doc_ids"], z[key], queries


def build_cache(path: Path = CACHE_PATH, extra_queries: list[str] | None = None) -> None:
    from .evaluate import load_queries

    docs = load_docs()
    queries = [q.text for q in load_queries()] + list(extra_queries or [])
    queries = list(dict.fromkeys(queries))  # unique, order kept
    model = E5Embedder()
    doc_vectors = {
        f"doc_vectors_{name}": model.embed_passages([to_text(d) for d in docs]).astype(np.float32)
        for name, to_text in DOC_VARIANTS.items()
    }
    query_vectors = model.embed_queries(queries)
    np.savez_compressed(
        path,
        model=MODEL_REPO,
        doc_ids=np.array([d.id for d in docs]),
        query_texts=np.array(queries),
        query_vectors=query_vectors.astype(np.float32),
        **doc_vectors,
    )
    dim = query_vectors.shape[1]
    print(f"wrote {path} ({len(docs)} places x {len(DOC_VARIANTS)} text variants, {len(queries)} queries, dim {dim})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extra", nargs="*", default=[], help="additional queries to embed (e.g. demo examples)")
    build_cache(extra_queries=parser.parse_args().extra)
