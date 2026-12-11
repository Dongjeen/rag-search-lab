"""Measure retrieval quality on the hand-labelled query set.

Recall@5  share of the relevant places that appear in the top 5. When a query has more than
          5 relevant places, the best possible top 5 counts as 1.0 (denominator capped at 5).
MRR       1 / rank of the first relevant result, averaged over queries. 1.0 means the first
          result is always right; 0.5 means it is typically second.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR, Doc
from .search import SearchEngine

QUERIES_PATH = DATA_DIR / "queries.csv"
QUERY_TYPES = ("name", "described", "paraphrase")


@dataclass(frozen=True)
class Query:
    qid: str
    type: str
    text: str
    relevant: frozenset[int]  # dataset row ids (연번)


def load_queries(path: Path = QUERIES_PATH) -> list[Query]:
    df = pd.read_csv(path, encoding="utf-8")
    return [Query(r.qid, r.type, r.query, frozenset(int(x) for x in str(r.relevant).split())) for r in df.itertuples()]


def recall_at_k(ranked_ids: list[int], relevant: frozenset[int], k: int = 5) -> float:
    found = len(set(ranked_ids[:k]) & relevant)
    return found / min(len(relevant), k)


def reciprocal_rank(ranked_ids: list[int], relevant: frozenset[int], max_rank: int = 10) -> float:
    for rank, doc_id in enumerate(ranked_ids[:max_rank], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def rankers(engine: SearchEngine, methods=SearchEngine.METHODS) -> dict[str, Callable[[str], list[int]]]:
    """{method name: function(query) -> ranked dataset ids} for one engine."""
    ids = [d.id for d in engine.docs]
    return {m: (lambda text, m=m: [ids[i] for i in engine.rank(text, m)]) for m in methods}


def evaluate(systems: dict[str, Callable[[str], list[int]]], queries: list[Query], k: int = 5) -> pd.DataFrame:
    """One row per (query, system) with recall@k, reciprocal rank and the top-k ids."""
    rows = []
    for q in queries:
        for m, rank in systems.items():
            ranked = rank(q.text)
            rows.append(
                {
                    "qid": q.qid,
                    "type": q.type,
                    "query": q.text,
                    "method": m,
                    "recall": recall_at_k(ranked, q.relevant, k),
                    "rr": reciprocal_rank(ranked, q.relevant),
                    "top": ranked[:k],
                }
            )
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """Mean recall@5 and MRR per method, overall and per query type."""
    overall = results.groupby("method", sort=False)[["recall", "rr"]].mean().assign(type="all")
    by_type = results.groupby(["type", "method"], sort=False)[["recall", "rr"]].mean().reset_index("type")
    out = pd.concat([overall, by_type]).reset_index()
    return out.rename(columns={"rr": "mrr"})[["type", "method", "recall", "mrr"]]


def names(docs: list[Doc], ids) -> list[str]:
    by_id = {d.id: d.name for d in docs}
    return [by_id[i] for i in ids]


def misses(results: pd.DataFrame, k: int = 5) -> dict[str, int]:
    """Number of queries whose first correct place is not in the top k, per method."""
    return {m: int((g["rr"] < 1 / k).sum()) for m, g in results.groupby("method", sort=False)}


def paired_bootstrap(results: pd.DataFrame, a: str, b: str, n: int = 10_000, seed: int = 0) -> dict:
    """Mean difference in reciprocal rank (a - b) over the same queries, with a 95% interval.

    Resamples queries with replacement. If the interval contains 0, the query set is too small
    to say that one method is better on average.
    """
    p = results.pivot(index="qid", columns="method", values="rr")
    d = (p[a] - p[b]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "mean_diff": round(float(d.mean()), 3),
        "ci95": [round(float(lo), 3), round(float(hi), 3)],
        "a_better": int((d > 0).sum()),
        "b_better": int((d < 0).sum()),
    }
