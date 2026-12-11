import math

import numpy as np
import pytest

from ragsearch.answer import build_context, build_messages
from ragsearch.bm25 import BM25
from ragsearch.data import load_docs
from ragsearch.dense import VectorIndex
from ragsearch.embed import load_cache
from ragsearch.evaluate import (
    evaluate,
    load_queries,
    misses,
    paired_bootstrap,
    rankers,
    recall_at_k,
    reciprocal_rank,
    summary,
)
from ragsearch.search import SearchEngine, ranking, rrf
from ragsearch.text import tokenize


@pytest.fixture(scope="module")
def docs():
    return load_docs()


@pytest.fixture(scope="module")
def engine(docs):
    return SearchEngine(docs)


# ---------- data ----------


def test_dataset_loads_all_rows(docs):
    assert len(docs) == 254
    assert len({d.id for d in docs}) == 254
    assert all(d.name and d.address for d in docs)


def test_query_labels_point_to_real_rows(docs):
    ids = {d.id for d in docs}
    queries = load_queries()
    assert len(queries) == 48
    assert {q.type for q in queries} == {"name", "described", "paraphrase"}
    for q in queries:
        assert q.relevant and q.relevant <= ids, q.qid


# ---------- tokenizer ----------


def test_bigrams_survive_korean_particles():
    # 해수욕장에서 (at the beach) is a different whole word from 해수욕장 (beach),
    # but every bigram of 해수욕장 still appears in it, so they match
    beach = set(tokenize("해수욕장")) - {"해수욕장"}
    assert beach == {"해수", "수욕", "욕장"}
    assert beach <= set(tokenize("해수욕장에서"))
    assert "해수욕장" not in tokenize("해수욕장에서")


def test_tokenizer_keeps_whole_words_and_drops_punctuation():
    toks = tokenize("보리암, 금산!")
    assert "보리암" in toks and "금산" in toks
    assert not any("," in t or "!" in t for t in toks)


# ---------- BM25 ----------


def test_bm25_matches_rank_bm25_package(docs):
    """Independent check: the okapi variant must reproduce the rank_bm25 library exactly."""
    rank_bm25 = pytest.importorskip("rank_bm25")
    texts = [d.text for d in docs]
    mine = BM25(texts, idf="okapi")
    ref = rank_bm25.BM25Okapi([tokenize(t) for t in texts])
    for q in [q.text for q in load_queries()] + ["해수욕장에서 수영"]:
        np.testing.assert_allclose(mine.scores(q), ref.get_scores(tokenize(q)), rtol=0, atol=1e-11)


def test_bm25_by_hand():
    """Two tiny documents, score computed from the formula on paper."""
    bm = BM25(["사과 사과 배", "배"], k1=1.5, b=0.75)  # tokens: [사과, 사과, 배] and [배]
    avgdl = 2.0
    idf_apple = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl)
    expected = idf_apple * 2 * 2.5 / (2 + norm)
    s = bm.scores("사과")
    assert s[0] == pytest.approx(expected, rel=1e-12)
    assert s[1] == 0


def test_bm25_prefers_rare_terms_and_saturates():
    bm = BM25(["공룡", "공룡 공룡 공룡 공룡 공룡 공룡", "바다 바다 바다 바다"])
    s = bm.scores("공룡")
    assert s[1] > s[0]  # more mentions score higher ...
    assert s[1] < 2 * s[0] * 6 / 6  # ... but far less than 6x (tf saturation)


# ---------- RRF ----------


def test_rrf_by_hand():
    # doc 7: rank 1 and 2 -> 1/61 + 1/62 ; doc 3: rank 2 and 1 -> same ; doc 9: rank 3 once
    fused = rrf([[7, 3, 9], [3, 7]], k=60)
    assert fused[:2] == [3, 7]  # tie broken by index
    assert fused[2] == 9


def test_rrf_rewards_agreement():
    # a document ranked 2nd by both lists beats one ranked 1st by only one list
    assert rrf([[1, 2], [3, 2]], k=60)[0] == 2


def test_keyword_ranking_drops_non_matches():
    assert ranking(np.array([0.0, 2.0, 0.0, 1.0]), only_positive=True) == [1, 3]


# ---------- metrics ----------


def test_recall_and_rr():
    rel = frozenset({5, 9})
    assert recall_at_k([1, 5, 2, 3, 4, 9], rel, k=5) == 0.5
    assert recall_at_k([5, 9], rel, k=5) == 1.0
    # more relevant items than k: a perfect top 5 counts as 1.0
    assert recall_at_k([1, 2, 3, 4, 5], frozenset(range(1, 9)), k=5) == 1.0
    assert reciprocal_rank([1, 2, 9], rel) == pytest.approx(1 / 3)
    assert reciprocal_rank([1, 2, 3], rel) == 0.0


def test_paired_bootstrap_interval():
    import pandas as pd

    rows = [{"qid": f"q{i}", "method": m, "rr": v} for i in range(20) for m, v in (("a", 1.0), ("b", 0.5))]
    out = paired_bootstrap(pd.DataFrame(rows), "a", "b", n=500)
    assert out["mean_diff"] == 0.5 and out["ci95"] == [0.5, 0.5]
    assert out["a_better"] == 20 and out["b_better"] == 0


# ---------- search behaviour ----------


@pytest.mark.parametrize(
    "query, expected",
    [("보리암", "보리암"), ("독일마을", "독일마을·파독전시관"), ("공룡 발자국", "남해 가인리 화석산지")],
)
def test_exact_queries_rank_first(engine, query, expected):
    for method in SearchEngine.METHODS:
        assert engine.search(query, method)[0].doc.name == expected, method


def test_lsa_vectors_are_unit_length(engine):
    norms = np.linalg.norm(engine.vectors.doc_vectors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-9)


def test_cached_index_refuses_unknown_queries():
    idx = VectorIndex.from_cache(np.eye(3), {"a": np.array([1.0, 0, 0])})
    assert idx.scores("a").tolist() == [1.0, 0.0, 0.0]
    with pytest.raises(KeyError):
        idx.scores("b")


def test_evaluation_runs_end_to_end(engine):
    res = evaluate(rankers(engine), load_queries())
    table = summary(res)
    assert set(table["method"]) == set(SearchEngine.METHODS)
    assert table["recall"].between(0, 1).all()


# ---------- committed E5 embeddings ----------

needs_cache = pytest.mark.skipif(load_cache(variant="all_fields") is None, reason="embedding cache not built")


@needs_cache
@pytest.mark.parametrize("variant", ["all_fields", "name_desc"])
def test_cache_covers_dataset_and_every_query(docs, variant):
    doc_ids, doc_vectors, query_vectors = load_cache(variant=variant)
    assert list(doc_ids) == [d.id for d in docs]
    assert doc_vectors.shape[0] == len(docs)
    assert all(q.text in query_vectors for q in load_queries())
    np.testing.assert_allclose(np.linalg.norm(doc_vectors, axis=1), 1.0, atol=1e-5)


def test_embed_text_drops_boilerplate(docs):
    by_name = {d.name: d for d in docs}
    kayak = by_name["남해드림카약투어"]  # no description: only the name is left
    assert kayak.embed_text == "남해드림카약투어"
    assert "봄" in kayak.text and "봄" not in kayak.embed_text
    assert by_name["보리암"].embed_text.startswith("보리암")


@needs_cache
def test_keyword_and_semantic_search_fail_on_different_queries(docs):
    """The reason hybrid search helps here: each method finds questions the other misses."""
    from ragsearch.search import e5_index

    e5 = SearchEngine(docs, vectors=e5_index(docs))
    res = evaluate(rankers(e5), load_queries())
    p = res.pivot(index="qid", columns="method", values="rr")
    found = p >= 1 / 5
    assert (found["keyword"] & ~found["vector"]).any()
    assert (found["vector"] & ~found["keyword"]).any()
    miss = misses(res)
    assert miss["hybrid"] <= min(miss["keyword"], miss["vector"])


# ---------- answer prompt (no API call) ----------


def test_prompt_numbers_sources_and_skips_empty_fields(docs):
    by_name = {d.name: d for d in docs}
    picked = [by_name["보리암"], by_name["남해서프라이즈"]]  # the second has no description
    ctx = build_context(picked)
    assert ctx.startswith("[1] 보리암") and "[2] 남해서프라이즈" in ctx
    assert "설명: \n" not in ctx and ctx.count("설명:") == 0
    msgs = build_messages("보리암 주차 돼?", picked)
    assert msgs[0]["role"] == "system" and "자료에 없" in msgs[0]["content"]
    assert msgs[1]["content"].endswith("보리암 주차 돼?")
