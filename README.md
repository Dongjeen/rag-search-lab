# rag-search-lab: keyword, vector and hybrid search, measured

![CI](https://github.com/Dongjeen/rag-search-lab/actions/workflows/ci.yml/badge.svg)

The **retrieval** half of RAG (retrieval-augmented generation), built from scratch and measured instead of assumed. It searches 254 tourist attractions in Namhae-gun, Korea (public data) three ways:

- **Keyword search (BM25):** written by hand, with Korean character bigrams in place of a morphological analyser
- **Vector search:** an open multilingual embedding model (`multilingual-e5-small`), plus an offline LSA baseline
- **Hybrid search:** both lists merged with Reciprocal Rank Fusion (RRF), the method Azure AI Search uses for hybrid queries

Every method is scored on **48 questions whose correct answers I labelled by hand**. An optional Gradio demo shows the three result lists side by side and, with an Azure OpenAI key, writes an answer that cites the places it used.

I built this after the Azure OpenAI and RAG course at Microsoft AI School. In class the search ran inside Azure AI Search. Here I wanted to see what each part does and whether "hybrid is better" holds up on real data.

[한국어 README](README.ko.md)

## Results

| 48 questions | Recall@5 | MRR | Questions with no right answer in the top 5 |
|---|---|---|---|
| Keyword (BM25) | 0.809 | 0.843 | 6 |
| Vector, LSA (offline) | 0.795 | 0.817 | 6 |
| Hybrid, BM25 + LSA | 0.816 | 0.837 | 5 |
| Vector, E5 | 0.804 | 0.826 | 5 |
| **Hybrid, BM25 + E5** | **0.816** | **0.854** | **4** |

*Recall@5: share of the correct places found in the top 5. MRR: 1 / rank of the first correct place, averaged (1.0 = always first).*

![Results by question type](figures/01_by_query_type.png)

What the numbers say:

1. **Keyword search is very hard to beat when the question uses the data's own words.** By name or by description, BM25 finds the answer almost every time.
2. **The hybrid misses the fewest questions (4 of 48), because the two methods fail on different ones.** Only BM25 found *갯벌 체험* (mudflat experience) and *귀양 온 선비들의 문학* (literature of exiled scholars). Only E5 found *양에게 먹이를 주는 체험* (feeding sheep → the sheep farms), *피톤치드 가득한 숲* and *아주 오래전 동물이 남긴 흔적* (→ dinosaur footprints). RRF keeps most of both.
3. **Combining two methods that think alike gains nothing.** LSA works on character n-grams, so it makes the same mistakes as BM25, and BM25 + LSA ≈ BM25.
4. **The average differences are within noise.** With 48 questions, a paired bootstrap gives hybrid vs BM25 a mean MRR difference of +0.012, 95% interval [−0.065, +0.086]. The hybrid did better on 6 questions and worse on 3. I can claim "fewer misses", not "significantly better on average". A real decision would need a few hundred labelled questions.

### What no method finds

![Rank of the first correct place for each 'in other words' question](figures/02_paraphrase_ranks.png)

*바다에서 카누 타기* (canoeing at sea), *파도 타는 법을 배우는 곳* (where to learn to ride waves) and *말 타기* (horse riding) fail everywhere. The answers are the kayak operators, the surf school and the riding centre. **The kayak and surf places have no description in the dataset at all,** so their only meaningful text is the name (남해드림카약투어). A small embedding model does not place 카누 near 카약 strongly enough from a name alone. The fix is better data or a larger model, not a cleverer ranker.

## Two experiments that did not go as I expected

**1. My first test failed on purpose.** I wrote a test asserting "E5 beats BM25 on paraphrased questions". It failed: E5 scored MRR 0.556 there against BM25's 0.574. Looking at each question showed why: E5 wins some questions and loses others. So I replaced the test with what the data supports: each method finds questions the other misses, and the hybrid misses no more than either.

**2. Cleaning the text for the embedding model was a wash.** For a place without a description, the indexed text is mostly an address and a theme list (`봄, 여름, 가을, 친구, 연인 …`) that every place shares. Embedded that way, places without descriptions look alike: their mean cosine similarity to each other is 0.88, against 0.85 among places with descriptions. I embedded a second version with only *name + description*:

| | E5 alone, MRR | Hybrid, MRR | Misses (top 5) |
|---|---|---|---|
| All fields (kept) | 0.826 | **0.854** | 4 |
| Name + description | **0.841** | 0.838 | 4 |

Vector search alone improved a little, the hybrid got slightly worse, and both moves are within the noise above. I kept the simpler version. Both are in the embedding cache, so the comparison reruns in seconds.

**3. Tuning RRF's k would have been overfitting.** k=1 gives a higher MRR (0.875) than the standard k=60 (0.854), but the whole range is 0.02, the same as one question moving from first place to a miss. Choosing k on the same 48 questions I report would flatter the result, so I kept the paper's default.

![RRF k sweep](figures/03_rrf_k.png)

## How it works

**Korean tokenisation without a morphological analyser.** Korean attaches particles to words (해수욕장 / 해수욕장에서 / 해수욕장은), so exact word matching fails. Each word is indexed whole **and** as overlapping character bigrams (해수 수욕 욕장), so 해수욕장에서 still matches 해수욕장. ([`text.py`](src/ragsearch/text.py))

**BM25, written out** ([`bm25.py`](src/ragsearch/bm25.py)):

```
score(q, d) = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))
```

Repeated words saturate, long documents are normalised and rare words count more. My scores match the `rank_bm25` package for all 254 places on all 48 questions: the **largest difference is 4.7 × 10⁻¹³**, which is floating-point rounding. Another test checks one score worked out by hand.

**Vector search** ([`embed.py`](src/ragsearch/embed.py), [`dense.py`](src/ragsearch/dense.py)). The E5 model runs on **ONNX Runtime with no PyTorch**: tokenise, run the transformer, average the token vectors, normalise to length 1. E5 needs `query:` / `passage:` prefixes. Vectors for all places and test questions are **committed** (`data/embeddings_e5.npz`, 0.8 MB), so CI and anyone cloning the repo get the same numbers with no model download.

**Reciprocal Rank Fusion** ([`search.py`](src/ragsearch/search.py)). BM25 scores (0–40) and cosine similarities (−1 to 1) are on different scales, so adding them is meaningless. RRF uses only ranks: `Σ 1 / (60 + rank)`. A place near the top of either list scores well, and one near the top of both scores best.

**The answer step (optional)** ([`answer.py`](src/ragsearch/answer.py)). The top 5 hybrid results become numbered sources. The model is told to answer only from them, cite `[1]`, and say "자료에 없습니다" (not in the sources) otherwise. It runs only if `AZURE_OPENAI_*` settings are in a git-ignored `.env`. Search needs no key.

## Run it

```bash
git clone https://github.com/Dongjeen/rag-search-lab.git
cd rag-search-lab
pip install -e ".[dev]"
pytest -q                           # 23 tests: BM25 vs rank_bm25, RRF, metrics, the findings above
python -m ragsearch.experiments     # rebuilds every figure and figures/results.json from the cache
```

Demo (downloads the E5 model once, ~470 MB):

```bash
pip install -e ".[app]"
cp .env.example .env                # optional: add Azure OpenAI settings for generated answers
python app.py                       # http://127.0.0.1:7860
```

Rebuild the embedding cache: `pip install -e ".[embed]"` then `python -m ragsearch.embed`.

## Data and limits

- **Data:** [Public Data Portal](https://www.data.go.kr), *경상남도 남해군_관광지현황* (Namhae-gun tourist attractions, 2022-12-16), 254 rows. Licence on the portal: 이용허락범위 제한 없음 (no restriction on use). 97 places have no description.
- **Questions:** 48, written and labelled by me (15 by name, 18 by description, 15 in other words). The author of a test set knows the data, which can make it easier than real users' questions. That is one more reason the small differences above should not be over-read.
- **Model:** `intfloat/multilingual-e5-small` (MIT), 384 dimensions. I did not compare larger models.

## Project layout

```
src/ragsearch/
  text.py         Korean tokenisation (words + character bigrams)
  bm25.py         BM25 from the formula
  dense.py        LSA vectors and cosine-similarity search
  embed.py        E5 embeddings with ONNX Runtime, cache build and load
  search.py       keyword / vector / hybrid (RRF) search engine
  evaluate.py     labelled questions, Recall@5, MRR, misses, paired bootstrap
  answer.py       grounded prompt and optional Azure OpenAI call
  experiments.py  every figure and number in this README
app.py            Gradio demo
data/             attractions CSV, labelled questions, embedding cache
```

## Tools

Python · NumPy · pandas · scikit-learn · ONNX Runtime · Hugging Face tokenizers · Gradio · Azure OpenAI (optional) · pytest · GitHub Actions
