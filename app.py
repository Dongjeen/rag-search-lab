"""Gradio demo: the same question through keyword, vector and hybrid search, side by side.

    pip install -e ".[app]"
    python app.py            # opens http://127.0.0.1:7860

Vector search uses the E5 model (downloaded once from Hugging Face). If that is not possible it
falls back to the offline LSA vectors. With Azure OpenAI settings in .env, it also writes an
answer from the hybrid results.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from ragsearch.answer import answer, azure_configured  # noqa: E402
from ragsearch.data import load_docs  # noqa: E402
from ragsearch.search import SearchEngine, e5_index  # noqa: E402

try:  # optional: read Azure settings from .env
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:
    pass

DOCS = load_docs()
try:
    ENGINE = SearchEngine(DOCS, vectors=e5_index(DOCS, live=True))
    VECTOR_NAME = "E5 (multilingual-e5-small)"
except Exception as err:  # no cache, no model download, or no onnxruntime
    print(f"E5 unavailable ({err}); using offline LSA vectors")
    ENGINE = SearchEngine(DOCS)
    VECTOR_NAME = "LSA (offline)"

EXAMPLES = [
    "바다에서 카누 타기",
    "파도 타는 법을 배우는 곳",
    "이순신 장군이 전사한 곳",
    "아이와 함께 양 먹이 주기",
    "보리암",
]
LABELS = {"keyword": "Keyword (BM25)", "vector": f"Vector · {VECTOR_NAME}", "hybrid": "Hybrid (RRF)"}


def run(question: str):
    question = (question or "").strip()
    if not question:
        return "", "", "", ""
    tables = []
    for method in ("keyword", "vector", "hybrid"):
        hits = ENGINE.search(question, method, top_k=5)
        rows = [f"{h.rank}. **{h.doc.name}**  \n<small>{h.doc.address}</small>" for h in hits]
        tables.append("\n\n".join(rows) or "_no match_")
    if azure_configured():
        top = [h.doc for h in ENGINE.search(question, "hybrid", top_k=5)]
        reply = answer(question, top)
    else:
        reply = "_Azure OpenAI is not configured, so only search results are shown (see README)._"
    return (*tables, reply)


with gr.Blocks(title="남해 관광지 하이브리드 검색") as demo:
    gr.Markdown(
        "# 남해 관광지 하이브리드 검색\nKeyword, vector and hybrid search over 254 places (Namhae-gun public data)"
    )
    question = gr.Textbox(label="질문 (Question)", placeholder="예: 바다에서 카누 타기")
    gr.Examples(EXAMPLES, inputs=question)
    outs = []
    with gr.Row():
        for m in ("keyword", "vector", "hybrid"):
            with gr.Column():
                gr.Markdown(f"### {LABELS[m]}")
                outs.append(gr.Markdown())
    gr.Markdown("### Answer (Azure OpenAI)")
    reply = gr.Markdown()
    question.submit(run, question, [*outs, reply])
    gr.Button("Search", variant="primary").click(run, question, [*outs, reply])

if __name__ == "__main__":
    demo.launch()
