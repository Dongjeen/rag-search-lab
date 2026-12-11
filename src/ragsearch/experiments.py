"""Re-create every figure and number in the README.

    python -m ragsearch.experiments

Uses the committed embedding cache (data/embeddings_e5.npz), so no model download or API key.
Without the cache it still runs, with the offline systems only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import load_docs  # noqa: E402
from .evaluate import (  # noqa: E402
    QUERY_TYPES,
    evaluate,
    load_queries,
    misses,
    names,
    paired_bootstrap,
    rankers,
    summary,
)
from .search import SearchEngine, e5_index  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[2] / "figures"


def _korean_font() -> str:
    """First installed font that has Hangul (Linux, Windows, macOS names), else matplotlib's default."""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK KR", "Malgun Gothic", "AppleGothic", "NanumGothic"):
        if name in installed:
            return name
    return "DejaVu Sans"


plt.rcParams["font.family"] = _korean_font()
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "BM25": "#6b7280",
    "LSA": "#93c5fd",
    "BM25 + LSA": "#2563eb",
    "E5": "#f59e0b",
    "BM25 + E5": "#059669",
}
TYPE_LABELS = {"name": "By name", "described": "By description", "paraphrase": "In other words"}


def systems(docs):
    """The five compared systems, plus the 'name + description' embedding ablation."""
    lsa = SearchEngine(docs)
    main = {
        "BM25": rankers(lsa, ["keyword"])["keyword"],
        "LSA": rankers(lsa, ["vector"])["vector"],
        "BM25 + LSA": rankers(lsa, ["hybrid"])["hybrid"],
    }
    ablation, engines = {}, {}
    try:
        e5 = SearchEngine(docs, vectors=e5_index(docs, variant="all_fields"))
        e5_nd = SearchEngine(docs, vectors=e5_index(docs, variant="name_desc"))
    except FileNotFoundError as err:
        print(f"skipping E5: {err}")
        return main, ablation, engines
    main["E5"] = rankers(e5, ["vector"])["vector"]
    main["BM25 + E5"] = rankers(e5, ["hybrid"])["hybrid"]
    ablation["E5 (name + description)"] = rankers(e5_nd, ["vector"])["vector"]
    ablation["BM25 + E5 (name + description)"] = rankers(e5_nd, ["hybrid"])["hybrid"]
    engines["e5"] = e5
    return main, ablation, engines


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_by_type(table, path):
    labels = list(dict.fromkeys(table["method"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, metric, title in zip(axes, ["recall", "mrr"], ["Recall@5", "MRR (first right answer)"]):
        x = np.arange(len(QUERY_TYPES))
        width = 0.8 / len(labels)
        for j, label in enumerate(labels):
            vals = [table.query("type == @t and method == @label")[metric].item() for t in QUERY_TYPES]
            bars = ax.bar(x + (j - (len(labels) - 1) / 2) * width, vals, width * 0.92, color=COLORS[label], label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        n = {t: (table.attrs["counts"][t]) for t in QUERY_TYPES}
        ax.set_xticks(x, [f"{TYPE_LABELS[t]}\n({n[t]} queries)" for t in QUERY_TYPES])
        ax.set_ylim(0, 1.12)
        ax.set_title(title, loc="left", fontsize=11)
        _style(ax)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels_, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.005, 0.935), ncol=len(labels_)
    )
    fig.suptitle(
        "Every method is near-perfect on names and descriptions; questions in other words stay hard",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_paraphrase(results, path):
    """Rank of the first correct place for every 'in other words' query."""
    sub = results[results["type"] == "paraphrase"]
    labels = list(dict.fromkeys(sub["method"]))
    queries = list(dict.fromkeys(sub["query"]))
    rank = np.full((len(queries), len(labels)), np.nan)
    for i, q in enumerate(queries):
        for j, m in enumerate(labels):
            rr = sub[(sub["query"] == q) & (sub["method"] == m)]["rr"].item()
            rank[i, j] = round(1 / rr) if rr > 0 else np.nan
    fig, ax = plt.subplots(figsize=(1.35 * len(labels) + 4.2, 0.36 * len(queries) + 1.4))
    shade = np.where(np.isnan(rank), 0.0, 1.0 / np.nan_to_num(rank, nan=1))
    ax.imshow(shade, cmap="Greens", vmin=0, vmax=1.15, aspect="auto")
    for i in range(len(queries)):
        for j in range(len(labels)):
            r = rank[i, j]
            ax.text(
                j,
                i,
                "miss" if np.isnan(r) else f"#{int(r)}",
                ha="center",
                va="center",
                fontsize=8,
                color="#9ca3af" if np.isnan(r) else ("white" if r == 1 else "#111827"),
            )
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(queries)), queries, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Rank of the first correct place (miss = not in the top 10)", loc="left", fontsize=11, pad=28)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_rrf_k(engine, queries, path):
    ks = [1, 5, 10, 20, 40, 60, 100, 200]
    ids = [d.id for d in engine.docs]
    mrr = []
    for k in ks:
        engine.rrf_k = k
        res = evaluate({"h": lambda t: [ids[i] for i in engine.rank(t, "hybrid")]}, queries)
        mrr.append(res["rr"].mean())
    engine.rrf_k = 60
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(ks, mrr, marker="o", color=COLORS["BM25 + E5"], linewidth=2)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("RRF constant k")
    ax.set_ylabel("MRR, all queries")
    ax.axvline(60, color="#9ca3af", linestyle=":", linewidth=1)
    ax.text(60, 0.885, "k=60 used\n(paper default) ", color="#6b7280", fontsize=8, ha="right", va="center")
    ax.set_ylim(0.80, 0.90)
    one_query = 1 / len(queries)
    ax.set_title(
        f"k moves MRR by {max(mrr) - min(mrr):.2f}; one query going from #1 to a miss is {one_query:.2f}",
        loc="left",
        fontsize=10,
    )
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return dict(zip(ks, [round(v, 3) for v in mrr]))


def main():
    FIG_DIR.mkdir(exist_ok=True)
    docs = load_docs()
    queries = load_queries()
    main_systems, ablation, engines = systems(docs)
    results = evaluate(main_systems, queries)
    table = summary(results)
    table.attrs["counts"] = {t: sum(q.type == t for q in queries) for t in QUERY_TYPES}

    fig_by_type(table, FIG_DIR / "01_by_query_type.png")
    fig_paraphrase(results, FIG_DIR / "02_paraphrase_ranks.png")

    def per_type(tbl):
        return {
            f"{r.type}/{r.method}": {"recall@5": round(r.recall, 3), "mrr": round(r.mrr, 3)} for r in tbl.itertuples()
        }

    out = {
        "n_places": len(docs),
        "n_queries": len(queries),
        "summary": per_type(table),
        "misses_top5": misses(results),
        "examples": {},
    }
    if engines:
        out["rrf_k_mrr"] = fig_rrf_k(engines["e5"], queries, FIG_DIR / "03_rrf_k.png")
        out["bootstrap_mrr_diff"] = {
            f"{a} vs {b}": paired_bootstrap(results, a, b)
            for a, b in [("BM25 + E5", "BM25"), ("BM25 + E5", "E5"), ("E5", "BM25")]
        }
        p = results.pivot(index="qid", columns="method", values="rr")
        top5 = p >= 1 / 5
        out["only_found_by"] = {
            "BM25": p.index[top5["BM25"] & ~top5["E5"]].tolist(),
            "E5": p.index[top5["E5"] & ~top5["BM25"]].tolist(),
            "neither": p.index[~top5["BM25"] & ~top5["E5"]].tolist(),
        }
        abl = evaluate({**{k: main_systems[k] for k in ("E5", "BM25 + E5")}, **ablation}, queries)
        out["ablation_embed_text"] = per_type(summary(abl))
        out["ablation_misses_top5"] = misses(abl)
        out["ablation_bootstrap"] = paired_bootstrap(abl, "E5 (name + description)", "E5")
    for q in queries:
        sub = results[results["qid"] == q.qid]
        if q.type == "paraphrase":
            out["examples"][q.text] = {
                "relevant": names(docs, sorted(q.relevant)),
                **{r.method: names(docs, r.top[:3]) for r in sub.itertuples()},
            }
    (FIG_DIR / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table.pivot(index="type", columns="method", values=["recall", "mrr"]).round(3).to_string())
    print("misses (top 5):", out["misses_top5"])


if __name__ == "__main__":
    main()
