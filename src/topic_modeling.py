"""Pemodelan Topik (Non-Negative Matrix Factorization / NMF) pada seluruh korpus 2018-2026."""

from pathlib import Path
from typing import Dict, Any
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src.eda import PRIMARY_NAVY, ACCENT_AMBER, ACCENT_TEAL, setup_plot_style


def run_topic_modeling(
    df_clean: pd.DataFrame,
    cfg: Dict[str, Any],
    figures_dir: Path,
    metrics_dir: Path,
) -> Dict[str, Any]:
    """Menjalankan NMF Topic Modeling pada seluruh 16.674 artikel Komdigi untuk memetakan klaster tema."""
    setup_plot_style()
    tcfg = cfg["topic_modeling"]
    rs = int(cfg["project"]["random_state"])
    n_topics = int(tcfg["n_topics"])
    top_n = int(tcfg["top_n_words"])

    vec = TfidfVectorizer(
        max_features=int(tcfg["max_features"]),
        min_df=10,
        max_df=0.75,
        ngram_range=(1, 1),
        sublinear_tf=True,
    )
    X_tfidf = vec.fit_transform(df_clean["clean_text"].values)
    feature_names = np.array(vec.get_feature_names_out())

    nmf = NMF(
        n_components=n_topics,
        init="nndsvda",
        random_state=rs,
        max_iter=300,
    )
    W = nmf.fit_transform(X_tfidf)
    H = nmf.components_

    dominant_topic = np.argmax(W, axis=1)
    df_t = df_clean[["year", "label", "view_count"]].copy()
    df_t["topic_id"] = dominant_topic

    topics_info = []
    for k in range(n_topics):
        top_idx = np.argsort(H[k])[-top_n:][::-1]
        words = [str(feature_names[i]) for i in top_idx]
        count_k = int((dominant_topic == k).sum())
        pct_k = round(count_k / len(df_t) * 100, 2)
        med_views = float(df_t.loc[df_t["topic_id"] == k, "view_count"].median())
        topics_info.append({
            "topic_id": k,
            "top_words": words,
            "document_count": count_k,
            "document_pct": pct_k,
            "median_views": round(med_views, 1),
        })

    # Urutkan topik berdasarkan jumlah dokumen untuk visualisasi
    topics_sorted = sorted(topics_info, key=lambda x: x["document_count"], reverse=True)

    fig, ax = plt.subplots(figsize=(7.4, 4.0), constrained_layout=True)
    labels = [f"T{t['topic_id']+1}: {', '.join(t['top_words'][:4])}" for t in topics_sorted]
    counts = [t["document_count"] for t in topics_sorted]
    colors = [PRIMARY_NAVY if i < 3 else (ACCENT_TEAL if i < 6 else ACCENT_AMBER) for i in range(len(topics_sorted))]

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, counts, color=colors, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlabel("Jumlah Artikel Klarifikasi (2018–2026)")
    ax.set_title("Distribusi 8 Klaster Topik Utama (NMF) pada Korpus Komdigi")
    ax.set_xlim(0, max(counts) * 1.18)
    for b, t in zip(bars, topics_sorted):
        ax.text(
            b.get_width() + 45,
            b.get_y() + b.get_height() / 2,
            f"{t['document_count']:,} ({t['document_pct']:.1f}%)",
            va="center", fontsize=8.5, color="#1E293B",
        )

    fig.savefig(figures_dir / "fig5_topik_nmf_korpus.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    topic_by_year = pd.crosstab(df_t["year"], df_t["topic_id"]).to_dict(orient="index")
    result = {
        "n_documents": int(len(df_t)),
        "n_topics": n_topics,
        "reconstruction_err": round(float(nmf.reconstruction_err_), 4),
        "topics": topics_sorted,
        "topic_by_year": topic_by_year,
    }
    with (metrics_dir / "topic_modeling_results.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result
