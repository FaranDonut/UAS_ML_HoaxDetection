"""Exploratory Data Analysis (EDA) dan generasi grafik publikasi."""

from pathlib import Path
from typing import Dict, Any
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PRIMARY_NAVY = "#1B365D"
ACCENT_AMBER = "#D97706"
ACCENT_TEAL = "#0D9488"
NEUTRAL_SLATE = "#64748B"


def setup_plot_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def run_eda(df_clean: pd.DataFrame, figures_dir: Path, metrics_dir: Path) -> Dict[str, Any]:
    """Menghasilkan ringkasan statistik EDA dan 2 grafik utama EDA."""
    setup_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Distribusi tahunan HOAKS vs DISINFORMASI (menunjukkan pergeseran taksonomi 2024)
    yearly = pd.crosstab(df_clean["year"], df_clean["label"])
    for col in ["HOAKS", "DISINFORMASI", "LAINNYA"]:
        if col not in yearly.columns:
            yearly[col] = 0
    yearly = yearly[["HOAKS", "DISINFORMASI", "LAINNYA"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    years = yearly.index.astype(str)
    x = np.arange(len(years))
    w = 0.38
    bars1 = ax.bar(x - w / 2, yearly["HOAKS"], width=w, label="HOAKS", color=PRIMARY_NAVY)
    bars2 = ax.bar(x + w / 2, yearly["DISINFORMASI"], width=w, label="DISINFORMASI", color=ACCENT_AMBER)

    ax.axvline(x=5.5, color="#B91C1C", linestyle="--", linewidth=1.3, alpha=0.85)
    ax.annotate(
        "Pergeseran Taksonomi (2024–2026):\nSeluruh artikel diseragamkan [HOAKS]",
        xy=(5.5, 1750),
        xytext=(6.22, 1680),
        fontsize=8.4,
        color="#991B1B",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
    )

    for b in bars1:
        h = int(b.get_height())
        if h > 0:
            ax.text(b.get_x() + b.get_width() / 2, h + 35, f"{h:,}", ha="center", va="bottom", fontsize=7.8, color=PRIMARY_NAVY)
    for b in bars2:
        h = int(b.get_height())
        if h > 0:
            ax.text(b.get_x() + b.get_width() / 2, h + 35, f"{h:,}", ha="center", va="bottom", fontsize=7.8, color="#92400E")

    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_xlabel("Tahun Publikasi")
    ax.set_ylabel("Jumlah Artikel Klarifikasi")
    ax.set_title("Distribusi Tahunan Artikel Komdigi: HOAKS vs. DISINFORMASI (2018–2026)")
    ax.set_ylim(0, yearly["HOAKS"].max() * 1.24)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    fig.savefig(figures_dir / "fig1_distribusi_tahunan_label.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Distribusi panjang token bersih & jumlah tayangan (view_count) per kelas pada subset 2018-2023
    sub = df_clean[(df_clean["year"] <= 2023) & (df_clean["label"].isin(["HOAKS", "DISINFORMASI"]))].copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), constrained_layout=True)

    for label, color in [("HOAKS", PRIMARY_NAVY), ("DISINFORMASI", ACCENT_AMBER)]:
        vals = sub.loc[sub["label"] == label, "token_count"]
        axes[0].hist(vals.clip(upper=250), bins=30, alpha=0.55, label=f"{label} (med={vals.median():.0f})", color=color, edgecolor="white", linewidth=0.4)
    axes[0].set_title("Distribusi Jumlah Token Bersih (2018–2023)")
    axes[0].set_xlabel("Jumlah Token Bersih (dipotong di 250)")
    axes[0].set_ylabel("Frekuensi Artikel")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")

    for label, color in [("HOAKS", PRIMARY_NAVY), ("DISINFORMASI", ACCENT_AMBER)]:
        views = np.log10(sub.loc[sub["label"] == label, "view_count"].clip(lower=1))
        axes[1].hist(views, bins=30, alpha=0.55, label=f"{label} (med={sub.loc[sub['label']==label, 'view_count'].median():,.0f})", color=color, edgecolor="white", linewidth=0.4)
    axes[1].set_title("Distribusi View Count (Skala Log10)")
    axes[1].set_xlabel("log10(view_count)")
    axes[1].set_ylabel("Frekuensi Artikel")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.savefig(figures_dir / "fig2_distribusi_token_dan_views.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "yearly_counts": yearly.to_dict(orient="index"),
        "supervised_subset_2018_2023": {
            "total": int(len(sub)),
            "counts": sub["label"].value_counts().to_dict(),
            "median_tokens_by_label": sub.groupby("label")["token_count"].median().round(2).to_dict(),
            "mean_tokens_by_label": sub.groupby("label")["token_count"].mean().round(2).to_dict(),
            "median_views_by_label": sub.groupby("label")["view_count"].median().round(2).to_dict(),
            "mean_views_by_label": sub.groupby("label")["view_count"].mean().round(2).to_dict(),
        },
        "topics_column_distribution": df_clean["topics"].value_counts().to_dict(),
    }
    with (metrics_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary
