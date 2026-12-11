#!/usr/bin/env python3
"""Entry point utama pipeline UAS Pembelajaran Mesin (Komdigi Hoaks & Disinformasi)."""

import argparse
import json
from pathlib import Path

from src.config import load_config
from src.data_loader import load_raw_dataset
from src.preprocessing import preprocess_dataframe
from src.eda import run_eda
from src.modeling import run_supervised_experiments
from src.topic_modeling import run_topic_modeling


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Menjalankan pipeline end-to-end klasifikasi hoaks/disinformasi dan topic modeling Komdigi."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path ke file konfigurasi YAML.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = Path(cfg["paths"]["raw_data"])
    processed_path = Path(cfg["paths"]["processed_data"])
    figures_dir = Path(cfg["paths"]["figures_dir"])
    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])

    print("[1/5] Memuat dataset asli:", raw_path)
    df_raw = load_raw_dataset(raw_path)
    print(f"      -> {len(df_raw):,} baris, {df_raw.shape[1]} kolom.")

    print("[2/5] Menjalankan preprocessing & pencegahan data leakage...")
    df_clean, prep_stats = preprocess_dataframe(
        df_raw,
        remove_leakage_terms=bool(cfg["preprocessing"]["remove_leakage_terms"]),
        min_tokens=int(cfg["preprocessing"]["min_tokens"]),
    )
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean[["id", "published_at", "year", "view_count", "label", "title_no_prefix", "clean_text", "token_count", "topics"]].to_csv(
        processed_path, index=False
    )
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "preprocessing_stats.json").open("w", encoding="utf-8") as f:
        json.dump(prep_stats, f, indent=2, ensure_ascii=False)
    print(f"      -> {prep_stats['retained_clean_rows']:,} dokumen bersih dipertahankan (dibuang: {prep_stats['dropped_short_or_empty_rows']}).")

    print("[3/5] Menjalankan Exploratory Data Analysis (EDA) & membuat grafik...")
    run_eda(df_clean, figures_dir, metrics_dir)

    print("[4/5] Melatih & mengevaluasi 5 algoritma ML (5-Fold CV, Hold-out 80:20, Temporal Split)...")
    model_res = run_supervised_experiments(df_clean, cfg, figures_dir, metrics_dir, models_dir)
    best_name = model_res["best_model_name"]
    best_m = model_res["holdout_results"][best_name]
    print(f"      -> Model terbaik: {best_name} | Hold-out Acc={best_m['accuracy']:.4f}, Macro-F1={best_m['f1_macro']:.4f}, ROC-AUC={best_m['roc_auc']:.4f}")

    print("[5/5] Menjalankan NMF Topic Modeling pada seluruh korpus 2018-2026...")
    topic_res = run_topic_modeling(df_clean, cfg, figures_dir, metrics_dir)
    print(f"      -> {topic_res['n_topics']} klaster topik terbentuk (reconstruction error={topic_res['reconstruction_err']:.4f}).")
    print("Selesai! Seluruh metrik dan grafik tersimpan di direktori results/.")


if __name__ == "__main__":
    main()
