"""Pelatihan, evaluasi komparatif 5 algoritma ML, analisis fitur, dan inferensi retro-labeling."""

from pathlib import Path
from typing import Dict, Any, Tuple
import json
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.eda import PRIMARY_NAVY, ACCENT_AMBER, ACCENT_TEAL, setup_plot_style


def build_vectorizer(cfg: Dict[str, Any]) -> TfidfVectorizer:
    fcfg = cfg["features"]
    return TfidfVectorizer(
        max_features=int(fcfg["max_features"]),
        ngram_range=tuple(fcfg["ngram_range"]),
        min_df=int(fcfg["min_df"]),
        max_df=float(fcfg["max_df"]),
        sublinear_tf=bool(fcfg["sublinear_tf"]),
    )


def build_models(cfg: Dict[str, Any]) -> Dict[str, Pipeline]:
    """Membangun 5 pipeline klasifikasi teks dengan TF-IDF terintegrasi (mencegah leakage CV)."""
    rs = int(cfg["project"]["random_state"])
    return {
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", build_vectorizer(cfg)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "Complement Naive Bayes": Pipeline([
            ("tfidf", build_vectorizer(cfg)),
            ("clf", ComplementNB(alpha=0.5)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", build_vectorizer(cfg)),
            ("clf", LogisticRegression(
                C=1.5,
                max_iter=1000,
                class_weight="balanced",
                random_state=rs,
            )),
        ]),
        "Linear SVM (Calibrated)": Pipeline([
            ("tfidf", build_vectorizer(cfg)),
            ("clf", CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", random_state=rs, max_iter=3000),
                cv=3,
                method="sigmoid",
            )),
        ]),
        "Random Forest": Pipeline([
            ("tfidf", build_vectorizer(cfg)),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=40,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=rs,
                n_jobs=-1,
            )),
        ]),
    }


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_disinformasi": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_hoaks": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def run_supervised_experiments(
    df_clean: pd.DataFrame,
    cfg: Dict[str, Any],
    figures_dir: Path,
    metrics_dir: Path,
    models_dir: Path,
) -> Dict[str, Any]:
    """Menjalankan eksperimen 5-fold CV, Hold-out 80:20, Temporal Split, Feature Importance, dan Retro-labeling."""
    setup_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    rs = int(cfg["project"]["random_state"])
    min_yr = int(cfg["preprocessing"]["supervised_min_year"])
    max_yr = int(cfg["preprocessing"]["supervised_max_year"])

    sub = df_clean[
        (df_clean["year"] >= min_yr)
        & (df_clean["year"] <= max_yr)
        & (df_clean["label"].isin(["HOAKS", "DISINFORMASI"]))
    ].copy().reset_index(drop=True)

    # Encoding: 0 = HOAKS, 1 = DISINFORMASI
    y = (sub["label"] == "DISINFORMASI").astype(int).values
    X = sub["clean_text"].values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, sub.index.values,
        test_size=float(cfg["evaluation"]["test_size"]),
        stratify=y,
        random_state=rs,
    )

    cv = StratifiedKFold(n_splits=int(cfg["evaluation"]["cv_folds"]), shuffle=True, random_state=rs)
    models = build_models(cfg)

    cv_results = {}
    holdout_results = {}
    roc_curves = {}
    confusion_matrices = {}
    trained_pipelines = {}

    for name, pipe in models.items():
        t0 = time.perf_counter()
        scores = cross_validate(
            pipe, X_train, y_train,
            cv=cv,
            scoring=["accuracy", "f1_macro", "roc_auc"],
            n_jobs=-1,
        )
        cv_time = time.perf_counter() - t0
        cv_results[name] = {
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 4),
            "cv_f1_macro_std": round(float(scores["test_f1_macro"].std()), 4),
            "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "cv_time_sec": round(float(cv_time), 2),
        }

        t1 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - t1
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics = _evaluate_predictions(y_test, y_pred, y_prob)
        metrics["fit_time_sec"] = round(float(fit_time), 2)
        holdout_results[name] = metrics

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = (fpr, tpr, metrics["roc_auc"])
        confusion_matrices[name] = confusion_matrix(y_test, y_pred).tolist()
        trained_pipelines[name] = pipe

    # Pilih model terbaik berdasarkan Macro-F1 Hold-out
    best_model_name = max(holdout_results, key=lambda m: (holdout_results[m]["f1_macro"], holdout_results[m]["roc_auc"]))
    best_pipe = trained_pipelines[best_model_name]

    # Simpan model terbaik
    joblib.dump(best_pipe, models_dir / "best_model_pipeline.joblib")

    # Uji Generalisasi Temporal (Train 2018-2022, Test 2023)
    temp_max_yr = int(cfg["evaluation"]["temporal_train_max_year"])
    temp_test_yr = int(cfg["evaluation"]["temporal_test_year"])
    train_temp = sub[sub["year"] <= temp_max_yr]
    test_temp = sub[sub["year"] == temp_test_yr]

    temporal_results = {}
    for name, pipe_template in build_models(cfg).items():
        pipe_template.fit(train_temp["clean_text"].values, (train_temp["label"] == "DISINFORMASI").astype(int).values)
        yt_true = (test_temp["label"] == "DISINFORMASI").astype(int).values
        yt_pred = pipe_template.predict(test_temp["clean_text"].values)
        yt_prob = pipe_template.predict_proba(test_temp["clean_text"].values)[:, 1]
        temporal_results[name] = _evaluate_predictions(yt_true, yt_pred, yt_prob)

    # Feature importance dari Logistic Regression (interpretabilitas koefisien linear)
    lr_pipe = trained_pipelines["Logistic Regression"]
    feature_names = np.array(lr_pipe.named_steps["tfidf"].get_feature_names_out())
    coefs = lr_pipe.named_steps["clf"].coef_[0]
    top_n = 12
    top_disinfo_idx = np.argsort(coefs)[-top_n:][::-1]
    top_hoaks_idx = np.argsort(coefs)[:top_n]
    top_features = {
        "disinformasi": [
            {"term": str(feature_names[i]), "coef": round(float(coefs[i]), 4)}
            for i in top_disinfo_idx
        ],
        "hoaks": [
            {"term": str(feature_names[i]), "coef": round(float(coefs[i]), 4)}
            for i in top_hoaks_idx
        ],
    }

    # Error analysis pada Hold-out test set menggunakan model terbaik
    y_pred_best = best_pipe.predict(X_test)
    y_prob_best = best_pipe.predict_proba(X_test)[:, 1]
    test_df = sub.iloc[idx_test].copy()
    test_df["y_true"] = y_test
    test_df["y_pred"] = y_pred_best
    test_df["prob_disinformasi"] = y_prob_best
    errors_df = test_df[test_df["y_true"] != test_df["y_pred"]].copy()
    errors_df["confidence_error"] = np.abs(errors_df["prob_disinformasi"] - errors_df["y_true"])
    sample_errors = errors_df.sort_values("confidence_error", ascending=False).head(10)[
        ["id", "year", "title_no_prefix", "label", "y_pred", "prob_disinformasi"]
    ].to_dict(orient="records")

    # Retro-labeling 2024-2026 menggunakan model terbaik yang dilatih ulang pada seluruh data 2018-2023
    full_best_pipe = build_models(cfg)[best_model_name]
    full_best_pipe.fit(X, y)
    joblib.dump(full_best_pipe, models_dir / "best_model_full_2018_2023.joblib")

    post_2024 = df_clean[df_clean["year"] >= 2024].copy()
    post_preds = full_best_pipe.predict(post_2024["clean_text"].values)
    post_probs = full_best_pipe.predict_proba(post_2024["clean_text"].values)[:, 1]
    post_2024["predicted_label"] = np.where(post_preds == 1, "DISINFORMASI", "HOAKS")
    post_2024["prob_disinformasi"] = post_probs

    retro_by_year = pd.crosstab(post_2024["year"], post_2024["predicted_label"])
    retro_summary = {
        "total_2024_2026": int(len(post_2024)),
        "predicted_counts": post_2024["predicted_label"].value_counts().to_dict(),
        "predicted_pct_disinformasi": round(float((post_preds == 1).mean() * 100), 2),
        "by_year": retro_by_year.to_dict(orient="index"),
    }

    # --- GRAFIK 3: Perbandingan Kinerja 5 Algoritma (Hold-out & Temporal Macro-F1 + ROC Curve) ---
    model_names = list(holdout_results.keys())
    short_names = [
        m.replace("Multinomial Naive Bayes", "Multinomial NB")
         .replace("Complement Naive Bayes", "Complement NB")
         .replace("Linear SVM (Calibrated)", "Linear SVM")
        for m in model_names
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1), constrained_layout=True)
    y_pos = np.arange(len(model_names))
    h_f1 = [holdout_results[m]["f1_macro"] for m in model_names]
    t_f1 = [temporal_results[m]["f1_macro"] for m in model_names]
    bh = 0.36

    b1 = axes[0].barh(y_pos - bh / 2, h_f1, height=bh, label="Hold-out 80:20", color=PRIMARY_NAVY)
    b2 = axes[0].barh(y_pos + bh / 2, t_f1, height=bh, label="Temporal Test (2023)", color=ACCENT_AMBER)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(short_names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.55, 0.86)
    axes[0].set_xlabel("Macro F1-Score")
    axes[0].set_title("Macro F1-Score (5 Algoritma)", fontsize=11)
    for b in b1:
        axes[0].text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8.3, color=PRIMARY_NAVY)
    for b in b2:
        axes[0].text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontsize=8.3, color="#92400E")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)

    palette_roc = [PRIMARY_NAVY, ACCENT_TEAL, "#2563EB", ACCENT_AMBER, "#7C3AED"]
    for idx_m, m in enumerate(model_names):
        fpr, tpr, auc_v = roc_curves[m]
        axes[1].plot(fpr, tpr, lw=1.8, color=palette_roc[idx_m], label=f"{short_names[idx_m]} (AUC={auc_v:.3f})")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", lw=1.0)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("Kurva ROC (Hold-out Test Set)", fontsize=11)
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    fig.savefig(figures_dir / "fig3_perbandingan_model_dan_roc.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- GRAFIK 4: Confusion Matrix Model Terbaik & Top Feature Importance ---
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), constrained_layout=True)

    cm = np.array(confusion_matrices[best_model_name])
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["HOAKS", "DISINFORMASI"])
    axes[0].set_yticklabels(["HOAKS", "DISINFORMASI"])
    axes[0].set_xlabel("Prediksi Model")
    axes[0].set_ylabel("Label Aktual")
    axes[0].set_title(f"Confusion Matrix: {best_model_name.replace(' (Calibrated)', '')}")
    axes[0].grid(False)
    thresh = cm.max() / 2.0
    for r in range(2):
        for c in range(2):
            pct = cm[r, c] / cm[r].sum() * 100
            axes[0].text(
                c, r, f"{cm[r, c]:,}\n({pct:.1f}%)",
                ha="center", va="center",
                color="white" if cm[r, c] > thresh else "#0F172A",
                fontsize=10, fontweight="bold",
            )

    top_k = 8
    terms_d = [x["term"] for x in top_features["disinformasi"][:top_k]][::-1]
    vals_d = [x["coef"] for x in top_features["disinformasi"][:top_k]][::-1]
    terms_h = [x["term"] for x in top_features["hoaks"][:top_k]]
    vals_h = [x["coef"] for x in top_features["hoaks"][:top_k]]

    comb_terms = terms_h + terms_d
    comb_vals = vals_h + vals_d
    colors_bar = [PRIMARY_NAVY if v < 0 else ACCENT_AMBER for v in comb_vals]
    axes[1].barh(np.arange(len(comb_terms)), comb_vals, color=colors_bar, height=0.72)
    axes[1].set_yticks(np.arange(len(comb_terms)))
    axes[1].set_yticklabels(comb_terms, fontsize=8.6)
    axes[1].axvline(0, color="#334155", linewidth=0.9)
    axes[1].set_xlabel("Koefisien TF-IDF (Negatif: HOAKS | Positif: DISINFORMASI)")
    axes[1].set_title("Fitur N-Gram Paling Diskriminatif (Logistic Regression)")

    fig.savefig(figures_dir / "fig4_confusion_matrix_dan_fitur.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Simpan ringkasan metrik ke CSV & JSON
    rows_csv = []
    for m in model_names:
        rows_csv.append({
            "Model": m,
            "CV_Accuracy_Mean": cv_results[m]["cv_accuracy_mean"],
            "CV_F1_Macro_Mean": cv_results[m]["cv_f1_macro_mean"],
            "CV_ROC_AUC_Mean": cv_results[m]["cv_roc_auc_mean"],
            "Holdout_Accuracy": holdout_results[m]["accuracy"],
            "Holdout_Precision_Macro": holdout_results[m]["precision_macro"],
            "Holdout_Recall_Macro": holdout_results[m]["recall_macro"],
            "Holdout_F1_Macro": holdout_results[m]["f1_macro"],
            "Holdout_ROC_AUC": holdout_results[m]["roc_auc"],
            "Temporal2023_Accuracy": temporal_results[m]["accuracy"],
            "Temporal2023_F1_Macro": temporal_results[m]["f1_macro"],
            "Temporal2023_ROC_AUC": temporal_results[m]["roc_auc"],
            "Fit_Time_Sec": holdout_results[m]["fit_time_sec"],
        })
    pd.DataFrame(rows_csv).to_csv(metrics_dir / "model_comparison.csv", index=False)

    full_output = {
        "dataset_supervised_2018_2023": {
            "n_total": int(len(sub)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "class_counts": {"HOAKS": int((y == 0).sum()), "DISINFORMASI": int((y == 1).sum())},
        },
        "temporal_split": {
            "n_train_2018_2022": int(len(train_temp)),
            "n_test_2023": int(len(test_temp)),
            "test_2023_class_counts": test_temp["label"].value_counts().to_dict(),
        },
        "best_model_name": best_model_name,
        "cv_results": cv_results,
        "holdout_results": holdout_results,
        "temporal_results": temporal_results,
        "confusion_matrices": confusion_matrices,
        "top_features": top_features,
        "sample_high_confidence_errors": sample_errors,
        "retro_labeling_2024_2026": retro_summary,
    }
    with (metrics_dir / "modeling_results.json").open("w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2, ensure_ascii=False)
    return full_output
