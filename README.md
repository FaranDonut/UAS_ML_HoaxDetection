# Klasifikasi Hoaks vs. Disinformasi dan Pemetaan Topik Laporan Klarifikasi Komdigi (2018–2026)

Repository proyek **Ujian Akhir Semester (UAS) Pembelajaran Mesin (SDT124307)** — Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jakarta (Semester Ganjil TA 2026/2027, Dosen Pengampu: Muhammad Adrezo, S.Kom., M.Sc.).

## Deskripsi Proyek

Proyek ini mengimplementasikan pipeline pembelajaran mesin *end-to-end* pada domain **Sosial (Deteksi & Klasifikasi Informasi Palsu / NLP)** menggunakan dataset resmi klarifikasi hoaks Kementerian Komunikasi dan Digital Republik Indonesia (`data/raw/komdigi_hoaks.csv`, **16.674 artikel**, Desember 2018 – November 2026).

Seluruh alur implementasi disusun secara **satu kesatuan (*self-contained*)** di dalam satu Jupyter Notebook (`notebooks/UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb`) mengikuti **7 tahapan Machine Learning Workflow**:

1. **01 — Data Collecting:** Pemuatan dataset asli `komdigi_hoaks.csv` tanpa perubahan, validasi skema 13 kolom, dan verifikasi *checksum* SHA-256.
2. **02 — Exploratory Data Analysis (EDA):** Audit kualitas data, identifikasi kebocoran data (*data leakage*) berupa frasa `Kategori:` (88,6%) dan `Link Counter:` (99,5%), serta temuan pergeseran taksonomi editorial 2024–2026.
3. **03 — Data Preprocessing:** Normalisasi label target (`HOAKS` vs. `DISINFORMASI`), pembersihan teks bahasa Indonesia bebas *data leakage*, ekstraksi fitur TF-IDF unigram–bigram (15.000 fitur), serta pemetaan 8 klaster topik korpus dengan NMF.
4. **04 — Model Training:** Pelatihan 5 algoritma Machine Learning (**Multinomial Naive Bayes**, **Complement Naive Bayes**, **Logistic Regression**, **Linear SVM (Calibrated)**, dan **Random Forest**) pada skema **Stratified 5-Fold CV**, **Hold-out 80:20**, dan **Temporal Split (uji tahun 2023)**.
5. **05 — Model Evaluation:** Perbandingan metrik lengkap (Accuracy, Precision, Recall, Macro-F1, ROC-AUC), Kurva ROC, Confusion Matrix, interpretabilitas 16 fitur N-gram paling diskriminatif, dan *Error Analysis*.
6. **06 — Deployment:** Serialisasi artefak model terbaik (`best_model_komdigi_hoaks.joblib`) beserta metadata (`model_metadata.json`) dan fungsi inferensi siap-pakai `predict_komdigi_article(title, body_text)`.
7. **07 — Monitoring:** Pemantauan *data & concept drift* pada periode produksi 2024–2026 (*retro-labeling* 4.523 artikel), pelacakan *Out-of-Vocabulary (OOV) rate* dan *prediction confidence* tahunan (2019–2026), serta aturan *alerting* untuk *retraining*.

## Ringkasan Hasil Eksperimen

| Algoritma | CV 5-Fold Macro-F1 | Hold-out Accuracy | Hold-out Macro-F1 | Hold-out ROC-AUC | Temporal 2023 Macro-F1 |
|---|---:|---:|---:|---:|---:|
| **Linear SVM (Calibrated)** | 0,7514 | **0,7584** | **0,7549** | 0,8459 | 0,7710 |
| **Logistic Regression** | **0,7515** | 0,7518 | 0,7514 | **0,8493** | **0,7779** |
| Random Forest | 0,7368 | 0,7257 | 0,7257 | 0,8348 | 0,7730 |
| Multinomial Naive Bayes | 0,7288 | 0,7150 | 0,7149 | 0,8211 | 0,7730 |
| Complement Naive Bayes | 0,7223 | 0,6968 | 0,6958 | 0,8211 | 0,7704 |

## Struktur Direktori

```text
uas-pembelajaran-mesin-komdigi-hoaks/
├── .gitattributes                                  # Konfigurasi Git LFS untuk dataset CSV besar
├── .gitignore                                      # Pengecualian cache, venv, dan artefak sementara
├── LICENSE                                         # Lisensi MIT
├── README.md                                       # Dokumentasi utama repository
├── requirements.txt                                # Daftar dependensi Python
├── data/
│   ├── README.md                                   # Dokumentasi kamus data & temuan kualitas dataset
│   ├── raw/
│   │   └── komdigi_hoaks.csv                       # Dataset asli Komdigi (16.674 baris, tidak dimodifikasi)
│   └── processed/
│       └── .gitkeep                                # Output data bersih hasil eksekusi notebook
├── notebooks/
│   └── UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb  # Notebook utama satu kesatuan (7 Tahap ML Workflow)
├── results/
│   ├── figures/                                    # 6 grafik hasil eksperimen & monitoring (220 DPI)
│   ├── metrics/                                    # File CSV & JSON seluruh metrik evaluasi dan monitoring
│   └── models/
│       └── .gitkeep                                # Artefak model .joblib hasil tahap Deployment di notebook
└── docs/
    ├── artikel_jurnal_uas_pembelajaran_mesin.pdf   # Artikel ilmiah lengkap (format jurnal PDF, 10 halaman)
    └── presentasi_uas_pembelajaran_mesin.pptx      # Slide presentasi UAS (PowerPoint)
```

## Kebutuhan Dependensi

- **Python** 3.10 atau lebih baru
- Paket utama (tercantum di `requirements.txt`): `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `joblib`, `jupyter`.

## Tahapan Instalasi

1. **Ekstrak arsip ZIP** proyek dan masuk ke direktori repository:
   ```bash
   unzip uas-pembelajaran-mesin-komdigi-hoaks.zip
   cd uas-pembelajaran-mesin-komdigi-hoaks
   ```
2. **Buat dan aktifkan virtual environment** (direkomendasikan):
   ```bash
   python3 -m venv .venv
   # Linux / macOS:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   ```
3. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan Program

1. Jalankan Jupyter Notebook dari root direktori repository:
   ```bash
   jupyter notebook notebooks/UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb
   ```
2. Pilih menu **Kernel → Restart & Run All** (atau **Run All** di VS Code / Google Colab) untuk mengeksekusi seluruh 7 tahapan ML Workflow secara berurutan dari atas ke bawah.
3. Seluruh output (data bersih, 6 grafik PNG, metrik CSV/JSON, model `.joblib`, dan laporan monitoring) akan diperbarui otomatis ke direktori `data/processed/` dan `results/`.

## Panduan Inisialisasi Git & Unggah ke GitHub

Karena file dataset asli `data/raw/komdigi_hoaks.csv` berukuran **46,93 MB** (mendekati ambang peringatan 50 MB GitHub), repository ini sudah dilengkapi `.gitattributes` untuk **Git LFS**.

```bash
git init
git lfs install          # Opsional namun direkomendasikan untuk file CSV besar
git add .
git commit -m "Initial commit: Proyek UAS Pembelajaran Mesin - Notebook ML Workflow Komdigi"
git branch -M main
git remote add origin https://github.com/<username>/<nama-repo>.git
git push -u origin main
```

## Deliverable UAS yang Disertakan

1. **Source Code (Notebook):** `notebooks/UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb` (satu kesatuan 7 tahap ML Workflow, sudah teruji jalan 100%).
2. **Dataset & Dokumentasi:** `data/raw/komdigi_hoaks.csv` (asli tanpa perubahan) dan `data/README.md`.
3. **Artikel Jurnal (PDF):** `docs/artikel_jurnal_uas_pembelajaran_mesin.pdf`.
4. **Slide Presentasi (PPTX):** `docs/presentasi_uas_pembelajaran_mesin.pptx`.
