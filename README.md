# Klasifikasi Hoaks vs. Disinformasi dan Pemetaan Topik Laporan Klarifikasi Komdigi (2018–2026)

Repository proyek **Ujian Akhir Semester (UAS) Pembelajaran Mesin (SDT124307)** — Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jakarta (Semester Ganjil TA 2026/2027, Dosen Pengampu: Muhammad Adrezo, S.Kom., M.Sc.).

## Deskripsi Proyek

Proyek ini mengimplementasikan sistem pembelajaran mesin *end-to-end* pada domain **Sosial (Deteksi & Klasifikasi Informasi Palsu / NLP)** menggunakan korpus resmi klarifikasi hoaks Kementerian Komunikasi dan Digital Republik Indonesia (`komdigi_hoaks.csv`, **16.674 artikel**, Desember 2018 – November 2026).

Kontribusi utama implementasi:
1. **Audit Data & Pencegahan *Data Leakage*:** Mengidentifikasi dan menghapus kebocoran label eksplisit (`[HOAKS]`/`[DISINFORMASI]` di judul, frasa `Kategori: <label>` di awal/akhir teks, serta `Link Counter:`) agar evaluasi model objektif.
2. **Penanganan Pergeseran Taksonomi Editorial (*Temporal Label Shift*):** Memisahkan subset klasifikasi terkontrol periode **2018–2023** (*N* = 12.104; 6.875 `HOAKS` vs. 5.229 `DISINFORMASI`) dari periode **2024–2026** (*N* = 4.523) yang seluruhnya diseragamkan menjadi label `[HOAKS]`.
3. **Evaluasi Komparatif 5 Algoritma Machine Learning:** Membandingkan **Multinomial Naive Bayes**, **Complement Naive Bayes**, **Logistic Regression**, **Linear SVM (Calibrated)**, dan **Random Forest** menggunakan fitur TF-IDF unigram–bigram pada skema **Stratified 5-Fold Cross-Validation**, **Hold-out 80:20**, dan **Temporal Generalization Test (Train 2018–2022, Test 2023)**.
4. **Analisis Interpretabilitas, *Retro-Labeling*, & *Topic Modeling*:** Mengekstrak fitur n-gram paling diskriminatif, mengestimasi proporsi disinformasi pada artikel 2024–2026, serta memetakan 8 klaster tema utama pada seluruh 16.672 dokumen bersih menggunakan **Non-Negative Matrix Factorization (NMF)**.

## Ringkasan Hasil Eksperimen

| Algoritma | CV 5-Fold Macro-F1 | Hold-out Accuracy | Hold-out Macro-F1 | Hold-out ROC-AUC | Temporal 2023 Macro-F1 | Waktu Latih (dtk) |
|---|---:|---:|---:|---:|---:|---:|
| **Linear SVM (Calibrated)** | 0,7514 | **0,7584** | **0,7549** | 0,8459 | 0,7710 | 1,32 |
| **Logistic Regression** | **0,7515** | 0,7518 | 0,7514 | **0,8493** | **0,7779** | 1,60 |
| Random Forest | 0,7368 | 0,7257 | 0,7257 | 0,8348 | 0,7730 | 3,97 |
| Multinomial Naive Bayes | 0,7288 | 0,7150 | 0,7149 | 0,8211 | 0,7730 | 1,31 |
| Complement Naive Bayes | 0,7223 | 0,6968 | 0,6958 | 0,8211 | 0,7704 | 1,26 |

## Struktur Direktori

```text
uas-pembelajaran-mesin-komdigi-hoaks/
├── .gitattributes                            # Konfigurasi Git LFS untuk dataset CSV besar
├── .gitignore                                # Pengecualian cache, venv, dan artefak sementara
├── LICENSE                                   # Lisensi MIT
├── README.md                                 # Dokumentasi utama proyek
├── config.yaml                               # Konfigurasi terpusat path, fitur TF-IDF, dan evaluasi
├── requirements.txt                          # Daftar dependensi Python
├── run_pipeline.py                           # Entry point utama untuk menjalankan seluruh pipeline
├── data/
│   ├── README.md                             # Dokumentasi kamus data & temuan kualitas dataset
│   ├── raw/
│   │   └── komdigi_hoaks.csv                 # Dataset asli Komdigi (16.674 baris, tidak dimodifikasi)
│   └── processed/
│       └── .gitkeep                          # Output data bersih hasil run_pipeline.py
├── src/
│   ├── __init__.py
│   ├── config.py                             # Loader file config.yaml
│   ├── data_loader.py                        # Pemuatan & validasi skema dataset asli
│   ├── preprocessing.py                      # Pembersihan teks Indonesia, anti-leakage, normalisasi label
│   ├── eda.py                                # Exploratory Data Analysis & pembuatan grafik EDA
│   ├── modeling.py                           # Pelatihan 5 model ML, CV, Hold-out, Temporal, Retro-labeling
│   └── topic_modeling.py                     # Pemodelan topik NMF pada korpus 2018–2026
├── notebooks/
│   └── 01_eksplorasi_dan_eksperimen_ml.ipynb # Notebook interaktif untuk reproduksi & eksplorasi
├── results/
│   ├── figures/                              # 5 grafik hasil eksperimen beresolusi tinggi (220 DPI)
│   ├── metrics/                              # File JSON & CSV seluruh metrik evaluasi
│   └── models/
│       └── .gitkeep                          # Model terlatih (.joblib) hasil run_pipeline.py
├── docs/
│   ├── artikel_jurnal_uas_pembelajaran_mesin.pdf   # Artikel ilmiah lengkap (format jurnal PDF)
│   └── presentasi_uas_pembelajaran_mesin.pptx      # Slide presentasi UAS (PowerPoint)
└── tests/
    └── test_preprocessing.py                 # Unit test modul preprocessing & anti-leakage
```

## Kebutuhan Dependensi

- **Python** 3.10 atau lebih baru
- Paket utama (tercantum di `requirements.txt`): `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `PyYAML`, `joblib`, `jupyter`, `pytest`.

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

### 1. Menjalankan Seluruh Pipeline End-to-End
Perintah berikut memuat `data/raw/komdigi_hoaks.csv`, menjalankan preprocessing anti-leakage, menghasilkan seluruh grafik EDA, melatih serta mengevaluasi 5 algoritma ML, dan menjalankan NMF Topic Modeling:
```bash
python3 run_pipeline.py --config config.yaml
```
Output yang dihasilkan:
- Data terproses: `data/processed/komdigi_hoaks_clean.csv`
- Grafik resolusi tinggi: `results/figures/fig1_*.png` hingga `fig5_*.png`
- Metrik terstruktur: `results/metrics/model_comparison.csv`, `modeling_results.json`, `eda_summary.json`, `topic_modeling_results.json`
- Model terlatih: `results/models/best_model_pipeline.joblib` dan `best_model_full_2018_2023.joblib`

### 2. Menjalankan Unit Test
```bash
python3 -m unittest discover -s tests -v
```

### 3. Membuka Jupyter Notebook Interaktif
```bash
jupyter notebook notebooks/01_eksplorasi_dan_eksperimen_ml.ipynb
```

## Panduan Inisialisasi Git & Unggah ke GitHub

Karena file dataset asli `data/raw/komdigi_hoaks.csv` berukuran **46,93 MB** (mendekati ambang peringatan 50 MB GitHub), repository ini sudah dilengkapi `.gitattributes` untuk **Git LFS**.

```bash
git init
git lfs install          # Opsional namun direkomendasikan untuk file CSV besar
git add .
git commit -m "Initial commit: Proyek UAS Pembelajaran Mesin - Klasifikasi Hoaks Komdigi"
git branch -M main
git remote add origin https://github.com/<username>/<nama-repo>.git
git push -u origin main
```

## Deliverable UAS yang Disertakan

1. **Source Code:** Seluruh modul `src/`, `run_pipeline.py`, `notebooks/01_eksplorasi_dan_eksperimen_ml.ipynb`, dan `tests/`.
2. **Dataset & Dokumentasi:** `data/raw/komdigi_hoaks.csv` (asli tanpa perubahan) dan `data/README.md`.
3. **Artikel Jurnal (PDF):** `docs/artikel_jurnal_uas_pembelajaran_mesin.pdf`.
4. **Slide Presentasi (PPTX):** `docs/presentasi_uas_pembelajaran_mesin.pptx`.
