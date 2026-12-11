# Klasifikasi Biner Hoaks vs. Disinformasi dan Pemetaan Topik Laporan Klarifikasi Komdigi (2018–2026)

Repository proyek **Ujian Akhir Semester (UAS) Pembelajaran Mesin (SDT124307)** — Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jakarta (Semester Ganjil TA 2026/2027, Dosen Pengampu: Muhammad Adrezo, S.Kom., M.Sc.).

## 1. Ringkasan Rancangan Penelitian

Proyek ini berfokus pada **klasifikasi biner jenis gangguan informasi (`HOAKS` vs. `DISINFORMASI`)** menggunakan arsip resmi klarifikasi Kementerian Komunikasi dan Digital Republik Indonesia (`data/raw/komdigi_hoaks.csv`), bukan klasifikasi hoaks vs. fakta karena seluruh artikel dalam korpus merupakan laporan klarifikasi terhadap informasi palsu/menyesatkan. Variabel input utama adalah gabungan teks judul yang telah dibersihkan (`title`) dan isi narasi klarifikasi (`body_text`).

**Pemisahan Fakta Dataset, Asumsi, dan Rekomendasi:**
- **Fakta Dataset:** 16.674 artikel (6 Des 2018 – 26 Nov 2026), 13 kolom, 0 duplikat penuh; *missing value* sangat tinggi pada `excerpt` (93,16%) dan `tags` (87,18%); kebocoran label eksplisit pada `body_text` (`Kategori:` 88,6%; `Link Counter:` 99,5%), `slug` (99,7%), dan `url` (100,0%); serta penyeragaman label menjadi `[HOAKS]` pada periode 2024–2026 (0 `[DISINFORMASI]`).
- **Asumsi Metodologis:** Label kurung siku pada periode 2018–2023 (*N* = 12.104: 6.875 `HOAKS`, 5.229 `DISINFORMASI`) adalah *ground truth* editorial yang valid; penghapusan seluruh penanda label eksplisit memaksa model belajar hanya dari substansi narasi.
- **Rekomendasi Model Utama:** **IndoBERT fine-tuned** (`indobenchmark/indobert-base-p1`) apabila tersedia GPU; pada lingkungan **CPU**, **Linear SVM dengan TF-IDF** ditetapkan sebagai model utama dan IndoBERT sebagai pembanding opsional (tanpa mengarang metrik IndoBERT).

Seluruh kode disusun secara **satu kesatuan (*self-contained*)** di dalam satu Jupyter Notebook (`notebooks/UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb`) mengikuti **7 tahapan Machine Learning Workflow** (`01 Data Collecting` → `02 EDA` → `03 Data Preprocessing` → `04 Model Training` → `05 Model Evaluation` → `06 Deployment` → `07 Monitoring`).

## 2. Checklist Preprocessing Anti-Leakage

| No | Langkah Pembersihan | Alasan & Dampak |
|---:|---|---|
| 1 | Eliminasi kolom `excerpt` (93,16% kosong) dan `tags` (87,18% kosong) | Menghindari fitur sangat jarang (*sparse*) yang bias terhadap periode publikasi tertentu. |
| 2 | Eliminasi kolom `slug`, `url`, `body_html`, `main_image_url` | `slug` (99,7%) dan `url` (100%) mengandung kata kunci eksplisit label (*target leakage*). |
| 3 | Hapus prefix label kurung siku pada `title` (`[HOAKS]`, `[DISINFORMASI]`, beserta typo) | Prefix adalah sumber label target; jika dibiarkan, model hanya menyalin label. |
| 4 | Hapus frasa template `Kategori: <label>` dan potongan `Link Counter: ...` + URL | Mencegah kebocoran jawaban langsung (`Kategori:` 88,6%) dan tautan eksternal (`Link Counter:` 99,5%). |
| 5 | Normalisasi teks Indonesia & hapus kata kunci eksplisit label (`hoaks`, `hoax`, `disinformasi`, `misinformasi`, `kategori`, `klarifikasi`) | Memastikan perbandingan adil dengan pipeline preprocessing identik untuk semua model. |
| 6 | Stratified Train-Test Split (80:20) & Stratified 5-Fold Cross-Validation | Menjaga proporsi kelas `HOAKS` vs. `DISINFORMASI` konsisten di seluruh lipatan evaluasi. |

## 3. Rancangan Eksperimen Komparatif & Perbandingan Kualitatif Model

| Model | Representasi Fitur | Kelebihan | Kelemahan | Komputasi | Interpretabilitas |
|---|---|---|---|---|---|
| **IndoBERT Fine-Tuned** *(Utama jika GPU / Opsional CPU)* | Contextual Subword Embeddings | Menangkap konteks semantik, negasi, dan nuansa pragmatik bahasa Indonesia | Lambat tanpa GPU, memori besar, *black-box* | Tinggi (GPU) | Rendah |
| **Linear SVM (TF-IDF)** *(Model Utama pada CPU)* | TF-IDF (15.000 fitur, 1–2 gram) | Sangat kuat pada teks dimensi tinggi & *sparse*, margin optimal, cepat | Tidak menangkap konteks kalimat panjang | Rendah (CPU) | Tinggi |
| **Logistic Regression (Balanced)** | TF-IDF (15.000 fitur, 1–2 gram) | Probabilitas terkalibrasi alami, `class_weight="balanced"`, bobot fitur jelas | Batas keputusan linear | Rendah (CPU) | Sangat Tinggi |
| **Multinomial Naive Bayes** | TF-IDF (15.000 fitur, 1–2 gram) | *Baseline* probabilistik sangat cepat | Asumsi independensi fitur kuat | Sangat Rendah | Tinggi |
| **Random Forest (TF-IDF + SVD)** | TF-IDF → `TruncatedSVD(150)` | Menangkap interaksi non-linear antar komponen laten | Reduksi SVD dapat kehilangan sinyal kata jarang | Menengah (CPU) | Sedang |

## 4. Hasil Eksperimen & Daftar Metrik Evaluasi

| Algoritma (CPU — Pipeline TF-IDF Identik) | CV 5-Fold F1-Macro | Hold-out Accuracy | Hold-out F1-Macro | Hold-out F1-Weighted | Hold-out ROC-AUC | Hold-out PR-AUC | Temporal 2023 F1-Macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linear SVM (TF-IDF)** *(Model Utama CPU)* | 0,7514 | **0,7584** | **0,7549** | **0,7589** | 0,8459 | 0,7957 | 0,7710 |
| **Logistic Regression (Balanced)** | **0,7515** | 0,7518 | 0,7514 | 0,7527 | **0,8493** | **0,7990** | **0,7779** |
| Random Forest (TF-IDF + SVD) | 0,7254 | 0,7224 | 0,7216 | 0,7237 | 0,8214 | 0,7495 | 0,7637 |
| Multinomial Naive Bayes | 0,7288 | 0,7150 | 0,7149 | 0,7143 | 0,8211 | 0,7612 | 0,7730 |

*Catatan: IndoBERT (`indobenchmark/indobert-base-p1`) disediakan sebagai blok opsional GPU pada notebook dan tidak dieksekusi pada lingkungan CPU agar seluruh angka di atas 100% faktual hasil eksperimen.*

**Interpretasi Metrik Evaluasi:**
- **Accuracy:** Proporsi prediksi benar keseluruhan (75,84% pada Linear SVM).
- **Precision & Recall (Macro/Weighted):** Ketepatan prediksi positif dan kelengkapan deteksi kelas `DISINFORMASI` vs. `HOAKS`.
- **F1-Macro & F1-Weighted:** Keseimbangan Precision–Recall dengan bobot setara antar kelas (`0,7549`) dan bobot proporsi sampel (`0,7589`).
- **ROC-AUC (`0,8459`) & PR-AUC (`0,7957`):** Daya pisah probabilitas lintas ambang (*threshold*) serta *trade-off* Precision–Recall pada kelas `DISINFORMASI`.
- **Confusion Matrix & Error Analysis:** Dari 2.421 artikel uji, **271 kasus `DISINFORMASI` tertukar menjadi `HOAKS` (False Negative, 25,9%)** dan **314 kasus `HOAKS` tertukar menjadi `DISINFORMASI` (False Positive, 22,8%)**. Kesalahan dominan terjadi pada narasi yang memakai kata kunci penipuan/akun palsu namun berlabel `DISINFORMASI`, atau narasi visual tanpa kata penanda eksplisit (`keliru`, `melainkan`, `video`, `foto`).
- **Rekomendasi Perbaikan:** (1) *Fine-tuning* IndoBERT di GPU untuk menangkap konteks kalimat; (2) *threshold tuning* berbasis kurva Precision–Recall bila ingin menekan False Negative `DISINFORMASI`; (3) menambahkan fitur struktur paragraf/entitas (*NER*) serta *re-labeling* berkala pada data 2024–2026.

## 5. Opsi Cadangan Penelitian (Sudah Dieksekusi di Notebook)

1. **Klasifikasi Multi-Kelas Tema Isu (`topics`, 2024–2026):** Pada 576 artikel periode terbaru dengan 5 label tema spesifik (`Penipuan`: 249, `Pejabat Publik`: 124, `Masyarakat Digital`: 102, `Program/Kebijakan`: 51, `Kesehatan`: 50), `LinearSVC` + TF-IDF mencapai **5-Fold CV Accuracy `0,7812`**, **F1-Macro `0,7225`**, dan **F1-Weighted `0,7684`**.
2. **Topic Modeling Evolusi Tren dengan LDA (seluruh korpus 2018–2026):** Pemodelan 8 topik **Latent Dirichlet Allocation (LDA)** memetakan evolusi tema lintas tahun (tersimpan di `results/figures/fig5_topik_lda_evolusi.png`), dengan **BERTopic** sebagai opsi lanjutan pada GPU.

## 6. Struktur Direktori

```text
uas-pembelajaran-mesin-komdigi-hoaks/
├── .gitattributes                                  # Konfigurasi Git LFS untuk dataset CSV besar
├── .gitignore                                      # Pengecualian cache, venv, dan artefak sementara
├── LICENSE                                         # Lisensi MIT
├── README.md                                       # Dokumentasi & ringkasan rancangan penelitian
├── requirements.txt                                # Daftar dependensi Python (termasuk wordcloud)
├── data/
│   ├── README.md                                   # Dokumentasi kamus data & temuan kualitas dataset
│   ├── raw/
│   │   └── komdigi_hoaks.csv                       # Dataset asli Komdigi (16.674 baris, tidak dimodifikasi)
│   └── processed/
│       └── .gitkeep                                # Output data bersih hasil eksekusi notebook
├── notebooks/
│   └── UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb  # Notebook utama satu kesatuan (7 Tahap ML Workflow + Opsi Cadangan)
├── results/
│   ├── figures/                                    # 7 grafik PNG (distribusi, panjang teks, WordCloud, ROC & PR Curve, CM & fitur, LDA evolusi, monitoring drift)
│   ├── metrics/                                    # File CSV & JSON seluruh metrik evaluasi, error analysis, & monitoring
│   └── models/
│       └── .gitkeep                                # Artefak model .joblib hasil tahap Deployment di notebook
└── docs/
    ├── artikel_jurnal_uas_pembelajaran_mesin.pdf   # Artikel ilmiah lengkap (format jurnal PDF)
    └── presentasi_uas_pembelajaran_mesin.pptx      # Slide presentasi UAS (PowerPoint)
```

## 7. Instalasi, Cara Menjalankan, & Unggah ke GitHub

```bash
# 1. Ekstrak & masuk ke direktori
unzip uas-pembelajaran-mesin-komdigi-hoaks.zip
cd uas-pembelajaran-mesin-komdigi-hoaks

# 2. Buat virtual environment & instal dependensi
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Jalankan notebook (Kernel -> Restart & Run All)
jupyter notebook notebooks/UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb

# 4. Inisialisasi Git & push ke GitHub
git init
git lfs install
git add .
git commit -m "Initial commit: Proyek UAS Pembelajaran Mesin - Klasifikasi Hoaks vs Disinformasi Komdigi"
git branch -M main
git remote add origin https://github.com/<username>/<nama-repo>.git
git push -u origin main
```
