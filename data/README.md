# Dokumentasi Dataset: `komdigi_hoaks.csv`

Dokumen ini merupakan dokumentasi resmi dataset yang digunakan dalam proyek **UAS Pembelajaran Mesin (SDT124307)**, Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jakarta.

## 1. Deskripsi Umum

- **Nama File:** `data/raw/komdigi_hoaks.csv`
- **Sumber Data:** Portal resmi klarifikasi hoaks Kementerian Komunikasi dan Digital Republik Indonesia (Komdigi, sebelumnya Kominfo) — `https://www.komdigi.go.id/berita/berita-hoaks`
- **Ukuran File:** 46,93 MB (49.213.729 byte)
- **Integritas File (SHA-256):** `745bdd6ffdfbed5f0cdd803f651cb098be014a2ff2532ec05b031df79739628e`
- **Jumlah Rekaman:** 16.674 baris, 13 kolom (0 baris duplikat penuh)
- **Rentang Temporal:** 6 Desember 2018 hingga 26 November 2026
- **Bahasa:** Bahasa Indonesia
- **Status Modifikasi:** File `data/raw/komdigi_hoaks.csv` dipertahankan **100% asli** tanpa perubahan apa pun. Seluruh hasil pembersihan disimpan terpisah pada `data/processed/komdigi_hoaks_clean.csv` saat notebook dijalankan.

## 2. Kamus Data (Data Dictionary)

| No | Nama Kolom | Tipe Data | Missing Value | Deskripsi |
|---:|---|---|---:|---|
| 1 | `id` | `int64` | 0 | Identifier numerik unik artikel klarifikasi Komdigi. |
| 2 | `url` | `object` | 0 | Tautan URL halaman detail artikel klarifikasi di situs Komdigi. |
| 3 | `title` | `object` | 0 | Judul artikel, umumnya diawali tag klasifikasi kurung siku seperti `[HOAKS]` atau `[DISINFORMASI]`. |
| 4 | `slug` | `object` | 0 | Slug URL ramah-baca yang diturunkan dari judul artikel. |
| 5 | `published_at` | `object` | 0 | Stempel waktu publikasi artikel (`YYYY-MM-DD HH:MM:SS`). |
| 6 | `view_count` | `int64` | 0 | Jumlah kumulatif tayangan halaman artikel (rentang 0 hingga 95.307; median 1.783). |
| 7 | `excerpt` | `object` | 15.534 | Ringkasan singkat artikel (sebagian besar kosong pada publikasi baru). |
| 8 | `body_html` | `object` | 0 | Isi lengkap artikel klarifikasi dalam format HTML mentah. |
| 9 | `body_text` | `object` | 2 | Isi lengkap artikel klarifikasi dalam format teks polos (berisi bagian `Penjelasan:`, verifikasi fakta, dan sering memuat `Kategori:` serta `Link Counter:`). |
| 10 | `main_image_url` | `object` | 37 | URL gambar utama (thumbnail) artikel klarifikasi. |
| 11 | `category` | `object` | 0 | Kategori kanal portal; seluruh 16.674 baris bernilai `Klarifikasi Hoaks`. |
| 12 | `tags` | `object` | 14.536 | Tag editorial tambahan (mayoritas kosong; 2.114 baris bertag `hoaks hari ini`). |
| 13 | `topics` | `object` | 0 | Label topik editorial baru sejak 2024: `Hoaks` (16.098), `Penipuan` (249), `Pejabat Publik` (124), `Masyarakat Digital` (102), `Program/Kebijakan` (51), dan `Kesehatan` (50). |

## 3. Catatan Metodologis & Temuan Kualitas Data

1. **Normalisasi Label Target:** Label biner `HOAKS` vs. `DISINFORMASI` diekstrak dari prefix kurung siku pada kolom `title`, termasuk koreksi variasi penulisan (typo minor seperti `[HOAK]`, `[DISNFORMASI]`, `[DINSINFORMASI]`, `[DISINFOMASI]`).
2. **Pencegahan Data Leakage:** Sebanyak 88,6% rekaman pada `body_text` menyertakan label eksplisit seperti `Kategori: Disinformasi` atau `Kategori: Hoaks` serta URL sumber pada `Link Counter:`. Pada Tahap `03 — Data Preprocessing` di `notebooks/UAS_Pembelajaran_Mesin_Komdigi_Hoaks.ipynb`, prefix judul, frasa `Kategori: <label>`, bagian `Link Counter:`, serta kata eksplisit label (`hoaks`, `hoax`, `disinformasi`, `misinformasi`) dihapus sepenuhnya agar model hanya belajar dari substansi narasi.
3. **Pergeseran Taksonomi Editorial (2024–2026):** Pada periode 2018–2023, Komdigi membedakan secara aktif antara `[HOAKS]` (6.875 dokumen bersih) dan `[DISINFORMASI]` (5.229 dokumen bersih). Mulai 2024 hingga 2026, seluruh 4.523 dokumen baru menggunakan label seragam `[HOAKS]`. Oleh karena itu, pelatihan klasifikasi terbimbing dilakukan secara terkontrol pada periode 2018–2023, sedangkan data 2024–2026 digunakan untuk analisis *retro-labeling* dan pemodelan topik lintas periode.
