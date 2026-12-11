"""Preprocessing teks bahasa Indonesia, normalisasi label, dan pencegahan data leakage."""

import re
from typing import Tuple
import pandas as pd

# Daftar stopword bahasa Indonesia yang umum pada korpus berita & klarifikasi
INDONESIAN_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "pada", "dalam", "untuk", "dengan", "adalah",
    "ini", "itu", "tersebut", "atau", "juga", "tidak", "akan", "oleh", "sebagai",
    "bahwa", "telah", "dapat", "ada", "bisa", "lebih", "saat", "sudah", "seperti",
    "namun", "tetapi", "karena", "jika", "agar", "secara", "masih", "hingga", "sampai",
    "melalui", "antara", "serta", "hanya", "harus", "bagi", "tentang", "atas", "bukan",
    "sangat", "terhadap", "menjadi", "belum", "setelah", "sebelum", "ketika", "sementara",
    "merupakan", "terdapat", "sehingga", "maupun", "yakni", "yaitu", "para", "semua",
    "setiap", "lain", "lainnya", "beberapa", "banyak", "sedang", "pernah", "selama",
    "lagi", "pun", "saja", "bahkan", "maka", "lalu", "kemudian", "ia", "dia",
    "mereka", "kami", "kita", "anda", "saya", "nya", "terjadi", "dilakukan", "memiliki",
    "mengatakan", "menjelaskan", "menyebutkan", "menyatakan", "mengungkapkan", "sebuah",
    "suatu", "satu", "dua", "tiga", "tahun", "bulan", "hari", "orang", "hal", "waktu",
    "baru", "lama", "besar", "kecil", "tinggi", "rendah", "baik", "benar", "salah",
    "penjelasan", "faktanya", "fakta", "beredar", "unggahan", "informasi", "klaim",
    "narasi", "media", "sosial", "dilansir", "dikutip", "berdasarkan", "hasil",
    "penelusuran", "cek", "artikel", "berita", "konten", "terkait", "mengeklaim",
    "mengklaim", "mengenai", "pihak", "resmi", "terlihat", "menampilkan",
    "memperlihatkan", "sejumlah", "berisi", "berupa", "tersebar", "com", "www", "http", "https",
}

# Kata eksplisit label yang dihapus untuk mencegah data leakage
LEAKAGE_TERMS = {
    "hoaks", "hoax", "hoak", "disinformasi", "misinformasi",
    "disnformasi", "dinsinformasi", "disinfomasi", "disinfpormasi",
    "disinformaasi", "disinforamsi", "kategori", "klarifikasi",
}

TITLE_PREFIX_PATTERN = re.compile(r"^\s*\[([^\]]+)\]\s*")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
CATEGORY_INLINE_PATTERN = re.compile(
    r"kategori\s*:\s*(?:hoaks|hoax|hoak|disinformasi|misinformasi|fitnah|penipuan)?",
    flags=re.IGNORECASE,
)
LINK_COUNTER_TAIL_PATTERN = re.compile(
    r"link\s*counter\s*:.*",
    flags=re.IGNORECASE | re.DOTALL,
)
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]+")
WHITESPACE_PATTERN = re.compile(r"\s+")


def extract_and_normalize_label(title: str) -> str:
    """Mengekstrak prefix kurung siku pada judul dan menormalkannya ke HOAKS / DISINFORMASI / LAINNYA."""
    if not isinstance(title, str):
        return "LAINNYA"
    match = TITLE_PREFIX_PATTERN.match(title)
    if not match:
        return "LAINNYA"
    raw_prefix = match.group(1).strip().upper()
    if raw_prefix in {"HOAKS", "HOAK"}:
        return "HOAKS"
    if raw_prefix.startswith("DIS") or raw_prefix == "DINSINFORMASI":
        return "DISINFORMASI"
    return "LAINNYA"


def strip_title_prefix(title: str) -> str:
    """Menghapus tag prefix seperti [HOAKS] atau [DISINFORMASI] dari judul."""
    if not isinstance(title, str):
        return ""
    return TITLE_PREFIX_PATTERN.sub("", title).strip()


def strip_body_leakage(body_text: str) -> str:
    """Menghapus frasa 'Kategori: <label>' (di awal maupun akhir) serta memotong bagian 'Link Counter: ...'."""
    if not isinstance(body_text, str):
        return ""
    cleaned = LINK_COUNTER_TAIL_PATTERN.sub(" ", body_text)
    cleaned = CATEGORY_INLINE_PATTERN.sub(" ", cleaned)
    cleaned = URL_PATTERN.sub(" ", cleaned)
    return WHITESPACE_PATTERN.sub(" ", cleaned).strip()


def clean_indonesian_text(text: str, remove_leakage_terms: bool = True) -> str:
    """Case folding, penghapusan URL/angka/tanda baca, stopword removal, dan anti-leakage."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    tokens = []
    for tok in text.split():
        if len(tok) <= 2:
            continue
        if tok in INDONESIAN_STOPWORDS:
            continue
        if remove_leakage_terms and tok in LEAKAGE_TERMS:
            continue
        tokens.append(tok)
    return " ".join(tokens)


def preprocess_dataframe(
    df: pd.DataFrame,
    remove_leakage_terms: bool = True,
    min_tokens: int = 5,
) -> Tuple[pd.DataFrame, dict]:
    """Menjalankan preprocessing end-to-end dan mengembalikan DataFrame bersih beserta ringkasan statistik."""
    work = df.copy()
    work["published_at_dt"] = pd.to_datetime(work["published_at"], errors="coerce")
    work["year"] = work["published_at_dt"].dt.year
    work["month"] = work["published_at_dt"].dt.to_period("M").astype(str)

    # Ekstrak target label dari prefix judul
    work["label"] = work["title"].apply(extract_and_normalize_label)
    work["title_no_prefix"] = work["title"].apply(strip_title_prefix)
    work["body_no_leakage"] = work["body_text"].fillna("").apply(strip_body_leakage)

    # Fitur teks gabungan (judul bersih + isi bersih tanpa Kategori/Link Counter)
    work["raw_combined"] = work["title_no_prefix"] + " " + work["body_no_leakage"]
    work["clean_text"] = work["raw_combined"].apply(
        lambda t: clean_indonesian_text(t, remove_leakage_terms=remove_leakage_terms)
    )
    work["token_count"] = work["clean_text"].apply(lambda t: len(t.split()) if t else 0)
    work["char_count_raw"] = work["body_text"].fillna("").str.len()
    work["title_word_count"] = work["title_no_prefix"].str.split().str.len()

    total_rows = len(work)
    valid_mask = work["token_count"] >= min_tokens
    dropped_short = int((~valid_mask).sum())
    work = work.loc[valid_mask].reset_index(drop=True)

    stats = {
        "total_raw_rows": int(total_rows),
        "dropped_short_or_empty_rows": dropped_short,
        "retained_clean_rows": int(len(work)),
        "label_distribution_all": work["label"].value_counts().to_dict(),
        "date_min": str(work["published_at_dt"].min()),
        "date_max": str(work["published_at_dt"].max()),
        "avg_token_count": round(float(work["token_count"].mean()), 2),
        "median_token_count": float(work["token_count"].median()),
    }
    return work, stats
