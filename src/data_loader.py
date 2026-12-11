"""Pemuatan dan validasi skema dataset asli komdigi_hoaks.csv."""

from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = [
    "id",
    "url",
    "title",
    "slug",
    "published_at",
    "view_count",
    "body_text",
    "category",
    "topics",
]


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Memuat dataset komdigi_hoaks.csv asli tanpa mengubah file sumber."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset asli tidak ditemukan di {path.resolve()}. "
            "Pastikan komdigi_hoaks.csv tersedia pada direktori data/raw/."
        )
    df = pd.read_csv(path, low_memory=False)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada dataset: {missing}")
    return df
