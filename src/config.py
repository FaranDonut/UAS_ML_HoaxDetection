"""Utilitas pemuatan konfigurasi YAML proyek."""

from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Membaca file konfigurasi YAML dan mengembalikannya sebagai dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
