"""Unit test untuk modul preprocessing dan pencegahan data leakage."""

import unittest
from src.preprocessing import (
    clean_indonesian_text,
    extract_and_normalize_label,
    strip_body_leakage,
    strip_title_prefix,
)


class TestPreprocessing(unittest.TestCase):
    def test_extract_and_normalize_label(self) -> None:
        self.assertEqual(extract_and_normalize_label("[HOAKS] Bantuan Dana Palsu"), "HOAKS")
        self.assertEqual(extract_and_normalize_label("[HOAK] Typo Label"), "HOAKS")
        self.assertEqual(extract_and_normalize_label("[DISINFORMASI] Video Suntingan"), "DISINFORMASI")
        self.assertEqual(extract_and_normalize_label("[DISNFORMASI] Typo Disinformasi"), "DISINFORMASI")
        self.assertEqual(extract_and_normalize_label("[MISINFORMASI] Contoh Lain"), "LAINNYA")
        self.assertEqual(extract_and_normalize_label("Tanpa Prefix"), "LAINNYA")

    def test_strip_title_prefix(self) -> None:
        self.assertEqual(
            strip_title_prefix("[DISINFORMASI] Foto Aktivitas Tambang"),
            "Foto Aktivitas Tambang",
        )

    def test_strip_body_leakage(self) -> None:
        raw = (
            "Penjelasan: Beredar video di Facebook. Faktanya tidak benar. "
            "Kategori: Disinformasi Link Counter: https://example.com/cekfakta"
        )
        cleaned = strip_body_leakage(raw)
        self.assertNotIn("Kategori:", cleaned)
        self.assertNotIn("Disinformasi", cleaned)
        self.assertNotIn("https://example.com", cleaned)

    def test_clean_indonesian_text_removes_leakage_terms(self) -> None:
        text = "Beredar hoaks dan disinformasi mengenai vaksin covid di Jakarta 2024"
        cleaned = clean_indonesian_text(text, remove_leakage_terms=True)
        tokens = cleaned.split()
        self.assertNotIn("hoaks", tokens)
        self.assertNotIn("disinformasi", tokens)
        self.assertIn("vaksin", tokens)
        self.assertIn("jakarta", tokens)


if __name__ == "__main__":
    unittest.main()
