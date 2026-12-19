"""Unit tests for src.parser."""

from pathlib import Path
import unittest

import pymupdf as fitz

from src.parser import clean_text, extract_text, parse_contract, split_into_clauses


SAMPLE_TOS_PATH = Path(__file__).parent / "sample_tos.txt"


class TestContractParser(unittest.TestCase):
    def test_clean_text_collapses_extra_whitespace(self) -> None:
        raw = "  Section   1.\t\tTerms  \r\n\r\n\r\n  Line   two \u00a0 here.  "
        cleaned = clean_text(raw)
        self.assertEqual(cleaned, "Section 1. Terms\n\nLine two here.")

    def test_split_sample_tos_into_valid_clauses(self) -> None:
        raw_text = SAMPLE_TOS_PATH.read_text(encoding="utf-8")
        clauses = parse_contract(raw_text, min_words=40, max_words=300)

        # Headings like "TERMS OF SERVICE" and "1. Acceptance of Terms" are < 40 words
        # and should be excluded; long Section 3 (> 300 words) should be split.
        self.assertGreaterEqual(len(clauses), 4)
        for clause in clauses:
            word_count = len(clause.split())
            self.assertGreaterEqual(word_count, 40, f"Clause too short ({word_count} words): {clause}")
            self.assertLessEqual(word_count, 300, f"Clause too long ({word_count} words): {clause}")

        joined = " ".join(clauses)
        self.assertIn("NovaCloud", joined)
        self.assertIn("binding individual arbitration", joined)
        self.assertIn("indirect, incidental, special", joined)

    def test_extract_and_parse_pdf_bytes(self) -> None:
        sample_text = SAMPLE_TOS_PATH.read_text(encoding="utf-8")

        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 540, 750), sample_text, fontsize=9)
        pdf_bytes = doc.tobytes()
        doc.close()

        extracted = extract_text(pdf_bytes)
        self.assertIn("NovaCloud", extracted)

        clauses = parse_contract(pdf_bytes, min_words=40, max_words=300)
        self.assertGreaterEqual(len(clauses), 4)
        for clause in clauses:
            word_count = len(clause.split())
            self.assertGreaterEqual(word_count, 40)
            self.assertLessEqual(word_count, 300)


if __name__ == "__main__":
    unittest.main()
