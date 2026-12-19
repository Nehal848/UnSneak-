"""Edge-case pytest suite for src/parser.py and src/analyzer.py."""

from __future__ import annotations

import os
import pytest
import pymupdf as fitz

from src.analyzer import SAFE_LABEL, ClauseAnalyzer
from src.parser import extract_text, parse_contract

os.environ.setdefault("HF_HUB_OFFLINE", "1")


@pytest.fixture(scope="module")
def analyzer() -> ClauseAnalyzer:
    """Shared CPU ClauseAnalyzer instance for edge-case tests."""
    return ClauseAnalyzer(device="cpu")


def test_empty_and_corrupt_pdf(analyzer: ClauseAnalyzer) -> None:
    """Edge case 1: Empty PDFs and corrupt PDF bytes should fail gracefully or return empty."""
    # Empty 1-page PDF (no text)
    doc = fitz.open()
    doc.new_page()
    empty_pdf_bytes = doc.tobytes()
    doc.close()

    assert extract_text(empty_pdf_bytes).strip() == ""
    assert parse_contract(empty_pdf_bytes) == []
    report = analyzer.analyze_contract(empty_pdf_bytes)
    assert report["fairness_score"] == 100
    assert report["total_clauses"] == 0
    assert report["flagged_count"] == 0

    # 0-byte input
    assert parse_contract(b"") == []

    # Corrupt PDF header + garbage payload
    corrupt_pdf = b"%PDF-1.7\n%corrupted-binary-stream-not-a-valid-xref"
    with pytest.raises(ValueError):
        parse_contract(corrupt_pdf)


def test_negation_trap_clause(analyzer: ClauseAnalyzer) -> None:
    """Edge case 2: Negation trap like 'We do NOT sell your data to third parties' must not be flagged."""
    negation_clause = (
        "We do NOT sell your data to third parties under any circumstances, "
        "we never rent or trade your personal information to data brokers or "
        "advertisers, and we do not track your browsing activity across external "
        "websites or third-party mobile applications."
    )
    result = analyzer.classify_clause(negation_clause)
    assert result["is_flagged"] is False, (
        f"Negation trap was falsely flagged as {result['label']} ({result['confidence']}): {result}"
    )
    assert result["label"] == SAFE_LABEL


def test_long_5000_word_document(analyzer: ClauseAnalyzer) -> None:
    """Edge case 3: A ~5,000-word contract should parse into bounded clauses and analyze cleanly."""
    base_paragraph = (
        "You retain full ownership of all documents, files, and content you upload "
        "to the platform, and we process your account data solely to provide "
        "requested cloud synchronization, backup, and customer support services "
        "in accordance with applicable privacy laws and transparent security standards. "
    )
    # 40 words * 5 sentences = 200 words per paragraph; 25 paragraphs = 5,000 words
    long_paragraph = " ".join(base_paragraph.strip() for _ in range(5))
    long_doc = "\n\n".join(long_paragraph for _ in range(25))
    assert len(long_doc.split()) >= 5000

    clauses = parse_contract(long_doc, min_words=40, max_words=300)
    assert len(clauses) == 25
    for clause in clauses:
        wc = len(clause.split())
        assert 40 <= wc <= 300

    report = analyzer.analyze_clauses(clauses)
    assert report["total_clauses"] == len(clauses)
    assert 0 <= report["fairness_score"] <= 100


def test_multiple_dark_patterns_in_one_sentence(analyzer: ClauseAnalyzer) -> None:
    """Edge case 4: A single sentence packing multiple dark patterns should be flagged."""
    multi_trap_sentence = (
        "By clicking continue, you agree that your subscription will automatically renew "
        "every year unless cancelled by certified mail, that we may sell your GPS location "
        "and browsing history to third-party data brokers, that our liability is capped at "
        "one dollar with a two-hundred-dollar early termination penalty, and that all "
        "disputes must be resolved exclusively through mandatory binding individual arbitration."
    )
    result = analyzer.classify_clause(multi_trap_sentence)
    assert result["is_flagged"] is True, f"Multi-dark-pattern sentence was not flagged: {result}"
    assert result["label"] != SAFE_LABEL
    assert isinstance(result["warning"], str) and len(result["warning"]) > 0
