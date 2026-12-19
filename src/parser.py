"""Contract text extraction, cleaning, and legal clause segmentation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import BinaryIO, Union

import pymupdf as fitz

ContractSource = Union[str, Path, bytes, bytearray, BinaryIO]

_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9("\'\u201c])')


def _is_pdf_path(value: str) -> bool:
    """Return True if *value* looks like an existing PDF file path."""
    if not value or "\n" in value or "\r" in value or len(value) > 260:
        return False
    try:
        path = Path(value)
        return path.suffix.lower() == ".pdf" and path.is_file()
    except OSError:
        return False


def _open_pdf(*args: object, **kwargs: object) -> fitz.Document:
    """Open a PyMuPDF document, raising ValueError on corrupt/invalid PDFs."""
    try:
        return fitz.open(*args, **kwargs)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted PDF file: {exc}") from exc


def _extract_pdf_document(doc: fitz.Document) -> str:
    """Extract text from all pages of an open PyMuPDF document."""
    pages: list[str] = []
    try:
        for page in doc:
            page_text = page.get_text("text")
            if page_text:
                pages.append(page_text)
    except Exception as exc:
        raise ValueError(f"Failed to read PDF content: {exc}") from exc
    finally:
        doc.close()
    return "\n\n".join(pages)


def extract_text(source: ContractSource) -> str:
    """Extract raw text from a PDF file/bytes/stream or a raw string.

    Args:
        source: A PDF file path (`str` or `Path`), raw contract text (`str`),
            raw PDF `bytes`/`bytearray`, or a binary file-like object (e.g.
            Streamlit's `UploadedFile`).

    Returns:
        Extracted raw text.
    """
    if isinstance(source, Path):
        if source.suffix.lower() == ".pdf":
            return _extract_pdf_document(_open_pdf(str(source)))
        return source.read_text(encoding="utf-8")

    if isinstance(source, (bytes, bytearray)):
        if bytes(source[:4]) == b"%PDF":
            return _extract_pdf_document(_open_pdf(stream=bytes(source), filetype="pdf"))
        return bytes(source).decode("utf-8", errors="replace")

    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if isinstance(data, str):
            return data
        if bytes(data[:4]) == b"%PDF":
            return _extract_pdf_document(_open_pdf(stream=bytes(data), filetype="pdf"))
        return bytes(data).decode("utf-8", errors="replace")

    if isinstance(source, str):
        if _is_pdf_path(source):
            return _extract_pdf_document(_open_pdf(source))
        return source

    raise TypeError(f"Unsupported contract source type: {type(source).__name__}")


def clean_text(text: str) -> str:
    """Normalize line endings and collapse extra whitespace while keeping paragraphs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")

    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _word_count(text: str) -> int:
    return len(text.split())


def _chunk_oversized_sentence(sentence: str, min_words: int, max_words: int) -> list[str]:
    """Split a single sentence exceeding *max_words* into bounded word chunks."""
    words = sentence.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk_words = words[start:end]
        if len(chunk_words) < min_words and chunks:
            prev_words = chunks[-1].split()
            if len(prev_words) + len(chunk_words) <= max_words:
                chunks[-1] = " ".join(prev_words + chunk_words)
                break
        if len(chunk_words) >= min_words:
            chunks.append(" ".join(chunk_words))
        start = end
    return chunks


def _split_long_paragraph(paragraph: str, min_words: int, max_words: int) -> list[str]:
    """Split a paragraph longer than *max_words* into sentence-based clauses."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    clauses: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for sentence in sentences:
        s_words = _word_count(sentence)
        if s_words > max_words:
            if current_parts:
                candidate = " ".join(current_parts)
                if _word_count(candidate) >= min_words:
                    clauses.append(candidate)
                current_parts = []
                current_words = 0
            clauses.extend(_chunk_oversized_sentence(sentence, min_words, max_words))
            continue

        if current_words + s_words <= max_words:
            current_parts.append(sentence)
            current_words += s_words
            if current_words >= min_words:
                # Keep accumulating only if next sentence would still keep it balanced;
                # flushing once we hit min_words yields finer-grained clauses, while
                # staying well within [min_words, max_words].
                clauses.append(" ".join(current_parts))
                current_parts = []
                current_words = 0
        else:
            if current_parts and current_words >= min_words:
                clauses.append(" ".join(current_parts))
            current_parts = [sentence]
            current_words = s_words

    if current_parts:
        leftover = " ".join(current_parts)
        leftover_words = _word_count(leftover)
        if leftover_words >= min_words:
            clauses.append(leftover)
        elif clauses and _word_count(clauses[-1]) + leftover_words <= max_words:
            clauses[-1] = f"{clauses[-1]} {leftover}"

    return clauses


def split_into_clauses(
    text: str,
    min_words: int = 40,
    max_words: int = 300,
) -> list[str]:
    """Split cleaned contract text into individual legal clauses.

    Each returned clause is a paragraph or sentence group whose word count falls
    within ``[min_words, max_words]``.

    Args:
        text: Contract text (cleaned or raw; will be cleaned before splitting).
        min_words: Minimum word count for a clause (default: 40).
        max_words: Maximum word count for a clause (default: 300).

    Returns:
        List of extracted legal clause strings.
    """
    if min_words < 1 or max_words < min_words:
        raise ValueError("Require 1 <= min_words <= max_words")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    raw_paragraphs = re.split(r"\n{2,}", cleaned)
    clauses: list[str] = []

    for raw_para in raw_paragraphs:
        paragraph = re.sub(r"\s+", " ", raw_para).strip()
        if not paragraph:
            continue

        wc = _word_count(paragraph)
        if min_words <= wc <= max_words:
            clauses.append(paragraph)
        elif wc > max_words:
            clauses.extend(_split_long_paragraph(paragraph, min_words, max_words))
        # Paragraphs shorter than min_words (e.g., section headings) are skipped.

    return clauses


def parse_contract(
    source: ContractSource,
    min_words: int = 40,
    max_words: int = 300,
) -> list[str]:
    """Extract text from *source*, clean whitespace, and return legal clauses."""
    raw_text = extract_text(source)
    return split_into_clauses(raw_text, min_words=min_words, max_words=max_words)
