"""Tests for PDF validation and text extraction."""

import pytest

from app.pdf_processing import extract_pages, validate_pdf


# --- validate_pdf ---

def test_valid_pdf_passes_validation(make_pdf):
    validate_pdf("notes.pdf", make_pdf(["Hello"]))  # no exception means valid


def test_extension_check_is_case_insensitive(make_pdf):
    validate_pdf("NOTES.PDF", make_pdf(["Hello"]))


def test_rejects_non_pdf_extension(make_pdf):
    with pytest.raises(ValueError, match="Only PDF files"):
        validate_pdf("notes.txt", make_pdf(["Hello"]))


def test_rejects_empty_file():
    with pytest.raises(ValueError, match="empty"):
        validate_pdf("notes.pdf", b"")


def test_rejects_file_that_is_too_large(make_pdf):
    with pytest.raises(ValueError, match="too large"):
        validate_pdf("notes.pdf", make_pdf(["Hello"]), max_bytes=10)


def test_rejects_renamed_non_pdf_file():
    with pytest.raises(ValueError, match="not a valid PDF"):
        validate_pdf("fake.pdf", b"This is just a text file")


# --- extract_pages ---

def test_extracts_text_with_page_numbers(make_pdf):
    pdf = make_pdf(["Databases store data.", "Normalization removes redundancy."])
    pages = extract_pages(pdf)

    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert "Databases store data." in pages[0]["text"]
    assert pages[1]["page"] == 2
    assert "Normalization" in pages[1]["text"]


def test_blank_pages_are_skipped_but_numbering_is_kept(make_pdf):
    pdf = make_pdf(["First page", "", "Third page"])
    pages = extract_pages(pdf)

    assert [p["page"] for p in pages] == [1, 3]


def test_pdf_without_any_text_raises_error(make_pdf):
    pdf = make_pdf(["", ""])
    with pytest.raises(ValueError, match="No text could be extracted"):
        extract_pages(pdf)


def test_corrupted_pdf_raises_error():
    with pytest.raises(ValueError, match="could not be read"):
        extract_pages(b"%PDF-1.7 this is not really a pdf")
