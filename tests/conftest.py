"""Shared test helpers (pytest loads this file automatically)."""

import pymupdf
import pytest


def create_pdf(page_texts: list[str]) -> bytes:
    """Build a PDF in memory with one page per string (an empty string = a blank page)."""
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            # insert_textbox wraps long text inside the rectangle.
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


@pytest.fixture
def make_pdf():
    """Give tests access to `create_pdf`."""
    return create_pdf


@pytest.fixture
def temp_chroma(tmp_path, monkeypatch):
    """Point the vector store at an empty temporary folder for one test.

    `monkeypatch` changes the setting only for the duration of the test, so
    tests never touch the real database in data/chroma.
    """
    from app import vector_store

    monkeypatch.setattr(vector_store, "CHROMA_DIR", str(tmp_path / "chroma"))
    return vector_store
