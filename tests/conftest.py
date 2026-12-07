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
