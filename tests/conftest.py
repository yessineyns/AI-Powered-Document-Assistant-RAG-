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


def fake_vector(text: str, size: int = 64) -> list[float]:
    """A tiny stand-in for the real embedding model.

    Each word adds 1 to one position of the vector (chosen by a hash of the
    word). Texts sharing words therefore get similar vectors, which is enough
    to test the pipeline quickly and without downloading the model.
    """
    import zlib

    vector = [0.0] * size
    for word in text.lower().split():
        word = word.strip(".,:;!?()\"'")
        if word:
            vector[zlib.crc32(word.encode()) % size] += 1.0
    return vector


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Replace the real embedding functions with `fake_vector`."""
    from app import embeddings

    monkeypatch.setattr(embeddings, "embed_texts", lambda texts: [fake_vector(t) for t in texts])
    monkeypatch.setattr(embeddings, "embed_query", lambda question: fake_vector(question))
