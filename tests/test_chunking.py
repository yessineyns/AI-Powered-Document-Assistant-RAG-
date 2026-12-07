"""Tests for text chunking."""

import pytest

from app.chunking import chunk_pages, split_text


def make_words(count: int) -> str:
    """Create a text of numbered words: 'word0 word1 word2 ...'."""
    return " ".join(f"word{i}" for i in range(count))


def test_short_text_gives_a_single_chunk():
    assert split_text("A short sentence.", chunk_size=100, overlap=10) == ["A short sentence."]


def test_empty_or_whitespace_text_gives_no_chunks():
    assert split_text("", chunk_size=100, overlap=10) == []
    assert split_text("   \n\t ", chunk_size=100, overlap=10) == []


def test_chunks_respect_the_maximum_size():
    chunks = split_text(make_words(500), chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_consecutive_chunks_overlap():
    chunks = split_text(make_words(500), chunk_size=200, overlap=40)
    for previous, current in zip(chunks, chunks[1:]):
        # The first word of each chunk also appears in the previous chunk.
        first_word = current.split()[0]
        assert first_word in previous.split()


def test_no_text_is_lost():
    text = make_words(300)
    chunks = split_text(text, chunk_size=150, overlap=30)
    words_in_chunks = set(" ".join(chunks).split())
    assert words_in_chunks == set(text.split())


def test_words_are_not_cut_in_half():
    text = make_words(300)
    valid_words = set(text.split())
    for chunk in split_text(text, chunk_size=150, overlap=30):
        assert set(chunk.split()) <= valid_words


def test_line_breaks_are_normalized():
    assert split_text("Line one\nline two\n\nline three", chunk_size=100, overlap=10) == [
        "Line one line two line three"
    ]


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_raise_error(size, overlap):
    with pytest.raises(ValueError):
        split_text("some text", chunk_size=size, overlap=overlap)


def test_chunk_pages_keeps_page_numbers_and_metadata():
    pages = [
        {"page": 1, "text": "Intro to databases."},
        {"page": 3, "text": "Normal forms explained."},
    ]
    chunks = chunk_pages(pages, filename="db.pdf", document_id="doc1")

    assert len(chunks) == 2
    assert chunks[0]["id"] == "doc1-0"
    assert chunks[0]["text"] == "Intro to databases."
    assert chunks[0]["metadata"] == {
        "document_id": "doc1", "filename": "db.pdf", "page": 1, "chunk_index": 0,
    }
    assert chunks[1]["metadata"]["page"] == 3
    assert chunks[1]["metadata"]["chunk_index"] == 1


def test_chunk_ids_are_unique_across_pages():
    pages = [{"page": n, "text": make_words(400)} for n in (1, 2)]
    chunks = chunk_pages(pages, filename="long.pdf", document_id="doc2")
    ids = [chunk["id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
