"""Tests for ChromaDB storage and vector similarity retrieval.

These tests use tiny hand-made 3-number vectors instead of the real model, so
they are fast and the expected nearest neighbour is obvious.
"""

import pytest


def make_chunk(doc_id, index, text, page=1, filename="notes.pdf"):
    return {
        "id": f"{doc_id}-{index}",
        "text": text,
        "metadata": {"document_id": doc_id, "filename": filename, "page": page, "chunk_index": index},
    }


@pytest.fixture
def filled_store(temp_chroma):
    """A store with two documents. Each chunk 'points' in a different direction."""
    temp_chroma.add_chunks(
        [
            make_chunk("db", 0, "Normalization removes redundancy.", page=4, filename="databases.pdf"),
            make_chunk("db", 1, "SQL joins combine tables.", page=7, filename="databases.pdf"),
            make_chunk("net", 0, "TCP guarantees delivery.", page=2, filename="networks.pdf"),
        ],
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
    return temp_chroma


def test_search_on_empty_store_returns_nothing(temp_chroma):
    assert temp_chroma.search([1.0, 0.0, 0.0], top_k=3) == []


def test_search_returns_the_closest_chunk_first(filled_store):
    results = filled_store.search([0.9, 0.1, 0.0], top_k=3)

    assert results[0]["text"] == "Normalization removes redundancy."
    assert results[0]["filename"] == "databases.pdf"
    assert results[0]["page"] == 4
    # Scores go from most similar to least similar.
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_score_is_cosine_similarity(filled_store):
    results = filled_store.search([1.0, 0.0, 0.0], top_k=1)
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-3)


def test_search_respects_top_k(filled_store):
    assert len(filled_store.search([1.0, 1.0, 1.0], top_k=2)) == 2


def test_top_k_larger_than_store_is_safe(filled_store):
    assert len(filled_store.search([1.0, 0.0, 0.0], top_k=50)) == 3


def test_list_documents_groups_chunks(filled_store):
    documents = filled_store.list_documents()

    assert documents == [
        {"document_id": "db", "filename": "databases.pdf", "chunks": 2, "pages": 2},
        {"document_id": "net", "filename": "networks.pdf", "chunks": 1, "pages": 1},
    ]


def test_delete_document_removes_only_its_chunks(filled_store):
    removed = filled_store.delete_document("db")

    assert removed == 2
    assert [d["document_id"] for d in filled_store.list_documents()] == ["net"]
    # The deleted chunks can no longer be found by search.
    results = filled_store.search([1.0, 0.0, 0.0], top_k=3)
    assert all(r["document_id"] == "net" for r in results)


def test_delete_unknown_document_returns_zero(filled_store):
    assert filled_store.delete_document("does-not-exist") == 0


def test_chunks_and_vectors_must_match(temp_chroma):
    with pytest.raises(ValueError):
        temp_chroma.add_chunks([make_chunk("x", 0, "text")], [])
