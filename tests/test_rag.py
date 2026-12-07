"""Tests for the RAG pipeline (ingestion, prompt construction, answering).

The embedding model is replaced by `fake_embeddings` and the LLM by a mock,
so these tests are fast, free, and need no internet.
"""

import pytest

from app import llm_service, rag
from app.llm_service import LLMError

DATABASE_TEXT = "Normalization organizes tables to reduce redundancy and avoid update anomalies."
NETWORK_TEXT = "TCP is a transport protocol that guarantees reliable delivery of packets."


@pytest.fixture
def pipeline(temp_chroma, fake_embeddings):
    """An empty, isolated pipeline: temporary database and fake embeddings."""
    return rag


@pytest.fixture
def mock_llm(monkeypatch):
    """Replace llm_service.generate with a fake that records the messages it gets."""
    calls = []

    def fake_generate(messages):
        calls.append(messages)
        return "Normalization reduces redundancy [databases.pdf, p. 1]."

    monkeypatch.setattr(llm_service, "generate", fake_generate)
    return calls


# --- ingestion ---

def test_ingest_document_stores_chunks(pipeline, make_pdf):
    summary = pipeline.ingest_document("databases.pdf", make_pdf([DATABASE_TEXT, NETWORK_TEXT]))

    assert summary["filename"] == "databases.pdf"
    assert summary["pages"] == 2
    assert summary["chunks"] == 2
    assert len(summary["document_id"]) == 32

    documents = pipeline.vector_store.list_documents()
    assert documents[0]["document_id"] == summary["document_id"]


def test_ingest_rejects_unsupported_file(pipeline):
    with pytest.raises(ValueError, match="Only PDF files"):
        pipeline.ingest_document("notes.docx", b"not a pdf")


def test_ingest_rejects_pdf_without_text(pipeline, make_pdf):
    with pytest.raises(ValueError, match="No text could be extracted"):
        pipeline.ingest_document("scan.pdf", make_pdf([""]))


def test_ingest_keeps_only_the_file_name(pipeline, make_pdf):
    summary = pipeline.ingest_document("some/folder/notes.pdf", make_pdf([DATABASE_TEXT]))
    assert summary["filename"] == "notes.pdf"


# --- retrieval ---

def test_retrieve_finds_the_relevant_page(pipeline, make_pdf):
    pipeline.ingest_document("databases.pdf", make_pdf([DATABASE_TEXT]))
    pipeline.ingest_document("networks.pdf", make_pdf([NETWORK_TEXT]))

    results = pipeline.retrieve("How does normalization reduce redundancy?", top_k=1)

    assert results[0]["filename"] == "databases.pdf"
    assert results[0]["page"] == 1


def test_empty_question_is_rejected(pipeline):
    with pytest.raises(ValueError, match="cannot be empty"):
        pipeline.retrieve("   ")


# --- prompt construction ---

def test_build_prompt_contains_rules_passages_and_question():
    chunks = [
        {"text": DATABASE_TEXT, "filename": "databases.pdf", "page": 4},
        {"text": NETWORK_TEXT, "filename": "networks.pdf", "page": 9},
    ]
    messages = rag.build_prompt("What is normalization?", chunks)

    assert messages[0]["role"] == "system"
    assert "ONLY" in messages[0]["content"]
    assert rag.NOT_FOUND_ANSWER in messages[0]["content"]

    user_text = messages[1]["content"]
    assert messages[1]["role"] == "user"
    assert "Passage 1 [databases.pdf, p. 4]" in user_text
    assert "Passage 2 [networks.pdf, p. 9]" in user_text
    assert DATABASE_TEXT in user_text
    assert user_text.endswith("Question: What is normalization?")


# --- answering ---

def test_answer_question_returns_answer_and_sources(pipeline, make_pdf, mock_llm):
    pipeline.ingest_document("databases.pdf", make_pdf([DATABASE_TEXT]))

    result = pipeline.answer_question("What does normalization do?")

    assert result["answer"] == "Normalization reduces redundancy [databases.pdf, p. 1]."
    assert result["sources"][0]["filename"] == "databases.pdf"
    assert result["sources"][0]["page"] == 1
    assert "score" in result["sources"][0]
    # The retrieved passage was really sent to the LLM.
    assert DATABASE_TEXT in mock_llm[0][1]["content"]


def test_not_found_answer_is_passed_through(pipeline, make_pdf, monkeypatch):
    pipeline.ingest_document("databases.pdf", make_pdf([DATABASE_TEXT]))
    monkeypatch.setattr(llm_service, "generate", lambda messages: rag.NOT_FOUND_ANSWER)

    result = pipeline.answer_question("Who won the 2010 World Cup?")

    assert result["answer"] == rag.NOT_FOUND_ANSWER


def test_no_documents_skips_the_llm(pipeline, mock_llm):
    result = pipeline.answer_question("What is normalization?")

    assert result == {"answer": rag.NO_DOCUMENTS_ANSWER, "sources": []}
    assert mock_llm == []  # the LLM was never called


def test_llm_errors_are_not_hidden(pipeline, make_pdf, monkeypatch):
    pipeline.ingest_document("databases.pdf", make_pdf([DATABASE_TEXT]))

    def failing_generate(messages):
        raise LLMError("Too many requests right now.", status_code=429)

    monkeypatch.setattr(llm_service, "generate", failing_generate)

    with pytest.raises(LLMError) as info:
        pipeline.answer_question("What is normalization?")
    assert info.value.status_code == 429
