"""Tests for the FastAPI endpoints.

`TestClient` calls the app directly in memory, so no server needs to run.
The database is temporary, embeddings are fake and the LLM is mocked.
"""

import pytest
from fastapi.testclient import TestClient

from app import llm_service
from app.llm_service import LLMError
from app.main import app

client = TestClient(app)

DATABASE_TEXT = "Normalization organizes tables to reduce redundancy."


@pytest.fixture(autouse=True)
def isolated_pipeline(temp_chroma, fake_embeddings):
    """Every test in this file gets an empty database and fake embeddings."""


@pytest.fixture
def mock_llm(monkeypatch):
    monkeypatch.setattr(llm_service, "generate", lambda messages: "It reduces redundancy [db.pdf, p. 1].")


def upload(make_pdf, filename="db.pdf", pages=(DATABASE_TEXT,)):
    pdf = make_pdf(list(pages))
    return client.post("/documents", files={"file": (filename, pdf, "application/pdf")})


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# --- documents ---

def test_upload_pdf(make_pdf):
    response = upload(make_pdf)

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "db.pdf"
    assert body["pages"] == 1
    assert body["chunks"] == 1


def test_upload_rejects_non_pdf():
    response = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400
    assert "Only PDF files" in response.json()["detail"]


def test_upload_rejects_pdf_without_text(make_pdf):
    response = upload(make_pdf, pages=("",))
    assert response.status_code == 400
    assert "No text" in response.json()["detail"]


def test_upload_rejects_too_large_file(make_pdf, monkeypatch):
    from app import main, pdf_processing

    # Lower the limit for this test instead of creating a 20 MB file.
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    monkeypatch.setattr(pdf_processing, "MAX_UPLOAD_BYTES", 100)

    response = upload(make_pdf)
    assert response.status_code == 400
    assert "too large" in response.json()["detail"]


def test_list_and_delete_documents(make_pdf):
    document_id = upload(make_pdf).json()["document_id"]

    listed = client.get("/documents").json()
    assert [d["document_id"] for d in listed] == [document_id]

    response = client.delete(f"/documents/{document_id}")
    assert response.status_code == 200
    assert response.json()["deleted_chunks"] == 1
    assert client.get("/documents").json() == []


def test_delete_unknown_document_returns_404():
    response = client.delete("/documents/unknown")
    assert response.status_code == 404


# --- search and ask ---

def test_search_returns_passages(make_pdf):
    upload(make_pdf)
    response = client.post("/search", json={"question": "What is normalization?"})

    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["filename"] == "db.pdf"
    assert result["page"] == 1
    assert DATABASE_TEXT in result["text"]


def test_ask_returns_answer_and_sources(make_pdf, mock_llm):
    upload(make_pdf)
    response = client.post("/ask", json={"question": "What is normalization?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "It reduces redundancy [db.pdf, p. 1]."
    assert body["sources"][0]["filename"] == "db.pdf"


def test_ask_rejects_blank_question():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400


def test_ask_rejects_missing_question():
    response = client.post("/ask", json={})
    assert response.status_code == 422  # rejected by Pydantic validation


def test_llm_errors_keep_their_status(make_pdf, monkeypatch):
    upload(make_pdf)

    def rate_limited(messages):
        raise LLMError("Too many requests right now.", status_code=429)

    monkeypatch.setattr(llm_service, "generate", rate_limited)

    response = client.post("/ask", json={"question": "What is normalization?"})
    assert response.status_code == 429
    assert response.json()["detail"] == "Too many requests right now."


def test_frontend_is_served_at_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "Document Assistant" in response.text

    assert client.get("/app.js").status_code == 200
    assert client.get("/style.css").status_code == 200
