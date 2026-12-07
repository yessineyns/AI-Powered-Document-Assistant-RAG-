"""FastAPI application: the REST API of the document assistant.

Run it with:  uvicorn app.main:app --reload
- The web page:            http://localhost:8000/
- Interactive API docs:    http://localhost:8000/docs

The endpoint functions are deliberately thin: they read the request, call the
pipeline (app/rag.py) or the vector store, and turn errors into HTTP responses.

They are normal `def` functions (not `async def`). Embedding text is heavy CPU
work, and FastAPI runs normal functions in a thread pool, so one slow request
does not block the whole server.
"""

import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import rag, vector_store
from app.config import FRONTEND_DIR, MAX_UPLOAD_BYTES, TOP_K
from app.llm_service import LLMError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI-Powered Document Assistant",
    description="Upload PDFs and ask questions about them (Retrieval-Augmented Generation).",
    version="1.0.0",
)


# --- Request and response shapes -------------------------------------------
# Pydantic models validate incoming JSON automatically (wrong or missing
# fields -> HTTP 422) and document the API on the /docs page.

class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["Explain normalization in databases."])
    top_k: int = Field(default=TOP_K, ge=1, le=20)


class Source(BaseModel):
    text: str
    document_id: str
    filename: str
    page: int
    score: float


class SearchResponse(BaseModel):
    results: list[Source]


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int


# --- Endpoints -------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    """Simple check that the backend is running."""
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentInfo, status_code=201)
def upload_document(file: UploadFile = File(...)) -> dict:
    """Upload one PDF: validate, extract, chunk, embed and store it."""
    # Read at most one byte more than the limit: enough to know the file is
    # too large without loading a huge file completely into memory.
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    try:
        return rag.ingest_document(file.filename or "", content)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/documents", response_model=list[DocumentInfo])
def get_documents() -> list[dict]:
    """List all uploaded documents."""
    return vector_store.list_documents()


@app.delete("/documents/{document_id}")
def remove_document(document_id: str) -> dict:
    """Delete a document and all of its vectors."""
    removed = vector_store.delete_document(document_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document_id": document_id, "deleted_chunks": removed}


@app.post("/search", response_model=SearchResponse)
def search_documents(request: QuestionRequest) -> dict:
    """Return the most relevant passages for a question, without calling the LLM."""
    try:
        return {"results": rag.retrieve(request.question, request.top_k)}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/ask", response_model=AskResponse)
def ask_question(request: QuestionRequest) -> dict:
    """Full RAG: retrieve passages, ask the LLM, return the answer and its sources."""
    try:
        return rag.answer_question(request.question, request.top_k)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except LLMError as error:
        raise HTTPException(status_code=error.status_code, detail=error.message)


# --- Frontend --------------------------------------------------------------
# Serve index.html, style.css and app.js from the same address as the API.
# Mounted last, so the API routes above take priority over static files.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
