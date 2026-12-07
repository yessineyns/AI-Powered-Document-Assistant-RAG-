"""FastAPI application: the REST API of the document assistant.

Run it with:  uvicorn app.main:app --reload
Interactive API docs are then available at http://localhost:8000/docs
"""

from fastapi import FastAPI

app = FastAPI(
    title="AI-Powered Document Assistant",
    description="Upload PDFs and ask questions about them (Retrieval-Augmented Generation).",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    """Simple check that the backend is running."""
    return {"status": "ok"}
