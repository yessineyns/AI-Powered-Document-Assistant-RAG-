"""The RAG pipeline: connects all the steps together.

Ingestion (when a PDF is uploaded):
    1. validate + extract text      (pdf_processing)
    2. split into chunks            (chunking)
    3. embed the chunks             (embeddings)
    4. store in ChromaDB            (vector_store)

Question answering:
    5. embed the question           (embeddings)
    6. retrieve the closest chunks  (vector_store)
    7. build the prompt             (build_prompt, below)
    8. generate the answer          (llm_service)
    9. return answer + sources
"""

import os
import uuid

from app import chunking, embeddings, llm_service, pdf_processing, vector_store
from app.config import TOP_K

NOT_FOUND_ANSWER = "I could not find the answer to this question in the uploaded documents."
NO_DOCUMENTS_ANSWER = "No documents have been uploaded yet. Please upload a PDF first."

# The system message sets the rules the model must follow. Asking for
# citations and an explicit "not found" answer reduces made-up information,
# but cannot remove it completely, which is why the UI also shows the passages.
SYSTEM_PROMPT = f"""You are a helpful assistant that answers questions about the user's documents.

Rules:
- Answer ONLY using the information in the provided context passages.
- Do not use outside knowledge and do not guess.
- If the context does not contain the answer, reply exactly: "{NOT_FOUND_ANSWER}"
- After each fact, cite its source as [filename, p. N] using the labels of the passages.
- Be clear and concise. Use short paragraphs or bullet points when helpful."""


def ingest_document(filename: str, content: bytes) -> dict:
    """Run steps 1 to 4 for one uploaded PDF and return a short summary.

    Raises ValueError (with a user-friendly message) for invalid PDFs.
    """
    # Keep only the file name, in case a browser sends a full path.
    filename = os.path.basename(filename or "").strip()

    pdf_processing.validate_pdf(filename, content)
    pages = pdf_processing.extract_pages(content)

    document_id = uuid.uuid4().hex  # random unique id, so two files with the same name never clash
    chunks = chunking.chunk_pages(pages, filename=filename, document_id=document_id)
    vectors = embeddings.embed_texts([chunk["text"] for chunk in chunks])
    vector_store.add_chunks(chunks, vectors)

    return {
        "document_id": document_id,
        "filename": filename,
        "pages": len(pages),
        "chunks": len(chunks),
    }


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Steps 5 and 6: embed the question and find the most similar chunks."""
    question = question.strip()
    if not question:
        raise ValueError("The question cannot be empty.")
    query_vector = embeddings.embed_query(question)
    return vector_store.search(query_vector, top_k)


def build_prompt(question: str, chunks: list[dict]) -> list[dict]:
    """Step 7: combine the rules, the retrieved passages and the question.

    Each passage is numbered and labelled with its filename and page, so the
    model can cite it as [filename, p. N].
    """
    passages = []
    for number, chunk in enumerate(chunks, start=1):
        label = f"[{chunk['filename']}, p. {chunk['page']}]"
        passages.append(f"Passage {number} {label}:\n{chunk['text']}")
    context = "\n\n".join(passages)

    user_message = f"Context passages:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]


def answer_question(question: str, top_k: int = TOP_K) -> dict:
    """Steps 5 to 9: retrieve, build the prompt, generate, return answer + sources.

    Raises ValueError for an empty question and llm_service.LLMError if the
    LLM call fails.
    """
    chunks = retrieve(question, top_k)

    # Nothing stored: answer directly, without spending an LLM request.
    if not chunks:
        return {"answer": NO_DOCUMENTS_ANSWER, "sources": []}

    messages = build_prompt(question.strip(), chunks)
    answer = llm_service.generate(messages)
    return {"answer": answer, "sources": chunks}
