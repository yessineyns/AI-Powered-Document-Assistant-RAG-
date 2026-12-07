"""Steps 4 and 6 of the RAG pipeline: store chunks in ChromaDB and search them.

ChromaDB is a vector database. For every chunk it stores:
- an id,
- the embedding (the vector used for searching),
- the original text (returned with search results),
- metadata (document_id, filename, page, chunk_index).

It runs inside our Python process and saves its files to a local folder
(`CHROMA_DIR`), so there is no database server to install.
"""

from functools import lru_cache

import chromadb
from chromadb.config import Settings

from app.config import CHROMA_COLLECTION, CHROMA_DIR


@lru_cache(maxsize=None)
def get_client(path: str) -> chromadb.ClientAPI:
    """Open (or create) the database folder once per path and reuse the client."""
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def get_collection() -> chromadb.Collection:
    """Return the collection (similar to a table) that holds all chunks.

    - `space: cosine` tells ChromaDB to compare vectors with cosine distance.
    - `embedding_function=None` because we always compute embeddings
      ourselves with Sentence Transformers (app/embeddings.py).
    """
    return get_client(CHROMA_DIR).get_or_create_collection(
        name=CHROMA_COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )


def add_chunks(chunks: list[dict], vectors: list[list[float]]) -> None:
    """Store chunks (from `chunk_pages()`) together with their vectors."""
    if len(chunks) != len(vectors):
        raise ValueError("Each chunk needs exactly one vector.")
    if not chunks:
        return
    get_collection().add(
        ids=[chunk["id"] for chunk in chunks],
        embeddings=vectors,
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
    )


def search(query_vector: list[float], top_k: int) -> list[dict]:
    """Find the `top_k` chunks whose vectors are closest to the query vector.

    ChromaDB returns a cosine *distance* (0 = identical direction). We convert
    it to a similarity score (1 = identical) because that is easier to read.
    """
    collection = get_collection()
    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    # Chroma supports several queries at once, so every field is a list of
    # lists. We sent one query, so we read element [0].
    matches = []
    for text, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        matches.append({
            "text": text,
            "document_id": metadata["document_id"],
            "filename": metadata["filename"],
            "page": metadata["page"],
            "score": round(1 - distance, 4),
        })
    return matches


def list_documents() -> list[dict]:
    """List uploaded documents by grouping the stored chunks by document_id.

    The metadata in ChromaDB is the single source of truth, so there is no
    separate list of files to keep in sync.
    """
    records = get_collection().get(include=["metadatas"])
    documents = {}
    for metadata in records["metadatas"]:
        doc_id = metadata["document_id"]
        if doc_id not in documents:
            documents[doc_id] = {
                "document_id": doc_id,
                "filename": metadata["filename"],
                "chunks": 0,
                "pages": set(),
            }
        documents[doc_id]["chunks"] += 1
        documents[doc_id]["pages"].add(metadata["page"])

    # Turn the set of pages into a count, and sort the list by filename.
    result = [
        {**doc, "pages": len(doc["pages"])}
        for doc in documents.values()
    ]
    return sorted(result, key=lambda doc: doc["filename"].lower())


def delete_document(document_id: str) -> int:
    """Delete every chunk of one document. Returns how many chunks were removed."""
    collection = get_collection()
    ids = collection.get(where={"document_id": document_id}, include=[])["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)
