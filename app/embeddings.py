"""Steps 3 and 5 of the RAG pipeline: turn text into vectors (embeddings).

An embedding model maps a piece of text to a list of numbers (a vector).
`all-MiniLM-L6-v2` outputs 384 numbers per text. It was trained so that texts
with similar meaning get vectors that point in similar directions, even when
they use different words. That is what makes "semantic" search possible.

Chunks and questions MUST be embedded with the same model: vectors from
different models live in different "spaces" and cannot be compared.
"""

import math
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it.

    Loading takes a few seconds (and downloads ~90 MB the very first time),
    so `lru_cache` makes every later call return the same loaded model.
    """
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert a list of texts into a list of vectors.

    `normalize_embeddings=True` scales every vector to length 1. For
    length-1 vectors, cosine similarity is simply the dot product.
    """
    if not texts:
        return []
    vectors = get_model().encode(texts, normalize_embeddings=True)
    return vectors.tolist()  # numpy array -> plain Python lists (what ChromaDB expects)


def embed_query(question: str) -> list[float]:
    """Convert a single question into a vector."""
    return embed_texts([question])[0]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine of the angle between two vectors: dot(a, b) / (|a| * |b|).

    1.0 means same direction (very similar meaning), around 0 means unrelated.
    ChromaDB computes this for us during search; this plain version exists to
    show and test the idea.
    """
    dot_product = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot_product / (length_a * length_b)
