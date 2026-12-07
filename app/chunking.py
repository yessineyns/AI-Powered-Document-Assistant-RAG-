"""Step 2 of the RAG pipeline: split page text into smaller, overlapping chunks.

Why chunk at all?
- Embedding a whole page mixes several ideas into one vector, so search
  becomes less precise. A chunk of ~800 characters is usually about one idea.
- Only a few chunks are sent to the LLM, which keeps prompts short.

Why overlap?
- A sentence that falls on the boundary between two chunks would be cut in
  half. With overlap, the end of one chunk is repeated at the start of the
  next, so that sentence appears whole in at least one of them.
"""

from app.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split one string into overlapping chunks of at most `chunk_size` characters.

    Cuts are moved back to the nearest space when possible, so words are not
    split in the middle.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size.")

    # PDF text contains many line breaks in the middle of sentences.
    # Collapsing all whitespace to single spaces gives cleaner chunks.
    text = " ".join(text.split())
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        # If we are not at the end of the text, move the cut back to the last
        # space so we do not cut a word in half. We only accept a space in the
        # second half of the window, otherwise chunks could become tiny.
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        # Step forward, but keep about `overlap` characters from the previous
        # chunk. If that lands in the middle of a word, skip to the next word.
        next_start = end - overlap
        if text[next_start - 1] != " ":
            next_space = text.find(" ", next_start, end)
            if next_space != -1:
                next_start = next_space + 1
        # Safety net: always move forward, so the loop cannot run forever.
        start = next_start if next_start > start else end

    return chunks


def chunk_pages(pages: list[dict], filename: str, document_id: str) -> list[dict]:
    """Split every page into chunks and attach metadata to each chunk.

    `pages` comes from `extract_pages()`: [{"page": 1, "text": "..."}, ...].
    Each returned chunk looks like:
        {
            "id": "<document_id>-<chunk_index>",
            "text": "...",
            "metadata": {"document_id": ..., "filename": ..., "page": ..., "chunk_index": ...},
        }
    Chunking page by page means every chunk belongs to exactly one page, so the
    page number can simply be copied into its metadata.
    """
    chunks = []
    for page in pages:
        for text in split_text(page["text"]):
            chunk_index = len(chunks)
            chunks.append({
                "id": f"{document_id}-{chunk_index}",
                "text": text,
                "metadata": {
                    "document_id": document_id,
                    "filename": filename,
                    "page": page["page"],
                    "chunk_index": chunk_index,
                },
            })
    return chunks
