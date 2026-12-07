"""Step 1 of the RAG pipeline: validate an uploaded PDF and extract its text.

Text is extracted page by page so that every chunk created later can remember
which page it came from. That page number is what lets the app cite sources.
"""

import pymupdf

from app.config import MAX_UPLOAD_BYTES

# Every real PDF file starts with these bytes (its "magic number").
PDF_SIGNATURE = b"%PDF-"


def validate_pdf(filename: str, content: bytes, max_bytes: int | None = None) -> None:
    """Check that an upload looks like a usable PDF.

    Raises ValueError with a message that can be shown to the user.
    Checking the content (not only the extension) stops someone from
    uploading any file renamed to `.pdf`.
    `max_bytes` defaults to the MAX_UPLOAD_MB setting.
    """
    if max_bytes is None:
        max_bytes = MAX_UPLOAD_BYTES
    if not filename or not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")
    if len(content) == 0:
        raise ValueError("The uploaded file is empty.")
    if len(content) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        raise ValueError(f"The file is too large. The maximum size is {max_mb:g} MB.")
    if not content.startswith(PDF_SIGNATURE):
        raise ValueError("The file is not a valid PDF.")


def extract_pages(content: bytes) -> list[dict]:
    """Extract the text of each page.

    Returns a list like [{"page": 1, "text": "..."}, ...]. Page numbers start
    at 1, as people count them. Pages without text are skipped.
    Raises ValueError if the PDF cannot be opened or contains no text at all
    (for example a scanned PDF, which would need OCR).
    """
    try:
        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as error:  # PyMuPDF raises several error types for broken files
        raise ValueError("The PDF could not be read. It may be damaged.") from error

    pages = []
    with document:
        if document.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")
        for page_index, page in enumerate(document):
            text = page.get_text().strip()
            if text:
                pages.append({"page": page_index + 1, "text": text})

    if not pages:
        raise ValueError(
            "No text could be extracted from this PDF. "
            "It may be a scanned document, which is not supported."
        )
    return pages
