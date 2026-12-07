# Development milestones

This file explains each milestone: what was built, why it is needed, the
important parts of the code, and how to run and test it. Read it alongside the
code; it is written to help explain the project in an interview.

All commands assume Windows PowerShell, the project folder as the current
directory, and an activated virtual environment (`venv\Scripts\activate`).

---

## Milestone 1: Project skeleton

**What:** the folder structure, `requirements.txt`, `.env.example`,
`.gitignore`, `pytest.ini`, `app/config.py`, and a FastAPI app with a single
`/health` endpoint plus one test.

**Why:** every later milestone needs a place to live, a way to read settings,
and a working test runner. Starting with a tiny app that runs proves the
environment is correct before any real logic is written.

**Important parts**

- `app/config.py` calls `load_dotenv()`, which copies values from `.env` into
  environment variables, then reads each setting with `os.getenv(name, default)`.
  Secrets (the API key) only ever live in `.env`, which `.gitignore` excludes.
  Every other module imports settings from here instead of reading the
  environment itself, so there is one place to look.
- `app/main.py` creates the `FastAPI` object. The `@app.get("/health")`
  decorator registers a function as the handler for `GET /health`; FastAPI turns
  the returned dict into JSON.
- `tests/test_api.py` uses `TestClient`, which calls the app in memory. No
  server has to be running for tests.
- `.gitignore` excludes `.env`, the `data/` folder (vector database), any PDF,
  caches and virtual environments.

**Run and test**

```powershell
pip install -r requirements.txt
copy .env.example .env          # then put your Groq key in .env
pytest
uvicorn app.main:app --reload
```

Open http://localhost:8000/health (should show `{"status": "ok"}`) and
http://localhost:8000/docs for the interactive API page.

---

## Milestone 2: PDF processing

**What:** `app/pdf_processing.py` with `validate_pdf()` and `extract_pages()`,
a shared test helper that builds PDFs in memory (`tests/conftest.py`), and 10
tests.

**Why:** this is step 1 of the RAG pipeline (ingestion). Bad input must be
stopped here, before it reaches the embedding model or the database, and the
text must be split by page so that answers can cite page numbers.

**Important parts**

- `validate_pdf()` checks four things: the `.pdf` extension, that the file is
  not empty, the size limit from `MAX_UPLOAD_MB`, and the first bytes of the
  file. Every real PDF starts with `%PDF-` (its "magic number"), so a text file
  renamed to `.pdf` is rejected even though its name looks right.
- Errors are raised as `ValueError` with a message written for the user. The API
  (milestone 8) turns any `ValueError` into an HTTP 400 response with that
  message, so validation logic does not need to know about HTTP.
- `extract_pages()` opens the PDF from memory with `pymupdf.open(stream=...)`,
  so the uploaded file is never written to disk. It returns
  `[{"page": 1, "text": "..."}]` with page numbers starting at 1.
- Blank pages are skipped, but the numbering stays true to the real document
  (pages 1 and 3 stay 1 and 3).
- A PDF with no text at all is usually a scanned image. We raise a clear error
  instead of silently storing nothing; OCR is out of scope.
- `with document:` closes the PDF even if an error happens inside the block.
- The tests generate their own PDFs with PyMuPDF, so no sample documents are
  stored in the repository.

**Run and test**

```powershell
pytest tests/test_pdf_processing.py -v
```

---

## Milestone 3: Text chunking

**What:** `app/chunking.py` with `split_text()` and `chunk_pages()`, and 12
tests.

**Why:** this is step 2 of the pipeline. A whole page mixes several topics, so
its embedding is a blurry average and search becomes imprecise. Small chunks
(about one idea each) give sharp embeddings, and only the few best chunks go
to the LLM, which keeps prompts short and cheap.

**Important parts**

- `split_text()` uses a sliding window. It takes `chunk_size` characters, then
  steps forward by `chunk_size - overlap`, so the end of one chunk is repeated
  at the start of the next. A sentence that would be cut at a boundary still
  appears whole in at least one chunk.
- Cuts are moved back to the last space, so words are never cut in half. A
  space is only accepted in the second half of the window, otherwise one long
  "word" (like a URL) could produce tiny chunks.
- If the overlap starts in the middle of a word, the next chunk starts at the
  following word instead.
- A safety rule (`start` must always grow) guarantees the loop ends, whatever
  the settings.
- All whitespace is collapsed to single spaces first, because PDF text has line
  breaks in the middle of sentences.
- `chunk_pages()` chunks page by page, so every chunk belongs to exactly one
  page. Each chunk gets an id (`<document_id>-<index>`) and metadata:
  `document_id`, `filename`, `page`, `chunk_index`. This metadata is what makes
  source references and per-document deletion possible later.
- The defaults (800 characters, 150 overlap) are a common starting point. They
  can be changed in `.env` without touching code.

**Interview tip:** chunk size is a trade-off. Too small and a chunk loses its
context; too large and search becomes vague and prompts grow.

**Run and test**

```powershell
pytest tests/test_chunking.py -v
```
