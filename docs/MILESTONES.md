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

---

## Milestone 4: Embeddings

**What:** `app/embeddings.py` with `get_model()`, `embed_texts()`,
`embed_query()` and a plain-Python `cosine_similarity()`, and 9 tests.

**Why:** steps 3 and 5 of the pipeline. Search by meaning needs every chunk and
every question turned into a vector by the same model.

**Important parts**

- An **embedding** is a list of numbers that represents the meaning of a text.
  `all-MiniLM-L6-v2` produces 384 numbers per text and runs on a normal CPU.
  It was trained so that texts with similar meaning point in similar
  directions: "How do normal forms reduce redundancy?" lands close to
  "Normalization avoids duplicated data" even though they share few words.
- **Cosine similarity** measures the angle between two vectors:
  `dot(a, b) / (|a| * |b|)`. 1 means the same direction, 0 means unrelated,
  -1 means opposite. It ignores length, only direction matters.
  `cosine_similarity()` implements that formula in four lines so you can
  explain it; ChromaDB does the same computation internally during search.
- `normalize_embeddings=True` scales every vector to length 1. For such
  vectors, cosine similarity equals the plain dot product.
- `@lru_cache(maxsize=1)` on `get_model()` means the model (a few seconds to
  load, ~90 MB download on first use) is loaded once and then reused.
- `.tolist()` converts the numpy array returned by the model into plain Python
  lists, which is what ChromaDB and JSON expect.
- Chunks and questions must use the **same model**. Vectors from two different
  models are in different "spaces" and comparing them is meaningless.

**About the tests:** the cosine tests use tiny vectors you can check by hand
(`[1, 0]` vs `[0, 1]` gives 0). The three tests marked `model` load the real
model: they check the 384 dimensions, the normalization, and that a related
sentence scores higher than an unrelated one. If the model cannot be loaded
(no internet), they are skipped rather than failing.

**Run and test**

```powershell
pytest tests/test_embeddings.py -v       # first run downloads the model
pytest -m "not model"                    # everything except the model tests
```

---

## Milestone 5: Vector store

**What:** `app/vector_store.py` with `get_collection()`, `add_chunks()`,
`search()`, `list_documents()` and `delete_document()`, a `temp_chroma` test
fixture, and 9 tests.

**Why:** steps 4 and 6 of the pipeline. Vectors are useless unless we can store
them and quickly find the ones closest to a question.

**Important parts**

- `chromadb.PersistentClient(path=...)` runs ChromaDB inside our Python process
  and saves to `data/chroma`. No database server is needed, and data survives
  restarts.
- A **collection** is like a table. Ours is created with
  `{"hnsw": {"space": "cosine"}}` so ChromaDB ranks results by cosine distance.
  HNSW is the index ChromaDB uses to find nearest neighbours quickly without
  comparing the question to every single chunk.
- `embedding_function=None` because we compute embeddings ourselves (milestone
  4). This keeps one clear place where text becomes vectors.
- `add_chunks()` stores four parallel lists: ids, vectors, texts and metadata.
- `search()` asks for the `top_k` nearest chunks. ChromaDB returns a
  **distance** (0 = identical); we convert it to a **score** with
  `1 - distance` so higher means more similar. Results are lists of lists
  because Chroma can run many queries at once; we sent one, so we read `[0]`.
- `list_documents()` builds the document list from chunk metadata, grouping by
  `document_id`. There is no second list of files that could get out of sync.
- `delete_document()` finds all chunk ids with
  `where={"document_id": ...}` and deletes them, which is how "delete a
  document and its vectors" works.
- `get_client()` is cached per folder path. That is what lets the tests point
  the store at a temporary folder (`temp_chroma` fixture uses `monkeypatch`)
  without ever touching your real data.

**About the tests:** they use hand-made 3-number vectors, one per direction
(x, y, z). A query of `[0.9, 0.1, 0]` points almost along x, so the x chunk
must come first. This tests retrieval logic without needing the model.

**Run and test**

```powershell
pytest tests/test_vector_store.py -v
```

---

## Milestone 6: LLM service layer

**What:** `app/llm_service.py` with `generate(messages)`, the `LLMError`
exception and a private `_generate_with_groq()`, and 12 tests with a mocked
Groq client.

**Why:** step 8 (generation) depends on an external, paid, rate-limited service
that can fail in many ways. Isolating it in one file means the provider can be
swapped (Gemini, OpenRouter) without touching retrieval or document
processing, and every failure is turned into a clear message.

**Important parts**

- **One public function.** `rag.py` will only ever call
  `llm_service.generate(messages)`. It never imports `groq`. This is the
  "service layer": a small boundary between our code and an outside service.
- **Standard message format.** `[{"role": "system", ...}, {"role": "user", ...}]`
  is accepted by Groq, OpenRouter and Gemini's OpenAI-compatible endpoint, so a
  future provider receives exactly the same input.
- **Switching providers** is a plain `if` on `LLM_PROVIDER`. Only `groq` is
  implemented; any other value gives a clear "not supported yet" error. No
  class hierarchy is needed for this.
- **`LLMError`** carries a user-safe message and the HTTP status the API
  should return. Technical details go to the server log with `logger`, never
  to the browser.
- **Error translation:** each Groq exception maps to a status:
  timeout 504, connection problem 502, rate limit 429, bad key 502, unknown or
  retired model 502, other API errors 502, missing key 503. `APITimeoutError`
  must be caught before `APIConnectionError` because it is a subclass of it
  (Python uses the first matching `except`).
- **Retries and timeout:** the Groq client is created with
  `max_retries=2` (it automatically retries rate limits and temporary server
  errors with a short wait) and `timeout=LLM_TIMEOUT_SECONDS` from `.env`.
- `temperature=0.2` makes answers more factual and less creative, which suits
  answering from documents.
- `@lru_cache` creates the client once instead of on every question.

**About the tests:** `monkeypatch` replaces `_get_groq_client` with a
`MagicMock`, so no network request is ever made. Real Groq exception objects
are built and raised by the mock to check each error path. One parametrized
test covers all eight error cases.

**Run and test**

```powershell
pytest tests/test_llm_service.py -v
```

Before milestone 7 can be tried for real, create a free key at
https://console.groq.com/keys and set `LLM_API_KEY` in `.env`.

---

## Milestone 7: RAG pipeline

**What:** `app/rag.py` with `ingest_document()`, `retrieve()`,
`build_prompt()` and `answer_question()`, a fake embedding helper for tests,
and 11 tests.

**Why:** this is where the separate pieces become RAG. It connects all nine
steps in two short functions that read like the diagram.

**Important parts**

- `ingest_document()` is steps 1 to 4 in order: validate, extract pages, chunk,
  embed, store. Each document gets a random `uuid4` id, so two files with the
  same name never overwrite each other. `os.path.basename` keeps only the file
  name if a browser sends a full path.
- `retrieve()` is steps 5 and 6: embed the question with the same model, then
  ask ChromaDB for the `TOP_K` closest chunks. It is separate so the
  `/search` endpoint can show retrieval on its own.
- `build_prompt()` is step 7. It returns two messages:
  - **system**: the rules. Answer only from the context, no outside
    knowledge, reply with an exact "not found" sentence when the answer is
    missing, and cite every fact as `[filename, p. N]`.
  - **user**: numbered passages, each labelled `[filename, p. N]`, then the
    question last. The labels are what make page citations possible.
- `answer_question()` is steps 5 to 9. If nothing is stored, it answers
  directly and **skips the LLM**, saving a request. Otherwise it calls
  `llm_service.generate()` and returns the answer **plus the retrieved
  passages** as sources, so the user can check the answer against the text.
- Errors are not swallowed: `ValueError` (bad input) and `LLMError` (AI
  service problem) travel up to the API, which picks the HTTP status.
- `rag.py` imports modules (`from app import embeddings`) and calls
  `embeddings.embed_query(...)`. That small choice lets tests replace a
  function on the module with `monkeypatch`.

**Interview tip: does the prompt prevent hallucinations?** It reduces them but
cannot guarantee anything; an LLM can still misread a passage. That is why the
answer is shown next to the exact passages and page numbers it was based on.

**About the tests:** `fake_embeddings` replaces the model with `fake_vector()`,
which hashes each word into one of 64 positions. Texts sharing words get
similar vectors, enough to check that a database question retrieves the
database PDF. `llm_service.generate` is replaced by a fake that records what it
receives, so we can assert the retrieved passage really reached the prompt and
that the LLM is never called when there are no documents.

**Run and test**

```powershell
pytest tests/test_rag.py -v
```

---

## Milestone 8: API endpoints

**What:** the full `app/main.py` with Pydantic request/response models, six
REST endpoints, error handling, static file serving for the frontend, and 12
API tests.

**Why:** the frontend (milestone 9) can only reach the pipeline over HTTP.
The API is also the cleanest thing to demo: open `/docs` and try every
endpoint from the browser.

**Endpoints**

| Method | Path | Does | Success |
| --- | --- | --- | --- |
| GET | `/health` | Backend is up | 200 |
| POST | `/documents` | Upload one PDF (multipart form, field `file`) | 201 |
| GET | `/documents` | List documents | 200 |
| DELETE | `/documents/{id}` | Delete a document and its vectors | 200 / 404 |
| POST | `/search` | Top passages for `{"question": ...}`, no LLM | 200 |
| POST | `/ask` | Answer + sources for `{"question": ...}` | 200 |

**Important parts**

- **Pydantic models** (`QuestionRequest`, `AskResponse`, ...) describe the JSON
  shapes. FastAPI validates input automatically (a missing `question` gives
  422) and shows the shapes on `/docs`. `Field(min_length=1, max_length=2000)`
  and `ge=1, le=20` on `top_k` are input validation for free.
- **Errors**: `ValueError` from the pipeline becomes **400** with its message;
  `LLMError` keeps its own status (**429** rate limit, **502** service error,
  **503** not configured, **504** timeout); unknown document is **404**. Every
  error body is `{"detail": "readable message"}`, which the frontend displays.
- **Upload size**: `file.file.read(MAX_UPLOAD_BYTES + 1)` reads at most one
  byte over the limit, enough to detect a too-large file without loading a huge
  one into memory.
- **`def` instead of `async def`**: embedding is CPU-heavy. FastAPI runs plain
  `def` endpoints in a thread pool, so one slow upload does not freeze other
  requests.
- **Frontend serving**: `app.mount("/", StaticFiles(..., html=True))` serves
  `frontend/index.html` at `/`. It is mounted last so API routes win. Page and
  API share one address, so no CORS configuration is needed and the API key
  never has to exist in the browser.
- `validate_pdf` now reads the size limit when it is called (not when Python
  loads the file), which lets tests lower the limit with `monkeypatch`.

**Run and test**

```powershell
pytest tests/test_api.py -v
uvicorn app.main:app --reload
```

Then open http://localhost:8000/docs, use **POST /documents** → "Try it out" to
upload a PDF, and **POST /ask** to ask a question. The first upload is slower
because the embedding model loads.

---

## Milestone 9: Frontend

**What:** `frontend/index.html`, `frontend/style.css` and `frontend/app.js`,
plus a test that FastAPI serves them at `/`.

**Why:** the user needs a simple page to upload documents and chat. It uses
only HTML5, CSS3 and plain JavaScript with the Fetch API: no framework and no
build step, so every line can be read and explained.

**Important parts**

- **`index.html`** has two columns: a sidebar (upload form, document list) and
  the chat (messages, question box, clear button). Labels and `role="status"`
  / `aria-live` make it usable with a screen reader.
- **`style.css`** uses CSS variables for the palette, flexbox for the layout,
  and one media query that stacks the columns on screens under 800 px. The one
  visual idea is a yellow "highlighter" used only for citations and source
  passages, so the evidence behind an answer stands out.
- **`apiRequest(path, options)`** wraps `fetch`. It parses the JSON and, when
  the response is an error, throws an `Error` with FastAPI's `detail` message,
  so every failure (rate limit, bad file, server down) appears as readable
  text in the page.
- **`uploadDocument()`** sends the file with `FormData`, the browser's way of
  building a `multipart/form-data` body for file uploads.
- **`askQuestion()`** shows the question, a "Searching your documents…"
  placeholder, then replaces it with the answer or the error message.
- **`renderMessage()` and `renderSources()`** build elements with
  `createElement` and `textContent`, never `innerHTML`. Document text and AI
  output are untrusted: `textContent` guarantees they are shown as text and
  can never run as HTML or JavaScript (this prevents XSS).
- **Citations** like `[notes.pdf, p. 4]` are found with a regular expression
  and wrapped in a highlighted `<span>`, still using `textContent`.
- Chat history lives only in the page. **Clear conversation** removes the
  messages; reloading the page also starts fresh. Documents stay stored until
  deleted.
- `async`/`await` makes the asynchronous `fetch` calls read top to bottom;
  `event.preventDefault()` stops forms from reloading the page.

**Run and test**

```powershell
uvicorn app.main:app --reload
```

Open http://localhost:8000, upload a PDF, ask a question, open "Sources",
delete a document, clear the conversation. Resize the window to check the
mobile layout.

---

## Milestone 10: Documentation

**What:** a complete `README.md` (overview, features, technologies, RAG
workflow, Mermaid architecture diagram, installation, configuration, running,
API, tests, example questions, limitations) and a screenshots folder with
instructions.

**Why:** a reviewer or interviewer reads the README first. It has to explain
what the project does, how RAG works in it, and how to run it in a few minutes.

**Important parts**

- The architecture diagram is written in **Mermaid** inside the README. GitHub
  renders it as a picture, and because it is text it stays easy to update.
  A plain-text module map sits under it.
- The example questions table shows the three behaviours worth demonstrating:
  a cited answer, a "not found" answer for an off-topic question, and the
  "no documents" message that skips the LLM.
- The limitations section is honest about what is out of scope. It is also a
  ready answer to "what would you improve?".

**Your step:** take the two screenshots described in
`docs/screenshots/README.md` with a real Groq key, so the README shows a real
answer.
