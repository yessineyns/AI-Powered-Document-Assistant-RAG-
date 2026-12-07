# AI-Powered Document Assistant (RAG)

Upload PDF documents, ask questions in plain language, and get answers that are
generated **only from your documents**, with the document name and page number
for every source.

Built as a university portfolio project to demonstrate Python backend
development, embeddings, semantic search, vector databases and
Retrieval-Augmented Generation (RAG).

> This is a learning project. It runs locally for one user and is **not**
> hardened for production use (no authentication, no multi-user isolation).

## Features

- Upload PDFs with validation (file type, size, real PDF content, text present)
- Text extraction page by page, split into overlapping chunks
- Embeddings with Sentence Transformers, stored in ChromaDB
- Semantic search that returns the most relevant passages
- Answers from an LLM (Groq) that must use only the retrieved passages, cite
  `[filename, p. N]`, and say so when the answer is not in the documents
- Chat interface with history, expandable source passages and a clear button
- List and delete documents (and all their vectors)
- Clear error messages for invalid files, rate limits, timeouts and AI service
  problems
- 70+ automated tests; the LLM is always mocked, so tests cost nothing

## Screenshots

| Desktop | Mobile |
| --- | --- |
| ![Chat with an answer and its sources](docs/screenshots/app-desktop.png) | ![Mobile layout](docs/screenshots/app-mobile.png) |

## Technologies

| Technology | Role in the project |
| --- | --- |
| Python 3.11+ | Main language |
| FastAPI | REST API, request validation, serves the frontend |
| HTML5, CSS3, JavaScript | Frontend, talking to the API with the Fetch API (no framework) |
| PyMuPDF | Extracts text from PDFs page by page |
| Sentence Transformers (`all-MiniLM-L6-v2`) | Turns text into 384-number embedding vectors, locally on the CPU |
| ChromaDB | Embedded vector database: stores vectors, text and metadata; nearest-neighbour search |
| Groq API | LLM that writes the answer (free tier), behind a small service layer |
| Pytest | Automated tests |

## How RAG works here

RAG is like an open-book exam for the LLM: first we look up the relevant pages,
then the model answers using only those pages.

```mermaid
flowchart LR
    subgraph Upload["Upload a PDF"]
        A[1. Extract text<br/>per page] --> B[2. Split into<br/>overlapping chunks]
        B --> C[3. Embed chunks<br/>384 numbers each]
    end
    C --> D[(4. ChromaDB<br/>vectors + text +<br/>filename, page)]
    subgraph Ask["Ask a question"]
        E[5. Embed the<br/>question] --> F[6. Find the 4 most<br/>similar chunks]
        F --> G[7. Build prompt:<br/>rules + passages + question]
        G --> H[8. LLM writes the answer<br/>llm_service.py → Groq]
    end
    D <--> F
    H --> I[9. Answer + sources<br/>shown in the page]
```

1. **Ingestion:** PyMuPDF extracts the text of each page.
2. **Chunking:** text is split into ~800-character chunks with 150 characters of
   overlap, so a sentence on a boundary is never lost. Each chunk keeps its
   filename and page number.
3. **Embedding:** each chunk becomes a vector. Texts with similar meaning get
   vectors pointing in similar directions.
4. **Storage:** vectors, text and metadata go into ChromaDB.
5. **Question processing:** the question is embedded with the same model.
6. **Retrieval:** ChromaDB returns the chunks with the highest cosine
   similarity, `cos(A, B) = A·B / (|A| |B|)`.
7. **Prompt construction:** a system message with the rules (answer only from
   the context, cite `[filename, p. N]`, say when the answer is missing) plus
   the numbered, labelled passages and the question.
8. **Generation:** `llm_service.generate()` sends the prompt to Groq.
9. **Response:** the answer is shown with the exact passages it was based on,
   so it can be checked.

### Architecture

```
Browser (frontend/: index.html, style.css, app.js)
   │  fetch, JSON
   ▼
FastAPI (app/main.py) ── REST endpoints + serves the frontend
   │
   ├─ app/rag.py ............ pipeline: ingest_document, retrieve, build_prompt, answer_question
   │    ├─ app/pdf_processing.py   validate + extract pages      (PyMuPDF)
   │    ├─ app/chunking.py         overlapping chunks
   │    ├─ app/embeddings.py       vectors                       (Sentence Transformers)
   │    ├─ app/vector_store.py     add / search / list / delete  (ChromaDB)
   │    └─ app/llm_service.py      the only file that knows the LLM provider (Groq)
   └─ app/config.py ......... settings from .env
```

The LLM sits behind `llm_service.py`, which exposes one function,
`generate(messages)`. Switching to another provider with the same chat format
(for example Google Gemini or OpenRouter) means adding one function there and
changing `.env`; retrieval and document processing do not change.

### Project structure

```
app/            backend (one file per responsibility)
frontend/       the web page (HTML, CSS, JavaScript)
tests/          pytest tests (LLM mocked, temporary database)
docs/           milestone notes and screenshots
data/           created at runtime: ChromaDB files (git-ignored)
```

`docs/MILESTONES.md` explains each development step and the important code in
detail.

## Installation

Requirements: Python 3.11 or newer, and a free Groq API key from
https://console.groq.com/keys.

```powershell
git clone https://github.com/yessineyns/AI-Powered-Document-Assistant-RAG-.git
cd AI-Powered-Document-Assistant-RAG-

python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

`sentence-transformers` installs PyTorch, which is a large download. The
embedding model (~90 MB) downloads automatically the first time it is used.

### Configuration

```powershell
copy .env.example .env           # macOS/Linux: cp .env.example .env
```

Edit `.env` and set at least `LLM_API_KEY`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | LLM provider used by `llm_service.py` |
| `LLM_API_KEY` | (required) | Your API key. Only the backend reads it |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Model name ([available Groq models](https://console.groq.com/docs/models)) |
| `LLM_TIMEOUT_SECONDS` | `30` | Give up on the LLM after this long |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers model |
| `CHROMA_DIR` | `data/chroma` | Where the vector database is saved |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunk size and overlap, in characters |
| `TOP_K` | `4` | Passages retrieved per question |
| `MAX_UPLOAD_MB` | `20` | Maximum PDF size |

Never commit `.env`; it is listed in `.gitignore`.

Groq retires models from time to time ([deprecations](https://console.groq.com/docs/deprecations)). If the app says the model is not available, pick a current one from the [models page](https://console.groq.com/docs/models) and update `LLM_MODEL` in `.env`; no code changes are needed.

## Running the application

```powershell
uvicorn app.main:app --reload
```

- Web page: http://localhost:8000
- Interactive API documentation: http://localhost:8000/docs

### API endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Backend status |
| POST | `/documents` | Upload a PDF (multipart field `file`) |
| GET | `/documents` | List documents |
| DELETE | `/documents/{document_id}` | Delete a document and its vectors |
| POST | `/search` | Most relevant passages for `{"question": "..."}` (no LLM) |
| POST | `/ask` | Answer and sources for `{"question": "..."}` |

Errors return `{"detail": "message"}` with status 400 (invalid input), 404
(unknown document), 429 (LLM rate limit), 502 (AI service error), 503 (LLM not
configured) or 504 (LLM timeout).

## Running the tests

```powershell
pytest                    # all tests
pytest -m "not model"     # skip the tests that load the real embedding model
pytest -v tests/test_rag.py
```

The LLM is mocked in every test, and each test uses a temporary database, so
your stored documents are never touched. The tests marked `model` load the real
embedding model and are skipped automatically if it cannot be downloaded.

## Example questions and expected behaviour

After uploading a databases course PDF:

| Question | Expected behaviour |
| --- | --- |
| "Explain the concept of normalization in databases." | An explanation built from the course text, with citations such as `[databases.pdf, p. 12]`, and the passages under "Sources" |
| "What is the difference between 2NF and 3NF?" | A comparison using only what the PDF says, citing the relevant pages |
| "Who won the 2018 World Cup?" | "I could not find the answer to this question in the uploaded documents." |
| Any question before uploading a PDF | "No documents have been uploaded yet. Please upload a PDF first." (no LLM call) |

Uploading a `.docx`, an empty file, a scanned PDF without text, or a file over
the size limit shows a clear error message instead.

## Limitations and possible improvements

- Scanned PDFs are not supported (they would need OCR).
- Each question is answered on its own; previous questions are displayed but
  not sent to the LLM.
- Single user, no authentication: not suitable for production as is.
- Possible next steps: OCR, a second LLM provider, conversation memory,
  re-ranking retrieved passages, streaming answers, Docker packaging.
