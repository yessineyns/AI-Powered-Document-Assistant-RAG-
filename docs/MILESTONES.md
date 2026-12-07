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
