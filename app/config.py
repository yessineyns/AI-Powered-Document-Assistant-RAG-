"""Application settings.

All settings are read once, from environment variables, when this module is
imported. `load_dotenv()` copies the values from a local `.env` file into the
environment first, so secrets like the API key never have to be written in code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project root folder (the folder that contains `app/`).
BASE_DIR = Path(__file__).resolve().parent.parent

# --- LLM settings (used only by app/llm_service.py) ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))

# --- Embeddings ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# --- Vector database ---
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "documents")

# --- Chunking and retrieval ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

# --- Uploads ---
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# --- Frontend ---
FRONTEND_DIR = BASE_DIR / "frontend"
