"""Settings read from the environment (.env). Read at call time so tests can override."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional for tests
    pass

ROOT = Path(__file__).resolve().parent

# Default Groq model. llama-3.3-70b-versatile is a Groq production model with
# reliable tool calling; openai/gpt-oss-120b is the stronger alternative to try.
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

MAX_TOOL_CALLS = 10  # use case 6.1: at most 10 tool calls per investigation


def _path(env: str, default: str) -> Path:
    p = Path(os.getenv(env) or default)
    return p if p.is_absolute() else ROOT / p


def db_path() -> Path:
    return _path("CLAIMS_DB_PATH", "data/database/claims.duckdb")


def checkpoint_path() -> Path:
    return _path("CHECKPOINT_DB_PATH", "data/database/checkpoints.sqlite")


def cases_dir() -> Path:
    return _path("CASES_DIR", "output/cases")


def knowledge_dir() -> Path:
    return _path("KNOWLEDGE_DIR", "knowledge")


def groq_model() -> str:
    return os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
