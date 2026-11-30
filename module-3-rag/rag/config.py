"""Central configuration, read from environment variables / .env file."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # LLM provider: "gemini" (Google AI Studio), "dial" (EPAM AI DIAL) or "openai" (OpenAI-compatible, e.g. Ollama)
    provider: str = os.getenv("LLM_PROVIDER", "gemini")
    base_url: str = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com")
    api_key: str = os.getenv("LLM_API_KEY", "")
    api_version: str = os.getenv("LLM_API_VERSION", "2023-12-01-preview")
    chat_model: str = os.getenv("CHAT_MODEL", "gemini-2.5-flash")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "768"))

    # Vector database (Qdrant)
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    collection: str = os.getenv("QDRANT_COLLECTION", "kz_travel")

    # Data / retrieval
    data_dir: Path = ROOT / os.getenv("DATA_DIR", "data/guides")
    chunk_max_chars: int = int(os.getenv("CHUNK_MAX_CHARS", "900"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    min_score: float = float(os.getenv("MIN_SCORE", "0.25"))


def get_settings() -> Settings:
    return Settings()
