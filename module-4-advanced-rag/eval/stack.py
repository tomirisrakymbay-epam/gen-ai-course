"""Builds the offline retrieval stack used by the harness and the named system configurations under test."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.chunking import load_chunks  # noqa: E402
from rag.config import get_settings  # noqa: E402
from rag.local_models import CrossEncoderReranker, HashEmbeddingsClient, LocalEmbeddingsClient  # noqa: E402
from rag.pipeline import RagPipeline  # noqa: E402
from rag.vector_store import InMemoryStore  # noqa: E402

CACHE_DIR = ROOT / "eval" / ".cache"


class CachedEmbedder:
    """Memoises embeddings (in memory, and on disk for the paid API embedder)."""

    def __init__(self, inner, disk_name: str | None = None):
        self.inner, self.mem = inner, {}
        self.path = CACHE_DIR / disk_name if disk_name else None
        if self.path and self.path.exists():
            self.mem = json.loads(self.path.read_text())

    def _key(self, text: str, task: str) -> str:
        return hashlib.sha1(f"{task}\x00{text}".encode()).hexdigest()

    def embed(self, texts, batch_size: int = 64, task: str = "RETRIEVAL_DOCUMENT"):
        missing = [t for t in dict.fromkeys(texts) if self._key(t, task) not in self.mem]
        if missing:
            for t, v in zip(missing, self.inner.embed(missing, task=task)):
                self.mem[self._key(t, task)] = v
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.mem))
        return [self.mem[self._key(t, task)] for t in texts]

    def embed_one(self, text: str, task: str = "RETRIEVAL_QUERY"):
        return self.embed([text], task=task)[0]


class CachedReranker:
    """Memoises cross-encoder scores; persisted to eval/.cache so repeated harness runs skip identical pairs.
    (The model is deterministic, so a cached score equals a recomputed one. Latency is measured without it.)"""

    path = CACHE_DIR / "rerank_scores.json"

    def __init__(self, inner):
        self.inner, self.dirty = inner, False
        self.mem = json.loads(self.path.read_text()) if self.path.exists() else {}

    @staticmethod
    def _key(query: str, passage: str) -> str:
        return hashlib.sha1(f"{query}\x00{passage}".encode()).hexdigest()

    def score(self, query: str, passages: list[str], batch_size: int = 32) -> list[float]:
        missing = [p for p in dict.fromkeys(passages) if self._key(query, p) not in self.mem]
        if missing:
            for p, s in zip(missing, self.inner.score(query, missing)):
                self.mem[self._key(query, p)] = s
            self.dirty = True
        return [self.mem[self._key(query, p)] for p in passages]

    def flush(self) -> None:
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.mem))
            self.dirty = False


def make_embedder(name: str):
    if name == "minilm":
        return LocalEmbeddingsClient()
    if name == "hash":
        return HashEmbeddingsClient()
    if name == "api":  # the production embedding model configured in .env (Gemini by default)
        from rag.llm_client import EmbeddingsClient

        return EmbeddingsClient(get_settings())
    raise ValueError(f"unknown embedder {name!r}")


class Stack:
    """Chunks + embedder + lazily built in-memory indexes (one per chunk-text variant) + reranker."""

    def __init__(self, embedder_name: str, cached: bool = True):
        self.settings = get_settings()
        self.embedder_name = embedder_name
        self.chunks = load_chunks(self.settings.data_dir, self.settings.chunk_max_chars)
        raw = make_embedder(embedder_name)
        self.embedder_raw = raw
        self.embedder = CachedEmbedder(raw, f"{embedder_name}.json" if embedder_name == "api" else None) if cached else raw
        self._stores: dict[str, InMemoryStore] = {}
        self._reranker = None
        self.cached = cached

    def store(self, text_field: str = "embed_text") -> InMemoryStore:
        if text_field not in self._stores:
            st = InMemoryStore(self.settings)
            st.recreate_collection()
            st.upsert(self.chunks, self.embedder.embed([getattr(c, text_field) for c in self.chunks]))
            self._stores[text_field] = st
        return self._stores[text_field]

    @property
    def reranker(self):
        if self._reranker is None:
            r = CrossEncoderReranker()
            self._reranker = CachedReranker(r) if self.cached else r
        return self._reranker

    def flush(self) -> None:
        if isinstance(self._reranker, CachedReranker):
            self._reranker.flush()


# ---------------------------------------------------------------- configurations under test
# The named configurations (explicit option sets) live in rag/advanced.py so the app and the harness share them.
from rag.advanced import PRESETS  # noqa: E402


def build(config: str, stack: Stack, **overrides):
    """Return a retriever object with `.retrieve(question, top_k, state)` (and optional `.new_state()`)."""
    if config == "baseline":
        return RagPipeline(stack.embedder, stack.store("embed_text"))
    from rag.advanced import AdvancedRagPipeline, options_for

    opts = options_for(config, **overrides)
    reranker = stack.reranker if opts.rerank else None
    return AdvancedRagPipeline(stack.embedder, stack.store(opts.text_field), stack.chunks, reranker, options=opts)


CONFIGS = ["baseline", *PRESETS]
