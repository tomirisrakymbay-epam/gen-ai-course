"""Builds the configured pipeline (used by the CLI, the Streamlit UI and the ingestion script)."""
from dataclasses import replace

from .config import Settings, get_settings
from .llm_client import ChatClient, EmbeddingsClient


def settings_for(mode: str | None = None) -> Settings:
    s = get_settings()
    return replace(s, rag_mode=mode) if mode else s


def make_embedder(s: Settings):
    if s.embedding_provider == "local":
        from .local_models import LocalEmbeddingsClient

        return LocalEmbeddingsClient()
    return EmbeddingsClient(s)


def index_field(s: Settings) -> str:
    """Which chunk text is embedded into the collection for this mode."""
    if s.rag_mode == "baseline":
        return "embed_text"
    from .advanced import DEFAULT_PRESET, options_for

    return options_for(s.rag_preset or DEFAULT_PRESET).text_field


def build_pipeline(mode: str | None = None, with_llm: bool = True):
    from .chunking import load_chunks
    from .pipeline import RagPipeline
    from .vector_store import QdrantStore

    s = settings_for(mode)
    embedder, store = make_embedder(s), QdrantStore(s)
    llm = ChatClient(s) if with_llm else None
    if s.rag_mode == "baseline":
        return RagPipeline(embedder, store, llm)
    from .advanced import DEFAULT_PRESET, AdvancedRagPipeline, options_for
    from .local_models import CrossEncoderReranker

    opts = options_for(s.rag_preset or DEFAULT_PRESET)
    reranker = CrossEncoderReranker() if opts.rerank else None
    return AdvancedRagPipeline(embedder, store, load_chunks(s.data_dir, s.chunk_max_chars), reranker, llm, opts)
