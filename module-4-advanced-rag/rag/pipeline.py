"""RAG pipelines.

* `RagPipeline` - the original Module 3 pipeline (baseline): question -> embedding -> cosine top-k -> LLM.
  It ignores the chat history, exactly like the original app.
"""
from dataclasses import dataclass, field

from .llm_client import ChatClient, EmbeddingsClient
from .vector_store import Hit, QdrantStore

SYSTEM_PROMPT = """You are a friendly Kazakhstan travel assistant.
Answer ONLY using the travel guide excerpts provided in the context. Give practical,
concise advice (what to see, how to get there, best season, tips) and build simple
itineraries when asked. Cite the guide title in square brackets, e.g. [Charyn Canyon].
If the context does not contain the answer, say you could not find it in the guides
and do not invent facts. Remind users to verify visa and entry rules officially."""


@dataclass
class RagAnswer:
    answer: str
    hits: list[Hit]
    standalone_question: str = ""
    debug: dict = field(default_factory=dict)


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        blocks.append(
            f"[{i}] {p.get('title')} (region: {p.get('region')}, type: {p.get('type')}, best season: {p.get('best_season')}) "
            f"- section: {p.get('section')}\n{p.get('text')}"
        )
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit], history: list[tuple[str, str]] | None = None) -> list[dict]:
    context = build_context(hits) if hits else "(no relevant guide excerpts found)"
    user = f"Context:\n{context}\n\nQuestion: {question}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for role, text in (history or [])[-6:]:  # last 3 exchanges keep follow-up answers coherent
        messages.append({"role": "assistant" if role == "assistant" else "user", "content": text})
    messages.append({"role": "user", "content": user})
    return messages


class RagPipeline:
    """Baseline: dense retrieval with the raw question only."""

    name = "baseline"

    def __init__(self, embedder: EmbeddingsClient, store: QdrantStore, llm: ChatClient | None = None):
        self.embedder, self.store, self.llm = embedder, store, llm

    def retrieve(self, question: str, top_k: int | None = None, state=None) -> list[Hit]:
        query_vec = self.embedder.embed_one(question)            # 1. user input -> embedding
        return self.store.search(query_vec, top_k=top_k)         # 2. vector search (history is ignored)

    def ask(self, question: str, top_k: int | None = None, state=None, history=None) -> RagAnswer:
        hits = self.retrieve(question, top_k=top_k)
        answer = self.llm.chat(build_messages(question, hits))   # 3. question + docs -> LLM
        return RagAnswer(answer, hits, question)
