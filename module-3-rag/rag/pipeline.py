"""The RAG pipeline: question -> embedding -> vector search -> prompt -> LLM answer."""
from dataclasses import dataclass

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


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        blocks.append(
            f"[{i}] {p.get('title')} (region: {p.get('region')}, type: {p.get('type')}, best season: {p.get('best_season')}) "
            f"- section: {p.get('section')}\n{p.get('text')}"
        )
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    context = build_context(hits) if hits else "(no relevant guide excerpts found)"
    user = f"Context:\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


class RagPipeline:
    def __init__(self, embedder: EmbeddingsClient, store: QdrantStore, llm: ChatClient):
        self.embedder, self.store, self.llm = embedder, store, llm

    def ask(self, question: str, top_k: int | None = None) -> RagAnswer:
        query_vec = self.embedder.embed_one(question)            # 1. user input -> embedding
        hits = self.store.search(query_vec, top_k=top_k)         # 2. vector search
        answer = self.llm.chat(build_messages(question, hits))   # 3. question + docs -> LLM
        return RagAnswer(answer, hits)
