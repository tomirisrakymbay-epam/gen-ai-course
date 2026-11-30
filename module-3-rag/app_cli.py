"""CLI UI for the Kazakhstan Travel RAG assistant.

Usage:  python app_cli.py                 (interactive)
        python app_cli.py "question..."   (one-shot)
"""
import sys

from rag.config import get_settings
from rag.llm_client import ChatClient, EmbeddingsClient
from rag.pipeline import RagPipeline
from rag.vector_store import QdrantStore


def build_pipeline() -> RagPipeline:
    s = get_settings()
    return RagPipeline(EmbeddingsClient(s), QdrantStore(s), ChatClient(s))


def show(result) -> None:
    print("\n=== Retrieved guide excerpts ===")
    for h in result.hits:
        print(f"  {h.score:.3f}  {h.payload['title']} / {h.payload['section']}")
    print("\n=== Answer ===")
    print(result.answer, "\n")


def main() -> None:
    rag = build_pipeline()
    if len(sys.argv) > 1:
        show(rag.ask(" ".join(sys.argv[1:])))
        return
    print("Kazakhstan travel assistant. Ask a question (empty line to quit).")
    while (q := input("\n> ").strip()):
        show(rag.ask(q))


if __name__ == "__main__":
    main()
