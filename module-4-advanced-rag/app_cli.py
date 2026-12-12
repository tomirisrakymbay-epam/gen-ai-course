"""CLI chat for the Kazakhstan Travel RAG assistant.

Usage:  python app_cli.py                        (interactive chat; follow-up questions keep their context)
        python app_cli.py "question..."          (one-shot)
        python app_cli.py --mode baseline        (the original Module 3 pipeline, for comparison)
        python app_cli.py --retrieval-only       (show the retrieved context only; no LLM call / API key needed
                                                  when EMBEDDING_PROVIDER=local)
"""
import argparse

from rag.factory import build_pipeline


def show(result, retrieval_only: bool) -> None:
    d = result.debug or {}
    if d.get("rewrite", "none") != "none" or d.get("targets"):
        print(f"\n  standalone question: {result.standalone_question}")
        print(f"  destinations: {', '.join(d.get('targets', [])) or '-'}   (rewrite: {d.get('rewrite')})")
    if d.get("gated"):
        print(f"  relevance gate: best re-ranker score {d['best_score']:.2f} is below the threshold -> empty context")
    print("\n=== Retrieved guide excerpts ===")
    for h in result.hits:
        print(f"  {h.score:7.3f}  {h.payload['title']} / {h.payload['section']}")
    if not result.hits:
        print("  (none)")
    if not retrieval_only:
        print("\n=== Answer ===")
        print(result.answer, "\n")


class _RetrievalOnly:
    def __init__(self, rag):
        self.rag = rag

    def ask(self, question, state=None, history=None):
        from rag.pipeline import RagAnswer

        if hasattr(self.rag, "retrieve_debug"):
            hits, debug = self.rag.retrieve_debug(question, state=state)
            return RagAnswer("", hits, debug["standalone"], debug)
        return RagAnswer("", self.rag.retrieve(question), question)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--mode", choices=["baseline", "advanced"], default=None)
    ap.add_argument("--retrieval-only", action="store_true")
    a = ap.parse_args()

    rag = build_pipeline(a.mode, with_llm=not a.retrieval_only)
    runner = _RetrievalOnly(rag) if a.retrieval_only else rag
    state = rag.new_state() if hasattr(rag, "new_state") else None
    history: list[tuple[str, str]] = []
    if a.question:
        show(runner.ask(" ".join(a.question), state=state, history=history), a.retrieval_only)
        return
    print(f"Kazakhstan travel assistant [{getattr(rag, 'name', 'rag')}]. Ask a question (empty line to quit).")
    while q := input("\n> ").strip():
        result = runner.ask(q, state=state, history=history)
        show(result, a.retrieval_only)
        history += [("user", q), ("assistant", result.answer)]


if __name__ == "__main__":
    main()
