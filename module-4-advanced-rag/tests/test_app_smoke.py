"""End-to-end smoke test of the app wiring: ingest script -> Qdrant REST client -> advanced pipeline (real local
ONNX models) -> LLM prompt with chat history. Qdrant and the LLM are replaced by the in-process FakeSession.
Skipped when the models have not been downloaded (`python scripts/download_models.py`)."""
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "ms-marco-MiniLM-L-6-v2" / "model.onnx").exists(),
                                reason="local models not downloaded")


def test_cli_conversation_end_to_end(monkeypatch):
    import requests

    from fakes import FakeSession

    shared = FakeSession()

    class SharedSession(FakeSession):  # every requests.Session() in the app becomes the same fake server
        def __new__(cls):
            return shared

    monkeypatch.setattr(requests, "Session", SharedSession)
    for k, v in {"LLM_PROVIDER": "dial", "LLM_API_KEY": "k", "EMBEDDING_PROVIDER": "local", "RAG_MODE": "advanced"}.items():
        monkeypatch.setenv(k, v)
    import rag.config

    importlib.reload(rag.config)  # Settings defaults are read from the environment at import time
    for mod in ("rag.llm_client", "rag.vector_store", "rag.factory"):
        importlib.reload(sys.modules[mod]) if mod in sys.modules else importlib.import_module(mod)
    sys.path.insert(0, str(ROOT / "scripts"))
    ingest = importlib.import_module("ingest")
    importlib.reload(ingest)
    from rag.factory import build_pipeline

    ingest.ingest("advanced", keep=False)
    assert len(shared.points) == 36

    rag = build_pipeline("advanced")
    state, history = rag.new_state(), []
    first = rag.ask("Tell me about Charyn Canyon.", state=state, history=history)
    history += [("user", "Tell me about Charyn Canyon."), ("assistant", first.answer)]
    second = rag.ask("How do I get there?", state=state, history=history)

    assert second.standalone_question == "How do I get there? (Charyn Canyon)"
    assert second.hits[0].payload["chunk_id"] == "03-charyn-canyon#getting-there"
    sent = shared.calls[-1][2]["json"]["messages"]
    assert sent[-1]["content"].endswith("Question: How do I get there? (Charyn Canyon)")
    assert any(m["content"] == "Tell me about Charyn Canyon." for m in sent[1:-1])  # chat history reaches the LLM
    searches = [c for c in shared.calls if c[1].endswith("/points/search") and "filter" in (c[2].get("json") or {})]
    assert searches, "destination-aware retrieval must use a Qdrant payload filter"

    paris = rag.ask("What are the best hotels in Paris?", state=rag.new_state())
    assert paris.hits == [] and paris.debug.get("gated")
