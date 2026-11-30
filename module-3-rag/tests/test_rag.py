import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from fakes import DIM, FakeSession
from rag.chunking import load_chunks, parse_front_matter
from rag.config import Settings
from rag.llm_client import ChatClient, EmbeddingsClient
from rag.pipeline import RagPipeline, build_messages
from rag.vector_store import QdrantStore

DATA = Path(__file__).resolve().parent.parent / "data" / "guides"


@pytest.fixture
def stack():
    s = Settings(provider="dial", api_key="k", embedding_dim=DIM, min_score=0.05, data_dir=DATA)
    sess = FakeSession()
    emb, store, llm = EmbeddingsClient(s, sess), QdrantStore(s, sess), ChatClient(s, sess)
    chunks = load_chunks(DATA, 900)
    store.recreate_collection()
    store.upsert(chunks, emb.embed([c.embed_text for c in chunks]))
    return s, sess, emb, store, llm, chunks


def test_front_matter():
    meta, body = parse_front_matter("---\ntitle: X\ntags: a, b\n---\n## S\nbody")
    assert meta == {"title": "X", "tags": ["a", "b"]} and body.startswith("## S")


def test_chunks_have_metadata():
    chunks = load_chunks(DATA, 900)
    assert len({c.doc_id for c in chunks}) == 12 and len(chunks) >= 30
    assert all(c.metadata["title"] and c.metadata["region"] and c.section for c in chunks)
    assert all(len(c.text) <= 1200 for c in chunks)


def test_ingest_is_idempotent(stack):
    s, sess, emb, store, llm, chunks = stack
    n = store.count()
    store.upsert(chunks, emb.embed([c.embed_text for c in chunks]))
    assert store.count() == n == len(chunks)


@pytest.mark.parametrize("question,expected", [
    ("ski resort skiing snowboarding season slopes", "Shymbulak Ski Resort"),
    ("What is beshbarmak and kumys?", "Kazakh Cuisine and Food Guide"),
    ("UNESCO mausoleum of Khoja Ahmed Yasawi", "Turkistan and Khoja Ahmed Yasawi Mausoleum"),
    ("lake with submerged spruce trees Kaindy", "Kolsai Lakes and Lake Kaindy"),
    ("Valley of Balls Bozzhyra Aktau desert tour", "Mangystau Desert Landscapes"),
])
def test_retrieval_finds_right_guide(stack, question, expected):
    s, sess, emb, store, llm, _ = stack
    hits = RagPipeline(emb, store, llm).ask(question).hits
    assert hits[0].payload["title"] == expected


def test_prompt_contains_question_and_docs(stack):
    s, sess, emb, store, llm, _ = stack
    res = RagPipeline(emb, store, llm).ask("Burabay pine forest lakes near Astana")
    msgs = build_messages("Burabay pine forest lakes near Astana", res.hits)
    assert "Burabay pine forest lakes near Astana" in msgs[1]["content"]
    assert "Burabay National Park" in msgs[1]["content"]
    assert res.answer.startswith("FAKE ANSWER")


def test_dial_request_format(stack):
    s, sess, emb, store, llm, _ = stack
    llm.ask("hi")
    method, url, kw = sess.calls[-1]
    assert "/openai/deployments/" in url and url.endswith("/chat/completions")
    assert kw["headers"]["api-key"] == "k" and "api-version" in kw["params"]


def test_gemini_provider_end_to_end():
    s = Settings(provider="gemini", api_key="g", base_url="https://generativelanguage.googleapis.com",
                 chat_model="gemini-2.5-flash", embedding_model="gemini-embedding-001",
                 embedding_dim=DIM, min_score=0.05)
    sess = FakeSession()
    emb, store, llm = EmbeddingsClient(s, sess), QdrantStore(s, sess), ChatClient(s, sess)
    chunks = load_chunks(DATA, 900)
    store.recreate_collection()
    store.upsert(chunks, emb.embed([c.embed_text for c in chunks]))
    res = RagPipeline(emb, store, llm).ask("What is beshbarmak and kumys?")
    assert res.hits[0].payload["title"] == "Kazakh Cuisine and Food Guide"
    assert res.answer.startswith("GEMINI FAKE [True]")
    urls = [c[1] for c in sess.calls]
    assert any(u.endswith("/v1beta/models/gemini-embedding-001:batchEmbedContents") for u in urls)
    assert urls[-1].endswith("/v1beta/models/gemini-2.5-flash:generateContent")
    assert sess.calls[-1][2]["headers"]["x-goog-api-key"] == "g"
    # query vs document task types
    tasks = [c[2]["json"]["requests"][0]["taskType"] for c in sess.calls if c[1].endswith(":batchEmbedContents")]
    assert tasks[0] == "RETRIEVAL_DOCUMENT" and tasks[-1] == "RETRIEVAL_QUERY"
