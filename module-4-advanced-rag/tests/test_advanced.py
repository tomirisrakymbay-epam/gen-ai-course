"""Offline tests for the Module 4 additions (no network, no API key, no ONNX models needed)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "eval"))

import pytest

from fakes import DIM, FakeSession
from metrics import add_typos, query_metrics
from rag.advanced import PRESETS, AdvancedRagPipeline, options_for
from rag.chunking import load_chunks
from rag.config import Settings
from rag.lexical import BM25Index
from rag.local_models import HashEmbeddingsClient
from rag.query import ConversationState, QueryAnalyzer
from rag.vector_store import InMemoryStore, QdrantStore

DATA = ROOT / "data" / "guides"
CHUNKS = load_chunks(DATA)


class KeywordReranker:
    """Deterministic stand-in for the cross-encoder: word overlap between query and passage."""

    def score(self, query, passages):
        q = set(query.lower().replace("?", " ").split())
        return [float(len(q & set(p.lower().split()))) - 3.0 for p in passages]


def pipeline(preset="it2", store=None, **over):
    emb = HashEmbeddingsClient(DIM)
    opts = options_for(preset, **over)
    if store is None:
        store = InMemoryStore(Settings(min_score=0.0))
        store.upsert(CHUNKS, emb.embed([getattr(c, opts.text_field) for c in CHUNKS]))
    return AdvancedRagPipeline(emb, store, CHUNKS, KeywordReranker() if opts.rerank else None, options=opts)


def test_chunk_ids_are_unique_and_aliases_parsed():
    ids = [c.chunk_id for c in CHUNKS]
    assert len(ids) == len(set(ids)) == 36
    assert "Valley of Castles" in CHUNKS[6].metadata["aliases"] and CHUNKS[6].chunk_id == "03-charyn-canyon#overview"


def test_entity_linker_roles_longest_match_and_typos():
    link = QueryAnalyzer(CHUNKS).linker.link
    got = [(m.doc_id, m.role) for m in link("How far is Charyn Canyon from Almaty?")]
    assert got == [("03-charyn-canyon", "target"), ("01-almaty", "reference")]
    assert [m.doc_id for m in link("Plan a day at Big Almaty Lake")] == ["05-big-almaty-lake"]
    assert [m.doc_id for m in link("Whre is Chrayn canyon?")] == ["03-charyn-canyon"]  # transposition typo
    assert link("Can you recommend many good things?") == []  # 'many' must not fuzzy-match 'manty'


@pytest.mark.parametrize("turns,expected,targets", [
    (["Tell me about the Kolsai Lakes.", "What about Big Almaty Lake?"], "Tell me about the Big Almaty Lake.", ["05-big-almaty-lake"]),
    (["How do I get to Charyn Canyon?", "And to Turkistan?"], "How do I get to Turkistan?", ["06-turkistan"]),
    (["Tell me about Burabay.", "How long is the drive?"], "How long is the drive? (Burabay National Park)", ["09-burabay"]),
    (["What can I do in Almaty?", "And in Astana?", "What is the Baiterek?"], "What is the Baiterek?", ["02-astana"]),
])
def test_conversation_rewriting(turns, expected, targets):
    qa, st = QueryAnalyzer(CHUNKS), ConversationState()
    for t in turns:
        a = qa.analyze(t, st)
        qa.update(st, a, None)
    assert a.standalone == expected and a.targets == targets


def test_follow_up_retrieves_the_destination_under_discussion():
    rag = pipeline()
    st = rag.new_state()
    rag.retrieve("Tell me about Mangystau.", 4, st)
    hits, dbg = rag.retrieve_debug("Will my phone have signal there?", 4, st)
    assert dbg["rewrite"] == "carry-over" and dbg["targets"] == ["08-mangystau"]
    assert hits[0].payload["doc_id"] == "08-mangystau"
    assert "08-mangystau#visiting-tips" in [h.payload["chunk_id"] for h in hits]


def test_multi_destination_context_covers_every_destination():
    hits = pipeline().retrieve("Which lakes allow swimming: Burabay, Big Almaty Lake or Kolsai?", 4)
    docs = {h.payload["doc_id"] for h in hits}
    assert {"09-burabay", "05-big-almaty-lake", "04-kolsai-kaindy"} <= docs


def test_gate_returns_empty_context_for_irrelevant_question():
    rag = pipeline(gate_threshold=0.0)
    assert rag.retrieve("Write a Python function to sort a list.", 4) == []


def test_in_memory_store_matches_qdrant_rest_semantics_with_filter():
    emb = HashEmbeddingsClient(DIM)
    vecs = emb.embed([c.embed_text for c in CHUNKS])
    mem = InMemoryStore(Settings(min_score=0.0))
    mem.upsert(CHUNKS, vecs)
    qd = QdrantStore(Settings(min_score=0.0, embedding_dim=DIM), FakeSession())
    qd.recreate_collection()
    qd.upsert(CHUNKS, vecs)
    q = emb.embed_one("lake swimming mountains")
    for doc_ids in (None, ["04-kolsai-kaindy", "05-big-almaty-lake"]):
        a = [h.payload["chunk_id"] for h in mem.search(q, 5, doc_ids=doc_ids)]
        b = [h.payload["chunk_id"] for h in qd.search(q, 5, doc_ids=doc_ids)]
        assert a == b
    assert all(h.payload["doc_id"] in {"04-kolsai-kaindy", "05-big-almaty-lake"} for h in qd.search(q, 6, doc_ids=["04-kolsai-kaindy", "05-big-almaty-lake"]))


def test_bm25_prefers_rare_names():
    texts = [c.enriched_text for c in CHUNKS]
    top = BM25Index(texts).search("Zhumbaktas rock", 1)[0][0]
    assert CHUNKS[top].doc_id == "09-burabay"


def test_presets_are_explicit():
    keys = set(options_for("it1").__dict__)
    assert all(set(p) == keys for p in PRESETS.values())


def test_metrics_definitions():
    gold = [["a#x", "a#y"], ["b#z"]]
    m = query_metrics(["a#y", "c#q", "b#z", "a#x"], gold, 4, {"a": 3, "b": 3, "c": 3})
    assert m["evidence_recall"] == 1.0 and m["complete"] == 1.0 and m["mrr"] == 1.0
    assert m["context_relevance"] == 3 / 4
    m2 = query_metrics(["c#q", "a#x"], gold, 2, {"a": 3, "b": 3, "c": 3})
    assert m2["evidence_recall"] == 0.5 and m2["complete"] == 0.0 and m2["mrr"] == 0.5 and m2["context_relevance"] == 0.5
    assert query_metrics([], gold, 4, {"a": 3, "b": 3})["false_abstain"] == 1.0


def test_typos_are_deterministic_and_keep_first_letter():
    a = add_typos("How do I get to Charyn Canyon from Almaty?", 1.0, 1, "q1")
    assert a == add_typos("How do I get to Charyn Canyon from Almaty?", 1.0, 1, "q1")
    assert a != "How do I get to Charyn Canyon from Almaty?"
    assert add_typos("anything", 0.2, 0, "q") == "anything"


def test_topic_switch_to_unknown_place_is_not_a_follow_up():
    qa, st = QueryAnalyzer(CHUNKS, topic_switch=True), ConversationState()
    qa.update(st, qa.analyze("Tell me about the Kolsai Lakes.", st), None)
    assert qa.analyze("Best hotels in Paris?", st).rewrite == "topic-switch"
    assert qa.analyze("Is it better to visit in July or in December?", st).rewrite == "carry-over"  # months are not places
    assert qa.analyze("How do I get there from Almaty?", st).rewrite == "carry-over"  # known place as reference point
    assert QueryAnalyzer(CHUNKS, topic_switch=False).analyze("Best hotels in Paris?", st).rewrite == "carry-over"
